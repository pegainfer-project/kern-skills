#!/usr/bin/env python3
"""Calibrate practical GPU hardware ceilings once per machine -> hw_profile.json.

Runs isolated child processes with cold L2 flush to measure:
  1. Practical HBM bandwidth across R/W ratios (0R/100W .. 100R/0W) & L2 sweep
  2. Practical Tensor Core GEMM TFLOPS across M shapes via built-in cuBLASLt
     (BF16, FP16, FP8 on SM89+) and optionally cutlass_profiler (adds NVFP4)
  3. CUDA Graph node / launch overhead, gather MIO/HBM ceilings, and sustained
     Tensor Core TDP SM clock
  4. Optional nvbandwidth (H2D/D2H/P2P) and nccl-tests (AllReduce alpha-beta)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
MICROBENCH_DIR = HERE / "microbench"


def run(cmd: list[str], *, timeout: int = 300, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)


def query_nvidia_smi(gpu: int) -> dict:
    fields = [
        "name",
        "compute_cap",
        "memory.total",
        "clocks.max.sm",
        "clocks.sm",
        "power.limit",
        "power.draw",
        "temperature.gpu",
        "driver_version",
    ]
    r = run(["nvidia-smi", "-i", str(gpu), f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"])
    if r.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {r.stderr.strip()}")
    vals = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
    d = dict(zip(fields, vals))

    def flt(k: str) -> float | None:
        try:
            return float(d[k])
        except (ValueError, KeyError):
            return None

    return {
        "name": d["name"],
        "compute_cap": d["compute_cap"],
        "sm_arch": "sm_" + d["compute_cap"].replace(".", ""),
        "driver_version": d["driver_version"],
        "vram_mib": flt("memory.total"),
        "boost_sm_clock_mhz": flt("clocks.max.sm"),
        "idle_sm_clock_mhz": flt("clocks.sm"),
        "power_limit_w": flt("power.limit"),
        "idle_temp_c": flt("temperature.gpu"),
    }


def compile_microbench(nvcc: str, src: Path, out: Path, sm_arch: str, extra_flags: list[str] | None = None) -> None:
    cmd = [nvcc, "-O3", f"-arch={sm_arch}", str(src), *(extra_flags or []), "-o", str(out)]
    r = run(cmd, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"nvcc failed ({' '.join(cmd)}):\n{r.stderr}")


def sample_tdp_clock(burn_cmd: list[str], gpu: int, env: dict[str, str], burn_source: str) -> dict:
    proc = subprocess.Popen(burn_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    clocks, powers, temps = [], [], []
    t_start = time.monotonic()
    while proc.poll() is None:
        if time.monotonic() - t_start > 0.35:
            r = run(
                [
                    "nvidia-smi",
                    "-i",
                    str(gpu),
                    "--query-gpu=clocks.sm,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                timeout=10,
            )
            if r.returncode == 0 and r.stdout.strip():
                parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
                try:
                    clocks.append(float(parts[0]))
                    powers.append(float(parts[1]))
                    temps.append(float(parts[2]))
                except (ValueError, IndexError):
                    pass
        time.sleep(0.15)
    _, err = proc.communicate(timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"tdp burn failed ({burn_source}): {err}")
    return {
        "burn_source": burn_source,
        "sustained_sm_clock_mhz": round(statistics.median(clocks), 1) if clocks else None,
        "sustained_power_w": round(statistics.median(powers), 1) if powers else None,
        "sustained_temp_c": round(statistics.median(temps), 1) if temps else None,
        "samples": len(clocks),
    }


def probe_cutlass(
    profiler: str,
    env: dict[str, str],
    m_list: list[int],
    n: int,
    k: int,
    dtypes: list[str],
) -> dict:
    # dtype -> (operation, A element, B element, C/D element, accumulator).
    # C/D is None for block-scaled ops: the kernel supplies them.
    dtype_map = {
        "bf16": ("Gemm", "bf16", "bf16", "bf16", "f32"),
        "fp16": ("Gemm", "f16", "f16", "f16", "f32"),
        "fp8": ("Gemm", "fe4m3", "fe4m3", "bf16", "f32"),
        "nvfp4": ("block_scaled_gemm", "fe2m1", "fe2m1", None, None),
    }
    results: dict[str, dict[str, list[dict]]] = {}
    for dt in dtypes:
        if dt not in dtype_map:
            continue
        op, ta, tb, tc, acc = dtype_map[dt]
        rows = []
        for m in m_list:
            cmd = [
                profiler,
                f"--operation={op}",
                f"--A={ta}:row",
                f"--B={tb}:column",
            ]
            if tc:
                # C/D layout differs between CUTLASS 2.x and 3.x kernel families
                # (e.g. SM80-class kernels on SM121 expose column-major C/D).
                cmd += [f"--C={tc}:*", f"--D={tc}:*"]
            if acc:
                cmd += [f"--accumulator-type={acc}"]
            cmd += [
                f"--m={m}",
                f"--n={n}",
                f"--k={k}",
                "--verification-enabled=false",
                "--warmup-iterations=5",
                "--profiling-iterations=20",
                "--sleep-duration=0",
            ]
            try:
                r = run(cmd, timeout=180, env=env)
            except (subprocess.TimeoutExpired, OSError):
                continue
            best_gflops = 0.0
            best_op = ""
            if r.returncode == 0:
                stdout = r.stdout
                marker = stdout.find("CSV Results:")
                if marker >= 0:
                    stdout = stdout[marker:]
                csv_lines = [ln for ln in stdout.splitlines() if "," in ln]
                if len(csv_lines) >= 2:
                    reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
                    for row in reader:
                        gflops_s = row.get("GFLOPs") or row.get("GFLOP/s") or ""
                        try:
                            gf = float(gflops_s)
                        except ValueError:
                            continue
                        if gf > best_gflops:
                            best_gflops = gf
                            best_op = row.get("Operation", "")
            if best_gflops > 0:
                rows.append(
                    {"m": m, "n": n, "k": k, "tflops": round(best_gflops / 1e3, 2), "kernel": best_op, "source": "cutlass_profiler"}
                )
        if rows:
            results[dt] = {"gemm": rows}
    return results


def merge_gemm_sol(base: dict, extra: dict) -> dict:
    merged = json.loads(json.dumps(base))
    for dt, classes in extra.items():
        dst_classes = merged.setdefault(dt, {})
        for op_cls, rows in classes.items():
            by_m = {int(r["m"]): r for r in dst_classes.get(op_cls, [])}
            for r in rows:
                m = int(r["m"])
                if m not in by_m or float(r["tflops"]) > float(by_m[m]["tflops"]):
                    by_m[m] = r
            dst_classes[op_cls] = [by_m[m] for m in sorted(by_m)]
    return merged


def probe_nvbandwidth(tool: str, env: dict[str, str]) -> dict:
    tests = [
        "device_to_device_memcpy_read_ce",
        "host_to_device_memcpy_ce",
        "device_to_host_memcpy_ce",
    ]
    out: dict[str, float] = {}
    for t in tests:
        r = run([tool, "-t", t], timeout=120, env=env)
        if r.returncode != 0:
            continue
        m = re.search(r"SUM\s+[\w_]+\s+([\d.]+)", r.stdout)
        if m:
            out[t] = round(float(m.group(1)), 2)
    return out


def probe_nccl(tool: str, n_gpus: int, env: dict[str, str]) -> dict:
    r = run([tool, "-b", "4K", "-e", "256M", "-f", "2", "-g", str(n_gpus)], timeout=180, env=env)
    if r.returncode != 0:
        return {"error": r.stderr.strip()[-200:]}
    points = []
    for line in r.stdout.splitlines():
        m = re.match(r"^\s*(\d+)\s+\d+\s+\S+\s+\S+\s+-?\d+\s+([\d.]+)\s+[\d.]+\s+([\d.]+)", line)
        if m:
            points.append({"bytes": int(m.group(1)), "time_us": float(m.group(2)), "busbw_gbps": float(m.group(3))})
    if not points:
        return {"points": []}
    alpha_us = min(p["time_us"] for p in points[:3])
    beta_gbps = max(p["busbw_gbps"] for p in points)
    return {"alpha_us": round(alpha_us, 2), "beta_busbw_gbps": round(beta_gbps, 2), "points": points}


def build_rw_map(hbm_entries: list[dict]) -> dict[str, float]:
    by_frac: dict[float, float] = {}
    for e in hbm_entries:
        f = round(float(e["read_frac"]), 3)
        by_frac[f] = max(by_frac.get(f, 0.0), float(e["p50_gbps"]))
    return {f"{k:.3f}": round(v, 2) for k, v in sorted(by_frac.items())}


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate practical GPU ceilings -> hw_profile.json")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index (default: 0)")
    ap.add_argument("--out", type=Path, required=True, help="Output hw_profile.json path")
    ap.add_argument("--nvcc", default=os.environ.get("NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    ap.add_argument("--mib", type=int, default=512, help="Bandwidth buffer size in MiB (default: 512)")
    ap.add_argument("--iters", type=int, default=20, help="Timed iterations per bandwidth test")
    ap.add_argument("--burn-ms", type=int, default=2000, help="Sustained TDP clock burn duration in ms")
    ap.add_argument("--lock-clock", type=int, default=0, help="Optional fixed SM clock MHz (best-effort, restored after)")
    ap.add_argument("--skip-gemm", action="store_true", help="Skip built-in cuBLASLt GEMM sweep")
    ap.add_argument("--skip-cutlass", action="store_true", help="Skip cutlass_profiler even if installed")
    ap.add_argument("--gemm-m", default="16,32,64,128,256,512,2048,8192", help="Comma-separated M sweep")
    ap.add_argument("--gemm-nk", default="4096,4096", help="N,K dimensions for GEMM sweep")
    ap.add_argument(
        "--dtypes",
        default="bf16,fp16,fp8",
        help="Comma-separated cutlass_profiler dtypes (bf16, fp16, fp8, nvfp4)",
    )
    ap.add_argument("--nccl-gpus", type=int, default=0, help="Run nccl-tests all_reduce_perf over N GPUs if > 1")
    args = ap.parse_args()

    smi = query_nvidia_smi(args.gpu)
    sm_arch = smi["sm_arch"]
    gn, gk = (int(x) for x in args.gemm_nk.split(","))
    child_env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu)}

    locked = False
    if args.lock_clock > 0:
        lr = run(["nvidia-smi", "-i", str(args.gpu), "-lgc", f"{args.lock_clock},{args.lock_clock}"])
        if lr.returncode == 0:
            locked = True
        else:
            print(f"warn: could not lock clock (needs root/CAP_SYS_ADMIN): {lr.stderr.strip()}", file=sys.stderr)

    try:
        with tempfile.TemporaryDirectory(prefix="gpu-roofline-") as tmp:
            tmp_dir = Path(tmp)
            bw_bin = tmp_dir / "bw_bench"
            ma_bin = tmp_dir / "microarch_bench"
            gm_bin = tmp_dir / "gemm_bench"

            print(f"[1/5] Compiling microbenchmarks for {smi['name']} ({sm_arch})...", file=sys.stderr)
            compile_microbench(args.nvcc, MICROBENCH_DIR / "bw_bench.cu", bw_bin, sm_arch)
            compile_microbench(args.nvcc, MICROBENCH_DIR / "microarch_bench.cu", ma_bin, sm_arch)

            gemm_available = False
            if not args.skip_gemm:
                try:
                    compile_microbench(args.nvcc, MICROBENCH_DIR / "gemm_bench.cu", gm_bin, sm_arch, ["-lcublasLt"])
                    gemm_available = True
                except RuntimeError as exc:
                    print(f"warn: cuBLASLt gemm_bench unavailable ({exc}); skipping built-in GEMM sweep", file=sys.stderr)

            print("[2/5] Measuring HBM R/W-ratio bandwidth & working-set sweep (cold L2)...", file=sys.stderr)
            r_bw = run([str(bw_bin), "--gpu", "0", "--mib", str(args.mib), "--iters", str(args.iters)], env=child_env)
            if r_bw.returncode != 0:
                raise RuntimeError(f"bw_bench failed:\n{r_bw.stderr}")
            bw_data = json.loads(r_bw.stdout)

            gemm_sol: dict = {}
            if gemm_available:
                print(f"[3/5] Sweeping cuBLASLt Tensor Core GEMM (M={args.gemm_m}, N={gn}, K={gk})...", file=sys.stderr)
                r_gm = run(
                    [str(gm_bin), "--gpu", "0", "--m-list", args.gemm_m, "--n", str(gn), "--k", str(gk)],
                    timeout=300,
                    env=child_env,
                )
                if r_gm.returncode == 0 and r_gm.stdout.strip():
                    gemm_sol = json.loads(r_gm.stdout).get("gemm_sol_tflops", {})
                else:
                    print(f"warn: gemm_bench failed: {r_gm.stderr.strip()}", file=sys.stderr)
            else:
                print("[3/5] Skipping built-in cuBLASLt GEMM sweep.", file=sys.stderr)

            print("[4/5] Measuring launch/graph overhead, gather ceiling & sustained TDP clock...", file=sys.stderr)
            r_ma = run([str(ma_bin), "--gpu", "0"], env=child_env)
            if r_ma.returncode != 0:
                raise RuntimeError(f"microarch_bench failed:\n{r_ma.stderr}")
            ma_data = json.loads(r_ma.stdout)

            # Prefer Tensor Core GEMM burn for realistic TDP clock; fall back to FP32 burn.
            if gemm_available:
                tdp_data = sample_tdp_clock(
                    [str(gm_bin), "--gpu", "0", "--n", str(gn), "--k", str(gk), "--burn-ms", str(args.burn_ms)],
                    args.gpu,
                    child_env,
                    "cublasLt_tensor_core",
                )
            else:
                tdp_data = sample_tdp_clock(
                    [str(ma_bin), "--gpu", "0", "--burn-ms", str(args.burn_ms)],
                    args.gpu,
                    child_env,
                    "fp32_fma",
                )

            sustained_mhz = tdp_data["sustained_sm_clock_mhz"] or smi["boost_sm_clock_mhz"]
            boost_mhz = smi["boost_sm_clock_mhz"]
            clock_ratio = round(sustained_mhz / boost_mhz, 3) if sustained_mhz and boost_mhz else 1.0
            gather_l2_gops = ma_data["gather_l2_gops"]
            sm_count = bw_data["sm_count"]
            if sustained_mhz and gather_l2_gops > 0:
                elem_cycles = (sm_count * (sustained_mhz / 1e3)) / gather_l2_gops
                ma_data["gather_l2_cycles_per_elem_per_sm"] = round(elem_cycles, 2)
                ma_data["gather_l2_cycles_per_warp_per_sm"] = round(elem_cycles * 32.0, 1)

            print("[5/5] Probing optional NVIDIA tools (cutlass_profiler, nvbandwidth, nccl-tests)...", file=sys.stderr)
            tools_status: dict[str, bool] = {"cublasLt_gemm_bench": gemm_available}

            cutlass_bin = shutil.which("cutlass_profiler")
            if cutlass_bin and not args.skip_cutlass:
                tools_status["cutlass_profiler"] = True
                m_list = [int(x) for x in args.gemm_m.split(",") if x.strip()]
                dtypes = [x.strip() for x in args.dtypes.split(",") if x.strip()]
                cutlass_sol = probe_cutlass(cutlass_bin, child_env, m_list, gn, gk, dtypes)
                gemm_sol = merge_gemm_sol(gemm_sol, cutlass_sol)
            else:
                tools_status["cutlass_profiler"] = False

            nvbw_bin = shutil.which("nvbandwidth")
            nvbw_data: dict = {}
            if nvbw_bin:
                tools_status["nvbandwidth"] = True
                nvbw_data = probe_nvbandwidth(nvbw_bin, child_env)
            else:
                tools_status["nvbandwidth"] = False

            nccl_bin = shutil.which("all_reduce_perf")
            nccl_data: dict = {}
            if nccl_bin and args.nccl_gpus > 1:
                tools_status["nccl_tests"] = True
                nccl_data = probe_nccl(nccl_bin, args.nccl_gpus, os.environ.copy())
            else:
                tools_status["nccl_tests"] = False

        profile = {
            "schema_version": 1,
            "calibrated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "device": {
                **smi,
                "sm_count": bw_data["sm_count"],
                "l2_bytes": bw_data["l2_bytes"],
                "clock_locked_mhz": args.lock_clock if locked else None,
                "sustained_tdp": tdp_data,
                "clock_throttle_ratio": clock_ratio,
            },
            "hbm_bw_by_rw_gbps": build_rw_map(bw_data["hbm_bw_by_rw"]),
            "hbm_bw_detail": bw_data["hbm_bw_by_rw"],
            "working_set_sweep": bw_data["working_set_sweep"],
            "microarch": ma_data,
            "gemm_sol_tflops": gemm_sol,
            "nvbandwidth_gbps": nvbw_data,
            "nccl_allreduce": nccl_data,
            "optional_tools_found": tools_status,
        }

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(profile, indent=2) + "\n")

        rw = profile["hbm_bw_by_rw_gbps"]
        gemm_summary = []
        for dt, cls_map in gemm_sol.items():
            pts = cls_map.get("gemm", [])
            if pts:
                by_m = {int(p["m"]): p["tflops"] for p in pts}
                m64 = by_m.get(64)
                m128 = by_m.get(128)
                peak = max(p["tflops"] for p in pts)
                detail = f"{dt}:peak={peak}"
                if m64 is not None and m128 is not None:
                    detail += f"(M64={m64},M128={m128})"
                gemm_summary.append(detail)
        print(
            f"Calibrated {smi['name']} ({sm_arch}, {sm_count} SMs, L2 {bw_data['l2_bytes'] // (1024*1024)} MiB) -> {args.out}\n"
            f"  HBM practical: read={rw.get('1.000')} GB/s · rw50={rw.get('0.500')} GB/s · write={rw.get('0.000')} GB/s\n"
            f"  GEMM practical (TFLOPS): {' · '.join(gemm_summary) or 'none'}\n"
            f"  Overhead: graph_node={ma_data['graph_node_overhead_us']} us · launch={ma_data['launch_overhead_us']} us · "
            f"gather_l2={ma_data['gather_l2_gops']} Gops/s · sustained_clk={sustained_mhz} MHz ({tdp_data['burn_source']})",
            file=sys.stderr,
        )
        return 0
    finally:
        if locked:
            run(["nvidia-smi", "-i", str(args.gpu), "-rgc"])


if __name__ == "__main__":
    raise SystemExit(main())
