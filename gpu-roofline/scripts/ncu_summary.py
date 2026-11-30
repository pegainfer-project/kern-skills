#!/usr/bin/env python3
"""Headless .ncu-rep extractor & comparator against hw_profile.json.

Auto-discovers NVIDIA's `ncu_report` Python module next to `ncu` on PATH, prints
isolated kernel duration, true DRAM read/write bytes, achieved R/W bandwidth,
L2 hit rate, Tensor Core utilization, and (with --profile) % of practical HBM
R/W ceiling and SM clock vs sustained TDP clock.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

METRICS = [
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__cycles_elapsed.avg.per_second",
]


def import_ncu_report():
    ncu_bin = shutil.which("ncu")
    candidates = []
    if ncu_bin:
        candidates.append(Path(ncu_bin).resolve().parent.parent / "extras" / "python")
    candidates.extend(
        [
            Path("/usr/local/cuda/nsight-compute/extras/python"),
            Path("/opt/nvidia/nsight-compute/extras/python"),
        ]
    )
    for p in candidates:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        import ncu_report  # type: ignore

        return ncu_report
    except ImportError as exc:
        raise SystemExit(
            f"ncu_report Python API not found ({exc}). "
            "Ensure `ncu` is on PATH or set PYTHONPATH=<nsight-compute>/extras/python."
        )


def interp(points: list[tuple[float, float]], x: float) -> float:
    pts = sorted(points)
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            t = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def to_seconds(val: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in ("ns", "nsecond", "nanosecond"):
        return val * 1e-9
    if u in ("us", "usecond", "microsecond"):
        return val * 1e-6
    if u in ("ms", "msecond", "millisecond"):
        return val * 1e-3
    return val


def to_bytes(val: float, unit: str) -> float:
    u = unit.strip().lower()
    if u.startswith("k"):
        return val * 1e3
    if u.startswith("m"):
        return val * 1e6
    if u.startswith("g"):
        return val * 1e9
    return val


def to_mhz(val: float, unit: str) -> float:
    u = unit.strip().lower()
    if "ghz" in u:
        return val * 1e3
    if "mhz" in u:
        return val
    return val / 1e6


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize .ncu-rep against hw_profile.json")
    ap.add_argument("report", type=Path, help="Path to .ncu-rep file")
    ap.add_argument("--profile", type=Path, help="Optional hw_profile.json for practical ceiling comparison")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    ncu_report = import_ncu_report()
    profile = json.loads(args.profile.read_text()) if args.profile else None
    rw_pts = (
        [(float(k), float(v)) for k, v in profile["hbm_bw_by_rw_gbps"].items()]
        if profile and profile.get("hbm_bw_by_rw_gbps")
        else []
    )
    tdp_clk = (
        profile.get("device", {}).get("sustained_tdp", {}).get("sustained_sm_clock_mhz")
        if profile
        else None
    )

    ctx = ncu_report.load_report(str(args.report))
    actions_out = []
    for r_idx in range(ctx.num_ranges()):
        rng = ctx.range_by_idx(r_idx)
        for a_idx in range(rng.num_actions()):
            act = rng.action_by_idx(a_idx)
            raw = {}
            for m in METRICS:
                if m in act:
                    metric = act[m]
                    raw[m] = {"value": metric.value(), "unit": metric.unit()}

            dur_s = to_seconds(raw["gpu__time_duration.sum"]["value"], raw["gpu__time_duration.sum"]["unit"]) if "gpu__time_duration.sum" in raw else 0.0
            rd_b = to_bytes(raw["dram__bytes_read.sum"]["value"], raw["dram__bytes_read.sum"]["unit"]) if "dram__bytes_read.sum" in raw else 0.0
            wr_b = to_bytes(raw["dram__bytes_write.sum"]["value"], raw["dram__bytes_write.sum"]["unit"]) if "dram__bytes_write.sum" in raw else 0.0
            clk_mhz = to_mhz(raw["sm__cycles_elapsed.avg.per_second"]["value"], raw["sm__cycles_elapsed.avg.per_second"]["unit"]) if "sm__cycles_elapsed.avg.per_second" in raw else None

            derived: dict = {
                "duration_us": round(dur_s * 1e6, 3),
                "dram_read_mb": round(rd_b / 1e6, 3),
                "dram_write_mb": round(wr_b / 1e6, 3),
                "sm_clock_mhz": round(clk_mhz, 1) if clk_mhz else None,
            }
            tot_b = rd_b + wr_b
            if dur_s > 0 and tot_b > 0:
                read_frac = rd_b / tot_b
                ach_gbps = (tot_b / dur_s) / 1e9
                derived["read_frac"] = round(read_frac, 3)
                derived["achieved_dram_gbps"] = round(ach_gbps, 2)
                if rw_pts:
                    ceil_gbps = interp(rw_pts, read_frac)
                    derived["practical_hbm_ceiling_gbps"] = round(ceil_gbps, 2)
                    derived["pct_practical_hbm_sol"] = round(ach_gbps / ceil_gbps * 100.0, 1) if ceil_gbps > 0 else None
            if clk_mhz and tdp_clk:
                derived["clock_vs_tdp_pct"] = round(clk_mhz / tdp_clk * 100.0, 1)

            actions_out.append({"kernel": act.name(), "derived": derived, "metrics": raw})

    if args.json:
        print(json.dumps(actions_out, indent=2))
        return 0

    for a in actions_out:
        d = a["derived"]
        print(f"Kernel: {a['kernel']}")
        print(
            f"  duration={d['duration_us']} us · dram_read={d['dram_read_mb']} MB · "
            f"dram_write={d['dram_write_mb']} MB · sm_clk={d['sm_clock_mhz']} MHz"
        )
        if "achieved_dram_gbps" in d:
            extra = ""
            if "pct_practical_hbm_sol" in d:
                extra = f" ({d['pct_practical_hbm_sol']}% of practical {d['practical_hbm_ceiling_gbps']} GB/s ceiling)"
            print(f"  dram_bw={d['achieved_dram_gbps']} GB/s (read_frac={d['read_frac']}){extra}")
        for m in (
            "lts__t_sector_hit_rate.pct",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
        ):
            if m in a["metrics"]:
                print(f"  {m:62s} = {a['metrics'][m]['value']} {a['metrics'][m]['unit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
