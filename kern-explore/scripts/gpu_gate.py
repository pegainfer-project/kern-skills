#!/usr/bin/env python3
"""Shared GPU serialization, idle guard, ABBA benchmark, and e2e-logits gate for kern-explore.

Why a single self-contained script:
  Multiple exploration tracks (e.g., compression + speculation) and `integrate`
  runs execute concurrently across isolated `git worktree` lanes. They all
  synchronize on one workflow-level lockfile at the main repository root:
    <main-repo>/.kern/explore/gpu<id>.lock

Why read-only flock(2):
  Sandboxed agents often cannot write to the main repository's `.kern/`
  directory. Linux `flock(2)` works on `O_RDONLY` file descriptors, so
  pre-creating `.kern/explore/gpu<id>.lock` once lets every process and
  worktree lane serialize on the exact same inode without falling back to /tmp.

Subcommands:
  - `run`       : Execute any GPU command under the shared lock (+ optional idle wait & timeout).
  - `idle`      : Inspect or wait until no external compute process uses the GPU.
  - `telemetry` : Print GPU clock/temp/power/memory and host memory/buddyinfo JSON.
  - `score`     : Summarize a `kern bench` JSON (p50 & p10 weighted ms, scenarios, top ops).
  - `ab`        : Thermal-prewarmed interleaved ABBA `kern bench` (+ optional guard workload).
  - `e2e-smoke` : Run `kern test e2e-logits` with structured KL/regret parsing & guardrails.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from typing import Any, Iterator

LEASE_ENV = "KERN_EXPLORE_GPU_LEASE"
LOCK_BUSY_EXIT_CODE = 75  # EX_TEMPFAIL: lock busy / wait-timeout exceeded


class LockTimeoutError(TimeoutError):
    """Raised when `gpu_lease` cannot acquire the lock within `wait_timeout_s`."""


# ---------------------------------------------------------------------------
# Repository, binary, and default lock resolution
# ---------------------------------------------------------------------------

def resolve_main_repo_root(start: Path | None = None) -> Path:
    """Resolve the shared main repository root (safe from inside `git worktree` lanes)."""
    cwd = (start or Path.cwd()).resolve()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            common = Path(proc.stdout.strip())
            if not common.is_absolute():
                common = (cwd / common).resolve()
            else:
                common = common.resolve()
            return common.parent
    except FileNotFoundError:
        pass
    return cwd


def default_lock_path(gpu: str = "0", repo: Path | None = None) -> Path:
    """Return `<main-repo>/.kern/explore/gpu<id>.lock`."""
    root = repo.resolve() if repo is not None else resolve_main_repo_root()
    ids = [g.strip() for g in gpu.split(",") if g.strip()] or ["0"]
    suffix = "_".join(ids)
    return root / ".kern" / "explore" / f"gpu{suffix}.lock"


def resolve_lock_path(explicit_lock: str, gpu: str = "0", repo: str = "") -> Path:
    if explicit_lock:
        return Path(explicit_lock)
    repo_path = Path(repo) if repo else None
    return default_lock_path(gpu=gpu, repo=repo_path)


def resolve_kern_bin(explicit: str = "", repo: Path | None = None) -> str:
    """Resolve `kern` binary: explicit -> KERN_BIN -> PATH -> sibling ../kern/target/release/kern."""
    if explicit:
        return explicit
    env_bin = os.environ.get("KERN_BIN", "").strip()
    if env_bin:
        return env_bin
    on_path = shutil.which("kern")
    if on_path:
        return on_path
    base = (repo or resolve_main_repo_root()).resolve()
    sibling = base.parent / "kern" / "target" / "release" / "kern"
    if sibling.is_file():
        return str(sibling)
    return "kern"


# ---------------------------------------------------------------------------
# Read-only flock(2) GPU lease, process-group timeout, and telemetry
# ---------------------------------------------------------------------------

def ensure_lockfile(lock_path: Path) -> None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if not lock_path.exists():
        lock_path.touch(exist_ok=True)


def peek_lock(lock_path: Path) -> bool:
    """Return True if `lock_path` is currently held by another process (non-blocking)."""
    if not lock_path.exists():
        return False
    fd = os.open(str(lock_path), os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(fd)


@contextmanager
def gpu_lease(
    lock_path: Path,
    gpu: str = "0",
    *,
    set_cuda_visible: bool = False,
    heartbeat_s: float = 30.0,
    wait_timeout_s: float | None = None,
) -> Iterator[None]:
    """Acquire exclusive flock on `lock_path` (reentrant for the same lockfile).

    Does NOT override `CUDA_VISIBLE_DEVICES` by default because `kern --gpu N`
    selects physical device ordinals directly. Pass `set_cuda_visible=True`
    only for tools that lack a `--gpu` flag (e.g., standalone PyTorch / Triton
    scripts).
    """
    if not lock_path.exists():
        try:
            ensure_lockfile(lock_path)
        except OSError as exc:
            raise RuntimeError(
                f"GPU lockfile {lock_path} does not exist and cannot be created "
                f"(pre-create it from the main repository root first): {exc}"
            ) from exc

    resolved = str(lock_path.resolve())
    if os.environ.get(LEASE_ENV) == resolved:
        yield
        return

    fd = os.open(str(lock_path), os.O_RDONLY)
    prev_lease = os.environ.get(LEASE_ENV)
    prev_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        wait_start = time.monotonic()
        last_beat = wait_start
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                waited = time.monotonic() - wait_start
                if waited >= 1.0:
                    print(
                        f"[gpu_gate] acquired {lock_path.name} after {waited:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                break
            except BlockingIOError:
                now = time.monotonic()
                elapsed = now - wait_start
                if wait_timeout_s is not None and elapsed >= wait_timeout_s:
                    raise LockTimeoutError(
                        f"[gpu_gate] timed out waiting for {lock_path.name} after {elapsed:.1f}s "
                        "(GPU busy; pivot to CPU work and retry later)"
                    )
                if heartbeat_s > 0 and (now - last_beat) >= heartbeat_s:
                    print(
                        f"[gpu_gate] waiting for {lock_path.name} ({int(elapsed)}s elapsed)...",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_beat = now
                time.sleep(0.25)
        os.environ[LEASE_ENV] = resolved
        if set_cuda_visible and gpu and "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        yield
    finally:
        if prev_lease is None:
            os.environ.pop(LEASE_ENV, None)
        else:
            os.environ[LEASE_ENV] = prev_lease
        if set_cuda_visible and prev_vis is None and gpu:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def run_with_timeout(
    cmd: list[str],
    *,
    timeout_s: int = 3600,
    grace_s: int = 30,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    """Run command in its own process group; kill entire group on timeout."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=stdout,
        stderr=stderr,
        start_new_session=True,
    )
    try:
        return proc.wait(timeout=timeout_s if timeout_s > 0 else None)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return 124
            time.sleep(0.5)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return 124


def query_compute_apps(gpu: str = "0") -> list[str]:
    """Return active external compute processes on `gpu` via nvidia-smi."""
    gpu_ids = [g.strip() for g in gpu.split(",") if g.strip()] or ["0"]
    self_pid = str(os.getpid())
    found: list[str] = []
    for gid in gpu_ids:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    gid,
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            return []
        if proc.returncode != 0 or not proc.stdout.strip():
            continue
        for line in proc.stdout.splitlines():
            s = line.strip()
            if not s or "[Not Supported]" in s:
                continue
            pid_tok = s.split(",", 1)[0].strip()
            if pid_tok == self_pid:
                continue
            found.append(f"gpu{gid}: {s}")
    return found


def wait_gpu_idle(gpu: str = "0", *, timeout_s: int = 120, poll_s: float = 5.0) -> None:
    """Wait until no external compute process is running on `gpu`."""
    deadline = time.monotonic() + max(0, timeout_s)
    while True:
        procs = query_compute_apps(gpu)
        if not procs:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"GPU {gpu} busy with external compute process(es) after {timeout_s}s: {procs}"
            )
        print(
            f"[gpu_gate] waiting for GPU {gpu} to become idle (external: {procs})",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(poll_s)


def query_host_memory() -> dict[str, Any]:
    """Read Linux MemAvailable, Cached, SwapUsed, and Normal-zone 2 MiB+ contiguous pages."""
    info: dict[str, Any] = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        kv: dict[str, int] = {}
        for line in meminfo.read_text(errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                kv[parts[0].rstrip(":")] = int(parts[1])
        if "MemTotal" in kv:
            info["mem_total_gib"] = round(kv["MemTotal"] / (1024 * 1024), 2)
        if "MemAvailable" in kv:
            info["mem_available_gib"] = round(kv["MemAvailable"] / (1024 * 1024), 2)
        if "Cached" in kv:
            info["page_cache_gib"] = round(kv["Cached"] / (1024 * 1024), 2)
        if "SwapTotal" in kv and "SwapFree" in kv:
            info["swap_used_gib"] = round((kv["SwapTotal"] - kv["SwapFree"]) / (1024 * 1024), 2)

    buddy = Path("/proc/buddyinfo")
    if buddy.is_file():
        try:
            page_kib = max(4, os.sysconf("SC_PAGESIZE") // 1024)
        except (AttributeError, ValueError, OSError):
            page_kib = 4
        info["page_size_kib"] = page_kib
        min_order_2m = 0
        while (page_kib << min_order_2m) < 2048:
            min_order_2m += 1
        order2m_plus_mib = 0.0
        for line in buddy.read_text(errors="replace").splitlines():
            if "Normal" not in line:
                continue
            nums = [int(t) for t in line.split() if t.isdigit()]
            for order in range(min_order_2m, len(nums)):
                order2m_plus_mib += nums[order] * (page_kib * (1 << order) / 1024.0)
        info["normal_2m_plus_gib"] = round(order2m_plus_mib / 1024.0, 2)
    return info


def query_gpu_telemetry(gpu: str = "0") -> dict[str, Any]:
    """Return current SM clock, mem clock, temp, power draw, VRAM, and host memory."""
    gpu_id = gpu.split(",")[0].strip() or "0"
    fields = "clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,memory.used"
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                gpu_id,
                f"--query-gpu={fields}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        proc = None

    out: dict[str, Any] = {"gpu": gpu_id}
    if proc is not None and proc.returncode == 0 and proc.stdout.strip():
        parts = [p.strip() for p in proc.stdout.splitlines()[0].split(",")]
        names = ("sm_mhz", "mem_mhz", "temp_c", "power_w", "power_limit_w", "mem_used_mib")
        for k, v in zip(names, parts):
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    host_mem = query_host_memory()
    if host_mem:
        out["host_memory"] = host_mem
    return out


# ---------------------------------------------------------------------------
# Scoring helpers for `kern bench` report JSON (p50 + p10)
# ---------------------------------------------------------------------------

def _percentile(samples: list[float], q: float) -> float:
    """Linear-interpolated percentile in [0, 100]."""
    ordered = sorted(float(x) for x in samples)
    if not ordered:
        raise ValueError("empty samples")
    if len(ordered) == 1:
        return ordered[0]
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def _scenario_id(sc: dict[str, Any], fallback: int) -> str:
    meta = sc.get("scenario")
    if isinstance(meta, dict) and meta.get("id") is not None:
        return str(meta["id"])
    return str(sc.get("id", fallback))


def _scenario_weight(sc: dict[str, Any]) -> float:
    meta = sc.get("scenario")
    if isinstance(meta, dict) and meta.get("weight") is not None:
        return float(meta["weight"])
    return float(sc.get("weight", 1.0))


def _scenario_p50_ms(sc: dict[str, Any]) -> float:
    graph = sc.get("graph")
    if isinstance(graph, dict):
        stats = graph.get("stats")
        if isinstance(stats, dict) and stats.get("p50") is not None:
            return float(stats["p50"]) / 1000.0
        if graph.get("samples_us"):
            return float(statistics.median(graph["samples_us"])) / 1000.0
    if "graph_us" in sc and isinstance(sc["graph_us"], dict):
        if "p50" in sc["graph_us"]:
            return float(sc["graph_us"]["p50"]) / 1000.0
        if "median" in sc["graph_us"]:
            return float(sc["graph_us"]["median"]) / 1000.0
    if "samples_us" in sc and sc["samples_us"]:
        return float(statistics.median(sc["samples_us"])) / 1000.0
    if "p50_us" in sc:
        return float(sc["p50_us"]) / 1000.0
    if "median_ms" in sc:
        return float(sc["median_ms"])
    raise ValueError(f"cannot extract median latency from scenario {_scenario_id(sc, 0)}")


def _scenario_p10_ms(sc: dict[str, Any]) -> float | None:
    graph = sc.get("graph")
    if isinstance(graph, dict):
        stats = graph.get("stats")
        if isinstance(stats, dict) and stats.get("p10") is not None:
            return float(stats["p10"]) / 1000.0
        if graph.get("samples_us"):
            return _percentile(graph["samples_us"], 10.0) / 1000.0
    if "graph_us" in sc and isinstance(sc["graph_us"], dict) and "p10" in sc["graph_us"]:
        return float(sc["graph_us"]["p10"]) / 1000.0
    if "samples_us" in sc and sc["samples_us"]:
        return _percentile(sc["samples_us"], 10.0) / 1000.0
    if "p10_us" in sc:
        return float(sc["p10_us"]) / 1000.0
    if "p10_ms" in sc:
        return float(sc["p10_ms"])
    return None


def _call_p50_us(op: dict[str, Any]) -> float | None:
    in_prog = op.get("in_program")
    if isinstance(in_prog, dict):
        stats = in_prog.get("stats")
        if isinstance(stats, dict) and stats.get("p50") is not None:
            return float(stats["p50"])
        if in_prog.get("samples_us"):
            return float(statistics.median(in_prog["samples_us"]))
        return None
    if "in_program" in op and in_prog is None:
        return None
    if "p50_us" in op:
        return float(op["p50_us"])
    if "median_us" in op:
        return float(op["median_us"])
    if isinstance(op.get("us"), dict) and "p50" in op["us"]:
        return float(op["us"]["p50"])
    return None


def _extract_scenarios(report: dict[str, Any]) -> list[dict[str, Any]]:
    if "scenarios" in report and isinstance(report["scenarios"], list):
        return report["scenarios"]
    if "ranks" in report and isinstance(report["ranks"], list) and report["ranks"]:
        return report["ranks"][0].get("scenarios", [])
    return []


def _dropped_count(report: dict[str, Any]) -> int:
    wk = report.get("workload")
    raw = wk.get("dropped") if isinstance(wk, dict) and "dropped" in wk else report.get("dropped", [])
    if isinstance(raw, list):
        return len(raw)
    return int(raw or 0)


def summarize_bench(report: dict[str, Any]) -> dict[str, Any]:
    raw_scenarios = _extract_scenarios(report)
    dropped = _dropped_count(report)

    by_id: dict[str, dict[str, Any]] = {}
    sm_clocks: list[float] = []
    temps: list[float] = []

    for idx, sc in enumerate(raw_scenarios):
        sid = _scenario_id(sc, idx)
        p50_ms = _scenario_p50_ms(sc)
        p10_ms = _scenario_p10_ms(sc)
        for t in (sc.get("telemetry_before"), sc.get("telemetry_after")):
            if isinstance(t, dict):
                if t.get("sm_mhz") is not None:
                    sm_clocks.append(float(t["sm_mhz"]))
                if t.get("temperature_c") is not None:
                    temps.append(float(t["temperature_c"]))
        prev = by_id.get(sid)
        if prev is None or p50_ms > prev["median_ms"]:
            by_id[sid] = {
                "sc": sc,
                "median_ms": p50_ms,
                "p10_ms": p10_ms,
                "weight": _scenario_weight(sc),
            }

    total_w = 0.0
    weighted_sum = 0.0
    weighted_p10_sum = 0.0
    p10_w = 0.0
    per_scenario: dict[str, dict[str, Any]] = {}
    op_weighted_ms: dict[str, float] = {}

    for sid, entry in by_id.items():
        sc = entry["sc"]
        med_ms = entry["median_ms"]
        p10_ms = entry["p10_ms"]
        w = entry["weight"]
        total_w += w
        weighted_sum += w * med_ms
        sc_summary: dict[str, Any] = {"median_ms": round(med_ms, 5), "weight": w}
        if p10_ms is not None:
            p10_w += w
            weighted_p10_sum += w * p10_ms
            sc_summary["p10_ms"] = round(p10_ms, 5)
        per_scenario[sid] = sc_summary

        ops = sc.get("calls") or sc.get("ops") or []
        if isinstance(ops, list):
            for op in ops:
                name = op.get("op") or op.get("name") or op.get("label")
                if not name:
                    continue
                op_us = _call_p50_us(op)
                if op_us is not None:
                    op_weighted_ms[name] = op_weighted_ms.get(name, 0.0) + w * (op_us / 1000.0)

    weighted_ms = (weighted_sum / total_w) if total_w > 0 else 0.0
    weighted_p10_ms = (weighted_p10_sum / p10_w) if p10_w > 0 else None
    total_op_ms = sum(op_weighted_ms.values()) or 1.0
    ranked_ops = [
        {
            "op": k,
            "weighted_ms": round(v / (total_w or 1.0), 5),
            "share_pct": round(100.0 * v / total_op_ms, 2),
        }
        for k, v in sorted(op_weighted_ms.items(), key=lambda kv: kv[1], reverse=True)
    ]

    clock_drift_pct = 0.0
    if len(sm_clocks) >= 2 and max(sm_clocks) > 0:
        clock_drift_pct = 100.0 * (max(sm_clocks) - min(sm_clocks)) / max(sm_clocks)

    return {
        "weighted_ms": round(weighted_ms, 5),
        "weighted_p10_ms": round(weighted_p10_ms, 5) if weighted_p10_ms is not None else None,
        "scenario_count": len(by_id),
        "dropped_count": dropped,
        "per_scenario": per_scenario,
        "ops": ranked_ops,
        "telemetry": {
            "sm_mhz_min": min(sm_clocks) if sm_clocks else None,
            "sm_mhz_max": max(sm_clocks) if sm_clocks else None,
            "clock_drift_pct": round(clock_drift_pct, 2),
            "temp_c_min": min(temps) if temps else None,
            "temp_c_max": max(temps) if temps else None,
        },
    }


def _per_scenario_deltas(
    sum_a: list[dict[str, Any]],
    sum_b: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    sc_ids: set[str] = set()
    for s in sum_a + sum_b:
        sc_ids.update(s["per_scenario"].keys())
    deltas: dict[str, dict[str, float]] = {}
    for sid in sorted(sc_ids):
        vals_a = [s["per_scenario"][sid]["median_ms"] for s in sum_a if sid in s["per_scenario"]]
        vals_b = [s["per_scenario"][sid]["median_ms"] for s in sum_b if sid in s["per_scenario"]]
        if not vals_a or not vals_b:
            continue
        med_a = statistics.median(vals_a)
        med_b = statistics.median(vals_b)
        if med_a <= 0:
            continue
        entry: dict[str, float] = {
            "a_median_ms": round(med_a, 5),
            "b_median_ms": round(med_b, 5),
            "delta_pct": round(100.0 * (med_b - med_a) / med_a, 3),
        }
        p10_a = [
            s["per_scenario"][sid]["p10_ms"]
            for s in sum_a
            if sid in s["per_scenario"] and "p10_ms" in s["per_scenario"][sid]
        ]
        p10_b = [
            s["per_scenario"][sid]["p10_ms"]
            for s in sum_b
            if sid in s["per_scenario"] and "p10_ms" in s["per_scenario"][sid]
        ]
        if p10_a and p10_b and statistics.median(p10_a) > 0:
            mp10_a = statistics.median(p10_a)
            mp10_b = statistics.median(p10_b)
            entry["a_p10_ms"] = round(mp10_a, 5)
            entry["b_p10_ms"] = round(mp10_b, 5)
            entry["delta_p10_pct"] = round(100.0 * (mp10_b - mp10_a) / mp10_a, 3)
        deltas[sid] = entry
    return deltas


def compare_ab_runs(
    a_reports: list[dict[str, Any]],
    b_reports: list[dict[str, Any]],
    *,
    guard_a: list[dict[str, Any]] | None = None,
    guard_b: list[dict[str, Any]] | None = None,
    gain_threshold_pct: float = -0.5,
    guard_max_regress_pct: float = 2.0,
    max_clock_drift_pct: float = 6.0,
) -> dict[str, Any]:
    sum_a = [summarize_bench(r) for r in a_reports]
    sum_b = [summarize_bench(r) for r in b_reports]

    a_med = statistics.median(s["weighted_ms"] for s in sum_a)
    b_med = statistics.median(s["weighted_ms"] for s in sum_b)
    delta_pct = (100.0 * (b_med - a_med) / a_med) if a_med > 0 else 0.0

    a_p10_vals = [s["weighted_p10_ms"] for s in sum_a if s["weighted_p10_ms"] is not None]
    b_p10_vals = [s["weighted_p10_ms"] for s in sum_b if s["weighted_p10_ms"] is not None]
    a_p10 = statistics.median(a_p10_vals) if a_p10_vals else None
    b_p10 = statistics.median(b_p10_vals) if b_p10_vals else None
    delta_p10_pct = (
        round(100.0 * (b_p10 - a_p10) / a_p10, 3)
        if (a_p10 is not None and b_p10 is not None and a_p10 > 0)
        else None
    )

    pair_deltas = [
        round(100.0 * (sb["weighted_ms"] - sa["weighted_ms"]) / sa["weighted_ms"], 3)
        if sa["weighted_ms"] > 0
        else 0.0
        for sa, sb in zip(sum_a, sum_b)
    ]

    scenario_deltas = _per_scenario_deltas(sum_a, sum_b)
    dropped = max(s["dropped_count"] for s in sum_b)
    max_drift = max([s["telemetry"]["clock_drift_pct"] for s in sum_a + sum_b] or [0.0])

    guard_deltas: dict[str, float] = {}
    guard_worst_pct = 0.0
    guard_worst_id = ""
    if guard_a and guard_b:
        ga = [summarize_bench(r) for r in guard_a]
        gb = [summarize_bench(r) for r in guard_b]
        dropped = max(dropped, max(s["dropped_count"] for s in gb))
        g_detail = _per_scenario_deltas(ga, gb)
        for sid, info in g_detail.items():
            d = info["delta_pct"]
            guard_deltas[sid] = d
            if d > guard_worst_pct:
                guard_worst_pct = d
                guard_worst_id = sid

    reasons: list[str] = []
    if dropped > 0:
        reasons.append(f"dropped_scenarios={dropped}")
    if delta_pct > gain_threshold_pct:
        reasons.append(f"delta {delta_pct:+.3f}% did not beat gate {gain_threshold_pct:+.3f}%")
    if guard_deltas and guard_worst_pct > guard_max_regress_pct:
        reasons.append(
            f"guard {guard_worst_id} regressed {guard_worst_pct:+.3f}% (> +{guard_max_regress_pct:.2f}%)"
        )

    telemetry_ok = max_drift <= max_clock_drift_pct
    if len(pair_deltas) >= 2 and delta_pct <= gain_threshold_pct and any(d > 0 for d in pair_deltas):
        reasons.append(f"inconsistent_pairs ({pair_deltas})")

    win = len(reasons) == 0
    return {
        "win": win,
        "a_median_ms": round(a_med, 5),
        "b_median_ms": round(b_med, 5),
        "delta_pct": round(delta_pct, 3),
        "a_p10_ms": round(a_p10, 5) if a_p10 is not None else None,
        "b_p10_ms": round(b_p10, 5) if b_p10 is not None else None,
        "delta_p10_pct": delta_p10_pct,
        "pair_deltas_pct": pair_deltas,
        "scenario_deltas": scenario_deltas,
        "guard_worst_pct": round(guard_worst_pct, 3),
        "guard_worst_scenario": guard_worst_id,
        "guard_deltas_pct": guard_deltas,
        "dropped": dropped,
        "max_clock_drift_pct": round(max_drift, 2),
        "telemetry_ok": telemetry_ok,
        "reason": "pass" if win else "; ".join(reasons),
    }


# ---------------------------------------------------------------------------
# e2e-logits parser and runners
# ---------------------------------------------------------------------------

def parse_e2e_log(text: str) -> dict[str, Any]:
    """Parse structured metrics from `kern test e2e-logits` stdout/stderr."""
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
    res: dict[str, Any] = {
        "pass_line": False,
        "positions": None,
        "mean_kl": None,
        "median_kl": None,
        "p99_kl": None,
        "flips": 0,
        "regret_05": 0,
        "regret_10": 0,
        "regret_20": 0,
        "max_regret": 0.0,
    }
    m = re.search(r"^(PASS|FAIL)\s+mean\s+KL\s+([0-9.eE+-]+)", clean, re.MULTILINE)
    if m:
        res["pass_line"] = m.group(1) == "PASS"
        res["mean_kl"] = float(m.group(2))
    else:
        m2 = re.search(r"mean[\s_]+kl\s*[=:]?\s*([0-9.eE+-]+)", clean, re.IGNORECASE)
        if m2:
            try:
                res["mean_kl"] = float(m2.group(1))
            except ValueError:
                pass
    m = re.search(r"over\s+(\d+)\s+scored\s+position", clean)
    if m:
        res["positions"] = int(m.group(1))
    m = re.search(r"kl\s+median\s+([0-9.eE+-]+)\s+·\s+p99\s+([0-9.eE+-]+)", clean)
    if m:
        res["median_kl"] = float(m.group(1))
        res["p99_kl"] = float(m.group(2))
    m = re.search(r"flips\s+(\d+)\s+flip", clean)
    if m:
        res["flips"] = int(m.group(1))
    m = re.search(
        r"by regret in nats:\s*(\d+)\s*(?:≥|>=)\s*0\.5\s*·\s*(\d+)\s*(?:≥|>=)\s*1(?:\.0)?\s*·\s*(\d+)\s*(?:≥|>=)\s*2(?:\.0)?\s*·\s*most\s+([0-9.eE+-]+)",
        clean,
    )
    if m:
        res["regret_05"] = int(m.group(1))
        res["regret_10"] = int(m.group(2))
        res["regret_20"] = int(m.group(3))
        res["max_regret"] = float(m.group(4))
    return res


def _bundle_paths(bundle: Path) -> tuple[Path, Path]:
    if bundle.is_file():
        return bundle, bundle.parent / "kernels"
    manifest = bundle / "model.json"
    if not manifest.is_file():
        jsons = sorted(bundle.glob("*.json"))
        manifest = next(
            (j for j in jsons if j.name not in ("bench.json", "build_index.json")),
            manifest,
        )
    return manifest, bundle / "kernels"


def _resolve_manifest_and_kernels(bundle: Path, explicit_kernels: str = "") -> tuple[Path, Path]:
    mf, kdir = _bundle_paths(bundle)
    if explicit_kernels:
        kdir = Path(explicit_kernels)
    return mf, kdir


def run_e2e_smoke(
    *,
    kern_bin: str,
    cand_bundle: Path,
    cand_kernels: str = "",
    weights: list[str],
    reference_parquet: Path,
    gpu: str,
    lock_path: Path,
    out_prefix: Path,
    kl_limit: float | None = None,
    median_kl_limit: float | None = None,
    max_regret_05: int | None = None,
    max_regret_10: int | None = None,
    max_regret_20: int | None = None,
    check_idle: bool = True,
    timeout_s: int = 2400,
    wait_timeout_s: float | None = None,
) -> dict[str, Any]:
    cand_mf, cand_k = _resolve_manifest_and_kernels(cand_bundle, cand_kernels)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_parquet = out_prefix.with_suffix(".parquet")
    out_log = out_prefix.with_suffix(".log")
    cmd = [
        kern_bin,
        "test",
        "e2e-logits",
        "--manifest", str(cand_mf),
        "--kernels", str(cand_k),
        "--reference", str(reference_parquet),
        "--gpu", gpu,
        "--out", str(out_parquet),
    ]
    for w in weights:
        cmd.extend(["--weights", w])
    if kl_limit is not None:
        cmd.extend(["--kl", str(kl_limit)])

    with gpu_lease(lock_path, gpu=gpu, wait_timeout_s=wait_timeout_s):
        if check_idle:
            wait_gpu_idle(gpu)
        with out_log.open("w") as logf:
            rc = run_with_timeout(cmd, timeout_s=timeout_s, stdout=logf, stderr=subprocess.STDOUT)

    metrics = (
        parse_e2e_log(out_log.read_text(errors="replace"))
        if out_log.is_file()
        else parse_e2e_log("")
    )
    guardrail_failures: list[str] = []
    if rc != 0:
        if metrics["mean_kl"] is not None:
            guardrail_failures.append(f"e2e_rc={rc}, mean_kl={metrics['mean_kl']:.3e}")
        else:
            guardrail_failures.append(f"e2e_rc={rc}")
    if median_kl_limit is not None:
        if metrics["median_kl"] is None or metrics["median_kl"] > median_kl_limit:
            guardrail_failures.append(f"median_kl={metrics['median_kl']} > {median_kl_limit}")
    if max_regret_05 is not None and metrics["regret_05"] > max_regret_05:
        guardrail_failures.append(f"regret>=0.5={metrics['regret_05']} > {max_regret_05}")
    if max_regret_10 is not None and metrics["regret_10"] > max_regret_10:
        guardrail_failures.append(f"regret>=1.0={metrics['regret_10']} > {max_regret_10}")
    if max_regret_20 is not None and metrics["regret_20"] > max_regret_20:
        guardrail_failures.append(f"regret>=2.0={metrics['regret_20']} > {max_regret_20}")

    return {
        "rc": rc,
        "pass": rc == 0 and len(guardrail_failures) == 0,
        "positions": metrics["positions"],
        "kl_mean": metrics["mean_kl"],
        "median_kl": metrics["median_kl"],
        "p99_kl": metrics["p99_kl"],
        "flips": metrics["flips"],
        "regret_05": metrics["regret_05"],
        "regret_10": metrics["regret_10"],
        "regret_20": metrics["regret_20"],
        "max_regret": metrics["max_regret"],
        "guardrail_failures": guardrail_failures,
        "out_parquet": str(out_parquet),
        "out_log": str(out_log),
    }


def _run_one_bench(
    *,
    kern_bin: str,
    manifest: Path,
    kernels: Path,
    workload: Path,
    weights: list[str],
    tokenizer: str,
    gpu: str,
    out_json: Path,
    timeout_s: int,
) -> dict[str, Any]:
    cmd = [
        kern_bin,
        "bench",
        "--manifest", str(manifest),
        "--kernels", str(kernels),
        "--workload", str(workload),
        "--gpu", gpu,
        "--out", str(out_json),
    ]
    for w in weights:
        cmd.extend(["--weights", w])
    if tokenizer:
        cmd.extend(["--tokenizer", tokenizer])

    out_log = out_json.with_suffix(".log")
    with out_log.open("w") as logf:
        rc = run_with_timeout(cmd, timeout_s=timeout_s, stdout=logf, stderr=subprocess.STDOUT)
    if rc != 0:
        raise RuntimeError(f"kern bench failed (rc={rc}) for {manifest} on {workload} (see {out_log})")
    return json.loads(out_json.read_text())


def run_ab(
    *,
    kern_bin: str,
    base_bundle: Path,
    cand_bundle: Path,
    base_kernels: str = "",
    cand_kernels: str = "",
    workload: Path,
    guard_workload: Path | None,
    weights: list[str],
    tokenizer: str,
    gpu: str,
    lock_path: Path,
    out_dir: Path,
    pairs: int = 2,
    prewarm: bool = True,
    gain_threshold_pct: float = -0.5,
    guard_max_regress_pct: float = 2.0,
    check_idle: bool = True,
    timeout_s: int = 900,
    wait_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Run thermal-prewarmed interleaved ABBA benchmark under one GPU lease."""
    base_mf, base_k = _resolve_manifest_and_kernels(base_bundle, base_kernels)
    cand_mf, cand_k = _resolve_manifest_and_kernels(cand_bundle, cand_kernels)
    out_dir.mkdir(parents=True, exist_ok=True)
    a_reports: list[dict[str, Any]] = []
    b_reports: list[dict[str, Any]] = []
    ga_reports: list[dict[str, Any]] = []
    gb_reports: list[dict[str, Any]] = []

    with gpu_lease(lock_path, gpu=gpu, wait_timeout_s=wait_timeout_s):
        if check_idle:
            wait_gpu_idle(gpu)
        pre_telemetry = query_gpu_telemetry(gpu)
        if guard_workload is not None:
            hm = pre_telemetry.get("host_memory") if isinstance(pre_telemetry, dict) else None
            if (
                isinstance(hm, dict)
                and isinstance(hm.get("normal_2m_plus_gib"), (int, float))
                and hm["normal_2m_plus_gib"] < 2.0
            ):
                print(
                    f"[gpu_gate] WARNING: low contiguous 2 MiB host memory ({hm['normal_2m_plus_gib']:.2f} GiB free, "
                    f"page_cache={hm.get('page_cache_gib')} GiB, swap={hm.get('swap_used_gib')} GiB); "
                    "large-KV guard benchmarks on unified memory may experience TLB thrashing.",
                    file=sys.stderr,
                    flush=True,
                )
        if prewarm:
            _run_one_bench(
                kern_bin=kern_bin,
                manifest=base_mf,
                kernels=base_k,
                workload=workload,
                weights=weights,
                tokenizer=tokenizer,
                gpu=gpu,
                out_json=out_dir / "prewarm.json",
                timeout_s=timeout_s,
            )

        for p in range(pairs):
            order = (
                [("a", base_mf, base_k), ("b", cand_mf, cand_k)]
                if (p % 2 == 0)
                else [("b", cand_mf, cand_k), ("a", base_mf, base_k)]
            )
            for tag, mf, kdir in order:
                rep = _run_one_bench(
                    kern_bin=kern_bin,
                    manifest=mf,
                    kernels=kdir,
                    workload=workload,
                    weights=weights,
                    tokenizer=tokenizer,
                    gpu=gpu,
                    out_json=out_dir / f"{tag}-{p}.json",
                    timeout_s=timeout_s,
                )
                (a_reports if tag == "a" else b_reports).append(rep)

                if guard_workload is not None:
                    grep = _run_one_bench(
                        kern_bin=kern_bin,
                        manifest=mf,
                        kernels=kdir,
                        workload=guard_workload,
                        weights=weights,
                        tokenizer=tokenizer,
                        gpu=gpu,
                        out_json=out_dir / f"guard-{tag}-{p}.json",
                        timeout_s=timeout_s,
                    )
                    (ga_reports if tag == "a" else gb_reports).append(grep)

        post_telemetry = query_gpu_telemetry(gpu)

    verdict = compare_ab_runs(
        a_reports,
        b_reports,
        guard_a=ga_reports or None,
        guard_b=gb_reports or None,
        gain_threshold_pct=gain_threshold_pct,
        guard_max_regress_pct=guard_max_regress_pct,
    )
    verdict["pairs"] = pairs
    verdict["prewarm"] = prewarm
    verdict["pre_telemetry"] = pre_telemetry
    verdict["post_telemetry"] = post_telemetry
    (out_dir / "ab_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    return verdict


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_lock_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gpu", default="0", help="GPU index or comma list (default: 0)")
    parser.add_argument(
        "--lock",
        default="",
        help="Explicit lockfile path (default: <main-repo>/.kern/explore/gpu<id>.lock)",
    )
    parser.add_argument(
        "--repo",
        default="",
        help="Main repository root override for default lock resolution",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=None,
        help=f"Max seconds to wait for lock acquisition before exiting {LOCK_BUSY_EXIT_CODE}",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_run = sub.add_parser("run", help="Run a GPU command under the shared explore lock")
    _add_lock_args(sp_run)
    sp_run.add_argument("--set-cuda-visible", action="store_true", help="Export CUDA_VISIBLE_DEVICES=<gpu>")
    sp_run.add_argument("--wait-idle", action="store_true", help="Wait for external GPU compute processes to exit")
    sp_run.add_argument("--idle-timeout", type=int, default=120, help="Seconds to wait for GPU idle")
    sp_run.add_argument("--timeout", type=int, default=3600, help="Hard command timeout in seconds")
    sp_run.add_argument(
        "--peek",
        action="store_true",
        help=f"Non-blocking check whether the lock is held (0=free, {LOCK_BUSY_EXIT_CODE}=busy)",
    )
    sp_run.add_argument("argv", nargs=argparse.REMAINDER)

    sp_idle = sub.add_parser("idle", help="Check or wait for GPU compute-app idleness")
    sp_idle.add_argument("--gpu", default="0")
    sp_idle.add_argument("--wait", action="store_true")
    sp_idle.add_argument("--timeout", type=int, default=120)

    sp_tel = sub.add_parser("telemetry", help="Print GPU & host memory telemetry JSON")
    sp_tel.add_argument("--gpu", default="0")

    sp_score = sub.add_parser("score", help="Score a kern bench JSON report (p50 & p10)")
    sp_score.add_argument("bench_json")
    sp_score.add_argument("--top-ops", type=int, default=15)
    sp_score.add_argument("--json", action="store_true", dest="as_json")

    sp_e2e = sub.add_parser("e2e-smoke", help="Run kern test e2e-logits against frozen anchor")
    _add_lock_args(sp_e2e)
    sp_e2e.add_argument("--cand", required=True, help="Candidate bundle dir or manifest JSON")
    sp_e2e.add_argument("--cand-kernels", default="", help="Optional explicit kernels dir for --cand")
    sp_e2e.add_argument("--weights", action="append", required=True)
    sp_e2e.add_argument("--reference", required=True)
    sp_e2e.add_argument("--out", required=True)
    sp_e2e.add_argument("--kl", type=float, default=None)
    sp_e2e.add_argument("--median-kl", type=float, default=None)
    sp_e2e.add_argument("--max-regret-05", type=int, default=None)
    sp_e2e.add_argument("--max-regret-10", type=int, default=None)
    sp_e2e.add_argument("--max-regret-20", type=int, default=None)
    sp_e2e.add_argument("--allow-busy-gpu", action="store_true")
    sp_e2e.add_argument("--timeout", type=int, default=2400)
    sp_e2e.add_argument("--kern-bin", default="")

    sp_ab = sub.add_parser("ab", help="Run thermal-prewarmed interleaved ABBA benchmark")
    _add_lock_args(sp_ab)
    sp_ab.add_argument("--base", required=True, help="Baseline bundle dir or manifest JSON")
    sp_ab.add_argument("--cand", required=True, help="Candidate bundle dir or manifest JSON")
    sp_ab.add_argument("--base-kernels", default="", help="Optional explicit kernels dir for --base")
    sp_ab.add_argument("--cand-kernels", default="", help="Optional explicit kernels dir for --cand")
    sp_ab.add_argument("--workload", required=True)
    sp_ab.add_argument("--guard", default="")
    sp_ab.add_argument("--weights", action="append", required=True)
    sp_ab.add_argument("--tokenizer", default="")
    sp_ab.add_argument("--out-dir", required=True)
    sp_ab.add_argument("--pairs", type=int, default=2)
    sp_ab.add_argument("--no-prewarm", action="store_true")
    sp_ab.add_argument("--gain-threshold", type=float, default=-0.5)
    sp_ab.add_argument("--guard-max-regress", type=float, default=2.0)
    sp_ab.add_argument("--allow-busy-gpu", action="store_true")
    sp_ab.add_argument("--timeout", type=int, default=900)
    sp_ab.add_argument("--kern-bin", default="")

    args = ap.parse_args()

    if args.cmd == "telemetry":
        print(json.dumps(query_gpu_telemetry(args.gpu), indent=2))
        return

    if args.cmd == "idle":
        if args.wait:
            try:
                wait_gpu_idle(args.gpu, timeout_s=args.timeout)
            except RuntimeError as exc:
                print(str(exc), file=sys.stderr)
                sys.exit(1)
            print(json.dumps({"gpu": args.gpu, "idle": True, "processes": []}))
            return
        procs = query_compute_apps(args.gpu)
        print(json.dumps({"gpu": args.gpu, "idle": len(procs) == 0, "processes": procs}))
        sys.exit(0 if not procs else 1)

    if args.cmd == "score":
        try:
            s = summarize_bench(json.loads(Path(args.bench_json).read_text()))
        except (OSError, ValueError) as exc:
            print(f"[gpu_gate] failed to score {args.bench_json}: {exc}", file=sys.stderr)
            sys.exit(1)
        if args.as_json:
            print(json.dumps(s, indent=2))
        else:
            p10_str = f"  weighted_p10_ms: {s['weighted_p10_ms']:.4f}" if s["weighted_p10_ms"] is not None else ""
            print(
                f"weighted_ms: {s['weighted_ms']:.4f}{p10_str}  "
                f"scenarios: {s['scenario_count']}  dropped: {s['dropped_count']}"
            )
            print(f"telemetry: {s['telemetry']}")
            for op in s["ops"][: args.top_ops]:
                print(f"  {op['share_pct']:6.2f}%  {op['weighted_ms']:9.4f} ms  {op['op']}")
        return

    lock_path = resolve_lock_path(args.lock, gpu=args.gpu, repo=args.repo)

    if args.cmd == "run":
        if args.peek:
            busy = peek_lock(lock_path)
            print(json.dumps({"lock": str(lock_path), "busy": busy}))
            sys.exit(LOCK_BUSY_EXIT_CODE if busy else 0)
        argv = list(args.argv)
        if argv and argv[0] == "--":
            argv = argv[1:]
        if not argv:
            ap.error("provide command after --")
        try:
            with gpu_lease(
                lock_path,
                gpu=args.gpu,
                set_cuda_visible=args.set_cuda_visible,
                wait_timeout_s=args.wait_timeout,
            ):
                if args.wait_idle:
                    wait_gpu_idle(args.gpu, timeout_s=args.idle_timeout)
                rc = run_with_timeout(argv, timeout_s=args.timeout)
        except LockTimeoutError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(LOCK_BUSY_EXIT_CODE)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
        sys.exit(rc)

    kern_bin = resolve_kern_bin(args.kern_bin, Path(args.repo) if args.repo else None)

    if args.cmd == "e2e-smoke":
        try:
            res = run_e2e_smoke(
                kern_bin=kern_bin,
                cand_bundle=Path(args.cand),
                cand_kernels=args.cand_kernels,
                weights=args.weights,
                reference_parquet=Path(args.reference),
                gpu=args.gpu,
                lock_path=lock_path,
                out_prefix=Path(args.out),
                kl_limit=args.kl,
                median_kl_limit=args.median_kl,
                max_regret_05=args.max_regret_05,
                max_regret_10=args.max_regret_10,
                max_regret_20=args.max_regret_20,
                check_idle=not args.allow_busy_gpu,
                timeout_s=args.timeout,
                wait_timeout_s=args.wait_timeout,
            )
        except LockTimeoutError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(LOCK_BUSY_EXIT_CODE)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["pass"] else (res["rc"] or 1))

    if args.cmd == "ab":
        try:
            verdict = run_ab(
                kern_bin=kern_bin,
                base_bundle=Path(args.base),
                cand_bundle=Path(args.cand),
                base_kernels=args.base_kernels,
                cand_kernels=args.cand_kernels,
                workload=Path(args.workload),
                guard_workload=Path(args.guard) if args.guard else None,
                weights=args.weights,
                tokenizer=args.tokenizer,
                gpu=args.gpu,
                lock_path=lock_path,
                out_dir=Path(args.out_dir),
                pairs=args.pairs,
                prewarm=not args.no_prewarm,
                gain_threshold_pct=args.gain_threshold,
                guard_max_regress_pct=args.guard_max_regress,
                check_idle=not args.allow_busy_gpu,
                timeout_s=args.timeout,
                wait_timeout_s=args.wait_timeout,
            )
        except LockTimeoutError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(LOCK_BUSY_EXIT_CODE)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
        print(json.dumps(verdict, indent=2))
        sys.exit(0 if verdict["win"] else 1)


if __name__ == "__main__":
    main()
