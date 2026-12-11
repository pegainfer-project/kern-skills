#!/usr/bin/env python3
"""Unified evaluation & scoring gates for kern-optimize.

Provides:
  - `score`: weighted workload cost & per-op share from `kern bench` JSON.
  - `check`: span-level `kern test` with repeatable `--kernels` (base + candidate).
  - `e2e-smoke`: anti-drift `kern test e2e-logits` gate against frozen anchor parquet,
                 with structured KL / median / regret parsing and optional guardrails.
  - `ab`: thermal-prewarmed interleaved ABBA `kern bench` over primary workload + guard,
          checking external GPU idle state, SM clock/temp telemetry, and regression gates.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from gpu_lock import LOCK_BUSY_EXIT_CODE, LockTimeoutError, gpu_lease, query_gpu_telemetry, run_with_timeout, wait_gpu_idle  # noqa: E402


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
    base = (repo or Path.cwd()).resolve()
    sibling = base.parent / "kern" / "target" / "release" / "kern"
    if sibling.is_file():
        return str(sibling)
    return "kern"


# ---------------------------------------------------------------------------
# Scoring helpers for `kern bench` report JSON (schema v5)
# ---------------------------------------------------------------------------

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


def _scenario_median_ms(sc: dict[str, Any]) -> float:
    # Native `kern bench` schema v5: sc["graph"]["stats"]["p50"] / sc["graph"]["samples_us"]
    graph = sc.get("graph")
    if isinstance(graph, dict):
        stats = graph.get("stats")
        if isinstance(stats, dict) and stats.get("p50") is not None:
            return float(stats["p50"]) / 1000.0
        if graph.get("samples_us"):
            return float(statistics.median(graph["samples_us"])) / 1000.0
    # Fallback flat schemas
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


def _call_p50_us(op: dict[str, Any]) -> float | None:
    # Native `kern bench` schema v5: call["in_program"]["stats"]["p50"] (null when inactive)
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

    # Group by scenario id and pick slowest rank for multi-rank reports (avoids double-counting).
    by_id: dict[str, dict[str, Any]] = {}
    sm_clocks: list[float] = []
    temps: list[float] = []

    for idx, sc in enumerate(raw_scenarios):
        sid = _scenario_id(sc, idx)
        med_ms = _scenario_median_ms(sc)
        for t in (sc.get("telemetry_before"), sc.get("telemetry_after")):
            if isinstance(t, dict):
                if t.get("sm_mhz") is not None:
                    sm_clocks.append(float(t["sm_mhz"]))
                if t.get("temperature_c") is not None:
                    temps.append(float(t["temperature_c"]))
        prev = by_id.get(sid)
        if prev is None or med_ms > prev["median_ms"]:
            by_id[sid] = {"sc": sc, "median_ms": med_ms, "weight": _scenario_weight(sc)}

    total_w = 0.0
    weighted_sum = 0.0
    per_scenario: dict[str, dict[str, Any]] = {}
    op_weighted_ms: dict[str, float] = {}

    for sid, entry in by_id.items():
        sc = entry["sc"]
        med_ms = entry["median_ms"]
        w = entry["weight"]
        total_w += w
        weighted_sum += w * med_ms
        per_scenario[sid] = {"median_ms": round(med_ms, 5), "weight": w}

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

    pair_deltas = [
        round(100.0 * (sb["weighted_ms"] - sa["weighted_ms"]) / sa["weighted_ms"], 3)
        if sa["weighted_ms"] > 0
        else 0.0
        for sa, sb in zip(sum_a, sum_b)
    ]

    dropped = max(s["dropped_count"] for s in sum_b)
    max_drift = max(
        [s["telemetry"]["clock_drift_pct"] for s in sum_a + sum_b] or [0.0]
    )

    guard_deltas: dict[str, float] = {}
    guard_worst_pct = 0.0
    guard_worst_id = ""
    if guard_a and guard_b:
        ga = [summarize_bench(r) for r in guard_a]
        gb = [summarize_bench(r) for r in guard_b]
        dropped = max(dropped, max(s["dropped_count"] for s in gb))
        sc_ids = set()
        for s in ga + gb:
            sc_ids.update(s["per_scenario"].keys())
        for sid in sorted(sc_ids):
            vals_a = [s["per_scenario"][sid]["median_ms"] for s in ga if sid in s["per_scenario"]]
            vals_b = [s["per_scenario"][sid]["median_ms"] for s in gb if sid in s["per_scenario"]]
            if vals_a and vals_b and statistics.median(vals_a) > 0:
                d = 100.0 * (statistics.median(vals_b) - statistics.median(vals_a)) / statistics.median(vals_a)
                guard_deltas[sid] = round(d, 3)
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

    # Require pair sign agreement for pairs >= 2 (catches cold-vs-hot skew).
    telemetry_ok = max_drift <= max_clock_drift_pct
    if len(pair_deltas) >= 2 and delta_pct <= gain_threshold_pct and any(d > 0 for d in pair_deltas):
        reasons.append(f"inconsistent_pairs ({pair_deltas})")

    win = len(reasons) == 0
    return {
        "win": win,
        "a_median_ms": round(a_med, 5),
        "b_median_ms": round(b_med, 5),
        "delta_pct": round(delta_pct, 3),
        "pair_deltas_pct": pair_deltas,
        "guard_worst_pct": round(guard_worst_pct, 3),
        "guard_worst_scenario": guard_worst_id,
        "guard_deltas_pct": guard_deltas,
        "dropped": dropped,
        "max_clock_drift_pct": round(max_drift, 2),
        "telemetry_ok": telemetry_ok,
        "reason": "pass" if win else "; ".join(reasons),
    }


# ---------------------------------------------------------------------------
# Subcommand runners & e2e-logits parser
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
    manifest = bundle / "model.json"
    if not manifest.is_file():
        jsons = sorted(bundle.glob("*.json"))
        manifest = next((j for j in jsons if j.name not in ("bench.json", "build_index.json")), manifest)
    kernels = bundle / "kernels"
    return manifest, kernels


def run_kern_check(
    *,
    kern_bin: str,
    base_bundle: Path,
    cand_bundle: Path,
    weights: list[str],
    tokenizer: str,
    gpu: str,
    capacity: int,
    lock_path: Path,
    out_prefix: Path,
    no_sweep: bool = False,
    timeout_s: int = 1800,
    wait_timeout_s: float | None = None,
) -> dict[str, Any]:
    base_mf, base_k = _bundle_paths(base_bundle)
    cand_mf, cand_k = _bundle_paths(cand_bundle)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    out_json = out_prefix.with_suffix(".json")
    out_log = out_prefix.with_suffix(".log")
    cmd = [
        kern_bin,
        "test",
        "--capacity", str(capacity),
        "--reference", str(base_mf),
        "--manifest", str(cand_mf),
        "--kernels", str(base_k),
        "--kernels", str(cand_k),
        "--gpu", gpu,
        "--out", str(out_json),
    ]
    for w in weights:
        cmd.extend(["--weights", w])
    if tokenizer:
        cmd.extend(["--tokenizer", tokenizer])
    if no_sweep:
        cmd.append("--no-sweep")

    with gpu_lease(lock_path, gpu=gpu, wait_timeout_s=wait_timeout_s):
        with out_log.open("w") as logf:
            rc = run_with_timeout(cmd, timeout_s=timeout_s, stdout=logf, stderr=subprocess.STDOUT)
    return {
        "rc": rc,
        "pass": rc == 0,
        "out_json": str(out_json),
        "out_log": str(out_log),
    }


def run_e2e_smoke(
    *,
    kern_bin: str,
    cand_bundle: Path,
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
    cand_mf, cand_k = _bundle_paths(cand_bundle)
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

    metrics = parse_e2e_log(out_log.read_text(errors="replace")) if out_log.is_file() else parse_e2e_log("")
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
    bundle: Path,
    workload: Path,
    weights: list[str],
    tokenizer: str,
    gpu: str,
    out_json: Path,
    timeout_s: int,
) -> dict[str, Any]:
    mf, kdir = _bundle_paths(bundle)
    cmd = [
        kern_bin,
        "bench",
        "--manifest", str(mf),
        "--kernels", str(kdir),
        "--workload", str(workload),
        "--gpu", gpu,
        "--out", str(out_json),
    ]
    for w in weights:
        cmd.extend(["--weights", w])
    if tokenizer:
        cmd.extend(["--tokenizer", tokenizer])

    rc = run_with_timeout(cmd, timeout_s=timeout_s)
    if rc != 0:
        raise RuntimeError(f"kern bench failed (rc={rc}) for {bundle} on {workload}")
    return json.loads(out_json.read_text())


def run_ab(
    *,
    kern_bin: str,
    base_bundle: Path,
    cand_bundle: Path,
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
            if isinstance(hm, dict) and isinstance(hm.get("normal_2m_plus_gib"), (int, float)) and hm["normal_2m_plus_gib"] < 2.0:
                print(
                    f"[eval_gate] WARNING: low contiguous 2 MiB host memory ({hm['normal_2m_plus_gib']:.2f} GiB free, "
                    f"page_cache={hm.get('page_cache_gib')} GiB, swap={hm.get('swap_used_gib')} GiB); "
                    "large-KV guard benchmarks on unified memory may experience TLB thrashing.",
                    file=sys.stderr,
                    flush=True,
                )
        if prewarm:
            # One short throwaway run on base to bring GPU clocks/temperature to steady state.
            _run_one_bench(
                kern_bin=kern_bin,
                bundle=base_bundle,
                workload=workload,
                weights=weights,
                tokenizer=tokenizer,
                gpu=gpu,
                out_json=out_dir / "prewarm.json",
                timeout_s=timeout_s,
            )

        for p in range(pairs):
            # Interleave A B, then B A (ABBA) to cancel linear thermal drift.
            order = [("a", base_bundle), ("b", cand_bundle)] if (p % 2 == 0) else [("b", cand_bundle), ("a", base_bundle)]
            for tag, bnd in order:
                rep = _run_one_bench(
                    kern_bin=kern_bin,
                    bundle=bnd,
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
                        bundle=bnd,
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

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_score = sub.add_parser("score", help="Score a kern bench JSON report")
    sp_score.add_argument("bench_json")
    sp_score.add_argument("--top-ops", type=int, default=15)
    sp_score.add_argument("--json", action="store_true", dest="as_json")

    sp_check = sub.add_parser("check", help="Run kern test comparing base and candidate bundles")
    sp_check.add_argument("--base", required=True)
    sp_check.add_argument("--cand", required=True)
    sp_check.add_argument("--weights", action="append", required=True)
    sp_check.add_argument("--tokenizer", default="")
    sp_check.add_argument("--gpu", default="0")
    sp_check.add_argument("--capacity", type=int, default=8192)
    sp_check.add_argument("--lock", required=True)
    sp_check.add_argument("--out", required=True)
    sp_check.add_argument("--no-sweep", action="store_true")
    sp_check.add_argument("--wait-timeout", type=float, default=None, help=f"Max seconds to wait for GPU lock before exiting {LOCK_BUSY_EXIT_CODE}")
    sp_check.add_argument("--kern-bin", default="")

    sp_e2e = sub.add_parser("e2e-smoke", help="Run kern test e2e-logits against frozen anchor")
    sp_e2e.add_argument("--cand", required=True)
    sp_e2e.add_argument("--weights", action="append", required=True)
    sp_e2e.add_argument("--reference", required=True)
    sp_e2e.add_argument("--gpu", default="0")
    sp_e2e.add_argument("--lock", required=True)
    sp_e2e.add_argument("--out", required=True)
    sp_e2e.add_argument("--kl", type=float, default=None)
    sp_e2e.add_argument("--median-kl", type=float, default=None)
    sp_e2e.add_argument("--max-regret-05", type=int, default=None)
    sp_e2e.add_argument("--max-regret-10", type=int, default=None)
    sp_e2e.add_argument("--max-regret-20", type=int, default=None)
    sp_e2e.add_argument("--allow-busy-gpu", action="store_true")
    sp_e2e.add_argument("--wait-timeout", type=float, default=None, help=f"Max seconds to wait for GPU lock before exiting {LOCK_BUSY_EXIT_CODE}")
    sp_e2e.add_argument("--kern-bin", default="")

    sp_ab = sub.add_parser("ab", help="Run thermal-prewarmed ABBA benchmark")
    sp_ab.add_argument("--base", required=True)
    sp_ab.add_argument("--cand", required=True)
    sp_ab.add_argument("--workload", required=True)
    sp_ab.add_argument("--guard", default="")
    sp_ab.add_argument("--weights", action="append", required=True)
    sp_ab.add_argument("--tokenizer", default="")
    sp_ab.add_argument("--gpu", default="0")
    sp_ab.add_argument("--lock", required=True)
    sp_ab.add_argument("--out-dir", required=True)
    sp_ab.add_argument("--pairs", type=int, default=2)
    sp_ab.add_argument("--no-prewarm", action="store_true")
    sp_ab.add_argument("--gain-threshold", type=float, default=-0.5)
    sp_ab.add_argument("--guard-max-regress", type=float, default=2.0)
    sp_ab.add_argument("--allow-busy-gpu", action="store_true")
    sp_ab.add_argument("--wait-timeout", type=float, default=None, help=f"Max seconds to wait for GPU lock before exiting {LOCK_BUSY_EXIT_CODE}")
    sp_ab.add_argument("--kern-bin", default="")

    args = ap.parse_args()

    if args.cmd == "score":
        s = summarize_bench(json.loads(Path(args.bench_json).read_text()))
        if args.as_json:
            print(json.dumps(s, indent=2))
        else:
            print(f"weighted_ms: {s['weighted_ms']:.4f}  scenarios: {s['scenario_count']}  dropped: {s['dropped_count']}")
            print(f"telemetry: {s['telemetry']}")
            for op in s["ops"][: args.top_ops]:
                print(f"  {op['share_pct']:6.2f}%  {op['weighted_ms']:9.4f} ms  {op['op']}")
        return

    kern_bin = resolve_kern_bin(args.kern_bin)

    if args.cmd == "check":
        try:
            res = run_kern_check(
                kern_bin=kern_bin,
                base_bundle=Path(args.base),
                cand_bundle=Path(args.cand),
                weights=args.weights,
                tokenizer=args.tokenizer,
                gpu=args.gpu,
                capacity=args.capacity,
                lock_path=Path(args.lock),
                out_prefix=Path(args.out),
                no_sweep=args.no_sweep,
                wait_timeout_s=args.wait_timeout,
            )
        except LockTimeoutError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(LOCK_BUSY_EXIT_CODE)
        print(json.dumps(res, indent=2))
        sys.exit(res["rc"])

    if args.cmd == "e2e-smoke":
        try:
            res = run_e2e_smoke(
                kern_bin=kern_bin,
                cand_bundle=Path(args.cand),
                weights=args.weights,
                reference_parquet=Path(args.reference),
                gpu=args.gpu,
                lock_path=Path(args.lock),
                out_prefix=Path(args.out),
                kl_limit=args.kl,
                median_kl_limit=args.median_kl,
                max_regret_05=args.max_regret_05,
                max_regret_10=args.max_regret_10,
                max_regret_20=args.max_regret_20,
                check_idle=not args.allow_busy_gpu,
                wait_timeout_s=args.wait_timeout,
            )
        except LockTimeoutError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(LOCK_BUSY_EXIT_CODE)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["pass"] else (res["rc"] or 1))

    if args.cmd == "ab":
        try:
            verdict = run_ab(
                kern_bin=kern_bin,
                base_bundle=Path(args.base),
                cand_bundle=Path(args.cand),
                workload=Path(args.workload),
                guard_workload=Path(args.guard) if args.guard else None,
                weights=args.weights,
                tokenizer=args.tokenizer,
                gpu=args.gpu,
                lock_path=Path(args.lock),
                out_dir=Path(args.out_dir),
                pairs=args.pairs,
                prewarm=not args.no_prewarm,
                gain_threshold_pct=args.gain_threshold,
                guard_max_regress_pct=args.guard_max_regress,
                check_idle=not args.allow_busy_gpu,
                wait_timeout_s=args.wait_timeout,
            )
        except LockTimeoutError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(LOCK_BUSY_EXIT_CODE)
        print(json.dumps(verdict, indent=2))
        sys.exit(0 if verdict["win"] else 1)


if __name__ == "__main__":
    main()
