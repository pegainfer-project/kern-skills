#!/usr/bin/env python3
"""Compute practical %SOL and dispatch verdicts from hw_profile + measurements + op_specs.

Pure host Python (stdlib only, no CUDA). Auto-detects three input formats:
  1. Generic flat list:     [{"op": ..., "scenario": ..., "meas_ms": ..., "vars": {...}}]
                            (or wrapped as {"measurements": [...]})
  2. Generic scenario JSON: {"scenarios": [{"id": ..., "graph_ms": ..., "ops": [...]}]}
  3. Native `kern bench`:   {"scenarios": [{"scenario": {...}, "calls": [...], "graph": ...}]}

Sorts opportunities by recoverable GPU time and assigns an actionable verdict:
  HIGH-HEADROOM : < 70% practical SOL -> prime optimization target
  MARGINAL      : 70%-85% SOL -> diminishing returns unless algorithmic/fusion win
  FUSE-ONLY     : >= 80% SOL on fusable glue op -> ban standalone tuning; fuse away
  CLOSED        : >= 85% practical SOL (non-glue) -> do not dispatch standalone tuning
  VERIFY-NCU    : > 108% SOL or heavy PDL/multi-stream overlap distorting op timing
  NEEDS-SPEC    : missing or unfilled (all-zero) entry in op_specs.json
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import re
import sys
from pathlib import Path

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"min": min, "max": max, "ceil": math.ceil, "floor": math.floor, "abs": abs}
_VERDICT_PRIO = ["HIGH-HEADROOM", "VERIFY-NCU", "FUSE-ONLY", "MARGINAL", "CLOSED", "CLOSED*", "NEEDS-SPEC"]


def safe_eval(expr: int | float | str | None, env: dict[str, float]) -> float:
    if expr is None:
        return 0.0
    if isinstance(expr, (int, float)):
        return float(expr)

    tree = ast.parse(str(expr), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise KeyError(f"unknown variable `{node.id}` in expression `{expr}`")
            return float(env[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return float(_BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return float(_FUNCS[node.func.id](*(_eval(a) for a in node.args)))
        raise ValueError(f"unsupported syntax in expression `{expr}`")

    return _eval(tree)


def interp_sorted(points: list[tuple[float, float]], x: float) -> float:
    if not points:
        return 0.0
    pts = sorted(points, key=lambda p: p[0])
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            t = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def practical_hbm_bw(profile: dict, bytes_read: float, bytes_write: float) -> tuple[float, str]:
    total = bytes_read + bytes_write
    if total <= 0:
        return 0.0, "MEM-RW"
    rw_frac = bytes_read / total
    pts = [(float(k), float(v)) for k, v in profile["hbm_bw_by_rw_gbps"].items()]
    bw = interp_sorted(pts, rw_frac)
    tag = "MEM-READ" if rw_frac >= 0.75 else "MEM-WRITE" if rw_frac <= 0.35 else "MEM-RW"
    return bw, tag


def practical_tflops(profile: dict, dtype: str, op_class: str, m_val: float) -> tuple[float, bool]:
    gemm_sol = profile.get("gemm_sol_tflops", {})
    bucket = gemm_sol.get(dtype, {})
    series = bucket.get(op_class) or bucket.get("gemm")
    if series:
        pts = [(float(e["m"]), float(e["tflops"])) for e in series]
        return interp_sorted(pts, m_val), True
    fallback = profile.get("compute_fallback_tflops", {}).get(dtype)
    if fallback:
        ratio = float(profile.get("device", {}).get("clock_throttle_ratio") or 1.0)
        return float(fallback) * ratio, False
    return 0.0, False


def _extract_ms(entry: dict) -> float:
    if "meas_ms" in entry and entry["meas_ms"] is not None:
        return float(entry["meas_ms"])
    if "meas_us" in entry and entry["meas_us"] is not None:
        return float(entry["meas_us"]) / 1e3
    if "time_ms" in entry and entry["time_ms"] is not None:
        return float(entry["time_ms"])
    if "time_us" in entry and entry["time_us"] is not None:
        return float(entry["time_us"]) / 1e3
    raise ValueError(f"measurement entry missing meas_ms/meas_us: {entry}")


def _build_env(raw_vars: dict | None, *, groups: float = 1.0, rows: float = 1.0, ctx=None) -> dict[str, float]:
    env: dict[str, float] = {}
    for k, v in (raw_vars or {}).items():
        if isinstance(v, (int, float)):
            env[k] = float(v)
    env.setdefault("groups", float(groups))
    env.setdefault("rows", float(rows))
    env.setdefault("tokens", env["groups"] * env["rows"])
    if ctx is not None:
        ctx_list = [ctx] if isinstance(ctx, (int, float)) else list(ctx)
        if ctx_list:
            env.setdefault("context", float(ctx_list[0]))
            env.setdefault("max_context", float(max(ctx_list)))
            env.setdefault("sum_context", float(sum(ctx_list)))
    env.setdefault("context", 0.0)
    env.setdefault("max_context", env["context"])
    env.setdefault("sum_context", env["context"] * env["groups"])
    return env


def _select_rank_records(records: list[dict], rank_mode: str, graph_key_fn) -> list[dict]:
    if rank_mode == "all":
        return records
    if not any("rank" in r for r in records):
        return records
    if rank_mode == "slowest":
        best: dict[str, dict] = {}
        order: list[str] = []
        for r in records:
            sid = r["id"]
            g = graph_key_fn(r)
            if sid not in best:
                order.append(sid)
                best[sid] = r
            elif g > graph_key_fn(best[sid]):
                best[sid] = r
        return [best[sid] for sid in order]
    target = int(rank_mode)
    return [r for r in records if int(r.get("rank", 0)) == target]


def load_canonical_scenarios(raw, rank_mode: str) -> list[dict]:
    """Normalize generic measurements.json or native kern bench JSON into canonical scenarios."""
    # Format 1: Generic flat list or {"measurements": [...]}
    if isinstance(raw, list) or (isinstance(raw, dict) and "measurements" in raw):
        items = raw if isinstance(raw, list) else raw["measurements"]
        grouped: dict[str, dict] = {}
        order: list[str] = []
        for it in items:
            sid = str(it.get("scenario") or it.get("id") or "default")
            if sid not in grouped:
                order.append(sid)
                g_ms = None
                if it.get("graph_ms") is not None:
                    g_ms = float(it["graph_ms"])
                elif it.get("graph_us") is not None:
                    g_ms = float(it["graph_us"]) / 1e3
                grouped[sid] = {
                    "id": sid,
                    "weight": float(it.get("weight", 1.0)),
                    "graph_ms": g_ms,
                    "env": _build_env(it.get("vars"), groups=it.get("groups", 1), rows=it.get("rows", 1), ctx=it.get("context")),
                    "ops": {},
                }
            rec = grouped[sid]
            op = str(it["op"])
            agg = rec["ops"].setdefault(op, {"meas_ms": 0.0, "calls": 0})
            agg["meas_ms"] += _extract_ms(it)
            agg["calls"] += int(it.get("calls", 1))
        return [grouped[sid] for sid in order]

    if not isinstance(raw, dict) or "scenarios" not in raw:
        raise ValueError("unrecognized input JSON: expected flat list, `measurements`, or `scenarios`")

    scenarios = raw["scenarios"]
    if not scenarios:
        return []

    # Format 3: Native `kern bench` JSON (scenarios[].scenario + scenarios[].calls[].in_program)
    if isinstance(scenarios[0].get("scenario"), dict) and "calls" in scenarios[0]:
        tagged = []
        for s in scenarios:
            sc = s["scenario"]
            g_us = float((s.get("graph") or {}).get("stats", {}).get("p50", 0.0))
            rec = {
                "id": str(sc.get("id", "unknown")),
                "weight": float(sc.get("weight", 1.0)),
                "graph_ms": g_us / 1e3 if g_us > 0 else None,
                "env": _build_env(s.get("vars"), groups=sc.get("groups", 1), rows=sc.get("rows", 1), ctx=sc.get("context")),
                "ops": {},
            }
            if "rank" in s:
                rec["rank"] = s["rank"]
            for c in s.get("calls", []):
                if c.get("in_program") is None:
                    continue
                op = str(c["op"])
                t_ms = float(c["in_program"]["stats"]["p50"]) / 1e3
                agg = rec["ops"].setdefault(op, {"meas_ms": 0.0, "calls": 0})
                agg["meas_ms"] += t_ms
                agg["calls"] += 1
            tagged.append(rec)
        return _select_rank_records(tagged, rank_mode, lambda r: r["graph_ms"] or 0.0)

    # Format 2: Generic scenario-grouped JSON (scenarios[].ops)
    tagged = []
    for s in scenarios:
        g_ms = None
        if s.get("graph_ms") is not None:
            g_ms = float(s["graph_ms"])
        elif s.get("graph_us") is not None:
            g_ms = float(s["graph_us"]) / 1e3
        rec = {
            "id": str(s.get("id", "unknown")),
            "weight": float(s.get("weight", 1.0)),
            "graph_ms": g_ms,
            "env": _build_env(s.get("vars"), groups=s.get("groups", 1), rows=s.get("rows", 1), ctx=s.get("context")),
            "ops": {},
        }
        if "rank" in s:
            rec["rank"] = s["rank"]
        for it in s.get("ops", []):
            op = str(it["op"])
            agg = rec["ops"].setdefault(op, {"meas_ms": 0.0, "calls": 0})
            agg["meas_ms"] += _extract_ms(it)
            agg["calls"] += int(it.get("calls", 1))
        tagged.append(rec)
    return _select_rank_records(tagged, rank_mode, lambda r: r["graph_ms"] or 0.0)


def resolve_spec(sc_id: str, op_name: str, specs: dict) -> dict | None:
    by_sc = specs.get("by_scenario", {}).get(sc_id, {})
    if op_name in by_sc:
        return by_sc[op_name]
    ops = specs.get("ops", {})
    if op_name in ops:
        return ops[op_name]
    for pattern, cfg in specs.get("patterns", {}).items():
        if re.fullmatch(pattern, op_name):
            return cfg
    return None


def verdict_for(sol_pct: float, bound: str, is_glue: bool, overlap_ratio: float, measured_compute: bool) -> str:
    if sol_pct > 108.0:
        return "VERIFY-NCU"
    if overlap_ratio > 1.15 and sol_pct < 60.0:
        return "VERIFY-NCU"
    if is_glue and sol_pct >= 80.0:
        return "FUSE-ONLY"
    if sol_pct >= 85.0:
        return "CLOSED" if measured_compute or not bound.startswith("COMPUTE") else "CLOSED*"
    if sol_pct >= 70.0:
        return "MARGINAL"
    return "HIGH-HEADROOM"


def init_specs_skeleton(scenarios: list[dict], out_path: Path) -> None:
    seen: dict[str, int] = {}
    for s in scenarios:
        for op, agg in s["ops"].items():
            seen[op] = seen.get(op, 0) + agg["calls"]
    skeleton = {
        "schema_version": 1,
        "constants": {"hidden": 4096, "layers": 1},
        "ops": {
            op: {
                "op_class": "gemm",
                "dtype": "bf16",
                "bytes_read": "0",
                "bytes_write": "0",
                "flops": "0",
                "mma_m": "tokens",
                "is_fusable_glue": False,
                "_active_calls_per_scenario_hint": count // max(1, len(scenarios)),
            }
            for op, count in sorted(seen.items())
        },
    }
    out_path.write_text(json.dumps(skeleton, indent=2) + "\n")
    print(f"Wrote op_specs starter skeleton ({len(seen)} ops) -> {out_path}", file=sys.stderr)


def analyze(profile: dict, scenarios: list[dict], specs: dict, scenario_re: str | None) -> list[dict]:
    constants = {k: float(v) for k, v in specs.get("constants", {}).items()}
    sm_count = float(profile.get("device", {}).get("sm_count", 1))
    l2_bytes = float(profile.get("device", {}).get("l2_bytes", 0))
    graph_node_us = float(profile.get("microarch", {}).get("graph_node_overhead_us", 1.5))
    gather_l2_gops = float(profile.get("microarch", {}).get("gather_l2_gops", 0.0))
    gather_hbm_gops = float(profile.get("microarch", {}).get("gather_hbm_gops", 0.0))
    nccl = profile.get("nccl_allreduce", {})
    l2_warm_read_gbps = max(
        (float(w["read_warm_gbps"]) for w in profile.get("working_set_sweep", []) if w["mib"] * (1 << 20) <= l2_bytes),
        default=0.0,
    )

    rows_out: list[dict] = []
    for sc in scenarios:
        sc_id = sc["id"]
        if scenario_re and not re.search(scenario_re, sc_id):
            continue
        weight = sc["weight"]
        sum_ops_ms = sum(a["meas_ms"] for a in sc["ops"].values())
        graph_ms = sc["graph_ms"]
        overlap_ratio = (sum_ops_ms / graph_ms) if (graph_ms and graph_ms > 0) else 1.0
        env = {**constants, **sc["env"]}

        for op, agg in sc["ops"].items():
            meas_ms = agg["meas_ms"]
            n_calls = agg["calls"]
            share = (meas_ms / sum_ops_ms) if sum_ops_ms > 0 else 0.0
            spec = resolve_spec(sc_id, op, specs)
            if spec is None:
                rows_out.append(
                    {
                        "op": op,
                        "scenario": sc_id,
                        "weight": weight,
                        "calls": n_calls,
                        "meas_ms": round(meas_ms, 4),
                        "share": round(share, 4),
                        "bound": "UNMODELED",
                        "floor_ms": 0.0,
                        "sol_pct": 0.0,
                        "recoverable_ms": 0.0,
                        "weighted_recoverable_s": 0.0,
                        "verdict": "NEEDS-SPEC",
                        "overlap_ratio": round(overlap_ratio, 2),
                    }
                )
                continue

            mult = 1.0 if spec.get("per_scenario") else float(n_calls)
            b_read = safe_eval(spec.get("bytes_read", 0), env) * mult
            b_write = safe_eval(spec.get("bytes_write", 0), env) * mult
            flops = safe_eval(spec.get("flops", 0), env) * mult
            gather_ops = safe_eval(spec.get("gather_ops", 0), env) * mult
            comm_bytes = safe_eval(spec.get("comm_bytes", 0), env) * mult
            mma_m = safe_eval(spec.get("mma_m", env.get("tokens", 1)), env)
            tiles = safe_eval(spec.get("tiles", 0), env)
            launches = float(spec.get("launches_per_call", 1)) * mult
            op_class = spec.get("op_class", "gemm")
            dtype = spec.get("dtype", "bf16")
            is_glue = bool(spec.get("is_fusable_glue", False))

            if b_read + b_write == 0 and flops == 0 and gather_ops == 0 and comm_bytes == 0 and not spec.get("launch_only"):
                rows_out.append(
                    {
                        "op": op,
                        "scenario": sc_id,
                        "weight": weight,
                        "calls": n_calls,
                        "meas_ms": round(meas_ms, 4),
                        "share": round(share, 4),
                        "bound": "UNMODELED",
                        "floor_ms": 0.0,
                        "sol_pct": 0.0,
                        "recoverable_ms": 0.0,
                        "weighted_recoverable_s": 0.0,
                        "verdict": "NEEDS-SPEC",
                        "overlap_ratio": round(overlap_ratio, 2),
                    }
                )
                continue

            floors: list[tuple[float, str]] = []
            if b_read + b_write > 0:
                if spec.get("l2_resident") and l2_warm_read_gbps > 0:
                    t_mem_ms = ((b_read + b_write) / (l2_warm_read_gbps * 1e9)) * 1e3
                    floors.append((t_mem_ms, "L2-BW"))
                else:
                    bw_gbps, mem_tag = practical_hbm_bw(profile, b_read, b_write)
                    if bw_gbps > 0:
                        t_mem_ms = ((b_read + b_write) / (bw_gbps * 1e9)) * 1e3
                        floors.append((t_mem_ms, mem_tag))

            measured_compute = True
            if flops > 0:
                tflops, measured_compute = practical_tflops(profile, dtype, op_class, mma_m)
                if tflops > 0:
                    wave_factor = 1.0
                    if tiles > 0 and sm_count > 0:
                        waves = math.ceil(tiles / sm_count)
                        wave_factor = waves / (tiles / sm_count)
                    t_comp_ms = (flops / (tflops * 1e12)) * 1e3 * wave_factor
                    floors.append((t_comp_ms, f"COMPUTE-{dtype.upper()}"))

            t_launch_ms = (launches * graph_node_us) / 1e3
            floors.append((t_launch_ms, "LAUNCH-LAT"))

            if gather_ops > 0:
                gops = gather_l2_gops if spec.get("l2_resident") else gather_hbm_gops
                if gops > 0:
                    t_gather_ms = (gather_ops / (gops * 1e9)) * 1e3
                    floors.append((t_gather_ms, "MIO-GATHER" if spec.get("l2_resident") else "HBM-GATHER"))

            if comm_bytes > 0 and nccl.get("beta_busbw_gbps"):
                alpha_us = float(nccl.get("alpha_us", 0.0))
                beta = float(nccl["beta_busbw_gbps"])
                t_comm_ms = (alpha_us * mult + (comm_bytes / (beta * 1e3))) / 1e3
                tag = "COMM-ALPHA" if (alpha_us * mult) >= (comm_bytes / (beta * 1e3)) else "COMM-BETA"
                floors.append((t_comm_ms, tag))

            floor_ms, bound = max(floors, key=lambda x: x[0])
            sol_pct = (floor_ms / meas_ms * 100.0) if meas_ms > 0 else 0.0
            recov_ms = max(0.0, meas_ms - floor_ms)
            verdict = verdict_for(sol_pct, bound, is_glue, overlap_ratio, measured_compute)

            rows_out.append(
                {
                    "op": op,
                    "scenario": sc_id,
                    "weight": weight,
                    "calls": n_calls,
                    "meas_ms": round(meas_ms, 4),
                    "share": round(share, 4),
                    "bound": bound,
                    "floor_ms": round(floor_ms, 4),
                    "sol_pct": round(sol_pct, 1),
                    "recoverable_ms": round(recov_ms, 4),
                    "weighted_recoverable_s": round(recov_ms * weight / 1e3, 4),
                    "verdict": verdict,
                    "overlap_ratio": round(overlap_ratio, 2),
                }
            )
    return rows_out


def print_table(profile: dict, rows: list[dict], top_n: int, weighted: bool) -> None:
    dev = profile.get("device", {})
    rw = profile.get("hbm_bw_by_rw_gbps", {})
    tdp_clk = dev.get("sustained_tdp", {}).get("sustained_sm_clock_mhz") or dev.get("boost_sm_clock_mhz")
    print(
        f"GPU Profile: {dev.get('name', 'unknown')} · {dev.get('sm_count')} SMs · "
        f"TDP clk {tdp_clk} MHz · HBM R={rw.get('1.000')} / RW50={rw.get('0.500')} / W={rw.get('0.000')} GB/s"
    )
    total_weighted_s = sum(r["meas_ms"] * r["weight"] / 1e3 for r in rows)

    if weighted:
        agg: dict[str, dict] = {}
        for r in rows:
            a = agg.setdefault(
                r["op"],
                {"meas_s": 0.0, "floor_s": 0.0, "recov_s": 0.0, "bounds": {}, "verdicts": set()},
            )
            w = r["weight"]
            a["meas_s"] += r["meas_ms"] * w / 1e3
            a["floor_s"] += r["floor_ms"] * w / 1e3
            a["recov_s"] += r["weighted_recoverable_s"]
            a["bounds"][r["bound"]] = a["bounds"].get(r["bound"], 0.0) + r["meas_ms"] * w
            a["verdicts"].add(r["verdict"])
        ranked = sorted(agg.items(), key=lambda kv: (-kv[1]["recov_s"], -kv[1]["meas_s"]))[:top_n]
        shown_ops = {op for op, _ in ranked}
        print("-" * 92)
        print(f"{'op':26s} {'meas(s)':>9s} {'floor(s)':>9s} {'%SOL':>7s} {'recov(s)':>9s} {'dom_bound':13s} {'verdict'}")
        print("-" * 92)
        for op, a in ranked:
            sol = (a["floor_s"] / a["meas_s"] * 100.0) if a["meas_s"] > 0 else 0.0
            dom_b = max(a["bounds"].items(), key=lambda x: x[1])[0]
            v = next((p for p in _VERDICT_PRIO if p in a["verdicts"]), sorted(a["verdicts"])[0])
            print(f"{op[:26]:26s} {a['meas_s']:9.3f} {a['floor_s']:9.3f} {sol:6.1f}% {a['recov_s']:9.3f} {dom_b:13s} {v}")
        if any("CLOSED*" in a["verdicts"] for _, a in ranked):
            print("  * compute ceiling from estimated compute_fallback_tflops (not measured by cuBLASLt/CUTLASS)")
        alerts = [
            (op, a)
            for op, a in agg.items()
            if op not in shown_ops
            and total_weighted_s > 0
            and (a["meas_s"] / total_weighted_s) >= 0.02
            and ("NEEDS-SPEC" in a["verdicts"] or "VERIFY-NCU" in a["verdicts"])
        ]
        if alerts:
            print("\nATTENTION (heavy unmodeled / verify-ncu ops outside top-N):")
            for op, a in sorted(alerts, key=lambda kv: -kv[1]["meas_s"]):
                share_pct = a["meas_s"] / total_weighted_s * 100.0
                print(f"  {op}: {a['meas_s']:.3f}s ({share_pct:.1f}% share) -> {', '.join(sorted(a['verdicts']))}")
        return

    ranked = sorted(rows, key=lambda r: (-r["weighted_recoverable_s"], -r["recoverable_ms"], -r["meas_ms"]))[:top_n]
    shown_keys = {(r["op"], r["scenario"]) for r in ranked}
    print("-" * 104)
    print(
        f"{'op':22s} {'scenario':18s} {'meas(ms)':>8s} {'share':>6s} {'bound':13s} "
        f"{'floor':>7s} {'%SOL':>6s} {'recov':>7s} {'verdict'}"
    )
    print("-" * 104)
    for r in ranked:
        print(
            f"{r['op'][:22]:22s} {r['scenario'][:18]:18s} {r['meas_ms']:8.3f} {r['share']*100:5.1f}% "
            f"{r['bound']:13s} {r['floor_ms']:7.3f} {r['sol_pct']:5.1f}% {r['recoverable_ms']:7.3f} {r['verdict']}"
        )
    if any(r["verdict"] == "CLOSED*" for r in ranked):
        print("  * compute ceiling from estimated compute_fallback_tflops (not measured by cuBLASLt/CUTLASS)")
    alerts = [
        r
        for r in rows
        if (r["op"], r["scenario"]) not in shown_keys
        and r["share"] >= 0.02
        and r["verdict"] in ("NEEDS-SPEC", "VERIFY-NCU")
    ]
    if alerts:
        print("\nATTENTION (heavy NEEDS-SPEC / VERIFY-NCU rows outside top-N):")
        for r in sorted(alerts, key=lambda x: -x["meas_ms"])[:10]:
            print(f"  {r['op']} @ {r['scenario']}: {r['meas_ms']:.3f} ms ({r['share']*100:.1f}%) -> {r['verdict']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Score GPU operator timings against practical hardware rooflines")
    ap.add_argument("--profile", type=Path, required=True, help="hw_profile.json from calibrate_gpu.py")
    ap.add_argument(
        "--input",
        "--bench",
        dest="input_path",
        type=Path,
        required=True,
        help="Measured timings JSON (generic measurements.json or native kern bench JSON)",
    )
    ap.add_argument("--specs", type=Path, help="op_specs.json describing op bytes/FLOPs")
    ap.add_argument("--init-specs", type=Path, help="Write a starter op_specs.json from input timings and exit")
    ap.add_argument("--rank", default="0", help="Rank on multi-rank reports: integer, 'slowest', or 'all' (default: 0)")
    ap.add_argument("--scenario", help="Regex filter on scenario id")
    ap.add_argument("--top", type=int, default=25, help="Rows to display (default: 25)")
    ap.add_argument("--weighted", action="store_true", help="Aggregate across weighted scenarios per op")
    ap.add_argument("--json", type=Path, help="Optional structured JSON output path")
    args = ap.parse_args()

    raw = json.loads(args.input_path.read_text())
    scenarios = load_canonical_scenarios(raw, args.rank)
    if args.init_specs:
        init_specs_skeleton(scenarios, args.init_specs)
        return 0

    profile = json.loads(args.profile.read_text())
    specs = json.loads(args.specs.read_text()) if args.specs else {"ops": {}}
    rows = analyze(profile, scenarios, specs, args.scenario)
    print_table(profile, rows, args.top, args.weighted)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"device": profile.get("device"), "rows": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
