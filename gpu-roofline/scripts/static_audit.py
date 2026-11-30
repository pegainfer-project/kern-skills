#!/usr/bin/env python3
"""Zero-GPU static kernel audit: ptxas register/spill/smem check + cuobjdump SASS check.

Run this BEFORE spending GPU time on Nsight Compute whenever an op shows low %SOL.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

SASS_PATTERNS = {
    "tcgen05_mma": re.compile(r"\bUTC(?:MMA|QMMA|HMMA|IMMA|FMA|SMMA)\b"),
    "tcgen05_tmem": re.compile(r"\b(?:LDTM|STTM|UTCCP)\b"),
    "wgmma": re.compile(r"\bW?GMMA\b"),
    "hmma_imma": re.compile(r"\b(?:HMMA|IMMA|QMMA|DMMA|BMMA)\b"),
    "tma_bulk": re.compile(r"\b(?:UTMA(?:LDG|STG|REDG|CCTL|PF)|UBLK(?:CP|RED))\b"),
    "multicast_tma": re.compile(r"\b(?:UTMA|UBLK)\S*\.MULTICAST\b"),
    "ldgsts": re.compile(r"\bLDGSTS\b"),
    "ldg_128": re.compile(r"\bLDG\.E(?:\.\w+)*\.128\b"),
    "stg_128": re.compile(r"\bSTG\.E(?:\.\w+)*\.128\b"),
    "local_spill": re.compile(r"\b(?:LDL|STL)(?:\.\w+)*\b"),
    "ffma": re.compile(r"\bFFMA\b"),
    "cvt_ops": re.compile(r"\b(?:F2FP|F2F|I2F|F2I|PRMT)\b"),
    "barriers": re.compile(r"\b(?:BAR|DEPBAR|UTCBAR|MEMBAR)\b"),
}


def parse_ptxas(text: str, kernel_re: str | None) -> list[dict]:
    kernels: list[dict] = []
    cur: dict | None = None
    for line in text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)' for '([^']+)'", line)
        if m_fn:
            cur = {
                "entry": m_fn.group(1),
                "arch": m_fn.group(2),
                "registers": 0,
                "smem_bytes": 0,
                "spill_stores_bytes": 0,
                "spill_loads_bytes": 0,
                "stack_bytes": 0,
                "flags": [],
            }
            kernels.append(cur)
            continue
        if cur is None:
            continue
        m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", line)
        if m_sp:
            cur["stack_bytes"] = int(m_sp.group(1))
            cur["spill_stores_bytes"] = int(m_sp.group(2))
            cur["spill_loads_bytes"] = int(m_sp.group(3))
            if cur["spill_stores_bytes"] > 0 or cur["spill_loads_bytes"] > 0:
                cur["flags"].append("REGISTER_SPILL")
        m_reg = re.search(r"Used\s+(\d+)\s+registers", line)
        if m_reg:
            cur["registers"] = int(m_reg.group(1))
            if cur["registers"] >= 192:
                cur["flags"].append("HIGH_REG_PRESSURE")
        m_sm = re.search(r"(\d+)\s+bytes smem", line)
        if m_sm:
            cur["smem_bytes"] = int(m_sm.group(1))
    if kernel_re:
        kernels = [k for k in kernels if re.search(kernel_re, k["entry"])]
    return kernels


def audit_cubin(cubin: Path, cuobjdump: str, kernel_re: str | None) -> list[dict]:
    r = subprocess.run([cuobjdump, "--dump-sass", str(cubin)], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"cuobjdump failed on {cubin}:\n{r.stderr}")

    results: list[dict] = []
    cur_name: str | None = None
    counts: dict[str, int] = {}
    inst_total = 0

    def flush() -> None:
        if cur_name is None:
            return
        if kernel_re and not re.search(kernel_re, cur_name):
            return
        flags = []
        if counts.get("local_spill", 0) > 0:
            flags.append("SASS_LOCAL_SPILL")
        if counts.get("multicast_tma", 0) > 0:
            flags.append("MULTICAST_TMA_PEER_UNSAFE")
        if counts.get("tcgen05_mma", 0) + counts.get("wgmma", 0) + counts.get("hmma_imma", 0) == 0 and counts.get("ffma", 0) > 64:
            flags.append("NO_TENSOR_CORE_MMA")
        results.append(
            {
                "kernel": cur_name,
                "total_instructions": inst_total,
                "counts": {k: v for k, v in counts.items() if v > 0},
                "flags": flags,
            }
        )

    for line in r.stdout.splitlines():
        m_fn = re.match(r"^\s*Function\s*:\s*(\S+)", line)
        if m_fn:
            flush()
            cur_name = m_fn.group(1)
            counts = {k: 0 for k in SASS_PATTERNS}
            inst_total = 0
            continue
        if cur_name is None:
            continue
        if re.match(r"^\s*/\*[0-9a-fA-F]+\*/", line):
            inst_total += 1
            for k, pat in SASS_PATTERNS.items():
                if pat.search(line):
                    counts[k] += 1
    flush()
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Static audit of ptxas logs and cubin SASS")
    ap.add_argument("--ptxas-log", type=Path, help="Captured output from `nvcc --ptxas-options=-v`")
    ap.add_argument("--cubin", type=Path, help="Compiled .cubin / fatbin to inspect with cuobjdump --dump-sass")
    ap.add_argument("--kernel", help="Optional regex filter on kernel symbol name (applies to both ptxas and SASS)")
    ap.add_argument("--cuobjdump", default=shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    if not args.ptxas_log and not args.cubin:
        ap.error("provide --ptxas-log and/or --cubin")

    report: dict = {}
    if args.ptxas_log:
        report["ptxas"] = parse_ptxas(args.ptxas_log.read_text(), args.kernel)
    if args.cubin:
        report["sass"] = audit_cubin(args.cubin, args.cuobjdump, args.kernel)

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    if "ptxas" in report:
        print("== ptxas resource audit ==")
        for k in report["ptxas"]:
            fl = "  [" + ", ".join(k["flags"]) + "]" if k["flags"] else ""
            print(
                f"  {k['entry']} ({k['arch']}): regs={k['registers']} smem={k['smem_bytes']}B "
                f"spills={k['spill_stores_bytes']}B/{k['spill_loads_bytes']}B{fl}"
            )
    if "sass" in report:
        print("== cuobjdump SASS audit ==")
        for k in report["sass"]:
            fl = "  [" + ", ".join(k["flags"]) + "]" if k["flags"] else ""
            summary = " ".join(f"{name}={cnt}" for name, cnt in k["counts"].items())
            print(f"  {k['kernel']} ({k['total_instructions']} insts): {summary or 'none'}{fl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
