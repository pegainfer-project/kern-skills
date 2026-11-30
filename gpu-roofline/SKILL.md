---
name: gpu-roofline
description: >-
  Calibrate practical NVIDIA GPU hardware ceilings and score kernel/operator timings
  against achievable Speed-of-Light (SOL) limits instead of inflated datasheet peaks.
  Use before dispatching kernel optimization targets in any CUDA, PyTorch, Triton,
  CUTLASS, SGLang, vLLM, FlashInfer, or kern workflow to avoid wasting time on ops
  already at hardware limits, or when diagnosing low-SOL kernels via static
  ptxas/SASS audits and filtered Nsight Compute checks.
---

# gpu-roofline

Measure practical hardware ceilings once per GPU, price every measured operator against
those ceilings, and triage optimization work by **recoverable GPU time** rather than
datasheet gaps.

Datasheet peaks routinely mislead optimization agents: real HBM write bandwidth can sit
30% below streaming read bandwidth, small-`M` MMA tiles run far below large-`M` Tensor
Core throughput, sustained TDP clocks drop below boost, and gather/launch floors cap
irregular ops.

> **Path convention**: Resolve `$SKILL_DIR` to the directory containing this `SKILL.md`
> when invoking scripts from a target project directory.

## Workflow

### Step 1: Calibrate the GPU Once (`hw_profile.json`)

Skip if a valid `hw_profile.<gpu>.json` already exists for this machine and GPU model.
Run on an idle GPU (or inside an exclusive GPU lock/lease):

```bash
python3 "$SKILL_DIR/scripts/calibrate_gpu.py" --gpu 0 --out hw_profile.json
```

What it measures in isolated child processes (cold L2 flush >= 8x L2 per launch):
- **HBM bandwidth by R/W mix**: `0R/100W` (store + `cudaMemset`), `33R/67W`, `50R/50W`,
  `67R/33W`, `80R/20W`, `100R/0W`, plus L2-warm vs HBM-cold working-set sweep.
- **Practical Tensor Core GEMM TFLOPS vs `M`**: built-in `cuBLASLt` sweep across
  `M=16..8192` (`bf16`, `fp16`, and `fp8` on SM89+), capturing `M=64` vs `M=128` MMA
  efficiency out of the box—no external profiler required.
- **Non-roofline floors**: standalone launch latency, CUDA Graph per-node overhead,
  L2/HBM indirect gather ceilings (both elem/s and cycles/warp/SM), and sustained
  Tensor Core TDP SM clock.
- **Optional NVIDIA tools** (auto-detected if on `PATH`): `cutlass_profiler` (merged by
  max TFLOPS per `(dtype, M)`), `nvbandwidth` (H2D/D2H/P2P), and `nccl-tests`
  (`--nccl-gpus N`).

> Keep clocks unlocked when building the production roofline profile so TDP throttling
> is reflected truthfully. Reserve `--lock-clock <MHz>` for controlled A/B experiments.

### Step 2: Prepare Measured Timings & Operator Specs

`roofline_report.py` auto-detects both **generic `measurements.json`** (flat list or
scenario-grouped JSON emitted by any profiler/harness) and **native `kern bench` JSON**.

Each modeled op in `op_specs.json` declares analytical `bytes_read`, `bytes_write`
(kept separate for R/W interpolation), `flops`, `mma_m`, `op_class`, `dtype`, and
`is_fusable_glue`.

- **Preferred**: emit `op_specs.json` directly from your workload/model generator
  (supports exact `by_scenario[scenario_id][op]` tables or formula-driven `ops`).
- **Fallback**: bootstrap a starter skeleton from your timings file, then populate it:

```bash
python3 "$SKILL_DIR/scripts/roofline_report.py" --profile hw_profile.json \
  --input measurements.json --init-specs op_specs.json
```

See [op_specs_schema.md](./references/op_specs_schema.md) for both input JSON formats,
the `op_specs.json` schema, safe formula variables, and SOLAR-style analytical formulas.

### Step 3: Score and Triage for Dispatch

Generate the practical `%SOL` and recoverable-time ranking (use `--rank slowest` on
multi-rank reports to score the bottleneck rank without double-counting):

```bash
# Per-(op, scenario) breakdown sorted by recoverable GPU time
python3 "$SKILL_DIR/scripts/roofline_report.py" --profile hw_profile.json \
  --input measurements.json --specs op_specs.json --rank slowest --top 25

# Aggregated across workload weights (primary view for Orchestrator dispatch)
python3 "$SKILL_DIR/scripts/roofline_report.py" --profile hw_profile.json \
  --input measurements.json --specs op_specs.json --rank slowest --weighted --top 20
```

Interpret dispatch verdicts strictly:

| Verdict | Condition | Orchestrator Action |
| :--- | :--- | :--- |
| `HIGH-HEADROOM` | `%SOL < 70%` | **Dispatch.** Rank by `recov(s)` / `recoverable_ms`, not raw `%`. Include `bound` and `floor` in the worker brief. |
| `MARGINAL` | `70% <= %SOL < 85%` | **Low priority.** Dispatch only for algorithmic wins, fusion, or multi-stream overlap. |
| `FUSE-ONLY` | `%SOL >= 80%` on `is_fusable_glue` op | **Ban standalone tuning.** Only dispatch bundled with an adjacent heavy op to eliminate HBM traffic via fusion. |
| `CLOSED` / `CLOSED*` | `%SOL >= 85%` (non-glue; `*` = estimated compute fallback) | **Do not dispatch standalone tuning.** Only dtype reduction or fusion can beat this ceiling. |
| `VERIFY-NCU` | `%SOL > 108%` or heavy PDL/stream overlap (`sum(ops)/graph > 1.15`) | **Verify before dispatch.** Op timing likely includes PDL predecessor wait or warm L2 hits; run Step 4.2 first. |
| `NEEDS-SPEC` | Missing or all-zero entry in `op_specs.json` | **Add spec first** if the `ATTENTION` footer shows >= 2% time share. |

### Step 4: Cheap-to-Expensive Triage on Low-SOL Ops

Before rewriting any `HIGH-HEADROOM` kernel, narrow the root cause from cheapest to most
expensive:

1. **Zero-GPU static audit** (seconds, no GPU lease required):
   ```bash
   python3 "$SKILL_DIR/scripts/static_audit.py" \
     --ptxas-log build/kernel.ptxas.log --cubin build/kernel.cubin --kernel "<regex>"
   ```
   Flag immediately: non-zero `spill stores/loads` or `LDL`/`STL` SASS instructions,
   register pressure >= 192, missing expected Tensor Core / TMEM / TMA instructions
   (`UTCMMA`/`LDTM`, `WGMMA`, `HMMA`, `UTMALDG`/`UBLKCP`, `LDGSTS`), or peer-unsafe
   `MULTICAST_TMA_PEER_UNSAFE`.
2. **Filtered `ncu --set roofline` + `hw_profile` check** (single short GPU run):
   Capture one filtered replay (see [ncu_recipes.md](./references/ncu_recipes.md)), then
   compare true DRAM R/W bandwidth and SM clock directly against `hw_profile.json`:
   ```bash
   python3 "$SKILL_DIR/scripts/ncu_summary.py" roofline_rep.ncu-rep \
     --profile hw_profile.json
   ```
3. **Handoff for deep microarchitecture stalls**:
   If static audit is clean and `ncu_summary.py` confirms real headroom, collect
   `ncu --set full` and hand off to **`ncu-report-skill`** (warp stalls, bank conflicts,
   coalescing) and **`KernelWiki`** (architecture-specific optimizations).

## References

- [README.md](./README.md): Prerequisites, optional external tools (`cutlass_profiler`,
  `nvbandwidth`, `nccl-tests`) fallback matrix, and source build instructions.
- [op_specs_schema.md](./references/op_specs_schema.md): Input JSON formats (generic
  `measurements.json` + native `kern bench`), `op_specs.json` schema, and SOLAR formulas.
- [ncu_recipes.md](./references/ncu_recipes.md): Filtered `ncu` CLI commands and
  `ncu_summary.py` metric interpretation.
- [practical_ceilings.md](./references/practical_ceilings.md): Field checklist of
  hardware ceiling traps (R/W asymmetry, MMA M-shapes, TDP clocks, wave quantization,
  PDL wait distortion, cold vs warm L2).
