# Exploration Track: Weight & KV Compression (`compression`)

First-principles playbook for breaking past memory-bandwidth ceilings on
roofline-saturated `kern-<model>` repositories via load-time derived low-bit
weights or KV compression.

---

## Phase 0: Byte Inventory & Information-Theoretic Audit

Before writing any kernel, prove where real bandwidth savings exist:

1. **Small-batch latency ledger**: Break down `decode` and speculative `round`
   GPU kernel time by weight family (`FP8` linear, `MXFP4/NVFP4` MoE, `lm_head`,
   remaining `BF16`, attention/recurrent state). Identify which families are
   truly bandwidth-bound (`AI << ridge point`) and large enough to move total
   step time.
2. **Complete checkpoint weight inventory**: Tally exact tensor counts and
   sizes by dtype and module. Rule out:
   - Tiny remaining `BF16` matrices whose total latency share is too small to
     justify accuracy risk (e.g., routers, small projections, 1D vectors).
   - Unscanned tables (e.g., `O(1)` token-ID embedding lookups).
3. **Lossless vs. lossy entropy check**: Estimate Shannon entropy on sampled
   weight tensors before considering lossless compression. If entropy leaves
   narrow headroom (or fixed-width truncation has non-trivial escape rates that
   trigger slow uncoalesced fallback gathers), explicitly rule out lossless
   compression and commit to **regular coalesced lossy quantization**.
4. **Lock constraints**:
   - Immutable on-disk checkpoint: derive low-bit weights once at load time via
     schema v7 `derive` (`kind: "source"` -> `kind: "carry"`), freeing raw
     weights that are unused in prefill.
   - Shape-dispatched cutoff (`lowbit_max_m`): keep compute-bound large-batch
     prefill on original high-precision Tensor Core weights for zero prefill
     regression.
   - Explicit net steady-state VRAM budget and a `--compression-recipe none`
     rollback producing a manifest JSON-identical to baseline.
5. **KV Cache Compression Variant** *(when exploring KV rather than weight compression)*:
   - Target FP8/INT8/INT4 paged KV (`K` and `V` separately: `K` typically tolerates
     per-head/per-channel scaling better while `V` is sensitive to outlier tokens)
     and measure both decode attention bandwidth savings and long-context capacity
     gains.
   - Gate strictly on long-context `guard.toml` + long-horizon retrieval/needle
     fidelity (and check `gpu_gate.py telemetry` `host_memory.normal_2m_plus_gib`
     on unified-memory hosts to rule out 2 MiB THP fragmentation artifacts).

---

## Phase 1: Parallel Sensitivity Probe & Kernel Microbenchmarks

Run two orthogonal lanes in parallel (sharing `.kern/explore/gpu<id>.lock`):

### Lane 1A: Quantization Sensitivity Scan (Falsify Formats & Outliers)
1. **CPU offline weight statistics first** (seconds, zero GPU):
   - Compute per-projection kurtosis, channel/row outlier ratios, identity
     diagonals (e.g., residual/MTP projection blocks), and group-wise SQNR
     across candidate formats (symmetric/asymmetric INT4, group sizes G32/G64/G128,
     MSE clipping vs. min-max, INT6, FP6 E2M3/E3M2, MXFP4).
   - Flag immediate protect-list tensors (e.g., tiny projections with extreme
     diagonals/kurtosis).
2. **Bit-exact fake-quantization probe on GPU**:
   - Build one runtime-parameterized fake-quant probe kernel that reads original
     weights and injects exact quantize-dequantize rounding error on the fly
     for all candidate formats without writing packed kernels yet.
   - **Mandatory sanity check**: Verify passthrough `mode=0` end-to-end against
     baseline yields `|Δmean_KL| = 0.000e+00`.
3. **Two-stage GPU screening**:
   - *Stage 1 (fast screen)*: Evaluate each projection family and format
     individually on a representative multi-domain subset (code, math, prose,
     reasoning) to rank **incremental `Δmean_KL` per MiB saved**.
   - *Stage 2 (long-horizon confirmation)*: Validate top composite candidates on
     the full frozen `smoke_reference.parquet` (including long decode horizons
     to catch recurrent-state drift).
   - **Watch for structural patterns**:
     - Direct residual-stream writers (attention output, MLP/shared-expert down
       projections) typically dominate low-bit error per MiB; protecting them at
       higher bitwidth (e.g., 6-bit) while keeping normalized/gated input
       projections at 4-bit often achieves Pareto dominance.
     - Test MSE clipping separately on symmetric vs. asymmetric formats
       (symmetric clipping can hurt heavy tails while asymmetric clipping wins).
     - Test calibration-based scaling (e.g., AWQ) cautiously: severe activation
       outliers can degrade weight groups compared to zero-calibration 6-bit.

### Lane 1B: Low-Bit Kernel & Layout Prototypes
1. **Unify coalesced memory layout**: For non-power-of-2 bitwidths (e.g., 6-bit),
   evaluate split bit-planar layouts (`lo4 + hi2`) that coalesce exact cache
   lines per warp and share one layout across GEMV, MMA, and mixed-bit kernels.
2. **Dispatch compute unit by batch size `M`**:
   - Very small `M` (`1..4`): register unpack + CUDA Core FMA avoids Tensor Core
     row under-utilization.
   - Medium `M` (`8..32` or large-`N` `lm_head`): register unpack into `bf16x2`
     + Tensor Core MMA (`mma.sync`) eliminates L1TEX/register bottlenecks.
3. **Measure cold-DRAM Speed-of-Light**: Always benchmark against a rotating
   weight pool `>= 4x` L2 size so L2 cache hits do not mask DRAM bottlenecks.
   Confirm `STACK:0 LOCAL:0` (zero register spills) and zero inner-loop `I2F`
   via `ptxas -v` / SASS inspection.
4. **Check format speed parity**: Under a tight DRAM bandwidth wall, higher-ALU
   unpack formats (e.g., branchless `FP6_E2M3` or asymmetric G64 metadata) are
   often completely hidden behind DRAM latency — unlocking free accuracy gains.

---

## Phase 2: Candidate Tier Matrix & Live Pareto Selection

Wire 2–4 declarative recipes into `scripts/gen.py` spanning the Pareto frontier
(e.g., conservative uniform 6-bit, sensitivity-guided hybrid W4/W6, aggressive
uniform W4) and sweep `lowbit_max_m` cutoffs (e.g., `8` vs. `32` to cover
concurrent batched decode/speculation without touching prefill chunks).

Evaluate **every candidate** across all five dimensions:
1. **Static ABBA (`serve.toml` + `guard.toml`)**: Confirm broad small-batch
   gains and strict zero prefill regression (`prefill` scenarios within noise).
2. **Full `e2e-logits`**: Track incremental `Δmean_KL`, `median_kl`, `p99_kl`,
   `regret >= 1.0`, `regret >= 2.0`, and `max_regret` against the immutable
   anchor.
3. **Level 0 & Level 1 gates**: Full `tests/unit/` + `compute-sanitizer`
   (`memcheck` & `synccheck`) + unmodified `tests/invariants/`.
4. **Model Card benchmarks**: Run representative tasks (e.g., 0-shot and
   few-shot CoT) to confirm real reasoning fidelity.
5. **Live `kern-serve` speculative serving (`accept_len` + real `tok/s`)**:
   - **Never choose the winner on static step latency alone.** Aggressive
     compression can shave raw step time yet reduce speculative `accept_len`
     (by misaligning target and draft distributions), resulting in *slower* real
     `tok/s` than a slightly higher-fidelity hybrid recipe.

---

## Phase 3: Handoff Criteria

A compression recipe is ready for promotion or `integrate` when:
- It sits strictly on the live serving Pareto frontier (`tok/s` × fidelity × VRAM).
- All 5 hard gates pass (`--verify-sha` + `check.py`, Level 0 + `memcheck` &
  `synccheck`, Level 1 invariants, `e2e-logits` + Model Card benchmark, 3-pair
  ABBA with zero prefill regression).
- `--compression-recipe none` reproduces the exact baseline manifest.
- Closing deliverables under `.kern/explore/<topic>/` (`report.md`,
  `pareto.md`, `pitfalls.md`, `trace.md`) are written per
  [../references/closing_docs.md](../references/closing_docs.md), documenting
  the byte/entropy ledger, ruled-out paths, sensitivity ranking, kernel
  microbenchmarks, full Pareto matrix, and rollback CLI.
