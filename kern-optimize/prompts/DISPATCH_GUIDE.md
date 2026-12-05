# Orchestrator Dispatch Guide (`kern-optimize`)

How the orchestrator decomposes baseline timings and `gpu-roofline` results into
disjoint, high-ROI worker lanes.

## 1. Score Before Dispatching

Always rank operators by **weighted recoverable GPU time** (`recov_ms` / `recov_s`),
never by raw `%` share alone:
- An op taking 35% of runtime at **92% SOL** has almost zero recoverable time (`CLOSED`).
- An op taking 12% of runtime at **35% SOL** has huge recoverable time (`HIGH-HEADROOM`).

Use `gpu-roofline` verdicts directly:
| Verdict | Dispatch Policy |
| --- | --- |
| `HIGH-HEADROOM` (`%SOL < 70%`) | **Primary lane target.** Put top non-overlapping ops into separate lanes. |
| `FUSE-ONLY` (`%SOL >= 80%`, glue op) | **Do not spawn a standalone lane.** Bundle with the adjacent heavy op so one lane fuses them and eliminates HBM round-trips. |
| `MARGINAL` (`70% <= %SOL < 85%`) | Dispatch only for algorithmic wins, fusion, or multi-stream / PDL overlap. |
| `CLOSED` (`%SOL >= 85%`) | **Never dispatch standalone tuning.** Only dtype reduction or cross-op fusion can beat this ceiling. |
| `VERIFY-NCU` (`%SOL > 108%` or heavy overlap) | Assign a quick diagnostic step in the brief (filtered `ncu`) before rewriting. |

## 2. Lane Count & Disjointness Rules

- **Single GPU**: Spawn **2-3 concurrent lanes** (4 max). More lanes increase
  `gpu0.lock` wait times without accelerating total throughput.
- **Multi-GPU pool**: Scale up to `min(4, 2 * gpu_count)` lanes if workers hold
  separate GPU leases.
- **Strict op & file disjointness**:
  - Partition by subsystem: e.g. `moe_gemm`, `attn_prefill`, `attn_decode`,
    `norm_route_fuse`, `sampling_spec`.
  - Two lanes must never own the same `.cu`/`.py` kernel source file.
  - Shared files (`kernels.toml`, `scripts/gen.py`) are edited cleanly via small
    localized diffs; if two lanes must touch overlapping sections of `gen.py`,
    sequence them across rounds instead of running concurrently.

## 3. Required Sections in Every Lane `brief.md`

Keep each brief concise (< 50 lines) and concrete:
1. **Target ops & current baseline**: exact op names, weighted ms, share %,
   measured `%SOL`, `bound` (HBM R/W, Tensor Core MMA, launch floor, gather), and
   recoverable ms.
2. **Concrete optimization hypotheses**: 2–4 ranked ideas grounded in `KernelWiki`
   / `kern-atlas` / hardware ceilings (e.g., fuse RMSNorm + FP8 quant, widen
   vector loads, swap to CUTLASS/DeepGEMM tile, add `when` shape specialization
   via `kern bench --candidate`, reduce register spills). High-ROI patterns to
   consider:
   - *Scope-gated prefill paths*: Restrict non-bit-exact prefill kernels to
     large token counts via `when` so short prompts stay bit-exact while large
     chunks capture full speedup at minimal KL cost.
   - *Speculative draft-head quantization*: On speculative/MTP draft heads
     verified by the target head, load-time derived low-bit weights with fused
     `argmax` cut draft bandwidth with zero target KL delta.
   - *Precision-vs-bandwidth trade-offs*: Benchmark dequantize-to-FP16/BF16
     Tensor Core paths against native block-scaled low-bit MMA on sparse or
     small-group shapes before committing — dynamic activation quantization and
     padding can hurt both speed and accuracy.
   - *Numerical stability*: Avoid narrow-exponent FP16 accumulators in strongly
     decaying recurrences or long reductions; preserve FP32 exponent range.
3. **Explicit out-of-scope boundary**: list ops owned by sibling lanes so workers
   do not duplicate effort or cause conflicts.
4. **Stop condition**: exact `%SOL` or ms target at which the worker should call
   `optctl.py close-lane`.
