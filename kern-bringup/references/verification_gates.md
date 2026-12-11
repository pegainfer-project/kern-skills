# Verification Gates & Baseline Recording

Bringup correctness must **not** depend on another inference engine already
supporting the model. Pass Levels 0–2 in order, then record an immutable
`e2e-logits` regression anchor.

---

## Level 0: Operator Mathematical Unit Tests (`tests/unit/`)

- Test every custom kernel directly against its mathematical formula in pure
  FP32/FP64 PyTorch/NumPy.
  - For quantized kernels (FP4/FP8), compute reference scale factors in the same
    FP32 precision as the kernel (avoid FP64 scale drift flipping boundary
    quantization midpoints).
- Cover edge shapes: non-multiple-of-tile dims, `rows=1`, `rows=chunk`, tail
  blocks, zero/negative scales, extreme softmax inputs, empty/full MoE buckets.
- **Speculative state rollback**: test every acceptance length `nacc = 1..block`
  against sequential `decode` (`atol=0, rtol=0`), plus a separate null-slot
  (`line == 0`) check asserting slot-0 bytes remain completely untouched.
- **Deterministic replay check**: for parallel reductions, compactions, or
  deduplications, assert bit-exact output across 20 repeated runs (catches
  cross-warp `atomicAdd` ordering bugs that `kern bench` rejects).
- **Mandatory sanitizers**: run **both** `compute-sanitizer --tool memcheck`
  **and** `compute-sanitizer --tool synccheck` (catches shared-memory WAR races
  that pass numerical tests) before wiring the full model.

---

## Level 1: Reference-Free Runtime Invariants (`tests/invariants/`)

Requires **only `kern`** and catches nearly all manifest wiring, KV paging,
RoPE offset, mask, and CUDA Graph bugs:

1. **Greedy Coherence Sanity**:
   Run `kern run --temperature 0` on 3–5 prompts (QA, code, math, multi-turn).
   Confirm fluent output with no NaN logits, garbage tokens, or repetition loops.
   For speculative models, confirm `round` greedy tokens agree with `decode`.
2. **Chunk-Size Invariance**:
   Prefill the same 512–2048 token prompt with `--chunk 16`, `--chunk 64`, and
   `--chunk 512` using `--probe-dir <dir> --probe-labels __none__ --probe-steps 1`.
   Compare `decode0.logits.bin`: assert finite, bounded KL, and identical greedy
   top-1 token. Use unambiguous prompts (not open-ended prose with near-tie
   top-2 logits, which low-bit W4A4 + MoE rounding can flip legitimately).
3. **Prefill vs Decode KV & State Consistency**:
   Compare logits at position `N` between:
   - (A) Prefilling tokens `[0..N]` in one pass, and
   - (B) Prefilling `[0..N-k]` followed by `k` decode steps over `[N-k..N]`.
   Catches KV write/read layout mismatches, RoPE offsets, and recurrent/conv
   state divergence. When prefill and decode cross an intentional kernel or
   quantization boundary (e.g., W8A8 prefill vs. W8A16 decode), split into a
   same-path short prompt (tight KL) and a cross-path prompt (wider quantization
   KL + identical top-1).
4. **Eager vs CUDA Graph Invariance**:
   Compare `kern run --eager` against default graph-captured execution on
   identical inputs (for both `decode` and any speculative `round`). Catches
   uncaptured resets and workspace aliasing.
5. **Multi-Sequence Batching Invariance**:
   Verify sequence S at `bs=1` matches sequence S inside a mixed-length batch
   `bs=N` under `kern-serve`. Catches page-table, `cu_seqlens`, and `line_table`
   stride bugs.

---

## Level 2: Model Card Benchmark Acceptance (`tests/e2e/`)

Once Level 0 and Level 1 pass, validate end-to-end serving accuracy against the
published Model Card:

1. Start `kern-serve` using `artifacts/manifests/<sm>/<profile>.json`,
   `artifacts/kernels/<sm>/`, and the checkpoint directory (repeat `--weights`
   for an external draft checkpoint; pass explicit `--capacity` and
   `--seq-slots` on unified-memory or recurrent-state hosts).
2. **Inspect one raw response + run an 8-example smoke test first**:
   - Verify chat rendering (`config.json` `model_type`), stop/EOS tokens
     (`generation_config.json`), `chat.tool_parser`, and sampling defaults.
   - **Thinking / reasoning models**: if the chat template prepends `<think>`
     inside the prompt, strip reasoning by end-tag (`think_end_token=</think>`)
     rather than paired `<think>...</think>` regexes. Remove premature stop
     strings (such as `"Question:"`) that truncate mid-thought, and match the
     Model Card's shot count (often 0-shot for reasoning models on GSM8K to
     avoid 9× thought bloat from imitating `<<calc>>` annotations).
   - Validate custom `lm_eval` YAML parsing before launching full runs.
3. Run `tests/e2e/run_eval.py` (e.g., offline GSM8K) against the live endpoint
   and confirm scores (and speculative AL) match the Model Card within expected
   variance.
4. Save the compact evaluation summary under `results/` (e.g.,
   `results/gsm8k-limit200-sm121a.json`).

---

## Baseline Recording (`smoke_reference.parquet`)

Finalize target `max_seqs` and `max_context` **before** recording so subsequent
optimization runs do not cross a cuBLASLt batch-size tile boundary. Then record
an immutable regression baseline on
[`Pegainfer/kern-prompts`](https://huggingface.co/datasets/Pegainfer/kern-prompts)
(`smoke.parquet`) on an idle GPU:

```bash
kern test e2e-logits record \
  --manifest artifacts/manifests/<sm>/serve.json \
  --kernels artifacts/kernels/<sm> \
  --weights /path/to/checkpoint \
  --gpu 0 \
  --questions /path/to/smoke.parquet \
  --seed 42 \
  --out .kern/bringup/smoke_reference.parquet
```

(Pass `--max-new 8192` if `max_context <= 32768`, and repeat `--weights` for an
external draft checkpoint.) Run one `kern test e2e-logits` replay self-check
against the newly recorded file to verify noise calibration before handing off
to `kern-optimize`.
