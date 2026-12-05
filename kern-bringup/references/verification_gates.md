# Verification Gates & Baseline Recording

Bringup correctness must **not** depend on another inference engine already
supporting the model. Pass Levels 0-2 in order, then record an immutable
e2e-logits regression baseline.

---

## Level 0: Operator Mathematical Unit Tests (`tests/unit/`)

- Test every custom or extracted kernel directly against its mathematical
  formula in pure FP32/FP64 PyTorch/NumPy.
- Cover edge shapes: non-multiple-of-tile dims, `rows=1`, `rows=chunk`, tail
  blocks, zero/negative scales, extreme softmax inputs, empty/full MoE buckets.
- Run under `compute-sanitizer --tool memcheck` (and `--tool synccheck` for
  shared-memory reductions) to catch OOB accesses, barrier races, uninitialized
  shared memory, and alignment faults before full-model wiring.

---

## Level 1: Reference-Free Runtime Invariants (`tests/invariants/`)

Requires **only `kern`** and catches nearly all manifest wiring, KV paging,
RoPE offset, mask, and CUDA Graph bugs:

1. **Greedy Coherence Sanity**:
   Run `kern run --temperature 0` on 3-5 prompts (QA, code, math, multi-turn).
   Confirm fluent output with no NaN logits, garbage tokens, or repetition loops.
2. **Chunk-Size Invariance**:
   Prefill the same 512-2048 token prompt with `--chunk 16`, `--chunk 64`, and
   `--chunk 512` using `--probe-dir <dir> --probe-steps 1`. Compare the dumped
   post-prefill decode logits: assert finite, near-zero KL (`< 1e-3`) and
   identical greedy top-1 tokens.
3. **Prefill vs Decode KV Consistency**:
   Compare logits at position `N` between:
   - (A) Prefilling tokens `[0..N]` in one pass, and
   - (B) Prefilling `[0..N-k]` followed by `k` decode steps over `[N-k..N]`.
   Catches KV write/read layout mismatches, RoPE offsets, and recurrent state
   divergence between prefill and decode kernels. When prefill and decode cross
   an intentional kernel/quantization boundary (e.g., W8A8 prefill vs. W8A16
   decode), split the check into a same-path short prompt (tight KL) and a
   cross-path prompt (wider quantization KL + identical top-1).
4. **Eager vs CUDA Graph Invariance**:
   Compare `kern run --eager` against default graph-captured execution on
   identical inputs. Catches uncaptured resets and workspace aliasing.
5. **Multi-Sequence Batching Invariance**:
   Verify sequence S at `bs=1` matches sequence S inside a mixed-length batch
   `bs=N` under `kern-serve`. Catches page-table, `cu_seqlens`, and `slot` bugs.

---

## Level 2: Model Card Benchmark Acceptance (`tests/e2e/`)

Once Level 0 and Level 1 pass, validate end-to-end serving accuracy against the
published Model Card:

1. Start `kern-serve` (or `kern server serve`) using
   `artifacts/manifests/<sm>/<profile>.json`, `artifacts/kernels/<sm>/`, and
   the checkpoint directory.
2. Verify chat rendering, stop/EOS tokens (`generation_config.json`),
   tool-call parsing (`chat.tool_parser`), and sampling defaults (if the
   checkpoint omits `generation_config.json`, pass Model Card sampling defaults
   explicitly).
   - **Thinking / reasoning models**: Capture one raw server response first.
     If `chat_template.jinja` prepends `<think>` inside the prompt, strip
     reasoning by end-tag (e.g., `think_end_token=</think>`) rather than paired
     `<think>...</think>` regexes. Ensure benchmark stop sequences do not
     truncate mid-thought, match the Model Card's reasoning prompt/few-shot
     convention to avoid artificial thought bloat, and validate custom task
     YAML parsing before launching full runs.
3. Run `tests/e2e/run_eval.py` (e.g., `gsm8k`, `humaneval`, `mmlu`) against the
   live endpoint and confirm the score matches the Model Card (within expected
   sampling variance and any intentional quantization delta in `precision.toml`).
4. Save the evaluation summary under `results/` (e.g., `results/gsm8k-sm120a.json`).

---

## Baseline Recording (`smoke_reference.parquet`)

After Level 0-2 pass, record an immutable regression baseline on
[`Pegainfer/kern-prompts`](https://huggingface.co/datasets/Pegainfer/kern-prompts)
(or a representative smoke subset):

```bash
kern test e2e-logits record \
  --manifest artifacts/manifests/<sm>/serve.json \
  --kernels artifacts/kernels/<sm> \
  --weights /path/to/checkpoint \
  --gpu 0 \
  --questions /path/to/smoke_questions.parquet \
  --seed 42 \
  --out .kern/bringup/smoke_reference.parquet
```

Why this matters:
- `e2e-logits record` captures top-20 logprobs across real multi-turn prompts
  and calibrates the baseline's own batching `noise` floor.
- Subsequent kernel or manifest changes can be gated against this immutable
  anchor via `kern test e2e-logits` (`mean KL <= noise + 3 * SE`) to prevent
  cumulative accuracy drift.
