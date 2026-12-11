# Known Upstream `kern` Quirks & Workarounds

Temporary field notes for known upstream `kern` runtime/CLI quirks observed on
`kern@c037bb1..7d8922e`.

> **Lifecycle**: Every entry below is temporary. Once the corresponding upstream
> fix lands and the local `kern` binary is upgraded, delete that entry so the
> skills stay lean.

## Quick Triage

| Symptom / Error Pattern | Section |
| --- | :-: |
| `e2e-logits` fails `> noise + 3 * SE` with `noise ≈ 1e-12` even for tiny KL | §1.1 |
| `e2e-logits record`: `needs N token slots: lease denied` on `<= 32K` profile | §1.2 |
| `kern test` / `e2e-logits` scores wrong auxiliary buffer instead of main logits | §1.3 |
| `e2e-logits` jumps to a fixed KL floor after upgrading `max_seqs` | §1.4 |
| `e2e-logits` cannot directly verify speculative `round` (`rows > 1`) | §1.5 |
| `kern-serve` or `e2e-logits` killed with `SIGTERM` (`rc=-15`) on unified memory | §2.1 |
| Large-KV (`>40 GiB`) `guard.toml` suddenly 3×–15× slower after long `e2e-logits` | §2.2 |
| Recurrent-state model gets `prefix_hit_tokens=0` / `prompt_skips` under default flags | §2.3 |
| `/v1/chat/completions` prefill slower than `/v1/completions` on recurrent-state model | §2.4 |
| `0%` prefix hits on few-shot or shared-system-prompt workloads (recurrent-state) | §2.5 |
| `/v1/chat/completions` without `top_k` fails `Fill::TopK` `domain: {"min": 0}` | §2.6 |
| `kern run --probe-dir --probe-labels`: `prefix ... exceeds allocation` or stale chunk logits | §3.1 |
| `kern run` / `kern bench` fails missing `tokenizer.json` on `tiktoken.model` checkpoints | §3.2 |
| `kern bench` hits `HUNG` (600s), drops boundary scenario, or rejects `samples < 12` / replay | §3.3 |
| 0-D scalar weight concat fails shape check or `call` rejects `{"mul": ...}` | §3.4 |

---

## 1. `kern test` & `e2e-logits`

### 1.1 Batch-invariant baseline triggers `3 * SE` self-scaling
- **Symptom**: `kern test e2e-logits` rejects even tiny accuracy-neutral changes
  (e.g., low-bit `lm_head` or Tensor Core rewrites) with `mean KL > noise + 3 × SE`
  when baseline `noise` is near zero (`~1e-12`).
- **Cause**: Without `--kl`, `SE` is computed from the candidate's own cross-row
  excess variance (`KL - noise`). Lower, more uniform error shrinks `SE`
  proportionally, making almost any non-zero systematic delta fail when `noise ≈ 0`.
- **Workaround**: Exhaust bit-exact wins first under default noise (Phase 1),
  then switch to explicit `--kl` alongside median KL and tail-regret checks
  against the **unchanged** frozen anchor (Phase 2). Never re-record the anchor.
- **Retire when**: Upstream handles near-zero baseline noise cleanly and exposes
  native `median_kl` / `regret` guardrail flags.

### 1.2 `e2e-logits record` default `--max-new 16384` exceeds `<= 32K` profiles
- **Symptom**: `kern test e2e-logits record` fails with
  `lease denied: longer than a page-table row`.
- **Cause**: Leases reserve worst-case `prompt_tokens + max_new` upfront; the
  default `--max-new 16384` combined with long prompts exceeds `max_context=32768`.
- **Workaround**: Pass an explicit `--max-new` sized to `max_context - max_prompt_tokens`
  (e.g., `--max-new 8192` for a 32K profile), or target `>= 64K`/`128K` context.
- **Retire when**: Upstream clamps per-row sampling caps to `max_context - prompt_len`.

### 1.3 Implicit `logits*` buffer discovery can collide with auxiliary buffers
- **Symptom**: `kern test` or `e2e-logits` scores or fails on an auxiliary score
  buffer instead of the main `[seqs, vocab]` output.
- **Cause**: Discovery scans every written buffer whose last `.`-delimited
  segment starts with `logits` (and `e2e-logits` picks the shortest name).
- **Workaround**: Reserve the `logits` name/prefix exclusively for the primary
  vocab output; name intermediate buffers `*_scores` (e.g., `router_scores`,
  `indexer_scores`, `mtp_scores`, `verify_scores`).
- **Retire when**: Upstream adds explicit `--logits-buffer` selection and warns
  on ambiguous matches.

### 1.4 Changing `max_seqs` after recording `smoke_reference.parquet` shifts KL floor
- **Symptom**: Upgrading a manifest from e.g. `max_seqs=8` to `max_seqs=16` with
  zero kernel math changes produces a fixed non-zero `mean KL` (e.g. `~0.095` on
  40-layer NVFP4 + MoE) starting at `step >= 1`, while `step 0` prefill is bit-exact.
- **Cause**: cuBLASLt selects different GEMM tiles across `M=8` vs `M=16`, and
  1-ULP BF16 differences amplify through low-bit activation quantization + hard
  Top-K MoE routing.
- **Workaround**: Finalize target `max_seqs` and `max_context` **before**
  recording `smoke_reference.parquet`. If upgraded later, do not re-record the
  anchor; verify `step 0` and slot isolation, then calibrate `kl_limit` +
  `median_kl_limit` to track real regressions above that fixed floor.
- **Retire when**: N/A (inherent cuBLASLt tile selection across batch sizes).

### 1.5 `e2e-logits` hardcodes `rows = 1` decode (cannot directly verify `round`)
- **Symptom**: Running `kern test e2e-logits` on a speculative manifest only
  exercises `decode` (`rows = 1`) and never invokes `round` (`rows > 1`).
- **Cause**: `crates/kern-run/src/e2e.rs` hardcodes `p.forward(1, Rows::Const(1))`.
- **Workaround**: Keep `e2e-logits` as the `rows = 1` anchor gate, and run an
  explicit Same-Seed Golden Equivalence test (`rows = R` vs `rows = 1` across
  greedy `T = 0.0` and stochastic `T > 0` with identical seed) to verify
  speculative `round` correctness.
- **Retire when**: Upstream adds `--rows` / speculative `round` verification to
  `kern test e2e-logits`.

---

## 2. `kern-serve`, `kern-runtime` & Unified Memory

### 2.1 Unified-memory OOM (`rc=-15`) in `fit_budget()` and `e2e-logits`
- **Symptom**: `kern-serve` (without `--capacity`) or `kern test e2e-logits` exits
  with `SIGTERM` (`rc=-15`) on unified-memory CPU/GPU hosts.
- **Cause**: `fit_budget()` reserves only `1 GiB` headroom from `cuMemGetInfo().free`,
  which can push Linux `MemAvailable` below `earlyoom` thresholds; `e2e-logits`
  currently does not accept `--capacity`.
- **Workaround**: Never run concurrent `kern` processes on unified-memory hosts.
  Always pass explicit `--capacity <tokens>` to `kern-serve`. For `e2e-logits`,
  run on an otherwise idle host with sufficient reclaimable OS page cache.
- **Retire when**: Upstream `fit_budget()` respects `MemAvailable` on integrated
  GPUs and `e2e-logits` accepts `--capacity`.

### 2.2 Unified-memory 2 MiB page fragmentation causes fake large-KV regressions
- **Symptom**: Running a large-KV benchmark (`> 40 GiB` KV pool, e.g. 1M context
  `guard.toml`) right after heavy safetensors reads or a 10+ minute `e2e-logits`
  run makes ALL KV-reading ops (including completely untouched ops) slow down
  3×–15× above ~256K KV, while shorter contexts stay normal.
- **Cause**: Multi-GB Linux file page cache and swap squeeze contiguous 2 MiB
  (`order-9`) physical blocks in `Normal` memory, degrading the tail of the KV
  allocation to 4 KiB pages and triggering severe GPU TLB thrashing.
- **Workaround**: Inspect `free -h` / `/proc/buddyinfo` (or `gpu_lock.py --telemetry`
  / `gpu_gate.py telemetry` `host_memory.normal_2m_plus_gib`) before blaming kernel code. Wait for kernel
  memory reclaim or run large-KV guard checks cleanly after page cache settles.
- **Retire when**: Runtime allocates huge-page-backed KV pools or host THP
  compaction keeps `order-9` headroom automatically.

### 2.3 Recurrent-state models: default `--seq-slots` leaves `0` prefix slots
- **Symptom**: Models with per-sequence states (`bytes_per_seq > 0`) report
  `prefix_hit_tokens=0` and `prompt_skips` even on repeated identical requests.
- **Cause**: `Pool` reserves slot `0` (null line) and `kern-serve` holds 1 pad
  slot plus `max_seqs` active seats, while default `--seq-slots` is `max_seqs + 1`
  — leaving `usable_prefix_slots = seq_slots - max_seqs - 1 = 0`.
- **Workaround**: Pass `--seq-slots <max_seqs + 1 + N>` explicitly to provision
  `N` usable prefix snapshot slots.
- **Retire when**: Upstream reserves usable prefix slots by default and logs
  `usable_prefix_slots`.

### 2.4 Recurrent-state models: `history_end` tail split still runs on `prompt_skips`
- **Symptom**: `/v1/chat/completions` prefill latency is noticeably higher than
  `/v1/completions` on the same prompt when `prompt_skips > 0`.
- **Cause**: The scheduler splits chat prompts at `floor(history_tokens / page) * page`
  before checking whether a free seq-slot exists; if checkpointing is denied, the
  remaining short tail still pays an extra full-model prefill pass.
- **Workaround**: Provision enough `--seq-slots` (see §2.3) so checkpoints
  succeed; when isolating raw non-cached prefill TTFT, benchmark via
  `/v1/completions` or with spare slots available.
- **Retire when**: Upstream checks slot/page availability before splitting at
  `history_end`.

### 2.5 Recurrent-state models: `0%` prefix hits on mid-prompt divergence
- **Symptom**: Few-shot prompts or shared system prompts with differing suffixes
  always recompute full prefill on hybrid recurrent-state models.
- **Cause**: Unlike pure-KV (`every_page`) models, recurrent states are only
  checkpointed at `history_end` and `request_end`, not periodically mid-prompt.
- **Workaround**: Account for this in cross-engine TTFT benchmarks (separate raw
  prefill latency from mid-prompt prefix-cache hit latency).
- **Retire when**: Upstream adds optional periodic recurrent checkpointing.

### 2.6 OpenAI `/v1/chat/completions` without `top_k` sends `-1` to `Fill::TopK`
- **Symptom**: Stochastic requests omitting `top_k` fail immediately when the
  manifest declares `domain: {"min": 0}` on the `Fill::TopK` input buffer.
- **Cause**: The OpenAI frontend defaults omitted `top_k` to `-1`, and
  `crates/kern-serve/src/ranks.rs` forwards `p.top_k` verbatim without clamping.
- **Workaround**: Omit `min: 0` from the `Fill::TopK` buffer domain and treat
  `top_k <= 0` as full-vocab (disabled) inside sampling kernels (or pass
  explicit `top_k = vocab_size` in evaluation clients).
- **Retire when**: Upstream clamps `p.top_k.max(0)` in `ranks.rs`.

---

## 3. `kern run`, `kern bench` & Manifest Binding

### 3.1 `--probe-dir --probe-labels` dynamic-axis OOB and first-chunk-only dump
- **Symptom**: `--probe-dir <dir> --probe-labels lm_head` fails with
  `buffer logits: prefix ... exceeds allocation ...` when `chunk > max_seqs`;
  multi-chunk prefill `chunk.logits.bin` does not match single-chunk prefill.
- **Cause**: `probe.rs` reads `prefill` `tokens` rows for any non-constant leading
  dimension (ignoring `[seqs, vocab]` allocation bounds), and only probes the
  first prefill chunk.
- **Workaround**: `--probe-dir` automatically writes `chunk.logits.bin`,
  `decode*.logits.bin`, and `*.tokens.bin`. Pass `--probe-labels __none__` when
  you only need logits, and compare `decode0.logits.bin` for multi-chunk
  invariance checks.
- **Retire when**: Upstream resolves `Dim::Var` from runtime `vars` clamped to
  buffer allocation size and clarifies/dumps final-chunk logits.

### 3.2 `kern run` / `kern bench` require HF `tokenizer.json` even on `tiktoken` checkpoints
- **Symptom**: `kern-serve` and `e2e-logits` work via `vllm-chat`'s native
  renderer (e.g., `Qwen4ChatRenderer` + `tiktoken.model`), but `kern run` and
  `kern bench` fail because `tokenizer.json` is absent at the checkpoint root.
- **Workaround**: Never mutate the original checkpoint directory. Point local
  `kern.toml` (`tokenizer = ".../tokenizer-compat/tokenizer.json"`) or pass
  `--tokenizer` explicitly.
- **Retire when**: `kern-run` falls back to `tokenizer-compat/tokenizer.json` or
  `tiktoken` natively.

### 3.3 `kern bench` constraints: `samples >= 12`, 600s watchdog, strict replay, heterogeneous groups
- **Four hard constraints**:
  1. `samples` in workload TOML must be in `12..=256` (smaller values fail validation).
  2. `kern-run` enforces a **600s `HUNG` watchdog** on both `prime(max_context)`
     and each scenario. Unoptimized scalar bringup ops (e.g., slow MoE/prefill)
     can time out on `chunk=4096` or `>= 64K` priming; keep bringup baseline
     workloads smaller or icebreak the slow op before running long-context sweeps.
  3. **Strict pre-image replay determinism**: `kern bench` aborts with
     `a replay from the restored pre-image emitted different tokens` if a kernel's
     output order varies across replays (e.g., multi-warp `atomicAdd` compaction
     feeding float reductions). Make parallel reductions/compactions deterministic.
  4. **Workload schema**: Heterogeneous per-sequence `context = [[131072, 16384]]`
     must declare explicit `groups = [2]`; boundary scenarios must satisfy
     `context + rows <= max_context` (e.g., `1044480 = 1M - 4096`), or they are
     silently dropped.
- **Retire when**: Upstream makes the watchdog configurable and warns loudly on
  dropped boundary scenarios.

### 3.4 0-D scalar weight concatenation and `call` arg `{"expr": ...}` wrapper
- **Symptom**: Concatenating `N` 0-D scalar tensors (e.g., `weight_scale_2` of
  shape `[]`) into a `[N]` buffer fails bind validation; writing bare `{"mul": ...}`
  inside a `call` argument list fails with an opaque `untagged enum Arg` serde error.
- **Cause**: The safetensors binder lifts 0-D scalars to 2-D `(1, 1)` (so axis-0
  concat yields `[N, 1]`), and `call` args require wrapping arithmetic
  expressions inside `{"expr": {"mul": [...]}}` (unlike `grid`, which takes bare
  expressions).
- **Workaround**: Declare concatenated scalar buffers as `[N, 1]`, and wrap
  arithmetic `call` arguments in `{"expr": ...}` (or pass raw vars/constants).
- **Retire when**: Upstream documents `Arg::Expr` and 0-D scalar lifting
  explicitly in `kern verify` / deserialization diagnostics.
