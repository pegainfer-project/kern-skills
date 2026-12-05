# Known Upstream `kern` Quirks & Workarounds

Temporary field notes for known upstream `kern` runtime/CLI quirks observed on
`kern@c037bb1`.

> **Lifecycle**: Every entry below is temporary. Once the corresponding upstream
> fix lands and the local `kern` binary is upgraded, delete that entry so the
> skills stay lean.

## Quick Triage

| Symptom / Error Pattern | Section |
| --- | :-: |
| `e2e-logits` fails `> noise + 3 * SE` with `noise ≈ 1e-12` even for tiny KL | §1.1 |
| `e2e-logits record`: `needs N token slots: lease denied` on `<= 32K` profile | §1.2 |
| `kern test` / `e2e-logits` scores wrong auxiliary buffer instead of main logits | §1.3 |
| `kern-serve` or `e2e-logits` killed with `SIGTERM` (`rc=-15`) on unified memory | §2.1 |
| Recurrent-state model gets `prefix_hit_tokens=0` / `prompt_skips` under default flags | §2.2 |
| `/v1/chat/completions` prefill slower than `/v1/completions` on recurrent-state model | §2.3 |
| `0%` prefix hits on few-shot or shared-system-prompt workloads (recurrent-state) | §2.4 |
| `kern run --probe-dir --probe-labels`: `prefix ... exceeds allocation` or stale chunk logits | §3.1 |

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
  (e.g., `--max-new 8192` for a 32K profile).
- **Retire when**: Upstream clamps per-row sampling caps to `max_context - prompt_len`.

### 1.3 Implicit `logits*` buffer discovery can collide with auxiliary buffers
- **Symptom**: `kern test` or `e2e-logits` scores or fails on an auxiliary score
  buffer instead of the main `[seqs, vocab]` output.
- **Cause**: Discovery scans every written buffer whose last `.`-delimited
  segment starts with `logits` (and `e2e-logits` picks the shortest name).
- **Workaround**: Reserve the `logits` name/prefix exclusively for the primary
  vocab output; name intermediate buffers `*_scores` (e.g., `router_scores`,
  `mtp_scores`, `verify_scores`).
- **Retire when**: Upstream adds explicit `--logits-buffer` selection and warns
  on ambiguous matches.

---

## 2. `kern-serve` & `kern-runtime`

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

### 2.2 Recurrent-state models: default `--seq-slots` leaves `0` prefix slots
- **Symptom**: Models with per-sequence states (`bytes_per_seq > 0`) report
  `prefix_hit_tokens=0` and `prompt_skips` even on repeated identical requests.
- **Cause**: `Pool` reserves slot `0` (null line) and `kern-serve` holds 1 pad
  slot plus `max_seqs` active seats, while default `--seq-slots` is `max_seqs + 1`
  — leaving `usable_prefix_slots = seq_slots - max_seqs - 1 = 0`.
- **Workaround**: Pass `--seq-slots <max_seqs + 1 + N>` explicitly to provision
  `N` usable prefix snapshot slots.
- **Retire when**: Upstream reserves usable prefix slots by default and logs
  `usable_prefix_slots`.

### 2.3 Recurrent-state models: `history_end` tail split still runs on `prompt_skips`
- **Symptom**: `/v1/chat/completions` prefill latency is noticeably higher than
  `/v1/completions` on the same prompt when `prompt_skips > 0`.
- **Cause**: The scheduler splits chat prompts at `floor(history_tokens / page) * page`
  before checking whether a free seq-slot exists; if checkpointing is denied, the
  remaining short tail still pays an extra full-model prefill pass.
- **Workaround**: Provision enough `--seq-slots` (see §2.2) so checkpoints
  succeed; when isolating raw non-cached prefill TTFT, benchmark via
  `/v1/completions` or with spare slots available.
- **Retire when**: Upstream checks slot/page availability before splitting at
  `history_end`.

### 2.4 Recurrent-state models: `0%` prefix hits on mid-prompt divergence
- **Symptom**: Few-shot prompts or shared system prompts with differing suffixes
  always recompute full prefill on hybrid recurrent-state models.
- **Cause**: Unlike pure-KV (`every_page`) models, recurrent states are only
  checkpointed at `history_end` and `request_end`, not periodically mid-prompt.
- **Workaround**: Account for this in cross-engine TTFT benchmarks (separate raw
  prefill latency from mid-prompt prefix-cache hit latency).
- **Retire when**: Upstream adds optional periodic recurrent checkpointing.

---

## 3. `kern run`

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
