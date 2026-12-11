---
name: kern-bringup
description: >-
  Bring up a new model repository (created from `kern-template`) to verified
  `kern` schema v7 manifests and standalone `.cubin` artifacts. Use inside a
  `kern-<model>` repository when porting a new LLM, MoE, or hybrid architecture
  onto `kern`: inspecting checkpoints and structural references, writing
  self-contained AOT CUDA/PTX cubins (guided by `KernelWiki`, `gpu-roofline`,
  and `ncu-report-skill`), emitting `artifacts/manifests/<sm>/<profile>.json`,
  passing Level 0-2 verification gates (op math unit tests, reference-free
  invariants, and Model Card benchmarks such as GSM8K), and emitting closing
  `report.md`, `pitfalls.md`, and `trace.md` deliverables.
---

# kern-bringup

Bring a `kern-<model>` repository (created from
[`kern-template`](https://github.com/pegainfer-project/kern-template)) from
skeleton to verified deployment artifacts ready for `kern-serve` and
`kern-optimize`.

> **Workspace rule**: Run this skill **inside** the target `kern-<model>`
> repository. Store bringup state and closing docs under `.kern/bringup/`
> (gitignored). Never commit `.kern/`, `build/`, `artifacts/`, or `kern.toml`.
> Whenever you hit and solve a non-trivial bug or quirk, append 2–3 raw bullets
> immediately to `.kern/bringup/pitfalls_inbox.md` so context compactions never
> erase early lessons.

## Inputs Required

Collect or confirm four inputs before writing code:
1. **Checkpoint(s)**: Local path or HF repo ID (`config.json`,
   `generation_config.json`, tokenizer files, `*.safetensors`) — plus any
   external speculative draft checkpoint (e.g., DFlash2 / DSpine) if applicable.
2. **Architecture reference**: Official inference implementation (vLLM / SGLang)
   and/or HF `modeling_*.py`. Use strictly as a **structural & mechanics
   reference** (layer topology, tensor names, RoPE variant, MoE routing, SSM/PLE
   recurrence) — not as an authoritative precision oracle.
3. **Deployment profile**: Target GPU arch (`sm_121a`, `sm_120a`, `sm_103a`,
   etc.), precision policy (weights/KV/state/compute dtypes), memory budget,
   `max_seqs`/`max_chunk`/`max_context`, and topology (`tp`/`ep`/`pp`).
4. **Acceptance target**: Published Model Card benchmark(s) for sign-off (e.g.,
   GSM8K, HumanEval, MMLU) and expected speculative acceptance length (AL) if
   bringing up a drafter.

## Workflow

> **Speculative / Hybrid Staging Rule**: When bringing up a target model plus a
> speculative drafter (MTP / DFlash2 / DSpine), split execution into **Stage 1
> (Target `derive`/`prefill`/`decode` through Level 0–2)** followed by **Stage 2
> (Drafter `round` + recurrent/conv state rollback verified against Stage 1
> greedy output as a lossless oracle + AL check)**. Commit each stage cleanly.

### Phase 0: Inspect Checkpoint & Lock Specs

1. Inspect `config.json`, `generation_config.json`, tokenizer layout, and all
   `*.safetensors` headers (exact tensor names, shapes, and dtypes — never guess
   fused QKV/gate-up layouts, 0-indexed vs 1-indexed layer IDs, or quantization
   scale shapes).
   - If the checkpoint ships `tiktoken.model` without a root `tokenizer.json`,
     keep the checkpoint untouched and point local `kern.toml` `tokenizer` to
     `tokenizer-compat/tokenizer.json` for `kern run` / `kern bench` (see
     [references/kern-bitlesson.md](./references/kern-bitlesson.md) §3.2).
2. Read the architecture reference end-to-end and cross-check any official
   inference implementation (vLLM / SGLang) layer by layer against HF
   `modeling_*.py` (activation clamping/softcaps, custom `config.json` switches,
   norm `w` vs `1 + w`, `eps`, RoPE layout, recurrent/conv state ordering).
3. **10-Second Empirical Probe Rule**: Never guess ambiguous details from docs
   alone. Run tiny standalone micro-probes on real weights/activations before
   writing full kernels to lock:
   - Target SM capabilities (e.g., `sm_120a`/`sm_121a` warp MMA & block-scaled
     MMA vs datacenter `sm_100a` `tcgen05`/TMEM, SMEM limit, register file).
   - Packed low-bit nibble/scale encoding, conv1d tap direction, and exact
     speculative draft tap points (e.g., multi-stream hyper-connection tap).
4. Populate `model.toml` (identity, checkpoint, supported SM arches, final
   target `max_seqs`/`max_chunk`/`max_context` profile) and `precision.toml`
   (faithful checkpoint storage & compute dtypes — defer aggressive compression
   to `kern-optimize`).

### Phase 1: Operator Inventory & AOT Kernel Strategy

1. List every operator needed by `once`/`derive` (weight prep), `prefill`,
   `decode`, and any speculative `round` program.
2. **AOT-First Implementation Strategy** (see
   [references/cubin_extraction.md](./references/cubin_extraction.md)):
   - **Built-in `extern:` ops first**: Use `kern` built-in cuBLASLt/NCCL ops
     (`cublaslt_bf16_tn`, `cublaslt_bf16_tn_acc`, `cublas_bf16_tn_f32`,
     `cublaslt_fp8_tn`, `cublaslt_fp8_tn_f32`, `cublaslt_mxfp8_tn`, `nccl_*`)
     for standard dense projections and collectives.
   - **Self-contained AOT `.cu` modules (Default)**: Write clean, minimal CUDA
     C++ / PTX kernels under `source/` (reusing proven internal `kern` / sibling
     repo kernels where directly applicable and consulting `KernelWiki` for
     SM-specific idioms). Avoid vendoring or submoduling heavy JIT inference
     libraries — self-contained `.cu` builds in seconds, guarantees deterministic
     SHA-256 cubins, and debugs cleanly with `compute-sanitizer`.
   - **Optional fallbacks only when warranted**: Header-only C++ template
     wrappers + host ABI probe, Triton AOT (`ASTSource` + `GPUTarget`), CuTe
     DSL, or pinned prebuilt cubins.

### Phase 2: Build Kernels & Level 0 Verification

1. Replace the template placeholder (`source/example_rms_norm.cu`), log any
   copied/adapted files with `original_sha256` in `upstreams.json`, and declare
   modules in `kernels.toml`.
2. Compile and audit `ptxas -v` / `build/<sm_arch>/build_index.json`:
   ```bash
   python3 scripts/build.py --arch <sm_arch>
   ```
   Enforce: `regs * block_threads <= 65536`, **zero register spills**
   (`STACK:0 LOCAL:0`) on hot kernels, explicit `shared_mem` when `> 48 KB`,
   and fixed SM-proportional grid-stride loops (never map `max_context` linearly
   into static `grid`).
3. Implement **Level 0** math unit tests in `tests/unit/` comparing every custom
   kernel against its standalone FP32/FP64 formula (matching the kernel's FP32
   quantization scale rounding; for speculative rollback, test `nacc = 1..block`
   bit-exact against sequential decode plus a separate null-slot `line == 0`
   zero-modification check).
4. **Mandatory Sanitizer Gate**: Run **both**
   `compute-sanitizer --tool memcheck` **and** `compute-sanitizer --tool synccheck`
   on every new/modified kernel before wiring the full model.

### Phase 3: Emit & Verify Manifest v7 (`scripts/gen.py`)

Follow [references/manifest_v7_checklist.md](./references/manifest_v7_checklist.md):

1. Replace stub ops in `scripts/gen.py` with the full model graph
   (self-contained Python, no import of `$KERN/tools`), reading `model.toml`,
   `precision.toml`, `build/<sm>/build_index.json`, and checkpoint `config.json`.
   Reserve the `logits` buffer prefix strictly for primary `[seqs, vocab]`
   output; name all auxiliary scores `*_scores`.
2. Generate and statically verify:
   ```bash
   python3 scripts/gen.py --arch <sm_arch> --profile serve \
     --checkpoint /path/to/checkpoint --write-kern-toml
   python3 scripts/check.py
   ```
   Confirm `kern verify` passes with expected axes, fills, page/line tables,
   and shards. For pipeline-parallel deployments, slice with `kern cut`.

### Phase 4: Level 1 Reference-Free Invariants

Implement and pass all five checks in `tests/invariants/` (details in
[references/verification_gates.md](./references/verification_gates.md)):
greedy coherence sanity (including speculative `round` vs `decode` agreement),
chunk-size invariance, prefill-vs-decode KV/state consistency, eager-vs-CUDA-Graph
invariance, and multi-sequence batching invariance. Fix every failure before
Phase 5.

### Phase 5: Level 2 Acceptance, Anchor Freeze & Optimize Handoff Prep

1. Start serving (`kern-serve` with explicit `--capacity` and `--seq-slots` on
   unified-memory or recurrent-state hosts) against
   `artifacts/manifests/<sm>/<profile>.json` and `artifacts/kernels/<sm>/`.
2. Run Model Card benchmark(s) via `tests/e2e/run_eval.py` (smoke-test ~8
   examples first on thinking models to verify `<think>` stripping, stop tokens,
   and prompt shot-count before full runs), verify scores (and speculative AL)
   match published targets, and commit summary JSON under `results/`.
3. **Lock final `max_seqs` & `max_context` BEFORE recording the anchor** (avoids
   shifting the cuBLASLt tile KL floor later), then record the immutable
   `e2e-logits` baseline on
   [`Pegainfer/kern-prompts`](https://huggingface.co/datasets/Pegainfer/kern-prompts)
   and run a replay self-check:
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
   (Repeat `--weights <draft_checkpoint>` when using an external draft model.)
4. Pin cubin hashes (`python3 scripts/build.py --arch <sm> --pin`), run
   `python3 scripts/check.py`, write `scripts/emit_op_specs.py` (verifying
   `0 NEEDS-SPEC` for `gpu-roofline`), configure balanced `workloads/serve.toml`
   and `workloads/guard.toml`, and capture a baseline `kern bench` (save raw
   JSON under `.kern/bringup/` and commit only a compact summary JSON under
   `results/`).

### Phase 6: Closing Deliverables (`.kern/bringup/`)

Follow [references/closing_docs.md](./references/closing_docs.md) to write all
three gitignored closing documents under `.kern/bringup/`:
1. **`.kern/bringup/report.md`** — concise overview, inputs/precision, kernel
   provenance, GSM8K protocol & extraction rules, gate results, and Optimize
   handoff checklist.
2. **`.kern/bringup/pitfalls.md`** — distilled from `pitfalls_inbox.md`, triaged
   by permanent owner (`kern` PR / `kern-skills` / Hardware-OS / Model-Eval).
3. **`.kern/bringup/trace.md`** — run
   `python3 "$SKILL_DIR/scripts/analyze_trace.py" --repo . --mode bringup` first
   to extract exact wall-clock, tool-call pie, and token stats across
   `agy`/`claude`/`codex`, then add bottleneck diagnosis and next-time speedup
   actions.

## Debugging Ladder (When Level 1 or Level 2 Fails)

> For known upstream `kern` CLI/runtime quirks and temporary workarounds, see
> [references/kern-bitlesson.md](./references/kern-bitlesson.md).

1. Dump per-layer activations with `kern run --probe-dir .kern/bringup/probe
   --probe-labels <labels> --probe-steps 1` (or `kern dump`) to locate the first
   NaN, Inf, or cosine-similarity divergence.
2. Audit `safetensors` weight shapes/transposes, `bind` slices, 0-D scalar
   `[N, 1]` concats, and `derive` quantization scale layouts.
3. Verify KV page stride, `line_table` stride (`MAX_SEQS` + `line <= 0` guard),
   `slot_mapping`, and RoPE offsets (`--eager` vs graph, `--chunk 16` vs `512`).
4. For low benchmark scores despite coherent output, inspect one raw server
   response first: check chat rendering (`model_type`), `</think>` stripping,
   stop/EOS IDs (`generation_config.json`), and sampling defaults.

## Completion Criteria

Bringup is complete when all six hold:
- `python3 scripts/check.py` passes (`kern verify`, provenance, and pinned hashes).
- All Level 0 unit tests plus `compute-sanitizer` (`memcheck` & `synccheck`) pass.
- All Level 1 reference-free invariants pass (for both `decode` and any `round`).
- Level 2 Model Card benchmark results are verified and committed in `results/`.
- Frozen `smoke_reference.parquet`, `scripts/emit_op_specs.py`, balanced
  `workloads/{serve,guard}.toml`, and compact baseline `kern bench` summary are ready.
- Closing `.kern/bringup/{report.md,pitfalls.md,trace.md}` are written.
