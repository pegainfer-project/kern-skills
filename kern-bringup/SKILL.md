---
name: kern-bringup
description: >-
  Bring up a new model repository (created from `kern-template`) to verified
  `kern` schema v7 manifests and standalone `.cubin` artifacts. Use inside a
  `kern-<model>` repository when porting a new LLM, MoE, or hybrid architecture
  onto `kern`: inspecting checkpoints and structural references, searching
  `kern-atlas` for prior art, compiling/extracting cubins (NVCC, DeepGEMM,
  FlashMLA, FlashInfer, CUTLASS, Triton AOT, CuTe DSL), emitting
  `artifacts/manifests/<sm>/<profile>.json`, and passing Level 0-2 verification
  gates (op math unit tests, reference-free invariants, and Model Card
  benchmarks such as GSM8K).
---

# kern-bringup

Bring a `kern-<model>` repository (created from
[`kern-template`](https://github.com/pegainfer-project/kern-template)) from
skeleton to verified deployment artifacts ready for `kern-serve`.

> **Workspace rule**: Run this skill **inside** the target `kern-<model>`
> repository. Store temporary bringup outputs under `.kern/bringup/`
> (gitignored). Never commit `.kern/`, `build/`, `artifacts/`, or `kern.toml`.

## Inputs Required

Collect or confirm four inputs before writing code:
1. **Checkpoint**: Local path or HuggingFace repo ID (`config.json`,
   `tokenizer.json`, `generation_config.json`, `*.safetensors`).
2. **Architecture reference**: HF `modeling_*.py`, vLLM/SGLang PR, or model
   specification. Use strictly as a **structural & mechanics reference** (layer
   topology, tensor names, RoPE variant, MoE routing, SSM recurrence) - not as
   an authoritative precision oracle.
3. **Deployment profile**: Target GPU arch (`sm_120a`, `sm_103a`, etc.),
   precision policy (weights/KV/state/compute dtypes), and topology
   (`tp`/`ep`/`pp`).
4. **Acceptance target**: Published Model Card benchmark(s) for sign-off
   (e.g., GSM8K, HumanEval, MMLU).

## Workflow

### Phase 0: Inspect Checkpoint & Lock Specs

1. Inspect `config.json`, `generation_config.json`, `tokenizer.json`, and all
   `*.safetensors` headers (exact tensor names, shapes, and dtypes - never guess
   fused QKV/gate-up layouts or quantization scale shapes).
2. Read the architecture reference end-to-end and map every block, residual
   path, scaling factor, logit softcap, activation, and KV/recurrent state.
   When an official inference implementation exists (e.g., vLLM or SGLang),
   cross-check it layer by layer rather than trusting HF `modeling_*.py` alone
   (e.g., activation clamping/softcaps, custom `config.json` switches, norm
   `eps`, RoPE layout, and recurrent/conv state ordering).
3. On a new SM target or quantization format, run a quick micro-probe before
   writing full kernels: confirm target SM capabilities (MMA/TMA support, SMEM
   limit, register file), DSL AOT target/ABI parameters, and packed low-bit
   weight nibble/scale encoding.
4. Populate `model.toml` (identity, checkpoint, supported SM arches, profiles)
   and `precision.toml` (storage & compute dtypes).

### Phase 1: Operator Inventory & Prior-Art Search

1. List every operator needed by `once`/`derive` (weight prep), `prefill`,
   `decode`, and any speculative `round` program.
2. **Search prior art before writing any kernel**:
   - Search [`kern-atlas`](https://github.com/pegainfer-project/kern-atlas) by
     op class (`attention/`, `grouped_gemm/`, `moe_route/`, `rmsnorm/`,
     `quant/`, `topk/`, `all_reduce/`, `indexer_logits/`).
   - Check [`kern`](https://github.com/pegainfer-project/kern) built-in
     `extern:` ops (`cublaslt_bf16_tn`, `cublaslt_bf16_tn_acc`,
     `cublas_bf16_tn_f32`, `cublaslt_fp8_tn`, `cublaslt_fp8_tn_f32`,
     `cublaslt_mxfp8_tn`, `nccl_*`) and `kern/kernel_index/`.
3. Assign each non-`extern:` operator an extraction tier from
   [references/cubin_extraction.md](./references/cubin_extraction.md):
   - **Tier 1 (Preferred)**: Thin `.cu` wrapper over header-only C++ templates
     (DeepGEMM `-DDG_NO_TORCH`, FlashMLA, FlashInfer, CUTLASS) + host ABI probe
     -> `nvcc -cubin`.
   - **Tier 2 (DSL AOT, CPU-only)**: Triton `ASTSource` + `GPUTarget` ->
     `compiled.asm["cubin"]`.
   - **Tier 3 (CuTe DSL)**: `cute.compile(...)` -> `compiled.__cubin__` or
     `CUTE_DSL_KEEP_CUBIN=1` dump with pinned wheel versions.
   - **Tier 4 (Escape hatch)**: SHA-256 pinned `prebuilt/` cubin or CUPTI
     capture (`libkernelcapture.so`); replace with Tier 1-3 once unblocked.

### Phase 2: Build Kernels & Level 0 Verification

1. Replace the template placeholder (`source/example_rms_norm.cu`), pin
   submodules under `third_party/` (declare revisions in `kernels.toml`
   `[upstreams.*]`), and log copied/adapted files with `original_sha256` in
   `upstreams.json`.
2. Declare modules in `kernels.toml` and compile:
   ```bash
   python3 scripts/build.py --arch <sm_arch>
   ```
   Check `build/<sm_arch>/build_index.json` and `ptxas -v` logs for entry
   symbols, register budget (`regs * threads <= 65536` to avoid launch resource
   failures), zero stack/local spills (`STACK:0 LOCAL:0`), static SMEM, and ABI
   probe JSON.
3. Implement **Level 0** math unit tests in `tests/unit/` comparing every
   custom or extracted kernel against its standalone FP32/FP64 formula.
4. Run `compute-sanitizer --tool memcheck` (and `--tool synccheck` on custom
   shared-memory reductions) on every new kernel before wiring the full model.

### Phase 3: Emit & Verify Manifest v7 (`scripts/gen.py`)

Follow [references/manifest_v7_checklist.md](./references/manifest_v7_checklist.md):

1. Replace the stub ops in `scripts/gen.py` with the full model graph
   (self-contained Python, no import of `$KERN/tools`), reading `model.toml`,
   `precision.toml`, `build/<sm>/build_index.json`, and checkpoint `config.json`.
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
greedy coherence sanity, chunk-size invariance, prefill-vs-decode KV
consistency, eager-vs-CUDA-Graph invariance, and multi-sequence batching
invariance. Fix every failure before Phase 5.

### Phase 5: Level 2 Acceptance & Baseline Recording

1. Start serving (`kern server serve` or `kern-serve`) against
   `artifacts/manifests/<sm>/<profile>.json` and `artifacts/kernels/<sm>/`.
2. Run Model Card benchmark(s) via `tests/e2e/run_eval.py` (e.g., GSM8K,
   HumanEval, MMLU), verify scores match published targets within expected
   variance, and commit summary JSON under `results/`.
3. Record an immutable e2e-logits regression baseline on
   [`Pegainfer/kern-prompts`](https://huggingface.co/datasets/Pegainfer/kern-prompts):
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
4. Pin cubin hashes (`python3 scripts/build.py --arch <sm> --pin`), run
   `python3 scripts/check.py`, and capture a baseline `kern bench --workload
   workloads/serve.toml`. Ensure `workloads/serve.toml` and `workloads/guard.toml`
   match the target deployment profile (remember `kern bench` scores an
   arithmetic weighted mean in ms, so balance decode and prefill weights so
   neither drowns out the other).

## Debugging Ladder (When Level 1 or Level 2 Fails)

> For known upstream `kern` CLI/runtime quirks and temporary workarounds, see
> [references/kern-bitlesson.md](./references/kern-bitlesson.md).

1. Dump per-layer activations with `kern run --probe-dir .kern/bringup/probe
   --probe-labels <labels> --probe-steps 1` to locate the first NaN, Inf, or
   norm explosion.
2. Audit `safetensors` weight shapes/transposes, `bind` slices, and `derive`
   quantization scale layouts.
3. Verify KV page stride, `slot_mapping`, and RoPE position offsets (`--eager`
   vs graph, `--chunk 16` vs `512`).
4. For low benchmark scores despite coherent output, check chat rendering
   (`config.json` `model_type`), stop/EOS IDs (`generation_config.json`),
   `chat.tool_parser`, and sampling defaults.

## Completion Criteria

Bringup is complete when all five hold:
- `python3 scripts/check.py` passes (`kern verify`, provenance, and pinned hashes).
- All Level 0 unit tests and `compute-sanitizer` checks pass.
- All Level 1 reference-free invariants pass.
- Level 2 Model Card benchmark results are verified and committed in `results/`.
- Baseline `smoke_reference.parquet` and `kern bench` outputs are recorded.
