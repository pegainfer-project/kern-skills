# Cubin & Launch-ABI Extraction Recipes

`kern` loads standalone `.cubin` blobs strictly via the CUDA Driver API with no
Python or JIT compilation at serving time. Extracting any kernel has **two halves**:
1. Producing a reproducible `.cubin` (pinned by SHA-256).
2. Extracting its exact launch ABI (mangled entry symbol, parameter byte sizes,
   struct field offsets, `CUtensorMap` descriptors, shared-memory requirements).

Follow this 4-tier ladder from top to bottom.

---

## Tier 1 (Preferred): Direct `nvcc -cubin` Over C++ Headers + Host ABI Probe

Applies to: **handwritten CUDA**, **DeepGEMM**, **FlashMLA**, **DeepSelect**,
**FlashInfer (C++ headers)**, **CUTLASS 3.x/4.x**, **FlashKDA**, **vLLM C++**.

### 1. Reproducible Compilation
Compile from the repository root via two-stage `nvcc` compilation (`-ptx` with
`-Xcicc --orig_src_path_name,<relpath>`, stripping absolute repo-root prefixes
from PTX `.file` directives so `-lineinfo` stays path-independent, then
`-cubin` — handled automatically by `kern-template/scripts/build.py`):

```bash
nvcc -std=c++20 --expt-relaxed-constexpr -O3 -lineinfo \
  -arch=sm_120a -ptx \
  -Xcicc --orig_src_path_name,source/my_op.cu \
  -I third_party/flashinfer/include \
  -o build/sm_120a/my_op.ptx source/my_op.cu
# strip absolute repo-root prefix from `.file` lines, then:
nvcc -O3 -lineinfo -arch=sm_120a -cubin -Xptxas=-v \
  -o build/sm_120a/my_op.cubin build/sm_120a/my_op.ptx
```

If an upstream header still triggers PID-dependent `_INTERNAL_` symbols across
compiles, also normalize PID suffixes in the intermediate PTX before `-cubin`.

Always inspect `ptxas -v` / `cuobjdump -res-usage` after compiling: confirm
`regs * block_threads <= 65536` and `STACK:0 LOCAL:0` on hot kernels. Prefer
native CUDA Toolkit headers (e.g., `<cuda_fp4.h>`, `<cuda_fp8.h>`) over
hand-rolled inline PTX for low-bit decoding.

Library-specific notes:
- **DeepGEMM**: Pass `-DDG_NO_TORCH` and instantiate `.cuh` templates in a thin
  `.cu` wrapper. When a header uses Torch or NVSHMEM helpers (e.g., `SymBuffer`),
  run a deterministic build-time patch script that SHA-256 verifies the upstream
  header and writes a patched copy under `build/upstream/`.
- **FlashMLA / DeepSelect**: Pass `-std=c++20 --expt-extended-lambda` and
  include the submodule's `cutlass` + `kerutils` headers.
- **CUTLASS SM120 / SM103**: Pass `-DCUTLASS_ARCH_MMA_SM120_SUPPORTED=1` (or
  the matching SM macro) and instantiate the collective kernel template directly.

### 2. Host ABI & TMA Metadata Probes (Zero GPU Required)
When a kernel accepts a C++ `Params` struct or `CUtensorMap` by value (`bytes<n>`):
- Compile a companion `source/<op>_abi.cu` host binary against the exact same
  headers and defines to emit JSON with `sizeof(Params)` and `offsetof(...)`.
- **Stub `cuTensorMapEncodeTiled` (CUTLASS TMA)**: Compile with
  `-DMOE_METADATA_PROBE` and define a host stub `extern "C" CUresult
  cuTensorMapEncodeTiled(...)` that logs all TMA arguments (global dims,
  strides, box dims, swizzle) and stamps magic tags into the 128-byte
  `CUtensorMap` struct. Running CUTLASS's host `Params` builder then extracts
  exact TMA offsets and encoding parameters with zero GPU.
- Run `cuobjdump -res-usage <out.cubin>` to record mangled entry symbols,
  register counts, and static SMEM into `build_index.json`.

---

## Tier 2: Triton AOT Compilation (CPU-Only, Zero Runtime JIT)

Applies to: **Triton**, **FLA (Flash Linear Attention)**, **DSpine / ReplaySSM**,
**vLLM Triton kernels**.

Compile offline with `ASTSource` + `GPUTarget` instead of running a live model:

```python
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

compiled = triton.compile(
    ASTSource(kernel, signature=sig, constexprs=constants, attrs=attrs),
    target=GPUTarget("cuda", 120, 32),  # SM number (sm_120a -> 120, sm_103a -> 103, sm_90a -> 90), warp_size=32
    options={"num_warps": 4, "num_stages": 2},
)
cubin_bytes = compiled.asm["cubin"]
```

Triton 3.x ABI checklist:
- Pin `triton` version in `kernels.toml` (`[toolchain].triton`).
- Put `@triton.jit` kernels in on-disk `.py` files (never stdin/eval strings;
  Triton relies on `inspect.getsource`).
- Reject kernels requiring global/profile scratch buffers or `num_ctas != 1`
  unless explicitly wired into the manifest.
- Record `compiled.metadata.name`, `compiled.metadata.shared`, and Triton's
  trailing scratch ABI params (e.g., `["i64", "i64"]` on Triton 3.8/3.9+),
  verified against `cuFuncGetParamInfo` / `cuobjdump -elf`.

---

## Tier 3: CuTe DSL Compilation (`nvidia-cutlass-dsl`)

Applies to: **cuDNN Frontend FROST (KDA / linear attention)**, **FlashInfer
CuTe-DSL MLA**, and custom **CuTe DSL** kernels.

### Pattern 3A: Direct AOT via `cute.compile` -> `compiled.__cubin__`
When the library exposes a `@cute.jit` entrypoint:

```python
import os, tempfile
os.environ["CUTE_DSL_KEEP"] = "cubin"
os.environ["CUTE_DSL_DUMP_DIR"] = tempfile.mkdtemp(prefix="cute-aot-")

import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

# Mark dynamic dims so one cubin handles runtime shapes/strides:
# t = from_dlpack(tensor, assumed_align=16).mark_layout_dynamic(leading_dim=2)
compiled = cute.compile(forward, cfg, *placeholders, stream, options="--opt-level 2")
out_path.write_bytes(compiled.__cubin__)
# Inspect compiled.kernel_info for exact entry symbols and attributes
```

### Pattern 3B: JIT-Dump Harvest via `CUTE_DSL_KEEP_CUBIN=1`
When the library wraps `cute.compile` inside a private helper:

```python
import os, pathlib, shutil, tempfile
dump = tempfile.mkdtemp(prefix="cute-dsl-")
os.environ["CUTE_DSL_KEEP_CUBIN"] = "1"
os.environ["CUTE_DSL_DUMP_DIR"] = dump

# Run the helper once on a minimal dummy batch on GPU, then:
cubins = sorted(pathlib.Path(dump).glob("*.sm_*.cubin"))
assert len(cubins) == 1
shutil.copyfile(cubins[0], dst_cubin)
```

CuTe DSL caveats:
- **Pin exact wheel versions** (`nvidia-cutlass-dsl`, `nvidia-cudnn-frontend`);
  compiler upgrades can change packed tensor/tensormap ABI layouts.
- Mirror the host prologue's packed struct into `manifest.json` (`pack`), or
  verify the flat byte layout once via Tier 4 capture.

---

## Tier 4 (Escape Hatch Only): Prebuilt Cubins & CUPTI Capture

Use only for closed-recipe vendor binaries (e.g., NVIDIA TRT-LLM-Gen
`flashinfer-cubin`) or as a temporary Day-1 bringup bridge:
- **Prebuilt**: Place under `prebuilt/`, pin `sha256` in `kernels.toml`
  `[prebuilt.*]`, and record upstream wheel/URL + license in `upstreams.json`
  or `prebuilt/PROVENANCE.md`. (Remote `hf:`/`https://` refs in `kern` also
  support unpacking `.nv_fatbin` from host ELF `.so` files.)
- **CUPTI Capture**: Build `libkernelcapture.so` from `kern/tools/kernel-capture/`
  and inject it via `CUDA_INJECTION64_PATH` into an eager run to dump `.cubin`
  + `launches.jsonl`. Replace captured modules with Tier 1-3 source builds once
  bringup is unblocked.
