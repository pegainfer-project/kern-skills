# AOT Cubin Compilation & Launch-ABI Recipes

`kern` loads standalone `.cubin` blobs strictly via the CUDA Driver API with
**zero Python and zero JIT compilation** at serving time. Every kernel artifact
has two halves:
1. A reproducible `.cubin` pinned by SHA-256 in `kernels.toml`.
2. Its exact launch ABI (mangled entry symbol, parameter byte sizes, struct
   offsets if any, `CUtensorMap` descriptors, and shared-memory requirement).

## Default Path (Preferred): Self-Contained AOT CUDA C++ / PTX + Built-in `extern:`

For almost all `kern-<model>` repositories, **do not vendor or submodule heavy
JIT inference frameworks**. Use:
- **`kern` built-in `extern:` ops** (`cublaslt_bf16_tn`, `cublaslt_bf16_tn_acc`,
  `cublas_bf16_tn_f32`, `cublaslt_fp8_tn`, `cublaslt_mxfp8_tn`, `nccl_*`) for
  standard dense projections and collectives.
- **Self-contained `.cu` modules under `source/`** written with native CUDA C++
  / inline PTX (guided by `KernelWiki`, `gpu-roofline`, and `ncu-report-skill`),
  compiled cleanly in seconds with zero external build dependencies.

### Reproducible Two-Stage `nvcc` Compilation
Compile from the repository root via two-stage `nvcc` (`-ptx` with
`-Xcicc --orig_src_path_name,<relpath>`, stripping absolute repo-root prefixes
from PTX `.file` directives so `-lineinfo` stays worktree-independent, then
`-cubin` — handled automatically by `kern-template/scripts/build.py`):

```bash
nvcc -std=c++20 --expt-relaxed-constexpr -O3 -lineinfo \
  -arch=sm_121a -ptx \
  -Xcicc --orig_src_path_name,source/my_op.cu \
  -o build/sm_121a/my_op.ptx source/my_op.cu
# strip absolute repo-root prefix from `.file` lines, then:
nvcc -O3 -lineinfo -arch=sm_121a -cubin -Xptxas=-v \
  -o build/sm_121a/my_op.cubin build/sm_121a/my_op.ptx
```

Post-compile hygiene checks (mandatory before wiring):
- Inspect `ptxas -v` / `cuobjdump -res-usage`: require `regs * block_threads <= 65536`
  and `STACK:0 LOCAL:0` (zero register spills) on hot kernels.
- Prefer native CUDA Toolkit headers (`<cuda_fp4.h>`, `<cuda_fp8.h>`,
  `<cuda_bf16.h>`) over error-prone hand-rolled conversion PTX where available.
- Confirm target SM instruction support first (e.g., `sm_120a`/`sm_121a` has
  warp-level `mma.sync.aligned.m16n8k16` and `mxf4nvf4`/`mxf8f6f4` block-scaled
  MMA + TMA + PDL, whereas `tcgen05` / TMEM / 2-SM cooperative exist only on
  datacenter `sm_100a`/`sm_103a`).

---

## Optional Fallbacks (Use Only When Self-Contained `.cu` Is Insufficient)

Only reach for these when a specific op demonstrably benefits from an external
header template or DSL and the extra build/ABI complexity pays for itself.

### Fallback A: Thin `.cu` Wrapper Over Header-Only C++ Templates + Host ABI Probe
Applies to cases such as CUTLASS TMA GEMM templates when an existing header-only
library matches the target SM directly:
- Pin the exact submodule revision under `third_party/` and declare it in
  `kernels.toml` `[upstreams.*]`. Ensure scratch worktrees initialize it offline
  (`git -c protocol.file.allow=always submodule update --init`).
- Normalize any PID-dependent `_INTERNAL_` symbols in intermediate PTX if needed
  for cross-directory SHA-256 determinism.
- When a kernel takes a C++ `Params` struct or `CUtensorMap` by value (`bytes<n>`):
  - Compile a companion `source/<op>_abi.cu` host binary against identical
    headers/defines to emit `sizeof(Params)` and `offsetof(...)` JSON.
  - For CUTLASS TMA, stub `extern "C" CUresult cuTensorMapEncodeTiled(...)` in
    the host probe to capture exact TMA dims/strides/box/swizzle and 128-byte
    offsets with zero GPU.

### Fallback B: Triton AOT Compilation (CPU-Only, Zero Runtime JIT)
Use `ASTSource` + `GPUTarget` offline rather than running a live JIT model:

```python
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

compiled = triton.compile(
    ASTSource(kernel, signature=sig, constexprs=constants, attrs=attrs),
    target=GPUTarget("cuda", 121, 32),  # SM number (sm_121a -> 121, sm_120a -> 120, sm_100a -> 100)
    options={"num_warps": 4, "num_stages": 2},
)
cubin_bytes = compiled.asm["cubin"]
```

Triton 3.x ABI checklist:
- Pin `triton` version in `kernels.toml` (`[toolchain].triton`).
- Keep `@triton.jit` kernels in on-disk `.py` files (never stdin/eval strings).
- Record `compiled.metadata.name`, `compiled.metadata.shared`, and Triton's
  trailing scratch ABI params (e.g., `["i64", "i64"]` on Triton 3.8/3.9+),
  verified via `cuFuncGetParamInfo` / `cuobjdump -elf`.

### Fallback C: CuTe DSL (`cute.compile`) or Prebuilt / CUPTI Escape Hatch
- **CuTe DSL**: Pin `nvidia-cutlass-dsl` wheel versions strictly, emit
  `compiled.__cubin__` (or `CUTE_DSL_KEEP_CUBIN=1`), and mirror packed structs
  in manifest `pack` args.
- **Prebuilt / CUPTI**: Reserve strictly for closed-recipe vendor binaries (pin
  SHA-256 under `prebuilt/` + record provenance in `upstreams.json`) or a
  temporary Day-1 bridge; replace with reproducible source builds once unblocked.
