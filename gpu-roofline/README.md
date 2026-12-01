# gpu-roofline

A framework-agnostic NVIDIA GPU roofline calibration and dispatch-triage skill for
kernel optimization workflows (CUDA, PyTorch, Triton, CUTLASS, SGLang, vLLM, FlashInfer,
and `kern`).

Optimization agents routinely burn hours on kernels that are already near hardware
limits because they compare against GPU datasheet peaks. On real silicon, HBM write
ceilings can sit 30% below streaming read ceilings, small-`M` MMA tiles run far below
large-`M` Tensor Core throughput, sustained TDP clocks throttle below boost, and
irregular ops hit gather MIO or CUDA Graph launch floors.

`gpu-roofline` measures a GPU's **achievable** hardware ceilings once, scores every
measured `(op, scenario)` against those ceilings, ranks opportunities by **recoverable
GPU time**, and guides cheap-to-expensive root-cause triage (`ptxas`/SASS -> filtered
`ncu --set roofline` -> handoff to `ncu-report-skill` and `KernelWiki`).

## Directory Layout

```text
gpu-roofline/
├── README.md                  # Human guide: prerequisites, optional tools, install & architecture
├── SKILL.md                   # Agent entrypoint: workflow, dispatch verdicts & triage rules
├── scripts/
│   ├── calibrate_gpu.py       # Sandboxed GPU calibrator -> hw_profile.json
│   ├── roofline_report.py     # Pure-Python %SOL scorer & dispatch table (no CUDA required)
│   ├── static_audit.py        # Zero-GPU ptxas -v (spill/reg/smem) + cuobjdump SASS audit
│   ├── ncu_summary.py         # Headless .ncu-rep extractor compared against hw_profile.json
│   └── microbench/
│       ├── bw_bench.cu        # Cold-L2 HBM R/W-mix bandwidth (0R/100W..100R/0W) & L2 sweep
│       ├── gemm_bench.cu      # Built-in cuBLASLt Tensor Core M-sweep (BF16/FP16/FP8) + TDP burn
│       └── microarch_bench.cu # Launch/Graph node overhead & L2/HBM indirect gather ceilings
└── references/
    ├── op_specs_schema.md     # Input formats, op_specs.json schema & SOLAR estimation formulas
    ├── ncu_recipes.md         # Filtered ncu --set roofline / --set full recipes
    └── practical_ceilings.md  # Field checklist of hardware ceiling & measurement traps
```

## Installing the Skill

Clone directly into your coding agent's skills directory:

| Agent | Global (All Projects) | Project-Scoped (Single Repo) |
| :--- | :--- | :--- |
| **Claude Code** | `~/.claude/skills/gpu-roofline` | `<repo>/.claude/skills/gpu-roofline` |
| **OpenAI Codex CLI** | `~/.agents/skills/gpu-roofline` | `<repo>/.agents/skills/gpu-roofline` |
| **Antigravity** | `~/.gemini/config/skills/gpu-roofline` | `<repo>/.agents/skills/gpu-roofline` |

```bash
# Claude Code
mkdir -p ~/.claude/skills
git clone git@github.com:tianyuxbear/gpu-roofline.git \
  ~/.claude/skills/gpu-roofline

# OpenAI Codex CLI
mkdir -p ~/.agents/skills
git clone git@github.com:tianyuxbear/gpu-roofline.git \
  ~/.agents/skills/gpu-roofline

# Antigravity
mkdir -p ~/.gemini/config/skills
git clone git@github.com:tianyuxbear/gpu-roofline.git \
  ~/.gemini/config/skills/gpu-roofline
```

To update later, run `git -C <install-dir> pull`. For project-scoped installation,
clone or copy into `<repo>/.claude/skills/gpu-roofline` (Claude Code) or
`<repo>/.agents/skills/gpu-roofline` (Codex CLI and Antigravity).

## Prerequisites (Works Out of the Box)

Any Linux machine with **NVIDIA Driver + CUDA Toolkit (devel) + Python 3** can run the
full single-GPU workflow with **zero external packages** (all Python scripts use stdlib
only):

- Included with CUDA Driver + Toolkit: `nvidia-smi`, `nvcc`, `cuobjdump`, `libcublasLt`,
  and `ncu` (+ `ncu_report` Python API under `<cuda>/nsight-compute/extras/python`).
- For `ncu` hardware counters: set `NVreg_RestrictProfilingToAdminUsers=0` on the host
  or pass `--cap-add SYS_ADMIN` to Docker.

## Optional External Tools: Present vs. Absent

`calibrate_gpu.py` auto-detects external NVIDIA tools on `PATH` and records their status
under `optional_tools_found` in `hw_profile.json`. None are required for baseline use;
installing them enriches specific ceilings automatically on the next calibration run.

| External Tool | When Present on `PATH` | When Absent (Built-in Fallback) | When Worth Installing |
| :--- | :--- | :--- | :--- |
| **`cutlass_profiler`** | Sweeps practical GEMM TFLOPS per `(dtype, M)` and merges `max(cuBLASLt, CUTLASS)` into `gemm_sol_tflops` (opt-in `nvfp4` via `--dtypes ...,nvfp4`). | **`gemm_bench.cu` (`cuBLASLt`)** sweeps `M=16..8192` for BF16, FP16, and (SM89+) FP8 automatically. Unswept dtypes (e.g., NVFP4) can use `compute_fallback_tflops` in `hw_profile.json` (scaled by measured TDP clock ratio, flagged `CLOSED*`). | When tuning **NVFP4** or **MoE `grouped_gemm`** where CUTLASS beats `cuBLASLt` heuristics (DGX Spark GB10: build with `121a`; see below). |
| **`nvbandwidth`** | Records Copy Engine `D2D`, `H2D`, and `D2H` bandwidth under `nvbandwidth_gbps`. | **`bw_bench.cu`** directly measures 6 cold-L2 HBM R/W ratios (`0R/100W` store/`memset` through `100R/0W`) plus working-set decay—strictly finer than `nvbandwidth` for GPU kernel rooflines. | When you also need **PCIe H2D/D2H** or **NVLink P2P** interconnect ceilings. |
| **`nccl-tests`** (`all_reduce_perf`) | When `--nccl-gpus N` (`N > 1`) is passed, sweeps 4 KB..256 MB and fits collective `alpha_us` and `beta_busbw_gbps`. | Skipped cleanly (`nccl_allreduce: {}`). Single-GPU workloads are unaffected; multi-GPU users can manually fill `alpha_us` / `beta_busbw_gbps` in `hw_profile.json`. | Multi-GPU **EP / TP / PP** models with exposed collective communication ops. |

## Installing Optional External Tools

Build these from source and place the binaries on `PATH` (some
`nvcr.io/nvidia/pytorch` NGC images already bundle `nccl-tests`).

### 1. `nvbandwidth` (~15 seconds to build)

```bash
sudo apt-get update && sudo apt-get install -y cmake libboost-program-options-dev
git clone https://github.com/NVIDIA/nvbandwidth.git && cd nvbandwidth
cmake -B build && cmake --build build -j$(nproc)
sudo cp build/nvbandwidth /usr/local/bin/
```

### 2. `cutlass_profiler` (pin `-DCUTLASS_NVCC_ARCHS` to avoid hours-long builds)

CUTLASS **4.2+** is required for Blackwell SM121 (DGX Spark GB10); CUDA **13.0+**
is required on that machine. Build only the profiler target, pinned to one arch:

```bash
git clone --depth 1 --branch v4.8.1 https://github.com/NVIDIA/cutlass.git && cd cutlass

# DGX Spark GB10 (SM121) uses 121a. Other targets:
#   86 (RTX 3090/A10), 89 (RTX 40x0/L40), 90a (H100/H200),
#   100a (B200), 103a (B300), 120a (RTX 50x0)
# SM100a/SM103a use tcgen05/2-SM MMA and cannot run on SM121.
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUTLASS_NVCC_ARCHS=121a \
  -DCUTLASS_ENABLE_TESTS=OFF \
  -DCUTLASS_ENABLE_EXAMPLES=OFF \
  -DCUTLASS_BUILD_STATIC_LIBS=OFF \
  -DCUTLASS_LIBRARY_OPERATIONS=gemm \
  -DCUTLASS_LIBRARY_KERNELS='*sm120*128x128x128*,*gemm_bf16*align8*,*gemm_f16*align8*'
cmake --build build --target cutlass_profiler -j16
```

`cmake --install` installs the binary plus the per-kernel shared libraries it
links against (copying only `cutlass_profiler` leaves the `.so` files behind).
Choose a system-wide or per-user prefix:

```bash
# System-wide (sudo; /usr/local/lib is in the loader config on Debian/Ubuntu)
sudo cmake --install build --prefix /usr/local
sudo ldconfig  # CUTLASS 4.8.1 installs a literal `$$ORIGIN` RUNPATH
cutlass_profiler --version

# Per-user, no sudo (example prefix: ~/opt/cutlass)
cmake --install build --prefix "$HOME/opt/cutlass"
export LD_LIBRARY_PATH="$HOME/opt/cutlass/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$HOME/opt/cutlass/bin:$PATH"
cutlass_profiler --version
```

For the per-user install, keep the two `export` lines in your shell profile (or
a wrapper script); `calibrate_gpu.py` finds the tool via `PATH` and passes the
environment to its child processes. Copying only the executable into an
existing `PATH` directory also works if `LD_LIBRARY_PATH` points at all
`libcutlass*.so` files. `-DCUTLASS_BUILD_STATIC_LIBS=OFF` keeps the install from
expecting static archives that a profiler-only build does not produce.

**DGX Spark GB10 (SM121).** Use `121a`; plain `121` builds but CUTLASS only
generates its 3.x SM120/SM121 kernels for suffix-qualified targets, so `121`
silently drops them (951 vs 1,561 generated kernels on CUTLASS 4.8.1).
CUTLASS 4.8.1's default single-arch build also generates invalid small-N
block-scaled SM120 variants that fail to compile, and with no
`-DCUTLASS_LIBRARY_KERNELS` filter it emits only the first (small-N) tile of
each block-scaled schedule. The filter above keeps the useful large-tile
FP4/FP8 kernels plus the BF16/FP16 kernels that `calibrate_gpu.py` uses; on a
20-core GB10 it builds in about 37 minutes at `-j16` and peaks at ~30 GB RAM.
For other GPUs, replace `121a` with the target arch and drop the two
`CUTLASS_LIBRARY_*` lines to build the full profiler.

`calibrate_gpu.py` probes only `--operation=Gemm` for the default dtypes
(`bf16`, `f16`, `fp8`) and wildcards the C/D layout because kernel families
differ (the SM80-class kernels here expose column-major C/D). On GB10 the
BF16/FP16 rows come from those CUTLASS kernels at small/medium M, while
cuBLASLt keeps the large-M peak; the FP8 row falls back to cuBLASLt because
SM121 has no plain FP8 `Gemm` kernel. NVFP4 is opt-in: pass
`--dtypes bf16,fp16,fp8,nvfp4` and the probe uses
`--operation=block_scaled_gemm --A=fe2m1:row --B=fe2m1:column`, merging the
measured FP4 TFLOPS into `gemm_sol_tflops.nvfp4`.

### 3. `nccl-tests` (~15 seconds to build; requires NCCL headers/libs)

On Debian/Ubuntu, `apt` installs NCCL directly under `/usr` — headers at
`/usr/include/nccl.h`, libraries in `/usr/lib/<arch>-linux-gnu/` — so
`NCCL_HOME=/usr`:

```bash
sudo apt-get update && sudo apt-get install -y libnccl2 libnccl-dev
git clone https://github.com/NVIDIA/nccl-tests.git && cd nccl-tests
make CUDA_HOME=/usr/local/cuda NCCL_HOME=/usr -j$(nproc)
sudo cp build/all_reduce_perf build/alltoall_perf /usr/local/bin/
```

Verify with `all_reduce_perf -b 8 -e 128M -f 2 -g <GPU count>`.

## Supported Input Formats

`roofline_report.py --input <file>` auto-detects:
- **Generic `measurements.json`**: a flat list (`[{"op", "scenario", "meas_ms", "vars"}]`)
  or scenario-grouped JSON (`{"scenarios": [{"id", "graph_ms", "ops": [...]}]}`), easy
  to emit from PyTorch, Triton, SGLang, vLLM, or custom CUDA harnesses.
- **Native `kern bench` JSON**: directly reads `kern bench --out bench.json` reports
  (multi-rank aware via `--rank slowest`, handles `in_program: null` inactive calls).

See [references/op_specs_schema.md](./references/op_specs_schema.md) for full examples.

## Quick Start

```bash
export SKILL_DIR=/path/to/gpu-roofline

# 1. Calibrate the GPU once on an idle device
python3 "$SKILL_DIR/scripts/calibrate_gpu.py" --gpu 0 --out hw_profile.json

# 2. Bootstrap op_specs.json from any measurements.json (or kern bench JSON)
python3 "$SKILL_DIR/scripts/roofline_report.py" \
  --profile hw_profile.json --input measurements.json --init-specs op_specs.json

# 3. Rank optimization opportunities by weighted recoverable GPU seconds
python3 "$SKILL_DIR/scripts/roofline_report.py" \
  --profile hw_profile.json --input measurements.json \
  --specs op_specs.json --rank slowest --weighted --top 20

# 4. Zero-GPU static check before profiling a HIGH-HEADROOM kernel
python3 "$SKILL_DIR/scripts/static_audit.py" \
  --ptxas-log build/kernel.ptxas.log --cubin build/kernel.cubin
```

## Relationship to NVIDIA SOLAR / SOL-ExecBench

`NVIDIA/SOL-ExecBench` is a fixed 235-problem kernel benchmark suite and harness, not a
drop-in runner for arbitrary production models. `gpu-roofline` adopts its core
methodology directly for any GPU workload:

- **Speed-of-Light (SOL) scoring** against practical silicon ceilings instead of mutable
  software baselines;
- **Measurement hygiene**: isolated child processes per microbenchmark, cold L2 flushes
  (>= 8x L2) before every timed launch, and explicit clock/TDP discipline (`--lock-clock`
  for controlled A/B; unlocked by default to reflect production TDP clocks), paired with
  your project's own numerical correctness gates.
