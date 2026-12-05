# kern-bringup

Agent skill for bringing up a new model inside a `kern-<model>` repository
created from [`kern-template`](https://github.com/pegainfer-project/kern-template).

## Usage

1. Create a `kern-<model>` repository from
   [`kern-template`](https://github.com/pegainfer-project/kern-template).
2. Open your coding agent inside `kern-<model>` and invoke `kern-bringup`:
   > "Use `kern-bringup` to bring up `<model>` on `sm_120a` from checkpoint `/path/to/weights`. Architecture reference: `<HF modeling_*.py or PR URL>`. Target precision: `<BF16/FP8/NVFP4>`. Acceptance target: GSM8K >= `<score>`."

## Directory Layout

```text
kern-bringup/
├── README.md
├── SKILL.md                           # Phased bringup workflow and debugging ladder
└── references/
    ├── cubin_extraction.md            # 4-tier cubin & ABI extraction recipes (NVCC, Triton, CuTe DSL, CUPTI)
    ├── kern-bitlesson.md              # Known upstream kern CLI/runtime quirks & temporary workarounds
    ├── manifest_v7_checklist.md       # kern schema v7 & serving protocol checklist
    └── verification_gates.md          # Level 0 (unit) -> Level 1 (invariants) -> Level 2 (Model Card)
```

## Prerequisites

- [`kern`](https://github.com/pegainfer-project/kern) (`kern` and `kern-serve`):
  build with `cargo build --release` and symlink `<kern>/target/release/kern`
  (and `kern-serve`) onto `PATH` (e.g., `~/.local/bin/`), or export
  `KERN_BIN=/path/to/kern` / pass `--kern-bin`.
- NVIDIA CUDA Toolkit (`nvcc`, `cuobjdump`, `compute-sanitizer`)
- Python 3.11+ (`uv` recommended)
- `lm-eval` for Level 2 benchmarks (e.g., GSM8K; optional `eval` extra in `kern-template/pyproject.toml`)
- Optional: `triton` (Tier 2 Triton AOT), `nvidia-cutlass-dsl` (Tier 3 CuTe DSL)
