# kern-bringup

Agent skill for bringing up a new model inside a `kern-<model>` repository
created from [`kern-template`](https://github.com/pegainfer-project/kern-template).

## Usage

1. Create a `kern-<model>` repository from
   [`kern-template`](https://github.com/pegainfer-project/kern-template).
2. Open your coding agent inside `kern-<model>` and invoke `kern-bringup`:
   > "Use `kern-bringup` to bring up `<model>` on `sm_121a` from checkpoint `/path/to/weights`. Architecture reference: `<vLLM/SGLang or HF modeling_*.py>`. Target precision: `<BF16/FP8/NVFP4>`. Acceptance target: GSM8K >= `<score>`."

## Directory Layout

```text
kern-bringup/
├── README.md
├── SKILL.md                           # Phased bringup workflow, staging, and debugging ladder
├── references/
│   ├── closing_docs.md                # Closing `.kern/bringup/{report,pitfalls,trace}.md` spec
│   ├── cubin_extraction.md            # AOT-first CUDA/PTX cubin compilation & optional fallback recipes
│   ├── kern-bitlesson.md              # Known upstream kern CLI/runtime quirks & temporary workarounds
│   ├── manifest_v7_checklist.md       # kern schema v7 & serving protocol checklist
│   └── verification_gates.md          # Level 0 (unit+sanitizers) -> Level 1 (invariants) -> Level 2 (Model Card)
└── scripts/
    └── analyze_trace.py               # Multi-harness (agy/claude/codex) trace & efficiency telemetry script
```

## Prerequisites

- [`kern`](https://github.com/pegainfer-project/kern) (`kern` and `kern-serve`):
  build with `cargo build --release` and symlink `<kern>/target/release/kern`
  (and `kern-serve`) onto `PATH` (e.g., `~/.local/bin/`), or export
  `KERN_BIN=/path/to/kern` / pass `--kern-bin`.
- NVIDIA CUDA Toolkit (`nvcc`, `cuobjdump`, `compute-sanitizer`)
- Python 3.11+ (`uv` recommended)
- `lm-eval` for Level 2 benchmarks (e.g., GSM8K; optional `eval` extra in `kern-template/pyproject.toml`)
- Companion skills from [`kern-skills`](https://github.com/pegainfer-project/kern-skills):
  `KernelWiki`, `gpu-roofline`, and `ncu-report-skill`.
