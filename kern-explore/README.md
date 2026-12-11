# kern-explore

First-principles frontier exploration skill for `kern-<model>` repositories
created from [`kern-template`](https://github.com/pegainfer-project/kern-template).

Use `kern-explore` once standard roofline optimization (`kern-optimize`) has
saturated existing kernels and further gains require changing the underlying
algorithm, precision format, speculative decoding strategy, or execution
schedule — and use its `integrate` mode to combine multiple validated
exploration branches into a single verified feature branch.

## Directory Layout

```text
kern-explore/
├── README.md                      # Positioning, directory layout, and usage
├── SKILL.md                       # 4-phase exploration SOP + `integrate` mode
├── tracks/
│   ├── compression.md             # Weight/KV quantization & low-bit kernel exploration playbook
│   └── speculation.md             # Speculative decoding, verification, and lane-overlap playbook
├── references/
│   ├── state_schema.md            # `.kern/explore/` and `.kern/integrate/` durable state contract
│   ├── closing_docs.md            # 4-doc explore (`report`/`pareto`/`pitfalls`/`trace`) & 3-doc integrate specs
│   └── kern-bitlesson.md          # Known upstream kern CLI/runtime quirks & temporary workarounds
└── scripts/
    ├── gpu_gate.py                # Shared O_RDONLY flock GPU lock, idle guard, ABBA, and e2e-logits parser
    └── analyze_trace.py           # Multi-harness trace & GPU-wait telemetry (`--mode explore|integrate`)
```

## Prerequisites

- [`kern`](https://github.com/pegainfer-project/kern) (`verify`, `test`,
  `test e2e-logits`, `bench`, `run`) and `kern-serve` on `PATH` (or `KERN_BIN`)
- NVIDIA CUDA Toolkit (`nvcc`, `cuobjdump`, `compute-sanitizer`)
- Python 3.11+ (stdlib only for all helper scripts)
- Recommended companion skills: `gpu-roofline`, `ncu-report-skill`, `KernelWiki`

## Usage

Inside a verified `kern-<model>` repository:

- **Single exploration track**:
  > "Use `kern-explore` on the `compression` track to explore small-batch low-bit weight compression on GPU 0, keeping prefill untouched and extra VRAM <= 3 GiB."
- **Parallel multi-track exploration** (both tracks run concurrently on independent branches sharing `.kern/explore/gpu0.lock`):
  > "Use `kern-explore` to run `compression` and `speculation` explorations in parallel on GPU 0."
- **Multi-branch integration**:
  > "Use `kern-explore` in `integrate` mode to combine `explore/weight-compression` and `explore/speculative-decoding` into `feat/lowbit-spec-tree` and verify combined gates."

## Key Guarantees

1. **Never dirties `master` / `main`**: Every exploration runs on an isolated
   `explore/<topic>` branch (with per-lane `git worktree`s) and integrates onto
   `feat/<combo>` for human review.
2. **Shared workflow-level GPU lock**: All parallel tracks and `integrate` runs
   synchronize on `.kern/explore/gpu<id>.lock` via read-only `flock(2)` with
   wait heartbeats and external compute-app idle checks.
3. **Falsify before building**: Phase 1 runs cheap probes/simulations to prune
   `NO-GO` ideas before writing full-stack production kernels.
4. **Pareto rigor**: Winners are chosen from combined static ABBA + live
   serving + accuracy/equivalence evidence, always retaining a one-flag rollback
   to the exact baseline manifest.
