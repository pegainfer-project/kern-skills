# kern-optimize

Harness-agnostic, crash- and quota-resumable multi-agent GPU kernel
optimization skill for `kern-<model>` repositories created from
[`kern-template`](https://github.com/pegainfer-project/kern-template).

Works identically across **Claude Code**, **OpenAI Codex CLI**, and
**Antigravity CLI** with no dependency on harness-specific orchestration
primitives (such as built-in swarm or goal modes). All state persists
atomically under `<repo>/.kern/optimize/` (gitignored).

## Requirements

- **[`hmz`](https://github.com/humanfia/humanize)** (`>= 0.3.0`) on `PATH` with
  the `ralph_loop` flow installed (drives each worker lane's stateless turn
  loop). Example agent specs (`ROLE=CLI/MODEL[:EFFORT]`):
  - `claude/claude-opus-5-5:max`
  - `codex/gpt-6.2-astra:max`
  - `agy/gemini-4-neon-xhigh`
- **`tmux`** on `PATH` (runs worker supervisors under session `kern-opt-<repo>`).
- [`kern`](https://github.com/pegainfer-project/kern) (`verify`, `test`, `test e2e-logits`, `bench`):
  build with `cargo build --release` and put `<kern>/target/release/kern` on
  `PATH` (e.g., symlink into `~/.local/bin/`), or set `KERN_BIN` / pass
  `--kern-bin`. Scripts auto-resolve in order: `--kern-bin` -> `KERN_BIN` ->
  `PATH` -> sibling `../kern/target/release/kern`.
- **Python 3.11+** (stdlib only — zero third-party Python dependencies).
- **Recommended companion skills** from
  [`kern-skills`](https://github.com/pegainfer-project/kern-skills):
  - `gpu-roofline` (practical `%SOL` ceilings & recoverable-time dispatch)
  - `ncu-report-skill` (stall & timeline profiling on `HIGH-HEADROOM` ops)
  - `KernelWiki` (Blackwell/Hopper kernel techniques & PR references)

### Installing `hmz` and `ralph_loop`

1. Install [`humanize`](https://github.com/humanfia/humanize) (`hmz`) via `uv`:
   ```bash
   uv tool install git+https://github.com/humanfia/humanize.git
   hmz --version
   ```
   (Ensure at least one coding agent CLI such as `claude`, `codex`, or `agy` is
   installed and authenticated on `PATH`.)
2. Install the `ralph_loop` flow from the built-in official
   [`flowverse`](https://github.com/humanfia/flowverse) index:
   - Run `hmz` to open the TUI, go to `/flows` -> **Flowverses**, select
     `ralph_loop`, and install its latest version.
   - Installed flows live under `~/.hmz/flowverses/official/installed/ralph_loop`
     and are invoked automatically via `hmz exec -f ralph_loop ...`.

## Usage

Inside any verified `kern-<model>` repository:

```text
Use `kern-optimize` to optimize this repo on GPU 0 for 8 hours with 3 workers
(hmz agent `codex/gpt-6.2-astra:max`), targeting `workloads/serve.toml` with
guard `workloads/guard.toml` and anchor `smoke_reference.parquet`.
```

### Resuming After Reboot, Crash, or Quota Exhaustion

Open a **fresh** session in any supported CLI inside the same repository:

```text
Resume `kern-optimize` in this repository.
```

The agent runs `optctl.py status --reconcile`, cleans abandoned scratch
worktrees, recovers any unqueued worker commits, preserves all prior accept /
reject decisions, and continues from the exact saved state.

## Directory Layout

```text
kern-optimize/
├── README.md                      # Requirements, install guide, usage, and guarantees
├── SKILL.md                       # Orchestrator SOP and event-loop state machine
├── prompts/
│   ├── WORKER_TASK.md             # Worker lane protocol (re-read from disk every turn)
│   └── DISPATCH_GUIDE.md          # Roofline-driven lane splitting guide
├── references/
│   ├── closing_docs.md            # Phase 3 `.kern/optimize/{report,roofline,pitfalls,trace}.md` spec
│   ├── cubin_extraction.md        # AOT-first CUDA/PTX cubin compilation & optional fallback recipes
│   ├── kern-bitlesson.md          # Known upstream kern CLI/runtime quirks & temporary workarounds
│   ├── manifest_v7_checklist.md   # kern schema v7 contract (`when`, `pdl`, `cluster`, `shared_mem`, `tensormap`)
│   └── state_schema.md            # `.kern/optimize/` directory and JSON/JSONL schemas
└── scripts/
    ├── optctl.py                  # Atomic state machine CLI (init/status/spawn/submit/land/wait/trace)
    ├── worker_supervisor.py       # Thin `hmz` supervisor with dynamic prompts & quota detection
    ├── gpu_lock.py                # Read-only flock(2) sandbox-safe GPU lease, --peek, --wait-timeout & telemetry
    ├── eval_gate.py               # Thermal-prewarmed ABBA, guard, `kern test`, e2e-logits guardrails
    └── analyze_trace.py           # Multi-harness (agy/claude/codex + hmz + events.jsonl) telemetry script
```

## Key Engineering Guarantees

1. **Sandbox-safe isolation**: Workers run in `git clone --shared` (private `.git`,
   writable `.kern-notes.md` / `.kern-pitfalls.md` / `.kern-submit/` inside
   `repo/`) and synchronize on a pre-created `.kern/optimize/gpu<id>.lock` opened
   read-only (`O_RDONLY` + `flock`, with `--peek` and `--wait-timeout` to prevent
   idle watchdog kills during long `land` gates).
2. **Never dirties `main`**: `optctl.py land` applies incremental lane commits
   (anchored at the newer of `merge-base(target, cand)` and `last_landed_sha`,
   safe across worker rebases) inside an isolated scratch worktree under
   `.kern/optimize/land_tmp/`, advances `main` via `git merge --ff-only`, and
   swaps `bundles/current` with a POSIX atomic symlink replace.
3. **No moving-baseline traps**: Each lane compares locally against its immutable
   `bundles/<base_sha>`, while `land` runs authoritative ABBA + guard +
   `e2e-logits` against current `main` and the frozen `smoke_reference.parquet`.
4. **Thermal & measurement hygiene**: `eval_gate.py ab` verifies no external GPU
   compute processes are running, pre-warms the GPU before Pair 1, interleaves
   ABBA, enforces pair sign agreement, and logs SM clock + host unified-memory
   telemetry. All `land` diagnostic logs (`check.log`, `ab_verdict.json`,
   `e2e.log`) are archived under `.kern/optimize/logs/`.
5. **Reproducible closing deliverables**: Phase 3 produces four orthogonal
   documents under `.kern/optimize/` (`report.md`, `roofline.md`, `pitfalls.md`,
   `trace.md`) backed by deterministic `optctl.py trace` telemetry across
   `agy`, `claude`, `codex`, and `hmz`.
