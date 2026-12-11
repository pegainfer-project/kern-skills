# `.kern/explore/` & `.kern/integrate/` Persistent State Schema

All campaign state and authoritative closing deliverables live under `.kern/`
(gitignored), mirroring `kern-bringup` and `kern-optimize`. Commit only compact
benchmark/eval summary JSONs under `results/` (plus an optional PR-facing copy
of `report.md` under `docs/explore/` when opening a branch for review).

## Directory Layout

```text
<repo>/
├── results/                           # Compact committed benchmark & eval summaries (20-40 KB JSONs)
└── .kern/
    ├── explore/
    │   ├── gpu<id>.lock               # Pre-created empty lockfile shared by ALL parallel explore & integrate runs
    │   └── <topic>/                   # Independent per-topic workspace (e.g. compression, speculation)
    │       ├── state.json             # Phase, timestamps, constraints, baseline, lanes, winner, decisions
    │       ├── HISTORY.md             # Chronological milestone, commit SHA & gate log
    │       ├── pitfalls_inbox.md      # Incremental scratchpad of bugs/quirks logged as they are solved
    │       ├── report.md              # Closing doc 1: Go/No-Go verdict, design, headline KPIs, gates, rollback
    │       ├── pareto.md              # Closing doc 2: First-principles ceiling, NO-GO proofs, full Pareto matrix
    │       ├── pitfalls.md            # Closing doc 3: Owner-triaged 4-field pitfalls (distilled from inbox + lanes)
    │       ├── trace.md               # Closing doc 4: Agent time/token/GPU-wait telemetry & diagnosis
    │       ├── worktree/              # Track's `explore/<topic>` checkout (keeps main repo clean on master)
    │       ├── lanes/
    │       │   └── <lane>/            # Temporary Phase 1-2 `git worktree` (offline submodules, copied build/, .venv symlink)
    │       │       └── .kern-pitfalls.md  # Lane-local raw pitfall notes merged into pitfalls.md at Phase 3
    │       ├── abba/                  # Thermally-prewarmed ABBA benchmark JSONs & summaries
    │       └── eval/                  # Live kern-serve logs, e2e-logits logs, golden equivalence, benchmarks
    └── integrate/
        └── <combo>/                   # Multi-track integration workspace (e.g. lowbit-spec-tree)
            ├── state.json             # Combined branch metadata, timestamps, replay order, coupling checks, gates
            ├── pitfalls_inbox.md      # Incremental integration/coupling pitfall notes
            ├── report.md              # Closing doc 1: Replay order, coupling audit, 1+1>=2 ablation, gates
            ├── pitfalls.md            # Closing doc 2: Owner-triaged integration/coupling pitfalls
            ├── trace.md               # Closing doc 3: Integration trace telemetry & diagnosis
            ├── worktree/              # Optional `feat/<combo>` checkout when running alongside other tracks
            ├── abba/                  # Combined ABBA vs master & component ablations
            └── eval/                  # Combined unit/sanitizer/invariant/e2e-logits/live serving results
```

## File Schemas

### 1. `.kern/explore/<topic>/state.json`
Recommended top-level keys (keep flat and atomic via temp write + `os.replace`):
- `schema_version`: `1`
- `topic`: short identifier (e.g., `"compression"`, `"speculation"`)
- `created_at` / `updated_at`: UTC ISO-8601 timestamps (used by `scripts/analyze_trace.py --mode explore --topic <topic>` to bracket campaign telemetry)
- `base_branch` / `base_sha`: starting reference branch and 40-char SHA
- `explore_branch`: isolated branch receiving curated commits (e.g., `"explore/weight-compression"`)
- `gpu_lock`: relative path `".kern/explore/gpu<id>.lock"`
- `phase`: `"phase0_init" | "phase1_probe" | "phase2_eval" | "phase3_report" | "complete" | "no_go"`
- `constraints`: explicit hard bounds (VRAM budget, prefill tolerance, rollback flag)
- `baseline`: frozen baseline metrics (ABBA ms, `e2e-logits` baseline KL, live serving TPS/`accept_len`, benchmark scores)
- `lanes`: map `<lane_name>` -> `{phase, branch, worktree, status, commit, summary}`
  - `status` values: `"running" | "done" | "merged" | "skipped_no_go" | "blocked"`
- `winner`: selected recipe/configuration, cubin SHA-256, net VRAM delta, and `gates` verdict map
- `decisions`: list of concise Go / No-Go decisions with quantitative justification

### 2. `.kern/integrate/<combo>/state.json`
Recommended top-level keys:
- `schema_version`: `1`
- `combo`: short identifier (e.g., `"lowbit-spec-tree"`)
- `created_at` / `updated_at`: UTC ISO-8601 timestamps (used by `scripts/analyze_trace.py --mode integrate --topic <combo>`)
- `base_branch` / `base_sha`: shared reference commit
- `integrate_branch`: target feature branch (e.g., `"feat/lowbit-spec-tree"`)
- `source_branches`: ordered list of constituent `explore/<topic>` branches and SHAs replayed onto `integrate_branch`
- `gpu_lock`: relative path `".kern/explore/gpu<id>.lock"`
- `coupling_checks`: map of cross-feature interaction verdicts (e.g., `compression_vs_accept_len`, `gemv_vs_lane_overlap`, `feature_off_parity`)
- `gates`: combined gate verdict map (`verify_sha`, `check`, `unit`, `sanitizer`, `invariants`, `e2e_logits`, `abba`, `live_serve`, `model_card`)

### 3. `pitfalls_inbox.md`, `HISTORY.md` & Closing Deliverables
- **`pitfalls_inbox.md`** (plus per-lane `<lane>/.kern-pitfalls.md`): Append
  2–3 raw bullets the moment a hardware trap, numerical anomaly, or upstream
  quirk is solved so context compactions never erase early findings. At Phase 3,
  distill into `pitfalls.md` per [closing_docs.md](./closing_docs.md).
- **`HISTORY.md`**: Chronological phase transitions, gate results, and commit
  SHAs for quick auditability.
- **Closing docs**: Always follow [closing_docs.md](./closing_docs.md) —
  4 orthogonal docs for `explore/<topic>` (`report.md`, `pareto.md`,
  `pitfalls.md`, `trace.md`) and 3 for `integrate/<combo>` (`report.md`,
  `pitfalls.md`, `trace.md`).

### 4. Shared Lock Discipline (`.kern/explore/gpu<id>.lock`)
- Always pre-create `.kern/explore/gpu<id>.lock` once at Phase 0 and open it
  read-only (`O_RDONLY` + `flock(2)`) via `scripts/gpu_gate.py`.
- Keeping the lock at `.kern/explore/gpu<id>.lock` (above `<topic>/`) ensures
  multiple concurrent tracks (e.g., `compression` + `speculation`) and
  `integrate` runs never collide on the same GPU.
