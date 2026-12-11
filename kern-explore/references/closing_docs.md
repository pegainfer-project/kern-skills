# Exploration & Integration Closing Deliverables

At the end of every exploration track (Mode A, Phase 3) or multi-branch
integration (Mode B, Step 4), write focused, orthogonal closing documents
under `.kern/` (gitignored), following the exact same Single-Source-of-Truth
discipline as `kern-bringup` and `kern-optimize`.

- **Single Exploration Track (`.kern/explore/<topic>/`)**: **4 orthogonal documents**
  (`report.md`, `pareto.md`, `pitfalls.md`, `trace.md`) — symmetric with
  `kern-optimize` (`pareto.md` is the exploration counterpart of `roofline.md`).
- **Multi-Branch Integration (`.kern/integrate/<combo>/`)**: **3 orthogonal documents**
  (`report.md`, `pitfalls.md`, `trace.md`) — symmetric with `kern-bringup`
  (cross-feature coupling and ablation live directly inside `report.md`).

| Scope | File | Audience & Decision | Ground Truth Sources |
| --- | --- | --- | --- |
| `explore/<topic>` | `report.md` | Maintainer / Merge reviewer: *Go/No-Go verdict, final design, end-to-end KPIs, verification gates, repro & rollback* | `state.json`, `HISTORY.md`, `abba/`, `eval/`, `git log` |
| `explore/<topic>` | `pareto.md` | Algorithm / Systems reviewer: *First-principles ceiling, falsified (`NO-GO`) paths, and full multi-dimensional Pareto frontier* | Phase 1 probe outputs, `abba/`, `eval/`, `state.json` |
| `explore/<topic>` | `pitfalls.md` | `kern` / `kern-skills` / model maintainers: *What broke, root cause, and permanent owner* | `.kern/explore/<topic>/pitfalls_inbox.md` + each `lanes/<lane>/.kern-pitfalls.md` |
| `explore/<topic>` | `trace.md` | Agent efficiency reviewer: *Where wall-clock, GPU lock wait, and tokens went, and how to speed up future explorations* | `scripts/analyze_trace.py --mode explore` + LLM bottleneck diagnosis |
| `integrate/<combo>` | `report.md` | Maintainer / Release reviewer: *Replay order, cross-feature coupling audit, `1 + 1 >= 2` ablation, combined gates, rollback* | `.kern/integrate/<combo>/state.json`, `abba/`, `eval/`, `git log` |
| `integrate/<combo>` | `pitfalls.md` | `kern` / `kern-skills` / model maintainers: *Merge/coupling traps & upstream quirks, owner-triaged* | `.kern/integrate/<combo>/pitfalls_inbox.md` |
| `integrate/<combo>` | `trace.md` | Agent efficiency reviewer: *Integration wall-clock, verification stalls, and token audit* | `scripts/analyze_trace.py --mode integrate` + LLM diagnosis |

## Universal Writing Rules

1. **Single Source of Truth (No Copy-Paste)**: Keep detailed falsification
   proofs and full candidate matrices in `pareto.md`, full pitfall write-ups in
   `pitfalls.md`, and full telemetry tables in `trace.md`. `report.md` cites
   only headline KPIs and links to the sibling docs.
2. **Concise Technical English by Default, Zero AI Fluff**: Default to concise
   technical English (matching `kern`, `kern-skills`, and `trace_raw.md` so
   pitfalls promote cleanly into upstream PRs/skills with lower token cost),
   unless the user explicitly requests another language. Lead with tables, exact
   file paths, commit SHAs, commands, and measured numbers.
3. **Storage Boundary (`.kern/` vs `results/` vs Optional `docs/explore/`)**:
   - `.kern/explore/<topic>/` and `.kern/integrate/<combo>/` (gitignored):
     authoritative closing docs (`report.md`, `pareto.md`, `pitfalls.md`,
     `trace.md`), raw ABBA JSONs, `eval/` logs, and `lanes/` worktrees.
   - `results/` (committed on `explore/<topic>` or `feat/<combo>`): compact
     summary JSONs (20–40 KB — never commit multi-MB raw CUPTI sample arrays).
   - Optional PR-facing `docs/explore/<topic>.md`: only if the branch is opened
     for human PR review, publish a concise copy/excerpt of `report.md` rather
     than maintaining a second divergent hand-written report.

---

## Part A: Exploration Track (`.kern/explore/<topic>/`)

### 1. `.kern/explore/<topic>/report.md`

Required sections:
1. **Executive Verdict & Scope**: `GO` (selected Pareto winner) or `NO-GO`
   (negative result), `base_sha` → `explore/<topic>` branch, hardware (`sm_*`),
   locked constraints (VRAM budget, prefill tolerance, immutable checkpoint,
   rollback flag), and headline KPIs with links to `pareto.md`, `pitfalls.md`,
   and `trace.md`.
2. **Final Design & Code Changes**: Concise architectural summary of the
   winning approach, modified files table (LOC delta, cubin SHA-256, register/
   spill status), and generator flags in `scripts/gen.py`.
3. **End-to-End Results Table**: Baseline vs. Winner across static ABBA
   (`serve.toml` p50 & p10 + `guard.toml`), live `kern-serve` (`TPS`, `TPOT`,
   `accept_len`), accuracy/fidelity (`e2e-logits` KL/regret or Same-Seed Golden
   Equivalence + Model Card benchmark), and net VRAM delta.
4. **Verification Gates & Reproduction / Rollback**: Gate pass table
   (`--verify-sha`, `check.py` / zero lane races, Level 0 unit + `memcheck` +
   `synccheck`, Level 1 invariants, accuracy, ABBA, live serving) plus exact
   commands to reproduce the winner and roll back bit-identically to baseline.

### 2. `.kern/explore/<topic>/pareto.md`

Prove rigorously **why every rejected path was pruned and why the selected
winner sits on the Pareto knee** (or why the entire topic is `NO-GO`):

1. **First-Principles Model & Ceiling Ledger**: Governing equation
   (e.g., byte/entropy ledger for `compression`; `TPS = AL / T_round` and
   unique active MoE expert bandwidth cost for `speculation`), baseline
   decomposition, and theoretical upper bound.
2. **Phase 1 Falsification Ledger (`NO-GO` Paths)**: Table of every rejected
   hypothesis with probe/simulation methodology, measured numbers, and physical
   reason for pruning before Phase 2 (negative results prevent repeat work).
3. **Multi-Dimensional Candidate Matrix**: Full comparison of all Phase 2
   candidates spanning conservative / balanced / aggressive tiers across:
   - Static ABBA (`p50`, `p10`, per-scenario decode vs. prefill guard);
   - Live `kern-serve` (`TPS`, `accept_len`, `T_round`, multi-temperature or
     long-context regimes);
   - Fidelity (`e2e-logits` mean/median KL, regret buckets, Model Card score,
     or Golden Equivalence);
   - Memory (net VRAM delta, workspace overhead).
4. **Pareto Knee Justification & Next Frontier**: Explain any static-vs-live
   ranking inversions (e.g., compression hurting `accept_len`, or CUPTI overlap
   illusion), justify the winning trade-off point, and state what remaining
   constraint gates the next step-function jump.

### 3. `.kern/explore/<topic>/pitfalls.md`

Maintain `.kern/explore/<topic>/pitfalls_inbox.md` **incrementally** (and have
every worktree lane append to `<lane>/.kern-pitfalls.md`) the moment a
non-trivial trap, hardware quirk, or upstream bug is diagnosed. At Phase 3,
distill into `pitfalls.md`:

1. **Top Owner-Triage Table**: Group every pitfall by permanent owner:
   - `kern` (upstream runtime / CLI / `kern-serve` / `e2e-logits` PR candidate)
   - `kern-skills` (`kern-explore`, `gpu_gate.py`, `analyze_trace.py`, track playbooks)
   - `Hardware / OS` (SM arch, unified memory, PDL/lane-join ordering, CUPTI illusion)
   - `Algorithm / Numerics` (quantization calibration, draft calibration, RNG depth alignment)
2. **Per-Item 4-Field Format**: **Symptom → Root Cause → Workaround Used →
   Permanent Fix / Owner**.

### 4. `.kern/explore/<topic>/trace.md`

**Never eyeball raw JSONL transcripts manually.** Compute exact telemetry first:

1. Run the deterministic analyzer:
   ```bash
   python3 "$SKILL_DIR/scripts/analyze_trace.py" \
     --repo . --mode explore --topic <topic> \
     --out .kern/explore/<topic>/trace_raw.md \
     --json-out .kern/explore/<topic>/trace_raw.json
   ```
   (Pass `--since <ISO>` / `--until <ISO>` or `--session <id>` when multiple
   concurrent topics or historical campaigns exist in the same repository.)
2. Assemble `.kern/explore/<topic>/trace.md` containing:
   - **Exact Telemetry Tables & Mermaid Pie Chart** from `trace_raw.md`
     (wall-clock, per-session/worktree time & tokens, category breakdown,
     observed `gpu_gate` / `gpu_lock` wait, failure/rework cost, top slowest
     calls, top uncached-input token spikes).
   - **Phase 0–3 Time Breakdown**: map wall-clock time to Phase 0 ceiling lock,
     Phase 1 probes/primitives, Phase 2 candidate builds & evaluation, and
     Phase 3 sign-off.
   - **Stall & Waste Diagnosis**: top 3–5 time or token sinks (e.g., GPU lock
     contention between parallel tracks, cold worktree rebuilds, failed probe
     rework, context compactions).
   - **Next-Exploration Acceleration Playbook**: 3–5 concrete, quantified fixes.

---

## Part B: Multi-Branch Integration (`.kern/integrate/<combo>/`)

Emit **3 orthogonal documents** under `.kern/integrate/<combo>/`:

### 1. `.kern/integrate/<combo>/report.md`
1. **Integration Plan & Replay Order**: Shared `base_sha`, merged
   `explore/<topic>` branches and commits, clean atomic replay order on
   `feat/<combo>`, and rollback flags.
2. **Cross-Feature Coupling Audit**: Explicit checks for interaction effects
   (e.g., compression impact on new speculative tree `accept_len`, faster GEMV
   impact on multi-stream `Call.lane` bubble ratios, feature-off control parity).
3. **Compounding Ablation Table (`1 + 1 >= 2`)**: Side-by-side static ABBA
   (`serve.toml` + `guard.toml`) and live multi-temperature / long-context
   `kern-serve` comparison across `master` vs. each constituent `explore/*`
   track vs. combined `feat/<combo>`, plus fidelity and net VRAM delta.
4. **Combined Verification Gates & Handoff**: Full `--verify-sha`, `check.py`,
   Level 0 (`tests/unit/` + `memcheck` + `synccheck`), Level 1 invariants,
   `e2e-logits` (both feature-off and integrated default), and Model Card eval.

### 2. `.kern/integrate/<combo>/pitfalls.md`
Aggregated from `.kern/integrate/<combo>/pitfalls_inbox.md` using the same
**Owner-Triage Table** + **4-Field Format** (focusing on merge/coupling traps,
cross-feature numerical shifts, and upstream/tooling quirks).

### 3. `.kern/integrate/<combo>/trace.md`
1. Run:
   ```bash
   python3 "$SKILL_DIR/scripts/analyze_trace.py" \
     --repo . --mode integrate --topic <combo> \
     --out .kern/integrate/<combo>/trace_raw.md \
     --json-out .kern/integrate/<combo>/trace_raw.json
   ```
2. Assemble `.kern/integrate/<combo>/trace.md` with telemetry tables, Mermaid
   pie chart, bottleneck diagnosis, and next-integration speedup actions.
