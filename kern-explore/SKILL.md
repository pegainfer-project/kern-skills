---
name: kern-explore
description: >-
  Run first-principles frontier exploration campaigns inside a `kern-<model>`
  repository once standard roofline optimization reaches hardware ceilings —
  covering parallel tracks such as weight/KV compression and speculative
  decoding, plus multi-branch `integrate` composition. Manages isolated
  `explore/<topic>` branches and git worktrees, shared `.kern/explore/gpu<id>.lock`
  GPU serialization, Phase 1 falsification probes before full-stack builds,
  multi-dimensional Pareto verification, and closing `report.md` / `pareto.md` /
  `pitfalls.md` / `trace.md` deliverables.
---

# kern-explore

Explore algorithmic and systems frontiers inside a verified, roofline-saturated
`kern-<model>` repository (created from
[`kern-template`](https://github.com/pegainfer-project/kern-template)) without
ever polluting `master` / `main`.

> **Path convention**: Resolve `$SKILL_DIR` to the directory containing this
> `SKILL.md`. Run all commands from the target `kern-<model>` repository root.
> Store exploration/integration state and closing deliverables under
> `.kern/explore/` and `.kern/integrate/` (gitignored); commit only compact
> summary JSONs under `results/` (plus an optional PR-facing copy of
> `report.md` under `docs/explore/`).

## Positioning (Bringup vs. Optimize vs. Explore)

| Skill | Goal | Branch Policy | Primary Lever |
| --- | --- | --- | --- |
| `kern-bringup` | 0 -> 1 verified baseline | target branch | Correctness, cubins, manifest v7, Level 0–2 gates |
| `kern-optimize` | Exploit fixed algorithm to hardware SOL | `ff-only` onto `main` | Roofline-guided micro-optimization, fusion, tiling |
| `kern-explore` | **Break past SOL via new algorithms / formats** | **Isolated `explore/<topic>` & `feat/<combo>`** | Compression, speculative trees/sampling, scheduling, multi-track integration |

## Two-Level Parallelism & Shared GPU Hygiene

1. **Inter-track parallelism (orthogonal directions run concurrently)**:
   - Different exploration topics (e.g., `compression` and `speculation`) live on
     independent branches (`explore/<topic>`) with independent state directories
     (`.kern/explore/<topic>/`) and can run simultaneously in separate sessions
     or as parallel subagents dispatched from one coordinator.
   - To avoid git `HEAD` collisions between concurrent tracks, keep the main
     repository working tree clean on `master` / `main` and mount each track's
     branch in its own worktree (`.kern/explore/<topic>/worktree/` and Phase 1–2
     sub-lanes under `.kern/explore/<topic>/lanes/<lane>/`).
   - All concurrent tracks on the same GPU **must share one workflow-level lock**:
     `.kern/explore/gpu<id>.lock` (pre-created once at Phase 0 and opened
     read-only via `scripts/gpu_gate.py`, which resolves `<main-repo>` safely
     even from inside `git worktree` lanes). Multi-GPU hosts use one lock per
     GPU (`gpu0.lock`, `gpu1.lock`, ...).
2. **Intra-track staged gating (falsify before building)**:
   - Inside each track, **Phase 1** runs cheap scientific probes/simulations in
     parallel with foundational kernel primitives across isolated `git worktree`
     lanes.
   - At the **Phase 1 -> Phase 2 gate**, prune every `NO-GO` hypothesis using
     quantitative evidence before investing in full-stack integration.

## Track Selection

Load only the track playbook(s) relevant to the user's request:
- **Compression / Quantization** (`compression`):
  [tracks/compression.md](./tracks/compression.md) — weight/KV bitwidth
  reduction, entropy auditing, fake-quant sensitivity scans, low-bit kernel
  microbenchmarks, Pareto recipe selection.
- **Speculative Decoding & Round Execution** (`speculation`):
  [tracks/speculation.md](./tracks/speculation.md) — dynamic trees, Exact-Match
  vs. Rejection Sampling trade-offs, real-routing telemetry simulation, native
  schema v7 multi-stream overlap (`Call.lane` / `Call.after`).
- **Custom / New Frontier Topic**: Follow the 4-phase workflow below directly
  and record findings under `.kern/explore/<topic>/`.
- **Multi-Track Integration (`integrate`)**: Jump to **Mode B: Integrate** once
  two or more `explore/<topic>` branches have passed standalone verification.

---

## Mode A: Single- or Multi-Track Exploration

Check for resumable state first: if `.kern/explore/<topic>/state.json` exists,
read `state.json`, `pitfalls_inbox.md`, and `HISTORY.md` (see
[references/state_schema.md](./references/state_schema.md)) and continue from
the recorded phase.

### Phase 0: First-Principles Ceiling & Constraint Lock

1. Pre-create the shared lockfile once (`mkdir -p .kern/explore && touch
   .kern/explore/gpu<id>.lock`) and create an isolated branch `explore/<topic>`
   from a clean baseline commit (mounted in `.kern/explore/<topic>/worktree/`
   so `master` / `main` stays untouched even when multiple tracks run in
   parallel).
2. Establish the **governing physical equation** and complete resource ledger
   (e.g., bytes-per-step / Shannon entropy for compression; `TPS = AL / T_round`
   and expert-union bandwidth cost for speculation).
3. Lock **non-negotiable constraints** in `.kern/explore/<topic>/state.json`
   (including `created_at` UTC ISO timestamp for `analyze_trace.py`):
   - Immutable on-disk checkpoint, zero runtime JIT, valid schema v7 manifest.
   - Explicit memory overhead budget, zero prefill regression tolerance, and an
     exact rollback flag (e.g., `--<feature> none` emitting a manifest identical
     to baseline).
   - Immutable baseline artifacts (`smoke_reference.parquet`, baseline ABBA
     bundle, hardware profile).

### Phase 1: Parallel Probes & Foundational Primitives

Spawn 2–4 isolated `git worktree` lanes under `.kern/explore/<topic>/lanes/`
(with offline submodule init, copied `build/` caches to avoid cold rebuilds,
and shared `.venv` symlink) to run **two complementary workstreams in parallel**:

1. **Low-cost falsification probe(s)**:
   - Measure real-checkpoint behavior *before* writing full-stack production
     kernels (e.g., offline weight statistics + `mode=0`-verified fake-quant
     sweep, or real-checkpoint routing/probability telemetry simulator).
   - Explicitly record what gets ruled out (`NO-GO`) and why.
2. **Foundational kernel / layout prototypes**:
   - Build and microbenchmark core primitives under cold-DRAM conditions
     (rotating buffer pool `>= 4x` L2) with `ptxas -v` verification
     (`STACK:0 LOCAL:0`, `regs * threads <= 65536`) and `compute-sanitizer`.

**Phase 1 -> Phase 2 Decision Gate**: Review probe results, update
`state.json`, append solved traps/quirks to `pitfalls_inbox.md` (and
`<lane>/.kern-pitfalls.md`), skip all `NO-GO` branches, and lock the exact
candidate matrix for Phase 2.

### Phase 2: Candidate Matrix & Multi-Dimensional Pareto Verification

1. Implement the surviving candidate tiers (typically 2–3 points spanning
   conservative, balanced Pareto, and aggressive) behind clean declarative
   generator flags in `scripts/gen.py`.
2. Evaluate **both static and live serving metrics** under
   `scripts/gpu_gate.py` (always holding `.kern/explore/gpu<id>.lock` and
   verifying GPU idle state):
   - **Build & Static**: `scripts/build.py --arch <sm> --verify-sha`,
     `scripts/gen.py`, `scripts/check.py` (`kern verify`, zero lane races),
     explicit rollback flag verified bit-identical to baseline.
   - **Level 0**: full `tests/unit/` + `compute-sanitizer --tool memcheck` and
     `--tool synccheck`.
   - **Level 1**: full `tests/invariants/` suite.
   - **Accuracy / Fidelity**:
     - Lossless tracks: Same-Seed Golden Equivalence (`rows=R` vs `rows=1`) +
       zero-delta `e2e-logits` vs frozen anchor.
     - Lossy tracks: full `e2e-logits` (`mean_kl`, `median_kl`, `regret >= 1/2`)
       + Model Card benchmark(s) (e.g., GSM8K).
   - **Performance**: thermal-prewarmed ABBA on `workloads/serve.toml` (3 pairs
     for final winner) and `workloads/guard.toml` **plus** live `kern-serve`
     end-to-end throughput & `accept_len` across representative regimes.
   - *Critical rule*: Never pick a winner from static `kern bench` alone — live
     serving can invert rankings whenever a change alters speculative
     `accept_len` or acceptance-dependent commit work.
   - *Known upstream `kern` quirks*: See
     [references/kern-bitlesson.md](./references/kern-bitlesson.md) before
     running `kern-serve`, `e2e-logits`, or long-context unified-memory guards.

### Phase 3: Closing Deliverables & Handoff (`.kern/explore/<topic>/`)

1. Select the Pareto winner (or declare the whole topic `NO-GO` if nothing beats
   baseline cleanly — negative results are valuable deliverables).
2. Follow [references/closing_docs.md](./references/closing_docs.md) to emit
   all **four** orthogonal closing documents under `.kern/explore/<topic>/`
   (gitignored):
   - **`.kern/explore/<topic>/report.md`** — Go/No-Go verdict, final design,
     end-to-end results table, verification gates, and repro/rollback commands.
   - **`.kern/explore/<topic>/pareto.md`** — first-principles ceiling ledger,
     Phase 1 `NO-GO` falsification proofs, full candidate matrix (static ABBA
     + live serving + fidelity + VRAM), and Pareto knee justification.
   - **`.kern/explore/<topic>/pitfalls.md`** — distilled from
     `pitfalls_inbox.md` + each `<lane>/.kern-pitfalls.md`, triaged by
     permanent owner (`kern` PR / `kern-skills` / `Hardware-OS` /
     `Algorithm-Numerics`).
   - **`.kern/explore/<topic>/trace.md`** — run
     `python3 "$SKILL_DIR/scripts/analyze_trace.py" --repo . --mode explore --topic <topic>`
     first, then add Phase 0–3 breakdown, stall/GPU-wait diagnosis, and
     next-exploration speedup actions.
3. Commit only compact benchmark/eval summary JSONs under `results/` (and
   optionally publish `report.md` to `docs/explore/<topic>.md` when opening a
   branch for PR review — never maintain two divergent hand-written reports).
4. Remove temporary Phase 1–2 `lanes/` worktrees (`git worktree remove`) once
   curated commits are on `explore/<topic>`, update `.kern/explore/<topic>/state.json`
   (`updated_at`) and `HISTORY.md`, and **do not merge to `master` / `main` or
   push** without explicit user approval.

---

## Mode B: Integrate (`feat/<combo>`)

Use `integrate` to combine two or more verified `explore/<topic>` branches into
one cohesive feature branch (`feat/<combo>`) with workspace under
`.kern/integrate/<combo>/` (check `.kern/integrate/<combo>/state.json` first if
resuming an interrupted integration).

1. **Plan clean replay order**: Create `feat/<combo>` from the shared base
   commit (mounted in `.kern/integrate/<combo>/worktree/` if other tracks are
   active) and apply features in dependency order (e.g., weight/layout changes
   first, speculative/control-flow changes second, multi-stream lane overlap
   last) using clean atomic commits.
2. **Audit cross-feature coupling** (not just git merge conflicts):
   - Does lossy compression preserve speculative `accept_len` on the new tree?
   - Does faster GEMV/MMA change bubble ratios for multi-stream `Call.lane`
     overlap (verify no regression vs. `lanes` off)?
   - Does `recipe=none` / feature-off still match baseline cleanly?
3. **Run full combined gates** under `.kern/explore/gpu<id>.lock`:
   - Reproducible build (`--verify-sha`) + `scripts/check.py` (`kern verify`);
   - Full `tests/unit/` + `memcheck` + `synccheck`;
   - Full `tests/invariants/`;
   - Full `e2e-logits` (both feature-off control and integrated default);
   - Thermally-prewarmed ABBA (`serve.toml` + `guard.toml`) vs. `master` AND
     component ablation where coupling is plausible;
   - Live multi-temperature / long-context `kern-serve` suite verifying the
     combined stack achieves genuine compounding speedup (`1 + 1 >= 2`).
4. Follow [references/closing_docs.md](./references/closing_docs.md) to emit
   all **three** closing documents under `.kern/integrate/<combo>/`
   (`report.md` with replay order, coupling audit, and `1 + 1 >= 2` ablation
   table; owner-triaged `pitfalls.md`; and `trace.md` via
   `analyze_trace.py --mode integrate --topic <combo>`). Commit compact summary
   JSONs under `results/` on `feat/<combo>`, keeping `master` untouched until
   user review.

---

## `gpu_gate.py` Command Quick-Reference

All GPU commands (probes, unit tests, sanitizers, ABBA, `e2e-logits`, live
`kern-serve`) must run through `scripts/gpu_gate.py`, which automatically
resolves `<main-repo>/.kern/explore/gpu<id>.lock` even from inside worktrees:

```bash
# Wrap any GPU command under the shared lock (+ idle check & timeout)
python3 "$SKILL_DIR/scripts/gpu_gate.py" run --gpu 0 --wait-idle -- pytest tests/unit/

# Thermally-prewarmed interleaved ABBA (reports p50 + p10 + per-scenario + guard deltas;
# pass --base-kernels / --cand-kernels when --base / --cand are manifest JSON paths)
python3 "$SKILL_DIR/scripts/gpu_gate.py" ab --gpu 0 --pairs 3 \
  --base <base_bundle_or_manifest> --cand <cand_bundle_or_manifest> \
  --workload workloads/serve.toml --guard workloads/guard.toml \
  --weights <weights_dir> --out-dir .kern/explore/<topic>/abba/<cand>

# Anti-drift e2e-logits check against frozen anchor
python3 "$SKILL_DIR/scripts/gpu_gate.py" e2e-smoke --gpu 0 \
  --cand <cand_bundle> --weights <weights_dir> \
  --reference .kern/bringup/smoke_reference.parquet \
  --out .kern/explore/<topic>/eval/<cand>_e2e
```

## References & Utilities

- State & directory schema: [references/state_schema.md](./references/state_schema.md)
- Closing deliverables (`report`, `pareto`, `pitfalls`, `trace`):
  [references/closing_docs.md](./references/closing_docs.md)
- Known upstream `kern` quirks & temporary workarounds:
  [references/kern-bitlesson.md](./references/kern-bitlesson.md)
- Shared GPU lock, idle guard, ABBA, and `e2e-logits` helper:
  [scripts/gpu_gate.py](./scripts/gpu_gate.py)
- Multi-harness agent trace & GPU-wait analyzer:
  [scripts/analyze_trace.py](./scripts/analyze_trace.py)
