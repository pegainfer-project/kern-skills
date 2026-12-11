---
name: kern-optimize
description: >-
  Orchestrate multi-agent, roofline-guided GPU kernel optimization campaigns
  inside any `kern-<model>` repository (created from `kern-template`) with
  durable crash- and quota-resumable state under `.kern/optimize/`.
  Self-contained orchestration with no dependency on harness-specific multi-agent
  or background-loop primitives: manages isolated `git clone --shared` worker
  lanes via `hmz` Ralph loops, read-only `flock` GPU locking, thermal-prewarmed
  ABBA benchmarking, anti-drift `e2e-logits` gating, scratch-worktree landing,
  and closing `report.md`, `roofline.md`, `pitfalls.md`, and `trace.md`
  deliverables. Use when optimizing a `kern` model repository or resuming an
  interrupted optimization campaign.
---

# kern-optimize

Run a durable, roofline-guided, multi-agent kernel optimization campaign inside
a `kern-<model>` repository (created from
[`kern-template`](https://github.com/pegainfer-project/kern-template)). All
campaign state persists atomically under `.kern/optimize/` (gitignored), so any
fresh session in Claude Code, Codex CLI, or Antigravity CLI can resume after a
reboot, crash, or API quota exhaustion.

> **Path convention**: Resolve `$SKILL_DIR` to the directory containing this
> `SKILL.md`. Run all commands from the target `kern-<model>` repository root.
> Whenever the orchestrator hits and resolves a non-trivial bug, tooling quirk,
> or measurement anomaly, append 2–3 raw bullets immediately to
> `.kern/optimize/pitfalls_inbox.md` (workers log theirs in
> `<lane>/repo/.kern-pitfalls.md`).

## Golden Rule: Always Check State First (Start vs. Resume)

Run this **first** on every invocation (whether starting or resuming):

```bash
if [ -f .kern/optimize/state.json ]; then
  python3 "$SKILL_DIR/scripts/optctl.py" status --reconcile
fi
```

- If `.kern/optimize/state.json` **does not exist** -> run **Phase 0**, then
  enter the **Orchestrator Event Loop**.
- If `.kern/optimize/state.json` **already exists** -> `--reconcile`:
  1. Marks dead tmux/PID lanes as `interrupted`.
  2. Cleans abandoned `.kern/optimize/land_tmp/` scratch worktrees (`main` is never dirtied).
  3. Recovers unqueued commits and `.kern-submit/` sandbox dropboxes into `queue.jsonl`.
  4. Prints `NEXT_ACTION: <ACTION>`.
  Follow `NEXT_ACTION` directly into the **Orchestrator Event Loop**.

---

## Phase 0: Initialize Campaign (Only When No `.kern/optimize/state.json` Exists)

1. **Verify prerequisites**: clean git tree on target branch, `kern`, `hmz`,
   `tmux`, weights path(s) (repeat `--weights` for external draft checkpoints),
   `workload` TOML, optional `guard` TOML, and a frozen `smoke_reference.parquet`
   baseline.
   - If `smoke_reference.parquet` does not exist yet, lock final `max_seqs` and
     `max_context` first, then record one on the verified baseline using
     [`Pegainfer/kern-prompts`](https://huggingface.co/datasets/Pegainfer/kern-prompts)
     (`smoke.parquet`):
     ```bash
     kern test e2e-logits record \
       --manifest artifacts/manifests/<arch>/<profile>.json \
       --kernels artifacts/kernels/<arch> \
       --weights <weights> \
       --gpu 0 \
       --questions <smoke.parquet> \
       --seed 42 \
       --out .kern/optimize/smoke_reference.parquet
     ```
2. **Step-0 Icebreaker Check (Beat the 600s Watchdog Before `init`)**:
   - `kern-run` enforces a 600s `HUNG` watchdog on `prime(max_context)` and each
     benchmark scenario. If an unoptimized scalar bringup kernel (e.g., naive
     MoE prefill or linearly-scaled static grid on 128K/1M context) would exceed
     600s during baseline `kern bench`, land a focused Step-0 icebreaker commit
     first (verified by `kern verify`, Level 0, and `e2e-logits`).
   - If an ultra-long `guard.toml` (e.g., 1M context) still exceeds 600s on
     initial prefill, leave `guard` empty at `init` and enable it in
     `config.toml` once the prefill bottleneck lands.
3. **Initialize `.kern/optimize/` and benchmark the immutable baseline bundle**:
   ```bash
   python3 "$SKILL_DIR/scripts/optctl.py" init \
     --arch <sm_arch> --profile <profile> --gpu 0 --hours <H> \
     --agent <hmz_agent_spec> \
     --weights <weights_dir> \
     --workload <workloads/serve.toml> \
     --guard <workloads/guard.toml> \
     --anchor-ref <path/to/smoke_reference.parquet>
   ```
   (Repeat `--weights <draft_dir>` if an external drafter is used; `init`
   auto-detects `tokenizer.json` and `tokenizer-compat/tokenizer.json`.)
4. **Run Roofline Analysis** (use `gpu-roofline` if installed):
   - Calibrate `.kern/optimize/hw_profile.json` once on an idle GPU (or under `gpu_lock.py`).
   - Score `.kern/optimize/bundles/current/bench.json` against `hw_profile.json`
     and `op_specs.json` to rank ops by **weighted recoverable GPU time**.
   - Fallback without `gpu-roofline`: run
     `python3 "$SKILL_DIR/scripts/eval_gate.py" score .kern/optimize/bundles/current/bench.json --top-ops 20`.

---

## Phase 1: Dispatch Disjoint Worker Lanes

Follow [prompts/DISPATCH_GUIDE.md](./prompts/DISPATCH_GUIDE.md):

1. Select `K` (typically 2–4) **non-overlapping** high-headroom op scopes
   (`%SOL < 70%`, or fusable glue bundled with an adjacent heavy op). Never
   assign the same op or `.cu` file to two lanes or dispatch `CLOSED`
   (`%SOL >= 85%`) ops.
2. Spawn each lane (stagger multiple `spawn` calls by ~3s so `hmz` daemon
   startup never races) with a concise brief (baseline ms, `%SOL`,
   `bound`/`floor`, `KernelWiki` / `ncu-report-skill` hints, and strict op
   boundaries):
   ```bash
   python3 "$SKILL_DIR/scripts/optctl.py" spawn \
     --lane <lane_name> \
     --scope "<op1,op2>" \
     --brief-file <brief.md> \
     --minutes <round_minutes>
   ```
   Each lane runs in an isolated `git clone --shared` repo via `hmz exec -f ralph_loop`
   inside `tmux` (`worker_supervisor.py`), with writable `.kern-notes.md` and
   `.kern-pitfalls.md` kept inside `<lane>/repo/`.

---

## Phase 2: Orchestrator Event Loop

Repeat until budget ends, all high-headroom ops hit `CLOSED`, or the user stops:

1. Run `optctl.py status --reconcile` and follow `NEXT_ACTION`:
   - **`LAND_QUEUE`** — Drain queued submissions one by one:
     ```bash
     python3 "$SKILL_DIR/scripts/optctl.py" land
     ```
     Each `land` runs inside an isolated scratch worktree (never dirtying `main`):
     1. Applies incremental lane commits (on top of the newer of
        `merge-base(target_branch, cand_sha)` and `last_landed_sha`, so rebased
        lanes never self-conflict) and initializes local submodules if any.
     2. Builds an immutable candidate bundle (`build_cmd` + `gen_cmd`).
     3. Runs `kern test` (passing base and candidate `--kernels` directories)
        against current `main`.
     4. Runs thermal-prewarmed ABBA `kern bench` (`pairs=2`, pair sign-agreement,
        external GPU idle check, SM clock-drift & host memory telemetry) +
        `guard.toml`.
     5. Runs `kern test e2e-logits` vs immutable `smoke_reference.parquet`
        (pass `--e2e-first` or set `e2e_first = true` in `config.toml` to run
        `e2e-logits` before ABBA and fail fast).
     6. Archives `check.log`, `ab_verdict.json`, and `e2e.log` into
        `.kern/optimize/logs/` before cleaning `land_tmp/`.
     7. On **PASS**: commits squash, fast-forwards `main`, atomically swaps
        `bundles/current`, updates `state.json` & `HISTORY.md`, and notifies
        active lanes via `inbox.jsonl`.
     8. On **FAIL** (including build errors or conflicts): records exact metrics
        in `state.decisions`, advances `queue_cursor`, and writes actionable
        `land_rejected` feedback to the lane's `inbox.jsonl`.
     - Pass `--dry-run` to evaluate without mutating git or state, or
       `--retry --submission <id|sha>` to re-evaluate after transient jitter or
       threshold updates.
     - Refresh roofline scores after each landing; retire `CLOSED` (`%SOL >= 85%`)
       lanes via `optctl.py retire` and re-dispatch freed slots.
     - If `main` improves > 3% or modifies adjacent ops, send a rebase hint via
       `optctl.py tell --lane <name> --kind rebase_request ...`.
   - **`RESUME_LANES`** — Check why lanes stopped:
     - If `paused_quota` and quota is not yet restored: report clearly and exit
       cleanly (`.kern/optimize/state.json` preserves full state for later resume).
     - After crash/reboot, watchdog exit, or quota reset (defaults to 3s stagger):
       ```bash
       python3 "$SKILL_DIR/scripts/optctl.py" resume-lanes --minutes <remaining_minutes>
       ```
   - **`SPAWN_LANES` / `SPAWN_OR_CONVERGE`** — Re-score `bundles/current/bench.json`.
     Spawn fresh disjoint lanes if meaningful recoverable time remains;
     otherwise finish with `optctl.py stop --converged`.
   - **`BUDGET_EXHAUSTED`** — Drain any remaining queue entries, then proceed
     to **Phase 3 (Clean Shutdown, Final Gates & Closing Docs)**.
   - **`WAIT`** — Wait without burning tokens until a submission arrives, a lane
     changes state, or 5 minutes pass:
     ```bash
     python3 "$SKILL_DIR/scripts/optctl.py" wait --timeout 300 --poll 5
     ```

2. **Two-Phase Precision Gating & Measurement Edge Cases**:
   - **Phase 1 -> Phase 2 tiered KL gates**: Harvest bit-exact / default-noise
     wins first (Phase 1, no `--kl`). Once bandwidth-bound and fusion wins are
     exhausted and only Tensor Core / output-quantization wins remain, unlock
     Phase 2 with tiered `config.toml` `[eval]` / `optctl.py land` guardrails
     against the **same frozen `smoke_reference.parquet`** (never re-record the
     anchor) and `--e2e-first`:
     - *Tier 2A (output-layer quantization, e.g., derived low-bit `lm_head`)*:
       tight KL and zero significant regret flips (e.g., `--kl 5e-4
       --median-kl 2e-5 --max-regret-05 0`).
     - *Tier 2B (cumulative intermediate Tensor Core / algorithmic rewrites)*:
       bounded mean/median KL and tail-regret caps (e.g., `--kl 2e-3
       --median-kl 5e-5 --max-regret-10 <0.05% of scored positions>
       --max-regret-20 0`), paired with final Level 2 Model Card benchmark
       validation before sign-off.
   - **Non-bit-identical prefill guard jitter**: If a prefill precision win
     passes `e2e-logits` and improves the primary workload, inspect
     `guard_deltas_pct` to check whether a guard regression came from MoE
     routing jitter on untouched decode ops.
   - **Unified-memory 2 MiB THP fragmentation**: If a large-KV (`> 40 GiB`)
     `guard.toml` run right after `e2e-logits` suddenly regresses untouched
     KV-reading ops 3×–15×, inspect `gpu_lock.py --telemetry`
     (`host_memory.normal_2m_plus_gib`) / `free -h` before suspecting kernels.
   - **Thermal clock drift & low-weight prefill gains**: On workstation/client
     GPUs with higher thermal jitter, use `--ab-pairs 3` (and `--retry` if an
     earlier run hit transient drift). For pure prefill wins whose low workload
     weight yields consistent negative deltas across all ABBA pairs but smaller
     than `-0.5%`, adjust `gain_threshold_pct` (e.g., `-0.25%`) selectively.
   - **Post-Phase-2 invariant sync**: After landing new shape-dispatch or tile
     boundaries, re-run `tests/unit/` and `tests/invariants/` and update any
     stale bit-exact cross-tile assertions while preserving strict top-1 checks.
   - **Known upstream `kern` quirks**: See
     [references/kern-bitlesson.md](./references/kern-bitlesson.md).

---

## Phase 3: Clean Shutdown, Final Verification & Closing Deliverables

1. Stop lanes cleanly: `python3 "$SKILL_DIR/scripts/optctl.py" stop --converged`
   (or `stop` when pausing).
2. Run final full sign-off on `main` (reproducible `scripts/build.py --pin` +
   `scripts/check.py`, Level 0 `tests/unit/` + `compute-sanitizer memcheck &
   synccheck`, Level 1 `tests/invariants/`, final `e2e-logits` check, and
   Level 2 Model Card benchmark via `tests/e2e/run_eval.py`). Commit only
   compact benchmark summaries (20–40 KB — never 3–7 MB raw CUPTI arrays),
   roofline text reports, and Level 2 summaries under `results/`.
3. Follow [references/closing_docs.md](./references/closing_docs.md) to emit
   all **four** gitignored closing documents under `.kern/optimize/`:
   - **`.kern/optimize/report.md`** — concise overview, before/after table,
     per-lane changes & dead-ends, and verification summary.
   - **`.kern/optimize/roofline.md`** — calibrated ceilings, before/after `%SOL`,
     4-layer physical decomposition proving `CLOSED`, and next step-function
     frontier.
   - **`.kern/optimize/pitfalls.md`** — aggregated from `pitfalls_inbox.md` +
     every `<lane>/repo/.kern-pitfalls.md`, triaged by permanent owner (`kern`
     PR / `kern-skills` / Hardware-OS / Numerics).
   - **`.kern/optimize/trace.md`** — run `optctl.py trace` first to extract
     exact multi-harness (`agy`/`claude`/`codex` + `hmz` + `events.jsonl`)
     wall-clock, pie charts, GPU lock wait, and token spikes, then add root-cause
     diagnosis and next-campaign speedup actions.
