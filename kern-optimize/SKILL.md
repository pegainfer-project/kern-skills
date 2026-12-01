---
name: kern-optimize
description: >-
  Orchestrate multi-agent, roofline-guided GPU kernel optimization campaigns
  inside any `kern-<model>` repository (created from `kern-template`) with
  durable crash- and quota-resumable state under `.kern/optimize/`.
  Self-contained orchestration with no dependency on harness-specific
  multi-agent or background-loop primitives: manages isolated
  `git clone --shared` worker lanes via `hmz` Ralph loops, read-only `flock`
  GPU locking, thermal-prewarmed ABBA benchmarking, anti-drift `e2e-logits`
  gating, and scratch-worktree landing. Use when optimizing a `kern` model
  repository or resuming an interrupted optimization campaign.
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

1. Verify prerequisites: clean git tree on target branch, `kern`, `hmz`, `tmux`,
   weights path, `workload` TOML, optional `guard` TOML, and a frozen
   `smoke_reference.parquet` baseline.
   - If `smoke_reference.parquet` does not exist yet, record one on the verified
     baseline using [`Pegainfer/kern-prompts`](https://huggingface.co/datasets/Pegainfer/kern-prompts):
     ```bash
     kern test e2e-logits record \
       --manifest artifacts/manifests/<arch>/<profile>.json \
       --kernels artifacts/kernels/<arch> \
       --weights <weights> \
       --gpu 0 \
       --questions <questions.parquet> \
       --seed 42 \
       --out .kern/optimize/smoke_reference.parquet
     ```
2. Initialize `.kern/optimize/` and build/benchmark the immutable baseline bundle:
   ```bash
   python3 "$SKILL_DIR/scripts/optctl.py" init \
     --arch <sm_arch> --profile <profile> --gpu 0 --hours <H> \
     --agent <hmz_agent_spec> \
     --weights <weights_dir> \
     --workload <workloads/serve.toml> \
     --guard <workloads/guard.toml> \
     --anchor-ref <path/to/smoke_reference.parquet>
   ```
3. Run **Roofline Analysis** (use `gpu-roofline` if installed):
   - Calibrate `.kern/optimize/hw_profile.json` once on an idle GPU (or under `gpu_lock.py`).
   - Score `.kern/optimize/bundles/current/bench.json` against `hw_profile.json`
     and `op_specs.json` to rank ops by **weighted recoverable GPU time**.
   - Fallback without `gpu-roofline`: run
     `python3 "$SKILL_DIR/scripts/eval_gate.py" score .kern/optimize/bundles/current/bench.json --top-ops 20`.

---

## Phase 1: Dispatch Disjoint Worker Lanes

Follow [prompts/DISPATCH_GUIDE.md](./prompts/DISPATCH_GUIDE.md):

1. Select `K` (typically 2-4) **non-overlapping** high-headroom op scopes
   (`%SOL < 70%`, or fusable glue bundled with an adjacent heavy op). Never
   assign the same op to two lanes or dispatch `CLOSED` (`%SOL >= 85%`) ops.
2. Spawn each lane with a concise brief (baseline ms, `%SOL`, `bound`/`floor`,
   [`kern-atlas`](https://github.com/pegainfer-project/kern-atlas) / `KernelWiki`
   hints, and strict op boundaries):
   ```bash
   python3 "$SKILL_DIR/scripts/optctl.py" spawn \
     --lane <lane_name> \
     --scope "<op1,op2>" \
     --brief-file <brief.md> \
     --minutes <round_minutes>
   ```
   Each lane runs in an isolated `git clone --shared` repo via `hmz exec -f ralph_loop`
   inside `tmux` (`worker_supervisor.py`).

---

## Phase 2: Orchestrator Event Loop

Repeat until budget ends, all high-headroom ops hit `CLOSED`, or the user stops:

1. Run `optctl.py status --reconcile` and follow `NEXT_ACTION`:
   - **`LAND_QUEUE`** - Drain queued submissions one by one:
     ```bash
     python3 "$SKILL_DIR/scripts/optctl.py" land
     ```
     Each `land` runs inside an isolated scratch worktree (never dirtying `main`):
     1. Applies incremental lane commits (`last_landed_sha..cand_sha`) onto
        latest `main` and initializes local submodules.
     2. Builds an immutable candidate bundle (`build_cmd` + `gen_cmd`).
     3. Runs `kern test` (`+candidate` shim) vs current `main`.
     4. Runs thermal-prewarmed ABBA `kern bench` (`pairs=2`, pair sign-agreement
        and SM clock-drift checks) + `guard.toml`.
     5. Runs `kern test e2e-logits` vs immutable `smoke_reference.parquet`.
     6. On **PASS**: commits squash, fast-forwards `main`, atomically swaps
        `bundles/current`, updates `state.json` & `HISTORY.md`, and notifies
        active lanes via `inbox.jsonl`.
     7. On **FAIL** (including build errors or conflicts): records exact metrics
        in `state.decisions`, advances `queue_cursor`, and writes actionable
        `land_rejected` feedback to the lane's `inbox.jsonl`.
     - Pass `--dry-run` to evaluate without mutating git or state.
     - Refresh roofline scores after each landing; retire `CLOSED` (`%SOL >= 85%`)
       lanes via `optctl.py retire` and re-dispatch freed slots.
     - If `main` improves > 3% or modifies adjacent ops, send a rebase hint via
       `optctl.py tell --lane <name> --kind rebase_request ...`.
   - **`RESUME_LANES`** - Check why lanes stopped:
     - If `paused_quota` and quota is not yet restored: report clearly and exit
       cleanly (`.kern/optimize/state.json` preserves full state for later resume).
     - After crash/reboot or quota reset:
       ```bash
       python3 "$SKILL_DIR/scripts/optctl.py" resume-lanes --minutes <remaining_minutes>
       ```
   - **`SPAWN_LANES` / `SPAWN_OR_CONVERGE`** - Re-score `bundles/current/bench.json`.
     Spawn fresh disjoint lanes if meaningful recoverable time remains;
     otherwise finish with `optctl.py stop --converged`.
   - **`BUDGET_EXHAUSTED`** - Drain any remaining queue entries, then proceed
     to **Phase 3 (Clean Shutdown & Reporting)**.
   - **`WAIT`** - Wait without burning tokens until a submission arrives, a lane
     changes state, or 5 minutes pass:
     ```bash
     python3 "$SKILL_DIR/scripts/optctl.py" wait --timeout 300 --poll 5
     ```

2. **Measurement Edge Cases**:
   - **Non-bit-identical prefill guard jitter**: If a prefill precision win
     passes `e2e-logits` and improves the primary workload, inspect
     `guard_deltas_pct` to check whether a guard regression came from MoE
     routing jitter on untouched decode ops.
   - **Thermal clock drift**: If `eval_gate.py` reports `telemetry_ok: false`
     (`clock_drift_pct > 6%`), re-run `optctl.py land --ab-pairs 3` once GPU
     clocks stabilize before rejecting a promising commit.

---

## Phase 3: Clean Shutdown & Reporting

1. Run `python3 "$SKILL_DIR/scripts/optctl.py" stop --converged` (or `stop` when pausing).
2. Report total speedup (`baseline_score_ms -> current_score_ms`), landed vs.
   rejected commits from `.kern/optimize/HISTORY.md`, remaining roofline
   headroom, and optionally archive a summary in `results/`.
