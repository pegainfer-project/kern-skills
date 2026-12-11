# `.kern/optimize/` Persistent State Schema & Resume Semantics

All optimization campaign state lives inside `<repo>/.kern/optimize/` (gitignored).
No orchestrator memory is kept solely in an LLM context window.

## Directory Layout

```text
<repo>/.kern/optimize/
├── config.toml                  # Immutable run parameters (arch, gpu, agent, commands, gates)
├── state.json                   # Atomic current state snapshot (temp write + os.replace)
├── state.lock                   # Exclusive flock protecting state.json updates
├── land.lock                    # Exclusive flock serializing `land` and guarding `land_tmp/` cleanup
├── events.jsonl                 # Append-only immutable audit log
├── queue.jsonl                  # Append-only worker submission queue
├── HISTORY.md                   # Human-readable landing table
├── pitfalls_inbox.md            # Incremental orchestrator pitfall bullets (distilled into pitfalls.md)
├── hw_profile.json              # gpu-roofline hardware ceiling calibration
├── op_specs.json                # Analytical op FLOPs/bytes specs
├── smoke_reference.parquet      # Frozen anti-drift precision anchor
├── gpu<id>.lock                 # Pre-created empty lockfile (O_RDONLY flock by all processes)
├── report.md                    # Phase 3 closing campaign overview
├── roofline.md                  # Phase 3 physical convergence proof (CLOSED justification)
├── pitfalls.md                  # Phase 3 owner-triaged pitfalls ledger (kern / skills / HW / numerics)
├── trace.md                     # Phase 3 multi-harness time/token/stall telemetry & speedup playbook
├── bundles/
│   ├── <sha12>/                 # Immutable build & bench artifacts (model.json, kernels/, bench.json)
│   └── current -> <sha12>       # POSIX atomic symlink to latest landed main bundle
├── logs/                        # Archived per-submission land logs (`<sub_id>_{check,ab_verdict,e2e}.*`)
├── land_tmp/                    # Ephemeral scratch worktrees for `optctl.py land`
└── lanes/
    └── <lane>/
        ├── repo/                # `git clone --shared` (private .git, local submodules)
        │   ├── .kern-notes.md   # Worker-writable experiment log (git-excluded inside sandbox)
        │   ├── .kern-pitfalls.md# Worker-writable incremental pitfall bullets (git-excluded)
        │   └── .kern-submit/    # Read-only sandbox submission dropbox (git-excluded)
        ├── brief.md             # Lane targets, roofline metrics, and boundaries
        ├── control.json         # {"desired": "run"|"pause"|"retire"|"closed"}
        ├── inbox.jsonl          # Orchestrator -> worker structured notifications
        ├── .session.log         # hmz stdout/stderr capture
        ├── .supervisor.pid      # Live worker_supervisor.py PID
        └── .hmz.pid             # Live hmz process-group leader PID
```

## File Schemas

### 1. `state.json`
- `schema_version`: `1`
- `run_id`: unique campaign ID (`opt-YYYYMMDD-HHMMSS`)
- `phase`: `"RUNNING" | "PAUSED_QUOTA" | "CONVERGED" | "STOPPED"`
- `target_branch`: git branch receiving landed commits (e.g. `"main"`)
- `baseline_sha`, `main_sha`: 40-char git SHAs
- `baseline_score_ms`, `current_score_ms`: weighted workload cost in ms
- `anchor_ref`: `{"path": ".kern/optimize/smoke_reference.parquet", "sha256": "<64-hex>"}`
- `budget`: `{"limit_s": int, "spent_s": int, "started_at": iso8601, "last_tick_at": iso8601}`
- `queue_cursor`: zero-based line index of next unprocessed entry in `queue.jsonl`
- `lanes`: map `<lane_name>` -> `{branch, op_scope, base_sha, last_seen_sha, last_landed_sha, status, tmux_window, pid, turns, idle_turns, created_at}`
  - `last_landed_sha` tracks the lane's most recently landed commit. During `land`, `optctl.py` computes `mb = merge-base(target_branch, cand_sha)` and uses `last_landed_sha` only when it is strictly ahead of `mb` (un-rebased stacked commits); if the lane rebased onto latest `target_branch`, `mb` is used automatically so already-landed commits are never re-applied.
  - Lane `status` values: `"running" | "interrupted" | "paused_quota" | "paused" | "closed" | "retired" | "budget_done"`
- `decisions`: map `<candidate_sha>` -> `{submission_id, lane, verdict ("landed"|"rejected"), against_main_sha, new_main_sha, delta_pct, guard_max_pct, kl_mean, e2e, reason, evaluated_at}`
  - Optional `[eval]` keys in `config.toml` control Phase 2 accuracy guardrails and gate ordering: `e2e_first` (`bool`), `kl_limit` (`float`), `median_kl_limit` (`float`), `max_regret_05` / `max_regret_10` / `max_regret_20` (`int`). Pass `optctl.py land --retry --submission <id|sha>` to re-evaluate an already-decided submission.

### 2. `queue.jsonl` (1 JSON object per line)
```json
{"id":"sub-1764600000-deadbeef","ts":"2026-12-02T02:00:00Z","lane":"moe_gemm","sha":"deadbeef...","base_sha":"a1b2c3d4...","title":"perf(moe): vectorize scale loads","self_check":{"quick_delta_pct":-1.45,"touched_ops":["moe_fc1"]}}
```
*Read-only sandbox fallback*: If a worker cannot append to `$MAIN/.kern/optimize/queue.jsonl`, `optctl.py submit` writes the same JSON object to `<lane>/repo/.kern-submit/<sub_id>.json`, which `optctl.py status --reconcile` and `land` ingest automatically.

### 3. `lanes/<lane>/inbox.jsonl` (1 JSON object per line)
```json
{"seq":1,"ts":"2026-12-02T02:15:00Z","kind":"land_rejected","main_sha":"e5f60718","summary":"sub-... rejected: guard decode_bs8 regressed +3.4%","action":"analyze_and_pivot"}
```
`kind` values: `land_accepted`, `land_rejected`, `main_moved`, `rebase_request`, `roofline_update`, `note`.

### 4. `events.jsonl` (1 JSON object per line)
Append-only audit log of every campaign event (`run_init`, `lane_spawn`, `submission_enqueued`, `land_start`, `land_pass`, `land_reject`, `lane_paused_quota`, `lane_closed`, `lane_retired`, `reconcile`, `run_stopped`). Read directly by `optctl.py trace` (`analyze_trace.py`) for harness-agnostic pipeline & landing serialization metrics.

## Failure & Resume Semantics

| Failure Mode | What Survives on Disk | Recovery Action (`optctl.py status --reconcile`) |
| --- | --- | --- |
| **Machine reboot / crash** | `state.json`, `queue.jsonl`, `bundles/`, all `lanes/*/repo` git commits, `.kern-notes.md` & `.kern-pitfalls.md` | Marks dead `running` lanes `interrupted`; prunes abandoned `land_tmp/`; recovers any commits ahead of `last_seen_sha` into `queue.jsonl`; drains queue first, then `resume-lanes`. |
| **API quota / 429 / auth expiry** | Same + `worker_supervisor.py` detects pattern in `.session.log` | Marks lane `paused_quota` (and `phase = PAUSED_QUOTA` if all paused); never confuses quota loss with convergence; once quota resets, `resume-lanes` picks up cleanly. |
| **Main session crash / context full** | 100% of orchestrator decisions, history, and lane state | Open any fresh session, run `optctl.py status --reconcile`, follow `NEXT_ACTION`. |
