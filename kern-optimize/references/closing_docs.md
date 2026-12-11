# Optimization Closing Deliverables (`.kern/optimize/`)

At the end of every optimization campaign (Phase 3), write **four focused,
orthogonal documents** under `.kern/optimize/` (gitignored):

| File | Audience & Decision | Ground Truth Sources |
| --- | --- | --- |
| `report.md` | Maintainer / Release sign-off: *What changed, end-to-end speedup, and whether quality gates passed* | `state.json`, `HISTORY.md`, `git diff --stat`, `results/*` |
| `roofline.md` | Performance reviewer: *Why optimization converged (CLOSED) and what constraint gates the next 2×* | `hw_profile.json`, `op_specs.json`, `roofline_*.txt`, `bundles/current/bench.json` |
| `pitfalls.md` | `kern` / `kern-skills` / kernel maintainers: *What broke, root cause, and who should fix it* | `.kern/optimize/pitfalls_inbox.md` + each `lanes/<lane>/repo/.kern-pitfalls.md` |
| `trace.md` | Agent efficiency reviewer: *Where wall-clock, GPU lock, and tokens went, and how to speed up future runs* | `optctl.py trace` (`analyze_trace.py`) + LLM bottleneck diagnosis |

## Universal Writing Rules

1. **Single Source of Truth (No Copy-Paste)**: Keep detailed roofline math in
   `roofline.md`, detailed time/token/stall telemetry in `trace.md`, and full
   pitfall write-ups in `pitfalls.md`. `report.md` cites only headline KPIs and
   links to the sibling docs.
2. **Concise Technical English by Default, Zero AI Fluff**: Default to concise
   technical English (matching `kern`, `kern-skills`, and `trace_raw.md` so
   pitfalls promote cleanly into upstream PRs/skills with lower token cost),
   unless the user explicitly requests another language. Lead with tables, exact
   file paths, commit SHAs, commands, and measured numbers. Avoid filler
   transitions, generic praise, or awkward translated phrasing.
3. **Storage Boundary (`.kern/` vs `results/`)**:
   - `.kern/optimize/`: `report.md`, `roofline.md`, `pitfalls.md`, `trace.md`,
     `bundles/`, `logs/`, and full raw CUPTI `kern bench` JSONs (gitignored).
   - `results/` (committed): compact benchmark summary JSONs (20–40 KB — never
     commit multi-MB raw CUPTI sample arrays), `roofline-*.txt`, and Level 2
     benchmark summary JSONs.

---

## 1. `.kern/optimize/report.md`

Required sections:
1. **Campaign Scope & Constraints**: Commit range, hardware (`sm_*`, measured
   ceilings), immutable assets (`precision.toml`, `smoke_reference.parquet`),
   workload/guard files, and headline KPIs (with links to `roofline.md`,
   `trace.md`, `pitfalls.md`).
2. **End-to-End Performance Results**: Before/after table across key scenarios
   (single-user decode/spec, concurrency, prefill TTFT, long-context guard,
   weighted `serve.toml` ms, and live Level 2 throughput/accuracy/AL).
3. **Changes & Per-Lane Technical Summary**:
   - Modified files table (LOC delta, kernel count, summary of changes).
   - Concise per-lane summary of landed techniques **and abandoned dead-ends**
     (what lost on real workloads and why).
   - Brief provenance/design rationale (AOT self-contained CUDA/PTX + built-in
     `extern:` cuBLASLt vs any optional library usage).
4. **Final Verification & Archived Artifacts**: Reproducible `--pin` /
   `check.py`, Level 0 (`tests/unit/` + `compute-sanitizer memcheck & synccheck`),
   Level 1 (5 invariants), anti-drift `e2e-logits` (mean/median/regret vs frozen
   anchor), Level 2 Model Card eval, and list of files committed in `results/`.

---

## 2. `.kern/optimize/roofline.md`

Prove rigorously **why optimization has converged** (not premature stopping):

1. **Calibrated Hardware Ceilings (`hw_profile.json`)**: Sustained TDP SM clock,
   practical HBM R / RW50 / W bandwidth, L2 bandwidth, random gather bandwidth,
   Tensor Core peaks & ridge points, and CUDA Graph launch floor.
2. **Baseline → Final Roofline Delta Table**: Major ops/families showing initial
   vs final weighted time, `%SOL`, reduction %, and final verdict (`CLOSED` /
   eliminated via fusion / empirically converged). Explain any `> 100% SOL`
   (L2 reuse over cold-HBM analytical floor).
3. **4-Layer Physical Decomposition of Remaining Latency** (must account for
   ~100% of remaining weighted `serve.toml` ms):
   - **Layer 1 — Immutable Precision / Library Wall**: e.g., cuBLASLt dense
     weights at `95%–108% SOL` fixed by `precision.toml`.
   - **Layer 2 — Saturated Custom Ops**: all custom kernels at `85%–106%+ SOL`
     where further micro-tuning yields `< 0.2%` net gain.
   - **Layer 3 — Optimistic Analytical Floor vs. Real-Distribution Ceiling**:
     any op whose nominal `%SOL` looks low because the analytical model ignores
     dynamic sparsity / random gather / routing skew — cite the failed
     experiments that falsified further speedup on real text distributions.
   - **Layer 4 — Long-Tail Amdahl & Launch Floor**: remaining tiny ops
     (`< 0.25%` each) near CUDA Graph launch latency whose total Amdahl ceiling
     is `< 1–2%`.
4. **Next Step-Function Frontier**: State explicitly *which fixed constraint*
   (e.g., `precision.toml` weight dtype on dense projections / `lm_head`, or
   speculative draft architecture) would need to be relaxed to unlock the next
   major speedup tier.

---

## 3. `.kern/optimize/pitfalls.md`

Aggregate `.kern/optimize/pitfalls_inbox.md` (orchestrator notes) **and** every
worker's `<lane>/repo/.kern-pitfalls.md` (plus rejected land logs in `logs/`):

1. **Top Owner-Triage Table**: Categorize every pitfall by permanent owner:
   - `kern` (upstream runtime / CLI / `kern bench` / `e2e-logits` PR candidate)
   - `kern-skills` (`optctl.py`, `gpu_lock.py`, `eval_gate.py`, worker protocol)
   - `Hardware / OS` (unified-memory THP fragmentation, SM count / thermal drift)
   - `Numerics / Kernels` (ULP reduction sensitivity, synthetic vs real skew)
2. **Per-Item 4-Field Format**: **Symptom → Root Cause → Workaround Used →
   Permanent Fix / Owner**.

---

## 4. `.kern/optimize/trace.md`

**Never eyeball raw transcripts manually.** Compute exact telemetry first:

1. Run the deterministic analyzer via `optctl.py`:
   ```bash
   python3 "$SKILL_DIR/scripts/optctl.py" trace \
     --out .kern/optimize/trace_raw.md \
     --json-out .kern/optimize/trace_raw.json
   ```
   (Automatically ingests `.kern/optimize/events.jsonl`, `git log`, main
   harness transcripts for `agy`/`claude`/`codex`, and all `~/.hmz/epics/`
   worker lane sessions across all three harnesses.)
2. Assemble `.kern/optimize/trace.md` containing:
   - **Exact Telemetry Tables & Mermaid Pie Charts** from `trace_raw.md`
     (per-role/lane active time & tokens, non-overlapping time attribution for
     Orchestrator vs Workers, `events.jsonl` landing serialization share,
     observed `gpu_lock` wait, failure/rework cost, top slowest calls, top
     uncached-input token spikes).
   - **Bottleneck Root-Cause Diagnosis**: straight-talk breakdown of what
     stalled the campaign (e.g., serial `land` GPU lock contention, watchdog
     kills, rejected submissions, context bloat / compactions).
   - **Next-Campaign Acceleration Playbook**: 3–5 concrete, quantified fixes to
     cut wall-clock time and non-cached tokens on the next model.
