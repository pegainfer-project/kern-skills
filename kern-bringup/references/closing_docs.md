# Bringup Closing Deliverables (`.kern/bringup/`)

At the end of every bringup campaign, write **three focused, orthogonal
documents** under `.kern/bringup/` (gitignored):

| File | Audience & Decision | Ground Truth Sources |
| --- | --- | --- |
| `report.md` | Maintainer / Optimize handoff: *What was built, how it was verified, and what to optimize next* | `model.toml`, `precision.toml`, `upstreams.json`, `results/*`, `git log` |
| `pitfalls.md` | `kern` / `kern-skills` / model maintainers: *What broke, root cause, and who should fix it* | `.kern/bringup/pitfalls_inbox.md` (logged incrementally during bringup) |
| `trace.md` | Agent efficiency reviewer: *Where wall-clock time & tokens went, and how to make the next bringup faster* | `scripts/analyze_trace.py --mode bringup` output + LLM bottleneck diagnosis |

## Universal Writing Rules

1. **Single Source of Truth (No Copy-Paste)**: Keep full telemetry in `trace.md`
   and full pitfall write-ups in `pitfalls.md`. `report.md` cites only a 2–3
   line KPI headline (wall-clock, non-cached tokens, headline scores) and links
   to the sibling docs.
2. **Concise Technical English by Default, Zero AI Fluff**: Default to concise
   technical English (matching `kern`, `kern-skills`, and `trace_raw.md` so
   pitfalls promote cleanly into upstream PRs/skills with lower token cost),
   unless the user explicitly requests another language. Lead with tables, exact
   file paths, commit SHAs, commands, and measured numbers. Avoid filler
   transitions, generic praise, or awkward translated phrasing.
3. **Storage Boundary (`.kern/` vs `results/`)**:
   - `.kern/bringup/`: `report.md`, `pitfalls.md`, `trace.md`, `smoke_reference.parquet`,
     and full raw CUPTI `kern bench` JSONs (gitignored).
   - `results/` (committed): compact benchmark summary JSONs (20–40 KB — never
     commit multi-MB raw CUPTI sample arrays) and Level 2 GSM8K summary JSONs.

---

## 1. `.kern/bringup/report.md`

Required sections:
1. **Inputs, Environment & Precision Policy**: GPU (`sm_*`, memory), Target
   (and optional Draft) checkpoint paths, tokenizer handling, local dataset
   paths, `model.toml` profile (`max_seqs`, `max_chunk`, `max_context`), and
   `precision.toml` summary.
2. **Codebase & Kernel Provenance**:
   - Core scripts (`build.py`, `gen.py`, `check.py`, `emit_op_specs.py`) and
     programs (`derive`, `prefill`, `decode`, optional `round`) with call counts.
   - Table of `source/` modules: line counts, register/spill status, internal
     prior-art reused/adapted vs written from reference math (`upstreams.json`).
   - Concise rationale if any external library/DSL was used (or confirmation of
     clean self-contained AOT `.cu` + `extern:` cuBLASLt).
3. **Level 2 Benchmark Protocol & Answer Extraction**: Exact dataset split,
   sample limit, shot count, thinking/chat template flags, stop tokens, sampling
   params, `<think>` stripping rule, and regex/normalization grading criteria.
4. **Verification Gate Summary**: Compact table covering `check.py` / SHA pin,
   Level 0 (`tests/unit/` + `compute-sanitizer memcheck & synccheck`), Level 1
   (all 5 invariants), Level 2 Model Card scores (and speculative AL if
   applicable), and `smoke_reference.parquet` anchor record + replay self-check.
5. **Optimize Handoff Checklist**:
   - Resident memory ledger (weights, KV bytes/tok, per-seq recurrent state,
     workspace, headroom) confirming final `max_seqs`/`max_context` are locked.
   - Baseline `kern bench` numbers + top roofline bottlenecks (`emit_op_specs.py`
     status, `0 NEEDS-SPEC`).
   - Any Step-0 icebreaker ops that would hit `kern-run`'s 600s watchdog on
     long-context workloads, plus recommended `kern-optimize` lane split.

---

## 2. `.kern/bringup/pitfalls.md`

Maintain `.kern/bringup/pitfalls_inbox.md` **incrementally** during bringup
(append 2–3 raw bullets the moment a non-trivial bug or quirk is solved so
context compactions never erase early lessons). At wrap-up, distill into
`pitfalls.md`:

1. **Top Owner-Triage Table**: Group every pitfall by permanent owner so
   maintainers can turn it directly into upstream PRs or skill patches:
   - `kern` (upstream runtime / CLI / manifest PR candidate)
   - `kern-skills` / `kern-template` (skill workflow, script, or template fix)
   - `Hardware / OS` (SM arch, unified memory, driver/CUDA constraint)
   - `Model / Eval` (checkpoint discrepancy, numeric floor, benchmark harness)
2. **Per-Item 4-Field Format** (tight, scannable):
   - **Symptom**: exact error or misbehavior.
   - **Root Cause**: underlying mechanism.
   - **Workaround Used**: what unblocked this bringup.
   - **Permanent Fix / Owner**: concrete PR/patch suggestion or "keep as model note".

---

## 3. `.kern/bringup/trace.md`

**Never eyeball multi-MB JSONL transcripts manually.** Generate ground-truth
metrics deterministically first, then write the diagnosis:

1. Run the analyzer script:
   ```bash
   python3 "$SKILL_DIR/scripts/analyze_trace.py" \
     --repo . --mode bringup \
     --out .kern/bringup/trace_raw.md \
     --json-out .kern/bringup/trace_raw.json
   ```
   (Pass `--since <ISO>` / `--session <id>` if multiple historical sessions
   exist in the same repo.)
2. Assemble `.kern/bringup/trace.md` containing:
   - **Exact Telemetry Tables & Mermaid Pie Chart** from `trace_raw.md`
     (wall-clock, per-session/subagent time & tokens, non-overlapping category
     breakdown, rework/failure cost, top slowest calls, top uncached-input
     token spikes).
   - **Phase Breakdown**: map wall-clock time to Bringup Phases 0–5 (using
     timestamps / git commits).
   - **Stall & Waste Diagnosis**: straight-talk analysis of the top 3–5 time or
     token sinks (*Why was this slow? What caused retries or context bloat?*).
   - **Next-Time Acceleration Playbook**: 3–5 concrete, quantified changes for
     the next model bringup (e.g., "smoke-test 8 GSM8K examples before full 200
     to catch prompt bloat early", "run 10s weight/activation probes before
     coding speculative taps").
