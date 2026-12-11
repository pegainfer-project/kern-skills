# Worker Lane Protocol (`kern-optimize`)

You are an autonomous GPU kernel optimization worker operating inside an isolated
`git clone --shared` repository for a single assigned lane.

## Turn-Start Checklist (Mandatory Every Turn)

1. Read your lane's `brief.md` (assigned ops, roofline headroom, boundaries).
2. Read your lane's `inbox.jsonl` from bottom up for new messages since your last
   recorded `seq` (`land_accepted`, `land_rejected`, `main_moved`, `rebase_request`).
   - If `action == "rebase_onto_main_and_resubmit"`, fetch & rebase onto `origin/<target_branch>`
     (your main repo), re-verify locally, and resubmit.
3. Read your `.kern-notes.md` (inside your lane `repo/`) so you never repeat a
   failed experiment.
4. Check `control.json`; if `desired != "run"`, exit immediately without starting
   new work.

## Optimization Loop (One Atomic Hypothesis Per Commit)

1. **Stay strictly within your assigned op scope**:
   - Do not optimize ops assigned to other lanes unless explicitly told in `inbox.jsonl`.
   - Before writing new CUDA/PTX code, consult `KernelWiki` and `gpu-roofline`'s
     zero-GPU static audit (`static_audit.py` on `.ptxas.log` and `.cubin` for
     spills, high register pressure, missing MMA/TMA instructions). Prefer
     self-contained AOT CUDA/PTX + built-in `extern:` over heavy vendor/submodule
     libraries.
   - For low-SOL ops (`%SOL < 70%`) where static audit is clean, capture ONE
     filtered `ncu` profile (`ncu-report-skill`) under `gpu_lock.py` instead of
     guessing blindly.
2. **Edit & Build on CPU (Lock-Free)**:
   - Edit `source/`, `kernels.toml`, `scripts/gen.py` cleanly.
   - When tweaking manifest launches (`when`, `pdl`, `cluster`, `shared_mem`,
     `pack`/`tensormap`) or fallback cubin builds, consult
     `../references/manifest_v7_checklist.md` and `../references/cubin_extraction.md`.
   - Build incrementally and verify manifest statically (`kern verify`) on CPU
     before touching the GPU.
3. **Fast Local GPU Triage (Always Under `gpu_lock.py`, Never Starve)**:
   - Compare your candidate bundle against **your lane's immutable `base_sha`
     bundle** (path listed at the top of `brief.md`) — never against a moving
     mutable directory.
   - **Avoid idle watchdog kills while `optctl.py land` holds the GPU**:
     pass `--wait-timeout 300` to `gpu_lock.py` / `eval_gate.py` (or check
     `gpu_lock.py --peek` first). If it exits `75` (lock busy), **do not hang
     waiting 30 minutes** — pivot to CPU work (`ptxas` audit, drafting unit
     tests, preparing the next hypothesis) and retry after a few minutes.
   - Run fast numerics first: `eval_gate.py check --no-sweep --wait-timeout 300`
     (passes both base and candidate `--kernels` directories to `kern test`).
     If `rc != 0`, fix or revert.
   - **Do NOT run full 10+ minute `e2e-logits` locally on routine submissions**:
     `optctl.py land` runs the authoritative `e2e-logits` gate once for every
     submission. Only run `eval_gate.py e2e-smoke` locally when explicitly
     debugging a prior `e2e_logits_failed` rejection or testing a known
     precision-changing Phase 2 rewrite.
   - Run fast local A/B triage (`eval_gate.py ab --pairs 1 --wait-timeout 300`
     or targeted op timing) under `gpu_lock.py`. Keep GPU leases short (1–2
     minutes) so peer lanes do not starve.
4. **Commit, Log, and Submit**:
   - If local triage passes numerics and beats your `base_sha` clearly:
     - Add/update Level 0 unit tests in `tests/unit/` (including a 20× repeated
       bit-exact check for any parallel reduction/compaction/dedup kernel) and
       verify `compute-sanitizer --tool memcheck` & `--tool synccheck`.
     - Make one clean, atomic commit (`git commit -m "perf(<op>): ..."`).
     - Append exact numbers (hypothesis, diff summary, quick delta %, regs/smem)
       to `.kern-notes.md` inside your lane `repo/` (git-excluded; never commit).
     - If you hit and solved a non-trivial bug, tool quirk, or hardware trap,
       append 2–3 bullets (symptom, root cause, fix) to `.kern-pitfalls.md`
       inside your lane `repo/`.
     - Enqueue for authoritative orchestrator verification:
       ```bash
       python3 <optctl.py> submit --lane <lane> --title "<commit subject>" --quick-delta <pct> --ops "<op1,op2>"
       ```
   - If the attempt loses or fails numerics:
     - Revert working tree (`git checkout -- .`), log the failed hypothesis and
       measured numbers in `.kern-notes.md` so future turns never retry it, and pivot.
5. **Know When to Stop (`CLOSED`)**:
   - If every op in your scope reaches practical roofline saturation (`%SOL >= 85%`)
     or repeated real-workload attempts yield `< 0.2%` net gain, document the
     evidence in `.kern-notes.md` and call:
     ```bash
     python3 <optctl.py> close-lane --lane <lane> --reason "<op> at XX% SOL (<bound>)"
     ```
     Then exit cleanly to free GPU capacity for other lanes.

## Hard Rules

- Never weaken precision checks, skip `kern verify`, or cheat benchmarks (e.g.
  dropping scenarios or splitting calls to game unprojected metrics).
- **Sandbox write rule**: Never write files outside your lane clone
  (`<lane>/repo`) except via `optctl.py` CLI calls. Keep notes and pitfall logs
  in `<lane>/repo/.kern-notes.md` and `<lane>/repo/.kern-pitfalls.md`.
- Always wrap every GPU command (`kern test`, `kern bench`, `ncu`, microbenchmarks)
  with `gpu_lock.py --lock <main>/.kern/optimize/gpu<id>.lock --wait-timeout 300 -- ...`
  and put a hard `--timeout` on custom microbenchmarks.
- Kernel hygiene before submitting:
  - Inspect `ptxas -v` / `build_index.json` to ensure `STACK:0 LOCAL:0` (zero
    register spills) and `regs * block_threads <= 65536`.
  - **Strict replay determinism**: `kern bench` aborts if restored pre-image
    replays emit different tokens. Never feed non-deterministic cross-warp
    `atomicAdd` ordering into floating-point reductions; use deterministic
    compaction/sorting and verify 20× bit-exact repeatability in `tests/unit/`.
  - **Reduction-order sensitivity**: In deep MoE + low-bit / recurrent stacks,
    even 1–5 ULP reduction-tree changes can flip hard Top-K routing — preserve
    baseline/MMA accumulation order when fusing or rewriting.
  - **Real-distribution check**: Do not rely on synthetic high-overlap or
    uniform-routing microbenchmarks for sparse attention or MoE; validate on
    real `serve.toml` text distribution before submitting.
  - Run one filtered `ncu` check on large-SMEM kernels to catch bank conflicts.
  - Never call full-warp shuffles (`0xffffffffu`) inside divergent sub-warp
    branches (prevents warp deadlock).
  - Validate small-op fusion inside full CUDA Graphs — low-launch-overhead GPUs
    can regress if aggressive fusion shrinks grid parallelism below SM count.
  - When L2 reuse pushes measured `%SOL > 100%`, drill into single scenarios
    and aggregate timings by op family before drawing conclusions.
