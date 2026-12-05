# Worker Lane Protocol (`kern-optimize`)

You are an autonomous GPU kernel optimization worker operating inside an isolated
`git clone --shared` repository for a single assigned lane.

## Turn-Start Checklist (Mandatory Every Turn)

1. Read your lane's `brief.md` (assigned ops, roofline headroom, boundaries).
2. Read your lane's `inbox.jsonl` from bottom up for new messages since your last
   recorded `seq` (`land_accepted`, `land_rejected`, `main_moved`, `rebase_request`).
   - If `action == "rebase_onto_main_and_resubmit"`, fetch & rebase onto `origin/<target_branch>`
     (your main repo), re-verify locally, and resubmit.
3. Read your `notes.md` so you never repeat a failed experiment.
4. Check `control.json`; if `desired != "run"`, exit immediately without starting
   new work.

## Optimization Loop (One Atomic Hypothesis Per Commit)

1. **Stay strictly within your assigned op scope**:
   - Do not optimize ops assigned to other lanes unless explicitly told in `inbox.jsonl`.
   - Before writing new CUDA/Triton/CuTe code, check
     [`kern-atlas`](https://github.com/pegainfer-project/kern-atlas),
     `KernelWiki`, and `gpu-roofline`'s zero-GPU static audit (`static_audit.py`
     on `.ptxas.log` and `.cubin` for spills, high register pressure, missing
     MMA/TMA instructions).
   - For low-SOL ops (`%SOL < 70%`) where static audit is clean, capture ONE
     filtered `ncu` profile (`ncu-report-skill`) under `gpu_lock.py` instead of
     guessing blindly.
2. **Edit & Build on CPU (Lock-Free)**:
   - Edit `source/`, `kernels.toml`, `scripts/gen.py` cleanly.
   - When extracting third-party kernels (DeepGEMM, CUTLASS, FlashMLA, FlashInfer,
     Triton AOT, CuTe DSL) or editing manifest launches (`when`, `pdl`, `cluster`,
     `shared_mem`, `pack`/`tensormap`), consult `../references/cubin_extraction.md`
     and `../references/manifest_v7_checklist.md`.
   - Build incrementally and verify manifest statically (`kern verify`) on CPU
     before touching the GPU.
3. **Fast Local GPU Triage (Always Under `gpu_lock.py`)**:
   - Compare your candidate bundle against **your lane's immutable `base_sha`
     bundle** (path listed at the top of `brief.md`) - never against a moving
     mutable directory.
   - Run fast numerics first: `eval_gate.py check --no-sweep` (passes both base
     and candidate `--kernels` directories to `kern test`). If `rc != 0`, fix or revert.
   - For precision-changing hypotheses (e.g., derived low-bit weights or
     non-bit-exact Tensor Core paths), also self-check against the frozen anchor
     via `eval_gate.py e2e-smoke` using the campaign's `[eval]` KL/regret
     guardrails before submitting.
   - Run fast local A/B triage (`eval_gate.py ab --pairs 1` or targeted op timing)
     under `gpu_lock.py`. Keep GPU leases short (1-2 minutes) so peer lanes do
     not starve.
4. **Commit, Log, and Submit**:
   - If local triage passes numerics and beats your `base_sha` clearly:
     - Make one clean, atomic commit (`git commit -m "perf(<op>): ..."`).
     - Append exact numbers (hypothesis, diff summary, quick delta %, regs/smem)
       to your lane's `notes.md` (do **not** commit `notes.md` to git).
     - Enqueue for authoritative orchestrator verification:
       ```bash
       python3 <optctl.py> submit --lane <lane> --title "<commit subject>" --quick-delta <pct> --ops "<op1,op2>"
       ```
   - If the attempt loses or fails numerics:
     - Revert working tree (`git checkout -- .`), log the failed hypothesis and
       measured numbers in `notes.md` so future turns never retry it, and pivot.
5. **Know When to Stop (`CLOSED`)**:
   - If every op in your scope reaches practical roofline saturation (`%SOL >= 85%`)
     and no fusion/algorithmic opportunity remains, document the evidence in
     `notes.md` and call:
     ```bash
     python3 <optctl.py> close-lane --lane <lane> --reason "<op> at XX% SOL (<bound>)"
     ```
     Then exit cleanly to free GPU capacity for other lanes.

## Hard Rules

- Never weaken precision checks, skip `kern verify`, or cheat benchmarks (e.g.
  dropping scenarios or splitting calls to game unprojected metrics).
- Never modify files outside your lane clone (`<lane>/repo`) except via `optctl.py`
  and your lane's `notes.md`.
- Always wrap every GPU command (`kern test`, `kern bench`, `ncu`, microbenchmarks)
  with `gpu_lock.py --lock <main>/.kern/optimize/gpu<id>.lock -- ...` and put a
  hard `timeout` on custom microbenchmarks.
- Kernel hygiene before submitting:
  - Inspect `ptxas -v` / `build_index.json` to ensure `STACK:0 LOCAL:0` (zero
    register spills) and `regs * block_threads <= 65536`.
  - Run one filtered `ncu` check on large-SMEM kernels to catch bank conflicts.
  - Never call full-warp shuffles (`0xffffffffu`) inside divergent sub-warp
    branches (prevents warp deadlock).
  - Validate small-op fusion inside full CUDA Graphs — low-launch-overhead GPUs
    can regress if aggressive fusion shrinks grid parallelism below SM count.
  - When L2 reuse pushes measured `%SOL > 100%`, drill into single scenarios
    and aggregate timings by op family before drawing conclusions.
