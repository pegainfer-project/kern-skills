# Exploration Track: Speculative Decoding & Round Execution (`speculation`)

First-principles playbook for pushing end-to-end speculative decoding throughput
past saturated linear draft chains inside `kern`'s single-CUDA-Graph `round`
architecture.

---

## Phase 0: Governing Equation & Hardware Cost Model

Model both numerator and denominator before touching any kernel:

$$\text{TPS} = \frac{\text{Mean Acceptance Length (AL)}}{T_{\text{round}} = T_{\text{draft}} + T_{\text{verify}}}$$

1. **Decompose `T_round`**: Separate draft steps, target MoE / dense linear
   verify, target attention/recurrent verify, `lm_head`, sampling, and state
   commit.
2. **Model verification-width scaling (`M`)**:
   - On **dense** models, expanding `M` amortizes streamed weights cheaply.
   - On **fine-grained sparse MoE** models, each extra verified token activates
     fresh experts; compute the exact DRAM cost per additional unique active
     expert (`bytes_per_expert_across_layers / BW_SOL`). Often there is a sharp
     physical ceiling on `M` beyond which `T_round` grows faster than `AL`.
3. **Lock constraints**:
   - **100% mathematically lossless** target distribution across all sampling
     regimes (`temperature`, `top_k`, `top_p`, `min_p`).
   - **Zero `kern` runtime changes**: stay inside the existing `round` protocol
     (`Fill` inputs -> `tokens[groups, rows]` + `count[groups]`), single unified
     CUDA Graph, zero per-round host sync, zero regressions on `prefill` and
     plain `decode`.
   - **Honor `kern` round contracts explicitly**:
     - *Fixed round budget (`--rows R`)*: `kern-serve` fixes `rows = R` at
       startup (bounded by `MAX_SPEC_TOKENS`) to capture a single static CUDA
       Graph; design dynamic trees to reallocate depth vs. breadth *within* the
       fixed `R`-node budget (cross-round variable `R` is not supported without
       padding/masking to a static max `R`).
     - *Stateless `Fill::Seed`*: `kern-serve` passes each sequence's constant
       `seed` on every step without incrementing it; sampling kernels must mix
       `seed` with each node's logical position (`P + depth[i]`, matching the
       exact `P` or `P + 1` offset convention used by `rows = 1`, e.g.,
       `Philox(seed, logical_pos)`) so consecutive steps draw independent
       variates and match `rows = 1` under Same-Seed Golden Equivalence.

---

## Phase 1: Real-Checkpoint Telemetry & Draft Primitives (Falsify Early)

Run two orthogonal lanes in parallel (sharing `.kern/explore/gpu<id>.lock`):

### Lane 1A: Authentic Telemetry & Offline Simulation
Never guess tree widths, static topologies, or scoring heuristics from theory
alone. Collect real multi-regime trajectories (e.g., `T = 0.0` greedy, `T = 0.6`
reasoning, `T = 0.8` / `1.0` open generation) on the actual checkpoint:
1. Force `round_count = 1` (or step along exact `rows = 1` trajectories) and
   log draft Top-K candidates, calibrated probabilities, target distributions,
   and **authentic target MoE routing sets** for candidate tree topologies.
2. Simulate exact round-by-round `AL`, unique active expert counts `E_active(M)`,
   and net `TPS` across:
   - Linear chain vs. static trees vs. dynamic probability-guided trees;
   - Candidate widths (`M = 4, 5, 6, ...`);
   - Scoring rules (pure `T = 1` path probability $\prod p_i$ vs. temperature-
     scaled softmax — check depth-wise draft calibration, as 1-step-trained
     draft heads often grow overconfident at depth >= 3).
3. Measure **sibling vs. sequential MoE overlap**: same-position sibling
   candidates share identical prefix context and often activate *fewer* unique
   experts than sequential chain tokens, giving dynamic trees a free DRAM bonus.
4. **Decisive Go/No-Go pruning**: Drop every width `M` or static topology that
   loses net `TPS` on real telemetry before writing production verify kernels.

### Lane 1B: Draft & Verification Primitives
Choose the verification paradigm from first principles:
- **Exact-Match tree verification**:
  - Zero draft-distribution `q` HBM traffic (ideal for fused low-bit draft
    `lm_head` kernels that never materialize `logits[V]`, or greedy `T = 0`
    where Exact-Match and Rejection Sampling are mathematically identical).
  - Upgrade draft `lm_head` from argmax to fused **Top-K + online safe-softmax**
    (or reuse an existing parallel block-draft candidate selector) at near-zero
    extra latency so a single-graph tree builder dynamically allocates the fixed
    `M`-slot budget between deep chains (high confidence) and shallow forks
    (low confidence).
  - Lossless at every temperature as long as the draft tree is fixed before
    target sampling and per-node RNG seeds align to logical depth `P + depth[i]`.
- **Top-K Truncated Lossless Tree Rejection Sampling (`O(K)` register residual)**:
  - Higher theoretical `AL` under medium/high-entropy stochastic sampling
    (`T >= 0.6`) when draft and target distributions align (`q ≈ p` approaches
    `100%` acceptance vs. `p(x_1)` for Exact-Match).
  - **Draft vs. Verify split**: Draft must sample candidate siblings *without
    replacement* from truncated normalized `q_topK` (typically `K = 16`, only
    `K * 8 B` = `128 B/slot` vs. `800 KB/slot` for full 200k `q[V]`) — note that
    argmax/one-hot `q` collapses rejection sampling back to Exact-Match. Verify
    keeps full-vocab target `p[V]` (strictly normalized after `temp -> top_k ->
    top_p -> min_p`) and runs sequential SpecInfer/Sequoia without-replacement
    verification.
  - **`O(K)` register exact residual (zero `p[V]` mutation)**: Because
    `q_rem(v) == 0` for all `v ∉ S_K`, outside probabilities only scale
    uniformly by `1 / Z`. Maintain `p[V]` strictly read-only in HBM and track
    only `K + 1` floats in registers: `p_topK_rem[0..K-1]` plus
    `inv_outside_scale` (initially `1.0`, updated as `inv_outside_scale /= Z`,
    with `outside_mass = 1 - sum_{i in S_K} p_topK_rem[i]`). On acceptance, skip
    `p[V]` entirely; only if all siblings reject, run a single read-only pass
    over `p[V]` (using `p_topK_rem` inside `S_K` and `p[v] * inv_outside_scale`
    outside) to draw the exact unbiased residual token.
  - **Two critical engineering rules**:
    1. *Decouple tree-shape scoring from temperature*: always prune/allocate tree
       topology using unscaled `T = 1` probabilities (temperature scaling
       over-sharpens Top-1 and collapses low-temp trees into chains), and keep
       siblings as a contiguous without-replacement prefix.
    2. *Low-entropy dynamic gate*: bypass Top-K rejection sampling on greedy
       (`T = 0`) or ultra-low-entropy roots (small `1 - q_max`) to avoid
       microsecond overhead; verify `T > 0` unbiasedness with adversarial
       $\chi^2$ distribution tests.

---

## Phase 2: Full-Stack Tree Verification, Multi-Stream Overlap & E2E Eval

### 1. Minimal-Edit Target Tree Verification
Keep row-independent ops (linear GEMM/GEMV, MoE, norms, `lm_head`, sampling)
untouched. Only sequence-dependent ops need tree awareness:
- **Ultra-compact bit-packed topology**: Pack `parent[0..M-1]` into a single
  register word when `M` is small (e.g., `8 × 3 = 24 bit` in one `uint32` for
  `M = 8`) alongside per-slot bitmask `tree_mask[M]` inside CUDA Graph device
  buffers — zero host sync and zero extra graph shape variants.
- **Physical-slot / logical-RoPE decoupling**: Write tree nodes to disjoint
  physical KV slots (`P + 0..M-1`) while feeding logical `tree_positions =
  P + depth[i]` to RoPE, applying the ancestor `tree_mask` only on the tail
  window `[P, P + M - 1]`.
- **Recurrent / SSM state branching**: Step each node from `parent[i]` using
  explicit scalar register variables (avoiding dynamically indexed local arrays
  that trigger NVCC register spills), and replay/commit along `win_path`.
- **Paged KV compaction**: Compact winning non-contiguous slots back into
  contiguous order `1..nacc-1` across page boundaries.
- **Draft KV slot safety**: When a draft branch forks at an earlier depth,
  ensure its speculative draft KV slot is explicitly overwritten (not skipped)
  so sibling self-attention never reads another branch's stale KV.
- **RNG depth alignment & multi-sequence batching**: Key per-node PRNG offsets
  by logical depth (`P + depth[i]`, using the exact same `+0` / `+1` convention
  as `rows = 1` decode) and verify full `seqs = 1..max_seqs` isolation with
  zero in-place buffer aliasing.

### 2. Native Schema v7 Multi-Stream Overlap (`Call.lane` / `Call.after`)
`kern` schema v7 natively supports parallel CUDA Graph lanes statically
race-checked by `kern verify`. Apply discipline:
- **Beware the "CUPTI Overlap Illusion"**: Running two DRAM-saturated kernels
  concurrently stretches both kernels' CUPTI times ~2× on the shared memory bus,
  creating huge nominal overlap (`SUM_OPS - WALL`) while *regressing* wall time.
- **Target genuine zero-DRAM scheduling bubbles**: Overlap tiny low-CTA glue
  ops (e.g., router top-k, sampling prep, independent state commits on disjoint
  states) against heavy compute/memory tails, emitting low-CTA work first so
  large-grid kernels do not starve it on SMs.
- **PDL safety at lane joins**: Any kernel with `pdl: true` at a lane join must
  load producer outputs strictly *after* `griddepcontrol.wait;`.

### 3. Multi-Temperature Verification & Evaluation Suite
Run the full gate suite under `.kern/explore/gpu<id>.lock`:
- **Level 0**: Unit tests covering *every* possible tree topology, page-boundary
  positions, multi-sequence batches, and `memcheck` + `synccheck` (`0 errors`).
- **Level 1 + Golden Equivalence**: Full `tests/invariants/` + Same-Seed Golden
  Equivalence (`rows = R` vs `rows = 1` on both greedy `T = 0.0` and stochastic
  `T > 0` with identical seed) + zero-delta `e2e-logits`.
- **ABBA (`serve.toml` + `guard.toml`)**: Report both `p50` and clean-mode
  `p10`. Note that acceptance-dependent commit kernels (which early-exit on
  `nacc = 1`) naturally execute *more* useful work inside `kern bench` when a
  stronger tree rescues more tokens — distinguish useful commit work from kernel
  regression.
- **Live Multi-Temperature `kern-serve`**: Benchmark head-to-head against
  baseline across `T = 0.0` (long-context greedy), `T = 0.6` (reasoning/math),
  and `T = 0.8` / `1.0` (diverse open prose & code), reporting `TPS`, `TPOT`,
  `AL`, `T_round`, `ITL p50/p95`, and task accuracy.

---

## Phase 3: Handoff Criteria

A speculation design is ready for promotion or `integrate` when:
- Net live `TPS` improves across target temperature regimes with zero
  mathematical distribution drift (`0.000000` KL delta and golden equivalence).
- All verification gates pass (`--verify-sha`, `kern verify` zero lane races,
  unit tests + `memcheck`/`synccheck`, Level 1 invariants, ABBA zero regression).
- Closing deliverables under `.kern/explore/<topic>/` (`report.md`,
  `pareto.md`, `pitfalls.md`, `trace.md`) are written per
  [../references/closing_docs.md](../references/closing_docs.md), documenting
  the `AL / T_round` model, telemetry proof for all `NO-GO` paths, tree/overlap
  engineering details, and full multi-temperature results.
