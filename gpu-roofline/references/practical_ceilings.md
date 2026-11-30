# Practical GPU Ceiling Traps (Field Checklist)

Hardware lessons distilled from production multi-agent kernel optimization loops and
SOL-ExecBench. Consult this checklist whenever a `%SOL` number looks surprising before
dispatching optimization work.

## 1. HBM Read vs Write Asymmetry
- Streaming HBM read bandwidth typically reaches ~80%–90% of datasheet peak (e.g.,
  ~7.2 TB/s on an 8 TB/s GB300).
- Pure HBM write bandwidth can sit **far lower** (e.g., ~5.46 TB/s `memset` on GB300,
  nearly 32% below datasheet peak).
- **Consequence**: Write-heavy ops (dequant, unpack, cast, heavy write-back projections)
  look like 65%–70% of datasheet peak while actually running at **95%+ of practical
  ceiling**.
- **Rule**: Always interpolate `hw_profile.json` by `bytes_read / (bytes_read + bytes_write)`,
  and mark standalone bandwidth-saturated glue ops as `FUSE-ONLY`—never tune them in
  isolation; fold them into an adjacent heavy kernel to eliminate the write pass.

## 2. MMA Tile Shape (`M`) and Wave Quantization
- Tensor Core datasheet TFLOPS assumes large, square, steady-state GEMMs.
- Small `M` tiles (e.g., `M=16..64` in decode or sparse MoE experts) achieve far lower
  effective MMA throughput than `M=128+` (`tcgen05` / `WGMMA` / `HMMA` utilization drops).
- **Wave quantization**: Launching `SM_count + 1` CTAs (e.g., 153 CTAs on 152 SMs) costs
  2 full waves (~2x latency of 152 CTAs). Supply `tiles` in `op_specs.json` for
  small-grid ops or compare directly against `cuBLASLt` / `cutlass_profiler` at exact
  `(M, N, K)`.

## 3. Sustained Power-Cap (TDP) Frequency Throttling
- Heavy Tensor Core or gather workloads routinely throttle SM clocks 15%–25% below
  datasheet boost clocks (e.g., ~1550 MHz sustained under heavy load on GB300).
- **Rule**: Keep clocks unlocked during `calibrate_gpu.py` when building the production
  roofline profile so `sustained_sm_clock_mhz` matches reality. Lock clocks
  (`nvidia-smi -lgc`) only during controlled A/B micro-experiments where removing thermal
  drift matters more than matching production TDP.

## 4. Non-Roofline Microarchitectural Floors
- **Gather / Top-K / Indirect indexing**: Often bound by MIO/LSU instruction issue
  (check `microarch.gather_l2_cycles_per_warp_per_sm` vs `gather_l2_gops` and
  `gather_hbm_gops`—never confuse per-element with per-32-lane-warp gather rates).
  Model `gather_ops` as scalar element gathers in `op_specs.json`.
- **Small glue kernels**: Bound by CUDA Graph node launch overhead (~0.6–3 us per node).
  Optimizing instructions inside a 2 us kernel cannot beat `graph_node_overhead_us`; the
  only win is fusing launches away.
- **Collectives (`AllReduce`, `AllToAll`)**: Small payloads hit fixed latency `alpha_us`
  (`COMM-ALPHA`); only large payloads approach `beta_busbw_gbps` (`COMM-BETA`).

## 5. Measurement Distortion Traps
- **PDL wait & multi-stream overlap**: CUPTI kernel spans inside a CUDA Graph under
  Programmatic Dependent Launch (PDL) include time waiting on the preceding kernel. When
  `sum(ops) / graph > 1.05`, a kernel can appear artificially slow in graph timing while
  its isolated `ncu` duration is already at SOL. Always verify `VERIFY-NCU` flags and
  check whole-graph time before dispatching.
- **Cold vs Warm L2**: Cold-L2 benchmarks flush >= 8x L2 before every replay, whereas
  consecutive kernels *inside* one forward graph can hit warm L2 written by the previous
  kernel (producing `%SOL > 100%` against an HBM model). Never compare a warm-L2
  standalone microbenchmark against a cold-L2 HBM ceiling.
- **Synthetic vs real activations**: Data-dependent ops (Top-K, MoE routing, sparse
  attention) behave differently on synthetic inputs than on real activations; always
  verify real-input traffic counts when modeling deep layers.
