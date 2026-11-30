# Filtered Nsight Compute (`ncu`) Recipes

Never run unfiltered `ncu` over an entire benchmark sweep—kernel replay multiplies
runtime by 10x–100x. Always filter to the target kernel and capture a single replay on
an idle or exclusively leased GPU.

> Note: `ncu` requires hardware counter permissions (`--cap-add SYS_ADMIN` in Docker or
> `NVreg_RestrictProfilingToAdminUsers=0` on the host). Do not run `ncu` simultaneously
> with CUPTI-based tracers (such as `torch.profiler` CUPTI mode or `kern bench`) when
> CUPTI subscriptions conflict; invoke the target kernel via a minimal single-shape
> runner or standalone reproducer.

## 1. Fast Roofline Verification (`--set roofline`)

Use this first on any `VERIFY-NCU` or `HIGH-HEADROOM` op after passing `static_audit.py`.
It isolates true kernel duration (stripping PDL predecessor wait), actual DRAM bytes
transferred, L2 hit rate, and actual SM clock:

```bash
ncu --set roofline \
  --kernel-name-base demangled \
  -k "regex:<kernel_regex>" \
  --launch-skip 5 \
  --launch-count 1 \
  -f -o roofline_rep \
  <command>
```

Summarize and compare directly against `hw_profile.json` (no GUI required):

```bash
python3 "$SKILL_DIR/scripts/ncu_summary.py" roofline_rep.ncu-rep \
  --profile hw_profile.json
```

Check these deltas against `roofline_report.py`:
- **`duration_us` << profiled graph-call time**: In-graph timing was inflated by PDL
  predecessor wait or multi-stream overlap. Do not chase phantom latency inside this
  kernel.
- **NCU DRAM read/write bytes >> analytical `op_specs.json` bytes**: Traffic amplification
  (uncoalesced sectors, register spill, repeated KV reloads, or cache thrashing)—real
  optimization headroom.
- **NCU DRAM bytes << analytical bytes** (with high `lts__t_sector_hit_rate.pct`):
  Working set hits warm L2 from the previous kernel (`l2_resident: true` in `op_specs.json`).
- **`sm_clk` << `sustained_tdp.sustained_sm_clock_mhz`**: Power-cap or thermal throttling
  during this kernel; adjust expectations before chasing compute TFLOPS.

## 2. Deep Microarchitecture Capture (`--set full`)

Run only after `static_audit.py` and `ncu_summary.py` confirm genuine recoverable headroom:

```bash
ncu --set full \
  --kernel-name-base demangled \
  -k "regex:<kernel_regex>" \
  --launch-skip 5 \
  --launch-count 1 \
  -f -o full_rep \
  <command>
```

Hand `full_rep.ncu-rep` to **`ncu-report-skill`** for deep warp stall, bank conflict,
coalescing, and occupancy root-cause analysis.
