# Input Formats, `op_specs.json` Schema, and Analytical Estimation Guide

`roofline_report.py` combines hardware ceilings (`hw_profile.json`), measured operator
timings (`--input`), and analytical bytes/FLOPs specs (`op_specs.json`).

## 1. Supported `--input` Timing Formats (Auto-Detected)

### Format A: Generic Flat List (`measurements.json`)
Minimal format for standalone CUDA, PyTorch, Triton, or custom micro-sweeps (`meas_us`
is accepted as an alias for `meas_ms`; wrapping in `{"measurements": [...]}` also works):

```json
[
  {
    "op": "flash_mla",
    "scenario": "r16384-kv128k",
    "meas_ms": 4.00,
    "calls": 1,
    "weight": 1.0,
    "vars": {"tokens": 16384, "context": 131072}
  }
]
```

### Format B: Generic Scenario-Grouped (`measurements.json`)
Best when you also measure full-graph wall time (`graph_ms`) so `overlap_ratio = sum(ops) / graph_ms`
can flag PDL or multi-stream overlap distortion:

```json
{
  "scenarios": [
    {
      "id": "prefill-2048-kv8192",
      "weight": 10,
      "graph_ms": 5.20,
      "vars": {"tokens": 2048, "context": 8192},
      "ops": [
        {"op": "qkv_gemm", "meas_ms": 1.80, "calls": 1},
        {"op": "kv_dequant", "meas_ms": 0.95, "calls": 1}
      ]
    }
  ]
}
```

### Format C: Native `kern bench` JSON
Directly pass the JSON output of `kern bench --out bench.json` with no conversion.
`roofline_report.py` auto-detects `scenarios[].scenario` + `scenarios[].calls[].in_program`,
converts microseconds to milliseconds, skips inactive `when`-guarded calls
(`in_program: null`), and filters multi-rank reports via `--rank slowest` (or `--rank 0`).

---

## 2. `op_specs.json` Schema

```json
{
  "schema_version": 1,
  "constants": {
    "hidden": 7168,
    "kv_dim": 576,
    "heads": 64,
    "top_k": 2048
  },
  "ops": {
    "fp8.moe.gu": {
      "op_class": "grouped_gemm",
      "dtype": "fp8",
      "bytes_read": "tokens * 8 * hidden * 1 + 256 * 2048 * hidden * 1",
      "bytes_write": "tokens * 8 * 2048 * 2",
      "flops": "2 * tokens * 8 * hidden * 2048",
      "mma_m": "max(16, (tokens * 8) / 256)",
      "is_fusable_glue": false
    },
    "kv_dequant": {
      "op_class": "elementwise_rw",
      "dtype": "bf16",
      "bytes_read": "sum_context * 656",
      "bytes_write": "sum_context * kv_dim * 2",
      "flops": "0",
      "is_fusable_glue": true
    }
  },
  "patterns": {
    "rms_norm.*": {
      "op_class": "elementwise_rw",
      "dtype": "bf16",
      "bytes_read": "tokens * hidden * 2 + hidden * 2",
      "bytes_write": "tokens * hidden * 2",
      "flops": "0",
      "is_fusable_glue": true
    }
  },
  "by_scenario": {
    "prefill-2048-kv8192": {
      "flash_mla": {
        "op_class": "attention",
        "dtype": "bf16",
        "bytes_read": 2147483648,
        "bytes_write": 134217728,
        "flops": 274877906944,
        "mma_m": 2048,
        "is_fusable_glue": false
      }
    }
  }
}
```

Resolution precedence per `(scenario_id, op)`: `by_scenario[scenario_id][op]` ->
`ops[op]` -> first full-match regex in `patterns`. Model/workload generators can emit
exact numeric `by_scenario` entries directly without writing formula strings.

### Field Reference

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `op_class` | string | Lookup key in `gemm_sol_tflops` (`gemm`, `grouped_gemm`, `attention`, `elementwise_rw`, `gather`, `comm`). |
| `dtype` | string | Precision key (`bf16`, `fp16`, `fp8`, `nvfp4`, `fp32`). |
| `bytes_read` | number / expr | Minimum algorithmic HBM bytes read by **one call** of this op. |
| `bytes_write` | number / expr | Minimum algorithmic HBM bytes written by **one call** of this op. Keep separate from `bytes_read` so R/W-ratio bandwidth interpolation works. |
| `flops` | number / expr | Algorithmic floating-point ops for one call (`2 * M * N * K` for GEMM). |
| `mma_m` | number / expr | Effective `M` dimension fed to Tensor Core tiles (defaults to `tokens`). For MoE grouped GEMM, use expected tokens per active expert. |
| `tiles` | number / expr | Optional CTA tile count for wave quantization adjustment (`ceil(tiles / SMs)`). |
| `gather_ops` | number / expr | Optional count of indirect scalar element gathers for MIO/HBM gather floor. |
| `comm_bytes` | number / expr | Optional collective payload bytes for NCCL alpha-beta floor. |
| `launches_per_call` | number | Kernel launches emitted per recorded call (default `1`). |
| `l2_resident` | bool | Set `true` only if the op's entire working set stays resident in L2 across calls. |
| `is_fusable_glue` | bool | Set `true` for standalone norms, quants, dequants, gathers, silu/mul, or copy ops that can be folded into a neighbor kernel. Triggers `FUSE-ONLY` instead of `CLOSED` when bandwidth-saturated. |
| `launch_only` | bool | Set `true` only for zero-traffic barrier/sync ops genuinely bound by launch overhead. Otherwise an all-zero spec is flagged `NEEDS-SPEC` so unfilled starter entries never surface as `HIGH-HEADROOM`. |
| `per_scenario` | bool | Set `true` if the formula already sums across all layers/calls in a scenario (default `false`: formula is per single call and multiplied by `calls`). |

### Safe Expression Variables

Expressions are evaluated with a restricted arithmetic AST (`+`, `-`, `*`, `/`, `//`,
`%`, `**`, `min`, `max`, `ceil`, `floor`, `abs`) over:
- Every key in `constants`
- Every numeric key in the scenario's `vars`
- Built-in scenario fields: `groups`, `rows`, `tokens` (`groups * rows`), `context`
  (`context[0]`), `max_context`, `sum_context`

---

## 3. SOLAR-Style Analytical Estimation Formulas

Estimate minimum algorithmic traffic (ignoring redundant reloads—those represent real
optimization headroom, not part of the physical floor):

- **Dense GEMM (`[M, K] x [K, N]`)**:
  - `bytes_read = M * K * elem_in + K * N * elem_w`
  - `bytes_write = M * N * elem_out`
  - `flops = 2 * M * N * K`
- **MoE Grouped GEMM (`E` experts, `top_k` active per token)**:
  - Active experts `E_act = min(E, tokens * top_k)`
  - `bytes_read = tokens * top_k * K * elem_in + E_act * K * N * elem_w`
  - `bytes_write = tokens * top_k * N * elem_out`
  - `flops = 2 * tokens * top_k * K * N`
  - `mma_m = max(16, (tokens * top_k) / E_act)`
- **Dense / Sparse Attention (`H_q` query heads, `H_kv` KV heads, head dim `D`, effective attend length `L_eff`)**:
  - `bytes_read = tokens * H_q * D * elem_q + L_eff * H_kv * (D_k + D_v) * elem_kv`
  - `bytes_write = tokens * H_q * D_v * elem_out`
  - `flops = 2 * tokens * H_q * L_eff * (D_k + D_v)` (for causal prefill with empty prefix, `L_eff = rows / 2`)
- **Elementwise / Norm / Quant / Dequant**:
  - `bytes_read = sum(input tensor bytes)`; `bytes_write = sum(output tensor bytes)`; `flops = 0`
  - Mark `is_fusable_glue: true`.
- **Cross-check with `ncu`**: If `roofline_report.py` flags `VERIFY-NCU` (`%SOL > 108%`),
  compare analytical `bytes_read/write` against `ncu_summary.py` DRAM counters to verify
  whether the kernel benefits from warm L2 hits or whether the formula miscounted.
