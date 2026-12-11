# kern Manifest Schema v7 Checklist

Contract derived from `kern/schema/manifest-v7.schema.json` and `kern-runtime`.
Parsing is strict (`deny_unknown_fields`, duplicate object keys rejected).

## Top-Level Fields

- `schema_version`: literal `7`
- `model`: model identifier string
- `constants` (optional): `UPPER_SNAKE -> number` expanded before validation
- `topology` (optional): `{"groups": {"tp": 8, "ep": 4}}`
- `chat` (optional): `{"tool_parser": "<name>"}`
- `vars`: `{"<name>": {"max": u64, "axis"?: "rows"|"groups"|"ranks"}}` (min is always `1`)
- `states`:
  - Paged KV cache: `{"bytes_per_token": u64}`
  - Fixed state: `{"bytes": u64}`
  - Per-sequence recurrent/SSM/SWA state: `{"bytes_per_seq": u64}`
  - Optional sharding: `"shard": {"by": "position"|"heads", "group": "<g>", ...}`
- `buffers`:
  - `dtype`: `bf16 | f16 | f32 | fp8e4m3 | fp8e8m0 | i8 | i32 | u32 | i64 | u64 | u8`
  - `kind`: `input | output | inout | weight | source | workspace | carry | peer`
    - Pair `source` (freed after `derive` runs) with `carry` (persistent derived
      weights such as packed/quantized/transposed tensors) to avoid wasting VRAM
      on raw checkpoint staging copies.
    - Optional `placement`: `"device"` (default) or `"host"` (pinned host weights).
    - Multi-GPU peer memory: set `export: true` on shared buffers/states and
      declare `kind: "peer"` with `of` and `group` for the `u64[group_size]`
      device-pointer table.
  - `fill` (serving protocol roles): `token | position | valid | slot | seq_len |
    cu_seqlens | blocks | temperature | top_k | top_p | min_p | seed | tokens |
    count | error`
  - `domain` (optional): `{"min"?, "max"?, "index_into"?, "stride"?: u64, "monotone"?: bool}`
    - Page tables (`block_table`: `[groups, max_blocks]`) and per-sequence line
      tables (`[lines, groups]`) use `domain.index_into` + `stride` with no `fill`.
  - `bind` (required for every `weight` / `source` buffer): array of segments
    laid end-to-end with `tensor`, optional `rows`/`cols`, and optional `interleave`.
- `modules`: `{"<mod>": {"source": "<filename-or-url>", "sha256": "<64-hex>"}}`
  - **`sha256` is the sole runtime identity**; SM arch is not in the manifest
    and is enforced by the CUDA driver on `cuModuleLoad`.
  - Local `--kernels <dir>` hashes all `*.cubin` files in `<dir>` and is
    repeatable (`--kernels <dir1> --kernels <dir2>`) to resolve cubins across
    multiple directories.
- `ops`:
  - `params`: typed ABI (`"in|out|inout buffer<dtype>"`, `"in|out|inout state"`,
    `"i32"|"i64"|"f32"|"u8"`, `"bytes<n>"`).
  - `impl.launches`: `KernelLaunch` (`module`, `entry`, `block`, `grid`, optional
    `shared_mem`, `cluster`, `pdl`, `when`, `args` with `pack`/`tensormap`) or
    `ExternLaunch` (`entry: "extern:<name>"`, optional `algo`).
  - Arithmetic expressions (`{"mul": ...}`, `{"ceil_div": ...}`) are valid in
    `grid` only — `call` arguments accept buffers, vars, or scalar literals.
  - Runtime checks exact param byte sizes via `cuFuncGetParamInfo`, enforces
    `shared_mem <= 232_448`, `cluster <= 16`, `block <= 1024`, and scans
    peer-memory cubins with `cuobjdump -sass` to ban multicast TMA instructions.
- `programs`:
  - `once: true` / `derive: true`: executed once at load time.
  - Serving programs (`prefill`, `decode`, optional `round`): declare
    `batch: {"groups": ..., "rows": ..., "context"?: ...}` and `graph: true`.

## Common Pitfalls

1. **Serving protocol requirements**: `kern verify` always runs `Protocol::check`
   and rejects uncalled ops. A valid serving manifest must declare both
   `axis: rows` and `axis: groups` vars, required `fill` buffers (`token`,
   `position`, `slot`, `seq_len`, `tokens`), explicit sampling `fill` buffers
   (`temperature`, `top_k`, `top_p`, `min_p`, `seed`) for non-greedy sampling,
   and matching `batch` programs (`prefill`, `decode`).
2. **Per-sequence `line_table` layout & null slot**: `line_table`
   (`[lines, max_seqs]`) keeps static column stride `max_seqs` (never shrinks
   with dynamic `seqs`), and slot `0` is permanently reserved as the null line
   (used for CUDA Graph padding) — index directly by
   `slot = line_table[layer * MAX_SEQS + seq]` without `slot - 1`, and guard
   every state write with `if (slot <= 0) return;`.
3. **Weight `bind`, 0-D scalars & transposes**: Every `weight` / `source` buffer
   must bind at least one checkpoint tensor; inspect exact `safetensors` shapes
   first and use a `derive` program for layout transforms. Concatenating `N`
   0-D scalar tensors (shape `[]`) along axis 0 produces shape `[N, 1]`, not `[N]`.
4. **Never scale static `grid` linearly with `max_context`**: On 128K–1M context
   manifests, mapping `max_context` directly to a static `grid` dimension launches
   thousands of empty early-return CTAs on short prompts. Use a fixed
   SM-proportional grid dimension (e.g., `SM_count` or `2 * SM_count`) with an
   in-kernel grid-stride loop.
5. **Dynamic shared memory > 48 KB**: Declare `shared_mem` explicitly in the
   launch so `kern-runtime` sets `MAX_DYNAMIC_SHARED_SIZE_BYTES`.
6. **Struct alignment & TMA descriptors**: Drive `pack` offsets from a host ABI
   probe (`*_abi.cu`); 128-byte `tensormap` fields must be 64-byte aligned.
