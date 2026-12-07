# Tensor Lifetime SVG Input for Design Documents

`scripts/render_tensor_lifetimes.py` consumes reviewed lifetime intervals and
access events from JSON and writes a standalone responsive SVG. Derive the input
from a named TileLang lowering pass (`TL_LOWER_TRACE`, shared-memory allocator
logs) or a measured device trace (`%globaltimer` / IKET); the script does not
infer intervals on its own.

## Schema

```json
{
  "title": "Blackwell pipelined GEMM buffer lifetimes",
  "subtitle": "M=N=K=4096, block=128x256x64, after MergeSharedMemoryAllocations",
  "axis": {
    "kind": "compiler-event",
    "label": "lowered statement event index",
    "end_semantics": "exclusive",
    "min": 0,
    "max": 14
  },
  "events": [
    {"at": 2, "label": "TMA issue + expect_tx"},
    {"at": 6, "label": "tcgen05 MMA issue"},
    {"at": 9, "label": "mbarrier_wait_parity"}
  ],
  "buffers": [
    {
      "name": "A",
      "scope": "global",
      "start": 1,
      "end": 4,
      "interval": "access",
      "note": "caller-owned; TMA reads",
      "accesses": [
        {"at": 2, "kind": "read"}
      ]
    },
    {
      "name": "A_shared_0",
      "scope": "shared.dyn",
      "start": 2,
      "end": 8,
      "interval": "allocator-live",
      "offset_bytes": 0,
      "size_bytes": 16384,
      "accesses": [
        {"at": 2, "kind": "write"},
        {"at": 6, "kind": "read"}
      ]
    },
    {
      "name": "mma_mbar",
      "scope": "shared.barrier",
      "start": 1,
      "end": 10,
      "interval": "allocator-live",
      "size_bytes": 8,
      "accesses": [
        {"at": 6, "kind": "barrier"},
        {"at": 9, "kind": "wait"}
      ]
    },
    {
      "name": "C_tmem",
      "scope": "shared.tmem",
      "start": 5,
      "end": 12,
      "interval": "tmem-allocated",
      "size_bytes": 131072,
      "accesses": [
        {"at": 6, "kind": "write"},
        {"at": 10, "kind": "read"}
      ]
    },
    {
      "name": "C_epilogue",
      "scope": "local.fragment",
      "start": 10,
      "end": 13,
      "interval": "logical-access",
      "uncertain": true,
      "note": "logical fragment span, not physical ptxas register lifetime",
      "accesses": [
        {"at": 10, "kind": "write"},
        {"at": 12, "kind": "read"}
      ]
    }
  ]
}
```

## Field contracts and supported TIR scopes

- **Required fields:** `axis.kind` (`"compiler-event"`, `"source-order"`, or
  `"runtime"`), `axis.label` (include units such as `GPU timestamp (us)` or
  `%globaltimer (ns)` for `"runtime"`), and a nonempty `buffers` list where each
  entry defines `name`, `scope`, `start`, and `end` (`end >= start`). When
  `axis.min` / `axis.max` are omitted, bounds are derived from buffer intervals
  and events.
- **Supported memory scopes (ordered from off-chip to thread-private):**
  - Off-chip DRAM: `global`
  - CTA shared SRAM & barriers: `shared`, `shared.dyn`, `shared.barrier`,
    `shared.cluster_barrier`
  - Blackwell SM100 Tensor Memory: `tmem`, `shared.tmem`
  - Register fragments, reducers, and thread locals: `fragment`,
    `local.fragment`, `local.reducer`, `local`, `local.var`
  The renderer groups rows by this hierarchy, falls back cleanly on unknown
  dotted sub-scopes (`shared.*`, `local.*`), and **renders legend entries
  dynamically** for only the scopes and access kinds present in `buffers`.
- **Optional annotations:** `offset_bytes` and `size_bytes` record shared-arena
  or TMEM footprints; `uncertain: true` draws a dashed border (useful for
  pre-`ptxas` register spans); `accesses[].kind` accepts `"read"`, `"write"`,
  `"wait"`, `"barrier"`, or `"other"`; top-level `events` draw dashed vertical
  reference lines.

## Command

```bash
python3 <design-doc-skill>/scripts/render_tensor_lifetimes.py \
  lifetimes.json --output lifetimes.svg
```
