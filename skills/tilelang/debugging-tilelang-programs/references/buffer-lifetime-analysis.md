# Buffer Lifetime, Shared-Memory Reuse, and Register/Spill Analysis

Keep logical TIR access spans, compiler storage-reuse plans, and physical PTXAS/GPU execution separate:

| Axis | Question answered | Primary evidence |
| --- | --- | --- |
| Logical access span | Which TIR statements first/last touch a buffer? | TIR reads, writes, and opaque intrinsics at a chosen pass boundary |
| Compiler storage plan | Which local/shared buffers share an allocation or arena offset? | `StorageRewrite`, `TL_DEBUG_MERGE_SHARED_MEMORY_ALLOCATIONS`, generated CUDA |
| Physical registers & runtime | How many hardware registers/spills did PTXAS emit, and when do warps execute? | `--ptxas-options=--verbose`, `ncu --section LaunchStats`, IKET / `nsys` |

A TIR fragment's statement interval is not a physical register interval: PTXAS coalesces, rematerializes, extends live ranges, or spills registers to local memory (`lmem`). Conversely, caller-owned global tensors outlive the kernel, so compiler passes only observe their in-kernel access span.

## Inspect Physical Registers and Spills (`ptxas`)

Note that `kernel.n_regs` and `kernel.n_spills` are populated on HIP builds only (`None` on CUDA). On CUDA, pass `--ptxas-options=--verbose` via `compile_flags` or `PassConfigKey.TL_DEVICE_COMPILE_FLAGS` on a cache miss with `verbose=True`:

```python
import tilelang

kernel = tilelang.compile(
    prim_func,
    target="cuda",
    verbose=True,
    compile_flags=["--ptxas-options=--verbose"],
    # Or in pass_configs: {tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--ptxas-options=--verbose"]}
)
```

Run with `TILELANG_DISABLE_CACHE=1` so `nvcc`/`nvrtc` executes and prints `Used N registers, M bytes smem, K bytes stack frame, S bytes spill stores, L bytes spill loads`. Corroborate occupancy and spill traffic on the real launch with `ncu` (`LaunchStats` / `Occupancy`).

## Inspect and A/B Test Shared-Memory Reuse

Dump `MergeSharedMemoryAllocations`'s exact liveness intervals and byte packing to stderr (compile on a cache miss with `TILELANG_DISABLE_CACHE=1`; `TVM_LOG_DEBUG` is not required):

```python
kernel = tilelang.compile(
    prim_func,
    target="cuda",
    pass_configs={
        tilelang.PassConfigKey.TL_DEBUG_MERGE_SHARED_MEMORY_ALLOCATIONS: True,
    },
)
```

- Output reports `GEN`/`KILL` events plus each shared buffer's flattened statement `[start, end)` indices (`end` is one-past-last in the allocator's linear statement order, not a Python line number or timestamp), byte size, alignment, arena byte offset, and merged dynamic/static shared size.
- If no plan prints, verify `TILELANG_DISABLE_CACHE=1` forced lowering and more than one eligible shared allocation reached `MergeSharedMemoryAllocations`.
- **A/B hazard isolation**: set `PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True` to merge shared allocations into one array while giving every buffer a dedicated non-overlapping region. If disabling reuse fixes numerical corruption (and total shared bytes still fit the SM limit), an async copy, WGMMA, or warp-specialized consumer outlived the compiler's lexical last-touch interval and needs an explicit wait/barrier before reuse.
- For local/fragment reuse experiments, `PassConfigKey.TL_STORAGE_REWRITE_DETECT_INPLACE: True` enables in-place `dst[i] = f(src[i])` aliasing in `StorageRewrite` (default `False`), while `PassConfigKey.TIR_DISABLE_STORAGE_REWRITE: True` (`"tirx.disable_storage_rewrite"`) disables `StorageRewrite`.

## Choose the Right Lowering Boundary

Capture pass snapshots with `TL_LOWER_TRACE=html TILELANG_DISABLE_CACHE=1` ([compiler-tools.md](compiler-tools.md)) and inspect at the pass matching your question:

- **After pipeline planning & `LayoutInference`**: logical fragments, multi-stage buffer versions (`num_stages`), and `layout_map` thread/index mappings.
- **Around `LowerTileOp`**: lowering of `T.copy` / `T.gemm` / `T.reduce` into `cp.async` / TMA, `ldmatrix`, `ptx_mma` / WGMMA / `tcgen05`, and `mbarrier` calls.
- **Around `StorageRewrite` and `MergeSharedMemoryAllocations`**: local buffer reuse and final `buf_dyn_shmem` byte offsets.

## Programmatic `tvm.s_tir` and `tvm.tirx` Buffer Analysis

Bundled TVM exposes buffer-allocation and region helpers under `tvm.s_tir.analysis` and AST visitors under `tvm.tirx.stmt_functor`:

```python
from tvm.s_tir import analysis as s_analysis
from tvm.tirx import stmt_functor

func = factory.get_tir(M, N, K)  # or eager_fn.get_tir(a, b)

# 1. Summed explicit TIR allocation bytes per storage scope (excludes global params; not peak liveness)
allocated_by_scope = s_analysis.calculate_allocated_bytes(func)

# 2. Lowest common ancestor (LCA) statement enclosing all accesses of each buffer
access_lca = s_analysis.detect_buffer_access_lca(func)

# 3. Read, write, and opaque BufferRegions for a specific SBlock
# Build buffer_var_map = {buf.data: buf, ...} for buffers visible outside block
reads, writes, opaque = s_analysis.get_sblock_access_region(block, buffer_var_map)
```

To build a custom `[first_touch, last_touch]` table on a lowered `PrimFunc`, walk `func.body` with `stmt_functor.pre_order_visit` (or `post_order_visit`), assign monotonic statement indices, and record `BufferLoad`, `BufferStore`, `SBlock` regions, and opaque `tvm_access_ptr` / intrinsic pointer arguments per buffer (`scope()`, `dtype`, `shape`). Treat opaque pointer calls conservatively:

```python
from tvm import tirx

spans, step = {}, 0
def visit(node):
    global step
    if isinstance(node, (tirx.BufferLoad, tirx.BufferStore)):
        step += 1
        key = (node.buffer.name, node.buffer.scope())
        lo, hi = spans.get(key, (step, step))
        spans[key] = (min(lo, step), max(hi, step))

stmt_functor.pre_order_visit(func.body, visit)
```

## Account for Asynchronous Lifetimes

Lexical load/MMA statements end before hardware finishes reading or writing shared memory. A shared buffer remains live until its completion synchronization executes:

- **`cp.async`**: live through `cp.async.commit_group`, `cp.async.wait_group N` covering that group, and the thread barrier before another thread overwrites or consumes the slot.
- **TMA (`tma_load` / `tma_store`)**: live through the `mbarrier` phase completion (`mbarrier_wait_parity`) and consumer release barrier before the producer re-issues into that stage slot.
- **Async MMA (`wgmma` / `tcgen05`)**: shared operand tiles remain read-live in hardware until the matching `warpgroup.wait` / MMA completion barrier retires that descriptor; overwriting shared inputs immediately after issuing async MMA corrupts results.
- **Warp specialization**: live from producer-warp issue + arrival barrier until all consumer warps signal the empty/release barrier for that stage.
