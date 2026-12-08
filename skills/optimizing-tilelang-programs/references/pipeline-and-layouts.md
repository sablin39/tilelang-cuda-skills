# Pipeline Scheduling, Warp Specialization, and Layouts

Start with compiler-inferred `T.Pipelined` and inferred layouts. Introduce manual
`stage`/`order` lists, role-based warp specialization, or a typed `T.WSSchedule`
only when specialized TIR or profiler stall metrics show an overlap gap.

## Inferred and manual `T.Pipelined` contracts

`T.Pipelined(start, stop=None, num_stages=0, order=None, stage=None)` defaults to
**`num_stages=0`**, which disables software pipelining unless manual `stage` /
`order` arrays are given. Pass `num_stages >= 1` (typically `2`..`4`) for
compiler-inferred multi-buffering. When specifying manual `stage` and `order`,
**omit `num_stages`** — pipeline depth is inferred as `max(stage) + 1`:

```python
for i in T.Pipelined(num_iters, stage=[0, 0, 1], order=[0, 1, 2]):
    base: T.int32 = i * BK
    idx = Ids[i]                         # read-only buffer load: replayable (no slot!)
    T.copy(A[idx, base], A_shared)       # slot 0: stage 0, order 0
    T.copy(B[base, bx * BN], B_shared)   # slot 1: stage 0, order 1
    T.gemm(A_shared, B_shared, C_local)  # slot 2: stage 1, order 2
```

**Slot-counting rule:** only scheduled executable statements (copies, fills,
GEMMs, reductions, stores, atomics, barriers/waits, and scalar binds reading a
buffer *written inside the same pipeline body*) consume `stage`/`order` slots.
Pure arithmetic aliases (`base = i * BK`) **and scalar loads from read-only
buffers (`idx = Ids[i]`)** are replayed at each consumer and consume no slots.

## Role-based automatic warp specialization (`"role_based"`)

For persistent Hopper/Blackwell kernels, pair
`PassConfigKey.TL_ENABLE_AUTO_WARP_SPECIALIZATION: "role_based"` with
`T.PersistentTileScheduler` and `T.annotate_ws_pipeline_depth` (multi-buffering
accumulators like `C_tmem` across persistent tiles; see `examples/aws/gemm.py`
and `examples/aws/flash_attention.py`):

```python
@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_WARP_SPECIALIZATION: "role_based"})
def gemm_ws_auto(A, B, sm_num: int, BM: int = 128, BN: int = 256, BK: int = 64):
    M, N, K = T.const("M, N, K")
    A: T.Tensor((M, K), T.float16)
    B: T.Tensor((N, K), T.float16)
    C = T.empty((M, N), T.float16)
    with T.Kernel(sm_num, threads=128) as block_id:
        A_s, B_s = T.alloc_shared((BM, BK), T.float16), T.alloc_shared((BN, BK), T.float16)
        C_tmem, C_frag = T.alloc_tmem([BM, BN], T.float32), T.alloc_fragment((BM, BN), T.float32)
        sched = T.PersistentTileScheduler(T.ceildiv(M, BM), T.ceildiv(N, BN), swizzle_size=8)
        sched.init(block_id)
        while sched.valid():
            T.annotate_ws_pipeline_depth({C_tmem: 2})
            bx, by = sched.m_idx, sched.n_idx
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=3):
                T.copy(A[bx * BM, k * BK], A_s)
                T.copy(B[by * BN, k * BK], B_s)
                T.gemm(A_s, B_s, C_tmem, transpose_B=True, clear_accum=(k == 0))
            T.copy(C_tmem, C_frag)
            T.copy(C_frag, C[bx * BM, by * BN])
            sched.next_tile()
    return C
```

## Typed manual warp-specialization DSL (`T.WSSchedule`) and `T.ws`

To pin exact warp roles, `setmaxnreg` budgets, and full/empty barrier pipelines,
tag tile ops and `T.serial` loops with `annotations={T.WSID: "op_id"}` (wrap
`while` loops or multi-statement helpers in `with T.ws_op("id"):`) and attach a
`T.WSSchedule` via `T.annotate_ws_schedule` (`num_warps` must be a multiple of 4;
use `T.WSScope.ROOT` for root-level ops):

```python
T.annotate_ws_schedule(
    T.WSSchedule(
        num_warps=8,
        roles=[
            T.WSRole("TMA", warps_lo=0, warps_hi=1, max_nreg=40),
            T.WSRole("MMA", warps_lo=1, warps_hi=2, max_nreg=40),
            T.WSRole("Epilogue", warps_lo=4, warps_hi=8, max_nreg=224),
        ],
        pipelines=[
            T.WSPipeline("smem", [A_s, B_s], depth=num_stages),
            T.WSPipeline("tmem", [C_tmem], depth=num_persistent_stages),
        ],
        scopes=[
            T.WSScope("loop_k", {
                "TMA": [T.WSSync.producer_acquire("smem", stage=0), "copy_A", "copy_B",
                        T.WSSync.producer_commit("smem", stage=0)],
                "MMA": [T.WSSync.consumer_wait("smem", stage=0), "mma",
                        T.WSSync.consumer_release("smem", stage=0)],
            }),
            T.WSScope("loop_wave", {
                "TMA": ["loop_k", "sched_next"],
                "MMA": [T.WSSync.producer_acquire("tmem", stage=0), "loop_k",
                        T.WSSync.producer_commit("tmem", stage=0), "sched_next"],
                "Epilogue": [T.WSSync.consumer_wait("tmem", stage=0), "epilogue_store",
                             T.WSSync.consumer_release("tmem", stage=0), "sched_next"],
            }),
        ],
    )
)
```

For low-level hand-branched warpgroup kernels with manual `mbarrier` calls,
`with T.ws(0):` / `with T.ws(1):` guard 128-thread warp groups (`tx < 128`,
`128 <= tx < 256`), while `with T.ws(-1):` runs across all threads unpredicated.

## Copy and layout overrides

`T.copy` maintains synchronous completion; `T.async_copy` emits `cp.async`
without waiting and requires explicit `T.ptx_wait_group` + barrier visibility.
Override inferred layouts with `T.Parallel(..., loop_layout=frag)` or
`T.annotate_layout({buf: layout})` only after inspecting `TL_LOWER_TRACE` or
`tilelang.tools.plot_layout` in
[compiler-tools.md](../../debugging-tilelang-programs/references/compiler-tools.md).
