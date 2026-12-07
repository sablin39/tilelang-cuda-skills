# TileLang Core API Quick Reference

All symbols below live on `import tilelang.language as T` (the default CUDA
dialect) or top-level `tilelang`. See [language-docs.md](language-docs.md) for
lazy factory vs eager `@tilelang.jit` execution rules.

## Definition, launch, and symbolics

| API | Signature & contract |
| --- | --- |
| `@tilelang.jit(...)` | `jit(func=None, *, out_idx=None, target=None, target_host=None, execution_backend=None, verbose=None, pass_configs=None, debug_root_path=None, compile_flags=None)`. Infers lazy (`@T.prim_func`) vs eager (`T.empty`). Compile-time args/defaults must be hashable. |
| `@T.prim_func` | Decorator defining a TIR kernel returned by a lazy factory. |
| `tilelang.compile(...)` | Compile a `PrimFunc` to `JITKernel`. Valid `execution_backend` values: `"auto"`, `"tvm_ffi"`, `"cython"`, `"nvrtc"`, `"torch"`, `"cutedsl"`, `"pto"`. |
| `T.Tensor` | `T.Tensor(shape, dtype)`. Contiguous dense tensor parameter contract. |
| `T.StridedTensor` | `T.StridedTensor(shape, strides, dtype)`. Explicit stride tensor parameter contract. |
| `T.empty` | `T.empty(shape, dtype=T.float32)`. Allocates a returned output tensor in eager `@tilelang.jit` or inside `@T.prim_func` (never combine with `out_idx`). |
| `T.dynamic` | `T.dynamic("M", dtype="int32")` or `T.dynamic("M, N, K")`. Runtime symbolic dimension(s) (`T.symbolic` is deprecated). |
| `T.const` | `T.const("M, N, K", dtype="int32")`. Eager-JIT compile-time dimensions bound from tensor args; each var must appear directly in a buffer shape or stride. |
| `T.Kernel` | `T.Kernel(*blocks, threads=128, prelude=None, cluster_dims=None, name=None)`. Binds `1..3` grid indices (`bx`, `by`, `bz`); `cluster_dims` launches SM90+ CTA clusters. |
| `T.ClusterKernel` | `T.ClusterKernel(*blocks, cluster_dims=..., threads=128, prelude=None, name=None)`. Explicit SM90+ cluster launch frame with required `cluster_dims`. |
| `T.annotate_host_mapped_buffers` | `T.annotate_host_mapped_buffers(*buffers)`. Declares global parameters backed by registered/mapped host CPU memory (`tvm_ffi` and `cython` launchers). |

## Storage, movement, prefetch, and PDL

| API | Signature & contract |
| --- | --- |
| `T.alloc_shared` | `T.alloc_shared(shape, dtype, scope="shared.dyn")`. CTA-shared SRAM buffer. |
| `T.alloc_fragment` | `T.alloc_fragment(shape, dtype, scope="local.fragment")`. Thread-distributed register tile. |
| `T.alloc_local` | `T.alloc_local(shape, dtype)`. Thread-private array storage. |
| `T.alloc_var` | `T.alloc_var(dtype, init=..., scope="local.var")`. Mutable thread-private scalar variable. |
| `T.alloc_tmem` | `T.alloc_tmem(shape, dtype)`. Blackwell SM100 Tensor Memory (`shared.tmem`), paired with `T.deallocate_tmem`. |
| `T.alloc_barrier` | `T.alloc_barrier(arrive_count)`. Shared-memory mbarrier (`shared.barrier`). |
| `T.copy` | `T.copy(src, dst, *, coalesced_width=None, disable_tma=False, eviction_policy=None, prefer_instruction=None, annotations=None, loop_layout=None)`. Synchronous semantics. `eviction_policy`: `"evict_normal"`, `"evict_first"`, `"evict_last"`. `prefer_instruction`: `"tma"`, `"cp_async"`, `"sync"`. Pass `disable_tma=True` per copy (`tl.disable_tma_lower` is deprecated). |
| `T.clear` / `T.fill` | `T.clear(buf)` zeros storage; `T.fill(buf, value)` fills with a constant (e.g. `-T.infinity(dtype)`). |
| `T.prefetch_l1` | `T.prefetch_l1(x[i])`. Prefetch global or local cache line containing `x[i]` into L1. |
| `T.prefetchu_l1` | `T.prefetchu_l1(x[i])`. Prefetch global cache line containing `x[i]` into uniform L1. |
| `T.prefetch_l2` | `T.prefetch_l2(x[i], eviction_policy=None)`. Prefetch global/local cache line into L2 (`"evict_normal"` / `"evict_last"` on global SM80+). |
| `T.pdl_trigger` / `T.pdl_sync` | `T.pdl_trigger()` signals downstream kernel launch readiness; `T.pdl_sync()` waits for upstream completion (SM90+ Programmatic Dependent Launch). |

## GEMM, block-scaled GEMM, reductions, and loops

| API | Signature & contract |
| --- | --- |
| `T.gemm` | `T.gemm(A, B, C, transpose_A=False, transpose_B=False, policy=T.GemmWarpPolicy.Square, clear_accum=False, mbar=None)`. Synchronous GEMM: auto-emits `warpgroup_wait` on Hopper WGMMA and `mbarrier_wait_parity` on Blackwell TCGEN5MMA (`mbar` required on TCGEN5MMA). |
| `T.wgmma_gemm` | `T.wgmma_gemm(A, B, C, transpose_A=False, transpose_B=False, policy=T.GemmWarpPolicy.Square, clear_accum=False)`. Explicit async Hopper WGMMA without implicit wait; pair with `T.wait_wgmma`. |
| `T.tcgen05_gemm` | `T.tcgen05_gemm(A, B, C, transpose_A=False, transpose_B=False, policy=T.GemmWarpPolicy.Square, clear_accum=False, *, mbar=..., use_2cta=False)`. Explicit async Blackwell TCGEN5MMA without implicit wait; pair with `T.mbarrier_wait_parity` (`mbar=None` defers arrival). |
| `T.gemm_blockscaled` | `T.gemm_blockscaled(A, B, C, SFA, SFB, transpose_A=False, transpose_B=False, policy=T.GemmWarpPolicy.Square, clear_accum=False, *, k_start, sf_a_granularity_k, sf_b_granularity_k, mbar=None, use_2cta=False, sf_layout=None)`. Requires `k_start`, `sf_a_granularity_k`, `sf_b_granularity_k`. SM100 (`C`, `SFA`, `SFB` in TMEM) requires `mbar` and supports `use_2cta`; SM120 (`C` in fragment) uses `sf_layout` (`"rowmajor"` or `"blockscaled_chunk_kmajor"`). |
| `T.tcgen05_gemm_blockscaled` | `T.tcgen05_gemm_blockscaled(A, B, C, SFA_tmem, SFB_tmem, ..., mbar=None, *, k_start, sf_a_granularity_k, sf_b_granularity_k, use_2cta=False)`. Explicit async SM100 block-scaled TCGEN5MMA. |
| `T.mma_gemm_blockscaled` | `T.mma_gemm_blockscaled(A, B, C, SFA, SFB, ..., *, k_start, sf_a_granularity_k, sf_b_granularity_k, sf_layout=None)`. Explicit synchronous SM120 warp-level NVF4/UE4M3 MMA. |
| `T.make_blockscaled_gemm_layout` | `T.make_blockscaled_gemm_layout(C_tmem, A, transpose_A=False)`. Builds TMEM store layout; pass to `T.annotate_layout({C_tmem: layout})` before `T.copy(C_tmem, ...)`. |
| `T.reduce_sum` / `reduce_max` / `reduce_min` | `T.reduce_*(buffer, out, dim=-1, clear=True, batch=1)`. **`clear=True` is the default**; pass `clear=False` when accumulating across loop iterations! Also `reduce_abssum`, `reduce_absmax`, `reduce_bitand`, `reduce_bitor`, `reduce_bitxor`. |
| `T.alloc_reducer` & epoch ops | `acc = T.alloc_reducer(shape, dtype, op="sum")`; `T.reducer_init(acc, init=None)`; inside `T.Parallel`: `T.reducer_update(acc[idx], val)`; `T.finalize_reducer(acc, dst_frag, batch=1)`. |
| `T.Parallel` | `T.Parallel(*extents, coalesced_width=None, loop_layout=None, prefer_async=None)`. Thread-parallel elementwise loop (`prefer_async=True` requests `cp.async` outside pipelines). |
| `T.Pipelined` | `T.Pipelined(start, stop=None, num_stages=0, order=None, stage=None)`. Software pipeline loop; see [pipeline-and-layouts.md](../../optimizing-tilelang-programs/references/pipeline-and-layouts.md). |
| `T.serial` / `T.unroll` | `T.serial(start, stop=None, step=None)`; `T.unroll(start, stop=None, step=None, *, explicit=False, unroll_factor=None)`. |
| `T.atomic_add` / `addx2` / `addx4` | `T.atomic_add(dst, val, memory_order=None, return_prev=False, use_tma=False)` (scalar or tile-region; SM90+ TMA `cp.reduce` when `use_tma=True`); `T.atomic_addx2` (paired fp16/bf16); `T.atomic_addx4` (SM90+ float4). |
| Scalar math & masking | `T.cast(x, dtype)`, `T.if_then_else(cond, x, y)`, `-T.infinity(dtype)`, `T.ceildiv(a, b)`, `T.exp`, `T.exp2`, `T.log`, `T.log1p`, `T.log2`, `T.rsqrt`, `T.sigmoid`, `T.abs`, `T.max`, `T.min`. |

## Inspection, TVM namespaces, and validation

| Item | Contract |
| --- | --- |
| `tvm.tirx` & `tvm.s_tir` | TileLang uses `tvm.tirx` (`PrimFunc`, `Buffer`, `Var`, `PyStmtExprVisitor`, `tvm.tirx.transform.prim_func_pass`) and `tvm.s_tir` (`Schedule`, `s_tir.transform.*`). There is **no** `tvm.tir` namespace. |
| `fn.get_tir(...)` / `fn.compile(...)` | Emit specialized `tvm.tirx.PrimFunc` or `JITKernel` (eager functions require concrete tensors or `M=...` kwargs to bind `T.const`). |
| `kernel.get_kernel_source()` / `get_host_source()` | Generated CUDA C++ device code and host launch/check wrapper; see [compiler-tools.md](../../debugging-tilelang-programs/references/compiler-tools.md). |
| `T.print` / `T.device_assert` | `T.print(obj, msg="")` (guard thread scope to avoid output floods); `T.device_assert(cond, msg="")`. |
| `profiler.assert_allclose(...)` | `kernel.get_profiler().assert_allclose(ref_prog, input_tensors=None, atol=1e-2, rtol=1e-2)`. **Dynamic-shape kernels require `input_tensors=[...]`** (auto-supply cannot guess `T.dynamic` sizes). For timing, see [profiling](../../profiling-tilelang-programs/SKILL.md). |
