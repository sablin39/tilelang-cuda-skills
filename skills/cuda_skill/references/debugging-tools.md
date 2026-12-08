# CUDA Debugging Tools

Minimize failing kernels to a deterministic reproducer with fixed inputs, an independent reference, checked CUDA API status codes, and an explicit `cudaDeviceSynchronize()` boundary that surfaces asynchronous device traps.

## 1. Select the Compute Sanitizer subtool

| Subtool | Catches | Scope limit |
| --- | --- | --- |
| `memcheck` | Out-of-bounds, unaligned, or illegal global/shared/local/TMEM accesses (`-Xptxas=-g-tmem-access-check`); leaks (`--leak-check full`) | Does not check mathematical values |
| `racecheck` | Shared-memory (`__shared__`) data races (RAW, WAR, WAW) | Does not detect global-memory races across CTAs |
| `initcheck` | Reads from uninitialized global device memory (add `--track-unused-memory` to also report unused allocation regions) | Passing only means memory was written before read |
| `synccheck` | Divergent or illegal `__syncthreads()`, warp-sync, or barrier participation | Does not prove arbitrary custom `mbarrier` phase logic |
| `cuda-gdb` | Hardware exception coordinates, thread/warp registers, and backtraces | `-G` debug builds alter register allocation and timing |

Compile with `-O3 -lineinfo` so sanitizer backtraces report exact file and line numbers without altering release optimization schedules (substitute `-arch=sm_90a`, `sm_100a`/`sm_100f`, `sm_103a`/`sm_103f`, or `sm_120a`/`sm_120f` for the active GPU; on `sm_100*`/`sm_103*`, add `-Xptxas=-g-tmem-access-check` for TMEM access checking under `memcheck`):

```bash
nvcc -std=c++17 --expt-relaxed-constexpr -O3 -lineinfo -Xptxas=-g-tmem-access-check -arch=sm_100a kernel.cu -o repro

compute-sanitizer --tool memcheck  --error-exitcode 1 --show-backtrace yes --print-limit 20 ./repro
compute-sanitizer --tool racecheck --error-exitcode 1 ./repro
compute-sanitizer --tool initcheck --error-exitcode 1 ./repro
compute-sanitizer --tool synccheck --error-exitcode 1 ./repro
```

Useful flags:
- `--error-exitcode 1`: Forces a non-zero exit status when errors are detected even if the host binary exits 0.
- `--destroy-on-device-error kernel`: Terminates only the faulting kernel rather than tearing down the entire CUDA context.
- Always investigate the **first** reported fault first; cascading errors after a corrupted pointer or barrier trap are usually secondary noise.

## 2. Batch `cuda-gdb` inspection and bounded `printf`

```bash
# Separate debug binary for stepping only; never benchmark a -G binary.
nvcc -std=c++17 --expt-relaxed-constexpr -g -G -arch=sm_100a kernel.cu -o repro_dbg
cuda-gdb -batch -ex run -ex bt -ex 'info cuda threads' ./repro_dbg
```

When using device `printf`, gate it tightly by single thread/block coordinates (`if (blockIdx.x == 0 && threadIdx.x == 0)`), keep all collective barriers and warpgroup/cluster ops **outside** the divergent `if`, flush via `cudaDeviceSynchronize()`, and re-run both correctness and `racecheck`/`synccheck` after removing instrumentation.

## 3. Architecture-Specific Fault & Trap Checklist (`sm_90` / `sm_100` / `sm_103` / `sm_120`)

### Target suffix & feature-gate mismatches (`a` vs `f` vs baseline)

PTX target specifiers follow three compatibility tiers ([.target directive](ptx-docs/11-directives/11.1.2-ptx-module-directives-.target.md)):
- **Baseline (`sm_90`, `sm_100`, `sm_103`, `sm_120`):** Forward-compatible onion layer across later generations; omits architecture-specific and family-specific Tensor Core features.
- **Family-specific (`f` suffix: `sm_100f`, `sm_103f` in the `sm_10x` family; `sm_120f` in the `sm_12x` family):** Portable to later SMs within the same architecture family only (`sm_100f` runs on `sm_103`, not `sm_120`).
- **Architecture-specific (`a` suffix: `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`):** Unlocks SM-specific instructions and runs only on that exact architecture.

| Target | Hardware tier | Tensor Core / cluster execution model | Typical launch or runtime trap |
| --- | --- | --- | --- |
| `sm_90` / `sm_90a` | Hopper (H100/H200) | `wgmma.mma_async` + `setmaxnreg` (`sm_90a`), clusters (`barrier.cluster`), TMA (`sm_90`+) | Missing `wgmma.fence.sync.aligned` or divergent `setmaxnreg` across warpgroup; running `sm_90a` `wgmma` cubin on `sm_10x`/`sm_12x` returns `cudaErrorNoKernelImageForDevice` (`209`) |
| `sm_100` / `sm_100f` / `sm_100a` | Blackwell Datacenter (B100/B200) | 5th-gen `tcgen05.*` + TMEM (128 lanes x 512 cols x 32-bit/CTA), 2-CTA `.cta_group::2`, CLC (`sm_100`+) | TMEM leak/alignment/fence traps, odd cluster size (`cudaErrorInvalidClusterSize` (`912`)), or issuing `sm_103a`-only `K=96` FP4 or `sm_103f+` `tcgen05.ld.red` on `sm_100` |
| `sm_103` / `sm_103f` / `sm_103a` | Blackwell Ultra (B300/GB300) | `sm_10x` family (`tcgen05.*` + TMEM + 2-CTA, incl. dense `.kind::mxf4`/`.kind::mxf4nvf4` with `.block16`/`.block32` on `sm_100f`+); adds `K=96` FP4 (`sm_103a`) and `tcgen05.ld.red` (`sm_103f`+) | Issuing `sm_100a`-only `tcgen05.mma.*.kind::i8` or `.scale_vec::*` on `sm_103*`, compiling **sparse** `tcgen05.mma.sp` `.kind::mxf4`/`.kind::mxf4nvf4` with `sm_100f`/`sm_103f` instead of `sm_100a`/`sm_103a`, or running an `sm_100a` cubin on `sm_103` |
| `sm_120` / `sm_120f` / `sm_120a` | Blackwell GeForce / RTX PRO Workstation | Warp-level `mma.sync.aligned` (`.kind::f8f6f4` / `.kind::mxf8f6f4` / `.kind::mxf4` / `.kind::mxf4nvf4` on `sm_120a`/`sm_120f`+); **no TMEM, no `tcgen05`, no `.cta_group::2`** | Compiling or dispatching `tcgen05`, TMEM, or `.cta_group::2` TMA paths onto `sm_120` fails with `cudaErrorNoKernelImageForDevice` (`209`), `cudaErrorIllegalInstruction` (`715`), or CuTe `CUTE_INVALID_CONTROL_PATH` |

Runtime error code definitions live in [group__cudart__types.md](cuda-runtime-docs/modules/group__cudart__types.md); CuTe/CUTLASS compile-time feature gates (`CUTLASS_ARCH_MMA_SM{90,100,103,120}{,A,F}_ENABLED`, `CUTE_ARCH_TCGEN05_TMEM_ENABLED`, `CUTE_ARCH_TMA_SM100_ENABLED`, `CUTE_ARCH_MMA_SM120_ENABLED`) live in `cutlass/arch/config.h` and `cute/arch/config.hpp`.

### `sm_100a`/`sm_100f` and `sm_103a`/`sm_103f` TMEM & `tcgen05` traps

Check these invariants whenever a `tcgen05` kernel hangs, returns garbage, or raises `cudaErrorIllegalInstruction` / `cudaErrorIllegalAddress`:

- **Missing `tcgen05.dealloc` before CTA exit:** Every `tcgen05.alloc` (`cute::TMEM::Allocator1Sm::allocate` / `Allocator2Sm::allocate` in `cute/arch/tmem_allocator_sm100.hpp`) must be paired with an explicit `tcgen05.dealloc` (`free`) before the CTA exits ([9.7.18.1](ptx-docs/9-instruction-set/9.7.18.1-tensor-memory.md), [9.7.18.7](ptx-docs/9-instruction-set/9.7.18.7-tensor-memory-allocation-and-management-instructions.md)). Omitting deallocation traps or deadlocks subsequent CTAs waiting for the SM's 512-column TMEM pool. Also verify:
  - Non-exclusive `nCols` is a power of two in `[32, 512]` (unit 32 columns); `.exclusive` allocations allow any multiple of 32 in `[32, 512]` on `sm_100f`/`sm_103f` and must be freed with `tcgen05.dealloc.exclusive` using the same `nCols`.
  - Subsequent `tcgen05.alloc` calls in the same CTA never increase `nCols` (undefined behavior) and never occur after `tcgen05.relinquish_alloc_permit` (`release_allocation_lock`).
  - All `tcgen05` instructions in a kernel use the same `.cta_group` qualifier (`.cta_group::1` or `.cta_group::2`).
- **Unaligned or illegal TMEM column/lane accesses:** TMEM addresses pack `(lane << 16) | col` (`cute::TMEM::DP`). Via `tcgen05.ld` / `tcgen05.st`, each warp in a warpgroup can access only its 32-lane partition: warp 0 accesses lanes 0-31, warp 1 accesses 32-63, warp 2 accesses 64-95, and warp 3 accesses 96-127 ([9.7.18.8](ptx-docs/9-instruction-set/9.7.18.8-tensor-memory-and-register-loadstore-instructions.md)). Every lane in the issuing warp must pass the exact same `taddr` and take the same control path (`.sync.aligned`), and the `dst` pointer passed to `tcgen05.alloc` must reside in `.shared::cta`.
- **Missing `tcgen05.fence` / `tcgen05.wait` / `tcgen05.commit` ordering:** `tcgen05.{mma,cp,shift,ld,st}` are asynchronous, and instructions issued by different warps are never implicitly pipelined ([9.7.18.6](ptx-docs/9-instruction-set/9.7.18.6-memory-consistency-model-for-5th-generation-of-tensorcore-operations.md)):
  - Pair `tcgen05.ld` with `tcgen05.wait::ld.sync.aligned` and `tcgen05.st` with `tcgen05.wait::st.sync.aligned` before reusing TMEM or signaling another warp (a true register dependency on `tcgen05.ld` output does not prevent memory anti-dependency hazards).
  - Track `tcgen05.{mma,cp,shift}` completion with `tcgen05.commit.cta_group::{1,2}.mbarrier::arrive::one` + `mbarrier.try_wait` ([9.7.18.12](ptx-docs/9-instruction-set/9.7.18.12-tensorcore-5th-generation-async-synchronization-operations.md)).
  - Bracket cross-thread or cross-warp TMEM handoffs with `tcgen05.fence::before_thread_sync` on the producer (implicit in `tcgen05.commit`) and `tcgen05.fence::after_thread_sync` on the consumer right after `mbarrier.try_wait` and before `tcgen05.ld` or `tcgen05.mma` ([9.7.18.11](ptx-docs/9-instruction-set/9.7.18.11-tensorcore-5th-generation-specialized-synchronization-operations.md)).
  - Insert `fence.proxy.async` between generic-proxy SMEM writes and async-proxy `tcgen05.{mma,cp}` reads.

### `sm_100a`/`sm_103a` 2-CTA (`.cta_group::2`) and `sm_90a` cluster & TMA traps

- **Odd or invalid cluster dimensions for `.cta_group::2`:** A 2-CTA pair consists of two CTAs whose `%cluster_ctarank` differs only in bit 0 ([9.7.18.5](ptx-docs/9-instruction-set/9.7.18.5-issue-granularity.md)); PTX permits the `.cta_group::2` TMA mbarrier in either peer CTA, while CuTe's `SM100_TMA_2SM_LOAD` (`cute/arch/copy_sm100_tma.hpp`) clears bit 0 to select the pair's even rank `ctarank & ~1`. In CUTLASS `2x1SM` UMMA builders (`sm100_common.inl`), **`ClusterShape_M` (`size<0>`) must be even** (`1x2x1` fails static assertion even though total CTAs is 2). Launching an odd cluster size, a grid not divisible by `clusterDim`, or a non-portable cluster size (> 8 CTAs without `cudaFuncAttributeNonPortableClusterSizeAllowed`, or > 32 hardware limit in `cute/arch/cluster_sm100.hpp`) fails with `cudaErrorInvalidClusterSize` (`912`) or deadlocks `.cta_group::2` `tcgen05.{alloc,dealloc}` waiting on a nonexistent peer CTA. Also ensure both peers call `Allocator2Sm::{allocate,free}` from fully active warps with the **same logical warp ID** and corresponding SMEM `dst_ptr` addresses.
- **Premature CTA exit or single-lane `cluster_sync()` (UB / hang):** Exiting a CTA while a peer CTA still accesses its `.shared::cluster` (DSMEM), targets it via `cp.async.bulk.tensor.shared::cluster` (`.multicast::cluster` or `.cta_group::2`), executes `.cta_group::2` `tcgen05.mma`, or issues `clusterlaunchcontrol.try_cancel.*.multicast::cluster::all` causes illegal memory accesses or hangs. At teardown, **first explicitly wait for all outstanding asynchronous operations to complete** (`barrier.cluster` does not drain async proxies), and then have **every non-exited thread** execute `cute::cluster_sync()` (`barrier.cluster.arrive.aligned` + `barrier.cluster.wait.aligned` in `cute/arch/cluster_sm90.hpp`; **never** wrap `cluster_arrive()`/`cluster_wait()` in `if (cute::elect_one_sync())`, which causes undefined behavior and hangs!) ([9.7.15.3](ptx-docs/9-instruction-set/9.7.15.3-parallel-synchronization-and-communication-instructions-barrier.cluster.md)). For `.cta_group::2`, synchronize peer CTAs **before** calling `tcgen05.dealloc.cta_group::2` in the same order on both peers; reversing `barrier.cluster` and `tcgen05.dealloc` between even and odd CTAs causes a non-deterministic hang ([9.7.18.5 Table 57](ptx-docs/9-instruction-set/9.7.18.5-issue-granularity.md)).
- **Wrong destination state space for remote mbarriers:** Under `.cta_group::2`, PTX allows the TMA mbarrier to reside in either peer CTA of the pair (CuTe `SM100_TMA_2SM_LOAD` places it in even rank `ctarank & ~1`, whereas custom PTX may place it in either peer). Whenever `cp.async.bulk.tensor` signals an mbarrier residing in the **peer** CTA's shared memory, `.dst` must be `.shared::cluster`; specifying `.shared::cta` fails to signal the remote barrier and hangs ([9.7.10.28](ptx-docs/9-instruction-set/9.7.10.28-data-movement-and-conversion-instructions-asynchronous-copy.md)).
- **Sub-byte (FP4 / FP6) `mbarrier.arrive.expect_tx` byte-count mismatch (perpetual hang):** Even when using unpacking TMA descriptors (`CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B`, `CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B`) that unpack 128 sub-byte elements into **128 bytes** of byte-wide shared memory (`globalAddress` and strides 32B aligned, `globalDim[0]` multiple of 128, `boxDim[0] == 128`), TMA `mbarrier::complete_tx::bytes` credits the **logical unpadded payload bytes** (`cutlass::bits_to_bytes(num_elems * cute::sizeof_bits_v<Element>)`, i.e., **64 bytes** for 128 FP4 elements or **96 bytes** for 128 FP6 elements; see `TmaTransactionBytes` in `cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp`), NOT the 128-byte unpacked SMEM allocation! Counting 128 unpacked SMEM bytes (or `num_elems * sizeof(uint8_t)`), or omitting scale-factor (`SFA`/`SFB`) transfers and peer-CTA transfers credited to the same `.cta_group::2` mbarrier, leaves `txCount > 0` and hangs `mbarrier.try_wait` on the first tile forever. Use `cuda-gdb -batch -ex run -ex 'info cuda threads'` (after interrupting a hung launch) to confirm warps are parked on `mbarrier.try_wait`.

### `sm_120a`/`sm_120f` and `sm_90a` specific traps

- **`sm_120` / `sm_120f` / `sm_120a`:** `sm_120` lacks TMEM, `tcgen05.*`, and the `.cta_group` qualifier (**omit** `.cta_group` completely on `sm_120`; spelling `.cta_group::1` is invalid on `sm_120`, and omitting it obtains single-CTA behavior). CUTLASS `sm120` block-scaled GEMM builders enforce `ClusterShape = 1x1x1`, PTX advises against TMA `.multicast::cluster`, and on `sm_120a` `.shared::cluster.global` TMA forbids sub-byte types and `.swizzle_atomicity` (whereas CLC `clusterlaunchcontrol.try_cancel`, including `.multicast::cluster::all` on `sm_120f`/`a`, is supported). Keep SM120 math on warp-level `mma.sync.aligned` (`cute/arch/mma_sm120.hpp`), matching exact allowed `{kind, scale_dtype, scale_vec_size}` combinations (`.kind::f8f6f4` unscaled; `.kind::mxf8f6f4` `1X` `ue8m0`; dense `.kind::mxf4` `2X` `ue8m0` only; dense `.kind::mxf4nvf4` `2X`/`4X` `ue8m0` or `4X` `ue4m3`; sparse `mma.sp` FP4 on `sm_120a`) and valid Table 46 `{byte-id, thread-id}` selectors ([9.7.16.3](ptx-docs/9-instruction-set/9.7.16.3-block-scaling-for-mma.sync.md)).
- **`sm_90a`:** Missing `wgmma.fence.sync.aligned` before the first `wgmma.mma_async` or after mutating accumulator / register-A fragments yields silent wrong outputs ([9.7.17.7](ptx-docs/9-instruction-set/9.7.17.7-asynchronous-wgmma-proxy-operations.md)). For `setmaxnreg.{inc,dec}.sync.aligned.u32`, all 4 warps in the warpgroup must execute the same instruction uniformly, synchronize explicitly before any subsequent `setmaxnreg`, and pass an immediate multiple of 8 in `[24, 256]` ([9.7.21.5](ptx-docs/9-instruction-set/9.7.21.5-miscellaneous-instructions-setmaxnreg.md)).

### Packed varlen (`cu_seqlens`) OOB & uninitialized tail traps

Variable-length packed kernels (FlashAttention varlen, jagged/grouped GEMM, MoE token dispatch) index sequences with `[cu_seqlens[b], cu_seqlens[b + 1])`. Always run `memcheck` and `initcheck` on adversarial edge cases (`seqlen = 0`, `seqlen = 1`, odd `seqlen`, and empty trailing slots):
- **Misaligned `cu_seqlens[b] * row_stride_bytes` byte offsets:** Pointing a 16-byte vectorized load (`ld.global.v4`) or `cp.async.bulk` directly at a sequence base address where `cu_seqlens[b] * row_stride_bytes` is not 16-byte aligned (for example, an odd token offset when `row_stride_bytes` is only 8B-aligned) triggers `cudaErrorMisalignedAddress` (`716`) or a `memcheck` misaligned-access fault. Note that `.ignore_oob` on `cp.async.bulk` only masks out-of-range byte copies while **still requiring 16-byte-aligned global and shared addresses and a `size` multiple of 16 bytes** ([9.7.10.28](ptx-docs/9-instruction-set/9.7.10.28-data-movement-and-conversion-instructions-asynchronous-copy.md)); use TMA tensor coordinates (with legal base/stride alignment) or predicated scalar/aligned-chunk prologues on unaligned sequence starts.
- **Cross-sequence / end-of-buffer OOB (`memcheck`):** Predicates must clamp against `seqlen = cu_seqlens[b + 1] - cu_seqlens[b]` (not `total_tokens`), otherwise the final tile of sequence `b` silently reads sequence `b + 1` or faults past `cu_seqlens[B]` on the last batch item.
- **Empty trailing document slots (`initcheck`):** Static-batch / CUDA Graph harnesses often pad `cu_seqlens` with trailing zero-length entries (`cu_seqlens[b] == cu_seqlens[b + 1]`). Ensure empty slots exit cleanly **before** issuing TMA/MMA or writing metadata, and never leave uninitialized workspace/output regions that downstream reductions read (verify with `compute-sanitizer --tool initcheck --track-unused-memory --error-exitcode 1`).

For TileLang-generated kernels, inspect TIR passes, layout inference, and generated CUDA source via [compiler-tools.md](../../tilelang/debugging-tilelang-programs/references/compiler-tools.md) (setting `PassConfigKey.TL_EMIT_LINE_DIRECTIVES: 2` so `compute-sanitizer` maps straight back to Python lines).
