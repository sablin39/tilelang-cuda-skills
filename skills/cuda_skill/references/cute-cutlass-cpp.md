# Pinned CuTe / CUTLASS C++ Multi-Arch Build, Dispatch, and PyTorch Glue

Use the suite's vendored CUTLASS headers (`<suite>/external/TileFoundry/third_party/cutlass/include`) for deterministic, zero-wheel-dependency CuTe / CUTLASS C++ kernels bound into PyTorch (`torch.autograd.Function`), `tvm_ffi`, or TileFoundry (`@runtime.module`).

## 1. Locate the pinned CUTLASS headers

`scripts/install-skills.sh` checks out `external/TileFoundry/third_party/cutlass` recursively and verifies `include/cute/tensor.hpp`. Resolve paths relative to `tilefoundry`:

```python
from pathlib import Path
import tilefoundry

def pinned_cutlass_includes() -> list[str]:
    tf_root = Path(tilefoundry.__file__).resolve().parents[2]
    cutlass = tf_root / "third_party" / "cutlass"
    assert (cutlass / "include" / "cute" / "tensor.hpp").is_file(), f"Missing CUTLASS at {cutlass}"
    return [str(cutlass / "include"), str(cutlass / "tools" / "util" / "include")]
```

Inspect `third_party/cutlass/include/cute/` (`tensor.hpp`, `arch/config.hpp`, `arch/mma_sm*.hpp`, `arch/copy_sm*.hpp`, `atom/mma_traits_sm*.hpp`) before adapting snippets so template parameters match the pinned headers.

## 2. Multi-arch compiler flags and target selection

PTX ISA `.target` rules ([11.1.2-ptx-module-directives-.target.md](ptx-docs/11-directives/11.1.2-ptx-module-directives-.target.md)) distinguish three suffixes:
- **Plain (`sm_90`, `sm_100`, `sm_103`, `sm_120`)**: baseline onion-layer ISA; rejects `wgmma`, `tcgen05`/TMEM, SM120 block-scaled FP4/FP6/FP8 `mma.sync`, and accelerated cluster multicast.
- **Arch-specific `a` (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`)**: unlocks all features on that exact SM (non-portable to newer SMs), including `tcgen05` `.kind::i8` and `.scale_vec::{1X,2X,4X}` (`sm_100a`), `K=96` `mxf4`/`mxf4nvf4` ultra MMA and `.b6p2x16` TMA stores (`sm_103a`), and SM120 block-scaled MMA (`sm_120a`).
- **Family-specific `f` (`sm_100f`, `sm_103f`, `sm_120f`, CUDA 12.9+ / PTX 8.8+)**: forward-compatible within one family (`sm_10x` = `sm_100f`/`sm_103f`; `sm_12x` = `sm_120f`/`sm_121f`); supports `tcgen05` with `.block16`/`.block32` scaling (`sm_100f`), `tcgen05.ld.red` (`sm_103f`), and SM120 block-scaled `mma.sync` (`sm_120f`).

| Requirement | Flag / API | Why it matters |
| --- | --- | --- |
| C++ dialect & constexpr | `-std=c++17 --expt-relaxed-constexpr` | Required by CuTe `Int<N>`, tuple algebra, and atom traits |
| Target ISA (Hopper / Blackwell) | `-arch=sm_90a` / `sm_100a` / `sm_103a` / `sm_120a` (or `f`) | Enables `CUTLASS_ARCH_MMA_SM*` and `CUTE_ARCH_*` macros (`cute/arch/config.hpp`) |
| Source correlation & resources | `-O3 -lineinfo -Xptxas -v` | Maps SASS/NCU/sanitizer lines to C++ and prints reg, SMEM, and spill bytes |
| TMA host descriptor API | `-lcuda` (`#include <cuda.h>`) | Required for `cuTensorMapEncodeTiled` and CuTe `make_tma_copy` |
| Dynamic SMEM > 48 KB | `cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` | Launches > 48 KB fail with `cudaErrorInvalidValue` unless opted in |
| CTA Clusters (SM90/SM100/SM103) | `cudaLaunchKernelEx(&cfg, fn, ...)` + `cudaLaunchAttributeClusterDimension` | Required when `cluster_dims > 1` (TMA multicast, 2-CTA `tcgen05`) |

Probe `nvcc --list-gpu-arch` (which prints `compute_<XY>` without `a`/`f`) so older toolkits fall back cleanly instead of failing with unsupported `gpu-architecture`:

```python
from pathlib import Path
import shutil, subprocess, torch
from torch.utils.cpp_extension import CUDA_HOME

def detect_cuda_arch(nvcc: str | None = None, family: bool = False) -> str:
    cap = torch.cuda.get_device_capability()
    nvcc_bin = nvcc or shutil.which("nvcc") or str(Path(CUDA_HOME or "/usr/local/cuda") / "bin" / "nvcc")
    arches = set(subprocess.check_output([nvcc_bin, "--list-gpu-arch"], text=True).split())
    has_f = "compute_103" in arches  # f-targets and sm_103 both landed in CUDA 12.9 / PTX 8.8
    suf = "f" if (family and has_f) else "a"
    fallbacks = {
        (9, 0):  ("sm_90a", "sm_90"),
        (10, 0): (f"sm_100{suf}", "sm_100a", "sm_100"),
        (10, 3): (f"sm_103{suf}", "sm_100f" if has_f else "sm_100a", "sm_100a"),
        (12, 0): (f"sm_120{suf}", "sm_120a", "sm_89", "sm_80"),
    }
    for cand in fallbacks.get(cap, (f"sm_{cap[0]}{cap[1]}",)):
        base = cand.removeprefix("sm_").rstrip("af")
        if f"compute_{base}" in arches and (not cand.endswith("f") or has_f):
            return cand
    return f"sm_{cap[0]}{cap[1]}"
```

## 3. CuTe C++ Architecture Dispatch Table (`SM90` vs `SM100` vs `SM103` vs `SM120`)

| Target (GPU) | MMA Atoms & Accumulator Residence | TMA & Matrix Copy Atoms | Sync & Hardware Constraints |
| --- | --- | --- | --- |
| **SM90** (`sm_90a`, Hopper H100/H200) | `cute/arch/mma_sm90_gmma.hpp`: `SM90::GMMA::MMA_64x*x*_SS` / `_RS` (`wgmma.mma_async`, 128-thread warpgroup); **RF accumulators** (`CRegisters`) | `copy_sm90_tma.hpp`: `SM90_TMA_LOAD`, `SM90_TMA_LOAD_MULTICAST`, `SM90_TMA_STORE`; `copy_sm75.hpp`: `SM75_U32x*_LDSM_N`, `U16x*_LDSM_T`; `copy_sm90.hpp`: `SM90_U32x*_STSM_N`, `U16x*_STSM_T` | `warpgroup_arrive()` / `warpgroup_commit_batch()` / `warpgroup_wait<N>()`; cluster multicast (`ctaMask`); `setmaxnreg` reg reallocation |
| **SM100** (`sm_100a`/`sm_100f`, B100/B200) | `cute/arch/mma_sm100_umma.hpp` & `atom/mma_traits_sm100.hpp`: `SM100_MMA_F16BF16_{SS,TS}`, `SM100_MMA_TF32_SS`, `SM100_MMA_MXF8F6F4_SS`, `SM100_MMA_MXF4_SS`, plus `*_2x1SM_*` (`tcgen05.mma.cta_group::{1,2}`); **TMEM accumulators** (128x512x32b/CTA) | `copy_sm100_tma.hpp`: `SM100_TMA_2SM_LOAD`, `SM100_TMA_2SM_LOAD_MULTICAST`, `SM100_TMA_LOAD_2D_GATHER4`, `SM100_TMA_STORE_2D_SCATTER4`; `copy_sm100.hpp`: `SM100_TMEM_LOAD_{16dp128b,16dp256b,32dp32b}*`, `SM100_TMEM_STORE_*`, `SM100_UTCCP_*`, `SM100_U8x*_LDSM_T`, `SM100_SU{4,6}_DU8x16_*_LDSM_N`, `SM100_U8x*_STSM_T` | Single-lane `tcgen05.mma` issue; mandatory TMEM alloc/dealloc (`tmem_allocator_sm100.hpp`); `2SM` routes peer TMA tx bytes to CTA0 `mbarrier` |
| **SM103** (`sm_103a`/`sm_103f`, B300/GB300) | All SM100 UMMA atoms plus `SM103::SM103_MXF4_ULTRA_SS_VS` & `SM103_MXF4_ULTRA_2x1SM_SS_VS` in `cute/arch/mma_sm100_umma.hpp` (`K=96` dense `mxf4nvf4.block_scale.{block16,block32}`, `sm_103a`); **TMEM accumulators** | Same SM100 TMA, TMEM load/store, `UTCCP`, and `LDSM`/`STSM` atoms; adds `.b6p2x16` TMA store (`sm_103a`) and `tcgen05.ld.red` (`sm_103f`) | Same SM100 `tcgen05`/TMEM rules; supports byte-addressed SMEM descriptor strides (`sm_103a`) |
| **SM120** (`sm_120a`/`sm_120f`, GeForce / RTX PRO) | `cute/arch/mma_sm120.hpp` & `atom/mma_traits_sm120.hpp`: warp-level `SM120_16x8x32_TN` (`kind::f8f6f4`), `SM120::BLOCKSCALED::SM120_16x8x32_TN_VS` (`kind::mxf8f6f4`), `SM120_16x8x64_TN_VS` (`kind::mxf4nvf4`, 2X `ue8m0` / 4X `ue4m3`), plus `mma_sm80.hpp` for FP16/BF16/TF32; **RF accumulators, NO TMEM** | CTA-scoped `SM90_TMA_LOAD`/`STORE` (`copy_sm90_tma.hpp`); `SM75_*_LDSM`, `SM90_*_STSM`, plus `SM100_U8x*` / `SM100_SU{4,6}_DU8x16_*` `ldmatrix`/`stmatrix` (`copy_sm100.hpp`, enabled by `CUTE_ARCH_LDSM_SM100A_ENABLED`) | No `tcgen05`, no TMEM, no `cta_group::2` TMA; on `sm_120a`, `.shared::cluster.global` TMA rejects sub-byte FP4/FP6 and `.swizzle_atomicity` ([9.7.10.28](ptx-docs/9-instruction-set/9.7.10.28-data-movement-and-conversion-instructions-asynchronous-copy.md)) |

### Kernel invariants: layouts, leader election, `mbarrier` bytes, and TMEM lifetime

- **HIR layout correspondence**: row-major `(M, K)` is `make_layout(make_shape(M, K), make_stride(K, Int<1>{}))`; col-major is `make_stride(Int<1>{}, M)`; swizzled SMEM is `composition(Swizzle<B, M, S>{}, layout)`.
- **Single-lane issue (`cute::elect_one_sync()`)**: defined in `cute/arch/cluster_sm90.hpp`; guard TMA loads (`cute::copy(tma.with(mbar), ...)`), `mbarrier.arrive.expect_tx`, and cluster barrier arrivals with `if (cute::elect_one_sync())`. CuTe's `SM100_MMA_*::fma` and `SM103_MXF4_ULTRA_*::fma` wrap `tcgen05.mma` inside `elect_one_sync()`, while control flow around warp-synchronous instructions must remain warp-uniform.
- **`mbarrier` transaction bytes & parity**: compute expected bytes as `(numel * cute::sizeof_bits_v<T>) / 8` (`cute/numeric/numeric_types.hpp`), never `numel * sizeof(T)` (sub-byte `float_e2m1_t` / `float_e2m3_t` / `float_e3m2_t` would over-count and hang `mbarrier.try_wait`). For padded TMA sub-byte descriptors (`CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B`, `16U6_ALIGN16B`), match the padded 16B-per-16-elements transfer size (vs 8B for packed `16U4_ALIGN8B`). Track `phase ^= 1` each time `stage = iter % Stages` wraps to `0`.
- **Mandatory TMEM deallocation (`SM100` / `SM103`)**: allocate power-of-2 column counts (`32..512`) from one fully active warp via `cute::TMEM::Allocator1Sm` or `Allocator2Sm` (`cute/arch/tmem_allocator_sm100.hpp`), optionally call `release_allocation_lock()` (`tcgen05.relinquish_alloc_permit`), and always call `free(tmem_ptr, cols)` (`tcgen05.dealloc`, barrier-synced across peer CTAs for `cta_group::2`) before kernel exit ([9.7.18.7](ptx-docs/9-instruction-set/9.7.18.7-tensor-memory-allocation-and-management-instructions.md)).

## 4. PyTorch `load_inline`, `tvm_ffi.cpp.build`, and Varlen Rule

Compile once with Ninja (`load_inline`) so the same binary serves PyTorch autograd and TileFoundry `@runtime.module`:

```python
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cute/tensor.hpp>
using namespace cute;

template <int THREADS>
__global__ void copy_scale_kernel(const bf16_t* __restrict__ x, bf16_t* __restrict__ y,
                                  float scale, int n) {
    Tensor gX = make_tensor(make_gmem_ptr(x), make_shape(n));
    Tensor gY = make_tensor(make_gmem_ptr(y), make_shape(n));
    for (int i = blockIdx.x * THREADS + threadIdx.x; i < n; i += gridDim.x * THREADS)
        gY(i) = bf16_t(float(gX(i)) * scale);
}

void launch_copy_scale(torch::Tensor x, torch::Tensor y, double scale) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda() && x.is_contiguous() && y.is_contiguous());
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && y.scalar_type() == torch::kBFloat16);
    int n = static_cast<int>(x.numel());
    constexpr int kThreads = 256;
    int blocks = std::min((n + kThreads - 1) / kThreads, 1024);
    auto stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    copy_scale_kernel<kThreads><<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const cute::bf16_t*>(x.data_ptr()),
        reinterpret_cast<cute::bf16_t*>(y.data_ptr()), static_cast<float>(scale), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

def build_ext(arch: str | None = None):
    arch = arch or detect_cuda_arch()
    return load_inline(
        name=f"cute_copy_scale_{arch}",
        cpp_sources=["void launch_copy_scale(torch::Tensor x, torch::Tensor y, double scale);"],
        cuda_sources=[cuda_src],
        functions=["launch_copy_scale"],
        extra_include_paths=pinned_cutlass_includes(),
        extra_cuda_cflags=["-std=c++17", "--expt-relaxed-constexpr", "-O3", "-lineinfo",
                           "-Xptxas=-v", f"-arch={arch}"],
        extra_ldflags=["-lcuda"],
        verbose=False,
    )
```

- **Lightweight FFI builds (`tvm_ffi.cpp.build`)**: when PyTorch C++ extension headers (`torch/extension.h`) dominate rebuild time, compile standalone DLPack/C-ABI CUDA sources via `tvm_ffi.cpp.build(name=..., cuda_files=..., extra_include_paths=pinned_cutlass_includes(), extra_cuda_cflags=[...], extra_ldflags=["-lcuda"])` and load the returned `.so` with `tvm_ffi.load_module(...)`.
- **Dynamic / Packed Varlen (`cu_seqlens`) Zero-Recompilation Rule**: pass `const int32_t* cu_seqlens` (length `num_seqs + 1`), `int num_seqs`, and runtime grid dimensions (packed tile count or persistent SM grid) as kernel parameters; never template-specialize batch size, sequence counts, or `max_seqlen`. Keep only tile shapes (`BM`, `BN`, `BK`) and dtypes as compile-time template arguments so one binary serves arbitrary ragged batches without JIT recompilation.
- **Seeded escalation from TileLang**: when a [TileLang](../../tilelang/writing-tilelang-kernels/SKILL.md) draft approaches peak efficiency but hits a frontend constraint, dump `kernel.get_kernel_source()`, inspect its CuTe/PTX calls and `ptxas` register count, and port the hot loop into `load_inline` or `tvm_ffi.cpp.build` while preserving the same `tilefoundry check` twin and benchmark harness.
