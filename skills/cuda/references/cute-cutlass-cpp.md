# Pinned CuTe / CUTLASS C++ Multi-Arch Build, Dispatch, and PyTorch Glue

Resolve a pinned stable `NVIDIA/cutlass` header checkout on demand (`CUTLASS_ROOT` or `ensure_cutlass_includes()`, defaulting to `v4.9.0`) for deterministic, zero-wheel-dependency CuTe / CUTLASS C++ kernels bound into PyTorch (`torch.autograd.Function`), `tvm_ffi`, or TileFoundry (`@runtime.module`).

## 1. Locate or fetch stable CUTLASS headers on demand

TileFoundry HIR modeling and TileLang kernels do not require a standalone CUTLASS C++ checkout. When compiling native CuTe / CUTLASS C++, honor `CUTLASS_ROOT` if already provided by the user or workspace; otherwise shallow-clone a pinned stable `NVIDIA/cutlass` release tag (`v4.9.0`, or `CUTLASS_TAG`) into `${XDG_CACHE_HOME:-~/.cache}/tilelang-cuda-skills/cutlass-<tag>` once:

```python
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

DEFAULT_CUTLASS_TAG = "v4.9.0"

def ensure_cutlass_includes(tag: str | None = None) -> list[str]:
    env_root = os.environ.get("CUTLASS_ROOT")
    if env_root:
        cutlass = Path(env_root).expanduser().resolve()
        if not (cutlass / "include" / "cute" / "tensor.hpp").is_file():
            raise FileNotFoundError(f"CUTLASS_ROOT={cutlass} is missing include/cute/tensor.hpp")
        return [str(cutlass / "include"), str(cutlass / "tools" / "util" / "include")]

    resolved_tag = tag or os.environ.get("CUTLASS_TAG") or DEFAULT_CUTLASS_TAG
    cache_base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tilelang-cuda-skills"
    cutlass = cache_base / f"cutlass-{resolved_tag}"
    marker = cutlass / "include" / "cute" / "tensor.hpp"
    if not marker.is_file():
        cache_base.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f".cutlass-{resolved_tag}-", dir=cache_base))
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", "--branch", resolved_tag,
                 "https://github.com/NVIDIA/cutlass.git", str(tmp / "repo")],
                check=True,
            )
            if not marker.is_file():
                if cutlass.exists():
                    shutil.rmtree(cutlass, ignore_errors=True)
                try:
                    os.replace(tmp / "repo", cutlass)
                except OSError:
                    if not marker.is_file():
                        raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return [str(cutlass / "include"), str(cutlass / "tools" / "util" / "include")]
```

Do not point `CUTLASS_ROOT` at `tilelang/3rdparty/cutlass` (`v4.1.0`) for Blackwell `sm_103a` or `sm_120a` kernels, because `v4.1.0` predates `SM103::SM103_MXF4_ULTRA_*` and `SM120` block-scaled builders. Inspect `<cutlass>/include/cute/` (`tensor.hpp`, `arch/config.hpp`, `arch/mma_sm*.hpp`, `arch/copy_sm*.hpp`, `atom/mma_traits_sm*.hpp`) before adapting snippets so template parameters match the active headers.

## 2. Multi-arch compiler flags and target selection

PTX ISA `.target` rules ([11.1.2-ptx-module-directives-.target.md](ptx-docs/11-directives/11.1.2-ptx-module-directives-.target.md)) distinguish three suffixes:
- **Plain (`sm_90`, `sm_100`, `sm_103`, `sm_120`)**: baseline onion-layer ISA (cross-generation forward compatibility applies to embedded baseline **PTX**; standalone `nvcc -arch=sm_100` embeds both `sm_100` SASS and `compute_100` PTX, whereas `-gencode arch=compute_100,code=sm_100` without `+PTX` embeds SASS only); caps PTX static `.shared` at 48 KiB and omits `wgmma`, `tcgen05`/TMEM, SM120 block-scaled `mma.sync`, and `setmaxnreg`.
- **Arch-specific `a` (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`)**: unlocks all features on that exact SM (non-portable to other SMs), raises PTX static `.shared` caps to 228 KiB (`sm_90a`/`100a`/`103a`) or 100 KiB (`sm_120a`), and enables chip-locked instructions (`wgmma` on `sm_90a`; `tcgen05` `.kind::i8` `SM100_MMA_S8_*` and `.scale_vec::*` scale qualifiers on `sm_100a`; `K=96` FP4 ultra MMA, 96B TMA swizzle, and relaxed `.b6p2x16` TMA stores on `sm_103a`; sparse FP4 `tcgen05.mma.sp` on `sm_100a`/`103a`; sparse FP4 `mma.sp` on `sm_120a`).
- **Family-specific `f` (`sm_100f`, `sm_103f`, `sm_120f`, CUDA 12.9+ / PTX 8.8+)**: forward-compatible within one family (`sm_10x` = `sm_100f`/`sm_103f`/`sm_107f`; `sm_12x` = `sm_120f`/`sm_121f`) with a 48 KiB PTX static `.shared` cap; supports `tcgen05` including dense `.kind::mxf4`/`.kind::mxf8f6f4` (`.block32`), dense `.kind::mxf4nvf4` (`.block16`/`.block32`), and A-matrix `.collector::a::*` (`sm_100f+`), `tcgen05.ld.red` (`sm_103f+`), and dense/non-FP4-sparse SM120 block-scaled `mma.sync` (`sm_120f+`).

| Requirement | Flag / API | Why it matters |
| --- | --- | --- |
| C++ dialect & constexpr | `-std=c++17` (standalone `nvcc`) + `--expt-relaxed-constexpr` | Required by CuTe `Int<N>`, tuple algebra, and atom traits (omit `-std=` inside `load_inline` so PyTorch's C++17/20 ATen dialect is preserved) |
| Target ISA (Hopper / Blackwell) | `-arch=sm_90a` / `sm_100a` / `sm_103a` / `sm_120a` (or `f`) | Enables `CUTLASS_ARCH_MMA_SM*` and `CUTE_ARCH_*` macros (`cute/arch/config.hpp`) |
| Source correlation & resources | `-O3 -lineinfo -Xptxas -v` | Maps SASS/NCU/sanitizer lines to C++ and prints reg, SMEM, and spill bytes |
| TMA host descriptor API | `-lcuda` (`#include <cuda.h>`) | Required for `cuTensorMapEncodeTiled` and CuTe `make_tma_copy` |
| Per-block SMEM > 48 KiB | `cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes)` | Required whenever `funcAttrs.sharedSizeBytes + dyn_bytes > 48 KiB`; CUDA reserves 1 KiB system SMEM/block, leaving up to 227 KiB (`CC 9.0/10.0/10.3`) or 99 KiB (`CC 12.0`) total (`cudaDevAttrMaxSharedMemoryPerBlockOptin`); query budget via `cudaOccupancyAvailableDynamicSMemPerBlock` |
| CTA Clusters (`SM90`/`SM100`/`SM103`) | `__cluster_dims__(X,Y,Z)` with `<<<>>>`, or `cudaLaunchKernelEx` + `cudaLaunchAttributeClusterDimension` | `gridDim` must be divisible by `clusterDim`; CUTLASS `2x1SM` UMMA builders (`sm100_common.inl`) require even `ClusterShape_M` (`size<0>(ClusterShapeMNK) % 2 == 0`, so `1x2x1` fails static assertion!) |

Probe the exact `-arch=` flag against the same `nvcc` binary that `torch.utils.cpp_extension` invokes (`PYTORCH_NVCC` -> `CUDA_HOME/bin/nvcc` -> `PATH`). Never fall back from SM103 to `sm_100a` (an `sm_100a` binary cannot execute on SM103; `sm_100f` can) or from an accelerated SM120 kernel to `sm_89`:

```python
import os, shutil, subprocess, torch
from pathlib import Path
from torch.utils.cpp_extension import CUDA_HOME

def _nvcc_supports_arch(nvcc_bin: str, arch_flag: str) -> bool:
    res = subprocess.run(
        [nvcc_bin, f"-arch={arch_flag}", "-E", "-x", "cu", os.devnull],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    return res.returncode == 0

def detect_cuda_arch(
    nvcc: str | None = None, *, family: bool = False, allow_baseline_ptx: bool = False
) -> str:
    cap = torch.cuda.get_device_capability()
    nvcc_bin = (
        nvcc
        or os.environ.get("PYTORCH_NVCC")
        or (str(Path(CUDA_HOME) / "bin" / "nvcc") if CUDA_HOME else None)
        or shutil.which("nvcc")
        or "/usr/local/cuda/bin/nvcc"
    )
    candidates: dict[tuple[int, int], tuple[str, ...]] = {
        (9, 0):  ("sm_90a",),
        (10, 0): ("sm_100f", "sm_100a") if family else ("sm_100a", "sm_100f"),
        (10, 3): ("sm_103f", "sm_100f", "sm_103a") if family else ("sm_103a", "sm_103f", "sm_100f"),
        (12, 0): ("sm_120f", "sm_120a") if family else ("sm_120a", "sm_120f"),
    }
    baseline_ptx: dict[tuple[int, int], tuple[str, ...]] = {
        (9, 0):  ("compute_90",),
        (10, 0): ("compute_100",),
        (10, 3): ("compute_103", "compute_100"),
        (12, 0): ("compute_120", "compute_89"),
    }
    default_cands = (f"sm_{cap[0]}{cap[1]}a", f"sm_{cap[0]}{cap[1]}")
    probe_list = list(candidates.get(cap, default_cands))
    if allow_baseline_ptx:
        probe_list.extend(baseline_ptx.get(cap, (f"compute_{cap[0]}{cap[1]}",)))
    for cand in probe_list:
        if _nvcc_supports_arch(nvcc_bin, cand):
            return cand
    raise RuntimeError(
        f"{nvcc_bin} does not support any valid target for CC {cap[0]}.{cap[1]} "
        f"(probed: {', '.join(probe_list)})"
    )
```

## 3. CuTe C++ Architecture Dispatch Table (`SM90` vs `SM100` vs `SM103` vs `SM120`)

| Target (GPU) | MMA Atoms & Accumulator Residence | TMA & Matrix Copy Atoms | Sync & Hardware Constraints |
| --- | --- | --- | --- |
| **SM90** (`sm_90a`, Hopper H100/H200) | `cute/arch/mma_sm90_gmma.hpp`: `SM90::GMMA::MMA_64x*x*_SS` / `_RS` (`wgmma.mma_async`, 128-thread warpgroup); **RF accumulators** (`CRegisters`) | `copy_sm90_tma.hpp`: `SM90_TMA_LOAD`, `SM90_TMA_LOAD_MULTICAST`, `SM90_TMA_STORE`; `copy_sm75.hpp`: `SM75_U32x*_LDSM_N`, `U16x*_LDSM_T`; `copy_sm90.hpp`: `SM90_U32x*_STSM_N`, `U16x*_STSM_T` | `warpgroup_arrive()` / `warpgroup_commit_batch()` / `warpgroup_wait<N>()`; cluster multicast (`ctaMask`); `setmaxnreg` reg reallocation |
| **SM100** (`sm_100a`/`sm_100f`, B100/B200) | `cute/arch/mma_sm100_umma.hpp` & `atom/mma_traits_sm100.hpp`: `SM100_MMA_F16BF16_{SS,TS}`, `SM100_MMA_TF32_SS`, `SM100_MMA_MXF8F6F4_SS`, `SM100_MMA_MXF4_SS`, `SM100_MMA_S8_*` (`sm_100a`-only `.kind::i8`), plus `*_2x1SM_*` (`tcgen05.mma.cta_group::{1,2}`); **TMEM accumulators** (128x512x32b/CTA) | `copy_sm100_tma.hpp`: `SM100_TMA_2SM_LOAD`, `SM100_TMA_2SM_LOAD_MULTICAST`, `SM100_TMA_LOAD_2D_GATHER4`, `SM100_TMA_STORE_2D_SCATTER4`; `copy_sm100.hpp`: `SM100_TMEM_LOAD_{16dp128b,16dp256b,32dp32b}*`, `SM100_TMEM_STORE_*`, `SM100_UTCCP_*`, `SM100_U8x*_LDSM_T`, `SM100_SU{4,6}_DU8x16_*_LDSM_N`, `SM100_U8x*_STSM_T` | Single-lane `tcgen05.mma` issue; mandatory TMEM alloc/dealloc (`tmem_allocator_sm100.hpp`); PTX allows `.cta_group::2` TMA `mbar` in either peer CTA, while CuTe `SM100_TMA_2SM_LOAD` targets the pair's even rank (`%cluster_ctarank & ~1`, e.g. `0, 2, 4, ...`) |
| **SM103** (`sm_103a`/`sm_103f`, B300/GB300) | All `sm_100f` UMMA atoms (incl. dense `SM100_MMA_MXF4_*` / `MXF8F6F4_*`; **excludes** `sm_100a`-only `SM100_MMA_S8_*` `.kind::i8`), plus `SM103::SM103_MXF4_ULTRA_SS_VS` & `SM103_MXF4_ULTRA_2x1SM_SS_VS` in `cute/arch/mma_sm100_umma.hpp` (`K=96` dense `mxf4nvf4.block_scale.{block16,block32}`, `sm_103a`); **TMEM accumulators** | Same SM100 TMA, TMEM load/store, `UTCCP`, and `LDSM`/`STSM` atoms; adds `tcgen05.ld.red` (`sm_103f+`), relaxed `.b6p2x16` TMA store (`sm_103a`), and separate 96B TMA swizzle (`sm_103a`, excludes `.b4x16_p64`/`.b6x16_p32`/`.b6p2x16`) | Same SM100 `tcgen05`/TMEM & even-`ClusterShape_M` `2x1SM` rules; supports byte-addressed SMEM descriptor strides (`sm_103a`) |
| **SM120** (`sm_120a`/`sm_120f`, GeForce / RTX PRO) | `cute/arch/mma_sm120.hpp` & `atom/mma_traits_sm120.hpp` (warp-level RF-to-RF):<br>• `SM120_16x8x32_TN`: unscaled `.kind::f8f6f4`<br>• `SM120::BLOCKSCALED::SM120_16x8x32_TN_VS`: `.kind::mxf8f6f4.block_scale` (`ue8m0` `1X`)<br>• Dense `.kind::mxf4.block_scale`: `m16n8k64` (`ue8m0` `2X` only)<br>• `SM120_16x8x64_TN_VS`: `.kind::mxf4nvf4.block_scale` (`ue8m0` `2X` [`VS=32`] or `4X` [`VS=16`], or `ue4m3` `4X` [`VS=16`])<br>• Sparse `mma.sp` FP4 (`sm_120a` only), plus `mma_sm80.hpp` FP16/BF16/TF32; **RF accumulators, NO TMEM** | CTA-scoped `SM90_TMA_LOAD`/`STORE` (`copy_sm90_tma.hpp`); `SM75_*_LDSM`, `SM90_*_STSM`, plus `SM100_U8x*` / `SM100_SU{4,6}_DU8x16_*` `ldmatrix`/`stmatrix` (`copy_sm100.hpp`, enabled by `CUTE_ARCH_LDSM_SM100A_ENABLED`) | No `tcgen05`, no TMEM, no `.cta_group`; CUTLASS SM120 block-scaled builder enforces `ClusterShape = 1x1x1`; PTX permits CLC (`sm_120+`, `.multicast::cluster::all` on `sm_120f`/`a`), warns against TMA `.multicast::cluster`, and on `sm_120a` forbids sub-byte types and `.swizzle_atomicity` on `.shared::cluster.global` ([9.7.10.28](ptx-docs/9-instruction-set/9.7.10.28-data-movement-and-conversion-instructions-asynchronous-copy.md)) |

### Kernel invariants: layouts, leader election, cluster barriers, `mbarrier` bytes, and TMEM lifetime

- **HIR layout correspondence**: row-major `(M, K)` is `make_layout(make_shape(M, K), make_stride(K, Int<1>{}))`; col-major is `make_stride(Int<1>{}, M)`; swizzled SMEM is `composition(Swizzle<B, M, S>{}, layout)`.
- **Single-lane issue (`cute::elect_one_sync()`) vs cluster-wide barriers (`cute::cluster_sync()`)**:
  - Elect **one lane inside the designated producer warp** (`if (warp_idx == kProducerWarp && cute::elect_one_sync())`) for single-issuer TMA copies (`cute::copy(tma.with(mbar), ...)`), `mbarrier.init`, and `mbarrier.arrive.expect_tx`. CuTe's `SM100_MMA_*::fma` and `SM103_MXF4_ULTRA_*::fma` wrap `tcgen05.mma` inside `elect_one_sync()`, while control flow around warp-synchronous instructions must remain warp-uniform.
  - **Never** gate `cute::cluster_arrive()` or `cute::cluster_wait()` (`cute::cluster_sync()` in `cute/arch/cluster_sm90.hpp`) behind `if (cute::elect_one_sync())`! `cluster_arrive()` emits `barrier.cluster.arrive.aligned` (requiring converged warp participation) and `cluster_wait()` waits for **every non-exited thread in the cluster** ([9.7.15.3](ptx-docs/9-instruction-set/9.7.15.3-parallel-synchronization-and-communication-instructions-barrier.cluster.md)). Have all participating threads execute the cluster barrier, and at teardown explicitly wait for all outstanding async operations (TMA, DSMEM, `.cta_group::2` `tcgen05`, CLC) **before** `cluster_sync()`, since `barrier.cluster` does not implicitly drain async operations.
- **`mbarrier` transaction bytes & parity (including unpacked FP4 / FP6)**: always compute expected transaction bytes from the **logical element bit width** via `cutlass::bits_to_bytes(numel * cute::sizeof_bits_v<Element>)` (`(numel * cute::sizeof_bits_v<Element>) / 8`), never `numel * sizeof(SmemAllocType)`. Even when using unpacking TMA descriptors (`CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B`, `16U6_ALIGN16B`) that allocate byte-wide unpacked SMEM (`128 B` for `128` elements), TMA `complete_tx::bytes` credits the **logical payload bytes** (`64 B` for 128 FP4 elements, `96 B` for 128 FP6 elements; see `TmaTransactionBytes` in `cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp`). Counting 128 B leaves `txCount > 0` and hangs the first tile forever. Include scale-factor (`SFA`/`SFB`) transfers and any peer-CTA transfers credited to the same `.cta_group::2` barrier (placed on even rank `ctarank & ~1` by CuTe's `SM100_TMA_2SM_LOAD`, or in either peer CTA in custom PTX), and flip `phase ^= 1` each time `stage = iter % Stages` wraps to `0`.
- **Mandatory TMEM deallocation (`SM100` / `SM103`)**: allocate power-of-2 column counts (`32..512`) from a single fully active warp via `cute::TMEM::Allocator1Sm` or `Allocator2Sm` (`cute/arch/tmem_allocator_sm100.hpp`). For `Allocator2Sm`, both peer CTAs must issue `allocate` and `free` from warps with the **same logical warp ID** and pass corresponding SMEM `dst_ptr` addresses, synchronize peers before `free(tmem_ptr, cols)` (`tcgen05.dealloc.cta_group::2`), optionally call `release_allocation_lock()` (`tcgen05.relinquish_alloc_permit`), and always free all allocated TMEM before CTA exit ([9.7.18.7](ptx-docs/9-instruction-set/9.7.18.7-tensor-memory-allocation-and-management-instructions.md)).

## 4. PyTorch `load_inline`, `tvm_ffi.cpp.build`, and Varlen Rule

Compile once with Ninja (`load_inline`) using `cute::bfloat16_t` (the public BF16 type in `cute/numeric/numeric_types.hpp`), PyTorch's native C++ dialect (do not force `-std=c++17`, which can clash with C++20 ATen headers), checked shapes/devices, `CUDAGuard`, empty-tensor early return, and 64-bit index arithmetic:

```python
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <algorithm>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cute/tensor.hpp>

template <int THREADS>
__global__ void copy_scale_kernel(const cute::bfloat16_t* __restrict__ x,
                                  cute::bfloat16_t* __restrict__ y,
                                  float scale, int64_t n) {
    using namespace cute;
    Tensor gX = make_tensor(make_gmem_ptr(x), make_shape(n));
    Tensor gY = make_tensor(make_gmem_ptr(y), make_shape(n));
    int64_t start = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * THREADS;
    for (int64_t i = start; i < n; i += stride) {
        gY(i) = cute::bfloat16_t(static_cast<float>(gX(i)) * scale);
    }
}

void launch_copy_scale(torch::Tensor x, torch::Tensor y, double scale) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "x and y must be CUDA tensors");
    TORCH_CHECK(x.device() == y.device(), "x and y must be on the same CUDA device");
    TORCH_CHECK(x.sizes() == y.sizes(), "x and y must have identical shapes");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "x and y must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && y.scalar_type() == torch::kBFloat16,
                "x and y must be BFloat16");
    const int64_t n = x.numel();
    if (n == 0) return;
    c10::cuda::CUDAGuard device_guard(x.device());
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>(std::min<int64_t>((n + kThreads - 1) / kThreads, 4096));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    copy_scale_kernel<kThreads><<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const cute::bfloat16_t*>(x.data_ptr()),
        reinterpret_cast<cute::bfloat16_t*>(y.data_ptr()),
        static_cast<float>(scale), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

def _arch_to_dotted(arch: str) -> str:
    # e.g. "sm_103a" -> "10.3a", "sm_90a" -> "9.0a", "sm_103f" -> "10.3f"
    body = arch.removeprefix("sm_").removeprefix("compute_")
    suf = body[-1] if body[-1] in ("a", "f") else ""
    digits = body[:-1] if suf else body
    return f"{digits[:-1]}.{digits[-1]}{suf}"

def build_ext(arch: str | None = None, build_dir: str | None = None):
    # allow_baseline_ptx=True is safe ONLY for baseline kernels without wgmma/tcgen05/SM120 block-scaled MMA.
    arch = arch or detect_cuda_arch(allow_baseline_ptx=False)
    dotted = _arch_to_dotted(arch)
    torch_ver = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    if dotted.endswith("f") and torch_ver < (2, 9):
        raise RuntimeError(
            f"load_inline on PyTorch {torch.__version__} (< 2.9) cannot suppress baseline gencode "
            f"for family target {arch!r}; pass an 'a' target (detect_cuda_arch(family=False)), "
            f"upgrade to PyTorch >= 2.9, or build with tvm_ffi.cpp.build"
        )
    prev_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    try:
        # PyTorch < 2.9 (including 2.8.0) calls _get_cuda_arch_flags() without extra_cuda_cflags
        # inside load_inline and prepends a baseline -gencode unless TORCH_CUDA_ARCH_LIST is set.
        # PyTorch 2.9+ suppresses auto-gencode when -arch= is present in extra_cuda_cflags.
        if not dotted.endswith("f"):
            os.environ["TORCH_CUDA_ARCH_LIST"] = dotted
        return load_inline(
            name=f"cute_copy_scale_{arch}",
            cpp_sources=["void launch_copy_scale(torch::Tensor x, torch::Tensor y, double scale);"],
            cuda_sources=[cuda_src],
            functions=["launch_copy_scale"],
            build_directory=build_dir,
            extra_include_paths=ensure_cutlass_includes(),
            extra_cuda_cflags=["--expt-relaxed-constexpr", "-O3", "-lineinfo",
                               "-Xptxas=-v", f"-arch={arch}"],
            extra_ldflags=["-lcuda"],
            verbose=False,
        )
    finally:
        if prev_arch_list is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch_list
```

- **Preventing unwanted baseline `-gencode` passes (`load_inline` & `tvm_ffi.cpp.build`)**:
  - Without configuring the builder's architecture list, `tvm_ffi.cpp.build` (and `load_inline` in PyTorch `< 2.9`, including `2.8.0`) auto-prepends a baseline `-gencode=arch=compute_XX,code=sm_XX` flag before `extra_cuda_cflags`, causing `nvcc` to run an extra baseline pass that rejects unconditional `wgmma`, `tcgen05`, or SM120 block-scaled MMA PTX. (For `f`-targets on PyTorch `< 2.9`, `TORCH_CUDA_ARCH_LIST` rejects `f` suffixes, so compile with an `a`-target, PyTorch `2.9+`, or `tvm_ffi.cpp.build`.)
  - For **`tvm_ffi.cpp.build`**, always set `os.environ["TVM_FFI_CUDA_ARCH_LIST"] = _arch_to_dotted(arch)` (e.g. `"10.3a"` or `"10.3f"`, which emits `-gencode=arch=compute_103a,code=sm_103a`; omit `-std=` and duplicate `-arch=` in `extra_cuda_cflags` because `tvm_ffi` already passes `-std=c++20` and the `-gencode` flag), export a typed entry point via `TVM_FFI_DLL_EXPORT_TYPED_FUNC(copy_scale, copy_scale_ffi)` (`#include <tvm/ffi/function.h>`, `#include <tvm/ffi/container/tensor.h>`), compile with `lib_path = tvm_ffi.cpp.build(name="cute_ffi", cuda_files=["kernel.cu"], build_directory=build_dir, extra_include_paths=ensure_cutlass_includes(), extra_cuda_cflags=["--expt-relaxed-constexpr", "-O3", "-lineinfo"], extra_ldflags=["-lcuda"])`, and invoke `mod = tvm_ffi.load_module(lib_path); mod.copy_scale(x, y, 0.5)`.
  - For accelerated kernels, inspect `<build_directory>/build.ninja` once to confirm `nvcc` flags contain only the intended `sm_XXa` / `sm_XXf` target and no stray baseline `code=sm_XX` pass.
- **Dynamic / Packed Varlen (`cu_seqlens`) Zero-Recompilation Rule**: pass `const int32_t* cu_seqlens` (length `num_seqs + 1`), `int num_seqs`, and runtime grid dimensions (packed tile count or persistent SM grid) as kernel parameters; never template-specialize batch size, sequence counts, or `max_seqlen`. Keep only tile shapes (`BM`, `BN`, `BK`) and dtypes as compile-time template arguments so one binary serves arbitrary ragged batches without JIT recompilation.
- **Seeded escalation from TileLang**: when a [TileLang](../../writing-tilelang-kernels/SKILL.md) draft approaches peak efficiency but hits a frontend constraint, dump `kernel.get_kernel_source()`, inspect its CuTe/PTX calls and `ptxas` register count, and port the hot loop into `load_inline` or `tvm_ffi.cpp.build` while preserving the same `tilefoundry check` twin and benchmark harness.
