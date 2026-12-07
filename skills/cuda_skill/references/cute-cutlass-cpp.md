# Pinned CuTe / CUTLASS C++ Build, Launch, and PyTorch Glue

Use the suite's vendored CUTLASS headers (`<suite>/external/TileFoundry/third_party/cutlass/include`) to write deterministic, zero-wheel-dependency CuTe / CUTLASS C++ kernels and bind them into PyTorch (`torch.autograd.Function`) or TileFoundry (`@runtime.module`).

## 1. Locate the pinned CUTLASS headers

`scripts/install-skills.sh` recursively checks out `external/TileFoundry/third_party/cutlass` and verifies `include/cute/tensor.hpp`. Resolve the path from `TILEFOUNDRY_CUTLASS_INCLUDE` or relative to the installed `tilefoundry` package:

```python
from pathlib import Path
import tilefoundry

def pinned_cutlass_includes() -> list[str]:
    # src/tilefoundry/__init__.py -> external/TileFoundry
    tf_root = Path(tilefoundry.__file__).resolve().parents[2]
    cutlass = tf_root / "third_party" / "cutlass"
    assert (cutlass / "include" / "cute" / "tensor.hpp").is_file(), f"Missing CUTLASS at {cutlass}"
    return [str(cutlass / "include"), str(cutlass / "tools" / "util" / "include")]
```

Inspect the actual headers under `third_party/cutlass/include/cute/` (`tensor.hpp`, `layout.hpp`, `atom/mma_atom.hpp`, `atom/copy_atom.hpp`, `arch/`) when adapting snippets from `KernelWiki`, so helper signatures match the pinned revision.

## 2. Compiler flags and hardware requirements

| Requirement | Flag / API | Why it matters |
| --- | --- | --- |
| C++ dialect & constexpr | `-std=c++17 --expt-relaxed-constexpr` | Required by CuTe `Int<N>`, tuple algebra, and atom traits |
| Hopper accelerated ISA | `-arch=sm_90a` | Required for `wgmma.mma_async`, TMA multicast, and cluster barriers (`sm_90` without `a` rejects them) |
| Blackwell accelerated ISA | `-arch=sm_100a` | Required for `tcgen05.mma`, TMEM (`tcgen05.alloc`/`ld`/`st`), 2-CTA MMA, and CLC (`sm_100` without `a` rejects them) |
| Source correlation & resources | `-O3 -lineinfo -Xptxas -v` | Maps SASS/NCU/sanitizer lines to C++ source and prints per-kernel register, SMEM, and spill byte counts |
| TMA host descriptor creation | `-lcuda` (`#include <cuda.h>`) | Needed when encoding `CUtensorMap` via `cuTensorMapEncodeTiled` or CuTe's `make_tma_copy` |
| Dynamic SMEM > 48 KB | `cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` | Launches > 48 KB fail with `cudaErrorInvalidValue` unless opted in per kernel |
| CTA Clusters (SM90/SM100) | `cudaLaunchKernelEx(&cfg, fn, args...)` with `cudaLaunchAttributeClusterDimension` | Required for `cluster_dims > 1` (TMA multicast, 2-CTA `tcgen05`) |

Check `torch.cuda.get_device_capability()` at build time and select `sm_90a`, `sm_100a`, or `sm_80` accordingly.

## 3. CuTe C++ kernel & launch essentials

- **Layout correspondence with TileFoundry HIR**:
  - Row-major `(M, K)`: `make_layout(make_shape(M, K), make_stride(K, Int<1>{}))`.
  - Column-major `(M, K)`: `make_layout(make_shape(M, K), make_stride(Int<1>{}, M))`.
  - Swizzled SMEM tile: `composition(Swizzle<B, M, S>{}, make_layout(make_shape(Int<BM>{}, Int<BK>{}), make_stride(Int<BK>{}, Int<1>{})))`.
- **Single-lane issue for TMA / barriers / `tcgen05`**:
  - Elect one leader lane per warp with `cute::elect_one_sync()` before issuing TMA loads (`cute::copy(tma_atom.with(mbar), ...)`), `mbarrier` transaction byte counts, or `tcgen05` MMA instructions, while keeping warp-uniform control flow clear of divergent barriers.
- **Persistent parity tracking**:
  - Track `phase ^= 1` per circular pipeline stage (`stage = iter % Stages; if (stage == 0) phase ^= 1;`) when waiting on `mbarrier` parity in multi-stage producer/consumer loops.

## 4. Minimal `load_inline` PyTorch & `@runtime.module` wrapper

Compile with Ninja (`load_inline`) so compilation is cached across runs and directly callable from PyTorch or TileFoundry's `@runtime.module`:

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
__global__ void copy_scale_kernel(const bf16_t* __restrict__ x,
                                  bf16_t* __restrict__ y,
                                  float scale, int n) {
    Tensor gX = make_tensor(make_gmem_ptr(x), make_shape(n));
    Tensor gY = make_tensor(make_gmem_ptr(y), make_shape(n));
    for (int i = blockIdx.x * THREADS + threadIdx.x; i < n; i += gridDim.x * THREADS) {
        gY(i) = bf16_t(float(gX(i)) * scale);
    }
}

void launch_copy_scale(torch::Tensor x, torch::Tensor y, double scale) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "Contiguous tensors required");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && y.scalar_type() == torch::kBFloat16);
    int n = static_cast<int>(x.numel());
    constexpr int kThreads = 256;
    int blocks = std::min((n + kThreads - 1) / kThreads, 1024);
    auto stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    copy_scale_kernel<kThreads><<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const cute::bf16_t*>(x.data_ptr()),
        reinterpret_cast<cute::bf16_t*>(y.data_ptr()),
        static_cast<float>(scale),
        n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

cpp_decl = "void launch_copy_scale(torch::Tensor x, torch::Tensor y, double scale);"

def build_ext(arch: str = "sm_90a"):
    return load_inline(
        name="cute_copy_scale_ext",
        cpp_sources=[cpp_decl],
        cuda_sources=[cuda_src],
        functions=["launch_copy_scale"],
        extra_include_paths=pinned_cutlass_includes(),
        extra_cuda_cflags=[
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-O3",
            "-lineinfo",
            "-Xptxas=-v",
            f"-arch={arch}",
        ],
        extra_ldflags=["-lcuda"],
        verbose=False,
    )
```

### Seeded escalation from TileLang

When a [TileLang](../../tilelang/writing-tilelang-kernels/SKILL.md) draft gets close to the target mechanism but hits a frontend constraint, dump `kernel.get_kernel_source()`, inspect its generated CuTe/PTX calls and `ptxas` register count, and port the hot loop into a clean `load_inline` CuTe C++ module while keeping the exact same `tilefoundry check` twin and benchmark harness.
