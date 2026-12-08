---
name: cuda
description: Draft, compile, debug, and profile native CUDA and pinned CuTe/CUTLASS C++ kernels across Hopper (sm_90a) and Blackwell (sm_100a, sm_103a, sm_120a). Use for nvcc/Ninja/PyTorch/tvm_ffi C++ builds against stable NVIDIA CUTLASS headers, multi-arch launch contracts, compute-sanitizer, Nsight Compute/Systems, and zero-dependency %globaltimer in-kernel Perfetto tracing.
---

# CUDA and Pinned CuTe / CUTLASS C++ Workflow

Use this skill when writing or tuning native CUDA C++ and **CuTe / CUTLASS C++** kernels, including lowering an opaque [TileFoundry](../designing-with-tilefoundry/SKILL.md) `@module` boundary directly against a pinned stable `NVIDIA/cutlass` header release (`ensure_cutlass_includes()` or `CUTLASS_ROOT`), or escalating a bottleneck from [TileLang](../optimizing-tilelang-programs/SKILL.md) (`kernel.get_kernel_source()`) when custom warp specialization, `mbarrier` / `tcgen05` / TMEM / CLC / PDL state machines, ragged TMA descriptors, or inline PTX are required.

## 1. Record the contract, target SM tier, and build cleanly

State the operation's shapes (including dynamic varlen `cu_seqlens` and odd ragged tails), dtypes, strides, alignment, stream, and output-initialization contract before compiling, and match the hardware tier:

| Target family | Accelerated flags (`a` = chip, `f` = family) | Tensor Core & on-chip accumulator model | Key cluster / TMA / SMEM boundary |
| --- | --- | --- | --- |
| **Hopper** (H100/H200) | `-arch=sm_90a` | 4-warp `wgmma.mma_async` (`GMMA`), RF accumulators | Up to 227 KiB/block CUDA opt-in SMEM (228 KiB PTX `sm_90a` static cap); TMA multicast & DSMEM clusters (`setmaxnreg`) |
| **Blackwell Datacenter** (B100/B200) | `-arch=sm_100a` / `sm_100f` | `tcgen05.mma` (`UMMA`), **TMEM** accumulators (128x512x32b/CTA) | Up to 227 KiB/block CUDA opt-in SMEM (228 KiB `sm_100a` static cap; 48 KiB static on `f`/base); 1-CTA (`cta_group::1`) & 2-CTA (`cta_group::2`, even `clusterDim`); CLC & PDL; mandatory `tcgen05.dealloc` |
| **Blackwell Ultra** (B300/GB300) | `-arch=sm_103a` / `sm_103f` | `sm_10x` `tcgen05.mma` + **TMEM**, plus `K=96` FP4 (`mxf4`/`mxf4nvf4`, `sm_103a`) & `tcgen05.ld.red` (`sm_103f+`) | Inherits `sm_100f` (227 KiB/block opt-in SMEM, 2-CTA, CLC, PDL; no `sm_100a` `.kind::i8`); separately adds 96B TMA swizzle (excludes `.b4x16_p64`/`.b6x16_p32`/`.b6p2x16`) and relaxed `.b6p2x16` TMA stores on `sm_103a` |
| **Blackwell GeForce / RTX PRO** | `-arch=sm_120a` / `sm_120f` | Warp-level `mma.sync.aligned` (block-scaled FP8/FP6/FP4), **RF accumulators; NO `tcgen05`, NO TMEM** | Up to 99 KiB/block CUDA opt-in SMEM (100 KiB `sm_120a` static cap); CUTLASS SM120 block-scaled builder enforces `ClusterShape = 1x1x1` (no `.cta_group`; PTX warns against TMA multicast and on `sm_120a` forbids sub-byte/atomicity `.shared::cluster.global` TMA); CLC (incl. `.multicast::cluster::all` on `sm_120f`/`a`) & PDL |

```bash
# Always pass architecture- or family-accelerated targets (-arch=sm_90a / sm_100a / sm_103a / sm_120a,
# or sm_100f / sm_103f / sm_120f on CUDA 12.9+); plain sm_90/sm_100/sm_103/sm_120 omits wgmma,
# tcgen05/TMEM, and SM120 block-scaled mma.sync. Probe exact `nvcc -arch=<target> -E -x cu` support
# via detect_cuda_arch() in references/cute-cutlass-cpp.md so older toolkits fail or fall back cleanly.
# Reuse an existing CUTLASS_ROOT checkout or fetch a pinned stable NVIDIA/cutlass release on demand:
CUTLASS_ROOT="${CUTLASS_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/tilelang-cuda-skills/cutlass-v4.9.0}"
[ -f "$CUTLASS_ROOT/include/cute/tensor.hpp" ] || \
  git clone --depth 1 --branch v4.9.0 https://github.com/NVIDIA/cutlass.git "$CUTLASS_ROOT"
nvcc -std=c++17 --expt-relaxed-constexpr -O3 -lineinfo -Xptxas -v \
  -arch=sm_100a \
  -I"$CUTLASS_ROOT/include" -I"$CUTLASS_ROOT/tools/util/include" \
  kernel.cu -lcuda -o kernel_bench
```

- **Per-block shared memory > 48 KiB**: Opt in explicitly via `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes)` whenever `staticSmemBytes + dyn_bytes > 48 KiB` (up to the device's `cudaDevAttrMaxSharedMemoryPerBlockOptin`, e.g. 227 KiB on CC 9.0/10.0/10.3 and 99 KiB on CC 12.0 after 1 KiB reserved system SMEM).
- **PyTorch / `tvm_ffi` / `@runtime.module` integration**: Wrap kernels with `torch.utils.cpp_extension.load_inline` or `tvm_ffi.cpp.build` (see [cute-cutlass-cpp.md](references/cute-cutlass-cpp.md)), passing dynamic `const int32_t* cu_seqlens` and runtime grid bounds so ragged packed steps trigger zero recompilations.
- **Generated SASS / PTX inspection**: Run `cuobjdump --dump-sass` on the host binary/cubin (or `nvdisasm` on an extracted standalone `.cubin`) to confirm actual MMA (`HGMMA`/`BGMMA`/`QGMMA` on SM90; `UTCHMMA`/`UTCIMMA`/`UTCOMMA`/`UTCQMMA` on SM100/103; `HMMA`/`OMMA`/`QMMA` on SM120), TMA (`UTMALDG`), vector load/store (`LDG.E.128`), and zero `-Xptxas -v` register spill bytes (`0 bytes spill stores, 0 bytes spill loads`).

## 2. Validate and debug with Compute Sanitizer

Synchronize explicitly and check `cudaGetLastError()` / `cudaStreamSynchronize(stream)` at validation boundaries; an asynchronous launch return does not prove execution succeeded. Validate non-divisible tails, odd `cu_seqlens` offsets with empty trailing slots, and back-to-back invocations (catching missing accumulator zeroing, missing `tcgen05.dealloc`, or `mbarrier` sub-byte `expect_tx` / phase parity bugs).

```bash
compute-sanitizer --tool memcheck  --error-exitcode 1 --show-backtrace yes ./kernel_bench
compute-sanitizer --tool racecheck --error-exitcode 1 ./kernel_bench
compute-sanitizer --tool initcheck --error-exitcode 1 ./kernel_bench
compute-sanitizer --tool synccheck --error-exitcode 1 ./kernel_bench
```

See [debugging-tools.md](references/debugging-tools.md) for sanitizer options, `cuda-gdb` batch recipes, and the `sm_90` / `sm_100` / `sm_103` / `sm_120` hardware trap checklist. For TileLang-generated kernels, inspect TIR and lowering first via [compiler-tools.md](../debugging-tilelang-programs/references/compiler-tools.md).

## 3. Profile: kernel latency, `%globaltimer` warp timelines, and Nsight

Keep baseline latency benchmarks uninstrumented, warmed, and isolated on an idle GPU:

- **In-kernel warp/pipeline timeline (Perfetto)**: NVIDIA ships no public C++ IKET header in CUTLASS. Use the zero-dependency `#ifdef ENABLE_KERNEL_TRACE` **`%globaltimer` + `%smid` (+ `%cluster_ctarank` for 2-CTA pairs) leader-lane tracer** in [profiling-and-globaltimer.md](references/profiling-and-globaltimer.md) to export per-SM, per-warp producer/consumer spans directly to Chrome Trace / Perfetto `.json`.
- **Hardware counters & warp stalls (`ncu`)**: Filter to a single warmed invocation (`--kernel-name 'regex:...' --launch-skip 10 --launch-count 1`) and apply the architecture-aware diagnosis (`sm_90` WGMMA RF balance vs `sm_100`/`sm_103` TMEM/`tcgen05`/2-CTA/CLC vs `sm_120` warp-MMA occupancy) in [profiling-and-globaltimer.md](references/profiling-and-globaltimer.md). Never use NCU replay duration as benchmark latency.
- **Multi-kernel, PDL & comm-comp stream overlap (`nsys` + NVTX 3)**: Capture `nsys profile --trace=cuda,nvtx` with `<nvtx3/nvToolsExt.h>` ranges to verify concurrent collective/compute streams, Green Context SM partitioning, and same-stream Programmatic Dependent Launch (`griddepcontrol`) head-tail overlap.

## 4. Local CUDA 13.5 & PTX ISA 9.5 documentation snapshots

- [cute-cutlass-cpp.md](references/cute-cutlass-cpp.md): Pinned CUTLASS/CuTe C++ multi-arch (`SM90`/`SM100`/`SM103`/`SM120`) build flags, `detect_cuda_arch()`, atom dispatch table, `mbarrier`/TMEM invariants, and `load_inline` / `tvm_ffi.cpp.build` harnesses.
- [profiling-and-globaltimer.md](references/profiling-and-globaltimer.md): Zero-dependency `%globaltimer` + `%cluster_ctarank` -> Perfetto JSON tracer, architecture-aware NCU metrics, `nsys`, PDL overlap checks, and NVTX 3 RAII patterns.
- [debugging-tools.md](references/debugging-tools.md): `compute-sanitizer` subtools (`memcheck`, `racecheck`, `initcheck`, `synccheck`), `cuda-gdb`, and `sm_90`/`sm_100`/`sm_103`/`sm_120`/varlen fault checklists.
- [ptx-isa.md](references/ptx-isa.md), [cuda-runtime.md](references/cuda-runtime.md), and [cuda-driver.md](references/cuda-driver.md): Local offline snapshots of **PTX ISA 9.5** and **CUDA 13.5** Runtime/Driver APIs (refreshable via `scripts/scrape_cuda_docs.py`; confirm symbol availability against your active host toolkit when using newest entries). For Hopper/Blackwell kernel design patterns and upstream CUTLASS/FlashAttention PRs, query `KernelWiki` ([kernelwiki.md](../tilelang-optimization-loop/references/kernelwiki.md)).

When participating in [tilelang-optimization-loop](../tilelang-optimization-loop/SKILL.md), return source/build commands, sanitizer verdicts, reference comparisons, and uninstrumented before/after timings via [stage-handoff.md](../tilelang-optimization-loop/references/stage-handoff.md).
