---
name: cuda
description: Draft, compile, debug, and profile native CUDA and pinned CuTe/CUTLASS C++ kernels. Use for nvcc/Ninja/PyTorch C++ builds against TileFoundry's vendored CUTLASS headers, Hopper/Blackwell launch contracts, compute-sanitizer, Nsight Compute/Systems, and zero-dependency %globaltimer in-kernel Perfetto tracing.
---

# CUDA and Pinned CuTe / CUTLASS C++ Workflow

Use this skill when writing or tuning native CUDA C++ and **CuTe / CUTLASS C++** kernels — including lowering an opaque [TileFoundry](../designing-with-tilefoundry/SKILL.md) `@module` boundary directly against the suite's vendored `external/TileFoundry/third_party/cutlass/include` headers, or escalating a bottleneck from [TileLang](../tilelang/optimizing-tilelang-programs/SKILL.md) (`kernel.get_kernel_source()`) when custom warp specialization, `mbarrier` / `tcgen05` / TMEM / CLC / PDL state machines, ragged TMA descriptors, or inline PTX are required.

## 1. Record the contract and build cleanly

State the operation's shapes, dtypes, strides, alignment, stream, and output-initialization contract before compiling.

```bash
# Always pass architecture-accelerated targets (-arch=sm_90a / -arch=sm_100a)
# for wgmma, tcgen05, TMEM, TMA multicast, and cluster instructions; include
# -lineinfo for NCU/sanitizer line attribution and -Xptxas -v for register/spill counts.
CUTLASS_ROOT="<suite>/external/TileFoundry/third_party/cutlass"
nvcc -std=c++17 --expt-relaxed-constexpr -O3 -lineinfo -Xptxas -v \
  -arch=sm_90a \
  -I"$CUTLASS_ROOT/include" -I"$CUTLASS_ROOT/tools/util/include" \
  kernel.cu -lcuda -o kernel_bench
```

- **Architecture suffix trap**: Plain `-arch=sm_90` or `-arch=sm_100` (without trailing `a`) disables architecture-accelerated MMA (`wgmma`, `tcgen05`), TMEM, and cluster PTX features.
- **Dynamic shared memory > 48 KB**: Opt in explicitly via `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes)` before launch.
- **PyTorch / `@runtime.module` integration**: Wrap kernels with `torch.utils.cpp_extension.load_inline` (see [cute-cutlass-cpp.md](references/cute-cutlass-cpp.md)) so the exact same binary runs under PyTorch autograd, `tilefoundry check`, and `do_bench`.
- **Generated SASS / PTX inspection**: Run `cuobjdump --dump-sass` or `nvdisasm` on the compiled binary/object to verify actual MMA, TMA, vector load/store (`LDG.E.128`), and spill (`STL`/`LDL`) instructions.

## 2. Validate and debug with Compute Sanitizer

Synchronize explicitly and check `cudaGetLastError()` / `cudaStreamSynchronize(stream)` at validation boundaries; an asynchronous launch return does not prove execution succeeded. Validate non-divisible tails and repeated invocations (catching missing accumulator zeroing or barrier phase parity bugs).

```bash
compute-sanitizer --tool memcheck  --error-exitcode 1 --show-backtrace yes ./kernel_bench
compute-sanitizer --tool racecheck --error-exitcode 1 ./kernel_bench
compute-sanitizer --tool initcheck --error-exitcode 1 ./kernel_bench
compute-sanitizer --tool synccheck --error-exitcode 1 ./kernel_bench
```

See [debugging-tools.md](references/debugging-tools.md) for sanitizer options and `cuda-gdb` batch recipes. For TileLang-generated kernels, inspect TIR and lowering first via [compiler-tools.md](../tilelang/debugging-tilelang-programs/references/compiler-tools.md).

## 3. Profile: kernel latency, `%globaltimer` warp timelines, and Nsight

Keep baseline latency benchmarks uninstrumented, warmed, and isolated on an idle GPU:

- **In-kernel warp/pipeline timeline (Perfetto)**: NVIDIA ships no public C++ IKET header in CUTLASS. Use the zero-dependency `#ifdef ENABLE_KERNEL_TRACE` **`%globaltimer` + `%smid` leader-lane ring buffer** in [profiling-and-globaltimer.md](references/profiling-and-globaltimer.md) to export per-SM, per-warp producer/consumer spans directly to Chrome Trace / Perfetto `.json`.
- **Hardware counters & warp stalls (`ncu`)**: Filter to a single warmed invocation (`--kernel-name 'regex:...' --launch-skip 10 --launch-count 1`) and inspect SM/DRAM/L2 throughput, stall reasons, register counts, and shared bank conflicts in [profiling-and-globaltimer.md](references/profiling-and-globaltimer.md). Never use NCU replay duration as the kernel's benchmark latency.
- **Multi-kernel & comm-comp stream overlap (`nsys` + NVTX 3)**: Capture `nsys profile --trace=cuda,nvtx` with header-only `<nvtx3/nvToolsExt.h>` ranges to verify concurrent collective and compute streams.

## 4. Local CUDA & PTX documentation snapshots

- [cute-cutlass-cpp.md](references/cute-cutlass-cpp.md): Pinned CUTLASS/CuTe C++ build flags, launch contracts, layout/MMA patterns, and PyTorch `load_inline` harness.
- [profiling-and-globaltimer.md](references/profiling-and-globaltimer.md): Zero-dependency `%globaltimer` → Perfetto JSON in-kernel tracer, key NCU counters, `nsys`, and NVTX 3 RAII patterns.
- [debugging-tools.md](references/debugging-tools.md): `compute-sanitizer` subtools (`memcheck`, `racecheck`, `initcheck`, `synccheck`) and `cuda-gdb`.
- [ptx-isa.md](references/ptx-isa.md), [cuda-runtime.md](references/cuda-runtime.md), and [cuda-driver.md](references/cuda-driver.md): Local offline snapshots of PTX ISA 9.1 and CUDA 13.1 Runtime/Driver APIs (confirm availability in the active host toolkit when using newest entries). For Hopper/Blackwell kernel design patterns and upstream CUTLASS/FlashAttention PRs, query `KernelWiki` ([kernelwiki.md](../tilelang-optimization-loop/references/kernelwiki.md)).

When participating in [tilelang-optimization-loop](../tilelang-optimization-loop/SKILL.md), return source/build commands, sanitizer verdicts, reference comparisons, and uninstrumented before/after timings via [stage-handoff.md](../tilelang-optimization-loop/references/stage-handoff.md).
