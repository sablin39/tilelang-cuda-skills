# CUDA Runtime API 13.5 Local Reference Guide

Offline Markdown snapshot of the CUDA 13.5 Runtime API (`cuda*` functions and structs, `#include <cuda_runtime.h>`) in `cuda-runtime-docs/` (38 modules + 70 data structures; full index: [cuda-runtime-docs/INDEX.md](cuda-runtime-docs/INDEX.md)). Confirm symbol availability against your active host `CUDA_HOME` headers when targeting older toolkits.

## Frequently used Runtime API modules

| Area | Local snapshot file | Key functions / structs |
| --- | --- | --- |
| **Device queries & limits** | [group__cudart__device.md](cuda-runtime-docs/modules/group__cudart__device.md), [structcudadeviceprop.md](cuda-runtime-docs/data-structures/structcudadeviceprop.md) | `cudaDeviceGetAttribute` (`cudaDevAttrComputeCapabilityMajor`/`Minor`, `cudaDevAttrMaxSharedMemoryPerBlockOptin`, `cudaDevAttrMultiProcessorCount`, `cudaDevAttrClusterLaunch`, `cudaDevAttrOversizedSharedMemoryPerBlock`, `cudaDevAttrTensorMapLargeTensorMinSize`), `cudaGetDeviceProperties` |
| **Launch, SMEM, clusters, PDL** | [group__cudart__execution.md](cuda-runtime-docs/modules/group__cudart__execution.md), [group__cudart__highlevel.md](cuda-runtime-docs/modules/group__cudart__highlevel.md), [structcudalaunchconfig__t.md](cuda-runtime-docs/data-structures/structcudalaunchconfig__t.md), [structcudalaunchattribute.md](cuda-runtime-docs/data-structures/structcudalaunchattribute.md) | `cudaFuncSetAttribute`, `cudaLaunchKernelEx` (C++ variadic template) / `cudaLaunchKernelExC` (C `void**`), `cudaLaunchCooperativeKernel`, `cudaGridDependencySynchronize`, `cudaTriggerProgrammaticLaunchCompletion` |
| **Occupancy (blocks & clusters)** | [group__cudart__occupancy.md](cuda-runtime-docs/modules/group__cudart__occupancy.md) | `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `cudaOccupancyMaxActiveClusters`, `cudaOccupancyMaxPotentialClusterSize`, `cudaOccupancyAvailableDynamicSMemPerBlock` |
| **Green / Execution Contexts** | [group__cudart__execution__context.md](cuda-runtime-docs/modules/group__cudart__execution__context.md), [structcudadevsmresourcegroupparams.md](cuda-runtime-docs/data-structures/structcudadevsmresourcegroupparams.md) | `cudaDeviceGetDevResource`, `cudaDevSmResourceSplit`, `cudaDevResourceGenerateDesc`, `cudaGreenCtxCreate`, `cudaExecutionCtxStreamCreate` |
| **Streams & events** | [group__cudart__stream.md](cuda-runtime-docs/modules/group__cudart__stream.md), [group__cudart__event.md](cuda-runtime-docs/modules/group__cudart__event.md) | `cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`, `cudaStreamWaitEvent`, `cudaEventRecord`, `cudaEventElapsedTime` |
| **CUDA Graphs** | [group__cudart__graph.md](cuda-runtime-docs/modules/group__cudart__graph.md) | `cudaStreamBeginCapture`, `cudaStreamEndCapture`, `cudaGraphAddNode`, `cudaGraphInstantiate`, `cudaGraphLaunch` (supports `cudaGraphDependencyTypeProgrammatic` edges) |
| **Memory & async pools** | [group__cudart__memory.md](cuda-runtime-docs/modules/group__cudart__memory.md), [group__cudart__memory__pools.md](cuda-runtime-docs/modules/group__cudart__memory__pools.md) | `cudaMallocAsync`, `cudaFreeAsync`, `cudaMallocFromPoolAsync`, `cudaMemPoolCreate`, `cudaMemcpyAsync`, `cudaMemsetAsync`, `cudaHostAlloc` |
| **Types & error handling** | [group__cudart__types.md](cuda-runtime-docs/modules/group__cudart__types.md), [group__cudart__error.md](cuda-runtime-docs/modules/group__cudart__error.md) | `cudaLaunchAttributeID`, `cudaFuncAttribute`, `cudaGetLastError`, `cudaPeekAtLastError`, `cudaGetErrorString` |

## GPU target matrix (PTX ISA 9.5 + CUDA 13.5)

| Architecture | Targets (`a` = arch-only, `f` = family-only) | Cluster & tensor-core launch contract |
| --- | --- | --- |
| **Hopper** | `sm_90`, `sm_90a` | Portable cluster size is 8 CTAs; larger clusters require `cudaFuncAttributeNonPortableClusterSizeAllowed = 1` (or `cudaLaunchAttributePortableClusterSizeMode`). |
| **Blackwell Datacenter (B100/B200)** | `sm_100`, `sm_100a`, `sm_100f` (`sm_10x` family) | `tcgen05` `.cta_group::2` requires CTA pairs (`%cluster_ctarank` differing only in bit 0), so `clusterDim` needs an even dimension (e.g., `2x1x1`, `2x2x1`). Supports `cudaLaunchAttributePreferredClusterDimension`. |
| **Blackwell Ultra (B300/GB300)** | `sm_103`, `sm_103a`, `sm_103f` (`sm_10x` family) | Same `sm_10x` CTA-pair even-cluster rule for `tcgen05` `.cta_group::2` and preferred substitute cluster launches. |
| **Blackwell GeForce / RTX PRO** | `sm_120`, `sm_120a`, `sm_120f` (`sm_12x` family) | No `tcgen05` multi-CTA tensor-core clusters or programmatic cluster multicast; CUTLASS `sm120` builders enforce `ClusterShape = (1, 1, 1)`. |

## High-leverage Runtime API contracts

- **Target suffix portability**: baseline `sm_XX` follows forward-compatible onion layering; `a` targets (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`) do not run on later architectures; `f` targets (`sm_100f`/`sm_103f` in `sm_10x`; `sm_120f` in `sm_12x`) run on later targets within the same family only.
- **>48 KB dynamic SMEM**: query `cudaDevAttrMaxSharedMemoryPerBlockOptin` via `cudaDeviceGetAttribute` (avoid `cudaGetDeviceProperties` on hot paths), then call `cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` with `bytes + staticSmem <= optinLimit`. Launch-time `cudaLaunchAttributeSharedMemoryMode` (or `cudaFuncAttributeSharedMemoryMode`) is also available and required for oversized SMEM (`cudaDevAttrOversizedSharedMemoryPerBlock`).
- **Extensible launches (`cudaLaunchKernelEx`)**: populate `cudaLaunchConfig_t` (`gridDim`, `blockDim`, `dynamicSmemBytes`, `stream`, `attrs`, `numAttrs`). Grid dimensions must be divisible by `cudaLaunchAttributeClusterDimension`; on CC 10.0+, set fallback dims in `clusterDim` and larger preferred dims in `cudaLaunchAttributePreferredClusterDimension`. Check cluster and cooperative occupancy with `cudaOccupancyMaxActiveClusters`, `cudaOccupancyMaxPotentialClusterSize`, and `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
- **Programmatic Dependent Launch (PDL, CC 9.0+)**: attach `cudaLaunchAttributeProgrammaticStreamSerialization` (`programmaticStreamSerializationAllowed = 1`) or `cudaLaunchAttributeProgrammaticEvent` to overlap dependent kernels in a stream or graph (`cudaGraphDependencyTypeProgrammatic`). Signal early completion in the producer via `cudaTriggerProgrammaticLaunchCompletion()` (after required memory fences) and wait in the consumer via `cudaGridDependencySynchronize()`.
- **Streams, async pools, and graphs**: use `cudaStreamNonBlocking` streams and stream-ordered allocations (`cudaMallocAsync`/`cudaFreeAsync`, check `cudaDevAttrMemoryPoolsSupported`) for scratch memory; capture hot loops via `cudaStreamBeginCapture`/`cudaStreamEndCapture` (or construct explicitly with `cudaGraphAddNode` to bind green `cudaExecutionContext_t` handles or programmatic edges) and launch with `cudaGraphLaunch`.

## Fast lookup

```bash
rg -n "cudaLaunchKernelEx|cudaLaunchAttributeProgrammatic|cudaLaunchAttributePreferredCluster" cuda-runtime-docs/
rg -n "cudaFuncAttributeMaxDynamicSharedMemorySize|cudaFuncAttributeNonPortableClusterSizeAllowed" cuda-runtime-docs/
rg -n "cudaDevAttrClusterLaunch|cudaDevAttrMaxSharedMemoryPerBlockOptin" cuda-runtime-docs/
rg -n "cudaGreenCtxCreate|cudaDevSmResourceSplit" cuda-runtime-docs/
```
