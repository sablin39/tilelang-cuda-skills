# CUDA Runtime API 13.1 Local Reference Guide

Offline Markdown snapshot of the CUDA 13.1 Runtime API (`cuda*` functions and `cuda*` structs) in `cuda-runtime-docs/` (41 modules + 66 data structures; full index: [cuda-runtime-docs/INDEX.md](cuda-runtime-docs/INDEX.md)). Confirm symbol availability against your active host `CUDA_HOME` headers when targeting older toolkits.

## Frequently used Runtime API modules

| Area | Local snapshot file | Key functions / structs |
| --- | --- | --- |
| **Device properties & limits** | [group__cudart__device.md](cuda-runtime-docs/modules/group__cudart__device.md), [structcudadeviceprop.md](cuda-runtime-docs/data-structures/structcudadeviceprop.md) | `cudaGetDeviceProperties`, `cudaDeviceGetAttribute` (`cudaDevAttrMaxSharedMemoryPerBlockOptin`, SM count, L2 size) |
| **Kernel launch & >48 KB SMEM / clusters** | [group__cudart__execution.md](cuda-runtime-docs/modules/group__cudart__execution.md), [structcudalaunchconfig__t.md](cuda-runtime-docs/data-structures/structcudalaunchconfig__t.md) | `cudaFuncSetAttribute` (`cudaFuncAttributeMaxDynamicSharedMemorySize`), `cudaLaunchKernelEx` (`cudaLaunchAttributeClusterDimension`, programmatic stream serialization) |
| **Occupancy queries** | [group__cudart__occupancy.md](cuda-runtime-docs/modules/group__cudart__occupancy.md) | `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `cudaOccupancyMaxActiveClusters` |
| **Streams & events** | [group__cudart__stream.md](cuda-runtime-docs/modules/group__cudart__stream.md), [group__cudart__event.md](cuda-runtime-docs/modules/group__cudart__event.md) | `cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`, `cudaStreamWaitEvent`, `cudaEventRecord`, `cudaEventElapsedTime` |
| **CUDA Graphs** | [group__cudart__graph.md](cuda-runtime-docs/modules/group__cudart__graph.md) | `cudaStreamBeginCapture`, `cudaStreamEndCapture`, `cudaGraphInstantiate`, `cudaGraphLaunch` |
| **Memory & async pools** | [group__cudart__memory.md](cuda-runtime-docs/modules/group__cudart__memory.md), [group__cudart__memory__pools.md](cuda-runtime-docs/modules/group__cudart__memory__pools.md) | `cudaMallocAsync`, `cudaFreeAsync`, `cudaMemcpyAsync`, `cudaMemsetAsync`, `cudaHostAlloc` |
| **Error handling** | [group__cudart__error.md](cuda-runtime-docs/modules/group__cudart__error.md) | `cudaGetLastError`, `cudaPeekAtLastError`, `cudaGetErrorString` |

## Fast lookup

```bash
rg -n "cudaLaunchKernelEx|cudaLaunchAttribute" cuda-runtime-docs/
rg -n "cudaFuncAttributeMaxDynamicSharedMemorySize" cuda-runtime-docs/
```
