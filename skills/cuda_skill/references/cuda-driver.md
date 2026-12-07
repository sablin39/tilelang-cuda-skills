# CUDA Driver API 13.1 Local Reference Guide

Offline Markdown snapshot of the CUDA 13.1 Driver API (`cu*` functions and `CU*` structs, `#include <cuda.h>`, link with `-lcuda`) in `cuda-driver-docs/` (49 modules + 79 data structures; full index: [cuda-driver-docs/INDEX.md](cuda-driver-docs/INDEX.md)). Confirm symbol availability against your active host driver and toolkit headers when targeting older installations.

## Frequently used Driver API modules (especially with CuTe / TMA / JIT)

| Area | Local snapshot file | Key functions / structs |
| --- | --- | --- |
| **TMA Tensor Maps (`CUtensorMap`)** | [group__cuda__tensor__memory.md](cuda-driver-docs/modules/group__cuda__tensor__memory.md), [structcutensormap.md](cuda-driver-docs/data-structures/structcutensormap.md) | `cuTensorMapEncodeTiled`, `cuTensorMapEncodeIm2col`, `cuTensorMapReplaceAddress` (`alignas(64) CUtensorMap`) |
| **Kernel execution & attributes** | [group__cuda__exec.md](cuda-driver-docs/modules/group__cuda__exec.md), [structculaunchconfig.md](cuda-driver-docs/data-structures/structculaunchconfig.md) | `cuLaunchKernelEx`, `cuFuncSetAttribute` (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`, `CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED`) |
| **Module / cubin / fatbin loading** | [group__cuda__module.md](cuda-driver-docs/modules/group__cuda__module.md), [group__cuda__library.md](cuda-driver-docs/modules/group__cuda__library.md) | `cuModuleLoadDataEx`, `cuLibraryLoadData`, `cuModuleGetFunction` (used by NVRTC / TVM-FFI / JIT loaders) |
| **Virtual memory & multicast** | [group__cuda__va.md](cuda-driver-docs/modules/group__cuda__va.md), [group__cuda__multicast.md](cuda-driver-docs/modules/group__cuda__multicast.md) | `cuMemCreate`, `cuMemMap`, `cuMulticastCreate` (NVLS / multimem collectives) |
| **Streams, events & memops** | [group__cuda__stream.md](cuda-driver-docs/modules/group__cuda__stream.md), [group__cuda__memop.md](cuda-driver-docs/modules/group__cuda__memop.md) | `cuStreamWaitValue32` / `64`, `cuStreamWriteValue32` / `64`, `cuStreamBatchMemOp` |
| **Error handling** | [group__cuda__error.md](cuda-driver-docs/modules/group__cuda__error.md) | `cuGetErrorName`, `cuGetErrorString` |

## Fast lookup

```bash
rg -n "cuTensorMapEncode" cuda-driver-docs/
rg -n "CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED" cuda-driver-docs/
```
