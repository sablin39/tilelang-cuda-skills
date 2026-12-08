# CUDA Driver API 13.5 Local Reference Guide

Offline Markdown snapshot of the CUDA 13.5 Driver API (`cu*` functions and `CU*` structs, `#include <cuda.h>`, link with `-lcuda`) in `cuda-driver-docs/` (48 modules + 100 data structures; full index: [cuda-driver-docs/INDEX.md](cuda-driver-docs/INDEX.md)). Confirm symbol availability against your active host driver and toolkit headers when targeting older installations.

## Frequently used Driver API modules

| Area | Local snapshot file | Key functions / structs |
| --- | --- | --- |
| **TMA Tensor Maps (`CUtensorMap`)** | [group__cuda__tensor__memory.md](cuda-driver-docs/modules/group__cuda__tensor__memory.md), [structcutensormap.md](cuda-driver-docs/data-structures/structcutensormap.md) | `cuTensorMapEncodeTiled`, `cuTensorMapEncodeIm2col`, `cuTensorMapEncodeIm2colWide` (CC 10.0+), `cuTensorMapReplaceAddress`, `cuTensorMapSetAllocationClass` |
| **Kernel execution & attributes** | [group__cuda__exec.md](cuda-driver-docs/modules/group__cuda__exec.md), [structculaunchconfig.md](cuda-driver-docs/data-structures/structculaunchconfig.md), [structculaunchattribute.md](cuda-driver-docs/data-structures/structculaunchattribute.md) | `cuLaunchKernelEx`, `cuFuncSetAttribute`, `cuLaunchCooperativeKernel` |
| **Library / module / JIT loading** | [group__cuda__library.md](cuda-driver-docs/modules/group__cuda__library.md), [group__cuda__module.md](cuda-driver-docs/modules/group__cuda__module.md) | `cuLibraryLoadData`, `cuLibraryGetKernel`, `cuKernelSetAttribute`, `cuModuleLoadDataEx`, `cuModuleGetFunction` |
| **Green Contexts (SM partitioning)** | [group__cuda__green__contexts.md](cuda-driver-docs/modules/group__cuda__green__contexts.md), [structcu__dev__sm__resource__group__params.md](cuda-driver-docs/data-structures/structcu__dev__sm__resource__group__params.md) | `cuDeviceGetDevResource`, `cuDevSmResourceSplit`, `cuDevSmResourceSplitByCount`, `cuDevResourceGenerateDesc`, `cuGreenCtxCreate`, `cuGreenCtxStreamCreate` |
| **Virtual memory & NVLS multicast** | [group__cuda__va.md](cuda-driver-docs/modules/group__cuda__va.md), [group__cuda__multicast.md](cuda-driver-docs/modules/group__cuda__multicast.md) | `cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`, `cuMulticastCreate`, `cuMulticastAddDevice`, `cuMulticastBindMem`/`cuMulticastBindAddr` (+ `_v2`) |
| **Streams, events & memops** | [group__cuda__stream.md](cuda-driver-docs/modules/group__cuda__stream.md), [group__cuda__memop.md](cuda-driver-docs/modules/group__cuda__memop.md) | `cuStreamWaitValue32`/`64`, `cuStreamWriteValue32`/`64`, `cuStreamBatchMemOp` |
| **Types & error handling** | [group__cuda__types.md](cuda-driver-docs/modules/group__cuda__types.md), [group__cuda__error.md](cuda-driver-docs/modules/group__cuda__error.md) | `CUtensorMapDataType`, `CUlaunchAttributeID`, `CUjit_target`, `cuGetErrorName`, `cuGetErrorString` |

## TMA Tensor Maps (`CUtensorMap`, CC 9.0+)

Descriptor storage must be at least 64-byte aligned (`alignas(64) CUtensorMap`; `struct CUtensorMap` in `cuda.h` uses 128-byte alignment). Global strides (`globalStrides[0..rank-2]`, in bytes) must be `< 2^40`; for `CU_TENSOR_MAP_INTERLEAVE_NONE`, `boxDim[0] * elemBytes` must be a multiple of 16 bytes.

| Format | `CUtensorMapDataType` enum | `globalAddress` & `globalStrides` alignment | Inner dim & swizzle constraints |
| --- | --- | --- | --- |
| **Standard & FP8** (`e4m3`/`e5m2`/`ue8m0`) | `CU_TENSOR_MAP_DATA_TYPE_UINT8` (for FP8), `FLOAT16`, `BFLOAT16`, `FLOAT32`, `TFLOAT32`, etc. | 16B aligned (32B if `CU_TENSOR_MAP_INTERLEAVE_32B`) | `CUtensorMapSwizzle`: `NONE`, `32B`, `64B`, `128B`, `128B_ATOM_32B`, `128B_ATOM_32B_FLIP_8B`, `128B_ATOM_64B` |
| **FP4 dense packed** (16xU4 -> 8B) | `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B` | 16B aligned (32B if `INTERLEAVE_32B`) | `globalDim[0]` multiple of 2 (counts U4 elements); no gaps |
| **FP4 unpacked** (16xU4 -> 16B, 8B gap) | `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B` | 32B aligned | `globalDim[0]` multiple of 128, `boxDim[0] == 128` (`channelsPerPixel == 128`); load-only swizzle (`NONE`, `128B`, `128B_ATOM_32B`) |
| **FP6 unpacked** (16xU6 -> 16B, 4B gap) | `CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B` | 32B aligned | `globalDim[0]` multiple of 128, `boxDim[0] == 128`, requires `INTERLEAVE_NONE`; `NONE`/`128B`/`128B_ATOM_32B` (load+store), `128B_ATOM_64B` (store-only) |

- **Fast updates & OOB allocation class**: use `cuTensorMapReplaceAddress` to update `globalAddress` (preserving alignment) without re-encoding, and `cuTensorMapSetAllocationClass` (`CU_TENSOR_MAP_ALLOC_CLASS_SMALL`/`LARGE`/`AUTO`) to opt into the 128 KiB OOB window (caller guarantees contiguous backing of at least `CU_DEVICE_ATTRIBUTE_TENSOR_MAP_LARGE_TENSOR_MIN_SIZE` bytes).

## Launch attributes, JIT targets, Green Contexts, and NVLS

- **Clusters, SMEM, PDL & GPU targets**: set >48 KB SMEM and cluster permissions via `cuFuncSetAttribute`/`cuKernelSetAttribute` (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`, `CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE`, `CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED`) and launch via `cuLaunchKernelEx` with `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION`, `CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION` (CC 10.0+), and PDL (`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`, `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT`). On `sm_90`/`sm_90a`, portable cluster size is 8; on `sm_100`/`sm_100a`/`sm_100f` (B100/B200) and `sm_103`/`sm_103a`/`sm_103f` (B300/GB300), `tcgen05` `.cta_group::2` requires even cluster dimensions (CTA pairs); `sm_120`/`sm_120a`/`sm_120f` (GeForce / RTX PRO) lacks `tcgen05` multi-CTA tensor-core clusters and cluster multicast.
- **Library / module loading & JIT targets**: prefer context-independent `cuLibraryLoadData` + `cuLibraryGetKernel` (or legacy per-context `cuModuleLoadDataEx` + `cuModuleGetFunction`). For PTX JIT (`CU_JIT_TARGET`), CUDA 13.5 defines baseline `CU_TARGET_COMPUTE_{90,100,103,120}`, arch-specific non-forward-compatible `CU_TARGET_COMPUTE_{90A,100A,103A,120A}`, and family-specific `CU_TARGET_COMPUTE_{100F,103F,120F}` (`sm_10x`/`sm_12x` families).
- **Green Contexts (comm/compute SM partitioning)**: call `cuDeviceGetDevResource(..., CU_DEV_RESOURCE_TYPE_SM)` -> `cuDevSmResourceSplit` -> `cuDevResourceGenerateDesc` -> `cuGreenCtxCreate` -> `cuGreenCtxStreamCreate` to isolate communication kernels from persistent compute kernels on disjoint SMs. On CC 9.0+, default SM alignment (`smCoscheduledAlignment` / `coscheduledSmCount`) is 8 (max 32; `preferredCoscheduledSmCount` supports CC 10.0+ preferred clusters). Pair with `CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG` (`CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED`) to reduce workqueue interference.
- **Virtual memory & NVLS (`cuMulticast*`)**: check `CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED`, create a team with `cuMulticastCreate` + `cuMulticastAddDevice` (all devices must join the same clique before binding/mapping), bind `cuMemCreate` or `cudaMallocAsync` allocations via `cuMulticastBindMem`/`cuMulticastBindAddr` (+ `_v2`) aligned to `cuMulticastGetGranularity` (`MINIMUM`/`RECOMMENDED`), and map via `cuMemAddressReserve`, `cuMemMap`, and `cuMemSetAccess` for `multimem` collectives.

## Fast lookup

```bash
rg -n "cuTensorMapEncode|CU_TENSOR_MAP_DATA_TYPE_16U|cuTensorMapSetAllocationClass" cuda-driver-docs/
rg -n "CU_LAUNCH_ATTRIBUTE_|CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED" cuda-driver-docs/
rg -n "cuDevSmResourceSplit|cuGreenCtxCreate|CU_WORKQUEUE_SCOPE_" cuda-driver-docs/
rg -n "cuMulticastCreate|cuMulticastBind|CU_TARGET_COMPUTE_" cuda-driver-docs/
```
