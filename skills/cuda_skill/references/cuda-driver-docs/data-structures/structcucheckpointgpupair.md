# 7.52. CUcheckpointGpuPair

**Source:** [structCUcheckpointGpuPair.html](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/structCUcheckpointGpuPair.html)

Defined in cuda.h

struct CUcheckpointGpuPair


CUDA checkpoint GPU UUID pairs for device remapping during restore.

Public Members

CUuuid oldUuid


UUID of the GPU that was checkpointed.

CUuuid newUuid


UUID of the GPU to restore onto.
