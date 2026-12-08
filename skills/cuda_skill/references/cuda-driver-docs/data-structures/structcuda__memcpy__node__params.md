# 7.35. CUDA_MEMCPY_NODE_PARAMS

**Source:** [structCUDA__MEMCPY__NODE__PARAMS.html](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/structCUDA__MEMCPY__NODE__PARAMS.html)

Defined in cuda.h

struct CUDA_MEMCPY_NODE_PARAMS


Memcpy node parameters.

Public Members

int flags


Must be zero.

int reserved


Must be zero.

CUcontext copyCtx


Context on which to run the node.

CUDA_MEMCPY3D copyParams


Parameters for the memory copy.
