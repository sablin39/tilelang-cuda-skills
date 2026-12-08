# 7.99. CUtensorMap

**Source:** [structCUtensorMap.html](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/structCUtensorMap.html)

Defined in cuda.h

struct CUtensorMap


Tensor map descriptor.

Requires compiler support for aligning to 128 bytes.

Public Members

cuuint64_t opaque[CU_TENSOR_MAP_NUM_QWORDS]
