# 7.75. CUlaunchAttribute

**Source:** [structCUlaunchAttribute.html](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/structCUlaunchAttribute.html)

Defined in cuda.h

struct CUlaunchAttribute


Launch attribute.

Public Members

CUlaunchAttributeID id


Attribute to set.

char pad[8 - sizeof(CUlaunchAttributeID)]


CUlaunchAttributeValue value


Value of the attribute.
