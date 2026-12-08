# 7.43. cudaLaunchAttribute

**Source:** [structcudaLaunchAttribute.html](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaLaunchAttribute.html)

struct cudaLaunchAttribute


Launch attribute.

Public Members

cudaLaunchAttributeID id


Attribute to set.

char pad[8 - sizeof(cudaLaunchAttributeID)]


cudaLaunchAttributeValue val


Value of the attribute.
