# 7.3. cudaArrayMemoryRequirements

**Source:** [structcudaArrayMemoryRequirements.html](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaArrayMemoryRequirements.html)

struct cudaArrayMemoryRequirements


CUDA array and CUDA mipmapped array memory requirements.

Public Members

size_t alignment


Alignment necessary for mapping the array.

unsigned int reserved[4]


size_t size


Total size of the array.
