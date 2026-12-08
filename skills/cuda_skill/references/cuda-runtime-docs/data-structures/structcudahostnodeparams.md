# 7.37. cudaHostNodeParams

**Source:** [structcudaHostNodeParams.html](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaHostNodeParams.html)

struct cudaHostNodeParams


CUDA host node parameters.

Public Members

cudaHostFn_t fn


The function to call when the node executes.

void *userData


Argument to pass to the function.
