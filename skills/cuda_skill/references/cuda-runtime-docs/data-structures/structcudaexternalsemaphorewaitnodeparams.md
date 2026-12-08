# 7.27. cudaExternalSemaphoreWaitNodeParams

**Source:** [structcudaExternalSemaphoreWaitNodeParams.html](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaExternalSemaphoreWaitNodeParams.html)

struct cudaExternalSemaphoreWaitNodeParams


External semaphore wait node parameters.

Public Members

cudaExternalSemaphore_t *extSemArray


Array of external semaphore handles.

unsigned int numExtSems


Number of handles and parameters supplied in extSemArray and paramsArray.

const struct cudaExternalSemaphoreWaitParams *paramsArray


Array of external semaphore wait parameters.
