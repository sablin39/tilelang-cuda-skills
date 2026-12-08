# 7.24. cudaExternalSemaphoreSignalNodeParams

**Source:** [structcudaExternalSemaphoreSignalNodeParams.html](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaExternalSemaphoreSignalNodeParams.html)

struct cudaExternalSemaphoreSignalNodeParams


External semaphore signal node parameters.

Public Members

cudaExternalSemaphore_t *extSemArray


Array of external semaphore handles.

unsigned int numExtSems


Number of handles and parameters supplied in extSemArray and paramsArray.

const struct cudaExternalSemaphoreSignalParams *paramsArray


Array of external semaphore signal parameters.
