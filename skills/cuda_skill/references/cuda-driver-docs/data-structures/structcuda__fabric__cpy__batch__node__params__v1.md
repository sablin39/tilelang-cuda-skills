# 7.22. CUDA_FABRIC_CPY_BATCH_NODE_PARAMS_V1

**Source:** [structCUDA__FABRIC__CPY__BATCH__NODE__PARAMS__V1.html](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/structCUDA__FABRIC__CPY__BATCH__NODE__PARAMS__V1.html)

Defined in cuda.h

struct CUDA_FABRIC_CPY_BATCH_NODE_PARAMS_V1


CUDA fabric copy batch node parameters.

The application must keep every logical endpoint ID referenced by `opList` valid and bound for as long as a graph or executable graph may use the node. Fabric copy batch nodes are not supported in device-launched graphs or conditional nodes.

Public Members

size_t numOps


Number of entries in `opList`.

This field cannot be updated after instantiation.

CUDA_FABRIC_COPY_BATCH_OP *opList


Array of fabric copy operations.

Logical endpoint IDs and operand types cannot be updated after instantiation.

unsigned long long flags


Flags for future use.

Must be zero and cannot be updated after instantiation.

CUcontext ctx


Preferred context.

This field cannot be updated after instantiation.

CUgreenCtx gCtx


Preferred green context.

This field cannot be updated after instantiation.

union CUDA_FABRIC_CPY_BATCH_NODE_PARAMS_V1::[anonymous] [anonymous]
