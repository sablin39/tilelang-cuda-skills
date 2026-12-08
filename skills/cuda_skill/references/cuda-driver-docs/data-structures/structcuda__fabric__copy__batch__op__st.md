# 7.21. CUDA_FABRIC_COPY_BATCH_OP_st

**Source:** structCUDA__FABRIC__COPY__BATCH__OP__st.html


#  7.21. CUDA_FABRIC_COPY_BATCH_OP_st

Defined in cuda.h

struct CUDA_FABRIC_COPY_BATCH_OP_st



Struct representing a single copy operation for use with cuFabricCpyBatchAsync.

Public Members

CUfabricCpyOperand src



Source copy operand.

CUfabricCpyOperand dst



Destination copy operand.

size_t size



Size in bytes.

Zero makes this operation a no-op.

unsigned int flags



Additional flags for fabric copy.

Must be 0.
