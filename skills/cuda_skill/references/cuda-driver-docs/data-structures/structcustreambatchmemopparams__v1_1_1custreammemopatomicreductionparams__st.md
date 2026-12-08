# 7.92. CUstreamBatchMemOpParams_v1::CUstreamMemOpAtomicReductionParams_st

**Source:** [structCUstreamBatchMemOpParams__v1_1_1CUstreamMemOpAtomicReductionParams__st.html](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/structCUstreamBatchMemOpParams__v1_1_1CUstreamMemOpAtomicReductionParams__st.html)

Defined in cuda.h

struct CUstreamMemOpAtomicReductionParams_st


Public Members

CUstreamBatchMemOpType operation


unsigned int flags


Must be 0.

CUstreamAtomicReductionOpType reductionOp


See CUstreamAtomicReductionOpType.

CUstreamAtomicReductionDataType dataType


See CUstreamAtomicReductionDataType.

CUdeviceptr address


The address the atomic operation will be operated on.

cuuint64_t value


The operand value the atomic operation will operate with.

CUdeviceptr alias


For driver internal use.

Initial value is unimportant.
