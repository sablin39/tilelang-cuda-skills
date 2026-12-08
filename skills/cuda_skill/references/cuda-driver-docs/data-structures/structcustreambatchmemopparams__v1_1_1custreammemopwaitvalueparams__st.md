# 7.95. CUstreamBatchMemOpParams_v1::CUstreamMemOpWaitValueParams_st

**Source:** [structCUstreamBatchMemOpParams__v1_1_1CUstreamMemOpWaitValueParams__st.html](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/structCUstreamBatchMemOpParams__v1_1_1CUstreamMemOpWaitValueParams__st.html)

Defined in cuda.h

struct CUstreamMemOpWaitValueParams_st


Public Members

CUstreamBatchMemOpType operation


CUdeviceptr address


cuuint32_t value


cuuint64_t value64


union CUstreamBatchMemOpParams_v1::CUstreamMemOpWaitValueParams_st::[anonymous] [anonymous]


unsigned int flags


See CUstreamWaitValue_flags.

CUdeviceptr alias


For driver internal use.

Initial value is unimportant.
