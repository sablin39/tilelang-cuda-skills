# 6.35. Profiler Control

**Source:** group__CUDA__PROFILER.html


#  6.35. Profiler Control

This section describes the profiler control functions of the low-level CUDA driver application programming interface.

Functions

CUresult cuProfilerStart(void)


Enable profiling.

CUresult cuProfilerStop(void)


Disable profiling.

##  6.35.1. Functions

CUresult cuProfilerStart(void)



Enable profiling.

Enables profile collection by the active profiling tool for the current context. If profiling is already enabled, then cuProfilerStart() has no effect.

cuProfilerStart and cuProfilerStop APIs are used to programmatically control the profiling granularity by allowing profiling to be done only on selective pieces of code.

See also

cuProfilerInitialize, cuProfilerStop, ::cudaProfilerStart

Note

Returns


CUDA_SUCCESS, CUDA_ERROR_INVALID_CONTEXT

CUresult cuProfilerStop(void)



Disable profiling.

Disables profile collection by the active profiling tool for the current context. If profiling is already disabled, then cuProfilerStop() has no effect.

cuProfilerStart and cuProfilerStop APIs are used to programmatically control the profiling granularity by allowing profiling to be done only on selective pieces of code.

See also

cuProfilerInitialize, cuProfilerStart, ::cudaProfilerStop

Note

Returns


CUDA_SUCCESS, CUDA_ERROR_INVALID_CONTEXT
