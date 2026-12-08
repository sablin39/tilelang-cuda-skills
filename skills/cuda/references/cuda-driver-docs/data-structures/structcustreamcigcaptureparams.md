# 7.97. CUstreamCigCaptureParams

**Source:** [structCUstreamCigCaptureParams.html](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/structCUstreamCigCaptureParams.html)

Defined in cuda.h

struct CUstreamCigCaptureParams


Params for capturing CUDA stream to CIG streamCigParams must be non-NULL.

Public Members

CUstreamCigParam *streamCigParams


CIG (CUDA in Graphics) parameters for sharing command list data from D3D12 graphics clients.
