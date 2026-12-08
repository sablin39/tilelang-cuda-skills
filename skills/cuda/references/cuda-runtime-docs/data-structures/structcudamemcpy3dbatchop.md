# 7.54. cudaMemcpy3DBatchOp

**Source:** [structcudaMemcpy3DBatchOp.html](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaMemcpy3DBatchOp.html)

struct cudaMemcpy3DBatchOp


Public Members

struct cudaMemcpy3DOperand dst


Destination memcpy operand.

struct cudaExtent extent


Extents of the memcpy between src and dst.

The width, height and depth components must not be 0.

unsigned int flags


Additional flags for copy from src to dst.

See cudaMemcpyFlags.

struct cudaMemcpy3DOperand src


Source memcpy operand.

enum cudaMemcpySrcAccessOrder srcAccessOrder


Source access ordering to be observed for copy from src to dst.
