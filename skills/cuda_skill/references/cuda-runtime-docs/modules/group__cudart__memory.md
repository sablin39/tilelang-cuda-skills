# 6.25. Memory Management

**Source:** group__CUDART__MEMORY.html


#  6.25. Memory Management

This section describes the memory management functions of the CUDA runtime application programming interface.

Some functions have overloaded C++ API template versions documented separately in the C++ API Routines module.

Functions

__host__ cudaError_t cudaArrayGetInfo(struct cudaChannelFormatDesc *desc, struct cudaExtent *extent, unsigned int *flags, cudaArray_t array)


Gets info about the specified cudaArray.

__host__ cudaError_t cudaArrayGetMemoryRequirements(struct cudaArrayMemoryRequirements *memoryRequirements, cudaArray_t array, int device)


Returns the memory requirements of a CUDA array.

__host__ cudaError_t cudaArrayGetPlane(cudaArray_t *pPlaneArray, cudaArray_t hArray, unsigned int planeIdx)


Gets a CUDA array plane from a CUDA array.

__host__ cudaError_t cudaArrayGetSparseProperties(struct cudaArraySparseProperties *sparseProperties, cudaArray_t array)


Returns the layout properties of a sparse CUDA array.

__host__ cudaError_t cudaFree(void *devPtr)


Frees memory on the device.

__host__ cudaError_t cudaFreeArray(cudaArray_t array)


Frees an array on the device.

__host__ cudaError_t cudaFreeHost(void *ptr)


Frees page-locked memory.

__host__ cudaError_t cudaFreeMipmappedArray(cudaMipmappedArray_t mipmappedArray)


Frees a mipmapped array on the device.

__host__ cudaError_t cudaGetMipmappedArrayLevel(cudaArray_t *levelArray, cudaMipmappedArray_const_t mipmappedArray, unsigned int level)


Gets a mipmap level of a CUDA mipmapped array.

__host__ cudaError_t cudaGetSymbolAddress(void **devPtr, const void *symbol)


Finds the address associated with a CUDA symbol.

__host__ cudaError_t cudaGetSymbolSize(size_t *size, const void *symbol)


Finds the size of the object associated with a CUDA symbol.

__host__ cudaError_t cudaHostAlloc(void **pHost, size_t size, unsigned int flags)


Allocates page-locked memory on the host.

__host__ cudaError_t cudaHostGetDevicePointer(void **pDevice, void *pHost, unsigned int flags)


Passes back device pointer of mapped host memory allocated by cudaHostAlloc or registered by cudaHostRegister.

__host__ cudaError_t cudaHostGetFlags(unsigned int *pFlags, void *pHost)


Passes back flags used to allocate pinned host memory allocated by cudaHostAlloc.

__host__ cudaError_t cudaHostRegister(void *ptr, size_t size, unsigned int flags)


Registers an existing host memory range for use by CUDA.

__host__ cudaError_t cudaHostUnregister(void *ptr)


Unregisters a memory range that was registered with cudaHostRegister.

__host__ cudaError_t cudaMalloc(void **devPtr, size_t size)


Allocate memory on the device.

__host__ cudaError_t cudaMalloc3D(struct cudaPitchedPtr *pitchedDevPtr, struct cudaExtent extent)


Allocates logical 1D, 2D, or 3D memory objects on the device.

__host__ cudaError_t cudaMalloc3DArray(cudaArray_t *array, const struct cudaChannelFormatDesc *desc, struct cudaExtent extent, unsigned int flags=0)


Allocate an array on the device.

__host__ cudaError_t cudaMallocArray(cudaArray_t *array, const struct cudaChannelFormatDesc *desc, size_t width, size_t height=0, unsigned int flags=0)


Allocate an array on the device.

__host__ cudaError_t cudaMallocHost(void **ptr, size_t size)


Allocates page-locked memory on the host.

__host__ cudaError_t cudaMallocManaged(void **devPtr, size_t size, unsigned int flags=0x01)


Allocates memory that will be automatically managed by the Unified Memory system.

__host__ cudaError_t cudaMallocMipmappedArray(cudaMipmappedArray_t *mipmappedArray, const struct cudaChannelFormatDesc *desc, struct cudaExtent extent, unsigned int numLevels, unsigned int flags=0)


Allocate a mipmapped array on the device.

__host__ cudaError_t cudaMallocPitch(void **devPtr, size_t *pitch, size_t width, size_t height)


Allocates pitched memory on the device.

__host__ cudaError_t cudaMemAdvise(const void *devPtr, size_t count, enum cudaMemoryAdvise advice, struct cudaMemLocation location)


Advise about the usage of a given memory range.

__host__ cudaError_t cudaMemDiscardAndPrefetchBatchAsync(void **dptrs, size_t *sizes, size_t count, struct cudaMemLocation *prefetchLocs, size_t *prefetchLocIdxs, size_t numPrefetchLocs, unsigned long long flags, cudaStream_t stream)


Performs a batch of memory discards and prefetches asynchronously.

__host__ cudaError_t cudaMemDiscardBatchAsync(void **dptrs, size_t *sizes, size_t count, unsigned long long flags, cudaStream_t stream)


Performs a batch of memory discards asynchronously.

__host__ cudaError_t cudaMemGetInfo(size_t *free, size_t *total)


Gets free and total device memory.

__host__ cudaError_t cudaMemGetLocationInfo(void *devPtr, size_t size, size_t summaryGranularity, size_t samplingGranularity, struct cudaMemLocation *location_out)


Gets location information for a memory address range.

__host__ cudaError_t cudaMemPrefetchAsync(const void *devPtr, size_t count, struct cudaMemLocation location, unsigned int flags, cudaStream_t stream=0)


Prefetches memory to the specified destination location.

__host__ cudaError_t cudaMemPrefetchBatchAsync(void **dptrs, size_t *sizes, size_t count, struct cudaMemLocation *prefetchLocs, size_t *prefetchLocIdxs, size_t numPrefetchLocs, unsigned long long flags, cudaStream_t stream)


Performs a batch of memory prefetches asynchronously.

__host__ cudaError_t cudaMemRangeGetAttribute(void *data, size_t dataSize, enum cudaMemRangeAttribute attribute, const void *devPtr, size_t count)


Query an attribute of a given memory range.

__host__ cudaError_t cudaMemRangeGetAttributes(void **data, size_t *dataSizes, enum cudaMemRangeAttribute *attributes, size_t numAttributes, const void *devPtr, size_t count)


Query attributes of a given memory range.

__host__ cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, enum cudaMemcpyKind kind)


Copies data between host and device.

__host__ cudaError_t cudaMemcpy2D(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind)


Copies data between host and device.

__host__ cudaError_t cudaMemcpy2DArrayToArray(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc, size_t width, size_t height, enum cudaMemcpyKind kind=cudaMemcpyDeviceToDevice)


Copies data between host and device.

__host__ cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream=0)


Copies data between host and device.

__host__ cudaError_t cudaMemcpy2DFromArray(void *dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind)


Copies data between host and device.

__host__ cudaError_t cudaMemcpy2DFromArrayAsync(void *dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream=0)


Copies data between host and device.

__host__ cudaError_t cudaMemcpy2DToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void *src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind)


Copies data between host and device.

__host__ cudaError_t cudaMemcpy2DToArrayAsync(cudaArray_t dst, size_t wOffset, size_t hOffset, const void *src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream=0)


Copies data between host and device.

__host__ cudaError_t cudaMemcpy3D(const struct cudaMemcpy3DParms *p)


Copies data between 3D objects.

__host__ cudaError_t cudaMemcpy3DAsync(const struct cudaMemcpy3DParms *p, cudaStream_t stream=0)


Copies data between 3D objects.

__host__ cudaError_t cudaMemcpy3DBatchAsync(size_t numOps, struct cudaMemcpy3DBatchOp *opList, unsigned long long flags, cudaStream_t stream)


Performs a batch of 3D memory copies asynchronously.

__host__ cudaError_t cudaMemcpy3DPeer(const struct cudaMemcpy3DPeerParms *p)


Copies memory between devices.

__host__ cudaError_t cudaMemcpy3DPeerAsync(const struct cudaMemcpy3DPeerParms *p, cudaStream_t stream=0)


Copies memory between devices asynchronously.

__host__ cudaError_t cudaMemcpy3DWithAttributesAsync(struct cudaMemcpy3DBatchOp *op, unsigned long long flags, cudaStream_t stream)


Performs 3D asynchronous memory copy with the specified attributes.

__host__ cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream=0)


Copies data between host and device.

__host__ cudaError_t cudaMemcpyBatchAsync(void *const *dsts, const void *const *srcs, const size_t *sizes, size_t count, struct cudaMemcpyAttributes *attrs, size_t *attrsIdxs, size_t numAttrs, cudaStream_t stream)


Performs a batch of memory copies asynchronously.

__host__ cudaError_t cudaMemcpyFromSymbol(void *dst, const void *symbol, size_t count, size_t offset=0, enum cudaMemcpyKind kind=cudaMemcpyDeviceToHost)


Copies data from the given symbol on the device.

__host__ cudaError_t cudaMemcpyFromSymbolAsync(void *dst, const void *symbol, size_t count, size_t offset, enum cudaMemcpyKind kind, cudaStream_t stream=0)


Copies data from the given symbol on the device.

__host__ cudaError_t cudaMemcpyPeer(void *dst, int dstDevice, const void *src, int srcDevice, size_t count)


Copies memory between two devices.

__host__ cudaError_t cudaMemcpyPeerAsync(void *dst, int dstDevice, const void *src, int srcDevice, size_t count, cudaStream_t stream=0)


Copies memory between two devices asynchronously.

__host__ cudaError_t cudaMemcpyToSymbol(const void *symbol, const void *src, size_t count, size_t offset=0, enum cudaMemcpyKind kind=cudaMemcpyHostToDevice)


Copies data to the given symbol on the device.

__host__ cudaError_t cudaMemcpyToSymbolAsync(const void *symbol, const void *src, size_t count, size_t offset, enum cudaMemcpyKind kind, cudaStream_t stream=0)


Copies data to the given symbol on the device.

__host__ cudaError_t cudaMemcpyWithAttributesAsync(void *dst, const void *src, size_t size, struct cudaMemcpyAttributes *attr, cudaStream_t stream)


Performs asynchronous memory copy operation with the specified attributes.

__host__ cudaError_t cudaMemset(void *devPtr, int value, size_t count)


Initializes or sets device memory to a value.

__host__ cudaError_t cudaMemset2D(void *devPtr, size_t pitch, int value, size_t width, size_t height)


Initializes or sets device memory to a value.

__host__ cudaError_t cudaMemset2DAsync(void *devPtr, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream=0)


Initializes or sets device memory to a value.

__host__ cudaError_t cudaMemset3D(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent)


Initializes or sets device memory to a value.

__host__ cudaError_t cudaMemset3DAsync(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent, cudaStream_t stream=0)


Initializes or sets device memory to a value.

__host__ cudaError_t cudaMemsetAsync(void *devPtr, int value, size_t count, cudaStream_t stream=0)


Initializes or sets device memory to a value.

__host__ cudaError_t cudaMipmappedArrayGetMemoryRequirements(struct cudaArrayMemoryRequirements *memoryRequirements, cudaMipmappedArray_t mipmap, int device)


Returns the memory requirements of a CUDA mipmapped array.

__host__ cudaError_t cudaMipmappedArrayGetSparseProperties(struct cudaArraySparseProperties *sparseProperties, cudaMipmappedArray_t mipmap)


Returns the layout properties of a sparse CUDA mipmapped array.

__host__ struct cudaExtent make_cudaExtent(size_t w, size_t h, size_t d)


Returns a cudaExtent based on input parameters.

__host__ struct cudaPitchedPtr make_cudaPitchedPtr(void *d, size_t p, size_t xsz, size_t ysz)


Returns a cudaPitchedPtr based on input parameters.

__host__ struct cudaPos make_cudaPos(size_t x, size_t y, size_t z)


Returns a cudaPos based on input parameters.

##  6.25.1. Functions

__host__ cudaError_t cudaArrayGetInfo(struct cudaChannelFormatDesc *desc, struct cudaExtent *extent, unsigned int *flags, cudaArray_t array)



Gets info about the specified cudaArray.

Returns in `*desc`, `*extent` and `*flags` respectively, the type, shape and flags of `array`.

Any of `*desc`, `*extent` and `*flags` may be specified as NULL.

See also

::cuArrayGetDescriptor, ::cuArray3DGetDescriptor

Note



Note

Note that this function may also return cudaErrorInitializationError, cudaErrorInsufficientDriver or cudaErrorNoDevice if this call tries to initialize internal CUDA RT state.

Note

Note that as specified by cudaStreamAddCallback no CUDA function may be called from callback. cudaErrorNotPermitted may, but is not guaranteed to, be returned as a diagnostic in such case.

Parameters


  * **desc** – - Returned array type

  * **extent** – - Returned array shape. 2D arrays will have depth of zero

  * **flags** – - Returned array flags

  * **array** – - The ::cudaArray to get info for


Returns


cudaSuccess, cudaErrorInvalidValue

__host__ cudaError_t cudaArrayGetMemoryRequirements(struct cudaArrayMemoryRequirements *memoryRequirements, cudaArray_t array, int device)



Returns the memory requirements of a CUDA array.

Returns the memory requirements of a CUDA array in `memoryRequirements` If the CUDA array is not allocated with flag cudaArrayDeferredMapping cudaErrorInvalidValue will be returned.

The returned value in cudaArrayMemoryRequirements::size represents the total size of the CUDA array. The returned value in cudaArrayMemoryRequirements::alignment represents the alignment necessary for mapping the CUDA array.

See also

cudaMipmappedArrayGetMemoryRequirements

Parameters


  * **memoryRequirements** – **[out]** \- Pointer to cudaArrayMemoryRequirements

  * **array** – **[in]** \- CUDA array to get the memory requirements of

  * **device** – **[in]** \- Device to get the memory requirements for


Returns


cudaSuccess cudaErrorInvalidValue

__host__ cudaError_t cudaArrayGetPlane(cudaArray_t *pPlaneArray, cudaArray_t hArray, unsigned int planeIdx)



Gets a CUDA array plane from a CUDA array.

Returns in `pPlaneArray` a CUDA array that represents a single format plane of the CUDA array `hArray`.

If `planeIdx` is greater than the maximum number of planes in this array or if the array does not have a multi-planar format e.g: cudaChannelFormatKindNV12, then cudaErrorInvalidValue is returned.

Note that if the `hArray` has format cudaChannelFormatKindNV12, then passing in 0 for `planeIdx` returns a CUDA array of the same size as `hArray` but with one 8-bit channel and cudaChannelFormatKindUnsigned as its format kind. If 1 is passed for `planeIdx`, then the returned CUDA array has half the height and width of `hArray` with two 8-bit channels and cudaChannelFormatKindUnsigned as its format kind.

See also

::cuArrayGetPlane

Note

Parameters


  * **pPlaneArray** – - Returned CUDA array referenced by the `planeIdx`

  * **hArray** – - CUDA array

  * **planeIdx** – - Plane index


Returns


cudaSuccess, cudaErrorInvalidValue cudaErrorInvalidResourceHandle

__host__ cudaError_t cudaArrayGetSparseProperties(struct cudaArraySparseProperties *sparseProperties, cudaArray_t array)



Returns the layout properties of a sparse CUDA array.

Returns the layout properties of a sparse CUDA array in `sparseProperties`. If the CUDA array is not allocated with flag cudaArraySparse cudaErrorInvalidValue will be returned.

If the returned value in cudaArraySparseProperties::flags contains cudaArraySparsePropertiesSingleMipTail, then cudaArraySparseProperties::miptailSize represents the total size of the array. Otherwise, it will be zero. Also, the returned value in cudaArraySparseProperties::miptailFirstLevel is always zero. Note that the `array` must have been allocated using cudaMallocArray or cudaMalloc3DArray. For CUDA arrays obtained using ::cudaMipmappedArrayGetLevel, cudaErrorInvalidValue will be returned. Instead, cudaMipmappedArrayGetSparseProperties must be used to obtain the sparse properties of the entire CUDA mipmapped array to which `array` belongs to.

See also

cudaMipmappedArrayGetSparseProperties, ::cuMemMapArrayAsync

Parameters


  * **sparseProperties** – **[out]** \- Pointer to return the cudaArraySparseProperties

  * **array** – **[in]** \- The CUDA array to get the sparse properties of


Returns


cudaSuccess cudaErrorInvalidValue

__host__ cudaError_t cudaFree(void *devPtr)



Frees memory on the device.

Frees the memory space pointed to by `devPtr`, which must have been returned by a previous call to one of the following memory allocation APIs - cudaMalloc(), cudaMallocPitch(), cudaMallocManaged(), cudaMallocAsync(), cudaMallocFromPoolAsync().

Note - This API will not perform any implicit synchronization when the pointer was allocated with cudaMallocAsync or cudaMallocFromPoolAsync. Callers must ensure that all accesses to these pointer have completed before invoking cudaFree. For best performance and memory reuse, users should use cudaFreeAsync to free memory allocated via the stream ordered memory allocator. For all other pointers, this API may perform implicit synchronization.

If cudaFree(`devPtr`) has already been called before, an error is returned. If `devPtr` is 0, no operation is performed. cudaFree() returns ::cudaErrorValue in case of failure.

The device version of cudaFree cannot be used with a `*devPtr` allocated using the host API, and vice versa.

See also
