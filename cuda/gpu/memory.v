// Copyright (c) 2024-2026 VSL Contributors
// SPDX-License-Identifier: MIT
module gpu

import vsl.cuda

// CudaMemory is a helper for managing GPU device memory.
// It wraps cudaMalloc/cudaFree and provides upload/download methods.
// cuda_memory_new returns a reference, and every holder of that reference sees the
// pointer cleared by destroy() or free(). A copy of the struct itself (`*m`) is a
// separate value that is not cleared: do not make one.
@[heap]
pub struct CudaMemory[T] {
pub mut:
	ptr  voidptr
	size int
}

// cuda_memory_new allocates GPU memory for type T with count elements and returns
// a reference to its owner. A negative count, or one whose size in bytes does not
// fit in an int, is an error.
pub fn cuda_memory_new[T](count int) !&CudaMemory[T] {
	elem := i64(sizeof(T))
	if count < 0 || (elem > 0 && i64(count) > i64(max_int) / elem) {
		return error('cuda_memory_new: count ${count} is negative or too large')
	}
	mut ptr := unsafe { nil }
	size := int(sizeof(T)) * count
	status := C.cudaMalloc(&ptr, u64(size))
	if status != 0 {
		return error('cuda_memory_new: cudaMalloc failed with status ${status}')
	}
	return &CudaMemory[T]{
		ptr:  ptr
		size: size
	}
}

// upload copies data from host to device.
pub fn (mut m CudaMemory[T]) upload(data []T) ! {
	if data.len * int(sizeof(T)) > m.size {
		return error('CudaMemory.upload: data too large for allocated memory')
	}
	status := C.cudaMemcpy(m.ptr, data.data, u64(sizeof(T)) * u64(data.len),
		cuda.cuda_memcpy_host_to_device)
	if status != 0 {
		return error('CudaMemory.upload: cudaMemcpy host-to-device failed with status ${status}')
	}
}

// download copies data from device to host.
pub fn (mut m CudaMemory[T]) download(mut out []T) ! {
	if out.len * int(sizeof(T)) > m.size {
		return error('CudaMemory.download: output slice too large for allocated memory')
	}
	status := C.cudaMemcpy(out.data, m.ptr, u64(sizeof(T)) * u64(out.len), cuda.cuda_memcpy_device_to_host)
	if status != 0 {
		return error('CudaMemory.download: cudaMemcpy device-to-host failed with status ${status}')
	}
}

// destroy releases the GPU memory and returns an error when cudaFree fails.
// After a successful call the pointer is nil and the size is 0, so a second
// destroy() or free() does nothing.
pub fn (mut m CudaMemory[T]) destroy() ! {
	if m.ptr == unsafe { nil } {
		return
	}
	status := C.cudaFree(m.ptr)
	if status != 0 {
		return error('CudaMemory.destroy: cudaFree failed with status ${status}')
	}
	m.ptr = unsafe { nil }
	m.size = 0
}

// free releases the GPU memory. V does not let a free method return an error, so a
// cudaFree failure is dropped here; call destroy() to see it.
pub fn (mut m CudaMemory[T]) free() {
	m.destroy() or {}
}
