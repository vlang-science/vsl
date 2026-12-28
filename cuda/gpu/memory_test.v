module gpu

import os

// The tests that touch the device run only with VSL_TEST_CUDA=1. The module needs the
// CUDA headers and libraries to build, with or without -d cuda.
fn test_cuda_memory_round_trips_host_data_and_destroy_reports_success() ! {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	mut m := cuda_memory_new[f64](4)!
	assert m.size == 4 * int(sizeof(f64))
	want := [1.5, -2.0, 3.25, 4.0]
	m.upload(want)!
	mut got := []f64{len: 4}
	m.download(mut got)!
	assert got == want
	m.destroy()!
}

fn test_cuda_memory_rejects_data_larger_than_the_allocation() ! {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	mut m := cuda_memory_new[f64](2)!
	defer {
		m.free()
	}
	// The size check must refuse these before the device is asked: the device also fails
	// an oversized copy, so the message says which of the two refused.
	if _ := m.upload([1.0, 2.0, 3.0]) {
		assert false, 'expected an upload larger than the allocation to fail'
	} else {
		assert err.msg() == 'CudaMemory.upload: data too large for allocated memory'
	}
	mut out := []f64{len: 3}
	if _ := m.download(mut out) {
		assert false, 'expected a download larger than the allocation to fail'
	} else {
		assert err.msg() == 'CudaMemory.download: output slice too large for allocated memory'
	}
}

fn test_cuda_memory_free_and_destroy_accept_a_nil_pointer() ! {
	mut m := CudaMemory[f64]{}
	m.free()
	m.destroy()!
}

fn test_cuda_memory_new_reports_a_failed_allocation() {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	if _ := cuda_memory_new[f64](-1) {
		assert false, 'expected an allocation of a negative count to fail'
	} else {
		assert err.msg().starts_with('cuda_memory_new: cudaMalloc failed with status ')
	}
}

fn test_cuda_memory_destroy_clears_the_pointer_so_a_second_release_does_nothing() ! {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	mut m := cuda_memory_new[f64](2)!
	m.destroy()!
	assert isnil(m.ptr)
	assert m.size == 0
	m.destroy()!
	m.free()
	if _ := m.upload([1.0]) {
		assert false, 'expected an upload after destroy to fail'
	} else {
		assert err.msg() == 'CudaMemory.upload: data too large for allocated memory'
	}
}

fn test_cuda_memory_destroy_is_seen_through_every_reference() ! {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	mut a := cuda_memory_new[f64](2)!
	mut b := a
	a.destroy()!
	assert isnil(b.ptr), 'the second reference must see the cleared pointer'
	assert b.size == 0
	b.destroy()!
}

// Runs last: every call on `bad` hands the device a pointer it never allocated.
fn test_cuda_memory_reports_device_failures() ! {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	// A real allocation first, so that the failures below come from the pointer and
	// not from a device that was never set up.
	mut ok := cuda_memory_new[f64](1)!
	defer {
		ok.free()
	}
	mut bad := CudaMemory[f64]{
		ptr:  voidptr(usize(16))
		size: 16
	}
	if _ := bad.upload([1.0, 2.0]) {
		assert false, 'expected an upload to a pointer the device does not own to fail'
	} else {
		assert err.msg().starts_with('CudaMemory.upload: cudaMemcpy host-to-device failed with status ')
	}
	mut out := []f64{len: 2}
	if _ := bad.download(mut out) {
		assert false, 'expected a download from a pointer the device does not own to fail'
	} else {
		assert err.msg().starts_with('CudaMemory.download: cudaMemcpy device-to-host failed with status ')
	}
	if _ := bad.destroy() {
		assert false, 'expected freeing a pointer the device does not own to fail'
	} else {
		assert err.msg().starts_with('CudaMemory.destroy: cudaFree failed with status ')
	}
	assert !isnil(bad.ptr), 'a failed destroy must keep the pointer'
	// The device still works after the refused calls.
	ok.upload([7.5])!
	mut back := []f64{len: 1}
	ok.download(mut back)!
	assert back == [7.5]
}
