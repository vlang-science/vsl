module gpu

import os

// The tests that touch the device run only with VSL_TEST_CUDA=1. The module needs the
// CUDA libraries to build, with or without -d cuda, and on Windows the CUDA headers too.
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

fn test_cuda_memory_new_rejects_a_negative_count() {
	if _ := cuda_memory_new[f64](-1) {
		assert false, 'expected an allocation of a negative count to fail'
	} else {
		assert err.msg() == 'cuda_memory_new: count -1 is negative or too large'
	}
}

fn test_cuda_memory_new_rejects_a_count_whose_byte_size_overflows() {
	// 8 bytes each: one element more than fits in an int.
	too_many := max_int / int(sizeof(f64)) + 1
	if _ := cuda_memory_new[f64](too_many) {
		assert false, 'expected a count whose byte size overflows to fail'
	} else {
		assert err.msg() == 'cuda_memory_new: count ${too_many} is negative or too large'
	}
}

struct NoBytes {}

// A struct without fields has size 0 with gcc and clang and size 1 with tcc and MSVC,
// so the expected size is written with sizeof.
fn test_cuda_memory_new_accepts_a_zero_count_and_a_type_without_fields() ! {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	mut none_ := cuda_memory_new[f64](0)!
	assert none_.size == 0
	none_.destroy()!
	mut empty := cuda_memory_new[NoBytes](3)!
	assert empty.size == 3 * int(sizeof(NoBytes))
	empty.destroy()!
}

fn test_cuda_memory_new_reports_a_failed_allocation() {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	// 8 TiB: a valid count that no device can hold.
	if _ := cuda_memory_new[f64](1 << 40) {
		assert false, 'expected an allocation larger than the device to fail'
	} else {
		assert err.msg().starts_with('cuda_memory_new: cudaMalloc failed with status ')
	}
}

fn test_cuda_memory_new_lets_the_largest_count_that_fits_reach_the_device() {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	// The last count whose byte size fits in an int: the count check must let it
	// through, so the message is the one for a refusal by cudaMalloc.
	largest := max_int / int(sizeof(f64))
	if _ := cuda_memory_new[f64](largest) {
		assert false, 'expected an allocation of nearly max_int bytes to fail on the device'
	} else {
		assert err.msg().starts_with('cuda_memory_new: cudaMalloc failed with status ')
	}
}

struct TwoWords {
	a u64
	b u64
}

// The limit depends on the element size, so it is tested with sizes other than 8 too.
fn test_cuda_memory_new_rejects_a_count_too_large_for_16_byte_elements() {
	too_many := max_int / int(sizeof(TwoWords)) + 1
	if _ := cuda_memory_new[TwoWords](too_many) {
		assert false, 'expected a count whose byte size overflows to fail'
	} else {
		assert err.msg() == 'cuda_memory_new: count ${too_many} is negative or too large'
	}
}

fn test_cuda_memory_new_lets_the_largest_count_of_1_byte_elements_reach_the_device() {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	if _ := cuda_memory_new[u8](max_int) {
		assert false, 'expected an allocation of max_int bytes to fail on the device'
	} else {
		assert err.msg().starts_with('cuda_memory_new: cudaMalloc failed with status ')
	}
}

fn test_cuda_memory_free_releases_a_live_allocation() ! {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	mut m := cuda_memory_new[f64](2)!
	m.free()
	assert isnil(m.ptr), 'free must release the memory and clear the pointer'
	assert m.size == 0
}

// cudaFree documents an error for a pointer it has already freed, so a second handle
// made from the same pointer gives destroy() a failure to report and free() one to drop.
fn test_cuda_memory_destroy_reports_a_failed_free_and_free_drops_it() ! {
	if os.getenv('VSL_TEST_CUDA') != '1' {
		return
	}
	mut m := cuda_memory_new[f64](2)!
	mut stale := CudaMemory[f64]{
		ptr:  m.ptr
		size: m.size
	}
	m.destroy()!
	if _ := stale.destroy() {
		assert false, 'expected freeing an already freed pointer to fail'
	} else {
		assert err.msg().starts_with('CudaMemory.destroy: cudaFree failed with status ')
	}
	assert !isnil(stale.ptr), 'a failed destroy must keep the pointer'
	stale.free()
	assert !isnil(stale.ptr), 'free drops the failure and keeps the pointer too'
	// The device still works after the refused calls.
	mut ok := cuda_memory_new[f64](1)!
	ok.upload([7.5])!
	mut back := []f64{len: 1}
	ok.download(mut back)!
	assert back == [7.5]
	ok.destroy()!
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

// Runs last, and only with VSL_TEST_CUDA_UNOWNED_POINTER=1 as well: every call on `bad`
// hands the device a pointer it never allocated. The CUDA headers do not say what
// cudaMemcpy does with such a pointer, so the test has its own switch: it returned an
// error on CUDA 12.9 on Windows. The GPU step of ci.yml sets the variable, but that
// step runs only on a manual dispatch, on a runner that has a GPU.
fn test_cuda_memory_reports_device_failures() ! {
	if os.getenv('VSL_TEST_CUDA') != '1' || os.getenv('VSL_TEST_CUDA_UNOWNED_POINTER') != '1' {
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
