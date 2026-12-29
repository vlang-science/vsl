// Copyright (c) 2024-2026 VSL Contributors
// SPDX-License-Identifier: MIT
module compute

// Every function here that turns an element count into a byte size refuses a count
// that is negative or whose size does not fit in an int. The refusal comes before
// any device call, so these tests need no GPU.

const first_f64_count_that_does_not_fit = max_int / int(sizeof(f64)) + 1

fn test_gpu_buf_f64_new_rejects_a_count_that_does_not_fit() {
	for count in [-1, first_f64_count_that_does_not_fit, 1 << 61] {
		if _ := gpu_buf_f64_new(count) {
			assert false, 'expected count ${count} to be refused'
		} else {
			assert err.msg() == 'gpu_buf_f64_new: count ${count} is negative or too large'
		}
	}
}

fn test_gpu_buf_f64_from_pool_rejects_a_count_that_does_not_fit() {
	for count in [-1, first_f64_count_that_does_not_fit] {
		if _ := gpu_buf_f64_from_pool(unsafe { nil }, count) {
			assert false, 'expected count ${count} to be refused'
		} else {
			assert err.msg() == 'gpu_buf_f64_from_pool: count ${count} is negative or too large'
		}
	}
}

fn test_gpu_buf_f64_ensure_rejects_a_count_that_does_not_fit() {
	for count in [-1, first_f64_count_that_does_not_fit] {
		// Not a device pointer: a refused count must return before the buffer is touched.
		mut buf := GpuBufF64{
			ptr:   voidptr(usize(8))
			bytes: 8
		}
		buf.ensure(count) or {
			assert err.msg() == 'gpu_buf_f64_ensure: count ${count} is negative or too large'
			assert buf.ptr == voidptr(usize(8))
			assert buf.bytes == 8
			continue
		}
		assert false, 'expected count ${count} to be refused'
	}
}

fn test_gpu_buf_f64_copy_rejects_a_count_that_does_not_fit() {
	for count in [-1, first_f64_count_that_does_not_fit] {
		mut dst := GpuBufF64{}
		src := GpuBufF64{}
		gpu_buf_f64_copy(mut dst, &src, count) or {
			assert err.msg() == 'gpu_buf_f64_copy: count ${count} is negative or too large'
			continue
		}
		assert false, 'expected count ${count} to be refused'
	}
}

fn test_gpu_buf_new_rejects_a_count_that_does_not_fit_its_element_size() {
	if _ := gpu_buf_new[f64](first_f64_count_that_does_not_fit) {
		assert false, 'expected the f64 count to be refused'
	} else {
		assert err.msg() == 'gpu_buf_new: count ${first_f64_count_that_does_not_fit} is negative or too large'
	}
	if _ := gpu_buf_new[i8](-1) {
		assert false, 'expected a negative count to be refused'
	} else {
		assert err.msg() == 'gpu_buf_new: count -1 is negative or too large'
	}
}

fn test_gpu_buf_from_pool_rejects_a_count_that_does_not_fit_its_element_size() {
	too_many_i32 := max_int / int(sizeof(i32)) + 1
	if _ := gpu_buf_from_pool[i32](unsafe { nil }, too_many_i32) {
		assert false, 'expected the i32 count to be refused'
	} else {
		assert err.msg() == 'gpu_buf_from_pool: count ${too_many_i32} is negative or too large'
	}
	if _ := gpu_buf_from_pool[f64](unsafe { nil }, -1) {
		assert false, 'expected a negative count to be refused'
	} else {
		assert err.msg() == 'gpu_buf_from_pool: count -1 is negative or too large'
	}
}

// The limit follows the element size: a count that one-byte elements can hold is not
// refused by the count check, so the failure is the allocator's (no device has that much).
fn test_gpu_buf_new_lets_a_count_that_fits_one_byte_elements_reach_the_allocator() {
	if _ := gpu_buf_new[i8](first_f64_count_that_does_not_fit) {
		assert false, 'expected an allocation of over a billion gigabytes to fail'
	} else {
		assert err.msg().starts_with('gpu_buf_new: cudaMalloc failed (status ')
	}
	if _ := gpu_buf_from_pool[i8](unsafe { nil }, first_f64_count_that_does_not_fit) {
		assert false, 'expected an allocation of over a billion gigabytes to fail'
	} else {
		assert err.msg().starts_with('gpu_buf_new: cudaMalloc failed (status ')
	}
}
