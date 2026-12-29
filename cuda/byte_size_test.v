// Copyright (c) 2024-2026 VSL Contributors
// SPDX-License-Identifier: MIT
module cuda

// checked_byte_size makes no device call, so these tests need no GPU.
fn test_checked_byte_size_returns_the_product_when_it_fits() ! {
	assert checked_byte_size(8, 3)! == 24
	assert checked_byte_size(8, 0)! == 0
	assert checked_byte_size(0, 5)! == 0
	assert checked_byte_size(1, max_int)! == max_int
	// The last count that fits, for two element sizes.
	assert checked_byte_size(8, max_int / 8)! == max_int / 8 * 8
	assert checked_byte_size(16, max_int / 16)! == max_int / 16 * 16
}

fn test_checked_byte_size_rejects_the_first_count_that_does_not_fit() {
	for elem in [2, 8, 16] {
		too_many := max_int / elem + 1
		if _ := checked_byte_size(elem, too_many) {
			assert false, 'expected ${too_many} elements of ${elem} bytes to be refused'
		} else {
			assert err.msg() == 'count ${too_many} is negative or too large'
		}
	}
}

fn test_checked_byte_size_rejects_a_negative_count() {
	if _ := checked_byte_size(8, -1) {
		assert false, 'expected a negative count to be refused'
	} else {
		assert err.msg() == 'count -1 is negative or too large'
	}
	// Also with an element size of 0, where the product would be 0.
	if _ := checked_byte_size(0, -1) {
		assert false, 'expected a negative count of empty elements to be refused'
	} else {
		assert err.msg() == 'count -1 is negative or too large'
	}
}

fn test_checked_byte_size_rejects_a_negative_element_size() {
	if _ := checked_byte_size(-8, 1) {
		assert false, 'expected a negative element size to be refused'
	} else {
		assert err.msg() == 'element size -8 is negative'
	}
}
