// Copyright (c) 2024-2026 VSL Contributors
// SPDX-License-Identifier: MIT
module cuda

// checked_byte_size returns the size in bytes of count elements of elem_size bytes each.
// A negative count, a negative elem_size, or a product that does not fit in an int is an
// error, so callers can pass the result to an allocator or a copy without it wrapping.
// The message names no caller: put the calling function's name in front of it.
pub fn checked_byte_size(elem_size int, count int) !int {
	if elem_size < 0 {
		return error('element size ${elem_size} is negative')
	}
	if count < 0 || (elem_size > 0 && count > max_int / elem_size) {
		return error('count ${count} is negative or too large')
	}
	return elem_size * count
}
