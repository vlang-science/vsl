module la

// ScratchMark captures the watermarks of a ScratchArena so temporary vector
// and index allocations can be rewound in O(1) without freeing the primary slab.
pub struct ScratchMark {
	f64_wm         int
	int_wm         int
	f64_frame_used int
	int_frame_used int
	overflow_f64   int
	overflow_int   int
}

// ScratchArena is a Blood-inspired watermarked bump arena for linear algebra
// working buffers. Pre-allocated primary slabs serve hot-loop slices in O(1)
// with zero heap allocations; unexpected spikes chain overflow slabs instead
// of reallocating active slices, and `reset` promotes peak usage into the
// primary slab on the next frame.
pub struct ScratchArena {
mut:
	f64_buf        []f64
	int_buf        []int
	f64_wm         int
	int_wm         int
	f64_frame_used int
	int_frame_used int
	f64_peak       int
	int_peak       int
	overflow_f64   [][]f64
	overflow_int   [][]int
	growth_count   int
}

// ScratchArena.new allocates a scratch arena with initial `f64` and `int`
// capacities.
pub fn ScratchArena.new(f64_cap int, int_cap int) !ScratchArena {
	if f64_cap < 0 || int_cap < 0 {
		return error('ScratchArena capacities must be non-negative')
	}
	return ScratchArena{
		f64_buf: if f64_cap > 0 { []f64{len: f64_cap} } else { []f64{} }
		int_buf: if int_cap > 0 { []int{len: int_cap} } else { []int{} }
	}
}

// mark saves the current arena watermarks for a matching `rewind` call.
@[inline]
pub fn (s &ScratchArena) mark() ScratchMark {
	return ScratchMark{
		f64_wm:         s.f64_wm
		int_wm:         s.int_wm
		f64_frame_used: s.f64_frame_used
		int_frame_used: s.int_frame_used
		overflow_f64:   s.overflow_f64.len
		overflow_int:   s.overflow_int.len
	}
}

// rewind restores the arena watermarks to `m` in O(1) without releasing the
// primary slabs.
@[inline]
pub fn (mut s ScratchArena) rewind(m ScratchMark) {
	if m.f64_wm >= 0 && m.f64_wm <= s.f64_wm {
		s.f64_wm = m.f64_wm
	}
	if m.int_wm >= 0 && m.int_wm <= s.int_wm {
		s.int_wm = m.int_wm
	}
	if m.f64_frame_used >= 0 && m.f64_frame_used <= s.f64_frame_used {
		s.f64_frame_used = m.f64_frame_used
	}
	if m.int_frame_used >= 0 && m.int_frame_used <= s.int_frame_used {
		s.int_frame_used = m.int_frame_used
	}
	if m.overflow_f64 >= 0 && m.overflow_f64 < s.overflow_f64.len {
		s.overflow_f64.trim(m.overflow_f64)
	}
	if m.overflow_int >= 0 && m.overflow_int < s.overflow_int.len {
		s.overflow_int.trim(m.overflow_int)
	}
}

// reset rewinds all watermarks to zero and promotes any overflow peak into the
// primary slabs so subsequent iterations remain zero-allocation.
pub fn (mut s ScratchArena) reset() {
	if s.f64_peak > s.f64_buf.len {
		s.f64_buf = []f64{len: s.f64_peak}
	}
	if s.int_peak > s.int_buf.len {
		s.int_buf = []int{len: s.int_peak}
	}
	s.f64_wm = 0
	s.int_wm = 0
	s.f64_frame_used = 0
	s.int_frame_used = 0
	s.overflow_f64.clear()
	s.overflow_int.clear()
}

// alloc_f64 returns a zero-initialized `[]f64` slice of length `count` from the
// arena. When `count` fits in the primary slab, no heap allocation occurs.
@[direct_array_access; inline]
pub fn (mut s ScratchArena) alloc_f64(count int) ![]f64 {
	if count < 0 {
		return error('ScratchArena.alloc_f64 count must be non-negative')
	}
	if count == 0 {
		return []f64{}
	}
	s.f64_frame_used += count
	if s.f64_frame_used > s.f64_peak {
		s.f64_peak = s.f64_frame_used
	}
	if s.f64_wm + count <= s.f64_buf.len {
		start := s.f64_wm
		end := start + count
		s.f64_wm = end
		for i in start .. end {
			s.f64_buf[i] = 0.0
		}
		return s.f64_buf[start..end]
	}
	// Overflow slab path: chain a dedicated slab so earlier primary-slab slices stay valid.
	s.growth_count++
	s.overflow_f64 << []f64{len: count}
	return s.overflow_f64[s.overflow_f64.len - 1]
}

// alloc_f64_uninit returns an `[]f64` slice of length `count` without clearing
// entries when the caller will overwrite every element immediately.
@[inline]
pub fn (mut s ScratchArena) alloc_f64_uninit(count int) ![]f64 {
	if count < 0 {
		return error('ScratchArena.alloc_f64_uninit count must be non-negative')
	}
	if count == 0 {
		return []f64{}
	}
	s.f64_frame_used += count
	if s.f64_frame_used > s.f64_peak {
		s.f64_peak = s.f64_frame_used
	}
	if s.f64_wm + count <= s.f64_buf.len {
		start := s.f64_wm
		end := start + count
		s.f64_wm = end
		return s.f64_buf[start..end]
	}
	s.growth_count++
	s.overflow_f64 << []f64{len: count}
	return s.overflow_f64[s.overflow_f64.len - 1]
}

// alloc_int returns a zero-initialized `[]int` slice of length `count` from the
// arena. When `count` fits in the primary slab, no heap allocation occurs.
@[direct_array_access; inline]
pub fn (mut s ScratchArena) alloc_int(count int) ![]int {
	if count < 0 {
		return error('ScratchArena.alloc_int count must be non-negative')
	}
	if count == 0 {
		return []int{}
	}
	s.int_frame_used += count
	if s.int_frame_used > s.int_peak {
		s.int_peak = s.int_frame_used
	}
	if s.int_wm + count <= s.int_buf.len {
		start := s.int_wm
		end := start + count
		s.int_wm = end
		for i in start .. end {
			s.int_buf[i] = 0
		}
		return s.int_buf[start..end]
	}
	s.growth_count++
	s.overflow_int << []int{len: count}
	return s.overflow_int[s.overflow_int.len - 1]
}

// peak_f64 returns the peak `f64` element watermark observed by this arena.
pub fn (s &ScratchArena) peak_f64() int {
	return s.f64_peak
}

// peak_int returns the peak `int` element watermark observed by this arena.
pub fn (s &ScratchArena) peak_int() int {
	return s.int_peak
}

// growth_count returns the number of overflow slab allocations triggered when the
// primary slabs were exceeded.
pub fn (s &ScratchArena) growth_count() int {
	return s.growth_count
}
