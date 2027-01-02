module util

struct ArenaTestAccum {
mut:
	total f64
	sum   int
	ptr   voidptr
}

fn test_arena_workspace_bounded_reuse() {
	mut ws := ArenaWorkspace.new(32 * 1024)
	defer {
		ws.free()
	}
	mut acc := ArenaTestAccum{}
	mut first_cap := 0
	for iter in 0 .. 200 {
		ws.run(mut acc, fn (mut state ArenaTestAccum) {
			mut buf := []f64{len: 256}
			for i in 0 .. buf.len {
				buf[i] = f64(i) * 0.5
			}
			state.total += buf[255]
		})
		if iter == 0 {
			assert ws.used() > 0
			first_cap = ws.capacity()
		}
		ws.reset()
		assert ws.used() == 0
	}
	assert ws.capacity() == first_cap
	assert acc.total == 200.0 * 127.5
}

fn test_arena_workspace_temp_run_reclaims_memory() {
	mut ws := ArenaWorkspace.new(32 * 1024)
	defer {
		ws.free()
	}
	mut acc := ArenaTestAccum{}
	ws.run(mut acc, fn (mut state ArenaTestAccum) {
		persistent := []f64{len: 64, init: f64(index)}
		state.ptr = persistent.data
	})
	assert ws.owns(acc.ptr)
	baseline := ws.used()
	assert baseline > 0

	ws.temp_run(mut acc, fn (mut state ArenaTestAccum) {
		scratch := []f64{len: 512, init: f64(index)}
		state.total = scratch[511]
	})
	assert acc.total == 511.0
	assert ws.used() == baseline
}

fn test_with_arena_scratch() {
	mut acc := ArenaTestAccum{}
	with_arena_scratch(16 * 1024, mut acc, fn (mut state ArenaTestAccum) {
		tmp := []int{len: 128, init: index}
		for v in tmp {
			state.sum += v
		}
	})
	assert acc.sum == 127 * 128 / 2
}
