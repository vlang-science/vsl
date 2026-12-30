module la

import math
import os
import vsl.float.float64

const mismatched_into_probe_arg = '--vtest-mismatched-into-probe'

fn testsuite_begin() {
	if os.args.len != 2 || os.args[1] != mismatched_into_probe_arg {
		return
	}
	mut res := [0.0]
	u := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
	v := [10.0]
	vector_add_into(mut res, 1.0, u, 1.0, v)
	exit(0)
}

fn test_scratch_arena_mark_rewind_and_zero_growth() {
	mut arena := ScratchArena.new(32, 16)!
	assert arena.growth_count() == 0

	for iter in 0 .. 100 {
		m := arena.mark()
		mut a := arena.alloc_f64(12)!
		mut b := arena.alloc_f64_uninit(12)!
		mut idx := arena.alloc_int(8)!
		for i in 0 .. 12 {
			assert a[i] == 0.0
			a[i] = f64(iter + i)
			b[i] = f64(i) * 0.5
		}
		for i in 0 .. 8 {
			assert idx[i] == 0
			idx[i] = i
		}
		arena.rewind(m)
	}
	assert arena.growth_count() == 0
	assert arena.peak_f64() == 24
	assert arena.peak_int() == 8
}

fn test_scratch_arena_overflow_preserves_existing_slices_and_reset_promotes() {
	mut arena := ScratchArena.new(8, 2)!
	mut first := arena.alloc_f64(6)!
	for i in 0 .. 6 {
		first[i] = f64(i + 10)
	}
	// Trigger overflow slab without invalidating `first`.
	mut second := arena.alloc_f64(10)!
	for i in 0 .. 10 {
		second[i] = f64(i + 100)
	}
	assert arena.growth_count() == 1
	for i in 0 .. 6 {
		assert first[i] == f64(i + 10)
	}

	arena.reset()
	growth_before := arena.growth_count()
	// Primary slab was promoted to peak (16), so subsequent cycles stay zero-growth.
	for _ in 0 .. 10 {
		m := arena.mark()
		_ = arena.alloc_f64(6)!
		_ = arena.alloc_f64(10)!
		arena.rewind(m)
	}
	assert arena.growth_count() == growth_before
}

fn test_scratch_arena_rejects_negative_sizes() {
	if _ := ScratchArena.new(-1, 4) {
		assert false, 'expected negative capacity to fail'
	}
	mut arena := ScratchArena.new(4, 4)!
	if _ := arena.alloc_f64(-1) {
		assert false, 'expected negative f64 alloc to fail'
	}
	if _ := arena.alloc_int(-1) {
		assert false, 'expected negative int alloc to fail'
	}
}

fn test_den_solve_with_scratch_matches_den_solve_with_zero_growth() {
	a := Matrix.deep2([
		[2.0, 0.0, 0.0, -5.6],
		[0.0, 3.0, 0.0, 1.2],
		[0.0, 0.0, 4.0, 4.5],
		[2.0, -5.0, 1.3, 0.2],
	])
	b := [1.0, 2.0, 3.0, 4.0]
	mut expected := []f64{len: 4}
	den_solve(mut expected, a, b, true)

	mut arena := ScratchArena.new(32, 8)!
	mut actual := []f64{len: 4}
	for _ in 0 .. 50 {
		den_solve_with_scratch(mut actual, a, b, true, mut arena)!
		assert float64.arrays_tolerance(actual, expected, 1e-12)
	}
	assert arena.growth_count() == 0
}

fn test_in_place_vector_and_matrix_kernels_match_allocating_paths() {
	for n in [1, 3, 4, 7, 8, 17, 64] {
		mut u := []f64{len: n}
		mut v := []f64{len: n}
		for i in 0 .. n {
			u[i] = f64(i + 1) * 0.25
			v[i] = f64(n - i) * 0.5
		}
		mut out := []f64{len: n}
		vector_add_into(mut out, 2.5, u, -1.5, v)
		expected_add := vector_add(2.5, u, -1.5, v)
		assert float64.arrays_tolerance(out, expected_add, 1e-12)

		mut dot_ref := 0.0
		for i in 0 .. n {
			dot_ref += u[i] * v[i]
		}
		assert math.abs(vector_dot(u, v) - dot_ref) < 1e-11
	}

	a := Matrix.deep2([
		[1.5, -2.0, 3.0, 0.5, 1.0],
		[0.0, 4.0, -1.0, 2.5, -0.5],
		[2.0, 1.0, 0.5, -3.0, 4.0],
	])
	u := [1.0, -1.0, 2.0, 0.5, -2.0]
	mut mv_out := []f64{len: 3}
	matrix_vector_mul_into(mut mv_out, 1.5, a, u)
	assert float64.arrays_tolerance(mv_out, matrix_vector_mul(1.5, a, u), 1e-12)

	u_tr := [1.0, -2.0, 0.5]
	mut mtr_out := []f64{len: 5}
	matrix_tr_vector_mul_into(mut mtr_out, 2.0, a, u_tr)
	assert float64.arrays_tolerance(mtr_out, matrix_tr_vector_mul(2.0, a, u_tr), 1e-12)
}

fn test_csr_bicgstab_and_jacobi_on_2d_grid_system() {
	grid := 6
	n := grid * grid
	mut triplet := Triplet.new[f64](n, n, 5 * n)
	for r in 0 .. grid {
		for c in 0 .. grid {
			idx := r * grid + c
			triplet.put(idx, idx, 5.0)!
			if r > 0 {
				triplet.put(idx, idx - grid, -1.0)!
			}
			if r + 1 < grid {
				triplet.put(idx, idx + grid, -1.0)!
			}
			if c > 0 {
				triplet.put(idx, idx - 1, -0.8)!
			}
			if c + 1 < grid {
				triplet.put(idx, idx + 1, -1.2)!
			}
		}
	}
	a := triplet.to_csr()!
	mut exact := []f64{len: n}
	for i in 0 .. n {
		exact[i] = math.sin(f64(i + 1) * 0.2)
	}
	rhs := a.matvec(exact)!

	bicg := a.preconditioned_bicgstab(rhs, 1e-11, 200)!
	assert bicg.converged
	assert vector_norm_diff(bicg.x, exact) < 1e-9

	jac := a.jacobi_solve(rhs, 1e-10, 500)!
	assert jac.converged
	assert vector_norm_diff(jac.x, exact) < 1e-8
}

fn test_scratch_arena_multiple_overflow_allocations_track_cumulative_peak() {
	mut arena := ScratchArena.new(4, 2)!
	_ = arena.alloc_f64(10)!
	_ = arena.alloc_f64(10)!
	_ = arena.alloc_f64(3)!
	assert arena.peak_f64() >= 23, 'expected cumulative overflow peak >= 23, got ${arena.peak_f64()}'

	arena.reset()
	growth_before := arena.growth_count()
	_ = arena.alloc_f64(10)!
	_ = arena.alloc_f64(10)!
	_ = arena.alloc_f64(3)!
	assert arena.growth_count() == growth_before, 'expected zero overflow growth after reset() for identical multi-overflow frame'
}

fn test_into_helpers_reject_mismatched_slice_lengths() {
	res := os.exec([os.executable(), mismatched_into_probe_arg])
	assert res.exit_code != 0, 'vector_add_into silently accepted mismatched slice lengths without panicking'
}
