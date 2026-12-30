module main

import math
import time
import vsl.diff
import vsl.func
import vsl.la

fn build_nonsymmetric_grid(grid int) !(&la.CSRMatrix[f64], []f64) {
	n := grid * grid
	mut t := la.Triplet.new[f64](n, n, 5 * n)
	for r in 0 .. grid {
		for c in 0 .. grid {
			idx := r * grid + c
			t.put(idx, idx, 4.5)!
			if r > 0 {
				t.put(idx, idx - grid, -1.0)!
			}
			if r + 1 < grid {
				t.put(idx, idx + grid, -1.0)!
			}
			if c > 0 {
				t.put(idx, idx - 1, -0.85)!
			}
			if c + 1 < grid {
				t.put(idx, idx + 1, -1.15)!
			}
		}
	}
	a := t.to_csr()!
	mut exact := []f64{len: n}
	for i in 0 .. n {
		exact[i] = math.sin(f64(i + 1) * 0.1)
	}
	rhs := a.matvec(exact)!
	return a, rhs
}

fn bench_fn(x f64, _ []f64) f64 {
	return math.exp(-0.5 * x * x) + math.sin(x)
}

fn main() {
	// 1. Dense solve: allocating `den_solve` vs zero-alloc `den_solve_with_scratch`
	a := la.Matrix.deep2([
		[4.0, 1.0, 0.2, -0.5, 0.1, 0.0],
		[1.0, 5.0, 0.3, 0.1, -0.2, 0.1],
		[0.2, 0.3, 6.0, 0.4, 0.0, -0.1],
		[-0.5, 0.1, 0.4, 4.5, 0.2, 0.3],
		[0.1, -0.2, 0.0, 0.2, 5.5, -0.4],
		[0.0, 0.1, -0.1, 0.3, -0.4, 6.2],
	])
	b := [1.0, 2.0, -1.0, 0.5, 3.0, -2.0]
	mut x := []f64{len: 6}
	mut arena := la.ScratchArena.new(64, 16) or { panic(err) }

	// Warmup
	for _ in 0 .. 1000 {
		la.den_solve(mut x, a, b, true)
		la.den_solve_with_scratch(mut x, a, b, true, mut arena) or { panic(err) }
	}

	solve_iters := 100_000
	mut sw := time.new_stopwatch()
	mut acc := 0.0
	for _ in 0 .. solve_iters {
		la.den_solve(mut x, a, b, true)
		acc += x[0]
	}
	alloc_solve_ms := f64(sw.elapsed().nanoseconds()) / 1e6

	sw = time.new_stopwatch()
	for _ in 0 .. solve_iters {
		la.den_solve_with_scratch(mut x, a, b, true, mut arena) or { panic(err) }
		acc += x[0]
	}
	scratch_solve_ms := f64(sw.elapsed().nanoseconds()) / 1e6

	// 2. Small matrix-vector multiply: allocating vs `matrix_vector_mul_into`
	mut mv_out := []f64{len: 6}
	mv_iters := 500_000
	sw = time.new_stopwatch()
	for _ in 0 .. mv_iters {
		r := la.matrix_vector_mul(1.0, a, b)
		acc += r[0]
	}
	alloc_mv_ms := f64(sw.elapsed().nanoseconds()) / 1e6

	sw = time.new_stopwatch()
	for _ in 0 .. mv_iters {
		la.matrix_vector_mul_into(mut mv_out, 1.0, a, b)
		acc += mv_out[0]
	}
	inplace_mv_ms := f64(sw.elapsed().nanoseconds()) / 1e6

	// 3. CSR BiCGSTAB (32x32 = 1024-unknown nonsymmetric PDE)
	csr, rhs := build_nonsymmetric_grid(32) or { panic(err) }
	for _ in 0 .. 5 {
		_ = csr.preconditioned_bicgstab(rhs, 1e-10, 300) or { panic(err) }
	}
	bicg_iters := 50
	sw = time.new_stopwatch()
	for _ in 0 .. bicg_iters {
		res := csr.preconditioned_bicgstab(rhs, 1e-10, 300) or { panic(err) }
		acc += res.residual_norm
	}
	bicg_ms := f64(sw.elapsed().nanoseconds()) / 1e6

	// 4. Zero-alloc numerical differentiation (`diff.central`)
	f := func.Fn.new(f: bench_fn)
	for _ in 0 .. 1000 {
		d, _ := diff.central(f, 0.75)
		acc += d
	}
	diff_iters := 200_000
	sw = time.new_stopwatch()
	for i in 0 .. diff_iters {
		d, _ := diff.central(f, 0.25 + 0.000001 * f64(i & 1023))
		acc += d
	}
	diff_ms := f64(sw.elapsed().nanoseconds()) / 1e6

	if math.is_nan(acc) {
		panic('nan checksum')
	}
	println('{"den_solve_alloc_ms":${alloc_solve_ms:.3f},"den_solve_scratch_ms":${scratch_solve_ms:.3f},"den_solve_speedup":${alloc_solve_ms / scratch_solve_ms:.2f},"scratch_growth_count":${arena.growth_count()},"matvec_alloc_ms":${alloc_mv_ms:.3f},"matvec_inplace_ms":${inplace_mv_ms:.3f},"matvec_speedup":${alloc_mv_ms / inplace_mv_ms:.2f},"bicgstab_1024_50runs_ms":${bicg_ms:.3f},"diff_central_200k_ms":${diff_ms:.3f}}')
}
