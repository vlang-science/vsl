module la

import vsl.lapack

// den_solve_with_scratch solves `a * x = b` using LAPACK without allocating on the
// heap when `arena` has sufficient capacity.
@[direct_array_access]
pub fn den_solve_with_scratch(mut x []f64, a &Matrix[f64], b []f64, preserve_a bool, mut arena ScratchArena) ! {
	if a.m != a.n {
		return error('den_solve_with_scratch requires a square matrix, got ${a.m}x${a.n}')
	}
	if b.len != a.m || x.len != a.m {
		return error('den_solve_with_scratch dimension mismatch: a=${a.m}x${a.n}, b=${b.len}, x=${x.len}')
	}
	mark := arena.mark()
	defer {
		arena.rewind(mark)
	}
	for i in 0 .. x.len {
		x[i] = b[i]
	}
	mut ipiv := arena.alloc_int(a.m)!
	if preserve_a {
		mut a_work := arena.alloc_f64_uninit(a.data.len)!
		for i in 0 .. a.data.len {
			a_work[i] = a.data[i]
		}
		lapack.dgesv(a.m, 1, mut a_work, a.m, mut ipiv, mut x, 1)
		return
	}
	mut a_mut := unsafe { a }
	lapack.dgesv(a_mut.m, 1, mut a_mut.data, a_mut.m, mut ipiv, mut x, 1)
}

// den_solve solves dense linear system using LAPACK
//
//   Given:  a ⋅ x = b    find x   such that   x = a⁻¹ ⋅ b
//
pub fn den_solve(mut x []f64, a &Matrix[f64], b []f64, preserve_a bool) {
	mut a_ := unsafe { a }
	if preserve_a {
		a_ = Matrix.new[f64](a.m, a.n)
		a_.data = a.data.clone()
	}
	for i in 0 .. x.len {
		x[i] = b[i]
	}
	mut ipiv := []int{len: a_.m}
	lapack.dgesv(a_.m, 1, mut a_.data, a_.m, mut ipiv, mut x, 1)
}
