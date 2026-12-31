module la

import math

fn approx_eq(a f64, b f64, tol f64) bool {
	if math.is_nan(a) && math.is_nan(b) {
		return true
	}
	diff := math.abs(a - b)
	scale := math.max(1.0, math.max(math.abs(a), math.abs(b)))
	return diff <= tol * scale
}

fn ref_dot(u []f64, v []f64) f64 {
	mut s := 0.0
	for i in 0 .. u.len {
		s += u[i] * v[i]
	}
	return s
}

fn test_dot_fast_edge_and_accuracy() {
	for n in [0, 1, 2, 3, 4, 5, 7, 13, 64, 257] {
		mut u := []f64{len: n}
		mut v := []f64{len: n}
		for i in 0 .. n {
			u[i] = f64(i + 1) * 0.25 - 3.5
			v[i] = f64((i * 7) % 19) * 0.125 - 1.0
		}
		got := dot_fast(u, v)
		want := ref_dot(u, v)
		assert approx_eq(got, want, 1e-12), 'n=${n}: got=${got} want=${want}'
	}
	assert math.is_nan(dot_fast([1.0, math.nan(), 3.0], [1.0, 2.0, 3.0]))
	assert dot_fast([0.0, 0.0, 0.0], [5.0, -7.0, 9.0]) == 0.0
}

fn test_axpy_fast_edge_and_accuracy() {
	for n in [0, 1, 2, 3, 4, 5, 11, 257] {
		mut x := []f64{len: n}
		mut y := []f64{len: n}
		mut ref_y := []f64{len: n}
		for i in 0 .. n {
			x[i] = f64(i) * 0.5 - 2.0
			y[i] = f64(i) * 1.25 + 1.0
			ref_y[i] = y[i] + 2.5 * x[i]
		}
		axpy_fast(2.5, x, mut y)
		for i in 0 .. n {
			assert approx_eq(y[i], ref_y[i], 1e-13)
		}
	}
	mut y0 := [1.0, 2.0, 3.0]
	axpy_fast(0.0, [10.0, 20.0, 30.0], mut y0)
	assert y0 == [1.0, 2.0, 3.0]
}

fn test_nrm2_fast_normal_and_extreme() {
	assert nrm2_fast([]) == 0.0
	assert nrm2_fast([0.0, 0.0, 0.0, 0.0, 0.0]) == 0.0
	assert approx_eq(nrm2_fast([-5.0]), 5.0, 1e-15)
	assert approx_eq(nrm2_fast([3.0, 4.0]), 5.0, 1e-15)
	for n in [1, 2, 3, 4, 5, 7, 13, 129] {
		mut x := []f64{len: n}
		mut ssq := 0.0
		for i in 0 .. n {
			v := f64(i + 1) * 0.3 - 1.7
			x[i] = v
			ssq += v * v
		}
		assert approx_eq(nrm2_fast(x), math.sqrt(ssq), 1e-12)
	}
	// Overflow safety: 3e200, 4e200 -> 5e200
	assert approx_eq(nrm2_fast([3.0e200, 4.0e200]), 5.0e200, 1e-13)
	// Underflow safety: 3e-200, 4e-200 -> 5e-200
	assert approx_eq(nrm2_fast([3.0e-200, 4.0e-200]), 5.0e-200, 1e-13)
	// NaN and Inf propagation
	assert math.is_nan(nrm2_fast([1.0, math.nan(), 2.0]))
	assert math.is_inf(nrm2_fast([1.0, math.inf(1), 2.0]), 1)
}

fn test_inplace_elementwise_and_aliasing() {
	for n in [0, 1, 2, 3, 4, 5, 9, 65] {
		mut a := []f64{len: n}
		mut b := []f64{len: n}
		mut c := []f64{len: n}
		mut out := []f64{len: n}
		for i in 0 .. n {
			a[i] = f64(i) * 0.5 + 1.0
			b[i] = f64(i) * 0.25 - 2.0
			c[i] = f64(i) * 1.5
		}
		add_inplace(mut out, a, b)
		for i in 0 .. n {
			assert approx_eq(out[i], a[i] + b[i], 1e-14)
		}
		mul_inplace(mut out, a, b)
		for i in 0 .. n {
			assert approx_eq(out[i], a[i] * b[i], 1e-14)
		}
		fma_inplace(mut out, a, b, c)
		for i in 0 .. n {
			assert approx_eq(out[i], a[i] * b[i] + c[i], 1e-14)
		}
		// Aliasing out with a
		mut a_alias := a.clone()
		add_inplace(mut a_alias, a_alias, b)
		for i in 0 .. n {
			assert approx_eq(a_alias[i], a[i] + b[i], 1e-14)
		}
		mut fma_alias := a.clone()
		fma_inplace(mut fma_alias, fma_alias, b, c)
		for i in 0 .. n {
			assert approx_eq(fma_alias[i], a[i] * b[i] + c[i], 1e-14)
		}
	}
}

fn test_matvec_fast_and_gemm_tiled() {
	shapes := [
		[1, 1, 1],
		[3, 5, 7],
		[17, 13, 19],
		[65, 67, 63],
	]
	for sh in shapes {
		m, k, n := sh[0], sh[1], sh[2]
		mut a := Matrix.new[f64](m, k)
		mut b := Matrix.new[f64](k, n)
		mut x := []f64{len: k}
		mut y := []f64{len: m}
		for i in 0 .. m {
			for p in 0 .. k {
				a.set(i, p, f64((i * 11 + p * 3) % 17) * 0.25 - 2.0)
			}
		}
		for p in 0 .. k {
			x[p] = f64((p * 5) % 13) * 0.5 - 1.5
			for j in 0 .. n {
				b.set(p, j, f64((p * 7 + j * 13) % 19) * 0.2 - 1.8)
			}
		}
		matvec_fast(mut y, a, x)
		for i in 0 .. m {
			mut ref_sum := 0.0
			for p in 0 .. k {
				ref_sum += a.get(i, p) * x[p]
			}
			assert approx_eq(y[i], ref_sum, 1e-11), 'matvec m=${m} k=${k} i=${i}'
		}

		// Test beta = 0
		mut c := Matrix.new[f64](m, n)
		gemm_tiled(mut c, 1.5, a, b, 0.0)
		for i in 0 .. m {
			for j in 0 .. n {
				mut ref_sum := 0.0
				for p in 0 .. k {
					ref_sum += a.get(i, p) * b.get(p, j)
				}
				assert approx_eq(c.get(i, j), 1.5 * ref_sum, 1e-11), 'gemm beta=0 shape=${m}x${k}x${n}'
			}
		}
		// Test beta != 0 accumulation
		mut c_prev := c.clone()
		gemm_tiled(mut c, -0.5, a, b, 2.0)
		for i in 0 .. m {
			for j in 0 .. n {
				mut ref_sum := 0.0
				for p in 0 .. k {
					ref_sum += a.get(i, p) * b.get(p, j)
				}
				want := 2.0 * c_prev.get(i, j) - 0.5 * ref_sum
				assert approx_eq(c.get(i, j), want, 1e-11), 'gemm beta=2 shape=${m}x${k}x${n}'
			}
		}
	}
}
