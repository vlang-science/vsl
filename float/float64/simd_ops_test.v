module float64

import math

fn simd_test_vec(n int, seed u64) []f64 {
	mut out := []f64{len: n}
	mut s := seed
	for i in 0 .. n {
		s = s * 6364136223846793005 + 1442695040888963407
		out[i] = f64(i64(s >> 33) - 0x4000_0000) / f64(0x2000_0000)
	}
	return out
}

fn test_simd_axpy_and_scal_matches_scalar_across_lengths() {
	lengths := [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129]
	alphas := [-2.75, 0.0, 1.0, 3.125]
	for n in lengths {
		x := simd_test_vec(n, u64(101 + n))
		y0 := simd_test_vec(n, u64(202 + n))
		for alpha in alphas {
			mut y_simd := y0.clone()
			mut y_ref := y0.clone()
			axpy_unitary(alpha, x, mut y_simd)
			for i in 0 .. n {
				y_ref[i] += alpha * x[i]
				assert math.abs(y_simd[i] - y_ref[i]) <= 1e-13
			}

			mut dst_simd := []f64{len: n}
			axpy_unitary_to(mut dst_simd, alpha, x, y0)
			for i in 0 .. n {
				assert math.abs(dst_simd[i] - y_ref[i]) <= 1e-13
			}

			// Verify in-place aliasing where dst aliases y (used by gemv_t).
			mut aliased := y0.clone()
			axpy_unitary_to(mut aliased, alpha, x, aliased)
			for i in 0 .. n {
				assert math.abs(aliased[i] - y_ref[i]) <= 1e-13
			}

			mut sx_simd := x.clone()
			scal_unitary(alpha, mut sx_simd)
			mut sx_to := []f64{len: n}
			scal_unitary_to(mut sx_to, alpha, x)
			for i in 0 .. n {
				want := alpha * x[i]
				assert math.abs(sx_simd[i] - want) <= 1e-13
				assert math.abs(sx_to[i] - want) <= 1e-13
			}
		}
	}
}
