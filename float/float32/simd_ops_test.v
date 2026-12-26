module float32

import math

fn simd_test_vec(n int, seed u64) []f32 {
	mut out := []f32{len: n}
	mut s := seed
	for i in 0 .. n {
		s = s * 6364136223846793005 + 1442695040888963407
		out[i] = f32(f64(i64(s >> 33) - 0x4000_0000) / f64(0x2000_0000))
	}
	return out
}

fn test_simd_axpy_and_scal_matches_scalar_across_lengths() {
	lengths := [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129]
	alphas := [f32(-2.75), f32(0.0), f32(1.0), f32(3.125)]
	for n in lengths {
		x := simd_test_vec(n, u64(303 + n))
		y0 := simd_test_vec(n, u64(404 + n))
		for alpha in alphas {
			mut y_simd := y0.clone()
			mut y_ref := y0.clone()
			axpy_unitary(alpha, x, mut y_simd)
			for i in 0 .. n {
				y_ref[i] += alpha * x[i]
				assert math.abs(f64(y_simd[i] - y_ref[i])) <= 1e-5
			}

			mut dst_simd := []f32{len: n}
			axpy_unitary_to(mut dst_simd, alpha, x, y0)
			for i in 0 .. n {
				assert math.abs(f64(dst_simd[i] - y_ref[i])) <= 1e-5
			}

			mut aliased := y0.clone()
			axpy_unitary_to(mut aliased, alpha, x, aliased)
			for i in 0 .. n {
				assert math.abs(f64(aliased[i] - y_ref[i])) <= 1e-5
			}

			mut sx_simd := x.clone()
			scal_unitary(alpha, mut sx_simd)
			mut sx_to := []f32{len: n}
			scal_unitary_to(mut sx_to, alpha, x)
			for i in 0 .. n {
				want := alpha * x[i]
				assert math.abs(f64(sx_simd[i] - want)) <= 1e-5
				assert math.abs(f64(sx_to[i] - want)) <= 1e-5
			}
		}
	}
}
