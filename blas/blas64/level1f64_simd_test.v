module blas64

import math

fn l1_simd_test_vec(n int, seed u64) []f64 {
	mut out := []f64{len: n}
	mut s := seed
	for i in 0 .. n {
		s = s * 6364136223846793005 + 1442695040888963407
		out[i] = f64(i64(s >> 33) - 0x4000_0000) / f64(0x2000_0000)
	}
	return out
}

fn test_level1_simd_dasum_drot_daxpy_dscal_odd_and_tail_lengths() {
	lengths := [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129]
	for n in lengths {
		x0 := l1_simd_test_vec(n, u64(501 + n))
		y0 := l1_simd_test_vec(n, u64(601 + n))

		// dasum unitary
		mut ref_asum := 0.0
		for v in x0 {
			ref_asum += math.abs(v)
		}
		got_asum := dasum(n, x0, 1)
		assert math.abs(got_asum - ref_asum) <= 1e-12 * math.max(1.0, ref_asum)

		// drot unitary
		c := 0.6
		s := 0.8
		mut rx := x0.clone()
		mut ry := y0.clone()
		drot(n, mut rx, 1, mut ry, 1, c, s)
		for i in 0 .. n {
			want_x := c * x0[i] + s * y0[i]
			want_y := c * y0[i] - s * x0[i]
			assert math.abs(rx[i] - want_x) <= 1e-13
			assert math.abs(ry[i] - want_y) <= 1e-13
		}

		// daxpy + dscal unitary
		mut ay := y0.clone()
		daxpy(n, -1.75, x0, 1, mut ay, 1)
		mut sx := x0.clone()
		dscal(n, 2.25, mut sx, 1)
		for i in 0 .. n {
			assert math.abs(ay[i] - (y0[i] - 1.75 * x0[i])) <= 1e-13
			assert math.abs(sx[i] - 2.25 * x0[i]) <= 1e-13
		}
	}
}

fn test_level1_negative_strides_preserved() {
	x := [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0]
	y0 := [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]

	// Negative incx returns 0 for dasum and leaves vector unchanged for dscal.
	assert dasum(5, x, -1) == 0.0
	mut sx := x.clone()
	dscal(5, 3.0, mut sx, -1)
	assert sx == x

	// Negative strides for daxpy (incx = -1, incy = 1).
	mut y := y0.clone()
	daxpy(5, 2.0, x, -1, mut y, 1)
	expected := [10.0 + 2.0 * 5.0, 20.0 + 2.0 * (-4.0), 30.0 + 2.0 * 3.0, 40.0 + 2.0 * (-2.0),
		50.0 + 2.0 * 1.0, 60.0, 70.0]
	for i in 0 .. y.len {
		assert math.abs(y[i] - expected[i]) <= 1e-13
	}

	// Negative strides for ddot (incx = -1, incy = -2).
	got_dot := ddot(3, x, -1, y0, -2)
	want_dot := x[2] * y0[4] + x[1] * y0[2] + x[0] * y0[0]
	assert math.abs(got_dot - want_dot) <= 1e-12
}
