module signal

import math

fn test_periodic_derivative_and_antiderivative_sinusoids_and_roundtrip() {
	for n in [32, 33] {
		l := 2.0 * math.pi
		dx := l / f64(n)
		mut f := []f64{len: n}
		mut df_ref := []f64{len: n}
		mut d2f_ref := []f64{len: n}
		for j in 0 .. n {
			x := f64(j) * dx
			f[j] = math.sin(2.0 * x) + 0.5 * math.cos(5.0 * x)
			df_ref[j] = 2.0 * math.cos(2.0 * x) - 2.5 * math.sin(5.0 * x)
			d2f_ref[j] = -4.0 * math.sin(2.0 * x) - 12.5 * math.cos(5.0 * x)
		}
		df := periodic_derivative(f, dx, 1)!
		d2f := periodic_derivative(f, dx, 2)!
		back := periodic_antiderivative(df, dx)!
		for j in 0 .. n {
			assert math.abs(df[j] - df_ref[j]) < 1e-11
			assert math.abs(d2f[j] - d2f_ref[j]) < 1e-10
			assert math.abs(back[j] - f[j]) < 1e-11
		}
	}
	// Constant signal has zero derivative; order 0 returns a copy; orders 3 and 4 match exact derivatives
	const_sig := []f64{len: 16, init: 3.5}
	dc := periodic_derivative(const_sig, 0.25, 1)!
	for v in dc {
		assert math.abs(v) < 1e-14
	}
	d0 := periodic_derivative(const_sig, 0.25, 0)!
	assert d0 == const_sig
	n3 := 32
	dx3 := 2.0 * math.pi / f64(n3)
	s3 := []f64{len: n3, init: math.sin(2.0 * f64(index) * dx3)}
	d3 := periodic_derivative(s3, dx3, 3)!
	d4 := periodic_derivative(s3, dx3, 4)!
	for j in 0 .. n3 {
		x := f64(j) * dx3
		assert math.abs(d3[j] - (-8.0 * math.cos(2.0 * x))) < 1e-10
		assert math.abs(d4[j] - (16.0 * math.sin(2.0 * x))) < 1e-9
	}
	if _ := periodic_derivative([]f64{}, 1.0, 1) {
		assert false, 'expected empty samples error'
	}
	if _ := periodic_derivative([1.0, 2.0], 0.0, 1) {
		assert false, 'expected dx <= 0 error'
	}
	if _ := periodic_derivative([1.0, 2.0], 1.0, -1) {
		assert false, 'expected negative order error'
	}
	if _ := periodic_derivative([1.0, math.nan()], 1.0, 1) {
		assert false, 'expected NaN error'
	}
}

fn test_harmonic_filter_and_cross_spectrum_parseval() {
	n := 64
	mut a := []f64{len: n}
	mut b := []f64{len: n}
	for j in 0 .. n {
		theta := 2.0 * math.pi * f64(j) / f64(n)
		a[j] = 3.0 + math.cos(theta) + math.cos(2.0 * theta)
		b[j] = math.sin(theta)
	}
	// Keep only harmonic 1 (weight 1.0) and halve harmonic 2 (weight 0.5); DC zeroed
	filtered := harmonic_filter(a, [1.0, 0.5])!
	for j in 0 .. n {
		theta := 2.0 * math.pi * f64(j) / f64(n)
		expected := math.cos(theta) + 0.5 * math.cos(2.0 * theta)
		assert math.abs(filtered[j] - expected) < 1e-12
	}
	// Parseval check via auto-spectrum: sum_k co[k] == (1/n) sum_j a[j]^2
	co_auto, quad_auto := cross_spectrum(a, a)!
	mut time_power := 0.0
	mut freq_power := 0.0
	for j in 0 .. n {
		time_power += a[j] * a[j] / f64(n)
		freq_power += co_auto[j]
		assert math.abs(quad_auto[j]) < 1e-13
	}
	assert math.abs(time_power - freq_power) < 1e-12
	// Quadrature pair cos(theta) vs sin(theta) produces pure imaginary cross-spectrum at k=1
	co_ab, quad_ab := cross_spectrum(a, b)!
	assert math.abs(co_ab[1]) < 1e-12
	assert math.abs(math.abs(quad_ab[1]) - 0.25) < 1e-12
	// Empty weights rejected
	if _ := harmonic_filter([1.0, -1.0], []f64{}) {
		assert false, 'expected empty weights error'
	}
}

fn test_spectral_singleton_dc_positive_controls() {
	x := [-2.5]
	y := [4.0]
	d0 := periodic_derivative(x, 0.5, 0)!
	assert d0 == x
	for order in [1, 2, 3, 4] {
		d := periodic_derivative(x, 0.5, order)!
		assert d.len == 1
		assert d[0] == 0.0 && !math.signbit(d[0])
	}
	anti := periodic_antiderivative(x, 0.5)!
	assert anti.len == 1
	assert anti[0] == 0.0 && !math.signbit(anti[0])
	filt := harmonic_filter(x, [2.0, -3.0])!
	assert filt.len == 1
	assert filt[0] == 0.0 && !math.signbit(filt[0])
	co, quad := cross_spectrum(x, y)!
	assert co.len == 1 && quad.len == 1
	assert math.abs(co[0] - (-10.0)) < 1e-15
	assert quad[0] == 0.0 && !math.signbit(quad[0])
	co_auto, quad_auto := cross_spectrum(x, x)!
	assert math.abs(co_auto[0] - 6.25) < 1e-15
	assert quad_auto[0] == 0.0 && !math.signbit(quad_auto[0])
	// Inputs are never mutated and order-0 output is an independent copy.
	assert x == [-2.5] && y == [4.0]
	mut d0_mut := d0.clone()
	d0_mut[0] = 9.0
	assert x[0] == -2.5
}

fn test_spectral_singleton_matches_constant_signal_behaviour() {
	// A length-2 constant signal has the same DC-only content as the singleton.
	pair := [-2.5, -2.5]
	d := periodic_derivative(pair, 0.5, 1)!
	anti := periodic_antiderivative(pair, 0.5)!
	filt := harmonic_filter(pair, [2.0])!
	co, quad := cross_spectrum(pair, [4.0, 4.0])!
	for j in 0 .. 2 {
		assert math.abs(d[j]) < 1e-14
		assert math.abs(anti[j]) < 1e-14
		assert math.abs(filt[j]) < 1e-14
		assert math.abs(quad[j]) < 1e-14
	}
	assert math.abs(co[0] - (-10.0)) < 1e-13
	assert math.abs(co[1]) < 1e-13
}

fn test_periodic_derivative_singleton_rejects_invalid_dx() {
	for dx in [0.0, -1.0, math.nan(), math.inf(1)] {
		if _ := periodic_derivative([1.0], dx, 1) {
			assert false, 'expected invalid dx error'
		}
	}
}

fn test_periodic_derivative_singleton_rejects_negative_order() {
	if _ := periodic_derivative([1.0], 1.0, -1) {
		assert false, 'expected negative order error'
	}
}

fn test_periodic_derivative_singleton_rejects_nonfinite() {
	for v in [math.nan(), math.inf(1), math.inf(-1)] {
		for order in [0, 1] {
			if _ := periodic_derivative([v], 1.0, order) {
				assert false, 'expected nonfinite sample error'
			}
		}
	}
}

fn test_periodic_antiderivative_rejects_empty() {
	if _ := periodic_antiderivative([]f64{}, 1.0) {
		assert false, 'expected empty samples error'
	}
}

fn test_periodic_antiderivative_singleton_rejects_invalid_dx() {
	for dx in [0.0, -1.0, math.nan(), math.inf(1)] {
		if _ := periodic_antiderivative([1.0], dx) {
			assert false, 'expected invalid dx error'
		}
	}
}

fn test_periodic_antiderivative_singleton_rejects_nonfinite() {
	for v in [math.nan(), math.inf(1), math.inf(-1)] {
		if _ := periodic_antiderivative([v], 1.0) {
			assert false, 'expected nonfinite sample error'
		}
	}
}

fn test_harmonic_filter_rejects_empty_samples() {
	if _ := harmonic_filter([]f64{}, [1.0]) {
		assert false, 'expected empty samples error'
	}
}

fn test_harmonic_filter_singleton_rejects_empty_weights() {
	if _ := harmonic_filter([1.0], []f64{}) {
		assert false, 'expected empty weights error'
	}
}

fn test_harmonic_filter_singleton_rejects_nonfinite() {
	for v in [math.nan(), math.inf(1), math.inf(-1)] {
		if _ := harmonic_filter([v], [1.0]) {
			assert false, 'expected nonfinite sample error'
		}
		if _ := harmonic_filter([1.0], [v]) {
			assert false, 'expected nonfinite weight error'
		}
	}
}

fn test_cross_spectrum_rejects_empty() {
	if _, _ := cross_spectrum([]f64{}, []f64{}) {
		assert false, 'expected empty input error'
	}
}

fn test_cross_spectrum_singleton_rejects_mismatched_length() {
	if _, _ := cross_spectrum([1.0], [1.0, 2.0]) {
		assert false, 'expected mismatched length error'
	}
	if _, _ := cross_spectrum([1.0], []f64{}) {
		assert false, 'expected mismatched length error'
	}
}

fn test_cross_spectrum_singleton_rejects_nonfinite() {
	for v in [math.nan(), math.inf(1), math.inf(-1)] {
		if _, _ := cross_spectrum([v], [1.0]) {
			assert false, 'expected nonfinite a error'
		}
		if _, _ := cross_spectrum([1.0], [v]) {
			assert false, 'expected nonfinite b error'
		}
	}
}
