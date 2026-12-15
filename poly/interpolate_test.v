module poly

import math

fn test_linear_interpolator_reference() {
	x := [f64(0.0), 1.0, 2.0, 3.0]
	y := [f64(0.0), 1.0, 4.0, 9.0]
	mut model := LinearInterpolator.new(x, y) or {
		assert false, 'linear construction failed'
		return
	}
	value := model.eval(f64(0.5)) or {
		assert false, 'linear eval failed'
		return
	}
	assert math.abs(value - 0.5) < 1e-12
	assert math.abs(model.eval(2.0)! - 4.0) < 1e-12
	assert math.abs(model.derivative(1.5)! - 3.0) < 1e-12
	assert math.abs(model.integral(0.0, 3.0)! - 9.5) < 1e-12

	iface := Interpolator(&model)
	assert math.abs(iface.eval(0.5)! - 0.5) < 1e-12
	assert math.abs(iface.integral(0.0, 3.0)! - 9.5) < 1e-12
}

fn test_clamped_spline_reproduces_quadratic() {
	x := [f64(0.0), 1.0, 2.0, 3.0]
	y := [f64(0.0), 1.0, 4.0, 9.0]
	mut model := CubicSpline.new(x, y, .clamped, 0.0, 6.0) or {
		assert false, 'clamped fit failed'
		return
	}
	for second in model.second {
		assert math.abs(second - 2.0) < 1e-10
	}
	assert math.abs(model.eval(0.5)! - 0.25) < 1e-10
	assert math.abs(model.eval(2.5)! - 6.25) < 1e-10
	assert math.abs(model.derivative(0.5)! - 1.0) < 1e-10
	assert math.abs(model.integral(0.0, 3.0)! - 9.0) < 1e-10
}

fn test_natural_spline_reference() {
	x := [f64(0.0), 1.0, 2.0, 3.0]
	y := [f64(0.0), 1.0, 4.0, 9.0]
	mut model := CubicSpline.new(x, y, .natural, 0.0, 0.0) or {
		assert false, 'natural fit failed'
		return
	}
	assert math.abs(model.second[0]) < 1e-12
	assert math.abs(model.second[3]) < 1e-12
	assert math.abs(model.second[1] - 2.4) < 1e-10
	assert math.abs(model.eval(0.5)! - 0.35) < 1e-10
	assert math.abs(model.derivative(0.5)! - 0.9) < 1e-10
	assert math.abs(model.integral(0.0, 3.0)! - 9.1) < 1e-10
}

fn test_periodic_spline_is_continuous_at_boundary() {
	x := [f64(0.0), 1.0, 2.0, 3.0]
	y := [f64(0.0), 1.0, 0.5, 0.0]
	mut model := CubicSpline.new(x, y, .periodic, 0.0, 0.0) or {
		assert false, 'periodic fit failed: ${err}'
		return
	}
	assert math.abs(model.eval(0.0)! - model.eval(3.0)!) < 1e-10
	assert math.abs(model.derivative(0.0)! - model.derivative(3.0)!) < 1e-10
	assert !math.is_nan(model.integral(0.0, 3.0)!)
}

fn test_pchip_is_shape_preserving() {
	x := [f64(0.0), 1.0, 2.0, 3.0]
	y := [f64(0.0), 1.0, 4.0, 9.0]
	mut model := PchipInterpolator.new(x, y) or {
		assert false, 'pchip fit failed'
		return
	}
	for knot in x {
		assert math.abs(model.eval(knot)! - (knot * knot)) < 1e-10
	}
	for probe in [f64(0.25), 0.5, 1.5, 2.5] {
		assert math.abs(model.eval(probe)! - probe * probe) < 0.3
		assert model.derivative(probe)! >= 0.0
	}
	integral := model.integral(0.0, 3.0)!
	assert math.abs(integral - 9.0) < 0.1

	iface := Interpolator(&model)
	assert math.abs(iface.eval(1.5)! - model.eval(1.5)!) < 1e-12
}

fn test_pchip_does_not_overshoot_flat_region() {
	x := [f64(0.0), 1.0, 2.0, 3.0]
	y := [f64(0.0), 1.0, 1.0, 0.0]
	mut model := PchipInterpolator.new(x, y) or {
		assert false, 'pchip fit failed'
		return
	}
	for probe in [f64(1.1), 1.5, 1.9] {
		value := model.eval(probe)!
		assert value >= 0.0 && value <= 1.0
	}
}

fn test_integral_reverses_bounds() {
	mut model := LinearInterpolator.new([f64(0.0), 1.0], [f64(0.0), 2.0]) or {
		assert false, 'linear construction failed'
		return
	}
	forward := model.integral(0.0, 1.0)!
	backward := model.integral(1.0, 0.0)!
	assert math.abs(forward - 1.0) < 1e-12
	assert math.abs(forward + backward) < 1e-12
}

fn test_linear_rejects_decreasing_knots() {
	LinearInterpolator.new([f64(2.0), 1.0], [f64(1.0), 2.0]) or {
		return
	}
	assert false, 'expected decreasing knots to be rejected'
}

fn test_linear_rejects_mismatched_lengths() {
	LinearInterpolator.new([f64(0.0), 1.0], [f64(1.0)]) or {
		return
	}
	assert false, 'expected mismatched lengths to be rejected'
}

fn test_linear_rejects_extrapolation() {
	mut model := LinearInterpolator.new([f64(0.0), 1.0], [f64(0.0), 1.0]) or {
		assert false, 'linear construction failed'
		return
	}
	model.eval(2.0) or {
		return
	}
	assert false, 'expected extrapolation to be rejected'
}

fn test_periodic_spline_rejects_mismatched_endpoints() {
	CubicSpline.new([f64(0.0), 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 5.0], .periodic, 0.0, 0.0) or {
		return
	}
	assert false, 'expected a non-periodic endpoint to be rejected'
}

fn test_spline_rejects_non_finite_clamped_slope() {
	CubicSpline.new([f64(0.0), 1.0], [f64(0.0), 1.0], .clamped, math.nan(), 0.0) or {
		return
	}
	assert false, 'expected a non-finite clamped slope to be rejected'
}

fn test_natural_spline_handles_tiny_knot_spacing() {
	x := [f64(0.0), 1e-281, 2e-281]
	y := [f64(0.0), 1e-281, 2e-281]
	mut model := CubicSpline.new(x, y, .natural, 0.0, 0.0) or {
		assert false, 'natural fit failed: ${err}'
		return
	}
	assert math.abs(model.eval(1e-281)! / 1e-281 - 1.0) < 1e-9
}

fn test_linear_integral_avoids_prefix_cancellation() {
	mut model := LinearInterpolator.new([f64(0.0), 1.0, 2.0], [1e20, 1.0, 1.0]) or {
		assert false, 'linear construction failed'
		return
	}
	assert math.abs(model.integral(1.0, 2.0)! - 1.0) < 1e-12
}

fn test_cubic_integral_avoids_prefix_cancellation() {
	mut model := CubicSpline.new([f64(0.0), 1.0, 2.0], [1e20, 1.0, 1.0], .clamped, -3e20, 0.0) or {
		assert false, 'clamped fit failed: ${err}'
		return
	}
	assert math.abs(model.integral(1.0, 2.0)! - 1.0) < 1e-9
}

fn test_pchip_integral_avoids_prefix_cancellation() {
	mut model := PchipInterpolator.new([f64(0.0), 1.0, 2.0], [1e20, 1.0, 1.0]) or {
		assert false, 'pchip construction failed'
		return
	}
	assert math.abs(model.integral(1.0, 2.0)! - 1.0) < 1e-12
}

fn test_pchip_preserves_tiny_affine_slopes() {
	x := [f64(0.0), 1.0, 2.0]
	y := [f64(0.0), 1e-200, 2e-200]
	mut model := PchipInterpolator.new(x, y) or {
		assert false, 'pchip fit failed: ${err}'
		return
	}
	assert math.abs(model.derivative(1.0)! / 1e-200 - 1.0) < 1e-9
	assert math.abs(model.eval(0.25)! / 1e-200 - 0.25) < 1e-9
}

fn test_thomas_solver_rejects_singular_system() {
	thomas_solve(
		[f64(0.0), 1.0],
		[f64(1.0), 1.0],
		[f64(1.0), 0.0],
		[f64(1.0), 1.0],
	) or {
		return
	}
	assert false, 'expected a singular system to be rejected'
}

fn test_nan_queries_are_rejected() {
	mut linear := LinearInterpolator.new([f64(0.0), 1.0], [f64(0.0), 1.0]) or {
		assert false, 'linear construction failed'
		return
	}
	mut spline := CubicSpline.new([f64(0.0), 1.0, 2.0], [f64(0.0), 1.0, 4.0], .natural, 0.0, 0.0) or {
		assert false, 'spline construction failed'
		return
	}
	mut pchip := PchipInterpolator.new([f64(0.0), 1.0], [f64(0.0), 1.0]) or {
		assert false, 'pchip construction failed'
		return
	}
	for curve in [Interpolator(&linear), Interpolator(&spline), Interpolator(&pchip)] {
		if _ := curve.eval(math.nan()) {
			assert false, 'expected a NaN evaluation point to be rejected'
		}
		if _ := curve.derivative(math.nan()) {
			assert false, 'expected a NaN derivative point to be rejected'
		}
		if _ := curve.integral(math.nan(), 0.5) {
			assert false, 'expected a NaN integration bound to be rejected'
		}
	}
}

fn test_spline_handles_large_knot_table() {
	n := 2000
	mut x := []f64{len: n}
	mut y := []f64{len: n}
	for i in 0 .. n {
		x[i] = f64(i)
		y[i] = f64(i) * 0.5
	}
	mut model := CubicSpline.new(x, y, .natural, 0.0, 0.0) or {
		assert false, 'large spline fit failed: ${err}'
		return
	}
	assert math.abs(model.eval(1000.5)! - 500.25) < 1e-10
	assert math.abs(model.derivative(1000.5)! - 0.5) < 1e-10
	assert math.abs(model.integral(0.0, 1999.0)! - 0.25 * 1999.0 * 1999.0) < 1e-6
}

fn assert_integral_reverses_bounds(curve Interpolator) {
	forward := curve.integral(0.5, 1.5) or {
		assert false, 'integration failed'
		return
	}
	backward := curve.integral(1.5, 0.5) or {
		assert false, 'integration failed'
		return
	}
	assert forward > 0.0
	assert math.abs(forward + backward) < 1e-12
}

fn assert_integral_rejects_out_of_range(curve Interpolator) {
	// Do not return from the first rejection: both bounds must be checked.
	mut lower_rejected := false
	curve.integral(-1.0, 1.0) or {
		lower_rejected = true
	}
	assert lower_rejected, 'expected an out-of-range lower bound to be rejected'
	mut upper_rejected := false
	curve.integral(0.0, 5.0) or {
		upper_rejected = true
	}
	assert upper_rejected, 'expected an out-of-range upper bound to be rejected'
}

fn test_integral_contract_preserved_for_all_methods() {
	x := [f64(0.0), 1.0, 2.0]
	y := [f64(0.0), 1.0, 4.0]
	mut linear := LinearInterpolator.new(x, y) or {
		assert false, 'linear construction failed'
		return
	}
	mut spline := CubicSpline.new(x, y, .natural, 0.0, 0.0) or {
		assert false, 'spline construction failed'
		return
	}
	mut pchip := PchipInterpolator.new(x, y) or {
		assert false, 'pchip construction failed'
		return
	}
	for curve in [Interpolator(&linear), Interpolator(&spline), Interpolator(&pchip)] {
		assert_integral_reverses_bounds(curve)
		assert_integral_rejects_out_of_range(curve)
	}
}

fn uneven_samples() ([]f64, []f64) {
	return [f64(0.0), 0.4, 1.1, 1.9, 3.2], [f64(1.0), -0.5, 2.25, 0.75, -1.5]
}

fn all_interpolators() ![]Interpolator {
	x, y := uneven_samples()
	mut linear := LinearInterpolator.new(x, y)!
	mut spline := CubicSpline.new(x, y, .natural, 0.0, 0.0)!
	mut pchip := PchipInterpolator.new(x, y)!
	mut polynomial := PolynomialInterpolator.new(x, y)!
	mut local := LocalPolynomialInterpolator.new(x, y, 2)!
	return [Interpolator(&linear), Interpolator(&spline), Interpolator(&pchip),
		Interpolator(&polynomial), Interpolator(&local)]
}

fn test_all_interpolators_reproduce_uneven_knots() {
	x, y := uneven_samples()
	for curve in all_interpolators()! {
		for i in 0 .. x.len {
			value := curve.eval(x[i])!
			assert math.abs(value - y[i]) < 1e-9
		}
	}
}

fn test_clamped_spline_reproduces_cubic_on_uneven_knots() {
	x := [f64(-1.0), -0.2, 0.5, 1.4, 2.0]
	y := x.map(it * it * it - 2.0 * it + 1.0)
	mut model := CubicSpline.new(x, y, .clamped, 3.0 * x[0] * x[0] - 2.0,
		3.0 * x[x.len - 1] * x[x.len - 1] - 2.0)!
	for query in [f64(-0.7), 0.1, 0.9, 1.7] {
		expected := query * query * query - 2.0 * query + 1.0
		assert math.abs(model.eval(query)! - expected) < 1e-10
		assert math.abs(model.derivative(query)! - (3.0 * query * query - 2.0)) < 1e-9
	}
}

fn test_natural_spline_uneven_reference() {
	// Reference values were computed independently with mpmath by solving the
	// natural-spline tridiagonal system and integrating its piecewise cubic.
	x, y := uneven_samples()
	mut model := CubicSpline.new(x, y, .natural, 0.0, 0.0)!
	expected_second := [f64(0.0), 26.959425294751426524, -18.91329582432080989, 3.8085764940098245945,
		0.0]
	for i in 0 .. x.len {
		assert math.abs(model.second[i] - expected_second[i]) < 1e-10
	}
	assert math.abs(model.eval(0.7)! - 0.37165508571697830612) < 1e-12
	assert math.abs(model.derivative(0.7)! - 4.9834569843566886764) < 1e-11
	assert math.abs(model.integral(0.2, 2.6)! - 1.8393346151071036657) < 1e-11
}

fn test_periodic_spline_uneven_boundary_continuity() {
	x := [f64(0.0), 0.3, 0.9, 1.7, 2.4]
	y := [f64(0.0), 1.0, -0.5, 0.8, 0.0]
	mut model := CubicSpline.new(x, y, .periodic, 0.0, 0.0)!
	assert math.abs(model.eval(0.0)! - model.eval(2.4)!) < 1e-10
	assert math.abs(model.derivative(0.0)! - model.derivative(2.4)!) < 1e-10
	assert math.abs(model.second[0] - model.second[x.len - 1]) < 1e-10
}

fn test_pchip_preserves_monotone_uneven_data() {
	x := [f64(0.0), 0.25, 0.9, 1.8, 2.5, 3.1]
	y := [f64(0.0), 0.1, 0.7, 0.75, 2.0, 2.1]
	mut model := PchipInterpolator.new(x, y)!
	for i in 0 .. x.len - 1 {
		for step in 1 .. 10 {
			query := x[i] + (x[i + 1] - x[i]) * f64(step) / 10.0
			value := model.eval(query)!
			assert value >= y[i] - 1e-12 && value <= y[i + 1] + 1e-12
			assert model.derivative(query)! >= -1e-12
		}
	}
}

fn test_extrapolation_rejected_for_all_methods() {
	x, _ := uneven_samples()
	for curve in all_interpolators()! {
		if _ := curve.eval(x[0] - 0.1) {
			assert false, 'expected left extrapolation to be rejected'
		}
		if _ := curve.eval(x[x.len - 1] + 0.1) {
			assert false, 'expected right extrapolation to be rejected'
		}
	}
}

fn test_numerical_derivative_matches_analytic() {
	x, _ := uneven_samples()
	for curve in all_interpolators()! {
		for i in 0 .. x.len - 1 {
			probe := 0.5 * (x[i] + x[i + 1])
			h := (x[i + 1] - x[i]) * 1e-4
			analytic := curve.derivative(probe)!
			numeric := (curve.eval(probe + h)! - curve.eval(probe - h)!) / (2.0 * h)
			assert math.abs(analytic - numeric) < 1e-6 * math.max(1.0, math.abs(analytic))
		}
	}
}

// gauss_legendre_over_knots integrates with three-point Gauss-Legendre on each
// knot interval. The rule is exact for polynomials up to degree five, and every
// interpolator is a polynomial of degree at most four there.
fn gauss_legendre_over_knots(curve Interpolator, x []f64) f64 {
	nodes := [f64(-0.7745966692414834), 0.0, 0.7745966692414834]
	weights := [f64(5.0 / 9.0), 8.0 / 9.0, 5.0 / 9.0]
	mut total := 0.0
	for i in 0 .. x.len - 1 {
		center := 0.5 * (x[i] + x[i + 1])
		half_width := 0.5 * (x[i + 1] - x[i])
		for node_index, node in nodes {
			value := curve.eval(center + half_width * node) or { return math.nan() }
			total += half_width * weights[node_index] * value
		}
	}
	return total
}

fn test_numerical_integral_matches_analytic() {
	x, _ := uneven_samples()
	for curve in all_interpolators()! {
		analytic := curve.integral(x[0], x[x.len - 1])!
		numeric := gauss_legendre_over_knots(curve, x)
		assert math.abs(analytic - numeric) < 1e-9
	}
}
