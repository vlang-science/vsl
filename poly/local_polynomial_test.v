module poly

import math

fn local_samples() ([]f64, []f64) {
	return [f64(0.0), 0.4, 1.1, 1.9, 3.2], [f64(1.0), -0.5, 2.25, 0.75, -1.5]
}

fn test_local_polynomial_uneven_reference() {
	// Reference values were computed independently with mpmath by solving the
	// Vandermonde system of the window [0.4, 1.1, 1.9] and integrating it.
	x, y := local_samples()
	mut model := LocalPolynomialInterpolator.new(x, y, 2)!
	assert math.abs(model.eval(0.7)! - 1.1428571428571428571) < 1e-12
	assert math.abs(model.derivative(0.7)! - 4.3154761904761904762) < 1e-10
	assert math.abs(model.integral(0.4, 1.1)! - 0.8336805555555555556) < 1e-12
	assert math.abs(model.integral(0.5, 0.9)! - 0.43650793650793650796) < 1e-12
}

fn test_local_polynomial_degree_three_uneven_reference() {
	// Reference values were computed independently with mpmath from the
	// centred window [0.4, 1.1, 1.9, 3.2] of the interval [1.1, 1.9].
	x := [f64(0.0), 0.4, 1.1, 1.9, 3.2, 4.0]
	y := [f64(1.0), -0.5, 2.25, 0.75, -1.5, 0.25]
	mut model := LocalPolynomialInterpolator.new(x, y, 3)!
	assert math.abs(model.eval(1.5)! - 1.8715332286760858189) < 1e-12
	assert math.abs(model.derivative(1.5)! - (-2.1000130821559392988)) < 1e-10
	assert math.abs(model.integral(1.1, 1.9)! - 1.3981510552939124368) < 1e-12
}

fn test_local_polynomial_reproduces_quadratic() {
	x := [f64(-1.0), -0.1, 0.7, 1.6, 2.5]
	y := x.map(2.0 * it * it - 3.0 * it + 0.5)
	mut model := LocalPolynomialInterpolator.new(x, y, 2)!
	for query in [f64(-0.5), 0.2, 1.1, 2.0] {
		expected := 2.0 * query * query - 3.0 * query + 0.5
		assert math.abs(model.eval(query)! - expected) < 1e-10
		assert math.abs(model.derivative(query)! - (4.0 * query - 3.0)) < 1e-9
	}
	a := x[0]
	b := x[x.len - 1]
	expected_integral := (2.0 / 3.0) * (b * b * b - a * a * a) - 1.5 * (b * b - a * a) +
		0.5 * (b - a)
	assert math.abs(model.integral(a, b)! - expected_integral) < 1e-9
}

fn test_local_polynomial_degree_one_matches_linear() {
	x, y := local_samples()
	mut local := LocalPolynomialInterpolator.new(x, y, 1)!
	mut linear := LinearInterpolator.new(x, y)!
	for query in [f64(0.1), 0.7, 1.5, 2.8] {
		assert math.abs(local.eval(query)! - linear.eval(query)!) < 1e-12
		assert math.abs(local.derivative(query)! - linear.derivative(query)!) < 1e-12
	}
	assert math.abs(local.integral(0.2, 2.9)! - linear.integral(0.2, 2.9)!) < 1e-12
}

fn test_local_polynomial_full_degree_matches_polynomial() {
	x, y := local_samples()
	mut local := LocalPolynomialInterpolator.new(x, y, x.len - 1)!
	mut polynomial := PolynomialInterpolator.new(x, y)!
	for query in [f64(0.1), 0.7, 1.5, 2.8] {
		assert math.abs(local.eval(query)! - polynomial.eval(query)!) < 1e-10
		assert math.abs(local.derivative(query)! - polynomial.derivative(query)!) < 1e-8
	}
	assert math.abs(local.integral(0.2, 2.9)! - polynomial.integral(0.2, 2.9)!) < 1e-8
}

fn test_local_polynomial_is_continuous_at_knots() {
	x, y := local_samples()
	mut model := LocalPolynomialInterpolator.new(x, y, 2)!
	for i in 1 .. x.len - 1 {
		epsilon := (x[i + 1] - x[i]) * 1e-9
		left := model.eval(x[i] - epsilon)!
		right := model.eval(x[i] + epsilon)!
		assert math.abs(left - y[i]) < 1e-6
		assert math.abs(right - y[i]) < 1e-6
	}
}

fn test_local_polynomial_rejects_extrapolation() {
	x, y := local_samples()
	mut model := LocalPolynomialInterpolator.new(x, y, 2)!
	model.eval(x[0] - 0.1) or {
		return
	}
	assert false, 'expected extrapolation to be rejected'
}

fn test_local_polynomial_rejects_invalid_degree() {
	x, y := local_samples()
	for degree in [0, x.len] {
		if _ := LocalPolynomialInterpolator.new(x, y, degree) {
			assert false, 'expected degree ${degree} to be rejected'
		}
	}
}

fn test_local_polynomial_rejects_nan_query() {
	x, y := local_samples()
	mut model := LocalPolynomialInterpolator.new(x, y, 2)!
	model.eval(math.nan()) or {
		return
	}
	assert false, 'expected a NaN query to be rejected'
}
