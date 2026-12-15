module poly

import math

// LocalPolynomialInterpolator fits a polynomial of fixed degree through a
// moving window of nearby knots. Each knot interval owns one window, chosen so
// that both endpoints of the interval are inside it, so the interpolant is
// continuous at the knots while staying local and cheap to evaluate.
// Extrapolation outside the sample range is rejected, matching the other
// interpolators in this package.
pub struct LocalPolynomialInterpolator {
pub:
	x      []f64
	y      []f64
	degree int
mut:
	coefficients [][]f64
}

// local_window_start centres a window of degree + 1 knots on the given
// interval, then clamps it to the table. The interval endpoints always stay
// inside the window because index is between 0 and n - 2.
fn local_window_start(index int, n int, degree int) int {
	mut start := index - (degree - 1) / 2
	if start < 0 {
		start = 0
	}
	if start > n - 1 - degree {
		start = n - 1 - degree
	}
	return start
}

// LocalPolynomialInterpolator.new validates the knots and fits one polynomial
// per knot interval. `degree` must be between 1 and x.len - 1; degree 1 matches
// LinearInterpolator and degree x.len - 1 matches PolynomialInterpolator.
pub fn LocalPolynomialInterpolator.new(x []f64, y []f64, degree int) !LocalPolynomialInterpolator {
	check_knots(x, y) or {
		return err
	}
	if degree < 1 || degree > x.len - 1 {
		return error('poly.interpolate: local polynomial degree must be between 1 and the number of knots minus one')
	}
	mut coefficients := [][]f64{len: x.len - 1}
	for index in 0 .. x.len - 1 {
		start := local_window_start(index, x.len, degree)
		coefficients[index] = interpolating_polynomial_coefficients(x, y, start, degree + 1) or {
			return err
		}
	}
	return LocalPolynomialInterpolator{
		x:            x.clone()
		y:            y.clone()
		degree:       degree
		coefficients: coefficients
	}
}

// eval returns the local polynomial value at x. At a knot the interval to its
// right is used, matching LinearInterpolator.
pub fn (model &LocalPolynomialInterpolator) eval(x f64) !f64 {
	index := find_interval(model.x, x) or {
		return err
	}
	return eval(model.coefficients[index], x)
}

// derivative returns the first derivative of the local polynomial at x. The
// derivative is discontinuous at the knots; the interval to the right of a
// knot is used, matching LinearInterpolator.
pub fn (model &LocalPolynomialInterpolator) derivative(x f64) !f64 {
	index := find_interval(model.x, x) or {
		return err
	}
	values := eval_derivs(model.coefficients[index], x, 2)
	return values[1]
}

fn local_polynomial_integral(coefficients []f64, a f64, b f64) f64 {
	mut total := 0.0
	for power, coefficient in coefficients {
		exponent := power + 1
		total += coefficient * (math.pow(b, f64(exponent)) - math.pow(a, f64(exponent))) /
			f64(exponent)
	}
	return total
}

// integral returns the exact definite integral of the piecewise local
// polynomial over [a, b]; bounds may be reversed, in which case the negated
// forward integral is returned.
pub fn (model &LocalPolynomialInterpolator) integral(a f64, b f64) !f64 {
	if b < a {
		return -(model.integral(b, a) or { return err })
	}
	left_index := find_interval(model.x, a) or {
		return error('poly.interpolate: integration bounds are outside the sample range')
	}
	right_index := find_interval(model.x, b) or {
		return error('poly.interpolate: integration bounds are outside the sample range')
	}
	if left_index == right_index {
		return local_polynomial_integral(model.coefficients[left_index], a, b)
	}
	mut total := local_polynomial_integral(model.coefficients[left_index], a,
		model.x[left_index + 1])
	for index in left_index + 1 .. right_index {
		total += local_polynomial_integral(model.coefficients[index], model.x[index],
			model.x[index + 1])
	}
	total += local_polynomial_integral(model.coefficients[right_index], model.x[right_index], b)
	return total
}
