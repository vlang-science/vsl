module deriv

import math
import math.complex as cmplx
import vsl.errors

// ComplexFn is a complex-valued function used by complex_step. It must be
// analytic in a neighbourhood of the evaluated point.
pub type ComplexFn = fn (z cmplx.Complex) cmplx.Complex

fn complex_step_estimate(f ComplexFn, x f64, h f64) !f64 {
	value := f(cmplx.complex(x, h))
	if !finite_deriv_value(value.re) || !finite_deriv_value(value.im) {
		return errors.error('complex-step function returned a non-finite value', .ebadfunc)
	}
	return value.im / h
}

// complex_step estimates the first derivative of the analytic function f at
// the real point x with the complex-step method, returning the value and an
// absolute error estimate. h must be positive and finite.
//
// The estimate is Im(f(x + i h)) / h, evaluated at h and h/2 and refined with
// Richardson extrapolation; the difference between the two estimates supplies
// the error estimate. Because the imaginary part carries the derivative
// information without subtracting nearly equal values, h may be far smaller
// than for real finite differences: round-off scales like machine epsilon
// times the derivative instead of epsilon / h. The truncation error remains
// O(h^2), so an extremely small h is usually optimal.
//
// f must be written with complex arithmetic and be analytic at x: functions
// that use abs, conjugation, max/min, or branch on the real part are not
// suitable. A non-finite x, h, or function value, or a half step that
// underflows, returns an error.
pub fn complex_step(f ComplexFn, x f64, h f64) !(f64, f64) {
	if !finite_deriv_value(x) {
		return errors.error('complex-step point must be finite', .einval)
	}
	if !finite_deriv_value(h) || h <= 0.0 {
		return errors.error('complex-step step must be positive and finite', .einval)
	}
	half := h * 0.5
	if half <= 0.0 || !finite_deriv_value(half) {
		return errors.error('complex-step half step is not representable', .einval)
	}
	coarse := complex_step_estimate(f, x, h)!
	fine := complex_step_estimate(f, x, half)!
	value := fine + (fine - coarse) / 3.0
	estimate := math.abs(fine - coarse) / 3.0
	if !finite_deriv_value(value) || !finite_deriv_value(estimate) {
		return errors.error('complex-step estimate is not finite', .ebadfunc)
	}
	return value, estimate
}
