module deriv

import math
import math.complex as cmplx

fn cs_polynomial(z cmplx.Complex) cmplx.Complex {
	return z * z * z + cmplx.complex(2.0, 0.0) * z
}

fn cs_sin(z cmplx.Complex) cmplx.Complex {
	return z.sin()
}

fn cs_exp(z cmplx.Complex) cmplx.Complex {
	return z.exp()
}

// The real part is lost against a huge offset, but the imaginary part still
// carries exp(x) * h.
fn cs_offset_exp(z cmplx.Complex) cmplx.Complex {
	return cmplx.complex(1e308, 0.0) + z.exp()
}

fn cs_non_finite(_ cmplx.Complex) cmplx.Complex {
	return cmplx.complex(math.nan(), 0.0)
}

fn test_complex_step_matches_analytic_functions() {
	h := 1e-15
	for x in [-1.5, 0.0, 0.7, 2.0] {
		polynomial, polynomial_error := complex_step(cs_polynomial, x, h)!
		assert math.abs(polynomial - (3.0 * x * x + 2.0)) < 1e-10
		assert polynomial_error >= 0.0

		sine, sine_error := complex_step(cs_sin, x, h)!
		assert math.abs(sine - math.cos(x)) < 1e-10
		assert sine_error >= 0.0

		exponential, exponential_error := complex_step(cs_exp, x, h)!
		assert math.abs(exponential - math.exp(x)) < 1e-10 * math.exp(x)
		assert exponential_error >= 0.0
	}
}

fn test_complex_step_allows_extremely_small_steps() {
	value, error_estimate := complex_step(cs_exp, 0.0, 1e-30)!
	assert math.abs(value - 1.0) < 1e-12
	assert error_estimate >= 0.0
}

fn test_complex_step_keeps_imaginary_part_against_huge_offset() {
	value, _ := complex_step(cs_offset_exp, 1.0, 1e-15)!
	assert math.abs(value - math.exp(1.0)) < 1e-9
}

fn test_complex_step_rejects_invalid_steps() {
	for step in [0.0, -1e-3, math.nan(), math.inf(1), 5e-324] {
		complex_step(cs_exp, 1.0, step) or {
			assert err.code() == 4
			continue
		}
		assert false, 'expected step ${step} to be rejected'
	}
}

fn test_complex_step_rejects_non_finite_point() {
	complex_step(cs_exp, math.inf(1), 1e-15) or {
		assert err.code() == 4
		return
	}
	assert false, 'expected a non-finite point to be rejected'
}

fn test_complex_step_rejects_non_finite_function_values() {
	complex_step(cs_non_finite, 1.0, 1e-15) or {
		assert err.code() == 9
		return
	}
	assert false, 'expected a non-finite function value to be rejected'
}
