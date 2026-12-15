module deriv

import math
import vsl.func

fn fd_sin(x f64, _ []f64) f64 {
	return math.sin(x)
}

fn fd_exp(x f64, _ []f64) f64 {
	return math.exp(x)
}

fn fd_cubic(x f64, _ []f64) f64 {
	return 3.0 * x * x * x - 2.0 * x * x + x - 5.0
}

fn fd_dcubic(x f64) f64 {
	return 9.0 * x * x - 4.0 * x + 1.0
}

// A huge finite offset would overflow a weighted sum of raw function values.
fn fd_huge_offset(x f64, _ []f64) f64 {
	return 1e308 + x
}

// NaN at the evaluation point only: central stencils must not notice.
fn fd_nan_at_zero(x f64, _ []f64) f64 {
	if x == 0.0 {
		return math.nan()
	}
	return x * x
}

fn fd_non_finite(_ f64, _ []f64) f64 {
	return math.nan()
}

fn test_finite_difference_matches_analytic_central() {
	x := 0.7
	f := func.Fn.new(f: fd_sin)
	for order in [2, 4, 6, 8] {
		result := finite_difference(f, x, 1e-2, FiniteDifferenceOptions{
			order:     order
			direction: .central
		})!
		assert math.abs(result.value - math.cos(x)) < 1e-9
		assert result.error >= 0.0
		assert result.evaluations == order * 2
	}
}

fn test_finite_difference_matches_analytic_one_sided() {
	x := 0.7
	f := func.Fn.new(f: fd_exp)
	for direction in [FiniteDifferenceDirection.forward, FiniteDifferenceDirection.backward] {
		for order in [1, 2, 3, 4] {
			result := finite_difference(f, x, 1e-3, FiniteDifferenceOptions{
				order:     order
				direction: direction
			})!
			tolerance := if order == 1 { 1e-6 } else { 1e-9 }
			assert math.abs(result.value - math.exp(x)) < tolerance
			assert result.error >= 0.0
			assert result.evaluations == (order + 1) * 2
		}
	}
}

fn test_finite_difference_accuracy_improves_with_order() {
	f := func.Fn.new(f: fd_sin)
	expected := math.cos(0.7)
	mut previous := math.inf(1)
	for order in [2, 4, 6, 8] {
		result := finite_difference(f, 0.7, 0.5, FiniteDifferenceOptions{
			order:     order
			direction: .central
		})!
		error := math.abs(result.value - expected)
		assert error < previous / 10.0
		previous = error
	}
}

fn test_finite_difference_matches_analytic_at_multiple_points() {
	f := func.Fn.new(f: fd_cubic)
	for x in [-1.5, 0.0, 0.3, 2.0] {
		for order in [2, 4, 6, 8] {
			result := finite_difference(f, x, 1e-2, FiniteDifferenceOptions{
				order:     order
				direction: .central
			})!
			assert math.abs(result.value - fd_dcubic(x)) < 1e-8
		}
	}
}

fn test_finite_difference_central_skips_the_center_point() {
	f := func.Fn.new(f: fd_nan_at_zero)
	result := finite_difference(f, 0.0, 1e-2, FiniteDifferenceOptions{
		order:     2
		direction: .central
	})!
	assert math.abs(result.value) < 1e-9
}

fn test_finite_difference_one_sided_uses_the_center_point() {
	f := func.Fn.new(f: fd_nan_at_zero)
	if _ := finite_difference(f, 0.0, 1e-2, FiniteDifferenceOptions{
		order:     2
		direction: .forward
	}) {
		assert false, 'expected the center value to be used and rejected'
	}
}

fn test_finite_difference_huge_offset_does_not_overflow() {
	f := func.Fn.new(f: fd_huge_offset)
	// One ulp of 1e308 is 2^971; a four-ulp step keeps every stencil point
	// exactly representable against the offset.
	h := math.pow(2.0, 973)
	for direction in [FiniteDifferenceDirection.central, FiniteDifferenceDirection.forward,
		FiniteDifferenceDirection.backward] {
		result := finite_difference(f, 0.0, h, FiniteDifferenceOptions{
			order:     4
			direction: direction
		})!
		assert math.abs(result.value - 1.0) < 1e-9
	}
}

fn test_finite_difference_rejects_invalid_steps() {
	f := func.Fn.new(f: fd_sin)
	for step in [0.0, -1e-3, math.nan(), math.inf(1)] {
		finite_difference(f, 1.0, step, FiniteDifferenceOptions{}) or {
			assert err.code() == 4
			continue
		}
		assert false, 'expected step ${step} to be rejected'
	}
}

fn test_finite_difference_rejects_invalid_central_orders() {
	f := func.Fn.new(f: fd_sin)
	for order in [0, 1, 3, 5, 7, 10] {
		finite_difference(f, 1.0, 1e-3, FiniteDifferenceOptions{
			order:     order
			direction: .central
		}) or {
			assert err.code() == 4
			continue
		}
		assert false, 'expected central order ${order} to be rejected'
	}
}

fn test_finite_difference_rejects_invalid_one_sided_orders() {
	f := func.Fn.new(f: fd_sin)
	for order in [0, 5, -1] {
		finite_difference(f, 1.0, 1e-3, FiniteDifferenceOptions{
			order:     order
			direction: .forward
		}) or {
			assert err.code() == 4
			continue
		}
		assert false, 'expected forward order ${order} to be rejected'
	}
}

fn test_finite_difference_rejects_non_finite_point() {
	f := func.Fn.new(f: fd_sin)
	finite_difference(f, math.nan(), 1e-3, FiniteDifferenceOptions{}) or {
		assert err.code() == 4
		return
	}
	assert false, 'expected a non-finite point to be rejected'
}

fn test_finite_difference_rejects_unrepresentable_steps() {
	f := func.Fn.new(f: fd_sin)
	finite_difference(f, 1e300, 1e-3, FiniteDifferenceOptions{}) or {
		assert err.code() == 4
		return
	}
	assert false, 'expected an unrepresentable step to be rejected'
}

fn test_finite_difference_rejects_non_finite_function_values() {
	f := func.Fn.new(f: fd_non_finite)
	finite_difference(f, 1.0, 1e-3, FiniteDifferenceOptions{}) or {
		assert err.code() == 9
		return
	}
	assert false, 'expected a non-finite function value to be rejected'
}
