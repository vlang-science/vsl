module deriv

import math
import vsl.errors
import vsl.func

// FiniteDifferenceDirection selects the orientation of a finite-difference
// stencil relative to the evaluation point.
pub enum FiniteDifferenceDirection {
	central
	forward
	backward
}

// FiniteDifferenceOptions configures finite_difference.
pub struct FiniteDifferenceOptions {
pub:
	// order is the truncation order of the stencil. Central stencils accept
	// 2, 4, 6, or 8; forward and backward stencils accept 1, 2, 3, or 4.
	order int = 4
	// direction selects the stencil orientation. The default is central.
	direction FiniteDifferenceDirection = .central
}

// FiniteDifferenceResult contains a fixed-step derivative estimate.
pub struct FiniteDifferenceResult {
pub:
	// value is the Richardson-extrapolated derivative estimate.
	value f64
	// error is the estimated absolute error of value.
	error f64
	// evaluations counts the function calls used by both stencil levels.
	evaluations int
}

struct FiniteDifferenceStencil {
	offsets []int
	weights []f64
	order   int
	central bool
}

fn finite_difference_stencil(direction FiniteDifferenceDirection, order int) !FiniteDifferenceStencil {
	if direction == .central {
		match order {
			2 {
				return FiniteDifferenceStencil{
					offsets: [-1, 0, 1]
					weights: [-0.5, 0.0, 0.5]
					order:   2
					central: true
				}
			}
			4 {
				return FiniteDifferenceStencil{
					offsets: [-2, -1, 0, 1, 2]
					weights: [1.0 / 12.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, -1.0 / 12.0]
					order:   4
					central: true
				}
			}
			6 {
				return FiniteDifferenceStencil{
					offsets: [-3, -2, -1, 0, 1, 2, 3]
					weights: [-1.0 / 60.0, 3.0 / 20.0, -3.0 / 4.0, 0.0, 3.0 / 4.0, -3.0 / 20.0,
						1.0 / 60.0]
					order:   6
					central: true
				}
			}
			8 {
				return FiniteDifferenceStencil{
					offsets: [-4, -3, -2, -1, 0, 1, 2, 3, 4]
					weights: [1.0 / 280.0, -4.0 / 105.0, 1.0 / 5.0, -4.0 / 5.0, 0.0, 4.0 / 5.0,
						-1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0]
					order:   8
					central: true
				}
			}
			else {}
		}
	} else {
		match order {
			1 {
				return FiniteDifferenceStencil{
					offsets: [0, 1]
					weights: [-1.0, 1.0]
					order:   1
				}
			}
			2 {
				return FiniteDifferenceStencil{
					offsets: [0, 1, 2]
					weights: [-3.0 / 2.0, 2.0, -1.0 / 2.0]
					order:   2
				}
			}
			3 {
				return FiniteDifferenceStencil{
					offsets: [0, 1, 2, 3]
					weights: [-11.0 / 6.0, 3.0, -3.0 / 2.0, 1.0 / 3.0]
					order:   3
				}
			}
			4 {
				return FiniteDifferenceStencil{
					offsets: [0, 1, 2, 3, 4]
					weights: [-25.0 / 12.0, 4.0, -3.0, 4.0 / 3.0, -1.0 / 4.0]
					order:   4
				}
			}
			else {}
		}
	}
	return errors.error('unsupported finite-difference order for the selected direction',
		.einval)
}

fn finite_difference_point(f func.Fn, x f64, offset int, step f64) !f64 {
	point := x + f64(offset) * step
	if offset != 0 && point == x {
		return errors.error('finite-difference stencil point is not representable', .einval)
	}
	if !finite_deriv_value(point) {
		return errors.error('finite-difference stencil point is not finite', .einval)
	}
	return f.safe_eval(point)
}

fn finite_difference_estimate(f func.Fn, x f64, step f64, stencil FiniteDifferenceStencil) !f64 {
	mut sum := 0.0
	if stencil.central {
		half_width := stencil.offsets.len / 2
		for k in 1 .. half_width + 1 {
			plus := finite_difference_point(f, x, k, step)!
			minus := finite_difference_point(f, x, -k, step)!
			sum += stencil.weights[half_width + k] * (plus - minus)
		}
		return sum / step
	}

	// One-sided stencils: weights sum to zero, so differencing against the
	// baseline keeps a large finite offset from overflowing the weighted sum.
	base := finite_difference_point(f, x, 0, step)!
	for i in 1 .. stencil.offsets.len {
		value := finite_difference_point(f, x, stencil.offsets[i], step)!
		sum += stencil.weights[i] * (value - base)
	}
	return sum / step
}

fn finite_difference_evaluations(stencil FiniteDifferenceStencil) int {
	if stencil.central {
		// The centre point has a zero first-derivative weight and is not used.
		return (stencil.offsets.len - 1) * 2
	}
	return stencil.offsets.len * 2
}

// finite_difference estimates the first derivative of f at x with a fixed
// stencil of the requested order and direction. h must be positive and finite.
//
// The stencil is evaluated at h and h/2; the two estimates are combined with
// Richardson extrapolation, which removes the leading O(h^order) truncation
// term, and their difference supplies the absolute error estimate. Central
// stencils never evaluate f at x itself; one-sided stencils difference each
// value against f(x), so a large finite offset does not overflow the weighted
// sum.
//
// A non-finite x, h, stencil point, or function value, an unsupported order,
// or a step too small to change a stencil point returns an error.
pub fn finite_difference(f func.Fn, x f64, h f64, options FiniteDifferenceOptions) !FiniteDifferenceResult {
	if !finite_deriv_value(x) {
		return errors.error('finite-difference point must be finite', .einval)
	}
	if !finite_deriv_value(h) || h <= 0.0 {
		return errors.error('finite-difference step must be positive and finite', .einval)
	}
	stencil := finite_difference_stencil(options.direction, options.order)!
	step := if options.direction == .backward { -h } else { h }
	half_step := step * 0.5
	if half_step == 0.0 || !finite_deriv_value(half_step) {
		return errors.error('finite-difference half step is not representable', .einval)
	}

	coarse := finite_difference_estimate(f, x, step, stencil)!
	fine := finite_difference_estimate(f, x, half_step, stencil)!
	factor := math.pow(2.0, f64(stencil.order)) - 1.0
	value := fine + (fine - coarse) / factor
	estimate := math.abs(fine - coarse) / factor
	if !finite_deriv_value(value) || !finite_deriv_value(estimate) {
		return errors.error('finite-difference estimate is not finite', .ebadfunc)
	}
	return FiniteDifferenceResult{
		value:       value
		error:       estimate
		evaluations: finite_difference_evaluations(stencil)
	}
}
