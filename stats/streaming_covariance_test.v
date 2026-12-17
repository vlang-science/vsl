module stats

import math

fn assert_sc_close(actual f64, expected f64, tol f64) {
	assert !math.is_nan(actual) && !math.is_inf(actual, 0), 'non-finite ${actual}'
	assert math.abs(actual - expected) <= tol, 'got ${actual:.17g}, expected ${expected:.17g}'
}

// assert_sc_rel checks a nonzero expectation to a relative tolerance.
fn assert_sc_rel(actual f64, expected f64, tol f64) {
	assert_sc_close(actual / expected, 1.0, tol)
}

fn covariance_of(xs []f64, ys []f64) !StreamingCovariance {
	mut acc := StreamingCovariance.new()
	for i, x in xs {
		acc.push(x, ys[i])!
	}
	return acc
}

const pair_x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
const pair_y = [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]

// Pearson correlation of pair_x and pair_y: 14.5 / 17.5.
const pair_r = 29.0 / 35.0

fn test_streaming_covariance_merge_and_cross_fourth_moment() {
	mut sc1 := StreamingCovariance.new()
	mut sc2 := StreamingCovariance.new()
	for i in 0 .. 10 {
		x := f64(i) - 4.5
		y := 2.0 * x
		if i < 3 {
			sc1.push(x, y)!
		} else {
			sc2.push(x, y)!
		}
	}
	scm := sc1.merge(sc2)
	assert_sc_close(scm.correlation()!, 1.0, 1e-14)
	assert_sc_close(scm.covariance(0)!, 16.5, 1e-13)
	assert scm.normalized_cross_fourth_moment()! > 1.0
}

fn test_large_magnitude_correlation() {
	for scale in [1e-150, 1e-100, 1.0, 1e77, 1e100, 1e150] {
		xs := pair_x.map(it * scale)
		ys := pair_y.map(it * scale)
		full := covariance_of(xs, ys)!
		assert_sc_close(full.correlation()!, pair_r, 1e-14)
		assert_sc_rel(full.covariance(1)!, 2.9 * scale * scale, 1e-13)
		flipped := covariance_of(xs, ys.map(-it))!
		assert_sc_close(flipped.correlation()!, -pair_r, 1e-14)
		merged := covariance_of(xs[..2], ys[..2])!.merge(covariance_of(xs[2..], ys[2..])!)
		assert_sc_close(merged.correlation()!, pair_r, 1e-14)
		assert_sc_rel(merged.covariance(1)!, 2.9 * scale * scale, 1e-13)
	}
}

fn test_correlation_is_clamped_to_unit_interval() {
	// Exactly collinear data whose unclamped ratio rounds past 1 for many slopes.
	for i in 1 .. 200 {
		slope := 0.1 * f64(i)
		xs := []f64{len: 12, init: math.sin(f64(index * i))}
		up := covariance_of(xs, xs.map(it * slope))!.correlation()!
		assert up <= 1.0
		assert_sc_close(up, 1.0, 1e-13)
		down := covariance_of(xs, xs.map(-it * slope))!.correlation()!
		assert down >= -1.0
		assert_sc_close(down, -1.0, 1e-13)
	}
}

fn test_correlation_of_constant_marginal_is_zero() {
	acc := covariance_of(pair_x, []f64{len: pair_x.len, init: 3.0})!
	assert acc.correlation()! == 0.0
	assert acc.covariance(0)! == 0.0
}

fn test_covariance_zero_count_merges_are_identities() {
	empty := StreamingCovariance.new()
	acc := covariance_of(pair_x, pair_y)!
	assert empty.merge(acc) == acc
	assert acc.merge(empty) == acc
	both := empty.merge(StreamingCovariance.new())
	assert both == empty
	if _ := both.covariance(0) {
		assert false, 'expected covariance error when empty'
	}
	if _ := both.correlation() {
		assert false, 'expected correlation error when empty'
	}
	if _ := both.normalized_cross_fourth_moment() {
		assert false, 'expected cross moment error when empty'
	}
}

fn test_covariance_rejects_invalid_ddof_and_insufficient_count() {
	acc := covariance_of([1.0, 2.0], [3.0, 5.0])!
	for ddof in [-1, 2, 3, max_int] {
		if _ := acc.covariance(ddof) {
			assert false, 'expected error for ddof=${ddof}'
		}
	}
	assert acc.covariance(1)! == 1.0
	if _ := covariance_of([1.0], [3.0])!.correlation() {
		assert false, 'expected correlation error for n=1'
	}
}

fn test_rejected_covariance_input_leaves_accumulator_unchanged() {
	mut acc := covariance_of(pair_x, pair_y)!
	before := acc
	for bad in [math.nan(), math.inf(1), math.inf(-1)] {
		if _ := acc.push(bad, 1.0) {
			assert false, 'expected error for x=${bad}'
		}
		if _ := acc.push(1.0, bad) {
			assert false, 'expected error for y=${bad}'
		}
		assert acc == before
	}
	mut wide := covariance_of([-1.7e308], [1.0])!
	if _ := wide.push(1.7e308, 1.0) {
		assert false, 'expected error for an overflowing deviation'
	}
	assert wide == covariance_of([-1.7e308], [1.0])!
}

fn test_covariance_refuses_overflowed_sums() {
	// Squared deviations of x overflow; a naive ratio would report 0.
	acc := covariance_of(pair_x.map(it * 1e200), pair_y)!
	if r := acc.correlation() {
		assert false, 'expected correlation error, got ${r}'
	}
	if c := covariance_of(pair_x.map(it * 1e200), pair_y.map(it * 1e200))!.covariance(0) {
		assert false, 'expected covariance error, got ${c}'
	}
	// x^2 * y^2 overflows here although the correlation is well defined.
	if m := covariance_of(pair_x.map(it * 1e100), pair_y.map(it * 1e100))!.normalized_cross_fourth_moment() {
		assert false, 'expected cross moment error, got ${m}'
	}
}

// assert_covariance_matches checks every statistic of got against want.
fn assert_covariance_matches(got StreamingCovariance, want StreamingCovariance, scale_x f64, scale_y f64) ! {
	assert got.n == want.n
	assert_sc_close(got.correlation()!, want.correlation()!, 1e-14)
	assert_sc_rel(got.covariance(1)!, want.covariance(1)! * scale_x * scale_y, 1e-13)
	assert_sc_rel(got.normalized_cross_fourth_moment()!, want.normalized_cross_fourth_moment()!,
		1e-14)
}

fn test_tiny_magnitude_correlation_matches_sequential_and_split_merges() {
	// The co-moment of 1e-200 data is near 1e-400, which underflows in data units.
	for scales in [[1e-200, 1e-200], [1e-300, 1e-300], [1e-160, 1e-160], [1e-200, 1.0], [1.0, 1e-300],
		[1e-300, 1e100]] {
		xs := pair_x.map(it * scales[0])
		ys := pair_y.map(it * scales[1])
		full := covariance_of(xs, ys)!
		assert_sc_close(full.correlation()!, pair_r, 1e-14)
		flipped := covariance_of(xs, ys.map(-it))!
		assert_sc_close(flipped.correlation()!, -pair_r, 1e-14)
		expected_cov := 2.9 * scales[0] * scales[1]
		if math.abs(expected_cov) > 1e-290 {
			assert_sc_rel(full.covariance(1)!, expected_cov, 1e-13)
		} else {
			// Covariance stays in data units, where it is below the normal range.
			assert math.abs(full.covariance(1)!) < 1e-290
		}
		for split in 1 .. xs.len {
			left := covariance_of(xs[..split], ys[..split])!
			right := covariance_of(xs[split..], ys[split..])!
			for merged in [left.merge(right), right.merge(left)] {
				assert merged.n == full.n
				assert_sc_close(merged.correlation()!, pair_r, 1e-14)
				assert_sc_close(merged.covariance(1)!, full.covariance(1)!, math.max(math.abs(expected_cov) * 1e-13, 1e-300))
				assert_sc_rel(merged.normalized_cross_fourth_moment()!, full.normalized_cross_fourth_moment()!,
					1e-14)
			}
		}
	}
}

fn test_tiny_magnitude_cross_fourth_moment_is_exact() {
	// E[X^2 Y^2] / (E[X^2] E[Y^2]) is 1 when y is constant, at every scale.
	for scale in [1.0, 1e-80, 1e-100, 1e-150, 1e-200, 1e-300, 1e70] {
		xs := [1.0 * scale, 2.0 * scale]
		ys := [0.1 * scale, 0.1 * scale]
		full := covariance_of(xs, ys)!
		assert_sc_close(full.normalized_cross_fourth_moment()!, 1.0, 1e-15)
		merged := covariance_of(xs[..1], ys[..1])!.merge(covariance_of(xs[1..], ys[1..])!)
		assert_sc_close(merged.normalized_cross_fourth_moment()!, 1.0, 1e-15)
	}
	// A non-trivial value: (25 * 34 + 4 * 9 + 36 * 1) * 3 / ((25 + 4 + 36) * (34 + 9 + 1)).
	expected := (25.0 * 34.0 + 4.0 * 9.0 + 36.0 * 1.0) * 3.0 / (65.0 * 44.0)
	unit := covariance_of([5.0, 2.0, 6.0], [34.0, 9.0, 1.0].map(math.sqrt(it)))!
	assert_sc_close(unit.normalized_cross_fourth_moment()!, expected, 1e-14)
	for scale in [1e-80, 1e-200, 1e-300] {
		tiny := covariance_of([5.0 * scale, 2.0 * scale, 6.0 * scale], [34.0, 9.0, 1.0].map(math.sqrt(it) * scale))!
		assert_sc_close(tiny.normalized_cross_fourth_moment()!, expected, 1e-14)
	}
}

fn test_differently_scaled_covariance_partitions_merge_exactly() {
	// Partitions whose deviations differ by 2^20 and 2^40 in magnitude. The
	// reference applies exact power-of-two shifts that keep every product normal.
	base_x := [3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 2.0, -6.0, 5.0, 3.0]
	base_y := [2.0, 7.0, -1.0, 8.0, 2.0, -8.0, 1.0, 8.0, -2.0, 8.0]
	shift := [0, 0, 0, 0, 20, 20, 20, 40, 40, 40]
	for exponent in [-700, -1000, 0] {
		xs := []f64{len: base_x.len, init: math.ldexp(base_x[index], exponent + shift[index])}
		ys := []f64{len: base_y.len, init: math.ldexp(base_y[index], exponent + shift[index] - 3)}
		ref_xs := xs.map(math.ldexp(it, -exponent))
		ref_ys := ys.map(math.ldexp(it, -exponent))
		reference := covariance_of(ref_xs, ref_ys)!
		full := covariance_of(xs, ys)!
		unit := math.ldexp(1.0, exponent)
		if exponent == 0 {
			assert_covariance_matches(full, reference, unit, unit)!
		} else {
			assert full.n == reference.n
			assert_sc_close(full.correlation()!, reference.correlation()!, 1e-14)
			assert_sc_rel(full.normalized_cross_fourth_moment()!, reference.normalized_cross_fourth_moment()!,
				1e-14)
		}
		for split in 1 .. xs.len {
			left := covariance_of(xs[..split], ys[..split])!
			right := covariance_of(xs[split..], ys[split..])!
			for merged in [left.merge(right), right.merge(left)] {
				assert merged.n == full.n
				assert_sc_close(merged.correlation()!, full.correlation()!, 1e-14)
				assert_sc_rel(merged.normalized_cross_fourth_moment()!, full.normalized_cross_fourth_moment()!,
					1e-14)
				if exponent == 0 {
					assert_sc_rel(merged.covariance(0)!, full.covariance(0)!, 1e-13)
				}
			}
		}
	}
}

fn test_covariance_keeps_precision_at_large_offsets() {
	// Exactly representable inputs: x = 1e9 + i, y = 2^30 + y_i / 1024.
	xs := pair_x.map(1e9 + it)
	ys := pair_y.map(1073741824.0 + it / 1024.0)
	full := covariance_of(xs, ys)!
	assert_sc_close(full.correlation()!, pair_r, 1e-14)
	assert_sc_rel(full.covariance(1)!, 2.9 / 1024.0, 1e-13)
	for split in 1 .. xs.len {
		merged := covariance_of(xs[..split], ys[..split])!.merge(covariance_of(xs[split..],
			ys[split..])!)
		assert_sc_close(merged.correlation()!, pair_r, 1e-14)
		assert_sc_rel(merged.covariance(1)!, 2.9 / 1024.0, 1e-13)
	}
}

fn test_tiny_covariance_zero_count_merges_are_identities() {
	tiny := covariance_of(pair_x.map(it * 1e-200), pair_y.map(it * 1e-200))!
	empty := StreamingCovariance.new()
	assert empty.merge(tiny) == tiny
	assert tiny.merge(empty) == tiny
	// Constant tiny marginals still report zero correlation and covariance.
	constant := covariance_of(pair_x.map(it * 1e-200), []f64{len: pair_x.len, init: 3e-300})!
	assert constant.correlation()! == 0.0
	assert constant.covariance(0)! == 0.0
}

fn test_subnormal_step_covariance_mean_keeps_fractional_increments() {
	// b - a = 2^-1074, so the mean offset 3/4 * 2^-1074 is not representable in
	// data units. Correlation must stay exact across sequential and all split merges.
	a := math.ldexp(1.0, -1022)
	b := a + math.ldexp(1.0, -1074)
	assert b > a
	ys := [0.0, 1.0, 1.0, 1.0]
	for xs in [[a, b, b, b], [0.0, 1.0, 1.0, 1.0]] {
		assert_sc_close(covariance_of(xs, ys)!.correlation()!, 1.0, 1e-14)
		for split in 1 .. xs.len {
			left_c := covariance_of(xs[..split], ys[..split])!
			right_c := covariance_of(xs[split..], ys[split..])!
			for merged in [left_c.merge(right_c), right_c.merge(left_c)] {
				assert merged.n == 4
				assert_sc_close(merged.correlation()!, 1.0, 1e-14)
			}
		}
	}
	// Overflowed accumulated co-moment or marginal sum must be refused even when divided or paired with a constant marginal
	big512 := math.ldexp(1.0, 512)
	big511 := math.ldexp(1.0, 511)
	ov_cov := covariance_of([-big512, big512], [-big511, big511])!
	if v := ov_cov.covariance(0) {
		assert false, 'expected overflow error for covariance(0), got ${v}'
	}
	ov_const := covariance_of([-big512, big512], [1.0, 1.0])!
	if v := ov_const.correlation() {
		assert false, 'expected overflow error for correlation with constant marginal, got ${v}'
	}
}
