module deriv

import math

// assert_dual_close checks both parts of a dual number to a relative tolerance.
fn assert_dual_close(got Dual, val f64, dval f64) {
	assert math.abs(got.val - val) <= 1e-14 * math.abs(val), 'val: got ${got.val}, want ${val}'
	assert math.abs(got.deriv - dval) <= 1e-14 * math.abs(dval), 'deriv: got ${got.deriv}, want ${dval}'
}

fn test_dual_constructors() {
	assert_dual_close(Dual.constant(2.5), 2.5, 0.0)
	assert_dual_close(Dual.variable(2.5), 2.5, 1.0)
}

fn test_dual_add() {
	assert_dual_close(Dual{3.0, 2.0} + Dual{4.0, 5.0}, 7.0, 7.0)
}

fn test_dual_sub() {
	assert_dual_close(Dual{3.0, 2.0} - Dual{4.0, 5.0}, -1.0, -3.0)
}

fn test_dual_mul() {
	// 2 * 4 + 3 * 5
	assert_dual_close(Dual{3.0, 2.0} * Dual{4.0, 5.0}, 12.0, 23.0)
}

fn test_dual_div() {
	// (2 * 4 - 3 * 5) / 4^2
	assert_dual_close(Dual{3.0, 2.0} / Dual{4.0, 5.0}, 0.75, -0.4375)
}

fn test_dual_div_large_divisor() {
	// (1e200)^2 overflows to Inf, which would flush the derivative to zero.
	assert_dual_close(Dual{3e200, 2.0} / Dual{1e200, 1.0}, 3.0, -1e-200)
}

fn test_dual_div_small_divisor() {
	// (1e-200)^2 underflows to zero, which would make the derivative infinite.
	assert_dual_close(Dual{3e-200, 2.0} / Dual{1e-200, 1.0}, 3.0, -1e200)
}

fn test_dual_exp() {
	assert_dual_close(Dual{0.0, 3.0}.exp(), 1.0, 3.0)
	assert_dual_close(Dual{2.0, 3.0}.exp(), math.exp(2.0), 3.0 * math.exp(2.0))
}

fn test_dual_log() {
	assert_dual_close(Dual{1.0, 3.0}.log(), 0.0, 3.0)
	assert_dual_close(Dual{4.0, 3.0}.log(), math.log(4.0), 0.75)
}

fn test_dual_log_at_zero() {
	y := Dual.variable(0.0).log()
	assert math.is_inf(y.val, -1)
	assert math.is_inf(y.deriv, 1)
}

fn test_dual_log_negative_is_nan() {
	y := Dual.variable(-2.0).log()
	assert math.is_nan(y.val)
	assert math.is_nan(y.deriv)
}

fn test_dual_matrix_mul() {
	a := [
		[Dual{1.0, 1.0}, Dual{2.0, 0.0}],
		[Dual{3.0, 0.0}, Dual{4.0, 2.0}],
	]
	b := [
		[Dual{5.0, 0.0}, Dual{6.0, 1.0}],
		[Dual{7.0, 3.0}, Dual{8.0, 0.0}],
	]
	c := dual_matrix_mul(a, b)!
	assert_dual_close(c[0][0], 19.0, 11.0)
	assert_dual_close(c[0][1], 22.0, 7.0)
	assert_dual_close(c[1][0], 43.0, 26.0)
	assert_dual_close(c[1][1], 50.0, 19.0)
}

fn test_dual_matrix_mul_propagates_zero_times_nan() {
	zero := [[Dual.constant(0.0)]]
	c := dual_matrix_mul(zero, [[Dual{math.nan(), 0.0}]])!
	assert math.is_nan(c[0][0].val)
	assert math.is_nan(c[0][0].deriv)
	// A NaN confined to the derivative must not contaminate the value.
	d := dual_matrix_mul(zero, [[Dual{1.0, math.nan()}]])!
	assert d[0][0].val == 0.0
	assert math.is_nan(d[0][0].deriv)
}

fn test_dual_matrix_mul_propagates_zero_times_inf() {
	c := dual_matrix_mul([[Dual.constant(0.0)]], [[Dual.constant(math.inf(1))]])!
	assert math.is_nan(c[0][0].val)
	assert math.is_nan(c[0][0].deriv)
}

fn test_dual_matrix_mul_rejects_empty() {
	if _ := dual_matrix_mul([][]Dual{}, [][]Dual{}) {
		assert false, 'expected an error for empty input'
	}
}

fn test_dual_matrix_mul_rejects_mismatched_sizes() {
	a := [][]Dual{len: 2, init: []Dual{len: 2}}
	b := [][]Dual{len: 3, init: []Dual{len: 3}}
	if _ := dual_matrix_mul(a, b) {
		assert false, 'expected an error for mismatched sizes'
	}
}

fn test_dual_matrix_mul_rejects_non_square_left() {
	a := [][]Dual{len: 2, init: []Dual{len: 3}}
	b := [][]Dual{len: 2, init: []Dual{len: 2}}
	if _ := dual_matrix_mul(a, b) {
		assert false, 'expected an error for a non-square left operand'
	}
}

fn test_dual_matrix_mul_rejects_non_square_right() {
	a := [][]Dual{len: 2, init: []Dual{len: 2}}
	b := [[Dual{}, Dual{}], [Dual{}]]
	if _ := dual_matrix_mul(a, b) {
		assert false, 'expected an error for a ragged right operand'
	}
}

fn test_dual_matrix_pow_zero_is_identity() {
	t := [
		[Dual{2.0, 1.0}, Dual{3.0, 4.0}],
		[Dual{5.0, 6.0}, Dual{7.0, 8.0}],
	]
	p := dual_matrix_pow(t, 0)!
	assert p == [
		[Dual.constant(1.0), Dual.constant(0.0)],
		[Dual.constant(0.0), Dual.constant(1.0)],
	]
}

fn test_dual_matrix_pow_matches_repeated_multiplication() {
	// Small integer entries keep every product exact.
	t := [
		[Dual{1.0, 1.0}, Dual{2.0, 0.0}],
		[Dual{1.0, 3.0}, Dual{-1.0, 2.0}],
	]
	mut expected := t.clone()
	for exponent in 1 .. 10 {
		assert dual_matrix_pow(t, exponent)! == expected, 'exponent ${exponent}'
		expected = dual_matrix_mul(expected, t)!
	}
}

fn test_dual_matrix_pow_one_preserves_infinite_entries() {
	t := [
		[Dual.constant(math.inf(1)), Dual.constant(2.0)],
		[Dual.constant(3.0), Dual.constant(4.0)],
	]
	assert dual_matrix_pow(t, 1)! == t
}

fn test_dual_matrix_pow_one_does_not_alias_input() {
	t := [[Dual.constant(2.0)]]
	mut p := dual_matrix_pow(t, 1)!
	p[0][0] = Dual.constant(9.0)
	assert t[0][0] == Dual.constant(2.0)
}

fn test_dual_matrix_pow_rejects_empty() {
	if _ := dual_matrix_pow([][]Dual{}, 2) {
		assert false, 'expected an error for empty input'
	}
}

fn test_dual_matrix_pow_rejects_non_square() {
	// Exponent 0 never multiplies, so this exercises pow's own shape check.
	if _ := dual_matrix_pow([][]Dual{len: 2, init: []Dual{len: 3}}, 0) {
		assert false, 'expected an error for a non-square matrix'
	}
}

fn test_dual_matrix_pow_rejects_negative_exponent() {
	if _ := dual_matrix_pow([[Dual.constant(2.0)]], -1) {
		assert false, 'expected an error for a negative exponent'
	}
}

fn test_dual_tagged_transfer_matrix_sensitivity() {
	// T(h) = [[1, exp(h)], [1, 0]] evaluated at h = 0 (first derivative w.r.t. h)
	h := Dual.variable(0.0)
	t := [
		[Dual.constant(1.0), h.exp()],
		[Dual.constant(1.0), Dual.constant(0.0)],
	]
	t12 := dual_matrix_pow(t, 12)!
	assert math.abs(t12[0][0].val - 233.0) < 1e-12
	assert math.abs(t12[0][0].deriv - 744.0) < 1e-12
	// Independent direct traversal-count recurrence verification
	mut a, mut b := i64(1), i64(0)
	mut da, mut db := i64(0), i64(0)
	for _ in 0 .. 12 {
		da, db = da + db + b, da
		a, b = a + b, a
	}
	assert a == 233 && da == 744
	assert math.abs(t12[0][0].val - f64(a)) < 1e-12
	assert math.abs(t12[0][0].deriv - f64(da)) < 1e-12
}
