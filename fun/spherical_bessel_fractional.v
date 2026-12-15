module fun

import math

// half_integer_exact is the distance below which a real order is treated as an
// exact integer or half-integer. Both are exactly representable in f64, so this
// only absorbs rounding from expressions such as `f64(n) + 0.5`.
const half_integer_exact = 1e-12

// half_integer_guard matches the 1e-4 band used by near_integer_order in
// bessel_yv/bessel_kv: closer than this to a half-integer, the Y and K
// reflection formulas lose too many digits to cancellation.
const half_integer_guard = 1e-4

// spherical_bessel_fractional_check validates the shared domain of the
// real-order spherical Bessel functions: a finite non-negative order and a
// finite non-negative argument.
fn spherical_bessel_fractional_check(order f64, x f64, name string) ! {
	if math.is_nan(order) || math.is_inf(order, 0) || order < 0.0 {
		return error('${name}: order must be finite and non-negative')
	}
	if math.is_nan(x) || math.is_inf(x, 0) || x < 0.0 {
		return error('${name}: argument must be finite and non-negative')
	}
}

// exact_integer_order returns order as an int when it is an integer to within
// rounding error, and none otherwise.
fn exact_integer_order(order f64) ?int {
	n := math.floor(order + 0.5)
	if math.abs(order - n) < half_integer_exact {
		return int(n)
	}
	return none
}

// exact_half_integer_shift returns order + 1/2 as an int when that sum is an
// integer to within rounding error, and none otherwise. This is the case where
// the cylindrical function J/Y/I/K_{order+1/2} has integer order.
fn exact_half_integer_shift(order f64) ?int {
	m := math.floor(order + 1.0)
	if math.abs(order + 0.5 - m) < half_integer_exact {
		return int(m)
	}
	return none
}

// near_half_integer_order reports whether order is within half_integer_guard of
// n + 1/2, where the Y and K reflection formulas lose too many digits. It is
// the same test as near_integer_order applied to order + 1/2.
fn near_half_integer_order(order f64) bool {
	return math.abs(math.cos(math.pi * order)) < half_integer_guard
}

// spherical_scale is sqrt(pi/(2x)), written as a quotient of square roots so
// that it stays finite for subnormal x where pi/(2x) would overflow.
fn spherical_scale(x f64) f64 {
	return math.sqrt(math.pi / 2.0) / math.sqrt(x)
}

// spherical_bessel_jv returns the spherical Bessel function of the first kind
// j_order(x) = sqrt(pi/(2x)) J_{order+1/2}(x) for real non-negative order and
// non-negative argument x.
//
// Integer orders use the stable integer spherical implementation and
// half-integer orders use the integer-order cylindrical J; every other order
// calls bessel_jv. At x = 0 the value is 1 for order 0 and 0 for order > 0.
// Negative orders, negative arguments and non-finite inputs are rejected with
// an error, and a non-finite result is reported as an error.
pub fn spherical_bessel_jv(order f64, x f64) !f64 {
	spherical_bessel_fractional_check(order, x, 'fun.spherical_bessel_jv') or {
		return err
	}
	if x == 0.0 {
		return if order == 0.0 { 1.0 } else { 0.0 }
	}
	mut value := 0.0
	if n := exact_integer_order(order) {
		value = spherical_bessel_jn(n, x)
	} else if m := exact_half_integer_shift(order) {
		value = spherical_scale(x) * bessel_jn(m, x)
	} else {
		value = spherical_scale(x) * bessel_jv(order + 0.5, x)!
	}
	if !finite_bessel(value) {
		return error('fun.spherical_bessel_jv: result is not finite')
	}
	return value
}

// spherical_bessel_yv returns the spherical Bessel function of the second kind
// y_order(x) = sqrt(pi/(2x)) Y_{order+1/2}(x) for real non-negative order and
// non-negative argument x.
//
// Integer orders use the stable integer spherical implementation and
// half-integer orders use the integer-order cylindrical Y. Every other order
// calls bessel_yv, so orders within 1e-4 of a half-integer are rejected: the
// reflection formula loses too many digits there, and bessel_yn covers the
// half-integer limit. At x = 0 the value is -inf. Negative orders, negative
// arguments and non-finite inputs are rejected with an error, and a non-finite
// result is reported as an error.
pub fn spherical_bessel_yv(order f64, x f64) !f64 {
	spherical_bessel_fractional_check(order, x, 'fun.spherical_bessel_yv') or {
		return err
	}
	if x == 0.0 {
		return math.inf(-1)
	}
	mut value := 0.0
	if n := exact_integer_order(order) {
		value = spherical_bessel_yn(n, x)
	} else if near_half_integer_order(order) {
		if m := exact_half_integer_shift(order) {
			value = spherical_scale(x) * bessel_yn(m, x)
		} else {
			return error('fun.spherical_bessel_yv: order is too close to a half-integer; use fun.bessel_yn')
		}
	} else {
		value = spherical_scale(x) * bessel_yv(order + 0.5, x)!
	}
	if !finite_bessel(value) {
		return error('fun.spherical_bessel_yv: result is not finite')
	}
	return value
}

// spherical_bessel_iv returns the modified spherical Bessel function of the
// first kind i_order(x) = sqrt(pi/(2x)) I_{order+1/2}(x) for real non-negative
// order and non-negative argument x.
//
// Integer orders use the stable integer spherical implementation and
// half-integer orders use the integer-order cylindrical I; every other order
// calls bessel_iv. At x = 0 the value is 1 for order 0 and 0 for order > 0.
// i_order grows like exp(x)/(2x), so the result overflows f64 for large x and
// that overflow is reported as an error rather than silently clamped. Negative
// orders, negative arguments and non-finite inputs are rejected with an error.
pub fn spherical_bessel_iv(order f64, x f64) !f64 {
	spherical_bessel_fractional_check(order, x, 'fun.spherical_bessel_iv') or {
		return err
	}
	if x == 0.0 {
		return if order == 0.0 { 1.0 } else { 0.0 }
	}
	mut value := 0.0
	if n := exact_integer_order(order) {
		value = spherical_bessel_in(n, x)
	} else if m := exact_half_integer_shift(order) {
		value = spherical_scale(x) * bessel_in(m, x)
	} else {
		value = spherical_scale(x) * bessel_iv(order + 0.5, x)!
	}
	if !finite_bessel(value) {
		return error('fun.spherical_bessel_iv: result is not finite')
	}
	return value
}

// spherical_bessel_kv returns the modified spherical Bessel function of the
// second kind k_order(x) = sqrt(pi/(2x)) K_{order+1/2}(x) for real non-negative
// order and non-negative argument x.
//
// Integer orders use the stable integer spherical implementation and
// half-integer orders use the integer-order cylindrical K. Every other order
// calls bessel_kv, so orders within 1e-4 of a half-integer are rejected: the
// reflection formula loses too many digits there, and bessel_kn covers the
// half-integer limit. At x = 0 the value is +inf. Negative orders, negative
// arguments and non-finite inputs are rejected with an error, and a non-finite
// result is reported as an error.
pub fn spherical_bessel_kv(order f64, x f64) !f64 {
	spherical_bessel_fractional_check(order, x, 'fun.spherical_bessel_kv') or {
		return err
	}
	if x == 0.0 {
		return math.inf(1)
	}
	mut value := 0.0
	if n := exact_integer_order(order) {
		value = spherical_bessel_kn(n, x)
	} else if near_half_integer_order(order) {
		if m := exact_half_integer_shift(order) {
			value = spherical_scale(x) * bessel_kn(m, x)
		} else {
			return error('fun.spherical_bessel_kv: order is too close to a half-integer; use fun.bessel_kn')
		}
	} else {
		value = spherical_scale(x) * bessel_kv(order + 0.5, x)!
	}
	if !finite_bessel(value) {
		return error('fun.spherical_bessel_kv: result is not finite')
	}
	return value
}
