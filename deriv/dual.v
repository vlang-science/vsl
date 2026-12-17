module deriv

import math

// Dual is a first-order dual number val + deriv * eps (eps^2 = 0) for forward-mode
// automatic differentiation: val holds a value and deriv its derivative.
pub struct Dual {
pub:
	val   f64
	deriv f64
}

// Dual.constant creates a dual constant (x, 0).
pub fn Dual.constant(x f64) Dual {
	return Dual{
		val:   x
		deriv: 0.0
	}
}

// Dual.variable creates an independent variable (x, 1) differentiated w.r.t. itself.
pub fn Dual.variable(x f64) Dual {
	return Dual{
		val:   x
		deriv: 1.0
	}
}

// + adds two dual numbers.
pub fn (a Dual) + (b Dual) Dual {
	return Dual{
		val:   a.val + b.val
		deriv: a.deriv + b.deriv
	}
}

// - subtracts two dual numbers.
pub fn (a Dual) - (b Dual) Dual {
	return Dual{
		val:   a.val - b.val
		deriv: a.deriv - b.deriv
	}
}

// * multiplies two dual numbers using the product rule.
pub fn (a Dual) * (b Dual) Dual {
	return Dual{
		val:   a.val * b.val
		deriv: a.deriv * b.val + a.val * b.deriv
	}
}

// / divides two dual numbers using the quotient rule, written in terms of the
// quotient so that b.val is never squared (which overflows or underflows early).
pub fn (a Dual) / (b Dual) Dual {
	q := a.val / b.val
	return Dual{
		val:   q
		deriv: (a.deriv - q * b.deriv) / b.val
	}
}

// exp returns exp(a) = (exp(v), exp(v) * dv).
pub fn (a Dual) exp() Dual {
	e := math.exp(a.val)
	return Dual{
		val:   e
		deriv: e * a.deriv
	}
}

// log returns log(a) = (log(v), dv / v). Both parts are NaN for v < 0, where the
// real logarithm is undefined.
pub fn (a Dual) log() Dual {
	if a.val < 0.0 {
		return Dual{
			val:   math.nan()
			deriv: math.nan()
		}
	}
	return Dual{
		val:   math.log(a.val)
		deriv: a.deriv / a.val
	}
}

// dual_matrix_mul multiplies two square Dual matrices, propagating first-order
// sensitivities through matrix products. Zero entries are not skipped, so NaN and
// Inf propagate according to IEEE 754 (0 * NaN and 0 * Inf are NaN).
pub fn dual_matrix_mul(a [][]Dual, b [][]Dual) ![][]Dual {
	n := a.len
	if n == 0 || b.len != n {
		return error('deriv.dual_matrix_mul: matrices must be non-empty square of equal size')
	}
	for i in 0 .. n {
		if a[i].len != n || b[i].len != n {
			return error('deriv.dual_matrix_mul: matrices must be square')
		}
	}
	mut out := [][]Dual{len: n, init: []Dual{len: n}}
	for i in 0 .. n {
		for k in 0 .. n {
			aik := a[i][k]
			for j in 0 .. n {
				out[i][j] = out[i][j] + aik * b[k][j]
			}
		}
	}
	return out
}

// dual_matrix_pow computes a^exponent by binary exponentiation on a square
// matrix of Dual numbers. An exponent of 0 returns the identity matrix.
pub fn dual_matrix_pow(a [][]Dual, exponent int) ![][]Dual {
	n := a.len
	if n == 0 || exponent < 0 {
		return error('deriv.dual_matrix_pow: require non-empty square matrix and exponent >= 0')
	}
	for row in a {
		if row.len != n {
			return error('deriv.dual_matrix_pow: matrix must be square')
		}
	}
	if exponent == 0 {
		mut identity := [][]Dual{len: n, init: []Dual{len: n}}
		for i in 0 .. n {
			identity[i][i] = Dual.constant(1.0)
		}
		return identity
	}
	mut base := [][]Dual{len: n}
	for i in 0 .. n {
		base[i] = a[i].clone()
	}
	mut e := exponent
	for e & 1 == 0 {
		base = dual_matrix_mul(base, base)!
		e >>= 1
	}
	// Seed with the lowest set power rather than the identity, whose zeros would
	// turn infinite entries of base into NaN.
	mut result := base.clone()
	e >>= 1
	for e > 0 {
		base = dual_matrix_mul(base, base)!
		if e & 1 == 1 {
			result = dual_matrix_mul(result, base)!
		}
		e >>= 1
	}
	return result
}
