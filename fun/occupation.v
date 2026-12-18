module fun

import math

// bose_occupation returns 1 / (exp(z) - 1) for a positive dimensionless gap z.
// Either signed zero returns +inf, +inf returns 0, and negative or NaN inputs
// return NaN. Useful in queueing, geometric-tail probability, thermal modes,
// and harmonic signal models.
pub fn bose_occupation(z f64) f64 {
	if z < 0.0 || math.is_nan(z) {
		return math.nan()
	}
	if z == 0.0 {
		return math.inf(1)
	}
	if math.is_inf(z, 1) {
		return 0.0
	}
	if z < math.ln2 {
		return 1.0 / log_domain_expm1(z)
	}
	q := math.exp(-z)
	return q / (1.0 - q)
}

// fermi_occupation returns 1 / (exp(z) + 1) = logistic(-z) for any real
// dimensionless gap z. +inf returns 0, -inf returns 1, 0 returns 0.5, and NaN
// returns NaN.
pub fn fermi_occupation(z f64) f64 {
	return log_domain_sigmoid(-z)
}

// log_bose_occupation returns log(bose_occupation(z)) = -log(exp(z) - 1) for
// z > 0, preserving accuracy when direct bose_occupation(z) underflows to 0
// and around the root z = ln(2) via Sterbenz-exact remainder reduction.
// Either signed zero returns +inf, +inf returns -inf, and negative or NaN
// inputs return NaN.
pub fn log_bose_occupation(z f64) f64 {
	if z < 0.0 || math.is_nan(z) {
		return math.nan()
	}
	if z == 0.0 {
		return math.inf(1)
	}
	if math.is_inf(z, 1) {
		return math.inf(-1)
	}
	if z >= 0.45 && z <= 1.25 {
		// Exact ln(2) - f64(math.ln2); (z - math.ln2) is exact by Sterbenz's lemma.
		r := (z - math.ln2) - 2.3190468138462996e-17
		return -math.log1p(2.0 * log_domain_expm1(r))
	}
	if z < math.ln2 {
		return -math.log(log_domain_expm1(z))
	}
	return -z - log1mexp(-z)
}

// log_fermi_occupation returns log(fermi_occupation(z)) = -softplus(z),
// preserving accuracy when direct fermi_occupation(z) underflows to 0.
pub fn log_fermi_occupation(z f64) f64 {
	return log_sigmoid(-z)
}

@[inline]
fn occ_two_prod(a f64, b f64) (f64, f64) {
	p := a * b
	split := 134217729.0
	ca := split * a
	a_hi := ca - (ca - a)
	a_lo := a - a_hi
	cb := split * b
	b_hi := cb - (cb - b)
	b_lo := b - b_hi
	err := ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
	return p, err
}

@[inline]
fn occ_two_sum(a f64, b f64) (f64, f64) {
	s := a + b
	v := s - a
	return s, (a - (s - v)) + (b - v)
}

@[inline]
fn occ_div_dd(num f64, d_hi f64, d_lo f64) f64 {
	r0 := num / d_hi
	p_hi, p_lo := occ_two_prod(r0, d_hi)
	rem := (num - p_hi) - p_lo - r0 * d_lo
	return r0 + rem / d_hi
}

// bose_occupation_d1 returns d/dz bose_occupation(z) = -B(z) * (1 + B(z)) for
// z > 0, computed directly to avoid overflow near 0 and cancellation in large z.
// Either signed zero returns -inf, +inf returns 0, and negative or NaN inputs
// return NaN.
pub fn bose_occupation_d1(z f64) f64 {
	if z < 0.0 || math.is_nan(z) {
		return math.nan()
	}
	if z == 0.0 {
		return math.inf(-1)
	}
	if math.is_inf(z, 1) {
		return 0.0
	}
	if z < 2.0 {
		if z < 1e-100 {
			// Dividing twice avoids rounding a subnormal z * z for z near 1e-154.
			return (-1.0 / z) * (1.0 / z)
		}
		// Series for (u / sinh(u))^2 in t = (z / 2)^2 converges within <= 1 ULP on (0, 2).
		zh, zl := occ_two_prod(z, z)
		t := 0.25 * zh
		t_lo := 0.25 * zl
		mut acc := 8.86548752509222136e-17
		acc = acc * t - 8.24989201450286722e-16
		acc = acc * t + 7.64884329400334372e-15
		acc = acc * t - 7.06206666846317680e-14
		acc = acc * t + 6.48929213999308069e-13
		acc = acc * t - 5.93025435005841376e-12
		acc = acc * t + 5.38469256855972340e-11
		acc = acc * t - 4.85235084579055124e-10
		acc = acc * t + 4.33297872887251477e-09
		acc = acc * t - 3.82633390785752848e-08
		acc = acc * t + 3.33219131849695211e-07
		acc = acc * t - 2.85037322074359128e-06
		acc = acc * t + 2.38084470888703707e-05
		acc = acc * t - 1.92400192400192391e-04
		acc = acc * t + 1.48148148148148141e-03
		acc = acc * t - 1.05820105820105814e-02
		acc = acc * t + 6.66666666666666657e-02
		acc = acc * t - 3.33333333333333315e-01
		pt_hi, pt_lo := occ_two_prod(t, acc)
		p_hi, p_lo := occ_two_sum(1.0, pt_hi)
		p_err := p_lo + pt_lo - 3.33333333333333315e-01 * t_lo
		q0 := -p_hi / zh
		r_hi, r_lo := occ_two_prod(q0, zh)
		rem := (-p_hi - r_hi) - r_lo - p_err - q0 * zl
		return q0 + rem / zh
	}
	q := math.exp(-z)
	omq := 1.0 - q
	omq_lo := (1.0 - omq) - q
	d_hi, d_lo := occ_two_prod(omq, omq)
	return occ_div_dd(-q, d_hi, d_lo + 2.0 * omq * omq_lo)
}

// fermi_occupation_d1 returns d/dz fermi_occupation(z) = -F(z) * F(-z) =
// -logistic_d1(z), preserving small symmetric tails for large |z|.
pub fn fermi_occupation_d1(z f64) f64 {
	if math.is_nan(z) {
		return math.nan()
	}
	if math.is_inf(z, 0) {
		return 0.0
	}
	q := math.exp(-math.abs(z))
	denom := 1.0 + q
	denom_lo := (1.0 - denom) + q
	d_hi, d_lo := occ_two_prod(denom, denom)
	return occ_div_dd(-q, d_hi, d_lo + 2.0 * denom * denom_lo)
}
