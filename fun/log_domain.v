module fun

import math

// log_domain_expm1_tail evaluates exp(x) - 1 - x = x^2 * (1/2 + x/6 + ...)
// directly for |x| <= 0.7 without subtracting x from expm1(x).
@[inline]
fn log_domain_expm1_tail(x f64) f64 {
	mut p := 1.56192069685862253e-16
	p = p * x + 2.81145725434552060e-15
	p = p * x + 4.77947733238738525e-14
	p = p * x + 7.64716373181981641e-13
	p = p * x + 1.14707455977297245e-11
	p = p * x + 1.60590438368216133e-10
	p = p * x + 2.08767569878681002e-09
	p = p * x + 2.50521083854417202e-08
	p = p * x + 2.75573192239858883e-07
	p = p * x + 2.75573192239858925e-06
	p = p * x + 2.48015873015873016e-05
	p = p * x + 1.98412698412698413e-04
	p = p * x + 1.38888888888888894e-03
	p = p * x + 8.33333333333333322e-03
	p = p * x + 4.16666666666666644e-02
	p = p * x + 1.66666666666666657e-01
	p = p * x + 5.00000000000000000e-01
	return (x * x) * p
}

// log_domain_expm1 evaluates exp(x) - 1 within <= 1 ULP for |x| <= 0.7 using an
// 18-term Horner series, avoiding host math.expm1 rounding drift across V builds.
@[inline]
fn log_domain_expm1(x f64) f64 {
	if math.abs(x) <= 0.7 {
		return x + log_domain_expm1_tail(x)
	}
	return math.exp(x) - 1.0
}

// log1mexp returns log(1 - exp(x)) for x <= 0 without catastrophic cancellation.
// Both signed zeros return -inf, -inf returns +0, and positive or NaN inputs
// return NaN.
pub fn log1mexp(x f64) f64 {
	if x > 0.0 || math.is_nan(x) {
		return math.nan()
	}
	if x == 0.0 {
		return math.inf(-1)
	}
	if math.is_inf(x, -1) {
		return 0.0
	}
	if x < -math.ln2 {
		return math.log1p(-math.exp(x))
	}
	return math.log(-log_domain_expm1(x))
}

// log1pexp returns log(1 + exp(x)) stably across the real line.
// Equivalent to softplus(x): +inf returns +inf, -inf returns 0, NaN returns NaN.
pub fn log1pexp(x f64) f64 {
	if math.is_nan(x) {
		return math.nan()
	}
	if math.is_inf(x, 1) {
		return math.inf(1)
	}
	if math.is_inf(x, -1) {
		return 0.0
	}
	if x > 0.0 {
		return x + math.log1p(math.exp(-x))
	}
	return math.log1p(math.exp(x))
}

// Accumulate a term as three parts. Only the lowest part rounds when adding x.
@[inline]
fn log_domain_acc3(s f64, e f64, f f64, x f64) (f64, f64, f64) {
	s1, t := occ_two_sum(s, x)
	e1, u := occ_two_sum(e, t)
	return s1, e1, f + u
}

// log_domain_exp_reduced returns (k, uh, um, ul) such that exp(x) = 2^k * (uh + um + ul),
// or (0, uh, um, ul) with uh + um + ul = exp(x) - 1 when skip_const is true (|x| <= 0.34).
fn log_domain_exp_reduced(x f64, skip_const bool) (int, f64, f64, f64) {
	k := if skip_const { 0 } else { int(math.round(x / math.ln2)) }
	mut rh, mut rl, mut rt := x, 0.0, 0.0
	if k != 0 {
		kf := f64(k)
		// Reduce to |r| <= ln(2)/2 using three parts of ln(2).
		kh, kl := occ_two_prod(-kf, 6.93147180558298714e-01)
		mh, ml := occ_two_prod(-kf, 1.64659495828970823e-12)
		mut rs, mut re, mut rf := log_domain_acc3(x, 0.0, 0.0, kh)
		rs, re, rf = log_domain_acc3(rs, re, rf, kl)
		rs, re, rf = log_domain_acc3(rs, re, rf, mh)
		rs, re, rf = log_domain_acc3(rs, re, rf, ml)
		rh, rl = occ_two_sum(rs, re)
		rt = rf + kf * 1.00779491359051437e-28
	}
	mut s := if skip_const { 0.0 } else { 1.0 }
	mut e := 0.0
	mut f := 0.0
	mut h := 1.0
	mut m := 0.0
	mut l := 0.0
	for i in 1 .. 28 {
		// The next Taylor term is the previous term times r divided by i.
		p, pe := occ_two_prod(h, rh)
		q, qe := occ_two_prod(h, rl)
		t, te := occ_two_prod(m, rh)
		mut u, mut v, mut w := log_domain_acc3(p, pe, qe + te + h * rt + m * rl + l * rh, q)
		u, v, w = log_domain_acc3(u, v, w, t)
		n := f64(i)
		h = u / n
		d, de := occ_two_prod(h, n)
		rem, err := occ_two_sum(u - d, v)
		r, rema := occ_two_sum(rem, -de)
		m = r / n
		g, ge := occ_two_prod(m, n)
		l = (((r - g) - ge) + err + rema + w) / n
		s, e, f = log_domain_acc3(s, e, f, h)
		s, e, f = log_domain_acc3(s, e, f, m)
		s, e, f = log_domain_acc3(s, e, f, l)
	}
	uh, um, ul := log_domain_renorm3(s, e, f)
	return k, uh, um, ul
}

// Accumulate sign * exp(x) (or sign * (exp(x) - 1) when skip_const is true and |x| <= 0.34)
// without first rounding to one or two floats.
fn log_domain_exp_acc_mode(x f64, sign f64, s0 f64, e0 f64, f0 f64, skip_const bool) (f64, f64, f64) {
	k, uh, um, ul := log_domain_exp_reduced(x, skip_const)
	scale := math.ldexp(sign, k)
	mut s, mut e, mut f := log_domain_acc3(s0, e0, f0, scale * uh)
	s, e, f = log_domain_acc3(s, e, f, scale * um)
	return log_domain_acc3(s, e, f, scale * ul)
}

@[inline]
fn log_domain_dd_div(nh f64, nl f64, dh f64, dl f64) f64 {
	q0 := nh / dh
	qh, ql := occ_two_prod(q0, dh)
	return q0 + (((nh - qh) - ql) + nl - q0 * dl) / dh
}

@[inline]
fn log_domain_exp_acc(x f64, sign f64, s0 f64, e0 f64, f0 f64) (f64, f64, f64) {
	return log_domain_exp_acc_mode(x, sign, s0, e0, f0, false)
}

// log_domain_add_k_ln2 returns base + k * ln(2) + tail accurately in double-double.
@[inline]
fn log_domain_add_k_ln2(base f64, k int, tail f64) f64 {
	kf := f64(k)
	kh, kl0 := occ_two_prod(kf, math.ln2)
	kl := kl0 + kf * 2.3190468138462996e-17
	s1, e1 := occ_two_sum(base, kh)
	s2, e2 := occ_two_sum(s1, tail)
	return s2 + (e1 + e2 + kl)
}

// logsubexp returns log(exp(a) - exp(b)) for a >= b without cancellation.
// Returns NaN when either input is NaN, when a < b, or when a == b == +inf.
// Equal finite inputs and (-inf, -inf) return -inf. (+inf, finite) returns +inf.
pub fn logsubexp(a f64, b f64) f64 {
	if math.is_nan(a) || math.is_nan(b) || a < b {
		return math.nan()
	}
	if a == b {
		if math.is_inf(a, 1) {
			return math.nan()
		}
		return math.inf(-1)
	}
	if math.is_inf(a, 1) {
		return math.inf(1)
	}
	if math.is_inf(b, -1) || b - a < -750.0 {
		return a
	}
	d_hi, d_lo := occ_two_sum(b, -a)
	mut res := 0.0
	if d_hi < -math.ln2 {
		e := math.exp(d_hi)
		l := math.log1p(-e)
		corr := if d_lo != 0.0 { (-e / (1.0 - e)) * d_lo } else { 0.0 }
		res = (a + l) + corr
	} else {
		em := log_domain_expm1(d_hi)
		corr := if d_lo != 0.0 { ((1.0 + em) / em) * d_lo } else { 0.0 }
		m, k := math.frexp(-em)
		res = log_domain_add_k_ln2(a, k, math.log(m) + corr)
	}
	if a > 0.0 && a <= 35.0 && b > -700.0 && res > -0.7 && res < 0.7 {
		mut s, mut e, mut f := log_domain_exp_acc(a, 1.0, 0.0, 0.0, 0.0)
		s, e, f = log_domain_acc3(s, e, f, -1.0)
		s, e, f = log_domain_exp_acc(b, -1.0, s, e, f)
		vh0, vl0 := occ_two_sum(s, e)
		vh, vl := occ_two_sum(vh0, vl0 + f)
		if vh > -0.55 && vh < 1.1 {
			return math.log1p(vh) + vl / (1.0 + vh)
		}
	}
	return res
}

// Renormalize a 3-limb expansion so leading parts do not overlap.
@[inline]
fn log_domain_renorm3(a f64, b f64, c f64) (f64, f64, f64) {
	a1, b1 := occ_two_sum(a, b)
	b2, c2 := occ_two_sum(b1, c)
	a2, b3 := occ_two_sum(a1, b2)
	return a2, b3, c2
}

// log_domain_log1p_div_n returns log1p((s + e + f) / n) accurately via double-double division.
@[inline]
fn log_domain_log1p_div_n(s f64, e f64, f f64, n f64) f64 {
	vh0, vl0 := occ_two_sum(s, e)
	vh, vl := occ_two_sum(vh0, vl0 + f)
	qh := vh / n
	p, pe := occ_two_prod(qh, n)
	ql := (((vh - p) - pe) + vl) / n
	return math.log1p(qh) + ql / (1.0 + qh)
}

// logmeanexp returns log(mean(exp(x_i))) = logsumexp(values) - log(n) stably.
// Returns NaN for an empty slice or any NaN element, +inf if any entry is +inf
// (with no NaN), and -inf if all entries are -inf.
pub fn logmeanexp(values []f64) f64 {
	if values.len == 0 {
		return math.nan()
	}
	if values.len == 1 {
		return values[0]
	}
	mut maximum := math.inf(-1)
	for v in values {
		if math.is_nan(v) {
			return math.nan()
		}
		if v > maximum {
			maximum = v
		}
	}
	if math.is_inf(maximum, 0) {
		return maximum
	}
	n := f64(values.len)
	mut sem, mut cem := 0.0, 0.0
	for v in values {
		diff := v - maximum
		if diff <= -750.0 {
			sem, cem = log_domain_neumaier_add(sem, cem, -1.0)
			continue
		}
		d_hi, d_lo := occ_two_sum(v, -maximum)
		em := log_domain_expm1(d_hi)
		sem, cem = log_domain_neumaier_add(sem, cem, em)
		if d_lo != 0.0 {
			sem, cem = log_domain_neumaier_add(sem, cem, (1.0 + em) * d_lo)
		}
	}
	sem_hi, sem_lo := occ_two_sum(sem, cem)
	mean_hi := sem_hi / n
	mp, mpe := occ_two_prod(mean_hi, n)
	mean_lo := (((sem_hi - mp) - mpe) + sem_lo) / n
	mut res := 0.0
	if mean_hi >= -0.25 {
		l1p := math.log1p(mean_hi)
		corr := mean_lo / (1.0 + mean_hi)
		s1, e1 := occ_two_sum(maximum, l1p)
		res = s1 + (e1 + corr)
	} else {
		mut skipped := false
		mut sum := 0.0
		mut comp := 0.0
		for v in values {
			if !skipped && v == maximum {
				skipped = true
				continue
			}
			diff := v - maximum
			if diff <= -750.0 {
				continue
			}
			d_hi, d_lo := occ_two_sum(v, -maximum)
			ev := math.exp(d_hi)
			sum, comp = log_domain_neumaier_add(sum, comp, ev)
			if d_lo != 0.0 {
				sum, comp = log_domain_neumaier_add(sum, comp, ev * d_lo)
			}
		}
		s0, e0 := occ_two_sum(1.0, sum)
		s_hi, s_lo := occ_two_sum(s0, e0 + comp)
		qh := s_hi / n
		qp, qpe := occ_two_prod(qh, n)
		ql := (((s_hi - qp) - qpe) + s_lo) / n
		mut mh, mut k := math.frexp(qh)
		mut ml := math.ldexp(ql, -k)
		if mh < 0.7071067811865476 {
			mh *= 2.0
			ml *= 2.0
			k -= 1
		}
		kf := f64(k)
		kh, kl0 := occ_two_prod(kf, math.ln2)
		kl := kl0 + kf * 2.3190468138462996e-17
		s1, e1 := occ_two_sum(maximum, kh)
		s2, e2 := occ_two_sum(s1, math.log(mh))
		res = s2 + (e1 + e2 + kl + ml / mh)
	}
	// Whenever |res| < 0.7 and maximum < 700, accumulate sum(exp(v) - 1) in 3 limbs so
	// both mixed-sign near-zero inputs ([0.30, -0.448], [1e-4, -1e-4]) and root-canceling
	// inputs ([ln2, -40]) keep <= 1 ULP without adding/subtracting 1.0 on small terms.
	if maximum < 700.0 && math.abs(res) < 0.7 {
		mut s, mut e, mut f := 0.0, 0.0, 0.0
		for v in values {
			if math.abs(v) <= 0.34 {
				s, e, f = log_domain_exp_acc_mode(v, 1.0, s, e, f, true)
			} else if v > -700.0 {
				s, e, f = log_domain_exp_acc_mode(v, 1.0, s, e, f, false)
				s, e, f = log_domain_acc3(s, e, f, -1.0)
			} else {
				s, e, f = log_domain_acc3(s, e, f, -1.0)
				s, e, f = log_domain_acc3(s, e, f, math.exp(v))
			}
		}
		return log_domain_log1p_div_n(s, e, f, n)
	}
	return res
}

// log_sigmoid returns log(1 / (1 + exp(-x))) = -softplus(-x) stably.
// +inf returns 0, -inf returns -inf, and NaN returns NaN.
pub fn log_sigmoid(x f64) f64 {
	if math.is_nan(x) {
		return math.nan()
	}
	if math.is_inf(x, 1) {
		return 0.0
	}
	if math.is_inf(x, -1) {
		return math.inf(-1)
	}
	if x >= 0.0 {
		return -math.log1p(math.exp(-x))
	}
	return x - math.log1p(math.exp(x))
}

// log1m_sigmoid returns log(1 - sigmoid(x)) = log_sigmoid(-x) = -softplus(x).
// +inf returns -inf, -inf returns 0, and NaN returns NaN.
pub fn log1m_sigmoid(x f64) f64 {
	return log_sigmoid(-x)
}

// logit returns log(p / (1 - p)) for p in [0, 1] without cancellation near 0 or 1.
// Returns -inf at 0, +inf at 1, and NaN outside [0, 1] or for NaN.
pub fn logit(p f64) f64 {
	if math.is_nan(p) || p < 0.0 || p > 1.0 {
		return math.nan()
	}
	if p == 0.0 {
		return math.inf(-1)
	}
	if p == 1.0 {
		return math.inf(1)
	}
	if p == 0.5 {
		return 0.0
	}
	if p >= 0.25 && p < 0.5 {
		// Exact by Sterbenz's lemma on [0.25, 0.5); avoids log(p) - log1p(-p) cancellation.
		return -math.log1p((2.0 * (0.5 - p)) / p)
	}
	if p > 0.5 && p <= 0.75 {
		// Exact by Sterbenz's lemma on (0.5, 0.75].
		return math.log1p((2.0 * (p - 0.5)) / (1.0 - p))
	}
	if p < 0.25 {
		return math.log(p) - math.log1p(-p)
	}
	return math.log1p(p - 1.0) - math.log(1.0 - p)
}

// xlogy returns x * log(y) with the convention that 0 * log(y) == 0 for any
// non-NaN y (including y == 0 and y == +inf). Propagates NaN from either operand.
pub fn xlogy(x f64, y f64) f64 {
	if math.is_nan(x) || math.is_nan(y) {
		return math.nan()
	}
	if x == 0.0 {
		return 0.0
	}
	return x * math.log(y)
}

// xlog1py returns x * log1p(y) with the convention that 0 * log1p(y) == 0 for
// any non-NaN y (including y == -1 and y == +inf). Propagates NaN.
pub fn xlog1py(x f64, y f64) f64 {
	if math.is_nan(x) || math.is_nan(y) {
		return math.nan()
	}
	if x == 0.0 {
		return 0.0
	}
	return x * math.log1p(y)
}

@[inline]
fn log_domain_sigmoid(x f64) f64 {
	if math.is_nan(x) {
		return math.nan()
	}
	if x >= 0.0 {
		return 1.0 / (1.0 + math.exp(-x))
	}
	e := math.exp(x)
	return e / (1.0 + e)
}

@[inline]
fn log_domain_neumaier_add(sum f64, comp f64, term f64) (f64, f64) {
	t := sum + term
	if math.abs(sum) >= math.abs(term) {
		return t, comp + ((sum - t) + term)
	}
	return t, comp + ((term - t) + sum)
}

// binary_cross_entropy_with_logits returns the mean binary cross-entropy loss
// directly from raw logits using max(x, 0) - x*y + log1p(exp(-|x|)). Logits must
// be finite and targets must be finite probabilities in [0, 1]; empty or
// mismatched slices are rejected. The mean stays finite for all accepted inputs,
// even when the sum of the per-row losses exceeds the f64 range.
pub fn binary_cross_entropy_with_logits(logits []f64, targets []f64) !f64 {
	if logits.len == 0 || logits.len != targets.len {
		return error('fun.binary_cross_entropy_with_logits: samples must be non-empty and equal length')
	}
	mut sum := 0.0
	mut comp := 0.0
	mut quarter_mean := 0.0
	for i, x in logits {
		y := targets[i]
		if math.is_nan(x) || math.is_inf(x, 0) || math.is_nan(y) || math.is_inf(y, 0) {
			return error('fun.binary_cross_entropy_with_logits: values must be finite')
		}
		if y < 0.0 || y > 1.0 {
			return error('fun.binary_cross_entropy_with_logits: targets must be in [0, 1]')
		}
		linear := if x >= 0.0 { (1.0 - y) * x } else { -y * x }
		term := linear + math.log1p(math.exp(-math.abs(x)))
		sum, comp = log_domain_neumaier_add(sum, comp, term)
		// Quarter scaling keeps the running mean finite when the sum overflows.
		quarter_term := 0.25 * term
		quarter_mean += (quarter_term - quarter_mean) / (f64(i) + 1.0)
	}
	return if math.is_finite(sum + comp) {
		(sum + comp) / f64(logits.len)
	} else {
		4.0 * quarter_mean
	}
}

// binary_cross_entropy_with_logits_grad returns the gradient of mean
// binary_cross_entropy_with_logits with respect to each logit:
// (sigmoid(x_i) - y_i) / n. Targets must be finite in [0, 1].
pub fn binary_cross_entropy_with_logits_grad(logits []f64, targets []f64) ![]f64 {
	if logits.len == 0 || logits.len != targets.len {
		return error('fun.binary_cross_entropy_with_logits_grad: samples must be non-empty and equal length')
	}
	n := f64(logits.len)
	mut grad := []f64{len: logits.len}
	for i, x in logits {
		y := targets[i]
		if math.is_nan(x) || math.is_inf(x, 0) || math.is_nan(y) || math.is_inf(y, 0) {
			return error('fun.binary_cross_entropy_with_logits_grad: values must be finite')
		}
		if y < 0.0 || y > 1.0 {
			return error('fun.binary_cross_entropy_with_logits_grad: targets must be in [0, 1]')
		}
		mut diff := 0.0
		if y == 1.0 {
			diff = -log_domain_sigmoid(-x)
		} else if y == 0.0 {
			diff = log_domain_sigmoid(x)
		} else if x > 700.0 {
			diff = 1.0 - y
		} else if x < -746.0 {
			diff = -y
		} else {
			ex := if x >= 0.0 { -x } else { x }
			k, uh, um, ul := log_domain_exp_reduced(ex, false)
			if x >= 0.0 {
				if k < -120 {
					diff = 1.0 - y
				} else {
					eh := math.ldexp(uh, k)
					em := math.ldexp(um, k)
					el := math.ldexp(ul, k)
					p1, pe1 := occ_two_prod(-y, eh)
					p2, pe2 := occ_two_prod(-y, em)
					mut s, mut e, mut f := log_domain_acc3(1.0, 0.0, 0.0, -y)
					s, e, f = log_domain_acc3(s, e, f, p1)
					s, e, f = log_domain_acc3(s, e, f, pe1)
					s, e, f = log_domain_acc3(s, e, f, p2)
					s, e, f = log_domain_acc3(s, e, f, pe2)
					s, e, f = log_domain_acc3(s, e, f, -y * el)
					nh, nl, _ := log_domain_renorm3(s, e, f)
					dh, dl, _ := log_domain_renorm3(1.0, eh, em)
					diff = log_domain_dd_div(nh, nl, dh, dl)
				}
			} else if k < -100 && y > math.ldexp(1.0, k + 60) {
				diff = -y
			} else {
				ys := math.ldexp(y, -k)
				p1, pe1 := occ_two_prod(-y, uh)
				p2, pe2 := occ_two_prod(-y, um)
				mut s, mut e, mut f := log_domain_acc3(uh, um, ul, -ys)
				s, e, f = log_domain_acc3(s, e, f, p1)
				s, e, f = log_domain_acc3(s, e, f, pe1)
				s, e, f = log_domain_acc3(s, e, f, p2)
				s, e, f = log_domain_acc3(s, e, f, pe2)
				s, e, f = log_domain_acc3(s, e, f, -y * ul)
				nh, nl, _ := log_domain_renorm3(s, e, f)
				eh := math.ldexp(uh, k)
				em := math.ldexp(um, k)
				dh, dl, _ := log_domain_renorm3(1.0, eh, em)
				diff = math.ldexp(log_domain_dd_div(nh, nl, dh, dl), k)
			}
		}
		grad[i] = diff / n
	}
	return grad
}
