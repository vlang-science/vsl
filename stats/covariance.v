module stats

import math

struct CovAcc {
mut:
	hi  f64
	lo  f64
	exp int
	has bool
}

@[inline; noalloc]
fn cov_two_sum(a f64, b f64) (f64, f64) {
	s := a + b
	v := s - a
	return s, (a - (s - v)) + (b - v)
}

@[inline; noalloc]
fn cov_two_prod(a f64, b f64) (f64, f64) {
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

// add_prod accumulates a * b * 2^extra_exp in a normalized double-double with a
// dynamic power-of-two exponent so large terms do not flush small or subnormal
// cross-products to zero and intermediate squares/products cannot overflow.
fn (mut acc CovAcc) add_prod(a f64, b f64, extra_exp int) {
	if a == 0.0 || b == 0.0 {
		return
	}
	ma, ea := math.frexp(a)
	mb, eb := math.frexp(b)
	mut ph, mut pl := cov_two_prod(ma, mb)
	e := ea + eb + extra_exp
	if !acc.has || (acc.hi == 0.0 && acc.lo == 0.0) {
		acc.hi = ph
		acc.lo = pl
		acc.exp = e
		acc.has = true
		return
	}
	if e > acc.exp {
		d := acc.exp - e
		acc.hi = math.ldexp(acc.hi, d)
		acc.lo = math.ldexp(acc.lo, d)
		acc.exp = e
	} else if e < acc.exp {
		d := e - acc.exp
		ph = math.ldexp(ph, d)
		pl = math.ldexp(pl, d)
	}
	t1, t2 := cov_two_sum(acc.hi, ph)
	acc.hi, acc.lo = cov_two_sum(t1, t2 + acc.lo + pl)
	if acc.hi != 0.0 && (math.abs(acc.hi) >= 16.0 || math.abs(acc.hi) < 0.0625) {
		_, es := math.frexp(acc.hi)
		acc.hi = math.ldexp(acc.hi, -es)
		acc.lo = math.ldexp(acc.lo, -es)
		acc.exp += es
	}
}

fn (acc CovAcc) div_count_dd(count int) (f64, f64, int) {
	if !acc.has || (acc.hi == 0.0 && acc.lo == 0.0) {
		return 0.0, 0.0, 0
	}
	md, ed := math.frexp(f64(count))
	q1 := acc.hi / md
	rh, rl := cov_two_prod(q1, md)
	q2 := (((acc.hi - rh) - rl) + acc.lo) / md
	qh, ql := cov_two_sum(q1, q2)
	qm, qe := math.frexp(qh)
	return qm, math.ldexp(ql, -qe), acc.exp - ed + qe
}

fn (acc CovAcc) div_count(count int) f64 {
	qm, _, qe := acc.div_count_dd(count)
	return math.ldexp(qm, qe)
}

fn cov_mean_dd(vals []f64, fn_name string) !(f64, f64, int) {
	mut acc := CovAcc{}
	for v in vals {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('${fn_name}: samples must be finite')
		}
		acc.add_prod(v, 1.0, 0)
	}
	qh, ql, qe := acc.div_count_dd(vals.len)
	return qh, ql, qe
}

// cov_centered_dd computes v - mean to 106-bit precision across arbitrary
// exponent separations so large offsets (up to 2^53), half-ULP ties, and mixed
// huge/subnormal entries never lose precision or collapse adjacent values.
fn cov_centered_dd(v f64, mh f64, ml f64, me int) ([3]f64, [3]int) {
	if mh == 0.0 && ml == 0.0 {
		if v == 0.0 {
			return [3]f64{}, [3]int{}
		}
		dm, de := math.frexp(v)
		return [dm, 0.0, 0.0]!, [de, 0, 0]!
	}
	if v == 0.0 {
		return [-mh, -ml, 0.0]!, [me, me, 0]!
	}
	dm, ev := math.frexp(v)
	if ev >= me {
		shift := me - ev
		if shift < -53 {
			return [dm, -mh, -ml]!, [ev, me, me]!
		}
		h1, l1 := cov_two_sum(dm, math.ldexp(-mh, shift))
		h2, l2 := cov_two_sum(h1, l1 + math.ldexp(-ml, shift))
		return [h2, l2, 0.0]!, [ev, ev, 0]!
	}
	shift := ev - me
	if shift < -53 {
		return [-mh, -ml, dm]!, [me, me, ev]!
	}
	h1, l1 := cov_two_sum(math.ldexp(dm, shift), -mh)
	h2, l2 := cov_two_sum(h1, l1 - ml)
	return [h2, l2, 0.0]!, [me, me, 0]!
}

fn (mut acc CovAcc) add_centered_prod(am [3]f64, ae [3]int, bm [3]f64, be [3]int) {
	for i in 0 .. 3 {
		if am[i] == 0.0 {
			continue
		}
		for j in 0 .. 3 {
			if bm[j] != 0.0 {
				acc.add_prod(am[i], bm[j], ae[i] + be[j])
			}
		}
	}
}

struct BivariateAccum {
	sxx CovAcc
	syy CovAcc
	sxy CovAcc
}

// accumulate_bivariate computes centered sums of squares and cross-products
// using per-term frexp/ldexp double-double accumulation so mixed huge/subnormal
// entries never flush small terms and large offsets never cancel.
fn accumulate_bivariate(x []f64, y []f64, fn_name string) !BivariateAccum {
	mxh, mxl, mex := cov_mean_dd(x, fn_name)!
	myh, myl, mey := cov_mean_dd(y, fn_name)!
	mut sxx := CovAcc{}
	mut syy := CovAcc{}
	mut sxy := CovAcc{}
	for i, vx in x {
		vy := y[i]
		xm, xe := cov_centered_dd(vx, mxh, mxl, mex)
		ym, ye := cov_centered_dd(vy, myh, myl, mey)
		sxx.add_centered_prod(xm, xe, xm, xe)
		syy.add_centered_prod(ym, ye, ym, ye)
		sxy.add_centered_prod(xm, xe, ym, ye)
	}
	return BivariateAccum{
		sxx: sxx
		syy: syy
		sxy: sxy
	}
}

// covariance_impl computes sample or population covariance using shift- and
// per-term power-of-two stabilized accumulation so large offsets, extreme
// magnitudes, or mixed huge/subnormal entries do not overflow, underflow, or cancel.
fn covariance_impl(x []f64, y []f64, ddof int) !f64 {
	if x.len == 0 || x.len != y.len {
		return error('stats.covariance: samples must be non-empty and equal length')
	}
	if ddof < 0 || ddof >= x.len {
		return error('stats.covariance: ddof must be in [0, n)')
	}
	b := accumulate_bivariate(x, y, 'stats.covariance')!
	return b.sxy.div_count(x.len - ddof)
}

// covariance returns the population covariance of two samples (ddof = 0).
pub fn covariance(x []f64, y []f64) !f64 {
	return covariance_impl(x, y, 0)
}

// sample_covariance returns the sample covariance of two samples (ddof = 1).
pub fn sample_covariance(x []f64, y []f64) !f64 {
	return covariance_impl(x, y, 1)
}

// pearson_correlation returns the Pearson product-moment correlation
// coefficient of two equal-length finite samples without intermediate overflow
// or offset cancellation.
pub fn pearson_correlation(x []f64, y []f64) !f64 {
	if x.len < 2 || x.len != y.len {
		return error('stats.pearson_correlation: need at least two equal-length observations')
	}
	b := accumulate_bivariate(x, y, 'stats.pearson_correlation')!
	if !b.sxx.has || !b.syy.has || b.sxx.hi <= 0.0 || b.syy.hi <= 0.0 {
		return 0.0
	}
	if !b.sxy.has || b.sxy.hi == 0.0 {
		return 0.0
	}
	// Adjust exponents to be even before taking square roots so sqrt stays O(1).
	mut mxx := b.sxx.hi
	mut exx := b.sxx.exp
	if exx & 1 != 0 {
		mxx *= 2.0
		exx -= 1
	}
	mut myy := b.syy.hi
	mut eyy := b.syy.exp
	if eyy & 1 != 0 {
		myy *= 2.0
		eyy -= 1
	}
	denom := math.sqrt(mxx) * math.sqrt(myy)
	if denom == 0.0 {
		return 0.0
	}
	raw := math.ldexp(b.sxy.hi / denom, b.sxy.exp - (exx / 2 + eyy / 2))
	return math.clamp(raw, -1.0, 1.0)
}
