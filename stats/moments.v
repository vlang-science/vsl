module stats

import math
import simd

// shifted_scaled_moments computes centered, power-of-two scale-normalized sums
// m2, m3, m4 without intermediate overflow, subnormal underflow, scaling
// roundoff, or large-offset cancellation.
fn shifted_scaled_moments(values []f64, fn_name string) !(f64, f64, f64) {
	anchor := values[0]
	if math.is_nan(anchor) || math.is_inf(anchor, 0) {
		return error('${fn_name}: values must be finite')
	}
	mut max_spread := 0.0
	mut use_half := false
	for v in values {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('${fn_name}: values must be finite')
		}
		d := math.abs(v - anchor)
		if math.is_inf(d, 0) {
			use_half = true
		} else if d > max_spread {
			max_spread = d
		}
	}
	if use_half {
		max_spread = 0.0
		for v in values {
			h := math.abs(0.5 * v - 0.5 * anchor)
			if h > max_spread {
				max_spread = h
			}
		}
	}
	if max_spread == 0.0 {
		return 0.0, 0.0, 0.0
	}
	_, exp := math.frexp(max_spread)
	mut sum_u := 0.0
	mut m2 := 0.0
	mut m3 := 0.0
	mut m4 := 0.0
	if !use_half && exp >= -900 && exp <= 900 && values.len >= 8 {
		inv_scale := math.ldexp(1.0, -exp)
		v_anchor := simd.splat_f64x4(anchor)
		v_scale := simd.splat_f64x4(inv_scale)
		mut v_sum := simd.splat_f64x4(0)
		mut i := 0
		for ; i + 4 <= values.len; i += 4 {
			u := (simd.load_f64x4_at(values, i) - v_anchor) * v_scale
			v_sum += u
		}
		sum_u = v_sum.sum()
		for ; i < values.len; i++ {
			sum_u += (values[i] - anchor) * inv_scale
		}
		mean_u := sum_u / f64(values.len)
		v_mean := simd.splat_f64x4(mean_u)
		mut vm2 := simd.splat_f64x4(0)
		mut vm3 := simd.splat_f64x4(0)
		mut vm4 := simd.splat_f64x4(0)
		i = 0
		for ; i + 4 <= values.len; i += 4 {
			u := (simd.load_f64x4_at(values, i) - v_anchor) * v_scale
			d := u - v_mean
			d2 := d * d
			vm2 += d2
			vm3 += d2 * d
			vm4 += d2 * d2
		}
		m2 = vm2.sum()
		m3 = vm3.sum()
		m4 = vm4.sum()
		for ; i < values.len; i++ {
			u := (values[i] - anchor) * inv_scale
			d := u - mean_u
			d2 := d * d
			m2 += d2
			m3 += d2 * d
			m4 += d2 * d2
		}
		return m2, m3, m4
	}
	for v in values {
		u := if use_half {
			math.ldexp(0.5 * v - 0.5 * anchor, -exp)
		} else {
			math.ldexp(v - anchor, -exp)
		}
		sum_u += u
	}
	mean_u := sum_u / f64(values.len)
	for v in values {
		u := if use_half {
			math.ldexp(0.5 * v - 0.5 * anchor, -exp)
		} else {
			math.ldexp(v - anchor, -exp)
		}
		d := u - mean_u
		d2 := d * d
		m2 += d2
		m3 += d2 * d
		m4 += d2 * d2
	}
	return m2, m3, m4
}

// skewness returns the population (biased) third standardized moment of values.
// The sample must contain at least three finite observations. Shift- and
// scale-invariant accumulation prevents overflow and offset cancellation.
pub fn skewness(values []f64) !f64 {
	if values.len < 3 {
		return error('stats.skewness: need at least three observations')
	}
	m2, m3, _ := shifted_scaled_moments(values, 'stats.skewness')!
	if m2 == 0.0 {
		return 0.0
	}
	n := f64(values.len)
	return (m3 / n) / math.pow(m2 / n, 1.5)
}

// excess_kurtosis returns the population (biased) fourth standardized moment
// minus 3. The sample must contain at least four finite observations. Shift-
// and scale-invariant accumulation prevents overflow and offset cancellation.
pub fn excess_kurtosis(values []f64) !f64 {
	if values.len < 4 {
		return error('stats.excess_kurtosis: need at least four observations')
	}
	m2, _, m4 := shifted_scaled_moments(values, 'stats.excess_kurtosis')!
	if m2 == 0.0 {
		return 0.0
	}
	n := f64(values.len)
	v := m2 / n
	return (m4 / n) / (v * v) - 3.0
}
