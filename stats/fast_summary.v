module stats

import math

// summary_fast computes count, mean, variance, stddev, min, and max using a
// shift-centered, allocation-free, 4-wide unrolled reduction with zero
// per-element divisions. Falls back to an elementwise error check if any
// sample is non-finite or causes overflow.
// `ddof` is delta degrees of freedom (0 = population, 1 = sample).
@[direct_array_access]
pub fn summary_fast(values []f64, ddof int) !Summary {
	n := values.len
	if n == 0 {
		return error('stats.summary_fast: values must not be empty')
	}
	if ddof < 0 || ddof >= n {
		return error('stats.summary_fast: ddof must be non-negative and smaller than the sample count')
	}
	shift := values[0]
	if !math.is_finite(shift) {
		return error('stats.summary_fast: values must all be finite')
	}
	// Pass 1: shifted sum + extrema with 4-wide unrolling (no divisions).
	mut sum0 := 0.0
	mut sum1 := 0.0
	mut sum2 := 0.0
	mut sum3 := 0.0
	mut min_v := shift
	mut max_v := shift
	mut i := 1
	for ; i + 4 <= n; i += 4 {
		v0 := values[i]
		v1 := values[i + 1]
		v2 := values[i + 2]
		v3 := values[i + 3]
		sum0 += v0 - shift
		sum1 += v1 - shift
		sum2 += v2 - shift
		sum3 += v3 - shift
		if v0 < min_v {
			min_v = v0
		}
		if v0 > max_v {
			max_v = v0
		}
		if v1 < min_v {
			min_v = v1
		}
		if v1 > max_v {
			max_v = v1
		}
		if v2 < min_v {
			min_v = v2
		}
		if v2 > max_v {
			max_v = v2
		}
		if v3 < min_v {
			min_v = v3
		}
		if v3 > max_v {
			max_v = v3
		}
	}
	mut sum_dev := (sum0 + sum1) + (sum2 + sum3)
	for ; i < n; i++ {
		v := values[i]
		sum_dev += v - shift
		if v < min_v {
			min_v = v
		}
		if v > max_v {
			max_v = v
		}
	}
	if !math.is_finite(sum_dev) || !math.is_finite(min_v) || !math.is_finite(max_v) {
		for v in values {
			if !math.is_finite(v) {
				return error('stats.summary_fast: values must all be finite')
			}
		}
		return error('stats.summary_fast: moments overflowed f64')
	}
	mean_dev := sum_dev / f64(n)
	centered_mean := shift + mean_dev
	if !math.is_finite(centered_mean) {
		return error('stats.summary_fast: moments overflowed f64')
	}
	// Pass 2: sum of squared deviations relative to the shifted mean.
	mut m2_0 := 0.0
	mut m2_1 := 0.0
	mut m2_2 := 0.0
	mut m2_3 := 0.0
	i = 0
	for ; i + 4 <= n; i += 4 {
		d0 := (values[i] - shift) - mean_dev
		d1 := (values[i + 1] - shift) - mean_dev
		d2 := (values[i + 2] - shift) - mean_dev
		d3 := (values[i + 3] - shift) - mean_dev
		m2_0 += d0 * d0
		m2_1 += d1 * d1
		m2_2 += d2 * d2
		m2_3 += d3 * d3
	}
	mut m2 := (m2_0 + m2_1) + (m2_2 + m2_3)
	for ; i < n; i++ {
		d := (values[i] - shift) - mean_dev
		m2 += d * d
	}
	if !math.is_finite(m2) {
		return summary_fast_welford(values, ddof)
	}
	variance := m2 / f64(n - ddof)
	return Summary{
		count:    n
		mean:     centered_mean
		variance: variance
		stddev:   math.sqrt(variance)
		min:      min_v
		max:      max_v
	}
}

@[direct_array_access]
fn summary_fast_welford(values []f64, ddof int) !Summary {
	n := values.len
	shift := values[0]
	mut mean := 0.0
	mut m2 := 0.0
	mut min_v := shift
	mut max_v := shift
	for i := 1; i < n; i++ {
		v := values[i]
		if !math.is_finite(v) {
			return error('stats.summary_fast: values must all be finite')
		}
		if v < min_v {
			min_v = v
		}
		if v > max_v {
			max_v = v
		}
		dev := v - shift
		delta := dev - mean
		mean += delta / f64(i + 1)
		m2 += delta * (dev - mean)
	}
	centered_mean := shift + mean
	if !math.is_finite(centered_mean) || !math.is_finite(m2) {
		return error('stats.summary_fast: moments overflowed f64')
	}
	variance := m2 / f64(n - ddof)
	return Summary{
		count:    n
		mean:     centered_mean
		variance: variance
		stddev:   math.sqrt(variance)
		min:      min_v
		max:      max_v
	}
}

// mean_variance_std returns `(mean, variance, stddev)` computed with
// zero heap allocations over `values` and delta degrees of freedom `ddof`.
@[direct_array_access]
pub fn mean_variance_std(values []f64, ddof int) !(f64, f64, f64) {
	s := summary_fast(values, ddof)!
	return s.mean, s.variance, s.stddev
}

// summary_fast_omit_nonfinite computes single-pass descriptive statistics over
// all finite entries in `values` without allocating an intermediate filtered slice.
@[direct_array_access]
pub fn summary_fast_omit_nonfinite(values []f64, ddof int) !Summary {
	if values.len == 0 {
		return error('stats.summary_fast_omit_nonfinite: values must not be empty')
	}
	if ddof < 0 {
		return error('stats.summary_fast_omit_nonfinite: ddof must be non-negative')
	}
	mut count := 0
	mut shift := 0.0
	mut mean := 0.0
	mut m2 := 0.0
	mut min_v := 0.0
	mut max_v := 0.0
	for v in values {
		if !math.is_finite(v) {
			continue
		}
		if count == 0 {
			shift = v
			min_v = v
			max_v = v
			count = 1
			continue
		}
		count++
		if v < min_v {
			min_v = v
		}
		if v > max_v {
			max_v = v
		}
		dev := v - shift
		delta := dev - mean
		mean += delta / f64(count)
		m2 += delta * (dev - mean)
	}
	if count == 0 {
		return error('stats.summary_fast_omit_nonfinite: no finite values remain')
	}
	if ddof >= count {
		return error('stats.summary_fast_omit_nonfinite: ddof must be smaller than finite sample count')
	}
	centered_mean := shift + mean
	if !math.is_finite(centered_mean) || !math.is_finite(m2) {
		return error('stats.summary_fast_omit_nonfinite: moments overflowed f64')
	}
	variance := m2 / f64(count - ddof)
	return Summary{
		count:    count
		mean:     centered_mean
		variance: variance
		stddev:   math.sqrt(variance)
		min:      min_v
		max:      max_v
	}
}
