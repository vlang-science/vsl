module stats

import math

// streaming_cov_finite returns value, or an error when it overflowed or is undefined.
fn streaming_cov_finite(value f64, name string) !f64 {
	if !finite_value(value) {
		return error('stats.${name}: result is outside the finite f64 range')
	}
	return value
}

// streaming_cov_scale returns the largest power of two not exceeding |delta|, or 0
// for a zero delta. Non-finite deltas map to 1 so they propagate to the moments.
fn streaming_cov_scale(delta f64) f64 {
	if delta == 0.0 {
		return 0.0
	}
	if !finite_value(delta) {
		return 1.0
	}
	_, exponent := math.frexp(delta)
	return math.ldexp(1.0, exponent - 1)
}

// StreamingCovariance maintains one-pass, pairwise-mergeable bivariate means,
// variances, co-moment C_xy = sum((x_i - mean_x)(y_i - mean_y)), and the raw
// cross fourth-moment helper sums needed for fourth-order cross diagnostics.
// Means are anchored at the first pair so large offsets keep their precision.
// Each sum is held in units of per-axis power-of-two scales, so tiny magnitudes
// neither underflow nor lose precision. Statistics whose accumulated sums in data
// units overflow f64 are still reported as errors.
pub struct StreamingCovariance {
mut:
	n        u64
	origin_x f64
	origin_y f64
	// mean_x and mean_y are the mean offsets from the origins in units of
	// scale_x and scale_y, so fractional increments are not rounded away.
	mean_x f64
	mean_y f64
	// scale_x and scale_y track the largest deviation on each axis (0 until a
	// nonzero deviation is seen). m2_x, m2_y and c_xy are divided by scale_x^2,
	// scale_y^2 and scale_x * scale_y.
	scale_x f64
	scale_y f64
	m2_x    f64
	m2_y    f64
	c_xy    f64
	// raw_x and raw_y track the largest |x| and |y| (0 while all are zero).
	// sum_x2, sum_y2 and sum_x2y2 are divided by raw_x^2, raw_y^2 and both.
	raw_x    f64
	raw_y    f64
	sum_x2y2 f64
	sum_x2   f64
	sum_y2   f64
}

// StreamingCovariance.new returns an empty StreamingCovariance accumulator.
pub fn StreamingCovariance.new() StreamingCovariance {
	return StreamingCovariance{}
}

// streaming_cov_ratio returns from / to for power-of-two scales with from <= to,
// treating two zero scales as the identity.
fn streaming_cov_ratio(from f64, to f64) f64 {
	return if from == to { 1.0 } else { from / to }
}

// streaming_cov_in_units returns value divided by a power-of-two scale, or 0 when
// the scale is 0 (every such value seen so far is zero).
fn streaming_cov_in_units(value f64, scale f64) f64 {
	return if scale == 0.0 { 0.0 } else { value / scale }
}

// streaming_cov_unscale returns value * a^ka * b^kb for power-of-two scales a and b
// with a single rounding, so that no intermediate product overflows or
// underflows spuriously. A zero scale with a nonzero power yields value * 0.
fn streaming_cov_unscale(value f64, a f64, ka int, b f64, kb int) f64 {
	if (ka != 0 && a == 0.0) || (kb != 0 && b == 0.0) {
		return value * 0.0
	}
	_, ea := math.frexp(if ka == 0 { 1.0 } else { a })
	_, eb := math.frexp(if kb == 0 { 1.0 } else { b })
	return math.ldexp(value, ka * (ea - 1) + kb * (eb - 1))
}

// push incorporates one finite pair (x, y) into the running statistics. It
// returns an error and leaves the accumulator unchanged when a value is
// non-finite or its deviation from the running mean overflows f64.
pub fn (mut s StreamingCovariance) push(x f64, y f64) ! {
	if !finite_value(x) || !finite_value(y) {
		return error('stats.StreamingCovariance.push: values must be finite')
	}
	if s.n == 0 {
		s.n = 1
		s.origin_x = x
		s.origin_y = y
		s.mean_x = 0.0
		s.mean_y = 0.0
		s.raw_x = streaming_cov_scale(x)
		s.raw_y = streaming_cov_scale(y)
		x2 := streaming_cov_in_units(x, s.raw_x) * streaming_cov_in_units(x, s.raw_x)
		y2 := streaming_cov_in_units(y, s.raw_y) * streaming_cov_in_units(y, s.raw_y)
		s.sum_x2 = x2
		s.sum_y2 = y2
		s.sum_x2y2 = x2 * y2
		return
	}
	ox := x - s.origin_x
	oy := y - s.origin_y
	// dx and dy are in data units and only select the scales; they may round.
	dx := ox - s.mean_x * s.scale_x
	dy := oy - s.mean_y * s.scale_y
	if !finite_value(dx) || !finite_value(dy) {
		return error('stats.StreamingCovariance.push: deviation from the mean overflows f64')
	}
	if math.abs(dx) >= 2.0 * s.scale_x {
		scale := streaming_cov_scale(dx)
		if scale != 0.0 {
			r := streaming_cov_ratio(s.scale_x, scale)
			s.m2_x *= r * r
			s.c_xy *= r
			s.mean_x *= r
			s.scale_x = scale
		}
	}
	if math.abs(dy) >= 2.0 * s.scale_y {
		scale := streaming_cov_scale(dy)
		if scale != 0.0 {
			r := streaming_cov_ratio(s.scale_y, scale)
			s.m2_y *= r * r
			s.c_xy *= r
			s.mean_y *= r
			s.scale_y = scale
		}
	}
	if math.abs(x) >= 2.0 * s.raw_x {
		scale := streaming_cov_scale(x)
		if scale != 0.0 {
			r := streaming_cov_ratio(s.raw_x, scale)
			s.sum_x2 *= r * r
			s.sum_x2y2 *= r * r
			s.raw_x = scale
		}
	}
	if math.abs(y) >= 2.0 * s.raw_y {
		scale := streaming_cov_scale(y)
		if scale != 0.0 {
			r := streaming_cov_ratio(s.raw_y, scale)
			s.sum_y2 *= r * r
			s.sum_x2y2 *= r * r
			s.raw_y = scale
		}
	}
	s.n++
	n := f64(s.n)
	fx := streaming_cov_in_units(ox, s.scale_x)
	fy := streaming_cov_in_units(oy, s.scale_y)
	ux := fx - s.mean_x
	uy := fy - s.mean_y
	s.mean_x += ux / n
	s.mean_y += uy / n
	ux2 := fx - s.mean_x
	uy2 := fy - s.mean_y
	s.m2_x += ux * ux2
	s.m2_y += uy * uy2
	s.c_xy += ux * uy2
	x2 := streaming_cov_in_units(x, s.raw_x) * streaming_cov_in_units(x, s.raw_x)
	y2 := streaming_cov_in_units(y, s.raw_y) * streaming_cov_in_units(y, s.raw_y)
	s.sum_x2 += x2
	s.sum_y2 += y2
	s.sum_x2y2 += x2 * y2
}

// merge combines two independent StreamingCovariance accumulators in O(1) time.
// When the distance between the two means overflows f64, the count stays valid
// and the other statistics of the result report errors.
pub fn (a StreamingCovariance) merge(b StreamingCovariance) StreamingCovariance {
	if a.n == 0 {
		return b
	}
	if b.n == 0 {
		return a
	}
	na := f64(a.n)
	nb := f64(b.n)
	n := na + nb
	ox := b.origin_x - a.origin_x
	oy := b.origin_y - a.origin_y
	// dx and dy are in data units and only select the scales; they may round.
	dx := ox + (b.mean_x * b.scale_x - a.mean_x * a.scale_x)
	dy := oy + (b.mean_y * b.scale_y - a.mean_y * a.scale_y)
	scale_x := math.max(math.max(a.scale_x, b.scale_x), streaming_cov_scale(dx))
	scale_y := math.max(math.max(a.scale_y, b.scale_y), streaming_cov_scale(dy))
	ax := streaming_cov_ratio(a.scale_x, scale_x)
	ay := streaming_cov_ratio(a.scale_y, scale_y)
	bx := streaming_cov_ratio(b.scale_x, scale_x)
	by := streaming_cov_ratio(b.scale_y, scale_y)
	ux := streaming_cov_in_units(ox, scale_x) + (b.mean_x * bx - a.mean_x * ax)
	uy := streaming_cov_in_units(oy, scale_y) + (b.mean_y * by - a.mean_y * ay)
	raw_x := math.max(a.raw_x, b.raw_x)
	raw_y := math.max(a.raw_y, b.raw_y)
	arx := streaming_cov_ratio(a.raw_x, raw_x)
	ary := streaming_cov_ratio(a.raw_y, raw_y)
	brx := streaming_cov_ratio(b.raw_x, raw_x)
	bry := streaming_cov_ratio(b.raw_y, raw_y)
	factor := (na * nb) / n
	return StreamingCovariance{
		n:        a.n + b.n
		origin_x: a.origin_x
		origin_y: a.origin_y
		mean_x:   a.mean_x * ax + ux * (nb / n)
		mean_y:   a.mean_y * ay + uy * (nb / n)
		scale_x:  scale_x
		scale_y:  scale_y
		m2_x:     a.m2_x * ax * ax + b.m2_x * bx * bx + ux * ux * factor
		m2_y:     a.m2_y * ay * ay + b.m2_y * by * by + uy * uy * factor
		c_xy:     a.c_xy * ax * ay + b.c_xy * bx * by + ux * uy * factor
		raw_x:    raw_x
		raw_y:    raw_y
		sum_x2:   a.sum_x2 * arx * arx + b.sum_x2 * brx * brx
		sum_y2:   a.sum_y2 * ary * ary + b.sum_y2 * bry * bry
		sum_x2y2: a.sum_x2y2 * (arx * arx) * (ary * ary) + b.sum_x2y2 * (brx * brx) * (bry * bry)
	}
}

// covariance returns C_xy / (n - ddof) with delta degrees of freedom ddof, in
// data units. Returns an error when the accumulated co-moment or result is
// outside the finite f64 range.
pub fn (s &StreamingCovariance) covariance(ddof int) !f64 {
	if ddof < 0 || u64(ddof) >= s.n {
		return error('stats.StreamingCovariance.covariance: require 0 <= ddof < n')
	}
	if !finite_value(streaming_cov_unscale(s.c_xy, s.scale_x, 1, s.scale_y, 1)) {
		return error('stats.StreamingCovariance.covariance: accumulated co-moment overflowed f64')
	}
	return streaming_cov_finite(streaming_cov_unscale(s.c_xy / f64(s.n - u64(ddof)), s.scale_x,
		1, s.scale_y, 1), 'StreamingCovariance.covariance')
}

// correlation returns the Pearson correlation coefficient in [-1, 1], or 0.0
// when either marginal variance is zero. Returns an error when an accumulated
// sum of squares or products overflowed f64 in data units.
pub fn (s &StreamingCovariance) correlation() !f64 {
	if s.n < 2 {
		return error('stats.StreamingCovariance.correlation: need at least 2 observations')
	}
	// Checked up front so a zero marginal or division cannot mask an overflowed sum.
	if !finite_value(streaming_cov_unscale(s.m2_x, s.scale_x, 2, s.scale_y, 0))
		|| !finite_value(streaming_cov_unscale(s.m2_y, s.scale_x, 0, s.scale_y, 2))
		|| !finite_value(streaming_cov_unscale(s.c_xy, s.scale_x, 1, s.scale_y, 1)) {
		return error('stats.StreamingCovariance.correlation: accumulated sums overflowed f64')
	}
	if s.m2_x == 0.0 || s.m2_y == 0.0 {
		return 0.0
	}
	return math.clamp(s.c_xy / (math.sqrt(s.m2_x) * math.sqrt(s.m2_y)), -1.0, 1.0)
}

// normalized_cross_fourth_moment returns E[X^2 Y^2] / (E[X^2] E[Y^2]), a
// scale-invariant fourth-order dependence diagnostic that equals 1 for
// independent zero-mean variables and 2 for circularly mixed Laplace pairs.
// Returns an error when an accumulated raw sum overflowed f64 in data units.
pub fn (s &StreamingCovariance) normalized_cross_fourth_moment() !f64 {
	if s.n == 0 {
		return error('stats.StreamingCovariance.normalized_cross_fourth_moment: accumulator is empty')
	}
	if !finite_value(streaming_cov_unscale(s.sum_x2, s.raw_x, 2, s.raw_y, 0))
		|| !finite_value(streaming_cov_unscale(s.sum_y2, s.raw_x, 0, s.raw_y, 2))
		|| !finite_value(streaming_cov_unscale(s.sum_x2y2, s.raw_x, 2, s.raw_y, 2)) {
		return error('stats.StreamingCovariance.normalized_cross_fourth_moment: accumulated sums overflowed f64')
	}
	if s.sum_x2 == 0.0 || s.sum_y2 == 0.0 {
		return error('stats.StreamingCovariance.normalized_cross_fourth_moment: degenerate zero second moment')
	}
	n := f64(s.n)
	denominator := (s.sum_x2 / n) * (s.sum_y2 / n)
	if denominator == 0.0 || !finite_value(denominator) {
		return error('stats.StreamingCovariance.normalized_cross_fourth_moment: second moments are outside the f64 range')
	}
	return streaming_cov_finite((s.sum_x2y2 / n) / denominator,
		'StreamingCovariance.normalized_cross_fourth_moment')
}
