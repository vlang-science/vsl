module stats

import math

fn assert_bs_close(actual f64, expected f64, tol f64) {
	assert !math.is_nan(actual) && !math.is_inf(actual, 0), 'non-finite ${actual}'
	assert math.abs(actual - expected) <= tol, 'got ${actual:.17g}, expected ${expected:.17g}'
}

fn test_covariance_when_the_midpoint_is_not_representable() {
	// At 2^53 the adjacent values are two apart. Their deviations are exactly -1 and 1.
	offset := math.ldexp(1.0, 53)
	x := [offset, offset + 2.0]
	assert covariance(x, x)! == 1.0
	assert sample_covariance(x, x)! == 2.0
}

fn test_batch_moments_and_covariance_stability() {
	// Overflow safety for large-magnitude samples (previously overflowed to NaN/+inf)
	big := [1e154, -1e154, 1e154, -1e154]
	assert_bs_close(skewness(big)!, 0.0, 1e-14)
	assert_bs_close(excess_kurtosis(big)!, -2.0, 1e-14)
	assert_bs_close(pearson_correlation(big, big)!, 1.0, 1e-14)

	// Huge constant offset cancellation safety (including 1e15 where unanchored sum loses precision)
	shifted := [1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0, 1e12 + 4.0]
	assert_bs_close(skewness(shifted)!, 0.0, 1e-10)
	assert_bs_close(excess_kurtosis(shifted)!, -1.36, 1e-10)
	assert_bs_close(covariance(shifted, shifted)!, 1.25, 1e-10)
	assert_bs_close(pearson_correlation(shifted, shifted)!, 1.0, 1e-14)
	shifted15 := [1e15, 1e15, 1e15, 1e15, 1e15, 1e15, 1e15, 1e15, 1e15, 1e15 + 1.0]
	assert_bs_close(skewness(shifted15)!, 8.0 / 3.0, 1e-12)
	assert_bs_close(excess_kurtosis(shifted15)!, 46.0 / 9.0, 1e-12)

	// Subnormal preservation and asymmetric (huge, small) covariance without overflow
	tiny := [0.0, 5e-324, 0.0, 5e-324]
	assert_bs_close(excess_kurtosis(tiny)!, -2.0, 1e-14)
	assert_bs_close(pearson_correlation(tiny, tiny)!, 1.0, 1e-14)
	assert_bs_close(covariance([1e308, -1e308], [0.5, -0.5])!, 0.5e308, 1e294)
	assert_bs_close(covariance([1e308, -1e308], [5e-324, 0.0])!, 2.4703282292062327e-16, 1e-29)

	// Exact power-of-two scaling preserves 1-ULP subnormal discrimination (non-power-of-two max spread)
	q := math.ldexp(1.0, -1074)
	d := math.ldexp(1.0, -1022)
	big_a := math.ldexp(1.0, 1022)
	a_val := 1.5 * d
	b_val := 2.0 * d - q
	xs := [0.0, big_a, 0.0, big_a, 0.0, -big_a, 0.0, -big_a, 0.0]
	ys := [0.0 - q, a_val - q, -a_val - q, a_val - q, -a_val - q, d - q, -d - q, b_val - q, -b_val - q]
	assert_bs_close(covariance(xs, ys)!, math.ldexp(1.0, -52) / 9.0, 1e-30)
	assert_bs_close(sample_covariance(xs, ys)!, math.ldexp(1.0, -52) / 8.0, 1e-30)

	// Subnormal normalized cross-product must not underflow when dividing by n - ddof before ldexp
	xs2 := [0.0, big_a, -big_a, 0.0, 0.0, 0.0, 0.0, 0.0]
	ys2 := [0.0, 4.0 * q, -4.0 * q, 1.0, -1.0, 0.0, 0.0, 0.0]
	assert_bs_close(covariance(xs2, ys2)!, math.ldexp(1.0, -52), 1e-30)
	xs3 := [0.0, big_a, -big_a, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	ys3 := [0.0, 4.0 * q, -4.0 * q, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]
	assert_bs_close(sample_covariance(xs3, ys3)!, math.ldexp(1.0, -52), 1e-30)

	// Mixed huge/subnormal entries in the same variable must not flush subnormal cross-products
	xa_mix := [0.0, big_a, -big_a, q, -q, 0.0, 0.0, 0.0]
	ya_mix := [0.0, 0.0, 0.0, big_a, -big_a, 0.0, 0.0, 0.0]
	assert_bs_close(covariance(xa_mix, ya_mix)!, math.ldexp(1.0, -54), 1e-30)
	assert_bs_close(sample_covariance(xa_mix, ya_mix)!, math.ldexp(1.0, -51) / 7.0, 1e-30)
	xb_mix := [0.0, big_a, -big_a, 0.0, 0.0, 0.0, 0.0, 0.0]
	yb2 := [0.0, 2.0 * q, -2.0 * q, 1.0, -1.0, 0.0, 0.0, 0.0]
	yb6 := [0.0, 6.0 * q, -6.0 * q, 1.0, -1.0, 0.0, 0.0, 0.0]
	assert_bs_close(covariance(xb_mix, yb2)!, math.ldexp(1.0, -53), 1e-30)
	assert_bs_close(covariance(xb_mix, yb6)!, 1.5 * math.ldexp(1.0, -52), 1e-30)

	// Subnormal binary samples whose exact mean (q/2) underflows f64 must keep full correlation sign
	x_sub := [0.0, q, 0.0, q]
	y_sub := [q, 0.0, q, 0.0]
	assert_bs_close(pearson_correlation(x_sub, y_sub)!, -1.0, 1e-12)
	assert_bs_close(pearson_correlation(x_sub, x_sub)!, 1.0, 1e-12)

	// Adjacent smallest-normal values with half-ULP subnormal mean (-q/2) must not collapse
	d_min := math.ldexp(1.0, -1022)
	x_adj := [d_min + q, d_min + 2.0 * q, -2.0 * d_min - 4.0 * q, -q]
	y_adj := [-big_a, big_a, 0.0, 0.0]
	assert_bs_close(covariance(x_adj, y_adj)!, math.ldexp(1.0, -54), 1e-30)
	assert_bs_close(sample_covariance(x_adj, y_adj)!, math.ldexp(1.0, -52) / 3.0, 1e-30)

	// Small terms before large terms must still align upward without losing scale
	x_asc := [q, -q, big_a, -big_a]
	y_asc := [4.0, -4.0, 0.0, 0.0]
	assert covariance(x_asc, y_asc)! == 2.0 * q
	x_asc2 := [1.0, -1.0, 1e100, -1e100]
	y_asc2 := [1.0, -1.0, 1e100, -1e100]
	assert_bs_close(covariance(x_asc2, y_asc2)!, 0.5e200, 1e186)
}
