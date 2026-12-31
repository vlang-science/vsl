module stats

import math

fn approx_eq(a f64, b f64, tol f64) bool {
	diff := math.abs(a - b)
	scale := math.max(1.0, math.max(math.abs(a), math.abs(b)))
	return diff <= tol * scale
}

fn test_summary_fast_matches_summarize() {
	for n in [1, 2, 3, 4, 5, 7, 13, 257] {
		mut vals := []f64{len: n}
		for i in 0 .. n {
			vals[i] = f64(i * 3 % 17) * 0.75 - 4.25
		}
		ddof := if n > 1 { 1 } else { 0 }
		fast := summary_fast(vals, ddof)!
		ref := summarize(vals, ddof)!
		assert fast.count == ref.count
		assert approx_eq(fast.mean, ref.mean, 1e-12)
		assert approx_eq(fast.variance, ref.variance, 1e-12)
		assert approx_eq(fast.stddev, ref.stddev, 1e-12)
		assert fast.min == ref.min
		assert fast.max == ref.max

		m, v, s := mean_variance_std(vals, ddof)!
		assert approx_eq(m, ref.mean, 1e-12)
		assert approx_eq(v, ref.variance, 1e-12)
		assert approx_eq(s, ref.stddev, 1e-12)
	}
}

fn test_summary_fast_large_offset_and_constant() {
	offset_vals := [1.0e9 + 1.0, 1.0e9 + 2.0, 1.0e9 + 3.0, 1.0e9 + 4.0]
	s := summary_fast(offset_vals, 1)!
	assert approx_eq(s.mean, 1.0e9 + 2.5, 1e-12)
	assert approx_eq(s.variance, 5.0 / 3.0, 1e-11)
	assert approx_eq(s.stddev, math.sqrt(5.0 / 3.0), 1e-11)

	const_vals := [42.0, 42.0, 42.0, 42.0, 42.0]
	sc := summary_fast(const_vals, 1)!
	assert sc.mean == 42.0
	assert sc.variance == 0.0
	assert sc.stddev == 0.0
	assert sc.min == 42.0
	assert sc.max == 42.0
}

fn test_summary_fast_errors_and_omit() {
	if _ := summary_fast([], 0) {
		assert false, 'expected error for empty input'
	}
	if _ := summary_fast([1.0], 1) {
		assert false, 'expected error for ddof >= n'
	}
	if _ := summary_fast([1.0, math.nan(), 3.0], 0) {
		assert false, 'expected error for NaN'
	}
	if _ := summary_fast([1.0, math.inf(1), 3.0], 0) {
		assert false, 'expected error for Inf'
	}
	mixed := [math.nan(), 2.0, math.inf(1), 4.0, 6.0, math.inf(-1), 8.0]
	so := summary_fast_omit_nonfinite(mixed, 1)!
	ref := summarize_with_policy(mixed, 1, .omit)!
	assert so.count == 4
	assert approx_eq(so.mean, ref.mean, 1e-13)
	assert approx_eq(so.variance, ref.variance, 1e-13)
	assert approx_eq(so.stddev, ref.stddev, 1e-13)
	assert so.min == 2.0
	assert so.max == 8.0
	if _ := summary_fast_omit_nonfinite([math.nan(), math.inf(1)], 0) {
		assert false, 'expected error when all non-finite'
	}
}
