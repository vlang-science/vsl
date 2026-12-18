module fun

import math

fn assert_rel_close(actual f64, expected f64, tol f64) {
	assert !math.is_nan(actual) && !math.is_inf(actual, 0), 'non-finite actual ${actual}'
	assert math.abs(actual / expected - 1.0) <= tol, 'got ${actual:.17g}, expected ${expected:.17g}'
}

fn assert_ulp_within(actual f64, expected f64, max_ulp u64) {
	assert !math.is_nan(actual) && !math.is_inf(actual, 0), 'non-finite actual ${actual}'
	ab := math.f64_bits(actual)
	eb := math.f64_bits(expected)
	assert (ab >> 63) == (eb >> 63), 'sign mismatch: got ${actual:.17g}, expected ${expected:.17g}'
	diff := if ab > eb { ab - eb } else { eb - ab }
	assert diff <= max_ulp, 'got ${actual:.17g}, expected ${expected:.17g} (${diff} ULP > ${max_ulp})'
}

fn test_occupation_domains_and_identities() {
	neg_zero := math.f64_from_bits(u64(0x8000000000000000))
	assert math.is_nan(bose_occupation(-1.0))
	assert math.is_nan(bose_occupation(math.nan()))
	assert math.is_nan(fermi_occupation(math.nan()))
	assert math.is_inf(bose_occupation(neg_zero), 1)
	assert math.is_inf(bose_occupation(0.0), 1)
	assert bose_occupation(math.inf(1)) == 0.0
	assert fermi_occupation(math.inf(1)) == 0.0
	assert fermi_occupation(math.inf(-1)) == 1.0
	assert fermi_occupation(0.0) == 0.5
	assert math.abs(bose_occupation(1e-20) * 1e-20 - 1.0) < 1e-15
	assert math.abs(bose_occupation(math.ln2) - 1.0) < 1e-15
	assert_rel_close(fermi_occupation(1.0), 0.2689414213699951, 1e-15)
	// Exact Bose-Fermi doubling identity: B(z) = F(z) + 2 * B(2z)
	for z in [1e-12, 0.1, math.ln2 - 1e-9, math.ln2, math.ln2 + 1e-9, 1.0, 10.0, 40.0, 350.0, 710.0] {
		b := bose_occupation(z)
		f := fermi_occupation(z)
		assert b > 0.0 && f > 0.0
		assert math.abs((f + 2.0 * bose_occupation(2.0 * z)) / b - 1.0) < 5e-15
	}
}

fn test_occupation_log_and_derivatives() {
	neg_zero := math.f64_from_bits(u64(0x8000000000000000))
	assert math.is_nan(log_bose_occupation(-1.0))
	assert math.is_inf(log_bose_occupation(0.0), 1)
	assert math.is_inf(log_bose_occupation(neg_zero), 1)
	assert math.is_inf(log_bose_occupation(math.inf(1)), -1)
	assert math.abs(log_bose_occupation(1000.0) - (-1000.0)) < 1e-14
	assert math.abs(log_fermi_occupation(1000.0) - (-1000.0)) < 1e-14
	assert math.abs(log_fermi_occupation(-1000.0)) < 1e-14
	assert math.abs(log_bose_occupation(1e-20) - 46.051701859880914) < 1e-13
	// Sterbenz-exact root precision at binary64 math.ln2 (true value 4.638093627692599e-17)
	assert_rel_close(log_bose_occupation(math.ln2), 4.638093627692599e-17, 1e-14)
	// Derivatives
	assert math.is_nan(bose_occupation_d1(-1.0))
	assert math.is_inf(bose_occupation_d1(0.0), -1)
	assert bose_occupation_d1(math.inf(1)) == 0.0
	assert_rel_close(bose_occupation_d1(1e-10), -1.0000000000083333e20, 1e-11)
	assert_rel_close(bose_occupation_d1(math.ln2), -2.0, 1e-15)
	assert_rel_close(bose_occupation_d1(40.0), -4.248354255291589e-18, 5e-15)
	assert_rel_close(bose_occupation_d1(710.0), -4.47628622567513e-309, 5e-14)
	assert_rel_close(fermi_occupation_d1(40.0), -4.248354255291589e-18, 5e-15)
	assert_rel_close(fermi_occupation_d1(-40.0), -4.248354255291589e-18, 5e-15)
	assert fermi_occupation_d1(math.inf(1)) == 0.0
	assert fermi_occupation_d1(math.inf(-1)) == 0.0
}

fn test_log_domain_toolkit_and_logit_bce() {
	tail := 4.248354255291589e-18
	assert_rel_close(log1pexp(-40.0), tail, 5e-15)
	assert math.is_inf(log1mexp(0.0), -1)
	assert log1mexp(math.inf(-1)) == 0.0
	assert math.is_nan(log1mexp(1e-20))
	assert_rel_close(log1mexp(-40.0), -tail, 5e-15)
	assert math.is_inf(logsubexp(3.0, 3.0), -1)
	assert math.is_inf(logsubexp(math.inf(-1), math.inf(-1)), -1)
	assert math.is_nan(logsubexp(math.inf(1), math.inf(1)))
	assert math.is_nan(logsubexp(1.0, 2.0))
	assert_rel_close(logsubexp(0.0, -40.0), -tail, 5e-15)
	assert logmeanexp([1e20, 1e20]) == 1e20
	assert math.is_nan(logmeanexp([]))
	assert math.is_nan(logmeanexp([math.inf(1), math.nan()]))
	assert_rel_close(log_sigmoid(40.0), -tail, 5e-15)
	assert_rel_close(log1m_sigmoid(-40.0), -tail, 5e-15)
	assert_rel_close(log_sigmoid(-1000.0), -1000.0, 1e-15)
	assert_rel_close(logit(1e-20), -46.051701859880914, 1e-14)
	p_hi := 1.0 - math.ldexp(1.0, -50)
	assert_rel_close(logit(p_hi), 50.0 * math.ln2 - math.ldexp(1.0, -50), 1e-14)
	assert math.is_inf(logit(0.0), -1) && math.is_inf(logit(1.0), 1)
	assert math.is_nan(logit(-0.1)) && math.is_nan(logit(1.1))
	assert xlogy(0.0, 0.0) == 0.0 && xlogy(0.0, math.inf(1)) == 0.0
	assert math.is_nan(xlogy(0.0, math.nan()))
	assert xlog1py(0.0, -1.0) == 0.0 && xlog1py(0.0, math.inf(1)) == 0.0
	assert_rel_close(xlog1py(2.0, 1e-20), 2e-20, 1e-15)
	// BCE with logits and gradient
	assert_rel_close(binary_cross_entropy_with_logits([-40.0], [0.0])!, tail, 5e-15)
	assert_rel_close(binary_cross_entropy_with_logits([40.0], [1.0])!, tail, 5e-15)
	g_pos := binary_cross_entropy_with_logits_grad([40.0], [1.0])!
	assert_rel_close(g_pos[0], -tail, 5e-15)
	g_neg := binary_cross_entropy_with_logits_grad([-40.0], [0.0])!
	assert_rel_close(g_neg[0], tail, 5e-15)
}

fn test_bose_occupation_d1_small_gap_keeps_full_precision() {
	assert_rel_close(bose_occupation_d1(1e-154), -1e308, 2.5e-16)
	// Here e * e is subnormal and -(1 + e) / (e * e) is off by 4.4e-16.
	assert_rel_close(bose_occupation_d1(7.86e-155), -1.618657291403635e308, 2.5e-16)
	// The true derivative exceeds the f64 range below z of about 7.46e-155.
	assert math.is_inf(bose_occupation_d1(7.4e-155), -1)
	assert math.is_inf(bose_occupation_d1(5e-324), -1)
	// Moderate and near-split inputs stay within 2 ULP of 400-digit references.
	for pair in [
		[0.038, -692.43744830625735],
		[0.15, -44.361204777471627],
		[0.223, -20.025864192408029],
		[0.366, -7.3823596699948961],
		[0.42, -5.5863307936137687],
		[0.53, -3.4778099240663249],
		[0.8031471805599453, -1.469565572033831],
		[1.5, -0.36971047407857188],
		[2.5, -0.09742240806587639],
	] {
		got := bose_occupation_d1(pair[0])
		want := pair[1]
		ulp := math.abs(math.nextafter(want, math.inf(1)) - want)
		assert math.abs(got - want) <= 2.0 * ulp, 'bose_occupation_d1(${pair[0]}): got ${got:.17g}, want ${want:.17g}'
	}
	for pair in [
		[0.69314718, -0.22222222226369964],
		[1.82, -0.1199920680325645],
	] {
		got := fermi_occupation_d1(pair[0])
		want := pair[1]
		ulp := math.abs(math.nextafter(want, math.inf(1)) - want)
		assert math.abs(got - want) <= 2.0 * ulp, 'fermi_occupation_d1(${pair[0]}): got ${got:.17g}, want ${want:.17g}'
	}
	for pair in [
		[0.4999, -0.00040000000533328938],
		[0.5 + 1e-15, 3.9968028886505635e-15],
	] {
		got := logit(pair[0])
		want := pair[1]
		ulp := math.abs(math.nextafter(want, math.inf(1)) - want)
		assert math.abs(got - want) <= 2.0 * ulp, 'logit(${pair[0]}): got ${got:.17g}, want ${want:.17g}'
	}
	for pair in [
		[0.401, 0.706602765273732],
		[0.416, 0.6618697223248048],
		[0.432, 0.61556574827449217],
		[0.479, 0.48701285249872639],
		[0.484, 0.4739286891814405],
	] {
		got := log_bose_occupation(pair[0])
		want := pair[1]
		ulp := math.abs(math.nextafter(want, math.inf(1)) - want)
		assert math.abs(got - want) <= 2.0 * ulp, 'log_bose_occupation(${pair[0]}): got ${got:.17g}, want ${want:.17g}'
	}
	bose_mid := bose_occupation(0.532)
	bose_mid_want := 1.4238248574766166
	bose_mid_ulp := math.abs(math.nextafter(bose_mid_want, math.inf(1)) - bose_mid_want)
	assert math.abs(bose_mid - bose_mid_want) <= 2.0 * bose_mid_ulp
	// logsubexp near the exp(a) - exp(b) == 1 curve avoids a + log1mexp(b - a) cancellation.
	for triple in [
		[0.58, 0.16, -0.49016134205182837],
		[0.69, 0.03, -0.037430876605622734],
		[0.70, 0.04, -0.027430876605622719],
		[1.20, 0.84, 0.0037429324361984871],
		[10.0, 9.9999546, -2.1152843906409374e-05],
		[3e-17, -38.0, -1.3913279204802952e-18],
		[4e-17, -37.72, -1.5348018204480824e-18],
		[5e-17, -37.59, 2.6989887911107617e-18],
		[0.14, -1.8952963230535713, -5.1144747291821907e-18],
		[0.37, -0.803554600075962, 9.8528111800783121e-18],
		[0.69, -0.006304297144056782, 2.2460739186080091e-17],
		[1.065, 0.64229535926650838, 3.2052534861505764e-19],
	] {
		got := logsubexp(triple[0], triple[1])
		want := triple[2]
		ulp := math.abs(math.nextafter(want, math.inf(1)) - want)
		assert math.abs(got - want) <= 2.0 * ulp, 'logsubexp(${triple[0]}, ${triple[1]}): got ${got:.17g}, want ${want:.17g}'
	}
}

fn test_logit_bce_mean_survives_sum_overflow() {
	assert_rel_close(binary_cross_entropy_with_logits([1e308, 1e308], [0.0, 0.0])!, 1e308, 1e-15)
	for extreme in [1.7976931348623155e308, math.max_f64] {
		high := []f64{len: 11, init: extreme}
		low := []f64{len: 11, init: -extreme}
		zeros := []f64{len: 11}
		ones := []f64{len: 11, init: 1.0}
		assert_rel_close(binary_cross_entropy_with_logits(high, zeros)!, extreme, 1e-15)
		assert_rel_close(binary_cross_entropy_with_logits(low, ones)!, extreme, 1e-15)
		// Correctly classified extremes have zero loss.
		assert binary_cross_entropy_with_logits(high, ones)! == 0.0
		for g in binary_cross_entropy_with_logits_grad(high, zeros)! {
			assert_rel_close(g, 1.0 / 11.0, 1e-15)
		}
	}
	// Unequal rows: (1.6 + 1.6 + 0.8 + 0) / 4 = 1.0
	assert_rel_close(binary_cross_entropy_with_logits([1.6e308, -1.6e308, 0.8e308, -1.6e308], [
		0.0,
		1.0,
		0.0,
		0.0,
	])!, 1e308, 1e-15)
}

fn assert_bce_refuses(logits []f64, targets []f64, reason string) {
	if v := binary_cross_entropy_with_logits(logits, targets) {
		assert false, 'loss accepted ${logits}, ${targets}: ${v}'
	} else {
		assert err.msg() == 'fun.binary_cross_entropy_with_logits: ${reason}'
	}
	if g := binary_cross_entropy_with_logits_grad(logits, targets) {
		assert false, 'gradient accepted ${logits}, ${targets}: ${g}'
	} else {
		assert err.msg() == 'fun.binary_cross_entropy_with_logits_grad: ${reason}'
	}
}

fn test_logit_bce_refuses_invalid_input() {
	shape := 'samples must be non-empty and equal length'
	assert_bce_refuses([], [], shape)
	assert_bce_refuses([], [0.0], shape)
	assert_bce_refuses([1.0], [], shape)
	assert_bce_refuses([1.0, 2.0], [0.0], shape)
	for bad in [math.nan(), math.inf(1), math.inf(-1)] {
		assert_bce_refuses([1.0, 2.0], [0.0, bad], 'values must be finite')
		assert_bce_refuses([1.0, bad], [0.0, 1.0], 'values must be finite')
	}
	for bad in [-0.1, -5e-324, 1.0000000000000002, 2.0] {
		assert_bce_refuses([1.0, 2.0], [0.0, bad], 'targets must be in [0, 1]')
	}
}

fn test_log_domain_signed_zero_and_infinity_limits() {
	neg_zero := math.f64_from_bits(u64(0x8000000000000000))
	assert math.is_inf(log1mexp(neg_zero), -1)
	assert math.is_inf(logit(neg_zero), -1)
	assert math.is_inf(logsubexp(0.0, neg_zero), -1)
	assert xlogy(neg_zero, 0.0) == 0.0
	assert xlog1py(neg_zero, -1.0) == 0.0
	assert_rel_close(binary_cross_entropy_with_logits([neg_zero], [neg_zero])!, math.ln2, 1e-15)
	assert math.is_inf(bose_occupation_d1(neg_zero), -1)
	assert log1pexp(math.inf(-1)) == 0.0 && math.is_inf(log1pexp(math.inf(1)), 1)
	assert log_sigmoid(math.inf(1)) == 0.0 && math.is_inf(log_sigmoid(math.inf(-1)), -1)
	assert log1m_sigmoid(math.inf(-1)) == 0.0 && math.is_inf(log1m_sigmoid(math.inf(1)), -1)
	assert log_fermi_occupation(math.inf(-1)) == 0.0
	assert math.is_inf(log_fermi_occupation(math.inf(1)), -1)
	assert math.is_inf(logsubexp(math.inf(1), 0.0), 1)
	assert logsubexp(2.0, math.inf(-1)) == 2.0
	assert math.is_inf(logmeanexp([math.inf(-1), math.inf(-1)]), -1)
	assert math.is_inf(logmeanexp([math.inf(-1), math.inf(1)]), 1)
}

fn test_log_domain_subnormal_and_overflow_limits() {
	tiny := 5e-324
	log_tiny := -744.4400719213812
	assert_rel_close(log1mexp(-tiny), log_tiny, 1e-15)
	assert_rel_close(logit(tiny), log_tiny, 1e-15)
	assert_rel_close(logsubexp(tiny, 0.0), log_tiny, 1e-15)
	assert_rel_close(log_bose_occupation(tiny), -log_tiny, 1e-15)
	assert math.is_inf(bose_occupation(tiny), 1)
	// b - a overflows to -inf, yet the result is exactly a.
	assert logsubexp(math.max_f64, -math.max_f64) == math.max_f64
	assert logmeanexp([math.max_f64, -math.max_f64]) == math.max_f64
	assert log1pexp(math.max_f64) == math.max_f64
	assert log_sigmoid(-math.max_f64) == -math.max_f64
	assert log_bose_occupation(math.max_f64) == -math.max_f64
}

fn test_log_domain_nan_propagation() {
	nan := math.nan()
	for f in [log1mexp, log1pexp, log_sigmoid, log1m_sigmoid, logit, bose_occupation, fermi_occupation,
		log_bose_occupation, log_fermi_occupation, bose_occupation_d1, fermi_occupation_d1] {
		assert math.is_nan(f(nan))
	}
	for f in [logsubexp, xlogy, xlog1py] {
		assert math.is_nan(f(nan, 0.0))
		assert math.is_nan(f(0.0, nan))
	}
	assert math.is_nan(logmeanexp([nan, math.inf(1)]))
}

fn test_logmeanexp_logsubexp_and_bce_grad_cancellation_regressions() {
	// B1: near-equal logmeanexp inputs must not cancel log1p(sum) against log(n)
	assert_ulp_within(logmeanexp([1e-20, 0.0]), 4.9999999999999997e-21, 2)
	assert_ulp_within(logmeanexp([0.0, -1e-10]), -4.9999999998750003e-11, 2)
	assert_ulp_within(logmeanexp([1e-10, -1e-10]), 5.0000000000000005e-21, 2)
	assert_ulp_within(logmeanexp([1e-4, -1e-4]), 4.9999999916666675e-9, 2)
	assert_ulp_within(logmeanexp([0.30, -0.448]), -0.005634095949340944, 2)
	assert_ulp_within(logmeanexp([0.31, -0.434]), 0.0056526782771993949, 2)
	assert_ulp_within(logmeanexp([0.31, -0.478]), -0.0083107835330686851, 2)
	assert_ulp_within(logmeanexp([math.ln2, -40.0]), -2.1066291010817203e-17, 2)
	assert_ulp_within(logmeanexp([math.ln2, -705.0]), -2.3190468138462996e-17, 2)
	assert_ulp_within(logmeanexp([10.0, 10.0 - 1e-10]), 9.9999999999500009, 2)
	// n >= 3 non-power-of-two fallback, repeated maxima, and near-zero root cancellation
	mut lme_n10 := [1.5]
	for _ in 0 .. 9 {
		lme_n10 << -1000.0
	}
	assert_ulp_within(logmeanexp(lme_n10), -0.8025850929940457, 2)
	mut lme_n625 := []f64{cap: 625}
	for _ in 0 .. 48 {
		lme_n625 << 1.625
	}
	for _ in 0 .. 577 {
		lme_n625 << -1000.0
	}
	assert_ulp_within(logmeanexp(lme_n625), -0.9415506388285105, 2)
	mut lme_n623 := [3.5]
	for _ in 0 .. 622 {
		lme_n623 << -0.9
	}
	assert_ulp_within(logmeanexp(lme_n623), -0.7785484831011535, 2)
	mut lme_n45 := [-0.12499999999999994]
	for _ in 0 .. 44 {
		lme_n45 << -0.8282499999999999
	}
	assert_ulp_within(logmeanexp(lme_n45), -0.8058297113473462, 1)
	mut lme_n10_root := [math.log(10.0)]
	for _ in 0 .. 9 {
		lme_n10_root << -1000.0
	}
	assert_ulp_within(logmeanexp(lme_n10_root), 2.1707562233822494e-16, 2)
	assert_ulp_within(logmeanexp([1.1, 1.1, -1000.0]), 0.6945348918918357, 2)
	assert_ulp_within(logmeanexp([0.4, 0.2, -0.1, -0.3, -0.5, -0.8, -1.2]), -0.20265192294269238,
		2)
	// B2: logsubexp outside |res| < 0.7 must not lose ULP when a cancels -log(-expm1(b-a))
	assert_ulp_within(logsubexp(34.0, 34.0 - math.ldexp(1.0, -47)), 1.4220825136825670, 2)
	assert_ulp_within(logsubexp(33.0, 33.0 - math.ldexp(1.0, -47)), 0.4220825136825669, 2)
	assert_ulp_within(logsubexp(100.0, 100.0 - math.ldexp(1.0, -46)), 68.115229694242515, 2)
	// S1: fractional-target BCE gradient near zero must avoid sigmoid(x) - 0.5 cancellation
	g_half := binary_cross_entropy_with_logits_grad([1e-8], [0.5])!
	assert_ulp_within(g_half[0], 2.5000000000000001e-9, 2)
	x_s1 := math.ldexp(1.0, -20)
	y_s1 := 0.5 + math.ldexp(1.0, -22)
	g_s1 := binary_cross_entropy_with_logits_grad([x_s1, -x_s1], [y_s1, 1.0 - y_s1])!
	assert_ulp_within(g_s1[0], -9.0350181040450485e-21, 2)
	assert_ulp_within(g_s1[1], 9.0350181040450485e-21, 2)
	g_m20 := binary_cross_entropy_with_logits_grad([-20.0], [2.0611536181902037e-9])!
	assert_ulp_within(g_m20[0], -1.5737199528856919e-25, 2)
	// Mild cancellation (<= 4x) and extreme-exponent fractional targets stay <= 2 ULP.
	g_ln9 := binary_cross_entropy_with_logits_grad([2.1972245773362196], [0.65625])!
	assert_ulp_within(g_ln9[0], 0.24375000000000002, 2)
	g_70 := binary_cross_entropy_with_logits_grad([70.0], [1.0 - math.ldexp(1.0, -53)])!
	assert_ulp_within(g_70[0], 1.1102230246251526e-16, 2)
	g_m708 := binary_cross_entropy_with_logits_grad([-708.0], [1.653776501819204e-308])!
	assert_ulp_within(g_m708[0], 1.6537765018192037e-308, 2)
	g_m744 := binary_cross_entropy_with_logits_grad([-744.0], [math.ldexp(1.0, -1074)])!
	assert_ulp_within(g_m744[0], 4.9406564584124654e-324, 2)
}
