module signal

import math

fn assert_iir_close(actual f64, expected f64, tolerance f64) {
	assert math.abs(actual - expected) < tolerance, 'expected ${expected}, got ${actual}'
}

fn iir_magnitude(b []f64, a []f64, frequency f64) f64 {
	mut numerator_re := 0.0
	mut numerator_im := 0.0
	mut denominator_re := 0.0
	mut denominator_im := 0.0
	for k, coefficient in b {
		angle := -2.0 * math.pi * frequency * f64(k)
		numerator_re += coefficient * math.cos(angle)
		numerator_im += coefficient * math.sin(angle)
	}
	for k, coefficient in a {
		angle := -2.0 * math.pi * frequency * f64(k)
		denominator_re += coefficient * math.cos(angle)
		denominator_im += coefficient * math.sin(angle)
	}
	return math.hypot(numerator_re, numerator_im) / math.hypot(denominator_re, denominator_im)
}

// Reference coefficients were computed with mpmath at 60 significant digits by
// applying the bilinear transform to the analog Butterworth prototype.
fn test_butterworth_lowpass_matches_reference_order2() {
	b, a := butterworth_lowpass(2, 0.25)!
	assert b.len == 3 && a.len == 3
	expected_b := [0.29289321881345248, 0.58578643762690495, 0.29289321881345248]
	expected_a := [1.0, 0.0, 0.17157287525380990]
	for i in 0 .. 3 {
		assert_iir_close(b[i], expected_b[i], 1e-12)
		assert_iir_close(a[i], expected_a[i], 1e-12)
	}
}

fn test_butterworth_lowpass_matches_reference_order3() {
	b, a := butterworth_lowpass(3, 0.1)!
	expected_b := [0.018098933007514440, 0.054296799022543320, 0.054296799022543320,
		0.018098933007514440]
	expected_a := [1.0, -1.7600418803431688, 1.1828932620378307, -0.2780599176345464]
	for i in 0 .. 4 {
		assert_iir_close(b[i], expected_b[i], 1e-12)
		assert_iir_close(a[i], expected_a[i], 1e-12)
	}
}

fn test_butterworth_lowpass_matches_reference_order4() {
	b, a := butterworth_lowpass(4, 0.2)!
	expected_b := [0.046582906636443683, 0.18633162654577473, 0.27949743981866210, 0.18633162654577473,
		0.046582906636443683]
	expected_a := [1.0, -0.78209519802333747, 0.67997852691629945, -0.18267569775303230,
		0.030118875043169247]
	for i in 0 .. 5 {
		assert_iir_close(b[i], expected_b[i], 1e-12)
		assert_iir_close(a[i], expected_a[i], 1e-12)
	}
}

fn test_butterworth_lowpass_matches_reference_order5() {
	b, a := butterworth_lowpass(5, 0.15)!
	expected_b := [0.0069331961301426048, 0.034665980650713024, 0.069331961301426048,
		0.069331961301426048, 0.034665980650713024, 0.0069331961301426048]
	expected_a := [1.0, -1.9759016164414663, 2.0134730260003076, -1.1026179777777695,
		0.32761833400015668, -0.040709489616665206]
	for i in 0 .. 6 {
		assert_iir_close(b[i], expected_b[i], 1e-12)
		assert_iir_close(a[i], expected_a[i], 1e-12)
	}
}

fn test_butterworth_first_order_matches_reference() {
	b, a := butterworth_lowpass(1, 0.3)!
	expected_b := [0.57919222016226813, 0.57919222016226813]
	expected_a := [1.0, 0.15838444032453626]
	for i in 0 .. 2 {
		assert_iir_close(b[i], expected_b[i], 1e-12)
		assert_iir_close(a[i], expected_a[i], 1e-12)
	}
}

fn test_butterworth_highpass_matches_reference_order2() {
	b, a := butterworth_highpass(2, 0.25)!
	expected_b := [0.29289321881345248, -0.58578643762690495, 0.29289321881345248]
	expected_a := [1.0, 0.0, 0.17157287525380990]
	for i in 0 .. 3 {
		assert_iir_close(b[i], expected_b[i], 1e-12)
		assert_iir_close(a[i], expected_a[i], 1e-12)
	}
}

fn test_butterworth_highpass_matches_reference_order3() {
	b, a := butterworth_highpass(3, 0.1)!
	expected_b := [0.52762438250194323, -1.5828731475058297, 1.5828731475058297, -0.52762438250194323]
	expected_a := [1.0, -1.7600418803431688, 1.1828932620378307, -0.2780599176345464]
	for i in 0 .. 4 {
		assert_iir_close(b[i], expected_b[i], 1e-12)
		assert_iir_close(a[i], expected_a[i], 1e-12)
	}
}

fn test_butterworth_highpass_matches_reference_order4() {
	b, a := butterworth_highpass(4, 0.2)!
	expected_b := [0.16717926860848990, -0.66871707443395962, 1.0030756116509394, -0.66871707443395962,
		0.16717926860848990]
	expected_a := [1.0, -0.78209519802333747, 0.67997852691629945, -0.18267569775303230,
		0.030118875043169247]
	for i in 0 .. 5 {
		assert_iir_close(b[i], expected_b[i], 1e-12)
		assert_iir_close(a[i], expected_a[i], 1e-12)
	}
}

fn test_butterworth_passband_gains() {
	low_b, low_a := butterworth_lowpass(4, 0.2)!
	assert_iir_close(iir_magnitude(low_b, low_a, 0.0), 1.0, 1e-12)
	assert_iir_close(iir_magnitude(low_b, low_a, 0.5), 0.0, 1e-12)

	high_b, high_a := butterworth_highpass(4, 0.2)!
	assert_iir_close(iir_magnitude(high_b, high_a, 0.5), 1.0, 1e-12)
	assert_iir_close(iir_magnitude(high_b, high_a, 0.0), 0.0, 1e-12)
}

fn test_butterworth_corner_is_minus_three_db() {
	for order in [1, 2, 3, 4, 5, 6] {
		low_b, low_a := butterworth_lowpass(order, 0.2)!
		assert_iir_close(iir_magnitude(low_b, low_a, 0.2), 1.0 / math.sqrt(2.0), 1e-12)
		high_b, high_a := butterworth_highpass(order, 0.2)!
		assert_iir_close(iir_magnitude(high_b, high_a, 0.2), 1.0 / math.sqrt(2.0), 1e-12)
	}
}

fn test_butterworth_impulse_response_decays() {
	b, a := butterworth_lowpass(4, 0.2)!
	mut impulse := []f64{len: 400}
	impulse[0] = 1.0
	response := lfilter(b, a, impulse)!
	mut tail_energy := 0.0
	for i in 350 .. 400 {
		tail_energy += response[i] * response[i]
	}
	assert tail_energy < 1e-20, 'impulse response tail energy ${tail_energy} suggests instability'
}

fn test_butterworth_rejects_invalid_order() {
	if _, _ := butterworth_lowpass(0, 0.1) {
		assert false, 'zero order should be rejected'
	}
}

fn test_butterworth_rejects_invalid_cutoff() {
	if _, _ := butterworth_lowpass(3, 0.0) {
		assert false, 'zero cutoff should be rejected'
	}
	if _, _ := butterworth_highpass(3, 0.5) {
		assert false, 'Nyquist cutoff should be rejected'
	}
	if _, _ := butterworth_highpass(3, math.nan()) {
		assert false, 'NaN cutoff should be rejected'
	}
}
