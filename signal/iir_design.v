module signal

import math

fn butterworth_cutoff(order int, cutoff f64) !f64 {
	if order < 1 {
		return error('signal: filter order must be positive')
	}
	if math.is_nan(cutoff) || math.is_inf(cutoff, 0) || cutoff <= 0.0 || cutoff >= 0.5 {
		return error('signal: cutoff must be in (0, 0.5) cycles per sample')
	}
	return math.tan(math.pi * cutoff)
}

fn poly_product(a []f64, b []f64) []f64 {
	mut result := []f64{len: a.len + b.len - 1}
	for i, first in a {
		for j, second in b {
			result[i + j] += first * second
		}
	}
	return result
}

fn binomial_powers(n int, negative bool) []f64 {
	mut coefficients := [f64(1.0)]
	for _ in 0 .. n {
		sign := if negative { -1.0 } else { 1.0 }
		coefficients = poly_product(coefficients, [1.0, sign])
	}
	return coefficients
}

fn evaluate_polynomial(coefficients []f64, value f64) f64 {
	mut result := 0.0
	mut power := 1.0
	for coefficient in coefficients {
		result += coefficient * power
		power *= value
	}
	return result
}

fn butterworth_coefficients(order int, cutoff f64, highpass bool) !([]f64, []f64) {
	omega := butterworth_cutoff(order, cutoff)!
	// Denominator in q = z^-1, obtained by applying the bilinear transform
	// s = (1 - q) / (1 + q) to the analog Butterworth denominator. Each
	// conjugate pole pair contributes the quadratic s^2 - 2 cos(phi) omega s
	// + omega^2, and an odd order leaves one real pole at s = -omega.
	mut denominator := [f64(1.0)]
	if order % 2 == 1 {
		denominator = poly_product(denominator, [1.0 + omega, omega - 1.0])
	}
	for k in 0 .. order / 2 {
		phi := math.pi * f64(2 * k + order + 1) / f64(2 * order)
		quadratic := [
			-2.0 * math.cos(phi) * omega,
			omega * omega,
		]
		// (1 - q)^2 + quadratic[0] (1 - q)(1 + q) + quadratic[1] (1 + q)^2.
		factor := [
			1.0 + quadratic[0] + quadratic[1],
			-2.0 + 2.0 * quadratic[1],
			1.0 - quadratic[0] + quadratic[1],
		]
		denominator = poly_product(denominator, factor)
	}
	numerator := binomial_powers(order, highpass)
	// Normalize the passband gain: DC for a low-pass, Nyquist for a high-pass.
	reference := if highpass { -1.0 } else { 1.0 }
	gain := evaluate_polynomial(denominator, reference) / evaluate_polynomial(numerator, reference)
	lead := denominator[0]
	mut b := []f64{len: numerator.len}
	mut a := []f64{len: denominator.len}
	for i, value in numerator {
		b[i] = gain * value / lead
	}
	for i, value in denominator {
		a[i] = value / lead
	}
	return b, a
}

// butterworth_lowpass designs a digital Butterworth low-pass IIR filter of the
// given order. `cutoff` is the -3 dB corner in cycles per sample and must lie
// strictly between 0 and 0.5. It returns numerator and denominator coefficients
// (b, a) in the SciPy convention with a[0] == 1 and unit DC gain, suitable for
// `lfilter`, `filtfilt`, and `FilterState`. The bilinear transform warps the
// analog prototype so the digital corner is exact; direct-form application
// becomes numerically sensitive for high orders, so prefer moderate orders or
// `FilterState` streaming.
pub fn butterworth_lowpass(order int, cutoff f64) !([]f64, []f64) {
	b, a := butterworth_coefficients(order, cutoff, false)!
	return b, a
}

// butterworth_highpass designs a digital Butterworth high-pass IIR filter of the
// given order. `cutoff` is the -3 dB corner in cycles per sample and must lie
// strictly between 0 and 0.5. It returns (b, a) with a[0] == 1 and unit Nyquist
// gain; the conventions and numerical limitations match `butterworth_lowpass`.
pub fn butterworth_highpass(order int, cutoff f64) !([]f64, []f64) {
	b, a := butterworth_coefficients(order, cutoff, true)!
	return b, a
}
