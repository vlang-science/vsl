module signal

import math

fn finite_wavelet_values(values []f64, name string) ! {
	for value in values {
		if math.is_nan(value) || math.is_inf(value, 0) {
			return error('signal.${name}: inputs must be finite')
		}
	}
}

// haar_forward computes one level of the orthonormal discrete Haar transform.
// For odd-length input, the last sample is repeated before transforming, so the
// returned approximation and detail arrays have length ceil(n/2).
pub fn haar_forward(values []f64) !([]f64, []f64) {
	if values.len == 0 {
		return error('signal.haar_forward: input must not be empty')
	}
	finite_wavelet_values(values, 'haar_forward') or {
		return err
	}
	mut extended := values.clone()
	if values.len % 2 == 1 {
		extended << values[values.len - 1]
	}
	mut approximation := []f64{len: extended.len / 2}
	mut detail := []f64{len: extended.len / 2}
	factor := 1.0 / math.sqrt(2.0)
	for k in 0 .. approximation.len {
		left := extended[2 * k]
		right := extended[2 * k + 1]
		approximation[k] = left * factor + right * factor
		detail[k] = left * factor - right * factor
	}
	return approximation, detail
}

// haar_inverse reconstructs the signal from one Haar level. The result has
// length 2 * len(approximation); an odd original length was extended by
// repeating its last sample in haar_forward.
pub fn haar_inverse(approximation []f64, detail []f64) ![]f64 {
	if approximation.len == 0 || approximation.len != detail.len {
		return error('signal.haar_inverse: approximation and detail must have equal non-zero length')
	}
	finite_wavelet_values(approximation, 'haar_inverse') or {
		return err
	}
	finite_wavelet_values(detail, 'haar_inverse') or {
		return err
	}
	mut reconstructed := []f64{len: 2 * approximation.len}
	factor := 1.0 / math.sqrt(2.0)
	for k in 0 .. approximation.len {
		average := approximation[k]
		difference := detail[k]
		reconstructed[2 * k] = average * factor + difference * factor
		reconstructed[2 * k + 1] = average * factor - difference * factor
	}
	return reconstructed
}

fn daubechies2_filters() ([]f64, []f64) {
	// Orthonormal four-tap db2 scaling (h) and wavelet (g) filters, with
	// g[k] = (-1)^k h[3-k].
	low := [
		f64(0.48296291314453414),
		0.83651630373780791,
		0.22414386804201339,
		-0.12940952255126038,
	]
	high := [-0.12940952255126038, -0.22414386804201339, 0.83651630373780791, -0.48296291314453414]
	return low, high
}

// daubechies2_forward computes one level of the orthonormal Daubechies-2
// transform (four taps, SciPy name db2) with periodic boundary handling. The
// input must have even length and both returned arrays have length n/2.
// Parseval's identity holds across the transform.
pub fn daubechies2_forward(values []f64) !([]f64, []f64) {
	if values.len == 0 {
		return error('signal.daubechies2_forward: input must not be empty')
	}
	if values.len % 2 == 1 {
		return error('signal.daubechies2_forward: input length must be even for periodic boundary handling')
	}
	finite_wavelet_values(values, 'daubechies2_forward') or {
		return err
	}
	low, high := daubechies2_filters()
	n := values.len
	mut approximation := []f64{len: n / 2}
	mut detail := []f64{len: n / 2}
	for i in 0 .. n / 2 {
		mut low_sum := 0.0
		mut high_sum := 0.0
		for k in 0 .. 4 {
			sample := values[(2 * i + k) % n]
			low_sum += low[k] * sample
			high_sum += high[k] * sample
		}
		approximation[i] = low_sum
		detail[i] = high_sum
	}
	return approximation, detail
}

// daubechies2_inverse reconstructs one db2 level. The result has length
// 2 * len(approximation), and periodic boundary handling matches
// daubechies2_forward, so the round trip is exact up to rounding for any even
// input length.
pub fn daubechies2_inverse(approximation []f64, detail []f64) ![]f64 {
	if approximation.len == 0 || approximation.len != detail.len {
		return error('signal.daubechies2_inverse: approximation and detail must have equal non-zero length')
	}
	finite_wavelet_values(approximation, 'daubechies2_inverse') or {
		return err
	}
	finite_wavelet_values(detail, 'daubechies2_inverse') or {
		return err
	}
	low, high := daubechies2_filters()
	n := 2 * approximation.len
	mut reconstructed := []f64{len: n}
	for i in 0 .. approximation.len {
		for k in 0 .. 4 {
			reconstructed[(2 * i + k) % n] += low[k] * approximation[i] + high[k] * detail[i]
		}
	}
	return reconstructed
}
