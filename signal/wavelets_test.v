module signal

import math

fn assert_wavelet_close(actual f64, expected f64, tolerance f64) {
	assert math.abs(actual - expected) < tolerance, 'expected ${expected}, got ${actual}'
}

// Reference values were computed with mpmath at 50 significant digits from the
// exact db2 filter coefficients.
fn test_daubechies2_matches_reference_values() {
	approximation, detail := daubechies2_forward([f64(1.0), 2.0, 3.0, 4.0])!
	assert approximation.len == 2 && detail.len == 2
	assert_wavelet_close(approximation[0], 2.3107890345411486, 1e-14)
	assert_wavelet_close(approximation[1], 4.760278777324327, 1e-14)
	assert_wavelet_close(detail[0], 0.0, 1e-14)
	assert_wavelet_close(detail[1], -1.4142135623730951, 1e-14)
}

fn test_daubechies2_roundtrip_and_energy() {
	values := [f64(0.5), -1.25, 2.0, 0.75, -0.5, 3.0, -2.0, 1.0]
	approximation, detail := daubechies2_forward(values)!
	reconstructed := daubechies2_inverse(approximation, detail)!
	assert reconstructed.len == values.len
	for i, value in values {
		assert_wavelet_close(reconstructed[i], value, 1e-14)
	}
	mut energy := 0.0
	mut transformed_energy := 0.0
	for value in values {
		energy += value * value
	}
	for value in approximation {
		transformed_energy += value * value
	}
	for value in detail {
		transformed_energy += value * value
	}
	assert_wavelet_close(transformed_energy, energy, 1e-14)
}

fn test_daubechies2_constant_signal() {
	approximation, detail := daubechies2_forward([f64(1.0), 1.0, 1.0, 1.0])!
	for value in approximation {
		assert_wavelet_close(value, math.sqrt(2.0), 1e-14)
	}
	for value in detail {
		assert_wavelet_close(value, 0.0, 1e-14)
	}
}

fn test_daubechies2_rejects_odd_length() {
	if _, _ := daubechies2_forward([f64(1.0), 2.0, 3.0]) {
		assert false, 'odd input length should be rejected'
	}
}

fn test_daubechies2_rejects_empty_input() {
	if _, _ := daubechies2_forward([]) {
		assert false, 'empty input should be rejected'
	}
}

fn test_daubechies2_rejects_mismatched_inverse() {
	if _ := daubechies2_inverse([f64(1.0)], []) {
		assert false, 'mismatched inverse inputs should be rejected'
	}
}

fn test_daubechies2_rejects_non_finite() {
	if _, _ := daubechies2_forward([f64(1.0), math.nan()]) {
		assert false, 'NaN input should be rejected'
	}
	if _ := daubechies2_inverse([f64(1.0)], [math.inf(1)]) {
		assert false, 'infinite detail should be rejected'
	}
}
