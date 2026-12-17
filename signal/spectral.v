module signal

import math
import vsl.fft

// periodic_derivative computes the order-th periodic spectral derivative of
// uniformly sampled real data with spacing dx > 0 using PocketFFT.
//
// Convention:
// - Forward DFT is F[k] = sum_{j=0}^{n-1} f[j] * exp(-2*pi*i*k*j/n).
// - Angular frequencies follow standard FFT ordering:
//   omega[k] = 2*pi*k/(n*dx) for 0 <= k < (n+1)/2,
//   omega[k] = 2*pi*(k-n)/(n*dx) for k > n/2.
// - DC (k = 0) maps to 0 for any order >= 1.
// - For even n and odd order, the real Nyquist mode (k = n/2) is zeroed so
//   real inputs produce strictly real derivatives.
// - A singleton (n = 1) holds only the DC sample: order 0 returns a copy and
//   any positive order returns [0.0] (positive zero) without an FFT.
pub fn periodic_derivative(samples []f64, dx f64, order int) ![]f64 {
	n := samples.len
	if n == 0 {
		return error('signal.periodic_derivative: samples must be non-empty')
	}
	if math.is_nan(dx) || math.is_inf(dx, 0) || dx <= 0.0 {
		return error('signal.periodic_derivative: dx must be positive and finite')
	}
	if order < 0 {
		return error('signal.periodic_derivative: order must be non-negative')
	}
	for v in samples {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('signal.periodic_derivative: samples must be finite')
		}
	}
	if order == 0 {
		return samples.clone()
	}
	if n == 1 {
		// Only the DC mode exists and it vanishes for any positive order.
		return [0.0]
	}
	mut buf := []f64{len: 2 * n}
	for j in 0 .. n {
		buf[2 * j] = samples[j]
	}
	plan := fft.create_complex_plan_f64(n)!
	defer {
		fft.destroy_plan(plan)
	}
	if fft.forward_complex_f64(plan, mut buf) != 0 {
		return error('signal.periodic_derivative: forward FFT failed')
	}
	two_pi_over_l := (2.0 * math.pi / f64(n)) / dx
	// DC mode vanishes for any positive derivative order.
	buf[0] = 0.0
	buf[1] = 0.0
	half := n / 2
	even_n := n % 2 == 0
	rem := order % 4
	for k in 1 .. n {
		if even_n && k == half && order % 2 == 1 {
			buf[2 * k] = 0.0
			buf[2 * k + 1] = 0.0
			continue
		}
		signed_k := if k <= half { f64(k) } else { f64(k - n) }
		omega := signed_k * two_pi_over_l
		scale := math.pow(omega, f64(order))
		re := buf[2 * k]
		im := buf[2 * k + 1]
		match rem {
			0 {
				buf[2 * k] = scale * re
				buf[2 * k + 1] = scale * im
			}
			1 {
				buf[2 * k] = -scale * im
				buf[2 * k + 1] = scale * re
			}
			2 {
				buf[2 * k] = -scale * re
				buf[2 * k + 1] = -scale * im
			}
			else {
				buf[2 * k] = scale * im
				buf[2 * k + 1] = -scale * re
			}
		}
	}
	if fft.backward_complex_f64(plan, mut buf) != 0 {
		return error('signal.periodic_derivative: backward FFT failed')
	}
	inv_n := 1.0 / f64(n)
	mut out := []f64{len: n}
	for j in 0 .. n {
		out[j] = buf[2 * j] * inv_n
	}
	return out
}

// periodic_antiderivative computes the zero-mean periodic inverse derivative
// (d/dx)^{-1} of uniformly sampled real data with spacing dx > 0.
// DC (k = 0) and, for even n, the Nyquist mode (k = n/2) are zeroed so the
// operator is the exact inverse of periodic_derivative(..., 1) on the
// zero-mean, Nyquist-free periodic subspace. A singleton (n = 1) holds only
// the DC sample, so the result is [0.0] (positive zero).
pub fn periodic_antiderivative(samples []f64, dx f64) ![]f64 {
	n := samples.len
	if n == 0 {
		return error('signal.periodic_antiderivative: samples must be non-empty')
	}
	if math.is_nan(dx) || math.is_inf(dx, 0) || dx <= 0.0 {
		return error('signal.periodic_antiderivative: dx must be positive and finite')
	}
	for v in samples {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('signal.periodic_antiderivative: samples must be finite')
		}
	}
	if n == 1 {
		// Only the DC mode exists and the zero-mean antiderivative removes it.
		return [0.0]
	}
	mut buf := []f64{len: 2 * n}
	for j in 0 .. n {
		buf[2 * j] = samples[j]
	}
	plan := fft.create_complex_plan_f64(n)!
	defer {
		fft.destroy_plan(plan)
	}
	if fft.forward_complex_f64(plan, mut buf) != 0 {
		return error('signal.periodic_antiderivative: forward FFT failed')
	}
	buf[0] = 0.0
	buf[1] = 0.0
	half := n / 2
	even_n := n % 2 == 0
	for k in 1 .. n {
		if even_n && k == half {
			buf[2 * k] = 0.0
			buf[2 * k + 1] = 0.0
			continue
		}
		signed_k := if k <= half { f64(k) } else { f64(k - n) }
		inv_omega := (f64(n) / (2.0 * math.pi * signed_k)) * dx
		re := buf[2 * k]
		im := buf[2 * k + 1]
		// Division by (i * omega) multiplies by (-i / omega): (re + i*im)*(-i) = im - i*re.
		buf[2 * k] = im * inv_omega
		buf[2 * k + 1] = -re * inv_omega
	}
	if fft.backward_complex_f64(plan, mut buf) != 0 {
		return error('signal.periodic_antiderivative: backward FFT failed')
	}
	inv_n := 1.0 / f64(n)
	mut out := []f64{len: n}
	for j in 0 .. n {
		out[j] = buf[2 * j] * inv_n
	}
	return out
}

// harmonic_filter applies real per-harmonic weights to positive and conjugate
// negative Fourier modes of a periodic real signal. weights[m - 1] scales
// harmonic m >= 1; DC (m = 0) and any harmonic beyond weights.len are zeroed.
// For even n, harmonic n/2 (Nyquist) is scaled by weights[n/2 - 1] when present.
// A singleton (n = 1) holds only the DC sample, so after the same validation
// the result is [0.0] (positive zero).
pub fn harmonic_filter(samples []f64, weights []f64) ![]f64 {
	n := samples.len
	if n == 0 {
		return error('signal.harmonic_filter: samples must be non-empty')
	}
	if weights.len == 0 {
		return error('signal.harmonic_filter: weights must be non-empty')
	}
	for v in samples {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('signal.harmonic_filter: samples must be finite')
		}
	}
	for w in weights {
		if math.is_nan(w) || math.is_inf(w, 0) {
			return error('signal.harmonic_filter: weights must be finite')
		}
	}
	if n == 1 {
		// Only the DC mode exists and DC is always zeroed by the weighting rule.
		return [0.0]
	}
	mut buf := []f64{len: 2 * n}
	for j in 0 .. n {
		buf[2 * j] = samples[j]
	}
	plan := fft.create_complex_plan_f64(n)!
	defer {
		fft.destroy_plan(plan)
	}
	if fft.forward_complex_f64(plan, mut buf) != 0 {
		return error('signal.harmonic_filter: forward FFT failed')
	}
	buf[0] = 0.0
	buf[1] = 0.0
	half := n / 2
	for k in 1 .. n {
		m := if k <= half { k } else { n - k }
		w := if m >= 1 && m <= weights.len { weights[m - 1] } else { 0.0 }
		buf[2 * k] *= w
		buf[2 * k + 1] *= w
	}
	if fft.backward_complex_f64(plan, mut buf) != 0 {
		return error('signal.harmonic_filter: backward FFT failed')
	}
	inv_n := 1.0 / f64(n)
	mut out := []f64{len: n}
	for j in 0 .. n {
		out[j] = buf[2 * j] * inv_n
	}
	return out
}

// cross_spectrum returns the normalized cross-spectral density
// (1/n^2) * conj(FFT(a)) * FFT(b) split into real (co-spectrum / in-phase) and
// imaginary (quad-spectrum / quadrature) arrays of length n. For singleton
// inputs (n = 1) the result is ([a[0] * b[0]], [0.0]).
pub fn cross_spectrum(a []f64, b []f64) !([]f64, []f64) {
	n := a.len
	if n == 0 || b.len != n {
		return error('signal.cross_spectrum: inputs must be non-empty with equal length')
	}
	for i in 0 .. n {
		if math.is_nan(a[i]) || math.is_inf(a[i], 0) || math.is_nan(b[i]) || math.is_inf(b[i], 0) {
			return error('signal.cross_spectrum: inputs must be finite')
		}
	}
	if n == 1 {
		// The length-1 DFT is the identity, so conj(a0) * b0 is real.
		return [a[0] * b[0]], [0.0]
	}
	mut fa := []f64{len: 2 * n}
	mut fb := []f64{len: 2 * n}
	for i in 0 .. n {
		fa[2 * i] = a[i]
		fb[2 * i] = b[i]
	}
	plan := fft.create_complex_plan_f64(n)!
	defer {
		fft.destroy_plan(plan)
	}
	if fft.forward_complex_f64(plan, mut fa) != 0 || fft.forward_complex_f64(plan, mut fb) != 0 {
		return error('signal.cross_spectrum: forward FFT failed')
	}
	inv_n2 := 1.0 / (f64(n) * f64(n))
	mut co := []f64{len: n}
	mut quad := []f64{len: n}
	for k in 0 .. n {
		ar := fa[2 * k]
		ai := fa[2 * k + 1]
		br := fb[2 * k]
		bi := fb[2 * k + 1]
		// conj(ar + i*ai) * (br + i*bi) = (ar*br + ai*bi) + i*(ar*bi - ai*br)
		co[k] = (ar * br + ai * bi) * inv_n2
		quad[k] = (ar * bi - ai * br) * inv_n2
	}
	return co, quad
}
