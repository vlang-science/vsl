module ml

import math
import vsl.errors
import vsl.lapack

// validate_regression_inputs checks the shared matrix/target/weight contract of
// the matrix-based regressors and returns the feature count. It requires at
// least one sample and one feature, equal row widths, one finite target per
// sample, finite features, and either no weights or one finite non-negative
// weight per sample with a positive sum.
fn validate_regression_inputs(x [][]f64, y []f64, sample_weights []f64, name string) !int {
	if x.len == 0 {
		return errors.error('${name}: requires at least one sample', .einval)
	}
	n_features := x[0].len
	if n_features == 0 {
		return errors.error('${name}: requires at least one feature', .einval)
	}
	if y.len != x.len {
		return errors.error('${name}: target count must match sample count', .einval)
	}
	if sample_weights.len != 0 && sample_weights.len != x.len {
		return errors.error('${name}: sample_weights must be empty or match the number of samples',
			.einval)
	}
	mut weight_sum := 0.0
	for i, row in x {
		if row.len != n_features {
			return errors.error('${name}: rows must have equal length', .einval)
		}
		for value in row {
			if math.is_nan(value) || math.is_inf(value, 0) {
				return errors.error('${name}: features must be finite', .einval)
			}
		}
		if math.is_nan(y[i]) || math.is_inf(y[i], 0) {
			return errors.error('${name}: targets must be finite', .einval)
		}
		if sample_weights.len > 0 {
			weight := sample_weights[i]
			if math.is_nan(weight) || math.is_inf(weight, 0) || weight < 0.0 {
				return errors.error('${name}: sample weights must be finite and non-negative',
					.einval)
			}
			weight_sum += weight
			if math.is_inf(weight_sum, 0) {
				return errors.error('${name}: sum of sample weights overflowed', .einval)
			}
		}
	}
	if sample_weights.len > 0 && weight_sum <= 0.0 {
		return errors.error('${name}: sample weights must have a positive sum', .einval)
	}
	return n_features
}

// solve_weighted_least_squares minimizes
// `0.5 * sum_i w_i * (y_i - intercept - x_i^T coef)^2 + 0.5 * alpha * ||coef||^2`
// with weighted feature and target centering, so the intercept is unpenalized.
// The centered system is solved through a thin SVD: at `alpha == 0` singular
// values at or below the numerical rank tolerance are dropped, which returns
// the minimum-norm least-squares solution for singular, collinear or
// underdetermined designs; at `alpha > 0` every singular value is shrunk by
// `s^2 + alpha`, so the solution stays finite and unique. An empty
// `sample_weights` slice assigns unit weight.
fn solve_weighted_least_squares(x [][]f64, y []f64, sample_weights []f64, alpha f64, name string) !([]f64, f64) {
	n := validate_regression_inputs(x, y, sample_weights, name)!
	m := x.len

	mut weight_sum := 0.0
	mut y_sum := 0.0
	mut x_sums := []f64{len: n}
	for i in 0 .. m {
		weight := if sample_weights.len == 0 { 1.0 } else { sample_weights[i] }
		weight_sum += weight
		y_sum += weight * y[i]
		for j in 0 .. n {
			x_sums[j] += weight * x[i][j]
		}
	}
	if weight_sum <= 0.0 {
		return errors.error('${name}: sample weights must have a positive sum', .einval)
	}
	y_mean := y_sum / weight_sum
	if math.is_nan(y_mean) || math.is_inf(y_mean, 0) {
		return errors.error('${name}: weighted target mean overflowed', .einval)
	}
	mut x_means := []f64{len: n}
	for j in 0 .. n {
		x_means[j] = x_sums[j] / weight_sum
		if math.is_nan(x_means[j]) || math.is_inf(x_means[j], 0) {
			return errors.error('${name}: weighted feature mean overflowed', .einval)
		}
	}

	mut active_count := 0
	for i in 0 .. m {
		weight := if sample_weights.len == 0 { 1.0 } else { sample_weights[i] }
		if weight > 0.0 {
			active_count++
		}
	}
	if active_count == 0 {
		return errors.error('${name}: sample weights must have a positive sum', .einval)
	}

	mut theta := []f64{len: n}
	if active_count > 1 {
		mut xw := []f64{len: active_count * n}
		mut yw := []f64{len: active_count}
		mut row := 0
		for i in 0 .. m {
			weight := if sample_weights.len == 0 { 1.0 } else { sample_weights[i] }
			if weight == 0.0 {
				continue
			}
			sqrt_w := math.sqrt(weight)
			yw[row] = sqrt_w * (y[i] - y_mean)
			if math.is_nan(yw[row]) || math.is_inf(yw[row], 0) {
				return errors.error('${name}: centered weighted target overflowed', .einval)
			}
			for j in 0 .. n {
				xw[row * n + j] = sqrt_w * (x[i][j] - x_means[j])
				if math.is_nan(xw[row * n + j]) || math.is_inf(xw[row * n + j], 0) {
					return errors.error('${name}: centered weighted feature overflowed',
						.einval)
				}
			}
			row++
		}

		k := if active_count < n { active_count } else { n }
		mut s := []f64{len: k}
		mut u := []f64{len: active_count * k}
		mut vt := []f64{len: k * n}
		mut info := lapack.dgesdd(.svd_store, active_count, n, mut xw, n, s, mut u, k, mut
			vt, n)
		$if !vsl_lapack_lapacke ? {
			if info > 0 {
				superb := []f64{len: k}
				info = lapack.dgesvd(.svd_store, .svd_store, active_count, n, mut xw,
					n, s, mut u, k, mut vt, n, superb)
			}
		}
		if info != 0 {
			return errors.error('${name}: SVD solver failed with info=${info}', .efailed)
		}

		max_s := if k > 0 { s[0] } else { 0.0 }
		sv_tol := f64(if active_count > n { active_count } else { n }) * 2.220446049250313e-16 * max_s
		for l in 0 .. k {
			sl := s[l]
			if alpha == 0.0 && sl <= sv_tol {
				continue
			}
			denom := sl * sl + alpha
			if denom <= 0.0 {
				continue
			}
			mut ut_y := 0.0
			for r in 0 .. active_count {
				ut_y += u[r * k + l] * yw[r]
			}
			scale := (sl / denom) * ut_y
			for j in 0 .. n {
				theta[j] += scale * vt[l * n + j]
			}
		}
	}

	mut intercept := y_mean
	for j in 0 .. n {
		if math.is_nan(theta[j]) || math.is_inf(theta[j], 0) {
			return errors.error('${name}: solved coefficient is not finite', .efailed)
		}
		intercept -= theta[j] * x_means[j]
	}
	if math.is_nan(intercept) || math.is_inf(intercept, 0) {
		return errors.error('${name}: solved intercept is not finite', .efailed)
	}
	return theta, intercept
}

// regression_r2 returns the coefficient of determination of predictions
// against targets. A constant target scores 1.0 only when every residual is
// exactly zero and 0.0 otherwise, mirroring the degenerate-variance case of
// scikit-learn's r2_score without producing NaN.
fn regression_r2(predictions []f64, y []f64) f64 {
	mut y_mean := 0.0
	for value in y {
		y_mean += value
	}
	y_mean /= f64(y.len)
	mut ss_res := 0.0
	mut ss_tot := 0.0
	for i in 0 .. y.len {
		residual := y[i] - predictions[i]
		ss_res += residual * residual
		delta := y[i] - y_mean
		ss_tot += delta * delta
	}
	if ss_tot == 0.0 {
		return if ss_res == 0.0 { 1.0 } else { 0.0 }
	}
	return 1.0 - ss_res / ss_tot
}
