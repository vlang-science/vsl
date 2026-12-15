module ml

import math
import vsl.la

// TruncatedSVD reduces dimensionality by projecting samples onto the top right
// singular vectors of the data matrix. Unlike PCA it does not center the data,
// so it is suitable for non-negative features and sparse-style inputs.
pub struct TruncatedSVD {
pub:
	// n_components is the number of singular vectors to retain.
	n_components int
pub mut:
	// components holds the top right singular vectors, one row per component.
	components [][]f64
	// singular_values holds the singular value of every retained component.
	singular_values []f64
	// explained_variance holds the sample variance of each projected column.
	explained_variance []f64
	// explained_variance_ratio divides explained_variance by the total sample
	// variance of the input features.
	explained_variance_ratio []f64
	// n_samples and n_features record the fitted data shape.
	n_samples  int
	n_features int
}

fn truncated_svd_check_data(data [][]f64) !int {
	if data.len < 2 {
		return error('ml.TruncatedSVD: at least two samples are required')
	}
	features := data[0].len
	if features == 0 {
		return error('ml.TruncatedSVD: samples must have at least one feature')
	}
	for row in data {
		if row.len != features {
			return error('ml.TruncatedSVD: all samples must have the same number of features')
		}
		for value in row {
			if math.is_nan(value) || math.is_inf(value, 0) {
				return error('ml.TruncatedSVD: samples must contain only finite values')
			}
		}
	}
	return features
}

fn truncated_svd_check_projection_data(data [][]f64) !int {
	if data.len == 0 {
		return error('ml.TruncatedSVD: samples must not be empty')
	}
	features := data[0].len
	if features == 0 {
		return error('ml.TruncatedSVD: samples must have at least one feature')
	}
	for row in data {
		if row.len != features {
			return error('ml.TruncatedSVD: all samples must have the same number of features')
		}
		for value in row {
			if math.is_nan(value) || math.is_inf(value, 0) {
				return error('ml.TruncatedSVD: samples must contain only finite values')
			}
		}
	}
	return features
}

// TruncatedSVD.new returns an unfitted estimator for the requested number of
// components.
pub fn TruncatedSVD.new(n_components int) !&TruncatedSVD {
	if n_components < 1 {
		return error('ml.TruncatedSVD: n_components must be positive')
	}
	return &TruncatedSVD{
		n_components: n_components
	}
}

// fit computes the top right singular vectors, singular values, and explained
// variances of data. It requires at least two finite, equal-width samples and
// 1 <= n_components <= n_features. Zero-variance and rank-deficient data yield
// zero singular values rather than NaN. For inputs whose squared magnitude is
// not representable, singular values and explained variances are reported in
// uniformly scaled units; the ratios are unaffected.
pub fn (mut model TruncatedSVD) fit(data [][]f64) ! {
	features := truncated_svd_check_data(data) or {
		return err
	}
	if model.n_components > features {
		return error('ml.TruncatedSVD: n_components exceeds the number of features')
	}
	n_samples := data.len

	// Scale into a contiguous buffer so finite inputs near the f64 limit cannot
	// overflow the Gram accumulation.
	mut data_scale := 0.0
	for row in data {
		for value in row {
			magnitude := math.abs(value)
			if magnitude > data_scale {
				data_scale = magnitude
			}
		}
	}
	mut scaled := []f64{len: n_samples * features}
	mut scaled_mean := []f64{len: features}
	if data_scale > 0.0 {
		for r, row in data {
			dst := unsafe { scaled[r * features..(r + 1) * features] }
			for j in 0 .. features {
				unsafe {
					q := row[j] / data_scale
					dst[j] = q
					scaled_mean[j] += q
				}
			}
		}
		for j in 0 .. features {
			scaled_mean[j] /= f64(n_samples)
		}
	}

	// Upper triangle of X^T X, accumulated row by row.
	mut gram := []f64{len: features * features}
	for r in 0 .. n_samples {
		row := unsafe { scaled[r * features..(r + 1) * features] }
		for i in 0 .. features {
			unsafe {
				left := row[i]
				grow := gram[i * features..(i + 1) * features]
				for j in i .. features {
					grow[j] += left * row[j]
				}
			}
		}
	}
	mut gram_matrix := la.Matrix.new[f64](features, features)
	for i in 0 .. features {
		for j in i .. features {
			value := gram[i * features + j]
			gram_matrix.set(i, j, value)
			gram_matrix.set(j, i, value)
		}
	}

	// Jacobi uses an absolute tolerance, so normalize before solving and
	// rescale the eigenvalues afterwards.
	mut gram_scale := 0.0
	for i in 0 .. features {
		for j in 0 .. features {
			magnitude := math.abs(gram_matrix.get(i, j))
			if magnitude > gram_scale {
				gram_scale = magnitude
			}
		}
	}
	if gram_scale > 0.0 {
		for i in 0 .. features {
			for j in 0 .. features {
				gram_matrix.set(i, j, gram_matrix.get(i, j) / gram_scale)
			}
		}
	}

	mut eigenvectors := la.Matrix.new[f64](features, features)
	mut eigenvalues := []f64{len: features}
	if gram_scale == 0.0 {
		// The zero matrix has an arbitrary orthonormal eigenbasis; the identity
		// keeps the result deterministic and every reported value zero.
		for i in 0 .. features {
			eigenvectors.set(i, i, 1.0)
		}
	} else {
		la.jacobi(mut eigenvectors, mut eigenvalues, mut gram_matrix) or {
			return err
		}
	}

	// Keep the eigenvalues in the scaled domain: the Jacobi eigenvalues are of
	// the normalized Gram matrix, so multiplying by gram_scale recovers the
	// spectrum of the scaled data. Output statistics are converted back below.
	scaled_square := data_scale * data_scale
	rescale := data_scale > 0.0 && scaled_square != 0.0 && !math.is_nan(scaled_square)
		&& !math.is_inf(scaled_square, 0)
	for i in 0 .. features {
		eigenvalues[i] *= gram_scale
		if math.is_nan(eigenvalues[i]) || math.is_inf(eigenvalues[i], 0) {
			return error('ml.TruncatedSVD: eigenvalue is not finite')
		}
		if eigenvalues[i] < 0.0 {
			// Round-off can make a structurally zero eigenvalue slightly
			// negative; clamping keeps singular values and variances real.
			eigenvalues[i] = 0.0
		}
	}

	mut pairs := []EigenPair{len: features}
	for i in 0 .. features {
		pairs[i] = EigenPair{eigenvalues[i], i}
	}
	pairs.sort_with_compare(compare_eigen_pairs)

	mut total_eigenvalue := 0.0
	for pair in pairs {
		total_eigenvalue += pair.value
	}
	mut mean_squared := 0.0
	for value in scaled_mean {
		mean_squared += value * value
	}
	// The ddof=1 total variance is trace(cov(X)); subtracting the mean term
	// keeps it exact because trace(X^T X) is the sum of all eigenvalues.
	mut total_variance := (total_eigenvalue - f64(n_samples) * mean_squared) / f64(n_samples - 1)
	if total_variance < 0.0 {
		total_variance = 0.0
	}

	mut components := [][]f64{len: model.n_components, init: []f64{len: features}}
	mut singular_values := []f64{len: model.n_components}
	mut explained_variance := []f64{len: model.n_components}
	mut explained_variance_ratio := []f64{len: model.n_components}
	for c in 0 .. model.n_components {
		pair := pairs[c]
		for j in 0 .. features {
			components[c][j] = eigenvectors.get(j, pair.index)
		}
		// Canonicalize the sign from the largest-magnitude component so
		// repeated fits are identical.
		mut pivot := 0
		for j in 1 .. features {
			if math.abs(components[c][j]) > math.abs(components[c][pivot]) {
				pivot = j
			}
		}
		if math.abs(components[c][pivot]) > 1e-12 && components[c][pivot] < 0.0 {
			for k in 0 .. features {
				components[c][k] = -components[c][k]
			}
		}
		mut mean_projection := 0.0
		for j in 0 .. features {
			mean_projection += scaled_mean[j] * components[c][j]
		}
		mut variance := (pair.value - f64(n_samples) * mean_projection * mean_projection) / f64(n_samples - 1)
		// Round-off can leave a structurally zero variance slightly positive;
		// anything at the relative round-off level is reported as exactly zero.
		if variance < 0.0 || variance <= 1e-12 * pair.value {
			variance = 0.0
		}
		// The ratio is scale invariant, so it uses the scaled-domain variance
		// before the output conversion.
		ratio := if total_variance > 0.0 { variance / total_variance } else { 0.0 }
		mut singular := math.sqrt(pair.value)
		if rescale {
			singular *= data_scale
			variance *= scaled_square
		}
		if math.is_nan(singular) || math.is_inf(singular, 0) || math.is_nan(variance)
			|| math.is_inf(variance, 0) {
			return error('ml.TruncatedSVD: fitted statistics are not finite')
		}
		singular_values[c] = singular
		explained_variance[c] = variance
		explained_variance_ratio[c] = ratio
	}

	model.components = components
	model.singular_values = singular_values
	model.explained_variance = explained_variance
	model.explained_variance_ratio = explained_variance_ratio
	model.n_samples = n_samples
	model.n_features = features
}

fn truncated_svd_check_fitted(model &TruncatedSVD) ! {
	if model.components.len == 0 || model.components[0].len == 0 {
		return error('ml.TruncatedSVD: estimator is not fitted')
	}
}

// transform projects samples onto the retained singular vectors.
pub fn (model &TruncatedSVD) transform(data [][]f64) ![][]f64 {
	truncated_svd_check_fitted(model) or {
		return err
	}
	features := truncated_svd_check_projection_data(data) or {
		return err
	}
	if features != model.n_features {
		return error('ml.TruncatedSVD: sample feature count does not match the fitted model')
	}
	mut projected := [][]f64{len: data.len, init: []f64{len: model.n_components}}
	for i, row in data {
		for c, component in model.components {
			mut total := 0.0
			for j, value in row {
				total += value * component[j]
			}
			projected[i][c] = total
		}
	}
	return projected
}

// inverse_transform maps component scores back to feature space. When all
// components are retained this recovers the original data exactly.
pub fn (model &TruncatedSVD) inverse_transform(projected [][]f64) ![][]f64 {
	truncated_svd_check_fitted(model) or {
		return err
	}
	if projected.len == 0 {
		return error('ml.TruncatedSVD: projected samples must not be empty')
	}
	mut reconstructed := [][]f64{len: projected.len, init: []f64{len: model.n_features}}
	for i, scores in projected {
		if scores.len != model.n_components {
			return error('ml.TruncatedSVD: projected score count does not match the fitted model')
		}
		for score in scores {
			if math.is_nan(score) || math.is_inf(score, 0) {
				return error('ml.TruncatedSVD: component scores must be finite')
			}
		}
		for j in 0 .. model.n_features {
			mut total := 0.0
			for c, component in model.components {
				total += scores[c] * component[j]
			}
			reconstructed[i][j] = total
		}
	}
	return reconstructed
}

// fit_transform fits the model and returns the projected training samples.
pub fn (mut model TruncatedSVD) fit_transform(data [][]f64) ![][]f64 {
	model.fit(data) or {
		return err
	}
	return model.transform(data)
}
