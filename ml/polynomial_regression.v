module ml

import math
import vsl.errors

// PolynomialRegressionOptions configures a polynomial regression fit.
//
// `degree` is the highest total degree of the monomial expansion and must be
// at least one. `alpha` is the optional L2 penalty on the expanded
// coefficients (the intercept is never penalized): `alpha == 0.0` is ordinary
// least squares, and larger values shrink the fit like Ridge on the expanded
// design matrix.
pub struct PolynomialRegressionOptions {
pub:
	degree int = 2
	alpha  f64
}

// PolynomialRegression fits an ordinary (or L2-regularized) least-squares
// model on the full monomial expansion of the input features up to `degree`.
// For `n` input features the expansion contains every monomial with total
// degree between 1 and `degree`; the intercept is fitted separately. Terms are
// ordered by ascending total degree and, within a degree, by ascending
// lexicographic exponent vector, so `coef_` indices are stable across fits.
pub struct PolynomialRegression {
pub:
	degree int
	alpha  f64
mut:
	exponents [][]int
pub mut:
	coef_          []f64
	intercept_     f64
	n_features_in_ int
	n_terms_       int
	fitted         bool
}

// PolynomialRegression.new validates the options and returns an unfitted
// model. `degree` must be at least one and `alpha` finite and non-negative.
pub fn PolynomialRegression.new(options PolynomialRegressionOptions) !&PolynomialRegression {
	if options.degree < 1 {
		return errors.error('ml.PolynomialRegression: degree must be at least 1', .einval)
	}
	if math.is_nan(options.alpha) || math.is_inf(options.alpha, 0) || options.alpha < 0.0 {
		return errors.error('ml.PolynomialRegression: alpha must be finite and non-negative',
			.einval)
	}
	return &PolynomialRegression{
		degree: options.degree
		alpha:  options.alpha
	}
}

// polynomial_exponents returns every exponent vector with total degree between
// one and `degree` for `n_features` features, in a deterministic order.
fn polynomial_exponents(n_features int, degree int) [][]int {
	mut result := [][]int{}
	for total := 1; total <= degree; total++ {
		mut prefix := []int{len: n_features}
		polynomial_exponents_rec(mut prefix, 0, n_features, total, mut result)
	}
	return result
}

fn polynomial_exponents_rec(mut prefix []int, feature int, n_features int, remaining int, mut result [][]int) {
	if feature == n_features - 1 {
		prefix[feature] = remaining
		result << prefix.clone()
		return
	}
	for exponent := 0; exponent <= remaining; exponent++ {
		prefix[feature] = exponent
		polynomial_exponents_rec(mut prefix, feature + 1, n_features, remaining - exponent,
			mut result)
	}
}

// polynomial_expand evaluates the monomial expansion of one finite feature row.
fn polynomial_expand(row []f64, exponents [][]int, name string) ![]f64 {
	mut terms := []f64{len: exponents.len}
	for t, exponent in exponents {
		mut value := 1.0
		for j, power in exponent {
			for _ in 0 .. power {
				value *= row[j]
			}
		}
		if math.is_nan(value) || math.is_inf(value, 0) {
			return errors.error('${name}: polynomial term ${t} overflowed', .einval)
		}
		terms[t] = value
	}
	return terms
}

// transform returns the monomial expansion of one feature row using the
// exponent layout of the last successful fit. It requires a fitted model.
pub fn (model &PolynomialRegression) transform(x []f64) ![]f64 {
	if !model.fitted {
		return errors.error('ml.PolynomialRegression: model must be trained before transform',
			.efailed)
	}
	if x.len != model.n_features_in_ {
		return errors.error('ml.PolynomialRegression: expected ${model.n_features_in_} features, got ${x.len}',
			.einval)
	}
	for index, value in x {
		if math.is_nan(value) || math.is_inf(value, 0) {
			return errors.error('ml.PolynomialRegression: feature ${index} must be finite',
				.einval)
		}
	}
	return polynomial_expand(x, model.exponents, 'ml.PolynomialRegression')
}

// fit trains the model on finite rectangular samples and targets with unit
// sample weights.
pub fn (mut model PolynomialRegression) fit(x [][]f64, y []f64) ! {
	model.fit_with_sample_weights(x, y, []f64{})!
}

// fit_with_sample_weights trains the model using one finite, non-negative
// weight per sample. An empty slice assigns unit weight. Zero-weight samples
// do not influence the fit, and the weights must have a positive sum.
pub fn (mut model PolynomialRegression) fit_with_sample_weights(x [][]f64, y []f64, sample_weights []f64) ! {
	if math.is_nan(model.alpha) || math.is_inf(model.alpha, 0) || model.alpha < 0.0 {
		return errors.error('ml.PolynomialRegression: alpha must be finite and non-negative',
			.einval)
	}
	if model.degree < 1 {
		return errors.error('ml.PolynomialRegression: degree must be at least 1', .einval)
	}
	n_features := validate_regression_inputs(x, y, sample_weights, 'ml.PolynomialRegression')!
	exponents := polynomial_exponents(n_features, model.degree)
	mut expanded := [][]f64{len: x.len}
	for i, row in x {
		expanded[i] = polynomial_expand(row, exponents, 'ml.PolynomialRegression')!
	}
	coef, intercept := solve_weighted_least_squares(expanded, y, sample_weights, model.alpha,
		'ml.PolynomialRegression')!
	model.exponents = exponents
	model.coef_ = coef
	model.intercept_ = intercept
	model.n_features_in_ = n_features
	model.n_terms_ = exponents.len
	model.fitted = true
}

// predict returns the fitted polynomial value for one feature row.
pub fn (model &PolynomialRegression) predict(x []f64) !f64 {
	terms := model.transform(x)!
	mut prediction := model.intercept_
	for j, term in terms {
		prediction += model.coef_[j] * term
	}
	if math.is_nan(prediction) || math.is_inf(prediction, 0) {
		return errors.error('ml.PolynomialRegression: prediction is not finite', .efailed)
	}
	return prediction
}

// predict_many returns one prediction per row, validating the fitted state
// before the batch so even an empty batch is rejected for an unfitted model.
pub fn (model &PolynomialRegression) predict_many(x [][]f64) ![]f64 {
	if !model.fitted {
		return errors.error('ml.PolynomialRegression: model must be trained before predicting',
			.efailed)
	}
	mut predictions := []f64{len: x.len}
	for i, row in x {
		predictions[i] = model.predict(row)!
	}
	return predictions
}

// score returns the coefficient of determination R^2 of the predictions on
// the given samples and targets. A constant target scores 1.0 only when every
// residual is exactly zero and 0.0 otherwise.
pub fn (model &PolynomialRegression) score(x [][]f64, y []f64) !f64 {
	if y.len != x.len {
		return errors.error('ml.PolynomialRegression: target count must match sample count',
			.einval)
	}
	if x.len == 0 {
		return errors.error('ml.PolynomialRegression: score requires at least one sample',
			.einval)
	}
	predictions := model.predict_many(x)!
	for value in y {
		if math.is_nan(value) || math.is_inf(value, 0) {
			return errors.error('ml.PolynomialRegression: targets must be finite', .einval)
		}
	}
	return regression_r2(predictions, y)
}
