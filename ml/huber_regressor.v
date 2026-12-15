module ml

import math
import vsl.errors

// HuberRegressorOptions configures a Huber robust regression fit.
//
// `epsilon` is the residual threshold (in target units) at which the loss
// switches from squared error to absolute error: residuals with
// `|r| <= epsilon` keep weight one, larger residuals are down-weighted by
// `epsilon / |r|`. `alpha` is an optional L2 penalty on the coefficients (the
// intercept is never penalized). `max_iter` bounds the iteratively reweighted
// least-squares (IRLS) loop, and `tol` is the convergence threshold on the
// largest absolute parameter change between iterations.
pub struct HuberRegressorOptions {
pub:
	epsilon  f64 = 1.35
	alpha    f64
	max_iter int = 100
	tol      f64 = 1e-8
}

// HuberRegressor fits a robust linear model by iteratively reweighted least
// squares on the Huber loss. Each iteration solves the weighted least-squares
// problem `0.5 * sum_i w_i (y_i - intercept - x_i^T coef)^2
// + 0.5 * alpha * ||coef||^2` through a thin SVD, so singular, collinear and
// underdetermined designs produce the minimum-norm solution instead of
// failing. `converged` reports whether the parameter change fell below `tol`
// before `max_iter` iterations; `n_iter_` is the number of iterations run.
pub struct HuberRegressor {
pub:
	epsilon  f64
	alpha    f64
	max_iter int
	tol      f64
pub mut:
	coef_          []f64
	intercept_     f64
	n_features_in_ int
	n_iter_        int
	converged      bool
	fitted         bool
}

// HuberRegressor.new validates the options and returns an unfitted model.
// `epsilon` and `tol` must be finite and positive, `alpha` finite and
// non-negative, and `max_iter` at least one.
pub fn HuberRegressor.new(options HuberRegressorOptions) !&HuberRegressor {
	if math.is_nan(options.epsilon) || math.is_inf(options.epsilon, 0) || options.epsilon <= 0.0 {
		return errors.error('ml.HuberRegressor: epsilon must be finite and positive', .einval)
	}
	if math.is_nan(options.alpha) || math.is_inf(options.alpha, 0) || options.alpha < 0.0 {
		return errors.error('ml.HuberRegressor: alpha must be finite and non-negative', .einval)
	}
	if options.max_iter < 1 {
		return errors.error('ml.HuberRegressor: max_iter must be at least 1', .einval)
	}
	if math.is_nan(options.tol) || math.is_inf(options.tol, 0) || options.tol <= 0.0 {
		return errors.error('ml.HuberRegressor: tol must be finite and positive', .einval)
	}
	return &HuberRegressor{
		epsilon:  options.epsilon
		alpha:    options.alpha
		max_iter: options.max_iter
		tol:      options.tol
	}
}

fn huber_residual(coef []f64, intercept f64, row []f64, target f64, name string) !f64 {
	mut prediction := intercept
	for j, value in row {
		prediction += coef[j] * value
	}
	residual := target - prediction
	if math.is_nan(residual) || math.is_inf(residual, 0) {
		return errors.error('${name}: residual is not finite', .efailed)
	}
	return residual
}

// fit trains the model on finite rectangular samples and targets with unit
// sample weights.
pub fn (mut model HuberRegressor) fit(x [][]f64, y []f64) ! {
	model.fit_with_sample_weights(x, y, []f64{})!
}

// fit_with_sample_weights trains the model using one finite, non-negative
// base weight per sample. An empty slice assigns unit weight. Base weights
// multiply the Huber IRLS weights, so zero-weight samples never influence the
// fit, and the base weights must have a positive sum.
pub fn (mut model HuberRegressor) fit_with_sample_weights(x [][]f64, y []f64, sample_weights []f64) ! {
	name := 'ml.HuberRegressor'
	if math.is_nan(model.epsilon) || math.is_inf(model.epsilon, 0) || model.epsilon <= 0.0 {
		return errors.error('${name}: epsilon must be finite and positive', .einval)
	}
	if math.is_nan(model.alpha) || math.is_inf(model.alpha, 0) || model.alpha < 0.0 {
		return errors.error('${name}: alpha must be finite and non-negative', .einval)
	}
	if model.max_iter < 1 {
		return errors.error('${name}: max_iter must be at least 1', .einval)
	}
	if math.is_nan(model.tol) || math.is_inf(model.tol, 0) || model.tol <= 0.0 {
		return errors.error('${name}: tol must be finite and positive', .einval)
	}
	n_features := validate_regression_inputs(x, y, sample_weights, name)!
	m := x.len

	initial_theta, initial_intercept := solve_weighted_least_squares(x, y, sample_weights,
		model.alpha, name)!
	mut theta := initial_theta.clone()
	mut intercept := initial_intercept
	mut converged := false
	mut iterations := 0
	for iteration in 0 .. model.max_iter {
		iterations = iteration + 1
		mut effective_weights := []f64{len: m}
		for i in 0 .. m {
			residual := huber_residual(theta, intercept, x[i], y[i], name)!
			base_weight := if sample_weights.len == 0 { 1.0 } else { sample_weights[i] }
			abs_residual := math.abs(residual)
			huber_weight := if abs_residual <= model.epsilon {
				1.0
			} else {
				model.epsilon / abs_residual
			}
			effective_weights[i] = base_weight * huber_weight
		}
		next_theta, next_intercept := solve_weighted_least_squares(x, y, effective_weights,
			model.alpha, name)!
		mut max_change := math.abs(next_intercept - intercept)
		for j in 0 .. n_features {
			change := math.abs(next_theta[j] - theta[j])
			if change > max_change {
				max_change = change
			}
		}
		theta = next_theta.clone()
		intercept = next_intercept
		if max_change <= model.tol {
			converged = true
			break
		}
	}

	model.coef_ = theta
	model.intercept_ = intercept
	model.n_features_in_ = n_features
	model.n_iter_ = iterations
	model.converged = converged
	model.fitted = true
}

// predict returns the fitted linear value for one feature row.
pub fn (model &HuberRegressor) predict(x []f64) !f64 {
	if !model.fitted {
		return errors.error('ml.HuberRegressor: model must be trained before predicting',
			.efailed)
	}
	if x.len != model.n_features_in_ {
		return errors.error('ml.HuberRegressor: expected ${model.n_features_in_} features, got ${x.len}',
			.einval)
	}
	mut prediction := model.intercept_
	for j, value in x {
		if math.is_nan(value) || math.is_inf(value, 0) {
			return errors.error('ml.HuberRegressor: feature ${j} must be finite', .einval)
		}
		prediction += model.coef_[j] * value
	}
	if math.is_nan(prediction) || math.is_inf(prediction, 0) {
		return errors.error('ml.HuberRegressor: prediction is not finite', .efailed)
	}
	return prediction
}

// predict_many returns one prediction per row, validating the fitted state
// before the batch so even an empty batch is rejected for an unfitted model.
pub fn (model &HuberRegressor) predict_many(x [][]f64) ![]f64 {
	if !model.fitted {
		return errors.error('ml.HuberRegressor: model must be trained before predicting',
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
pub fn (model &HuberRegressor) score(x [][]f64, y []f64) !f64 {
	if y.len != x.len {
		return errors.error('ml.HuberRegressor: target count must match sample count', .einval)
	}
	if x.len == 0 {
		return errors.error('ml.HuberRegressor: score requires at least one sample', .einval)
	}
	predictions := model.predict_many(x)!
	for value in y {
		if math.is_nan(value) || math.is_inf(value, 0) {
			return errors.error('ml.HuberRegressor: targets must be finite', .einval)
		}
	}
	return regression_r2(predictions, y)
}
