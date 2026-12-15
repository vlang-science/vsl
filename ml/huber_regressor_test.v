module ml

import math

fn test_huber_regressor_large_epsilon_equals_ols() ! {
	mut model := HuberRegressor.new(HuberRegressorOptions{
		epsilon: 1e6
	})!
	// Perfect line y = 1 + 2x.
	model.fit([[1.0], [2.0], [3.0], [4.0]], [3.0, 5.0, 7.0, 9.0])!
	assert math.abs(model.intercept_ - 1.0) < 1e-10
	assert math.abs(model.coef_[0] - 2.0) < 1e-10
	assert model.converged
}

fn test_huber_regressor_downweights_outlier() ! {
	mut model := HuberRegressor.new(HuberRegressorOptions{
		epsilon: 1.35
	})!
	x := [[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]]
	y := [0.1, 0.9, 2.2, 2.8, 4.1, 10.0]
	model.fit(x, y)!
	// Reference: dense grid minimization of the Huber objective
	// sum_i rho_1.35(y_i - b - w*x_i), refined around the grid minimum.
	assert math.abs(model.intercept_ - -0.50005) < 1e-2
	assert math.abs(model.coef_[0] - 1.3950166666666668) < 1e-2
}

fn test_huber_regressor_large_epsilon_matches_ridge() ! {
	mut model := HuberRegressor.new(HuberRegressorOptions{
		epsilon: 1e6
		alpha:   0.5
	})!
	model.fit([[1.0], [2.0], [3.0], [4.0]], [3.0, 5.0, 7.0, 9.0])!
	// Reference: centered normal equations (Xc^T Xc + 0.5 I) c = Xc^T yc.
	assert math.abs(model.intercept_ - 1.454545454545455) < 1e-10
	assert math.abs(model.coef_[0] - 1.8181818181818181) < 1e-10
}

fn test_huber_regressor_constant_target() ! {
	mut model := HuberRegressor.new(HuberRegressorOptions{})!
	model.fit([[1.0], [2.0], [3.0]], [4.0, 4.0, 4.0])!
	assert math.abs(model.intercept_ - 4.0) < 1e-12
	assert math.abs(model.coef_[0]) < 1e-12
	assert math.abs(model.predict([9.0])! - 4.0) < 1e-12
}

fn test_huber_regressor_collinear_design_stays_finite() ! {
	mut model := HuberRegressor.new(HuberRegressorOptions{
		epsilon: 1e6
	})!
	x := [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]]
	y := [2.0, 4.0, 6.0, 8.0]
	model.fit(x, y)!
	for value in model.coef_ {
		assert !math.is_nan(value) && !math.is_inf(value, 0)
	}
	for i, row in x {
		assert math.abs(model.predict(row)! - y[i]) < 1e-10
	}
}

fn test_huber_regressor_sample_weights_match_duplicated_rows() ! {
	mut weighted := HuberRegressor.new(HuberRegressorOptions{})!
	mut duplicated := HuberRegressor.new(HuberRegressorOptions{})!
	weighted.fit_with_sample_weights([[0.0], [1.0], [2.0]], [0.0, 2.0, 4.0], [1.0, 2.0, 1.0])!
	duplicated.fit([[0.0], [1.0], [1.0], [2.0]], [0.0, 2.0, 2.0, 4.0])!
	assert math.abs(weighted.intercept_ - duplicated.intercept_) < 1e-8
	assert math.abs(weighted.coef_[0] - duplicated.coef_[0]) < 1e-8
}

fn test_huber_regressor_max_iter_reports_not_converged() ! {
	mut model := HuberRegressor.new(HuberRegressorOptions{
		epsilon:  1.35
		max_iter: 1
		tol:      1e-12
	})!
	model.fit([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], [0.1, 0.9, 2.2, 2.8, 4.1, 10.0])!
	assert model.n_iter_ == 1
	assert !model.converged
	assert model.fitted
}

fn test_huber_regressor_failed_refit_preserves_state() ! {
	mut model := HuberRegressor.new(HuberRegressorOptions{})!
	model.fit([[0.0], [1.0], [2.0]], [1.0, 3.0, 5.0])!
	previous_coef := model.coef_.clone()
	previous_intercept := model.intercept_
	if _ := model.fit_with_sample_weights([[0.0], [1.0], [2.0]], [1.0, 3.0, 5.0], [
		-1.0,
		1.0,
		1.0,
	]) {
		assert false, 'expected negative sample weight to be rejected'
	}
	assert model.fitted
	assert model.coef_ == previous_coef
	assert model.intercept_ == previous_intercept
}

fn test_huber_regressor_score() ! {
	mut model := HuberRegressor.new(HuberRegressorOptions{
		epsilon: 1e6
	})!
	x := [[0.0], [1.0], [2.0]]
	y := [1.0, 3.0, 5.0]
	model.fit(x, y)!
	assert math.abs(model.score(x, y)! - 1.0) < 1e-12
	if _ := model.score(x, [1.0, 3.0]) {
		assert false, 'expected target count mismatch to be rejected'
	}
	if _ := model.score([][]f64{}, []) {
		assert false, 'expected empty score batch to be rejected'
	}
}

fn test_huber_regressor_rejects_invalid_options() {
	if _ := HuberRegressor.new(HuberRegressorOptions{ epsilon: 0.0 }) {
		assert false, 'expected zero epsilon to be rejected'
	}
	if _ := HuberRegressor.new(HuberRegressorOptions{ epsilon: math.nan() }) {
		assert false, 'expected NaN epsilon to be rejected'
	}
	if _ := HuberRegressor.new(HuberRegressorOptions{ alpha: -1.0 }) {
		assert false, 'expected negative alpha to be rejected'
	}
	if _ := HuberRegressor.new(HuberRegressorOptions{ max_iter: 0 }) {
		assert false, 'expected zero max_iter to be rejected'
	}
	if _ := HuberRegressor.new(HuberRegressorOptions{ tol: 0.0 }) {
		assert false, 'expected zero tol to be rejected'
	}
}

fn test_huber_regressor_rejects_invalid_training_data() ! {
	mut model := HuberRegressor.new(HuberRegressorOptions{})!
	if _ := model.fit([][]f64{}, []) {
		assert false, 'expected empty data to be rejected'
	}
	if _ := model.fit([[1.0], [2.0, 3.0]], [1.0, 2.0]) {
		assert false, 'expected ragged rows to be rejected'
	}
	if _ := model.fit([[1.0], [2.0]], [1.0]) {
		assert false, 'expected target mismatch to be rejected'
	}
	if _ := model.fit([[1.0], [math.nan()]], [1.0, 2.0]) {
		assert false, 'expected NaN feature to be rejected'
	}
	if _ := model.fit([[1.0], [2.0]], [1.0, math.inf(1)]) {
		assert false, 'expected infinite target to be rejected'
	}
	if _ := model.fit_with_sample_weights([[1.0], [2.0]], [1.0, 2.0], [-1.0, 1.0]) {
		assert false, 'expected negative sample weight to be rejected'
	}
	if _ := model.fit_with_sample_weights([[1.0], [2.0]], [1.0, 2.0], [0.0, 0.0]) {
		assert false, 'expected zero-weight sum to be rejected'
	}
}

fn test_huber_regressor_rejects_invalid_predictions() ! {
	mut model := HuberRegressor.new(HuberRegressorOptions{})!
	if _ := model.predict([1.0]) {
		assert false, 'expected unfitted prediction to be rejected'
	}
	model.fit([[1.0], [2.0], [3.0]], [1.0, 2.0, 3.0])!
	if _ := model.predict([1.0, 2.0]) {
		assert false, 'expected dimension mismatch to be rejected'
	}
	if _ := model.predict([math.nan()]) {
		assert false, 'expected NaN feature to be rejected'
	}
}
