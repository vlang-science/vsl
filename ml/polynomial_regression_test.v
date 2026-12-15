module ml

import math

fn test_polynomial_regression_exact_quadratic() ! {
	mut model := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 2
	})!
	x := [[-2.0], [0.0], [1.0], [3.0], [4.0]]
	y := [10.0, 2.0, -0.5, -2.5, -2.0] // y = 2 - 3x + 0.5x^2
	model.fit(x, y)!
	assert model.n_features_in_ == 1
	assert model.n_terms_ == 2
	assert math.abs(model.intercept_ - 2.0) < 1e-12
	assert math.abs(model.coef_[0] - -3.0) < 1e-12
	assert math.abs(model.coef_[1] - 0.5) < 1e-12
	assert math.abs(model.predict([5.0])! - (2.0 - 15.0 + 12.5)) < 1e-12
}

fn test_polynomial_regression_multivariate_exact() ! {
	mut model := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 2
	})!
	x := [[1.0, 2.0], [0.0, 1.0], [2.0, 0.0], [-1.0, -1.0], [3.0, 1.0], [1.5, -2.0]]
	// y = 1 + 2*x0 - x1 + 0.5*x0*x1 + 3*x1^2
	y := [14.0, 3.0, 5.0, 3.5, 10.5, 16.5]
	model.fit(x, y)!
	assert model.n_terms_ == 5
	assert math.abs(model.intercept_ - 1.0) < 1e-12
	// Term order is lexicographic by exponent vector: x1, x0, x1^2, x0*x1, x0^2.
	expected := [-1.0, 2.0, 3.0, 0.5, 0.0]
	for j in 0 .. expected.len {
		assert math.abs(model.coef_[j] - expected[j]) < 1e-12, 'coef ${j}: ${model.coef_[j]} != ${expected[j]}'
	}
	for i, row in x {
		assert math.abs(model.predict(row)! - y[i]) < 1e-12
	}
}

fn test_polynomial_regression_matches_numpy_ols() ! {
	mut model := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 3
	})!
	x := [[0.5], [1.0], [1.5], [2.0], [2.5], [3.0]]
	y := [1.2, 2.1, 2.8, 4.1, 4.9, 6.2]
	model.fit(x, y)!
	// Reference: numpy.linalg.lstsq on [1, x, x^2, x^3].
	expected_intercept := 0.43333333333334173
	expected_coef := [1.5002645502645398, 0.09365079365079802, 0.01481481481481463]
	assert math.abs(model.intercept_ - expected_intercept) < 1e-10
	for j in 0 .. expected_coef.len {
		assert math.abs(model.coef_[j] - expected_coef[j]) < 1e-10
	}
}

fn test_polynomial_regression_matches_numpy_ridge() ! {
	mut model := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 3
		alpha:  0.7
	})!
	x := [[0.5], [1.0], [1.5], [2.0], [2.5], [3.0]]
	y := [1.2, 2.1, 2.8, 4.1, 4.9, 6.2]
	model.fit(x, y)!
	// Reference: centered normal equations (Xc^T Xc + 0.7 I) c = Xc^T yc.
	expected_intercept := 1.170739691359723
	expected_coef := [0.3579299656789795, 0.5242988286375385, -0.025587322254723294]
	assert math.abs(model.intercept_ - expected_intercept) < 1e-10
	for j in 0 .. expected_coef.len {
		assert math.abs(model.coef_[j] - expected_coef[j]) < 1e-10
	}
}

fn test_polynomial_regression_alpha_zero_equals_ols() ! {
	x := [[-1.0], [0.0], [1.0], [2.0], [3.0]]
	y := [2.0, 1.0, 4.0, 7.0, 12.0]
	mut ols := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 2
	})!
	mut regularized := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 2
		alpha:  0.0
	})!
	ols.fit(x, y)!
	regularized.fit(x, y)!
	assert ols.coef_ == regularized.coef_
	assert ols.intercept_ == regularized.intercept_
}

fn test_polynomial_regression_constant_target() ! {
	mut model := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 2
	})!
	model.fit([[1.0], [2.0], [3.0]], [5.0, 5.0, 5.0])!
	assert math.abs(model.intercept_ - 5.0) < 1e-12
	for value in model.coef_ {
		assert math.abs(value) < 1e-12
	}
	assert math.abs(model.predict([7.0])! - 5.0) < 1e-12
}

fn test_polynomial_regression_underdetermined_interpolates() ! {
	mut model := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 3
	})!
	x := [[1.0], [2.0]]
	y := [1.0, 8.0]
	model.fit(x, y)!
	for i, row in x {
		assert math.abs(model.predict(row)! - y[i]) < 1e-10
	}
}

fn test_polynomial_regression_sample_weights_match_duplicated_rows() ! {
	mut weighted := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 2
	})!
	mut duplicated := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 2
	})!
	weighted.fit_with_sample_weights([[0.0], [1.0], [2.0]], [1.0, 3.0, 10.0], [1.0, 2.0, 0.0])!
	duplicated.fit([[0.0], [1.0], [1.0]], [1.0, 3.0, 3.0])!
	assert math.abs(weighted.intercept_ - duplicated.intercept_) < 1e-12
	for j in 0 .. weighted.coef_.len {
		assert math.abs(weighted.coef_[j] - duplicated.coef_[j]) < 1e-12
	}
}

fn test_polynomial_regression_score() ! {
	mut model := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 2
	})!
	x := [[0.0], [1.0], [2.0]]
	y := [1.0, 4.0, 9.0]
	model.fit(x, y)!
	assert math.abs(model.score(x, y)! - 1.0) < 1e-12
	mut constant := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 1
	})!
	constant.fit([[1.0], [2.0]], [3.0, 3.0])!
	assert constant.score([[1.0], [2.0]], [3.0, 3.0])! == 1.0
	assert constant.score([[1.0], [2.0]], [4.0, 4.0])! == 0.0
	assert math.abs(constant.score([[1.0], [2.0]], [3.0, 4.0])! - -1.0) < 1e-12
}

fn test_polynomial_regression_rejects_invalid_options() {
	if _ := PolynomialRegression.new(PolynomialRegressionOptions{ degree: 0 }) {
		assert false, 'expected degree 0 to be rejected'
	}
	if _ := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 1
		alpha:  -0.1
	}) {
		assert false, 'expected negative alpha to be rejected'
	}
	if _ := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 1
		alpha:  math.nan()
	}) {
		assert false, 'expected NaN alpha to be rejected'
	}
}

fn test_polynomial_regression_rejects_invalid_training_data() ! {
	mut model := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 2
	})!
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

fn test_polynomial_regression_rejects_invalid_predictions() ! {
	mut model := PolynomialRegression.new(PolynomialRegressionOptions{
		degree: 2
	})!
	if _ := model.predict([1.0]) {
		assert false, 'expected unfitted prediction to be rejected'
	}
	model.fit([[1.0], [2.0], [3.0]], [1.0, 4.0, 9.0])!
	if _ := model.predict([1.0, 2.0]) {
		assert false, 'expected dimension mismatch to be rejected'
	}
	if _ := model.predict([math.nan()]) {
		assert false, 'expected NaN feature to be rejected'
	}
	if _ := model.score([][]f64{}, []) {
		assert false, 'expected empty score batch to be rejected'
	}
}
