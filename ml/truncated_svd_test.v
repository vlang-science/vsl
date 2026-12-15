module ml

import math

fn assert_svd_close(actual f64, expected f64) {
	assert math.abs(actual - expected) < 1e-9, 'expected ${expected}, got ${actual}'
}

fn truncated_svd_axis_data() [][]f64 {
	return [[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]
}

fn truncated_svd_mixed_data() [][]f64 {
	return [[1.0, 2.0], [2.0, 1.0], [3.0, 3.0], [4.0, 5.0]]
}

fn test_truncated_svd_axis_aligned_reference_values() ! {
	mut model := TruncatedSVD.new(2)!
	model.fit(truncated_svd_axis_data())!
	assert model.n_samples == 3
	assert model.n_features == 2
	assert model.components == [[1.0, 0.0], [0.0, 1.0]]
	assert_svd_close(model.singular_values[0], 2.23606797749979)
	assert_svd_close(model.singular_values[1], 1.0)
	assert_svd_close(model.explained_variance[0], 1.0)
	assert_svd_close(model.explained_variance[1], 0.33333333333333337)
	assert_svd_close(model.explained_variance_ratio[0], 0.75)
	assert_svd_close(model.explained_variance_ratio[1], 0.25)
}

fn test_truncated_svd_reference_values() ! {
	mut model := TruncatedSVD.new(2)!
	model.fit(truncated_svd_mixed_data())!
	expected := [[0.6576042865077321, 0.7533635260394923], [0.7533635260394923, -0.6576042865077321]]
	for c, component in model.components {
		for j, value in component {
			assert_svd_close(value, expected[c][j])
		}
	}
	assert_svd_close(model.singular_values[0], 8.234403740815832)
	assert_svd_close(model.singular_values[1], 1.092975312272982)
	assert_svd_close(model.explained_variance[0], 4.19263439437287)
	assert_svd_close(model.explained_variance[1], 0.3906989389604645)
	assert_svd_close(model.explained_variance_ratio[0], 0.914756595135899)
	assert_svd_close(model.explained_variance_ratio[1], 0.08524340486410134)
}

fn test_truncated_svd_transform_and_inverse_roundtrip() ! {
	data := truncated_svd_mixed_data()
	mut model := TruncatedSVD.new(2)!
	scores := model.fit_transform(data)!
	assert scores.len == 4
	reconstructed := model.inverse_transform(scores)!
	for i, row in data {
		for j, value in row {
			assert_svd_close(reconstructed[i][j], value)
		}
	}
}

fn test_truncated_svd_single_component_projection() ! {
	mut model := TruncatedSVD.new(1)!
	scores := model.fit_transform(truncated_svd_axis_data())!
	assert scores.len == 3
	assert_svd_close(scores[0][0], 1.0)
	assert_svd_close(scores[1][0], 2.0)
	assert_svd_close(scores[2][0], 0.0)
}

fn test_truncated_svd_rank_deficient_data() ! {
	data := [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]]
	mut model := TruncatedSVD.new(3)!
	model.fit(data)!
	assert_svd_close(model.singular_values[0], 14.0)
	mut ratio_sum := 0.0
	for value in model.explained_variance {
		assert !math.is_nan(value) && !math.is_inf(value, 0)
		assert value >= 0.0
	}
	for ratio in model.explained_variance_ratio {
		assert !math.is_nan(ratio) && !math.is_inf(ratio, 0)
		ratio_sum += ratio
	}
	assert math.abs(ratio_sum - 1.0) < 1e-9
}

fn test_truncated_svd_constant_data() ! {
	mut model := TruncatedSVD.new(2)!
	model.fit([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]])!
	assert_svd_close(model.singular_values[0], 4.898979485566356)
	assert_svd_close(model.singular_values[1], 0.0)
	for value in model.explained_variance {
		assert value == 0.0
	}
	for ratio in model.explained_variance_ratio {
		assert ratio == 0.0
	}
}

fn test_truncated_svd_zero_data() ! {
	mut model := TruncatedSVD.new(2)!
	model.fit([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])!
	assert model.components == [[1.0, 0.0], [0.0, 1.0]]
	for value in model.singular_values {
		assert value == 0.0
	}
	for ratio in model.explained_variance_ratio {
		assert ratio == 0.0
	}
}

fn test_truncated_svd_is_reproducible() ! {
	data := truncated_svd_mixed_data()
	mut first := TruncatedSVD.new(2)!
	mut second := TruncatedSVD.new(2)!
	first.fit(data)!
	second.fit(data)!
	assert first.components == second.components
	assert first.singular_values == second.singular_values
	assert first.explained_variance == second.explained_variance
}

fn test_truncated_svd_rejects_non_positive_components() {
	if _ := TruncatedSVD.new(0) {
		assert false, 'zero components should be rejected'
	}
}

fn test_truncated_svd_rejects_more_components_than_features() {
	mut model := TruncatedSVD.new(3)!
	model.fit(truncated_svd_axis_data()) or {
		assert err.msg().contains('exceeds the number of features')
		return
	}
	assert false, 'more components than features should be rejected'
}

fn test_truncated_svd_rejects_single_sample() {
	mut model := TruncatedSVD.new(1)!
	model.fit([[1.0, 2.0]]) or {
		assert err.msg().contains('at least two samples')
		return
	}
	assert false, 'a single sample should be rejected'
}

fn test_truncated_svd_rejects_empty_samples() {
	mut model := TruncatedSVD.new(1)!
	model.fit([][]f64{}) or {
		assert err.msg().contains('at least two samples')
		return
	}
	assert false, 'empty samples should be rejected'
}

fn test_truncated_svd_rejects_ragged_rows() {
	mut model := TruncatedSVD.new(1)!
	model.fit([[1.0, 2.0], [3.0]]) or {
		assert err.msg().contains('same number of features')
		return
	}
	assert false, 'ragged rows should be rejected'
}

fn test_truncated_svd_rejects_nan() {
	mut model := TruncatedSVD.new(1)!
	model.fit([[1.0, math.nan()], [2.0, 3.0]]) or {
		assert err.msg().contains('finite')
		return
	}
	assert false, 'NaN values should be rejected'
}

fn test_truncated_svd_rejects_inf() {
	mut model := TruncatedSVD.new(1)!
	model.fit([[math.inf(1)], [2.0]]) or {
		assert err.msg().contains('finite')
		return
	}
	assert false, 'infinite values should be rejected'
}

fn test_truncated_svd_transform_rejects_unfitted() {
	model := TruncatedSVD.new(1)!
	model.transform([[1.0, 2.0]]) or {
		assert err.msg().contains('not fitted')
		return
	}
	assert false, 'an unfitted transform should be rejected'
}

fn test_truncated_svd_transform_rejects_wrong_feature_count() ! {
	mut model := TruncatedSVD.new(1)!
	model.fit(truncated_svd_axis_data())!
	model.transform([[1.0]]) or {
		assert err.msg().contains('feature count')
		return
	}
	assert false, 'a mismatched feature count should be rejected'
}

fn test_truncated_svd_inverse_transform_rejects_wrong_score_count() ! {
	mut model := TruncatedSVD.new(2)!
	model.fit(truncated_svd_axis_data())!
	model.inverse_transform([[1.0]]) or {
		assert err.msg().contains('score count')
		return
	}
	assert false, 'a mismatched score count should be rejected'
}

fn test_truncated_svd_inverse_transform_rejects_nan_score() ! {
	mut model := TruncatedSVD.new(1)!
	model.fit(truncated_svd_axis_data())!
	model.inverse_transform([[math.nan()]]) or {
		assert err.msg().contains('finite')
		return
	}
	assert false, 'NaN scores should be rejected'
}
