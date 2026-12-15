module preprocessing

import math

fn assert_columns_close(got [][]f64, expected [][]f64) {
	assert got.len == expected.len
	for row_index, row in got {
		assert row.len == expected[row_index].len
		for column, value in row {
			assert math.abs(value - expected[row_index][column]) < 1e-12
		}
	}
}

fn test_column_transformer_mixes_numeric_and_categorical_branches() ! {
	training := FeatureTable{
		numeric:     [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]
		categorical: [['red'], ['blue'], ['red'], ['blue']]
	}
	mut transformer := ColumnTransformer.new([
		NumericColumnSpec{
			name:        'age'
			columns:     [0]
			transformer: StandardScaler.new()
		},
		NumericColumnSpec{
			name:        'income'
			columns:     [1]
			transformer: MinMaxScaler.new(0.0, 1.0)
		},
	], [
		CategoricalColumnSpec{
			name:        'color'
			columns:     [0]
			transformer: OneHotEncoder.new(false)
		},
	])!

	out := transformer.fit_transform(training, ['age', 'income'], ['color'])!

	// StandardScaler uses the population standard deviation: sqrt(5/4).
	scale := 1.0 / math.sqrt(1.25)
	assert_columns_close(out, [
		[-1.5 * scale, 0.0, 1.0, 0.0],
		[-0.5 * scale, 1.0 / 3.0, 0.0, 1.0],
		[0.5 * scale, 2.0 / 3.0, 1.0, 0.0],
		[1.5 * scale, 1.0, 0.0, 1.0],
	])
	assert transformer.n_features_in_ == 3
	assert transformer.n_features_out_ == 4
	assert transformer.get_feature_names_out()! == ['age', 'income', 'color_red', 'color_blue']
}

fn test_column_transformer_reuses_training_state_for_inference() ! {
	training := FeatureTable{
		numeric:     [[0.0], [10.0]]
		categorical: [['low'], ['high']]
	}
	mut transformer := ColumnTransformer.new([
		NumericColumnSpec{
			name:        'value'
			columns:     [0]
			transformer: StandardScaler.new()
		},
	], [
		CategoricalColumnSpec{
			name:        'kind'
			columns:     [0]
			transformer: OrdinalEncoder.new()
		},
	])!
	fitted := transformer.fit_transform(training, ['value'], ['kind'])!
	assert_columns_close(fitted, [[-1.0, 0.0], [1.0, 1.0]])

	// The scaler keeps the training mean (5) and std (5); refitting on the
	// inference row would have produced 0 instead of 3.
	inference := transformer.transform(FeatureTable{
		numeric:     [[20.0]]
		categorical: [['high']]
	})!
	assert_columns_close(inference, [[3.0, 1.0]])
}

fn test_column_transformer_generates_default_names() ! {
	training := FeatureTable{
		numeric:     [[1.0, 2.0], [3.0, 4.0]]
		categorical: [['a'], ['b']]
	}
	mut transformer := ColumnTransformer.new([
		NumericColumnSpec{
			name:        'scale'
			columns:     [0, 1]
			transformer: StandardScaler.new()
		},
	], [
		CategoricalColumnSpec{
			name:        'encode'
			columns:     [0]
			transformer: OneHotEncoder.new(false)
		},
	])!
	transformer.fit(training, [], [])!
	assert transformer.get_feature_names_out()! == ['x0', 'x1', 'c0_a', 'c0_b']
}

fn test_column_transformer_accepts_empty_inference_batch() ! {
	mut transformer := ColumnTransformer.new([
		NumericColumnSpec{
			name:        'scale'
			columns:     [0]
			transformer: StandardScaler.new()
		},
	], [])!
	transformer.fit(FeatureTable{
		numeric: [[1.0], [3.0]]
	}, [], [])!
	empty := transformer.transform(FeatureTable{})!
	assert empty.len == 0
}

fn test_feature_table_rejects_mismatched_parts() {
	if _ := FeatureTable.new([[1.0], [2.0]], [['a']]) {
		assert false, 'numeric and categorical parts must have the same row count'
	} else {
		assert err.msg().contains('same number of rows')
	}
	if _ := FeatureTable.new([[1.0, 2.0], [3.0]], []) {
		assert false, 'ragged numeric rows must fail'
	} else {
		assert err.msg().contains('row 1')
	}
}

fn test_column_transformer_rejects_invalid_specs() {
	if _ := ColumnTransformer.new([], []) {
		assert false, 'at least one spec is required'
	} else {
		assert err.msg().contains('at least one spec')
	}
	if _ := ColumnTransformer.new([
		NumericColumnSpec{
			name:        'same'
			columns:     [0]
			transformer: StandardScaler.new()
		},
	], [
		CategoricalColumnSpec{
			name:        'same'
			columns:     [0]
			transformer: OneHotEncoder.new(false)
		},
	]) {
		assert false, 'spec names must be unique across both lists'
	} else {
		assert err.msg().contains('duplicate column transformer spec name')
	}
	if _ := ColumnTransformer.new([
		NumericColumnSpec{
			name:        ''
			columns:     [0]
			transformer: StandardScaler.new()
		},
	], []) {
		assert false, 'empty spec names must fail'
	} else {
		assert err.msg().contains('must not be empty')
	}
}

fn test_column_transformer_rejects_invalid_fit_and_transform() ! {
	mut transformer := ColumnTransformer.new([
		NumericColumnSpec{
			name:        'scale'
			columns:     [0]
			transformer: StandardScaler.new()
		},
	], [
		CategoricalColumnSpec{
			name:        'encode'
			columns:     [0]
			transformer: OneHotEncoder.new(false)
		},
	])!

	if _ := transformer.fit(FeatureTable{}, [], []) {
		assert false, 'fit on an empty table must fail'
	} else {
		assert err.msg().contains('empty data')
	}
	if _ := transformer.transform(FeatureTable{
		numeric:     [[1.0]]
		categorical: [['a']]
	}) {
		assert false, 'transform before fit must fail'
	} else {
		assert err.msg().contains('must be fitted')
	}

	transformer.fit(FeatureTable{
		numeric:     [[1.0], [3.0]]
		categorical: [['a'], ['b']]
	}, [], [])!

	out_of_range := ColumnTransformer.new([
		NumericColumnSpec{
			name:        'out_of_range'
			columns:     [1]
			transformer: StandardScaler.new()
		},
	], [])!
	if _ := out_of_range.fit(FeatureTable{
		numeric: [[1.0]]
	}, [], []) {
		assert false, 'out-of-range columns must fail'
	} else {
		assert err.msg().contains('out of range')
	}

	overlapping := ColumnTransformer.new([
		NumericColumnSpec{
			name:        'first'
			columns:     [0]
			transformer: StandardScaler.new()
		},
		NumericColumnSpec{
			name:        'second'
			columns:     [0]
			transformer: MinMaxScaler.new(0.0, 1.0)
		},
	], [])!
	if _ := overlapping.fit(FeatureTable{
		numeric: [[1.0]]
	}, [], []) {
		assert false, 'a column may belong to only one spec'
	} else {
		assert err.msg().contains('more than one spec')
	}

	if _ := transformer.transform(FeatureTable{
		numeric:     [[1.0, 2.0]]
		categorical: [['a']]
	}) {
		assert false, 'the fitted numeric width must be preserved'
	} else {
		assert err.msg().contains('expected 1 numeric columns')
	}
	if _ := transformer.transform(FeatureTable{
		numeric:     [[1.0]]
		categorical: [['unknown']]
	}) {
		assert false, 'unknown categories must fail'
	} else {
		assert err.msg().contains('unknown category')
	}
}
