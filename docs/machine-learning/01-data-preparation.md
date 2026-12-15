# Data Preparation for ML

Learn how to prepare data for machine learning in VSL.

## What You'll Learn

- Creating Data objects
- Splitting data
- Feature engineering
- Data normalization
- Missing-value imputation

## Creating Data

```v ignore
import vsl.ml

x_matrix := [][]f64{}  // Assume populated
y_vector := []f64{}    // Assume populated
mut data := ml.Data.from_raw_xy_sep(x_matrix, y_vector)!
```

## Splitting Data

```v ignore
import vsl.ml

mut data := ml.Data.from_raw_xy_sep([][]f64{}, []f64{})!  // Assume populated
mut train_data, test_data := data.split(0.8)!
println('Training samples: ${train_data.nb_samples}')
println('Test samples: ${test_data.nb_samples}')
```

## Missing-Value Imputation

Fit the imputer on training data, then reuse the learned replacement values
for inference data. Only NaN values are considered missing.

```v
import math
import vsl.preprocessing

missing := math.nan()
training := [[1.0, missing], [3.0, 4.0]]
mut imputer := preprocessing.SimpleImputer.new(.mean, 0.0)
_ := imputer.fit_transform(training)!

inference := imputer.transform([[missing, 10.0]])!
assert inference == [[2.0, 10.0]]
```

Mean and median strategies return an error for a feature with no observed
training values. Use `.constant` to fill even an all-missing feature.

## Composing fitted numeric transforms

`preprocessing.Pipeline` fits each step on the output of the previous step.
Fit it on training data only; validation and inference calls use the learned
statistics and feature layout without refitting.

```v
import math
import vsl.preprocessing

missing := math.nan()
training := [[1.0, missing], [3.0, 4.0]]
mut pipeline := preprocessing.Pipeline.new([
	preprocessing.PipelineStep{
		name:        'impute'
		transformer: preprocessing.SimpleImputer.new(.mean, 0.0)
	},
	preprocessing.PipelineStep{
		name:        'scale'
		transformer: preprocessing.StandardScaler.new()
	},
	preprocessing.PipelineStep{
		name:        'polynomial'
		transformer: preprocessing.PolynomialFeatures{
			degree: 2
		}
	},
])!

train_features := pipeline.fit_transform(training, ['age', 'income'])!
test_features := pipeline.transform([[missing, 10.0]])!
output_names := pipeline.get_feature_names_out()!
```

The pipeline validates the input width on every transform and tracks names
through feature-generating steps. Passing an empty name slice generates `x0`,
`x1`, and so on.

## Mixing numeric and categorical columns

`ColumnTransformer` fits one transformer per column group and concatenates the
outputs. Fit it on training data only, then reuse it for inference; encoder
categories and scaler statistics stay fixed.

```v
import vsl.preprocessing

training := preprocessing.FeatureTable{
	numeric:     [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
	categorical: [['red'], ['blue'], ['red']]
}
mut columns := preprocessing.ColumnTransformer.new([
	preprocessing.NumericColumnSpec{
		name:        'age'
		columns:     [0]
		transformer: preprocessing.StandardScaler.new()
	},
], [
	preprocessing.CategoricalColumnSpec{
		name:        'color'
		columns:     [0]
		transformer: preprocessing.OneHotEncoder.new(false)
	},
])!

train_features := columns.fit_transform(training, ['age', 'income'], ['color'])!
test_features := columns.transform(preprocessing.FeatureTable{
	numeric:     [[4.0, 40.0]]
	categorical: [['blue']]
})!
names := columns.get_feature_names_out()!
```

Unselected columns are dropped. NaN numeric values and empty category strings
are passed to the branch transformer unchanged, so impute them first when the
branch cannot accept them. The numeric output can be fed into `Pipeline` for
additional scaling or polynomial features.

## Next Steps

- [Clustering](02-clustering.md)
- [Examples](../../examples/ml_kmeans/) - Working examples

