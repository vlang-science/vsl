# Migrating from scikit-learn to VSL

This guide maps common `scikit-learn` workflows onto the VSL APIs that exist
today, and names the gaps explicitly. It is a migration aid, not a claim of API
or numerical parity: VSL's ML surface is smaller, and estimators differ in
configuration style.

Reference: `scikit-learn` 1.7. VSL: `v0.2.0` on `main`.

## Concept map

| scikit-learn | VSL |
| --- | --- |
| `numpy.ndarray` `X` | `[][]f64` |
| `numpy.ndarray` `y` | `[]f64` |
| `train_test_split` | `model_selection.train_test_split` |
| `KFold` / `StratifiedKFold` | `model_selection.KFold` / `.StratifiedKFold` |
| `LeaveOneOut` / `ShuffleSplit` | `model_selection.LeaveOneOut` / `.ShuffleSplit` |
| `StandardScaler` / `MinMaxScaler` | `preprocessing.StandardScaler` / `.MinMaxScaler` |
| `RobustScaler` | `preprocessing.RobustScaler` |
| `LabelEncoder` / `OneHotEncoder` | `preprocessing.LabelEncoder` / `.OneHotEncoder` |
| `OrdinalEncoder` / `PolynomialFeatures` | `preprocessing.OrdinalEncoder` / `.PolynomialFeatures` |
| `LinearRegression` | `ml.LinReg` |
| `Ridge` / `Lasso` / `ElasticNet` | `ml.Ridge` / `ml.Lasso` / `ml.ElasticNet` |
| `LogisticRegression` | `ml.LogReg` |
| `SVC` / `SVR` | `ml.SVM` (kernel via `set_kernel`) |
| `DecisionTreeClassifier` / `Regressor` | `ml.DecisionTree` / `ml.DecisionTreeRegressor` |
| `RandomForestClassifier` / `Regressor` | `ml.RandomForest` |
| `ExtraTreesRegressor` | `ml.ExtraTreesRegressor` |
| `GradientBoostingClassifier` / `Regressor` | `ml.GradientBoostingClassifier` / `ml.GradientBoostingRegressor` |
| `AdaBoostClassifier` | `ml.AdaBoostClassifier` |
| `GaussianNB` / `MultinomialNB` | `ml.GaussianNB` / `ml.MultinomialNB` |
| `KNeighborsClassifier` / `Regressor` | `ml.KNN` / `ml.KNNRegressor` |
| `KMeans` / `DBSCAN` | `ml.Kmeans` / `ml.Dbscan` |
| `AgglomerativeClustering` | `ml.AgglomerativeClustering` |
| `GaussianMixture` | `ml.GaussianMixture` |
| `PCA` / `TruncatedSVD` | `ml.PCA` / `ml.TruncatedSVD` |
| `HuberRegressor` | `ml.HuberRegressor` |
| `PolynomialFeatures` + `LinearRegression` | `ml.PolynomialRegression` |
| `accuracy_score`, `f1_score`, ... | `metrics.accuracy_score`, `.f1_score`, ... |
| `roc_auc_score`, `log_loss` | `metrics.roc_auc_score`, `.log_loss` |
| `mean_squared_error`, `r2_score` | `metrics.mean_squared_error`, `.r2_score` |
| `Pipeline`, `SimpleImputer` | gap: [#514](https://github.com/vlang-science/vsl/issues/514) |
| `GridSearchCV`, `cross_val_score` | gap: [#515](https://github.com/vlang-science/vsl/issues/515) |
| `SelectKBest`, `RFE` | gap: [#588](https://github.com/vlang-science/vsl/issues/588) |
| `CalibratedClassifierCV` | gap: [#589](https://github.com/vlang-science/vsl/issues/589) |
| `joblib.dump` / `load` | partial: `LinReg.save_json`, `load_linear_artifact`, LogReg/PCA artifacts; broader gap [#580](https://github.com/vlang-science/vsl/issues/580) |

## Data: arrays instead of a dataset object

VSL estimators are built around `ml.Data[T]`, which owns an `X` matrix and a
`y` vector (both optional):

```v ignore
import vsl.ml

// Equivalent of sklearn's (X, y) tuple.
mut data := ml.Data.from_raw_xy_sep(x_matrix, y_vector)!

// Unsupervised: only X.
mut data_x := ml.Data.from_raw_x(x_matrix)!

// Equivalent of Xy = np.hstack([X, y]).
mut data_xy := ml.Data.from_raw_xy(xy_matrix)!
```

`Data.split(ratio)` mirrors `train_test_split` without shuffling. For a
seeded, shuffled split use `model_selection`:

```v ignore
import vsl.model_selection

split := model_selection.train_test_split(x, y, model_selection.TrainTestSplitConfig{
	test_size:   0.2
	shuffle:     true
	random_seed: 42
})!
// split.x_train, split.y_train, split.x_test, split.y_test
```

`train_val_test_split` is the three-way counterpart, and `KFold.split`,
`StratifiedKFold.split(y)`, `LeaveOneOut.split(n)` and `ShuffleSplit.split(n)`
return index folds compatible with `get_fold_data`.

There is no `cross_val_score`; the equivalent is a loop over the folds:

```v
module main

import vsl.metrics
import vsl.ml
import vsl.model_selection

fn main() {
	x := [[0.0], [1.0], [2.0], [3.0], [10.0], [11.0], [12.0], [13.0]]
	y := [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
	kf := model_selection.KFold.new(4, true, u32(42))
	for fold in kf.split(x.len)! {
		x_train, y_train, x_test, y_test := model_selection.get_fold_data(x, y, fold)
		mut data := ml.Data.from_raw_xy_sep(x_train, y_train)!
		mut model := ml.GaussianNB.new(mut data, 'gaussian_nb')!
		mut y_pred := []f64{cap: x_test.len}
		for row in x_test {
			y_pred << model.predict(row)!
		}
		println(metrics.accuracy_score(y_test, y_pred)!)
	}
}
```

## Preprocessing

The scalers follow sklearn's `fit` / `transform` / `fit_transform` contract and
must be fitted on training data only:

```v
import vsl.preprocessing

fn main() {
	x_train := [[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]]
	x_test := [[3.0, 40.0]]
	mut scaler := preprocessing.StandardScaler.new()
	x_train_scaled := scaler.fit_transform(x_train)!
	// transform uses the training mean/std: no leakage from the test set.
	x_test_scaled := scaler.transform(x_test)!
	println(x_train_scaled[0])
	println(x_test_scaled[0])
}
```

`MinMaxScaler.new(feature_min, feature_max)` and `RobustScaler.new()` expose the
same contract. Encoders operate on `[]string` (`LabelEncoder`) or `[][]string`
(`OneHotEncoder`, `OrdinalEncoder`), and `PolynomialFeatures` expands a numeric
matrix.

## Estimators

Every supervised estimator takes `mut data ml.Data[f64]` in its constructor and
stores a reference to it. Two consequences matter when migrating:

1. Mutating the underlying `Data` marks observer models for retraining.
2. You must call the model's `train` method where sklearn would call `fit`
   (some constructors train eagerly; check the model's README section).

```v ignore
mut data := ml.Data.from_raw_xy_sep(x_train, y_train)!

// Regression
mut reg := ml.LinReg.new(mut data, 'linreg')
reg.train()

// Regularized regression (alpha = regularization strength)
mut ridge := ml.Ridge.new(mut data, 'ridge', 1.0)
ridge.train()

// Binary classification
mut clf := ml.LogReg.new(mut data, 'logreg')
clf.train(ml.LogRegTrainConfig{})

// Kernel SVM: configure the kernel before training.
mut svm := ml.SVM.new(mut data, 'svm')
svm.set_kernel(.rbf, 1.0, 3)
svm.train(1000, 1e-3)

// Tree ensembles
mut forest := ml.RandomForest.new(mut data, 'forest')
forest.train()!

// Probabilistic classifier
mut nb := ml.GaussianNB.new(mut data, 'gaussian_nb')!

// Unsupervised
mut km := ml.Kmeans.new_checked(mut data, 3, 'kmeans')!
km.initialize_kmeans_plus_plus(42)!
km.train(ml.TrainConfig{
	epochs:          100
	tol_norm_change: 1e-4
})

// Dimensionality reduction
mut pca := ml.PCA.new(2)!
x_train_pca := pca.fit_transform(x_train)!
x_test_pca := pca.transform(x_test)!
```

Predictions are per-row (`predict(x []f64) f64`); loop over your test matrix to
build a prediction vector. `GaussianNB`, `RandomForest` and `SVM` also expose
`predict_proba`.

## Saving and loading a model

`LinReg`, `LogReg` and `PCA` write versioned JSON artifacts instead of pickle.
Loading returns an artifact object that validates the schema before predicting:

```v
import os
import vsl.ml

fn main() {
	mut data := ml.Data.from_raw_xy_sep([[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0])!
	mut model := ml.LinReg.new(mut data, 'linreg')
	model.train()
	path := os.join_path(os.temp_dir(), 'vsl_linreg_artifact.json')
	model.save_json(path)!
	artifact := ml.load_linear_artifact(path)!
	println(artifact.predict([4.0])!)
	os.rm(path)!
}
```

`LogReg.save_json` / `load_logreg_artifact` and `PCA.save_json` /
`load_pca_artifact` follow the same pattern.

## Metrics

`vsl.metrics` mirrors the sklearn names for the common scores:

```v ignore
import vsl.metrics

// Both slices must have the same length.
acc := metrics.accuracy_score(y_true, y_pred)!
precision := metrics.precision_score(y_true, y_pred)!
recall := metrics.recall_score(y_true, y_pred)!
f1 := metrics.f1_score(y_true, y_pred)!
auc := metrics.roc_auc_score(y_true, y_score)!
mse := metrics.mean_squared_error(y_true, y_pred)!
r2 := metrics.r2_score(y_true, y_pred)!
```

Multiclass variants (`precision_score_multiclass`, `recall_score_multiclass`,
`f1_score_multiclass`) take integer labels and a `ClassificationAverage`
strategy. `confusion_matrix`, `roc_curve`, `precision_recall_curve`,
`average_precision_score`, `log_loss`, `gini_coefficient` and `ks_statistic`
are also available.

## End-to-end example

A seeded split, leakage-safe scaling, Gaussian Naive Bayes training, and
accuracy scoring:

```v
module main

import vsl.metrics
import vsl.ml
import vsl.model_selection
import vsl.preprocessing

fn main() {
	// Eight samples, two features (petal length/width), two classes.
	x := [
		[1.4, 0.2],
		[1.3, 0.2],
		[1.5, 0.1],
		[1.7, 0.4],
		[5.1, 1.4],
		[4.9, 1.5],
		[5.6, 1.8],
		[5.9, 2.1],
	]
	y := [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]

	split := model_selection.train_test_split(x, y, model_selection.TrainTestSplitConfig{
		test_size:   0.25
		shuffle:     true
		random_seed: 42
	})!

	mut scaler := preprocessing.StandardScaler.new()
	x_train := scaler.fit_transform(split.x_train)!
	x_test := scaler.transform(split.x_test)!

	mut train_data := ml.Data.from_raw_xy_sep(x_train, split.y_train)!
	mut model := ml.GaussianNB.new(mut train_data, 'gaussian_nb')!

	mut y_pred := []f64{cap: x_test.len}
	for row in x_test {
		y_pred << model.predict(row)!
	}
	println('accuracy: ${metrics.accuracy_score(split.y_test, y_pred)!:.3f}')
}
```

Run it from the VSL module root:

```console
v run example.v
```

## What is missing

- No `Pipeline` / `SimpleImputer`: compose transformers manually for now
  ([#514](https://github.com/vlang-science/vsl/issues/514)).
- No `GridSearchCV` or `cross_val_score`; build loops over `KFold` folds
  yourself ([#515](https://github.com/vlang-science/vsl/issues/515)).
- No feature selection or probability calibration
  ([#588](https://github.com/vlang-science/vsl/issues/588),
  [#589](https://github.com/vlang-science/vsl/issues/589)).
- Model persistence exists only for `LinReg`, `LogReg` and `PCA`
  ([#580](https://github.com/vlang-science/vsl/issues/580)).
- Estimator coverage is narrower
  ([#516](https://github.com/vlang-science/vsl/issues/516),
  [#517](https://github.com/vlang-science/vsl/issues/517)).
- No categorical `DataFrame` container: encode to `[][]f64` first.

## Next steps

- [VSL ML module README](../../ml/README.md)
- [Data preparation](01-data-preparation.md)
- [Classification](04-classification.md)
- [SciPy and GSL parity tracker](../SCIPY_GSL_PARITY.md)
- [GSL migration guide](../scientific-computing/05-gsl-migration.md)
