# Clustering

Learn clustering algorithms in VSL.

## What You'll Learn

- K-means clustering
- Data preparation
- Evaluating clusters
- Visualization

## K-Means

```v ignore
import vsl.ml

mut data := ml.Data.from_raw_x([[0.0, 1, 2], [0, 2, 3], [10, 9, 8]])!
nb_classes := 3
mut model := ml.Kmeans.new_checked(mut data, nb_classes, 'clustering')!
model.initialize_kmeans_plus_plus(42)!
model.train(epochs: 100, tol_norm_change: 1e-6)
// Access cluster assignments via model.classes
println('Within-cluster sum of squares: ${model.inertia()}')
```

K-means supports any feature count. `new_checked` reports invalid or empty
datasets; the legacy `new` constructor remains available. Empty clusters keep
their previous centroid, and a positive `tol_norm_change` enables early
stopping based on the total centroid movement. K-means++ uses an explicit seed
and does not modify V's global random generator.

For a matrix-first workflow, `Kmeans.from_matrix` plus the seeded `fit` runs
K-means++ and Lloyd iterations in one call, and `predict` maps new rows to the
nearest centroid:

```v ignore
import vsl.ml

mut model := ml.Kmeans.from_matrix([[0.0, 0.0], [0.0, 1.0], [10.0, 10.0]], 2)!
labels := model.fit_predict(seed: 42)!
println('labels: ${labels}')
println('inertia: ${model.inertia()}')
println('prediction: ${model.predict([9.5, 9.5])!}')
```

## Density-Based Clustering

`Dbscan` groups samples that are densely connected within `eps` and labels
everything unreachable from a core sample as noise (`-1`):

```v ignore
import vsl.ml

mut dbscan := ml.Dbscan.new(eps: 0.5, min_samples: 2)!
dbscan.fit([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0]])!
println('labels: ${dbscan.labels}')
```

## Hierarchical Clustering

`AgglomerativeClustering` merges the closest pair of clusters until
`n_clusters` remain, with single, complete, average, or Ward linkage:

```v ignore
import vsl.ml

mut model := ml.AgglomerativeClustering.new(n_clusters: 2, linkage: .ward)!
model.fit([[0.0, 0.0], [0.0, 1.0], [5.0, 5.0], [5.0, 6.0]])!
println('labels: ${model.labels}')
println('merge distances: ${model.merge_distances}')
```

## Next Steps

- [Regression](03-regression.md)
- [Examples](../../examples/ml_kmeans/) - Working examples
