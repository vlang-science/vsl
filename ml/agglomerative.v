module ml

import math

// Linkage selects how agglomerative clustering measures the distance between
// two candidate clusters.
pub enum Linkage {
	single   // minimum pairwise distance
	complete // maximum pairwise distance
	average  // mean pairwise distance
	ward     // increase in within-cluster sum of squared errors
}

// AgglomerativeOptions configures agglomerative clustering.
pub struct AgglomerativeOptions {
pub:
	// n_clusters is the number of clusters to keep (must be positive).
	n_clusters int = 2
	// linkage selects the cluster-distance rule.
	linkage Linkage = .ward
}

// AgglomerativeClustering performs bottom-up hierarchical clustering: every
// sample starts in its own cluster and the closest pair of clusters is merged
// until n_clusters remain. Ties are resolved by the lowest pair of cluster
// indices, so equal inputs always produce equal results.
pub struct AgglomerativeClustering {
pub:
	// n_clusters is the configured number of clusters to keep.
	n_clusters int
	// linkage is the configured cluster-distance rule.
	linkage Linkage
pub mut:
	// labels assigns a cluster index to every sample. Labels are canonical:
	// the cluster containing the lowest sample index is 0, the next is 1, and
	// so on.
	labels []int
	// children records the merge tree. Each row is [left, right], where sample
	// i is node i and the m-th merge creates node n_samples + m.
	children [][]int
	// merge_distances records the linkage cost of each merge: Euclidean
	// distance for single, complete, and average linkage, and the increase in
	// within-cluster sum of squared errors for Ward linkage.
	merge_distances []f64
	// n_samples records the number of fitted samples.
	n_samples int
}

// AgglomerativeClustering.new returns an unfitted agglomerative clustering
// estimator.
pub fn AgglomerativeClustering.new(options AgglomerativeOptions) !&AgglomerativeClustering {
	if options.n_clusters < 1 {
		return error('ml.AgglomerativeClustering: n_clusters must be positive')
	}
	return &AgglomerativeClustering{
		n_clusters: options.n_clusters
		linkage:    options.linkage
	}
}

fn agglomerative_check_data(data [][]f64) !int {
	if data.len == 0 {
		return error('ml.AgglomerativeClustering: samples must not be empty')
	}
	features := data[0].len
	if features == 0 {
		return error('ml.AgglomerativeClustering: samples must have at least one feature')
	}
	for row in data {
		if row.len != features {
			return error('ml.AgglomerativeClustering: all samples must have the same number of features')
		}
		for value in row {
			if math.is_nan(value) || math.is_inf(value, 0) {
				return error('ml.AgglomerativeClustering: samples must contain only finite values')
			}
		}
	}
	return features
}

fn agglomerative_find(mut parent []int, x int) int {
	mut root := x
	for parent[root] != root {
		root = parent[root]
	}
	mut current := x
	for parent[current] != current {
		next := parent[current]
		parent[current] = root
		current = next
	}
	return root
}

// fit builds the hierarchy and keeps n_clusters clusters. All samples must
// share one feature count and contain finite values; n_clusters must not
// exceed the sample count. Constant columns and duplicate points are valid:
// zero distances simply merge first. The naive pair scan makes fitting O(n^3)
// in the sample count.
pub fn (mut model AgglomerativeClustering) fit(data [][]f64) ! {
	features := agglomerative_check_data(data) or {
		return err
	}
	n := data.len
	if model.n_clusters > n {
		return error('ml.AgglomerativeClustering: n_clusters must not exceed the sample count')
	}
	model.n_samples = n
	model.children = [][]int{}
	model.merge_distances = []f64{}
	if n == 1 {
		model.labels = [0]
		return
	}

	is_ward := model.linkage == .ward
	mut distances := [][]f64{len: n}
	mut sums := [][]f64{len: n}
	for i in 0 .. n {
		distances[i] = []f64{len: n}
		sums[i] = []f64{len: features}
		for f in 0 .. features {
			sums[i][f] = data[i][f]
		}
	}
	for i in 0 .. n {
		for j in i + 1 .. n {
			mut squared := 0.0
			for f in 0 .. features {
				delta := data[i][f] - data[j][f]
				squared += delta * delta
			}
			// Ward works on squared centroid distances; the other linkages use
			// the Euclidean distance directly.
			distance := if is_ward { squared } else { math.sqrt(squared) }
			distances[i][j] = distance
			distances[j][i] = distance
		}
	}

	mut sizes := []int{len: n, init: 1}
	mut active := []bool{len: n, init: true}
	mut node_ids := []int{len: n}
	mut min_member := []int{len: n}
	mut parent := []int{len: n}
	for i in 0 .. n {
		node_ids[i] = i
		min_member[i] = i
		parent[i] = i
	}

	for merge in 0 .. n - model.n_clusters {
		mut best_i := -1
		mut best_j := -1
		mut best_cost := math.max_f64
		for i in 0 .. n {
			if !active[i] {
				continue
			}
			for j in i + 1 .. n {
				if !active[j] {
					continue
				}
				mut cost := distances[i][j]
				if is_ward {
					// Merging i and j raises the within-cluster SSE by
					// n_i * n_j / (n_i + n_j) * ||mean_i - mean_j||^2.
					cost = f64(sizes[i] * sizes[j]) / f64(sizes[i] + sizes[j]) * distances[i][j]
				}
				// The first active pair must become the candidate even when its
				// cost overflowed to +inf (extreme magnitudes), so best_i is
				// never left unset.
				if best_i < 0 || cost < best_cost {
					best_cost = cost
					best_i = i
					best_j = j
				}
			}
		}

		left := node_ids[best_i]
		right := node_ids[best_j]
		model.children << [if left < right { left } else { right },
			if left < right { right } else { left }]
		model.merge_distances << best_cost

		old_size := sizes[best_i]
		joined_size := sizes[best_j]
		sizes[best_i] = old_size + joined_size
		if min_member[best_j] < min_member[best_i] {
			min_member[best_i] = min_member[best_j]
		}
		parent[best_j] = best_i
		active[best_j] = false
		node_ids[best_i] = n + merge
		for f in 0 .. features {
			sums[best_i][f] += sums[best_j][f]
		}

		for k in 0 .. n {
			if !active[k] || k == best_i {
				continue
			}
			mut updated := 0.0
			match model.linkage {
				.single {
					updated = math.min(distances[best_i][k], distances[best_j][k])
				}
				.complete {
					updated = math.max(distances[best_i][k], distances[best_j][k])
				}
				.average {
					updated = (f64(old_size) * distances[best_i][k] + f64(joined_size) * distances[best_j][k]) / f64(old_size + joined_size)
				}
				.ward {
					// Recompute the squared centroid distance from the merged
					// centroid sums instead of applying a Lance-Williams
					// recurrence, which keeps the cost exact.
					mut squared := 0.0
					for f in 0 .. features {
						left_mean := sums[best_i][f] / f64(sizes[best_i])
						other_mean := sums[k][f] / f64(sizes[k])
						delta := left_mean - other_mean
						squared += delta * delta
					}
					updated = squared
				}
			}
			distances[best_i][k] = updated
			distances[k][best_i] = updated
		}
	}

	// Canonical labels: number the surviving clusters by their lowest member.
	mut root_label := []int{len: n, init: -1}
	mut next_label := 0
	for member in 0 .. n {
		for i in 0 .. n {
			if active[i] && root_label[i] == -1 && min_member[i] == member {
				root_label[i] = next_label
				next_label++
			}
		}
	}
	mut labels := []int{len: n}
	for sample in 0 .. n {
		root := agglomerative_find(mut parent, sample)
		labels[sample] = root_label[root]
	}
	model.labels = labels
}
