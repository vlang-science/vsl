module ml

import math

fn agglomerative_two_blob_data() [][]f64 {
	return [
		[0.0, 0.0],
		[0.0, 1.0],
		[5.0, 5.0],
		[5.0, 6.0],
		[10.0, 0.0],
	]
}

fn assert_close(actual f64, expected f64) {
	assert math.abs(actual - expected) < 1e-12, 'expected ${expected}, got ${actual}'
}

fn test_agglomerative_ward_reference_values() ! {
	mut model := AgglomerativeClustering.new(n_clusters: 2, linkage: .ward)!
	model.fit(agglomerative_two_blob_data())!
	assert model.n_samples == 5
	assert model.labels == [0, 0, 1, 1, 1]
	assert model.children == [[0, 1], [2, 3], [4, 6]]
	assert model.merge_distances.len == 3
	assert_close(model.merge_distances[0], 0.5)
	assert_close(model.merge_distances[1], 0.5)
	assert_close(model.merge_distances[2], 36.83333333333333)
}

fn test_agglomerative_single_linkage_reference_values() ! {
	mut model := AgglomerativeClustering.new(n_clusters: 2, linkage: .single)!
	model.fit(agglomerative_two_blob_data())!
	assert model.labels == [0, 0, 0, 0, 1]
	assert model.children == [[0, 1], [2, 3], [5, 6]]
	assert_close(model.merge_distances[0], 1.0)
	assert_close(model.merge_distances[1], 1.0)
	assert_close(model.merge_distances[2], 6.4031242374328485)
}

fn test_agglomerative_complete_linkage_reference_values() ! {
	mut model := AgglomerativeClustering.new(n_clusters: 2, linkage: .complete)!
	model.fit(agglomerative_two_blob_data())!
	assert model.labels == [0, 0, 0, 0, 1]
	assert model.children == [[0, 1], [2, 3], [5, 6]]
	assert_close(model.merge_distances[2], 7.810249675906654)
}

fn test_agglomerative_average_linkage_reference_values() ! {
	mut model := AgglomerativeClustering.new(n_clusters: 2, linkage: .average)!
	model.fit(agglomerative_two_blob_data())!
	assert model.labels == [0, 0, 0, 0, 1]
	assert model.children == [[0, 1], [2, 3], [5, 6]]
	assert_close(model.merge_distances[2], 7.088877384267613)
}

fn test_agglomerative_duplicate_points_merge_at_zero_distance() ! {
	data := [[1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [5.0, 5.0]]
	mut model := AgglomerativeClustering.new(n_clusters: 2, linkage: .average)!
	model.fit(data)!
	assert model.labels == [0, 0, 0, 1]
	assert model.children == [[0, 1], [2, 4]]
	assert model.merge_distances[0] == 0.0
	assert_close(model.merge_distances[1], 1.4142135623730951)
}

fn test_agglomerative_ward_duplicate_points() ! {
	data := [[1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [5.0, 5.0]]
	mut model := AgglomerativeClustering.new(n_clusters: 2, linkage: .ward)!
	model.fit(data)!
	assert model.labels == [0, 0, 0, 1]
	assert model.children == [[0, 1], [2, 4]]
	assert model.merge_distances[0] == 0.0
	assert_close(model.merge_distances[1], 1.3333333333333333)
}

fn test_agglomerative_constant_column_is_valid() ! {
	data := [[0.0, 0.0], [0.0, 1.0], [0.0, 5.0], [0.0, 6.0]]
	mut model := AgglomerativeClustering.new(n_clusters: 2, linkage: .ward)!
	model.fit(data)!
	assert model.labels == [0, 0, 1, 1]
	assert model.children == [[0, 1], [2, 3]]
	assert_close(model.merge_distances[0], 0.5)
	assert_close(model.merge_distances[1], 0.5)
}

fn test_agglomerative_single_sample() ! {
	mut model := AgglomerativeClustering.new(n_clusters: 1)!
	model.fit([[2.0, 3.0]])!
	assert model.labels == [0]
	assert model.children.len == 0
	assert model.merge_distances.len == 0
}

fn test_agglomerative_one_cluster_per_sample() ! {
	data := [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
	mut model := AgglomerativeClustering.new(n_clusters: 3, linkage: .single)!
	model.fit(data)!
	assert model.labels == [0, 1, 2]
	assert model.children.len == 0
}

fn test_agglomerative_is_reproducible() ! {
	mut first := AgglomerativeClustering.new(n_clusters: 2, linkage: .ward)!
	mut second := AgglomerativeClustering.new(n_clusters: 2, linkage: .ward)!
	first.fit(agglomerative_two_blob_data())!
	second.fit(agglomerative_two_blob_data())!
	assert first.labels == second.labels
	assert first.children == second.children
	assert first.merge_distances == second.merge_distances
}

fn test_agglomerative_rejects_non_positive_cluster_count() {
	if _ := AgglomerativeClustering.new(n_clusters: 0) {
		assert false, 'zero clusters should be rejected'
	}
}

fn test_agglomerative_rejects_more_clusters_than_samples() {
	mut model := AgglomerativeClustering.new(n_clusters: 3)!
	model.fit([[0.0, 0.0], [1.0, 1.0]]) or {
		assert err.msg().contains('must not exceed the sample count')
		return
	}
	assert false, 'more clusters than samples should be rejected'
}

fn test_agglomerative_rejects_empty_samples() {
	mut model := AgglomerativeClustering.new(n_clusters: 1)!
	model.fit([][]f64{}) or {
		assert err.msg().contains('must not be empty')
		return
	}
	assert false, 'empty samples should be rejected'
}

fn test_agglomerative_rejects_ragged_rows() {
	mut model := AgglomerativeClustering.new(n_clusters: 1)!
	model.fit([[0.0, 1.0], [0.0]]) or {
		assert err.msg().contains('same number of features')
		return
	}
	assert false, 'ragged rows should be rejected'
}

fn test_agglomerative_rejects_nan() {
	mut model := AgglomerativeClustering.new(n_clusters: 1)!
	model.fit([[0.0, math.nan()]]) or {
		assert err.msg().contains('finite')
		return
	}
	assert false, 'NaN values should be rejected'
}

fn test_agglomerative_rejects_inf() {
	mut model := AgglomerativeClustering.new(n_clusters: 1)!
	model.fit([[math.inf(1)]]) or {
		assert err.msg().contains('finite')
		return
	}
	assert false, 'infinite values should be rejected'
}

fn test_agglomerative_extreme_magnitudes_do_not_panic() {
	// Finite inputs whose squared distances overflow to +inf must still merge
	// deterministically instead of indexing an unset best pair.
	for linkage in [Linkage.single, Linkage.ward] {
		mut model := AgglomerativeClustering.new(n_clusters: 2, linkage: linkage)!
		model.fit([[1e300, 0.0], [0.0, 1e300], [-1e300, 0.0]])!
		// Every pair overflows to +inf, so the deterministic tie-break merges
		// the first pair and leaves the third sample alone.
		assert model.labels == [0, 0, 1]
	}
}
