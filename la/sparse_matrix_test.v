module la

fn test_triplet() {
	mut a := Triplet.new[f64](4, 4, 6)

	a.put(1, 0, 1.0)!
	a.put(0, 1, 2.0)!
	a.put(3, 1, 3.0)!
	a.put(1, 2, 4.0)!
	a.put(2, 3, 5.0)!
	a.put(3, 3, 6.0)!

	mut expected_matrix := Matrix.deep2([
		[0.0, 2, 0, 0],
		[1.0, 0, 4, 0],
		[0.0, 0, 0, 5],
		[0.0, 3, 0, 6],
	])

	m := a.to_dense()

	assert expected_matrix.equals(m)
}

fn test_triplet_to_cc_round_trip_through_dense() {
	mut triplet := Triplet.new[f64](3, 3, 6)
	triplet.put(0, 0, 1.0)!
	triplet.put(2, 0, 2.0)!
	triplet.put(1, 1, 3.0)!
	triplet.put(1, 1, 4.0)! // repeated coordinate sums to 7
	triplet.put(0, 2, 5.0)!

	cc := triplet.to_cc()
	assert cc.to_dense().equals(triplet.to_dense())
	assert cc.to_dense().get(1, 1) == 7.0
}

fn test_triplet_put_rejects_negative_indices_without_mutating() {
	mut triplet := Triplet.new[f64](2, 2, 2)

	if _ := triplet.put(-1, 0, 1.0) {
		assert false
	}
	if _ := triplet.put(0, -1, 1.0) {
		assert false
	}
	assert triplet.len() == 0
}

fn test_triplet_to_csr_sums_duplicates_and_supports_matvec() {
	mut triplet := Triplet.new[f64](4, 3, 5)
	triplet.put(0, 2, 2.0)!
	triplet.put(0, 2, -2.0)! // cancellation drops this stored entry
	triplet.put(1, 0, 3.0)!
	triplet.put(1, 0, 4.0)!
	triplet.put(3, 1, 5.0)!

	csr := triplet.to_csr()!
	rows, columns := csr.size()
	assert rows == 4
	assert columns == 3
	assert csr.nnz() == 2
	assert csr.to_dense().equals(triplet.to_dense())
	assert csr.matvec([1.0, 2.0, 3.0])! == [0.0, 7.0, 0.0, 10.0]
	assert csr.to_cc().to_dense().equals(csr.to_dense())
	assert triplet.to_cc().to_csr().to_dense().equals(csr.to_dense())

	if _ := csr.matvec([1.0, 2.0]) {
		assert false
	}
}

fn test_csr_rmatvec_handles_rectangular_matrices_and_empty_rows_and_columns() ! {
	mut triplet := Triplet.new[f64](4, 5, 6)
	triplet.put(0, 0, 0.5)!
	triplet.put(0, 0, 0.5)!
	triplet.put(0, 2, 2.0)!
	triplet.put(1, 1, 3.0)!
	triplet.put(3, 0, 4.0)!
	triplet.put(3, 2, 5.0)!

	matrix := triplet.to_csr()!
	assert matrix.rmatvec([2.0, 3.0, 4.0, 5.0])! == [22.0, 9.0, 29.0, 0.0, 0.0]

	if _ := matrix.rmatvec([1.0, 2.0, 3.0]) {
		assert false, 'CSR rmatvec must require one value per matrix row'
	}

	empty := Triplet.new[f64](3, 0, 0).to_csr()!
	assert empty.rmatvec([1.0, 2.0, 3.0])! == []
}

fn test_empty_triplet_converts_to_csr_with_empty_rows() {
	triplet := Triplet.new[f64](3, 0, 0)
	csr := triplet.to_csr()!

	assert csr.nnz() == 0
	assert csr.to_dense().equals(triplet.to_dense())
	assert csr.matvec([])! == [0.0, 0.0, 0.0]
}

fn test_cc_matrix_addition_and_subtraction_operators() {
	mut ta := Triplet.new[f64](2, 2, 3)
	ta.put(0, 0, 1.0)!
	ta.put(1, 0, 2.0)!
	ta.put(0, 1, 3.0)!
	mut tb := Triplet.new[f64](2, 2, 3)
	tb.put(0, 0, 10.0)!
	tb.put(1, 1, 4.0)!
	tb.put(0, 1, -3.0)! // cancels the (0, 1) entry in the sum

	a := ta.to_cc()
	b := tb.to_cc()
	sum := (*a) + (*b)
	difference := (*a) - (*b)

	assert sum.to_dense().get(0, 0) == 11.0
	assert sum.to_dense().get(1, 0) == 2.0
	assert sum.to_dense().get(0, 1) == 0.0
	assert sum.to_dense().get(1, 1) == 4.0
	assert difference.to_dense().get(0, 0) == -9.0
	assert difference.to_dense().get(0, 1) == 6.0
	assert difference.to_dense().get(1, 1) == -4.0
}

fn test_triplet_to_dense_ignores_entries_after_start() {
	mut triplet := Triplet.new[f64](2, 2, 4)
	triplet.put(1, 1, 7.0)!
	assert triplet.to_dense().get(1, 1) == 7.0

	triplet.start()
	assert triplet.to_dense().get(1, 1) == 0.0
}

fn csr_test_matrix(values [][]f64) !&CSRMatrix[f64] {
	rows := values.len
	columns := values[0].len
	mut triplet := Triplet.new[f64](rows, columns, rows * columns)
	for row in 0 .. rows {
		for column in 0 .. columns {
			if values[row][column] != 0.0 {
				triplet.put(row, column, values[row][column])!
			}
		}
	}
	return triplet.to_csr()
}

fn test_csr_addition_and_subtraction_match_dense() {
	a := csr_test_matrix([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])!
	b := csr_test_matrix([[0.0, 4.0, 1.0], [5.0, 0.0, 0.0]])!
	sum := (*a) + (*b)
	assert sum.to_dense().equals(Matrix.deep2([[1.0, 4, 3], [5, 3, 0]]))
	difference := (*a) - (*b)
	assert difference.to_dense().equals(Matrix.deep2([[1.0, -4, 1], [-5, 3, 0]]))
}

fn test_csr_multiplication_matches_dense_product() {
	a := csr_test_matrix([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])!
	b := csr_test_matrix([[0.0, 1.0], [2.0, 0.0], [0.0, 4.0]])!
	product := (*a) * (*b)
	assert product.to_dense().equals(Matrix.deep2([[0.0, 9.0], [6.0, 0.0]]))
}

fn test_csr_scale_matches_dense() {
	a := csr_test_matrix([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])!
	assert a.scale(2.0).to_dense().equals(Matrix.deep2([[2.0, 0, 4], [0, 6, 0]]))
}

fn test_csr_scale_zero_and_underflow_compacts_nnz() {
	a := csr_test_matrix([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])!
	zeroed := a.scale(0.0)
	assert zeroed.nnz() == 0
	assert zeroed.x.len == 0
	assert zeroed.j.len == 0
	assert zeroed.p == [0, 0, 0]
	assert zeroed.to_cc().nnz() == 0
	assert zeroed.to_dense().equals(Matrix.deep2([[0.0, 0, 0], [0, 0, 0]]))

	mixed := csr_test_matrix([[1e-300, 1.0], [0.0, 2e-300]])!
	underflowed := mixed.scale(1e-100)
	assert underflowed.nnz() == 1
	assert underflowed.j == [1]
	assert underflowed.p == [0, 1, 1]
}

fn test_csr_matvec_into_overwrites_output_and_validates_lengths() {
	mut triplet := Triplet.new[f64](3, 3, 5)
	triplet.put(0, 0, 2.0)!
	triplet.put(0, 2, -1.0)!
	triplet.put(1, 1, 3.0)!
	triplet.put(2, 0, 4.0)!
	triplet.put(2, 2, 5.0)!

	csr := triplet.to_csr()!
	x := [1.0, 2.0, 3.0]
	mut out := [99.0, -42.0, 7.0]
	csr.matvec_into(x, mut out)!
	assert out == [-1.0, 6.0, 19.0]

	if _ := csr.matvec_into([1.0, 2.0], mut out) {
		assert false
	}
	mut bad_out := [0.0, 0.0]
	if _ := csr.matvec_into(x, mut bad_out) {
		assert false
	}
}

fn test_csr_and_cc_to_triplet_round_trip() {
	mut entries := Triplet.new[f64](3, 4, 5)
	entries.put(0, 2, 2.0)!
	entries.put(2, 0, -1.0)!
	entries.put(2, 3, 5.0)!
	entries.put(1, 1, 4.0)!

	csr := entries.to_csr()!
	mut csr_triplet := csr.to_triplet()
	csr_rows, csr_columns := csr_triplet.size()
	assert csr_rows == 3
	assert csr_columns == 4
	assert csr_triplet.len() == csr.nnz()
	assert csr_triplet.to_dense().equals(csr.to_dense())
	assert csr_triplet.to_csr()!.to_dense().equals(csr.to_dense())

	cc := entries.to_cc()
	mut cc_triplet := cc.to_triplet()
	cc_rows, cc_columns := cc_triplet.size()
	assert cc_rows == 3
	assert cc_columns == 4
	assert cc_triplet.len() == cc.nnz()
	assert cc_triplet.to_dense().equals(cc.to_dense())
	assert cc_triplet.to_cc().to_dense().equals(cc.to_dense())
}

fn test_csr_to_triplet_preserves_explicit_entries() {
	// Compressed storage is canonical when produced by the conversions, but a
	// directly assembled matrix may hold repeated coordinates and explicit
	// zeros. Export must not sum or drop them.
	explicit := &CSRMatrix[f64]{
		m:   2
		n:   2
		nnz: 3
		p:   [0, 2, 3]
		j:   [0, 0, 1]
		x:   [1.5, -2.5, 0.0]
	}

	exported := explicit.to_triplet()
	assert exported.i == [0, 0, 1]
	assert exported.j == [0, 0, 1]
	assert exported.x == [1.5, -2.5, 0.0]
	assert exported.to_dense().get(0, 0) == -1.0
}

fn test_csr_and_cc_transpose_match_dense_transpose() {
	mut entries := Triplet.new[f64](3, 4, 4)
	entries.put(0, 0, 1.0)!
	entries.put(0, 3, 2.0)!
	entries.put(2, 1, 3.0)!
	entries.put(2, 3, 4.0)!
	dense := entries.to_dense()

	csr := entries.to_csr()!
	csr_transpose := csr.transpose()
	rows, columns := csr_transpose.size()
	assert rows == 4
	assert columns == 3
	assert csr_transpose.to_dense().equals(dense.transpose())
	assert csr.transpose().transpose().to_dense().equals(dense)

	cc := entries.to_cc()
	cc_transpose := cc.transpose()
	cc_rows, cc_columns := cc_transpose.size()
	assert cc_rows == 4
	assert cc_columns == 3
	assert cc_transpose.to_dense().equals(dense.transpose())
	assert cc.transpose().transpose().to_dense().equals(dense)
}

fn test_empty_sparse_transpose_and_triplet_export() {
	empty := Triplet.new[f64](0, 3, 0)

	csr := empty.to_csr()!
	transposed := csr.transpose()
	rows, columns := transposed.size()
	assert rows == 3
	assert columns == 0
	assert transposed.to_dense().equals(empty.to_dense().transpose())
	assert csr.to_triplet().len() == 0

	cc := empty.to_cc()
	cc_transposed := cc.transpose()
	cc_rows, cc_columns := cc_transposed.size()
	assert cc_rows == 3
	assert cc_columns == 0
	assert cc_transposed.to_dense().equals(empty.to_dense().transpose())
}
