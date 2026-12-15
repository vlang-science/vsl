module la

import math

fn iterative_test_matrix(values [][]f64) !&CSRMatrix[f64] {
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

fn test_jacobi_solve_diagonal_system_in_one_sweep() {
	matrix := iterative_test_matrix([[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]])!

	result := matrix.jacobi_solve([2.0, 8.0, 15.0], 1e-12, 5)!

	assert result.converged
	assert result.iterations == 1
	assert result.x == [1.0, 2.0, 3.0]
	assert result.residual_norm == 0.0
}

fn test_gauss_seidel_solve_lower_triangular_in_one_sweep() {
	matrix := iterative_test_matrix([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [4.0, -1.0, 5.0]])!

	// Gauss-Seidel on a lower-triangular system is forward substitution, so one
	// sweep is exact; Jacobi would need one sweep per row.
	result := matrix.gauss_seidel_solve([2.0, 7.0, 17.0], 1e-12, 10)!

	assert result.converged
	assert result.iterations == 1
	assert math.abs(result.x[0] - 1.0) < 1e-14
	assert math.abs(result.x[1] - 2.0) < 1e-14
	assert math.abs(result.x[2] - 3.0) < 1e-14
}

fn test_sor_with_unit_omega_matches_gauss_seidel() {
	matrix := iterative_test_matrix([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])!
	right_hand_side := [6.0, 10.0, 8.0]

	gauss_seidel := matrix.gauss_seidel_solve(right_hand_side, 1e-10, 50)!
	sor := matrix.successive_over_relaxation(right_hand_side, 1.0, 1e-10, 50)!

	assert gauss_seidel.converged
	assert sor.converged
	assert sor.x == gauss_seidel.x
	assert sor.iterations == gauss_seidel.iterations
	assert sor.residual_norm == gauss_seidel.residual_norm
}

fn test_stationary_methods_solve_1d_poisson_system() {
	n := 8
	mut triplet := Triplet.new[f64](n, n, 3 * n - 2)
	for row in 0 .. n {
		triplet.put(row, row, 2.0)!
		if row > 0 {
			triplet.put(row, row - 1, -1.0)!
		}
		if row + 1 < n {
			triplet.put(row, row + 1, -1.0)!
		}
	}
	matrix := triplet.to_csr()!
	exact := []f64{len: n, init: 1.0}
	right_hand_side := matrix.matvec(exact)!

	jacobi := matrix.jacobi_solve(right_hand_side, 1e-10, 20_000)!
	assert jacobi.converged
	assert vector_norm_diff(jacobi.x, exact) < 1e-7

	gauss_seidel := matrix.gauss_seidel_solve(right_hand_side, 1e-10, 5_000)!
	assert gauss_seidel.converged
	assert vector_norm_diff(gauss_seidel.x, exact) < 1e-7

	sor := matrix.successive_over_relaxation(right_hand_side, 1.5, 1e-10, 2_000)!
	assert sor.converged
	assert vector_norm_diff(sor.x, exact) < 1e-7
}

fn test_stationary_methods_solve_2d_laplacian_system() {
	grid := 4
	n := grid * grid
	mut triplet := Triplet.new[f64](n, n, 5 * n)
	for row in 0 .. grid {
		for column in 0 .. grid {
			index := row * grid + column
			triplet.put(index, index, 4.0)!
			if row > 0 {
				triplet.put(index, index - grid, -1.0)!
			}
			if row + 1 < grid {
				triplet.put(index, index + grid, -1.0)!
			}
			if column > 0 {
				triplet.put(index, index - 1, -1.0)!
			}
			if column + 1 < grid {
				triplet.put(index, index + 1, -1.0)!
			}
		}
	}
	matrix := triplet.to_csr()!
	mut exact := []f64{len: n}
	for index in 0 .. n {
		exact[index] = f64(index + 1)
	}
	right_hand_side := matrix.matvec(exact)!

	gauss_seidel := matrix.gauss_seidel_solve(right_hand_side, 1e-10, 20_000)!
	assert gauss_seidel.converged
	assert vector_norm_diff(gauss_seidel.x, exact) < 1e-8

	sor := matrix.successive_over_relaxation(right_hand_side, 1.5, 1e-10, 5_000)!
	assert sor.converged
	assert vector_norm_diff(sor.x, exact) < 1e-8
}

fn test_stationary_methods_zero_rhs_converge_without_iterations() {
	matrix := iterative_test_matrix([[2.0, 1.0], [1.0, 3.0]])!

	for result in [
		matrix.jacobi_solve([0.0, 0.0], 1e-8, 5)!,
		matrix.gauss_seidel_solve([0.0, 0.0], 1e-8, 5)!,
		matrix.successive_over_relaxation([0.0, 0.0], 1.0, 1e-8, 5)!,
	] {
		assert result.converged
		assert result.iterations == 0
		assert result.residual_norm == 0.0
		assert result.x == [0.0, 0.0]
	}
}

fn test_empty_system_converges_without_iterations() {
	empty := Triplet.new[f64](0, 0, 0).to_csr()!

	jacobi := empty.jacobi_solve([], 1e-8, 5)!
	assert jacobi.converged
	assert jacobi.iterations == 0
	assert jacobi.x == []

	gauss_seidel := empty.gauss_seidel_solve([], 1e-8, 5)!
	assert gauss_seidel.converged

	sor := empty.successive_over_relaxation([], 1.0, 1e-8, 5)!
	assert sor.converged
}

fn test_stationary_methods_report_nonconvergence_at_iteration_limit() {
	matrix := iterative_test_matrix([[2.0, 1.0], [1.0, 2.0]])!
	right_hand_side := [3.0, 3.0]

	result := matrix.jacobi_solve(right_hand_side, 1e-14, 1)!

	assert !result.converged
	assert result.iterations == 1
	assert result.residual_norm > 0.0
	product := matrix.matvec(result.x)!
	expected := [right_hand_side[0] - product[0], right_hand_side[1] - product[1]]
	assert math.abs(result.residual_norm - vector_norm(expected)) < 1e-14
}

fn test_jacobi_solve_reports_divergence_through_residual() {
	matrix := iterative_test_matrix([[1.0, 2.0], [2.0, 1.0]])!
	right_hand_side := [3.0, 3.0]

	result := matrix.jacobi_solve(right_hand_side, 1e-12, 4)!

	assert !result.converged
	assert result.residual_norm > vector_norm(right_hand_side)
}

fn test_jacobi_solve_rejects_non_square_matrix() {
	matrix := iterative_test_matrix([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]])!

	if _ := matrix.jacobi_solve([1.0, 1.0], 1e-8, 5) {
		assert false, 'expected a non-square matrix to be rejected'
	}
}

fn test_jacobi_solve_rejects_wrong_rhs_length() {
	matrix := iterative_test_matrix([[2.0, 0.0], [0.0, 2.0]])!

	if _ := matrix.jacobi_solve([1.0], 1e-8, 5) {
		assert false, 'expected a mismatched right-hand side to be rejected'
	}
}

fn test_gauss_seidel_solve_rejects_missing_diagonal() {
	matrix := iterative_test_matrix([[1.0, 1.0], [0.0, 0.0]])!

	if _ := matrix.gauss_seidel_solve([1.0, 1.0], 1e-8, 5) {
		assert false, 'expected a row without a diagonal entry to be rejected'
	}
}

fn test_jacobi_solve_rejects_zero_diagonal() {
	matrix := iterative_test_matrix([[1.0, 1.0], [1.0, 0.0]])!

	if _ := matrix.jacobi_solve([1.0, 1.0], 1e-8, 5) {
		assert false, 'expected a zero diagonal entry to be rejected'
	}
}

fn test_jacobi_solve_rejects_non_finite_rhs_and_matrix() {
	matrix := iterative_test_matrix([[2.0, 0.0], [0.0, 2.0]])!
	if _ := matrix.jacobi_solve([1.0, math.inf(1)], 1e-8, 5) {
		assert false, 'expected a non-finite right-hand side to be rejected'
	}

	mut triplet := Triplet.new[f64](2, 2, 2)
	triplet.put(0, 0, math.nan())!
	triplet.put(1, 1, 1.0)!
	if _ := triplet.to_csr()!.jacobi_solve([1.0, 1.0], 1e-8, 5) {
		assert false, 'expected non-finite matrix values to be rejected'
	}
}

fn test_stationary_methods_reject_invalid_tolerance_and_iteration_limit() {
	matrix := iterative_test_matrix([[2.0, 0.0], [0.0, 2.0]])!

	if _ := matrix.jacobi_solve([1.0, 1.0], 0.0, 5) {
		assert false, 'expected a zero tolerance to be rejected'
	}
	if _ := matrix.gauss_seidel_solve([1.0, 1.0], math.nan(), 5) {
		assert false, 'expected a NaN tolerance to be rejected'
	}
	if _ := matrix.jacobi_solve([1.0, 1.0], 1e-8, 0) {
		assert false, 'expected a zero iteration limit to be rejected'
	}
}

fn test_successive_over_relaxation_rejects_invalid_omega() {
	matrix := iterative_test_matrix([[2.0, 0.0], [0.0, 2.0]])!

	for omega in [0.0, -0.5, math.nan(), math.inf(1)] {
		if _ := matrix.successive_over_relaxation([1.0, 1.0], omega, 1e-8, 5) {
			assert false, 'expected omega=${omega} to be rejected'
		}
	}
}
