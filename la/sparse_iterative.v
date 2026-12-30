module la

import math

// StationaryResult contains the approximate solution of a stationary
// iteration and its convergence diagnostics.
pub struct StationaryResult {
pub:
	// approximate solution vector
	x []f64
	// number of completed sweeps
	iterations int
	// true residual norm ||b - A*x|| after the last sweep
	residual_norm f64
	// whether the relative residual target was met
	converged bool
}

// StationaryMethod selects the sweep performed by stationary_solve.
enum StationaryMethod {
	jacobi
	gauss_seidel
	sor
}

// jacobi_solve solves A*x=b with the Jacobi iteration for a square CSR matrix.
// The initial guess is zero and the stopping target is the relative residual
// ||b - A*x|| <= tolerance * ||b||. A result with converged=false reports the
// true residual when max_iterations is reached without meeting the target.
// It returns an error for a non-square matrix, a mismatched or non-finite
// right-hand side, non-finite matrix values, an invalid tolerance or iteration
// limit, a missing or zero diagonal entry, and a non-finite iterate or
// residual. Jacobi can diverge for matrices that are not diagonally dominant;
// divergence is reported through the result residual while it remains finite.
pub fn (a &CSRMatrix[f64]) jacobi_solve(b []f64, tolerance f64, max_iterations int) !StationaryResult {
	return stationary_solve(a, b, tolerance, max_iterations, .jacobi, 1.0)
}

// gauss_seidel_solve solves A*x=b with the Gauss-Seidel iteration for a square
// CSR matrix. It uses the latest updated entries within each sweep, a zero
// initial guess, and the same relative residual target and true-residual
// reporting as jacobi_solve. It returns an error under the same invalid-input,
// zero-diagonal, and non-finite conditions. Gauss-Seidel can diverge for some
// matrices; a finite divergent residual is reported in a non-converged result.
pub fn (a &CSRMatrix[f64]) gauss_seidel_solve(b []f64, tolerance f64, max_iterations int) !StationaryResult {
	return stationary_solve(a, b, tolerance, max_iterations, .gauss_seidel, 1.0)
}

// successive_over_relaxation solves A*x=b with the successive over-relaxation
// (SOR) iteration for a square CSR matrix. omega is the relaxation factor:
// omega == 1 is exactly the Gauss-Seidel update, and 0 < omega < 2 is required
// for convergence on symmetric positive-definite systems. Values outside that
// range are accepted while finite and positive, but can diverge. It otherwise
// shares the initial guess, stopping target, result fields, and failure modes
// of jacobi_solve; omega must be finite and positive.
pub fn (a &CSRMatrix[f64]) successive_over_relaxation(b []f64, omega f64, tolerance f64, max_iterations int) !StationaryResult {
	if !math.is_finite(omega) || omega <= 0.0 {
		return error('successive_over_relaxation omega must be finite and positive')
	}
	return stationary_solve(a, b, tolerance, max_iterations, .sor, omega)
}

fn stationary_method_name(method StationaryMethod) string {
	return match method {
		.jacobi { 'jacobi_solve' }
		.gauss_seidel { 'gauss_seidel_solve' }
		.sor { 'successive_over_relaxation' }
	}
}

@[direct_array_access]
fn stationary_solve(a &CSRMatrix[f64], b []f64, tolerance f64, max_iterations int, method StationaryMethod, omega f64) !StationaryResult {
	name := stationary_method_name(method)
	if a.m != a.n {
		return error('${name} requires a square matrix, got ${a.m}x${a.n}')
	}
	if b.len != a.n {
		return error('${name} right-hand side length ${b.len} does not match matrix size ${a.n}')
	}
	if !math.is_finite(tolerance) || tolerance <= 0.0 {
		return error('${name} tolerance must be finite and positive')
	}
	if max_iterations <= 0 {
		return error('${name} maximum iterations must be positive')
	}
	for value in b {
		if !math.is_finite(value) {
			return error('${name} right-hand side must contain only finite values')
		}
	}
	for value in a.x {
		if !math.is_finite(value) {
			return error('${name} matrix values must be finite')
		}
	}
	diagonal := stationary_diagonal(a, name)!

	mut x := []f64{len: a.n}
	mut product := []f64{len: a.n}
	mut residual := b.clone()
	mut residual_norm := stationary_norm(residual)!
	target := tolerance * residual_norm
	if !math.is_finite(target) {
		return error('${name} residual tolerance overflowed')
	}
	if residual_norm <= target {
		return StationaryResult{
			x:             x
			iterations:    0
			residual_norm: residual_norm
			converged:     true
		}
	}

	mut next := if method == .jacobi { []f64{len: a.n} } else { []f64{} }
	for iteration in 0 .. max_iterations {
		match method {
			.jacobi {
				for row in 0 .. a.n {
					mut sum := b[row]
					for k in a.p[row] .. a.p[row + 1] {
						if a.j[k] != row {
							sum -= a.x[k] * x[a.j[k]]
						}
					}
					next_val := sum / diagonal[row]
					if !math.is_finite(next_val) {
						return error('${name} iterate became non-finite')
					}
					next[row] = next_val
				}
				for row in 0 .. a.n {
					x[row] = next[row]
				}
			}
			.gauss_seidel, .sor {
				for row in 0 .. a.n {
					mut sum := b[row]
					for k in a.p[row] .. a.p[row + 1] {
						column := a.j[k]
						if column != row {
							sum -= a.x[k] * x[column]
						}
					}
					sweep := sum / diagonal[row]
					if method == .sor {
						x[row] = (1.0 - omega) * x[row] + omega * sweep
					} else {
						x[row] = sweep
					}
					if !math.is_finite(x[row]) {
						return error('${name} iterate became non-finite')
					}
				}
			}
		}
		a.matvec_into_unchecked(x, mut product)
		for index in 0 .. a.n {
			residual[index] = b[index] - product[index]
		}
		residual_norm = stationary_norm(residual)!
		if residual_norm <= target {
			return StationaryResult{
				x:             x
				iterations:    iteration + 1
				residual_norm: residual_norm
				converged:     true
			}
		}
	}
	return StationaryResult{
		x:             x
		iterations:    max_iterations
		residual_norm: residual_norm
		converged:     false
	}
}

// stationary_diagonal returns the summed diagonal of a square CSR matrix and
// rejects a row without a stored diagonal entry, a non-finite diagonal, or a
// zero diagonal (a breakdown for every stationary sweep).
fn stationary_diagonal(a &CSRMatrix[f64], method string) ![]f64 {
	mut diagonal := []f64{len: a.n}
	mut found := []bool{len: a.n}
	for row in 0 .. a.n {
		for k in a.p[row] .. a.p[row + 1] {
			if a.j[k] == row {
				diagonal[row] += a.x[k]
				found[row] = true
			}
		}
		if !found[row] || !math.is_finite(diagonal[row]) || diagonal[row] == 0.0 {
			return error('${method} requires a finite nonzero diagonal entry in every row')
		}
	}
	return diagonal
}

fn stationary_norm(vector []f64) !f64 {
	mut length := 0.0
	for value in vector {
		if !math.is_finite(value) {
			return error('stationary iteration produced a non-finite residual')
		}
		length = stable_hypot(length, value)
		if !math.is_finite(length) {
			return error('stationary iteration residual norm became non-finite')
		}
	}
	return length
}
