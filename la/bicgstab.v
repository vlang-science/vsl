module la

import math

// BiCGSTABResult contains the approximate solution and convergence diagnostics.
pub struct BiCGSTABResult {
pub:
	x             []f64
	iterations    int
	residual_norm f64
	converged     bool
	breakdown     bool
}

// bicgstab solves a square CSR system with the BiCGSTAB iterative method.
// The initial guess is zero; a non-converged result reports the true residual.
pub fn (a &CSRMatrix[f64]) bicgstab(b []f64, tolerance f64, max_iterations int) !BiCGSTABResult {
	return bicgstab_impl(a, b, tolerance, max_iterations, [])
}

// preconditioned_bicgstab solves a square CSR system using right Jacobi
// preconditioning. Its diagonal entries must be finite and nonzero.
pub fn (a &CSRMatrix[f64]) preconditioned_bicgstab(b []f64, tolerance f64, max_iterations int) !BiCGSTABResult {
	diagonal := right_jacobi_preconditioner(a, 'preconditioned_bicgstab')!
	return bicgstab_impl(a, b, tolerance, max_iterations, diagonal)
}

@[direct_array_access]
fn bicgstab_impl(a &CSRMatrix[f64], b []f64, tolerance f64, max_iterations int, diagonal []f64) !BiCGSTABResult {
	if a.m != a.n {
		return error('bicgstab requires a square matrix, got ${a.m}x${a.n}')
	}
	if b.len != a.n {
		return error('bicgstab right-hand side length ${b.len} does not match matrix size ${a.n}')
	}
	if !math.is_finite(tolerance) || tolerance <= 0.0 {
		return error('bicgstab tolerance must be finite and positive')
	}
	if max_iterations <= 0 {
		return error('bicgstab maximum iterations must be positive')
	}
	if !all_finite_f64(b) {
		return error('bicgstab right-hand side must contain only finite values')
	}
	if !all_finite_f64(a.x) {
		return error('bicgstab matrix values must be finite')
	}

	n := a.n
	unpreconditioned := diagonal.len == 0
	mut x := []f64{len: n}
	mut r := b.clone()
	mut r_hat := b.clone()
	mut p := []f64{len: n}
	mut v := []f64{len: n}
	mut s := []f64{len: n}
	mut t := []f64{len: n}
	mut true_residual := []f64{len: n}
	mut p_dir := if unpreconditioned { []f64{} } else { []f64{len: n} }
	mut s_dir := if unpreconditioned { []f64{} } else { []f64{len: n} }

	norm_b := stable_vector_norm(b)!
	target := tolerance * norm_b
	if !math.is_finite(target) {
		return error('bicgstab residual tolerance overflowed')
	}
	if norm_b <= target {
		return bicgstab_result(x, 0, norm_b, target, false)
	}

	mut previous_rho := 1.0
	mut alpha := 1.0
	mut omega := 1.0
	for iteration in 0 .. max_iterations {
		rho := vector_dot(r_hat, r)
		if !math.is_finite(rho) {
			return error('bicgstab shadow residual product became non-finite')
		}
		if rho == 0.0 {
			return bicgstab_finish_into(a, b, x, mut true_residual, iteration, target, true)
		}
		beta := (rho / previous_rho) * (alpha / omega)
		if !math.is_finite(beta) {
			return error('bicgstab step coefficient became non-finite')
		}
		for i in 0 .. n {
			pi := r[i] + beta * (p[i] - omega * v[i])
			if !sparse_is_finite(pi) {
				return error('bicgstab search direction became non-finite')
			}
			p[i] = pi
		}
		if !unpreconditioned {
			apply_right_jacobi_preconditioner_into(p, diagonal, mut p_dir, 'preconditioned_bicgstab')!
		}
		p_active := if unpreconditioned { p } else { p_dir }
		a.matvec_into_unchecked(p_active, mut v)
		if !all_finite_f64(v) {
			return error('bicgstab matrix product became non-finite')
		}
		denominator := vector_dot(r_hat, v)
		if !math.is_finite(denominator) {
			return error('bicgstab alpha denominator became non-finite')
		}
		if denominator == 0.0 {
			return bicgstab_finish_into(a, b, x, mut true_residual, iteration, target, true)
		}
		alpha = rho / denominator
		if !math.is_finite(alpha) {
			return error('bicgstab alpha became non-finite')
		}
		for i in 0 .. n {
			si := r[i] - alpha * v[i]
			if !sparse_is_finite(si) {
				return error('bicgstab intermediate residual became non-finite')
			}
			s[i] = si
		}
		s_norm := stable_vector_norm(s)!
		if s_norm <= target {
			for i in 0 .. n {
				x[i] += alpha * p_active[i]
			}
			true_residual_norm := bicgstab_true_residual_into(a, b, x, mut true_residual)!
			if true_residual_norm <= target {
				return bicgstab_result(x, iteration + 1, true_residual_norm, target, false)
			}
			for i in 0 .. n {
				r[i] = true_residual[i]
				r_hat[i] = true_residual[i]
				p[i] = 0.0
				v[i] = 0.0
			}
			previous_rho = 1.0
			alpha = 1.0
			omega = 1.0
			continue
		}

		if !unpreconditioned {
			apply_right_jacobi_preconditioner_into(s, diagonal, mut s_dir, 'preconditioned_bicgstab')!
		}
		s_active := if unpreconditioned { s } else { s_dir }
		a.matvec_into_unchecked(s_active, mut t)
		if !all_finite_f64(t) {
			return error('bicgstab second matrix product became non-finite')
		}
		t_squared := vector_dot(t, t)
		if !math.is_finite(t_squared) {
			return error('bicgstab second matrix product norm became non-finite')
		}
		if t_squared == 0.0 {
			for i in 0 .. n {
				x[i] += alpha * p_active[i]
			}
			return bicgstab_finish_into(a, b, x, mut true_residual, iteration + 1, target, true)
		}
		omega = vector_dot(t, s) / t_squared
		if !math.is_finite(omega) {
			return error('bicgstab omega became non-finite')
		}
		if omega == 0.0 {
			for i in 0 .. n {
				x[i] += alpha * p_active[i]
			}
			return bicgstab_finish_into(a, b, x, mut true_residual, iteration + 1, target, true)
		}
		for i in 0 .. n {
			xi := x[i] + alpha * p_active[i] + omega * s_active[i]
			ri := s[i] - omega * t[i]
			if !sparse_is_finite(xi) || !sparse_is_finite(ri) {
				return error('bicgstab solution or residual became non-finite')
			}
			x[i] = xi
			r[i] = ri
		}
		residual_norm := stable_vector_norm(r)!
		if residual_norm <= target {
			true_residual_norm := bicgstab_true_residual_into(a, b, x, mut true_residual)!
			if true_residual_norm <= target {
				return bicgstab_result(x, iteration + 1, true_residual_norm, target, false)
			}
			for i in 0 .. n {
				r[i] = true_residual[i]
				r_hat[i] = true_residual[i]
				p[i] = 0.0
				v[i] = 0.0
			}
			previous_rho = 1.0
			alpha = 1.0
			omega = 1.0
			continue
		}
		previous_rho = rho
	}
	return bicgstab_finish_into(a, b, x, mut true_residual, max_iterations, target, false)
}

@[direct_array_access]
fn bicgstab_true_residual_into(a &CSRMatrix[f64], b []f64, x []f64, mut residual []f64) !f64 {
	a.matvec_into_unchecked(x, mut residual)
	for i in 0 .. b.len {
		residual[i] = b[i] - residual[i]
	}
	return stable_vector_norm(residual)
}

fn bicgstab_result(x []f64, iterations int, residual_norm f64, target f64, breakdown bool) BiCGSTABResult {
	converged := residual_norm <= target
	return BiCGSTABResult{
		x:             x
		iterations:    iterations
		residual_norm: residual_norm
		converged:     converged
		breakdown:     breakdown && !converged
	}
}

fn bicgstab_finish_into(a &CSRMatrix[f64], b []f64, x []f64, mut residual []f64, iterations int, target f64, breakdown bool) !BiCGSTABResult {
	residual_norm := bicgstab_true_residual_into(a, b, x, mut residual)!
	return bicgstab_result(x, iterations, residual_norm, target, breakdown)
}
