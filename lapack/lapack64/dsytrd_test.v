module lapack64

import math
import vsl.blas

// Deterministic pseudo-random symmetric matrix stored in the triangle given by
// uplo (row-major, row stride n). A fixed LCG keeps the cases reproducible.
fn sym_test_matrix(n int, uplo blas.Uplo, seed i64) []f64 {
	mut a := []f64{len: n * n}
	mut state := seed
	for col in 0 .. n {
		for row in 0 .. n {
			if uplo == .upper && row > col {
				continue
			}
			if uplo == .lower && row < col {
				continue
			}
			state = (state * 6364136223846793005 + 1442695040888963407) & 0x7fffffffffffffff
			mut val := f64(state % 2001) / 500.0 - 2.0
			if row == col {
				val += f64(n)
			}
			a[row * n + col] = val
		}
	}
	return a
}

fn sym_matrix_norm(n int, a []f64) f64 {
	mut norm := f64(0)
	for i in 0 .. n {
		for j in 0 .. n {
			norm = math.max(norm, math.abs(a[i * n + j]))
		}
	}
	return norm
}

fn full_symmetric(n int, a []f64, uplo blas.Uplo) []f64 {
	mut full := []f64{len: n * n}
	for i in 0 .. n {
		for j in 0 .. n {
			full[i * n + j] = if uplo == .upper {
				a[math.min(i, j) * n + math.max(i, j)]
			} else {
				a[math.max(i, j) * n + math.min(i, j)]
			}
		}
	}
	return full
}

fn eigen_residual(n int, full []f64, a []f64, w []f64) f64 {
	mut residual := f64(0)
	for i in 0 .. n {
		for j in 0 .. n {
			mut av := f64(0)
			for k in 0 .. n {
				av += full[i * n + k] * a[k * n + j]
			}
			residual = math.max(residual, math.abs(av - a[i * n + j] * w[j]))
		}
	}
	anrm := sym_matrix_norm(n, full)
	if anrm == 0 {
		return residual
	}
	return residual / anrm
}

fn orthogonality_error(n int, q []f64) f64 {
	mut err := f64(0)
	for i in 0 .. n {
		for j in 0 .. n {
			mut dot := f64(0)
			for k in 0 .. n {
				dot += q[k * n + i] * q[k * n + j]
			}
			mut expected := f64(0)
			if i == j {
				expected = 1
			}
			err = math.max(err, math.abs(dot - expected))
		}
	}
	return err
}

fn dsytrd_eigenvalues(uplo blas.Uplo, n int, a []f64, lwork int) []f64 {
	mut mat := a.clone()
	mut d := []f64{len: math.max(1, n)}
	mut e := []f64{len: math.max(1, n - 1)}
	mut tau := []f64{len: math.max(1, n - 1)}
	mut work := []f64{len: math.max(1, lwork)}
	dsytrd(uplo, n, mut mat, n, mut d, mut e, mut tau, mut work, lwork)
	if !dsterf(n, mut d, mut e) {
		assert false, 'dsterf failed'
	}
	return d[..n]
}

fn dsyev_eigenpairs(uplo blas.Uplo, n int, a []f64, lwork int) ([]f64, []f64) {
	mut mat := a.clone()
	mut w := []f64{len: math.max(1, n)}
	mut work := []f64{len: math.max(1, lwork)}
	dsyev(.ev_compute, uplo, n, mut mat, n, mut w, mut work, lwork)
	return w[..n], mat
}

// Regression: the blocked upper dsytrd path used a[i*lda..] instead of a[i..]
// for the dsyr2k rank-2k update, panicking on the slice bound (n >= 65) or
// silently reducing the wrong submatrix (n = 33, 64).
fn test_dsytrd_upper_optimal_workspace_no_panic() {
	n := 96
	a := sym_test_matrix(n, .upper, 17)
	want := dsytrd_eigenvalues(.lower, n, full_symmetric(n, a, .upper), 1)
	got := dsytrd_eigenvalues(.upper, n, a, 34 * n)
	for i in 0 .. n {
		assert math.abs(got[i] - want[i]) < 1e-10, 'blocked upper eigenvalues differ at ${i}: ${got[i]} vs ${want[i]}'
	}
}

fn test_dsytrd_blocked_matches_unblocked() {
	for n in [1, 2, 3, 17, 33, 64, 129, 200] {
		for uplo in [blas.Uplo.upper, blas.Uplo.lower] {
			a := sym_test_matrix(n, uplo, 42 + i64(n))
			want := dsytrd_eigenvalues(uplo, n, a, 1)
			got := dsytrd_eigenvalues(uplo, n, a, 34 * n)
			for i in 0 .. n {
				assert math.abs(got[i] - want[i]) < 1e-9, 'n=${n} uplo=${uplo} eigenvalue ${i} differs: ${got[i]} vs ${want[i]}'
			}
		}
	}
}

fn test_dsyev_blocked_eigenpairs_upper_lower() {
	for n in [1, 2, 3, 17, 33, 64, 129, 200] {
		for uplo in [blas.Uplo.upper, blas.Uplo.lower] {
			a := sym_test_matrix(n, uplo, 99 + i64(n))
			full := full_symmetric(n, a, uplo)
			w, q := dsyev_eigenpairs(uplo, n, a, 34 * n)
			for i in 1 .. n {
				assert w[i - 1] <= w[i] + 1e-12, 'eigenvalues not sorted (n=${n}, uplo=${uplo})'
			}
			res := eigen_residual(n, full, q, w)
			assert res < 1e-12, 'n=${n} uplo=${uplo} eigen residual ${res}'
			orth := orthogonality_error(n, q)
			assert orth < 1e-12, 'n=${n} uplo=${uplo} orthogonality ${orth}'
		}
	}
}

fn test_dsyev_minimal_workspace_eigenpairs_upper_lower() {
	for n in [1, 2, 3, 17, 33, 64, 129, 200] {
		for uplo in [blas.Uplo.upper, blas.Uplo.lower] {
			a := sym_test_matrix(n, uplo, 99 + i64(n))
			full := full_symmetric(n, a, uplo)
			w, q := dsyev_eigenpairs(uplo, n, a, 3 * n - 1)
			res := eigen_residual(n, full, q, w)
			assert res < 1e-12, 'n=${n} uplo=${uplo} minimal-workspace eigen residual ${res}'
			orth := orthogonality_error(n, q)
			assert orth < 1e-12, 'n=${n} uplo=${uplo} minimal-workspace orthogonality ${orth}'
		}
	}
}

// Singular and repeated-eigenvalue spectra must survive the blocked path.
fn test_dsytrd_blocked_singular_and_repeated_eigenvalues() {
	for n in [17, 64, 129] {
		for uplo in [blas.Uplo.upper, blas.Uplo.lower] {
			mut a := []f64{len: n * n}
			// Rank-deficient matrix with repeated eigenvalues: B Bᵀ where
			// B has orthogonal-ish columns and one zero row.
			for i in 0 .. n {
				for j in 0 .. n {
					mut val := f64(0)
					if i < n - 2 && j < n - 2 {
						val = if i == j { 4.0 } else { math.cos(f64(i - j) * 0.3) }
					}
					a[i * n + j] = val
				}
			}
			full := full_symmetric(n, a, uplo)
			w, q := dsyev_eigenpairs(uplo, n, a, 34 * n)
			res := eigen_residual(n, full, q, w)
			assert res < 1e-12, 'singular n=${n} uplo=${uplo} eigen residual ${res}'
			orth := orthogonality_error(n, q)
			assert orth < 1e-12, 'singular n=${n} uplo=${uplo} orthogonality ${orth}'
			mut zero_count := 0
			for i in 0 .. n {
				if math.abs(w[i]) < 1e-10 {
					zero_count++
				}
			}
			assert zero_count >= 2, 'singular n=${n} uplo=${uplo} expected >=2 zero eigenvalues, got ${zero_count}'
		}
	}
}
