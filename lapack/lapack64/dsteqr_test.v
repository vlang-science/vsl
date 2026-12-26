module lapack64

import math
import vsl.blas

// make_test_symmetric builds a deterministic symmetric matrix with a controlled
// spectrum: each block of three columns shares an eigenvalue (-3, 1, 2),
// conjugated by five Householder reflections.
fn make_test_symmetric(n int, seed i64) []f64 {
	mut a := []f64{len: n * n}
	for i in 0 .. n {
		lambda := if i < n / 3 {
			-3.0
		} else if i < 2 * n / 3 {
			1.0
		} else {
			2.0
		}
		a[i * n + i] = lambda
	}
	mut s := seed
	for _ in 0 .. 5 {
		mut v := []f64{len: n}
		for i in 0 .. n {
			s = s * 6364136223846793005 + 1442695040888963407
			v[i] = f64((s >> 11) & ((1 << 53) - 1)) / f64(1 << 53) - 0.5
		}
		vv := blas.ddot(n, v, 1, v, 1)
		mut hva := []f64{len: n * n}
		for i in 0 .. n {
			for j in 0 .. n {
				mut sum := f64(0)
				for l in 0 .. n {
					sum += (if i == l { 1.0 } else { 0.0 } - 2.0 * v[i] * v[l] / vv) * a[l * n + j]
				}
				hva[i * n + j] = sum
			}
		}
		for i in 0 .. n {
			for j in 0 .. n {
				mut sum := f64(0)
				for l in 0 .. n {
					sum += hva[i * n + l] * (if l == j { 1.0 } else { 0.0 } -
						2.0 * v[l] * v[j] / vv)
				}
				a[i * n + j] = sum
			}
		}
		for i in 0 .. n {
			for j in i + 1 .. n {
				avg := 0.5 * (a[i * n + j] + a[j * n + i])
				a[i * n + j] = avg
				a[j * n + i] = avg
			}
		}
	}
	return a
}

fn assert_eigenpairs(name string, n int, a []f64, lda int, z []f64, ldz int, w []f64) {
	mut anorm := f64(0)
	for i in 0 .. n {
		for j in 0 .. n {
			anorm += math.abs(a[i * lda + j])
		}
	}
	mut residual := f64(0)
	mut ortho := f64(0)
	for j in 0 .. n {
		for i in 0 .. n {
			mut az := f64(0)
			for k in 0 .. n {
				az += a[i * lda + k] * z[k * ldz + j]
			}
			az -= w[j] * z[i * ldz + j]
			residual += az * az

			mut ztz := f64(0)
			for k in 0 .. n {
				ztz += z[k * ldz + i] * z[k * ldz + j]
			}
			if i == j {
				ztz -= 1
			}
			ortho = math.max(ortho, math.abs(ztz))
		}
	}
	residual = math.sqrt(residual) / anorm
	assert residual < 1e-10, '${name}: eigenpair residual ${residual} exceeds 1e-10'
	assert ortho < 1e-10, '${name}: eigenvector orthogonality error ${ortho} exceeds 1e-10'
	for i in 1 .. n {
		assert w[i - 1] <= w[i], '${name}: eigenvalues are not sorted'
	}
}

// The rotation kernel is the hot path of dsteqr: verify both traversal orders
// against the explicit Givens update, including identity rotations and
// non-contiguous plane indices.
fn test_dsteqr_rot_rows_matches_givens() {
	n := 8
	mut c := [1.0, 0.8, 0.6, -0.5, 1.0, 0.3, 0.9]
	mut s := [0.0, 0.6, -0.8, 0.8660254037844386, 0.0, -0.9539392014169457, 0.4358898943540673]
	mut work := []f64{len: 2 * n}
	for j in 0 .. n - 1 {
		work[j] = c[j]
		work[n - 1 + j] = s[j]
	}
	for forward in [false, true] {
		mut zt := []f64{len: n * n}
		for row in 0 .. n {
			for col in 0 .. n {
				zt[row * n + col] = f64(row * 11 + col + 1) * 0.125
			}
		}
		lo := 2
		mm := 5
		dsteqr_rot_rows(n, mm, lo, forward, mut zt, work)
		mut expected := []f64{len: n * n}
		for row in 0 .. n {
			for col in 0 .. n {
				expected[row * n + col] = f64(row * 11 + col + 1) * 0.125
			}
		}
		if forward {
			for j := lo; j < lo + mm - 1; j++ {
				for i in 0 .. n {
					t1 := expected[(j + 1) * n + i]
					t2 := expected[j * n + i]
					expected[(j + 1) * n + i] = c[j] * t1 - s[j] * t2
					expected[j * n + i] = s[j] * t1 + c[j] * t2
				}
			}
		} else {
			for j := lo + mm - 2; j >= lo; j-- {
				for i in 0 .. n {
					t1 := expected[(j + 1) * n + i]
					t2 := expected[j * n + i]
					expected[(j + 1) * n + i] = c[j] * t1 - s[j] * t2
					expected[j * n + i] = s[j] * t1 + c[j] * t2
				}
			}
		}
		for i in 0 .. n * n {
			assert math.abs(zt[i] - expected[i]) < 1e-13, 'dsteqr_rot_rows mismatch at ${i}'
		}
	}
}

// dsteqr with padded leading dimension exercises the transposed eigenvector
// path end to end, including ascending eigenvalue/eigenvector permutation.
fn test_dsteqr_ev_orig_padded_ldz() {
	n := 30
	ldz := n + 5
	a := make_test_symmetric(n, 99)
	mut t := a.clone()
	mut d := []f64{len: n}
	mut e := []f64{len: n - 1}
	mut tau := []f64{len: n - 1}
	mut work := []f64{len: n}
	dsytrd(blas.Uplo.upper, n, mut t, n, mut d, mut e, mut tau, mut work, work.len)
	mut q := t.clone()
	dorgtr(blas.Uplo.upper, n, mut q, n, tau, mut work, work.len)
	mut z := []f64{len: (n - 1) * ldz + n}
	for i in 0 .. n {
		for j in 0 .. n {
			z[i * ldz + j] = q[i * n + j]
		}
	}
	mut w := d.clone()
	mut e2 := e.clone()
	mut sw := []f64{len: 2 * n}
	assert dsteqr(.ev_orig, n, mut w, mut e2, mut z, ldz, mut sw), 'dsteqr failed to converge'
	assert_eigenpairs('dsteqr padded ldz', n, a, n, z, ldz, w)
}

fn test_dsyev_repeated_indefinite_spectrum() {
	for uplo in [blas.Uplo.upper, blas.Uplo.lower] {
		for n in [9, 24, 60] {
			a := make_test_symmetric(n, 17 + i64(n))
			mut z := a.clone()
			mut w := []f64{len: n}
			mut work := []f64{len: math.max(1, 3 * n - 1)}
			dsyev(.ev_compute, uplo, n, mut z, n, mut w, mut work, work.len)
			assert_eigenpairs('dsyev repeated n=${n} ${uplo}', n, a, n, z, n, w)
		}
	}
}
