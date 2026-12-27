module lapack64

import math
import vsl.blas

// dgetrf_block_size is the panel width of the blocked right-looking LU. It is
// tuned for the pure-V BLAS: wider panels make the rank-1 panel factorization
// and the triangular solve dominate, while narrower panels lose too much
// efficiency in the trailing dgemm update.
const dgetrf_block_size = 16

// dgetrf computes the LU decomposition of an m×n matrix A using partial
// pivoting with row interchanges.
//
// The matrix a is stored row-major with leading dimension lda (the row
// stride), matching la.Matrix: element (i, j) is a[i*lda + j].
//
// The LU decomposition is a factorization of A into
//
//	A = P * L * U
//
// where P is a permutation matrix, L is a lower triangular with unit diagonal
// elements (lower trapezoidal if m > n), and U is upper triangular (upper
// trapezoidal if m < n).
//
// On entry, a contains the matrix A. On return, L and U are stored in place
// into a, and P is represented by ipiv.
//
// ipiv contains a sequence of row interchanges. It indicates that row i of the
// matrix was interchanged with ipiv[i]. ipiv must have length min(m,n), and
// Dgetrf will panic otherwise. ipiv is zero-indexed.
//
// Dgetrf returns whether the matrix A is nonsingular. The LU decomposition will
// be computed regardless of the singularity of A, but the result should not be
// used to solve a system of equation.
pub fn dgetrf(m int, n int, mut a []f64, lda int, mut ipiv []int) bool {
	mn := math.min(m, n)

	if m < 0 {
		panic(m_lt0)
	}
	if n < 0 {
		panic(n_lt0)
	}
	if lda < math.max(1, n) {
		panic(bad_ld_a)
	}

	// quick return if possible
	if mn == 0 {
		return true
	}

	if a.len < (m - 1) * lda + n {
		panic(short_a)
	}
	if ipiv.len < mn {
		panic(bad_len_ipiv)
	}

	if sizeof(int) == sizeof(voidptr) {
		mut info := i32(0)
		if unsafe {
			C.vsl_lapack_dgetrf_rm_avx2(i32(m), i32(n), &a[0], i32(lda), voidptr(&ipiv[0]), 0, 0,
				&info)
		} != 0 {
			return info == 0
		}
	}

	// For m < n the trailing dgemm operands can reach past the row-major
	// minimum length, so only block when the array covers the full
	// column-major extent as well.
	if mn <= dgetrf_block_size || (m < n && a.len < (n - 1) * lda + m) {
		return dgetf2(m, n, mut a, lda, mut ipiv)
	}
	return dgetrf_blocked(m, n, mut a, lda, mut ipiv)
}

// dgetrf_blocked is the right-looking blocked LU used by dgetrf. It factors
// the leading min(m,n) columns in panels of dgetrf_block_size and updates the
// trailing submatrix with level-3 BLAS.
fn dgetrf_blocked(m int, n int, mut a []f64, lda int, mut ipiv []int) bool {
	mn := math.min(m, n)
	nb := dgetrf_block_size
	mut ok := true

	for j := 0; j < mn; j += nb {
		jb := math.min(mn - j, nb)

		// Factor the panel columns j..j+jb-1 with partial pivoting.
		mut panel_ipiv := unsafe { ipiv[j..j + jb] }
		if !dgetf2(m - j, jb, mut a[j * lda + j..], lda, mut panel_ipiv) {
			ok = false
		}
		// Convert panel-relative pivot indices to absolute row indices.
		for i := j; i < j + jb; i++ {
			ipiv[i] += j
		}

		// Apply the panel interchanges to the columns already factored.
		if j > 0 {
			mut left_ipiv := unsafe { ipiv[..j + jb] }
			dlaswp(j, mut a, lda, j, j + jb - 1, mut left_ipiv, 1)
		}
		if j + jb >= n {
			continue
		}

		// Apply the panel interchanges to the trailing columns.
		mut trail_ipiv := unsafe { ipiv[..j + jb] }
		mut trail_a := unsafe { a[j + jb..] }
		dlaswp(n - j - jb, mut trail_a, lda, j, j + jb - 1, mut trail_ipiv, 1)

		// Compute the block row of U: U12 = inv(L11) * A12.
		mut a12 := unsafe { a[j * lda + j + jb..] }
		blas.dtrsm(.left, .lower, .no_trans, .unit, jb, n - j - jb, 1, a[j * lda + j..], lda,
			mut a12, lda)

		if j + jb < m {
			// Update the trailing submatrix: A22 -= L21 * U12.
			mut c := unsafe { a[(j + jb) * lda + j + jb..] }
			blas.dgemm(.no_trans, .no_trans, m - j - jb, n - j - jb, jb, -1, a[(j + jb) * lda +
				j..], lda, a[j * lda + j + jb..], lda, 1, mut c, lda)
		}
	}

	return ok
}
