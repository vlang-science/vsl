module lapack64

#flag @VMODROOT/dgesv_avx2.c

fn C.vsl_lapack_dgetrf_rm_avx2(m i32, n i32, a &f64, lda i32, ipiv voidptr, one_based i32, abort_on_singular i32, out_info &i32) i32

fn C.vsl_lapack_dgetrs_rm_no_trans_avx2(n i32, nrhs i32, a &f64, lda i32, ipiv voidptr, one_based i32, b &f64, ldb i32) i32

fn C.vsl_lapack_dgesv_rm_avx2(n i32, nrhs i32, a &f64, lda i32, ipiv voidptr, one_based i32, b &f64, ldb i32, out_info &i32) i32

// dgesv_rm_avx2 solves A * X = B in place for row-major A and B using the
// recursive AVX2+FMA LU factorization and triangular solve kernels.
// Returns (true, info) when handled by AVX2+FMA, or (false, 0) to fall back.
pub fn dgesv_rm_avx2(n int, nrhs int, mut a []f64, lda int, mut ipiv []int, one_based bool, mut b []f64, ldb int) (bool, int) {
	if n == 0 {
		return true, 0
	}
	if sizeof(int) != sizeof(voidptr) {
		return false, 0
	}
	mut info := i32(0)
	one_flag := if one_based { i32(1) } else { i32(0) }
	b_ptr := if nrhs > 0 { unsafe { &b[0] } } else { unsafe { &f64(0) } }
	handled := unsafe {
		C.vsl_lapack_dgesv_rm_avx2(i32(n), i32(nrhs), &a[0], i32(lda), voidptr(&ipiv[0]),
			one_flag, b_ptr, i32(ldb), &info)
	}
	return handled != 0, int(info)
}
