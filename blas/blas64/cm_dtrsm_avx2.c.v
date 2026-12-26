module blas64

#flag @VMODROOT/blas64/cm_dtrsm_avx2.c

fn C.vsl_blas64_cm_dtrsm_avx2_supported() int

fn C.vsl_blas64_cm_dtrsm_avx2(side int, uplo int, trans int, diag int, m int, n int, alpha f64,
	a &f64, lda int, b &f64, ldb int) int

fn cm_dtrsm_use_avx2(m int, n int) bool {
	return m >= 4 && n >= 4 && C.vsl_blas64_cm_dtrsm_avx2_supported() != 0
}

fn cm_dtrsm_avx2_direct(side Side, uplo Uplo, trans Transpose, diag Diagonal, m int, n int,
	alpha f64, a []f64, lda int, mut b []f64, ldb int) int {
	// The BLAS contract guarantees a and b are large enough for lda/ldb and m/n.
	return unsafe {
		C.vsl_blas64_cm_dtrsm_avx2(int(side), int(uplo), int(trans), int(diag), m, n, alpha,
			&a[0], lda, &b[0], ldb)
	}
}
