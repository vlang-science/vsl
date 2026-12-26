module blas64

import math
import runtime
import sync

#flag @VMODROOT/level1_avx2.c
#flag @VMODROOT/dgemm_avx2.c

fn C.vsl_blas_avx2_fma_supported() int

fn C.vsl_blas_dgemm_avx2(a_trans int, b_trans int, m int, n int, k int, alpha f64, a &f64,
	lda int, b &f64, ldb int, beta f64, c &f64, ldc int)

fn C.vsl_blas_dgemm_avx2_pack_b_shared(b_trans int, n int, k int, b &f64, ldb int) voidptr

fn C.vsl_blas_dgemm_avx2_free_shared(raw voidptr)

fn C.vsl_blas_dgemm_avx2_shared_b(a_trans int, b_trans int, m int, n int, k int, alpha f64,
	a &f64, lda int, b &f64, ldb int, b_packed voidptr, beta f64, c &f64, ldc int)

// Minimum dimension for entering the packed AVX2+FMA kernel; smaller problems
// stay on the pure-V path to avoid packing overhead.
const cm_dgemm_avx2_min_dim = 16

const cm_dgemm_avx2_parallel_threshold = u64(4_000_000)

// cm_dgemm_avx2_dispatch maps the column-major GEMM onto the packed row-major
// AVX2+FMA kernel without copying or transposing any buffers: the same storage
// viewed as row-major is the transposed matrix, so
//   C(m×n) = alpha*op(A)*op(B) + beta*C
// is exactly
//   Cᵀ(n×m) = alpha*op(B)ᵀ*op(A)ᵀ + beta*Cᵀ.
// Returns false when the target lacks AVX2+FMA or the problem is too small, so
// the caller can use the pure-V path.
fn cm_dgemm_avx2_dispatch(trans_a Transpose, trans_b Transpose, m int, n int, k int,
	alpha f64, a []f64, lda int, b []f64, ldb int, beta f64, mut c []f64, ldc int) bool {
	if m < cm_dgemm_avx2_min_dim || n < cm_dgemm_avx2_min_dim || k < cm_dgemm_avx2_min_dim {
		return false
	}
	if C.vsl_blas_avx2_fma_supported() == 0 {
		return false
	}
	if (alpha == 0 || k == 0) && beta == 1 {
		return true
	}
	if alpha == 0 || k == 0 {
		for j in 0 .. n {
			base := j * ldc
			if beta == 0 {
				for i in 0 .. m {
					c[base + i] = 0
				}
			} else {
				for i in 0 .. m {
					c[base + i] *= beta
				}
			}
		}
		return true
	}
	// Row-major view: X = B (n×k, stride ldb), Y = A (k×m, stride lda),
	// Cᵀ (n×m, stride ldc). Transpose flags stay with their operands.
	x_trans := if trans_b == .trans || trans_b == .conj_trans { 1 } else { 0 }
	y_trans := if trans_a == .trans || trans_a == .conj_trans { 1 } else { 0 }
	max_jobs := runtime.nr_jobs()
	flops_work := u64(m) * u64(n) * u64(k)
	// Split along Cᵀ rows, i.e. contiguous column blocks of column-major C.
	col_blocks := (n + 5) / 6
	if max_jobs > 1 && col_blocks >= 2 && flops_work >= cm_dgemm_avx2_parallel_threshold {
		shared_y := unsafe { C.vsl_blas_dgemm_avx2_pack_b_shared(y_trans, m, k, &a[0], lda) }
		if shared_y != voidptr(0) {
			worker_count := math.min(max_jobs, col_blocks)
			mut wg := sync.new_waitgroup()
			wg.add(worker_count - 1)
			for worker_idx in 1 .. worker_count {
				col_start := int(((i64(worker_idx) * i64(col_blocks)) / i64(worker_count)) * 6)
				col_end := int(math.min(i64(n),
					((i64(worker_idx + 1) * i64(col_blocks)) / i64(worker_count)) * 6))
				go fn (col_start int, col_end int, x_trans int, y_trans int, m int, k int,
					alpha f64, a []f64, lda int, b []f64, ldb int, shared_y voidptr,
					beta f64, mut c []f64, ldc int, mut wg sync.WaitGroup) {
					defer {
						wg.done()
					}
					x_offset := if x_trans != 0 { col_start } else { col_start * ldb }
					c_offset := col_start * ldc
					unsafe {
						C.vsl_blas_dgemm_avx2_shared_b(x_trans, y_trans, col_end - col_start,
							m, k, alpha, &b[x_offset], ldb, &a[0], lda, shared_y, beta,
							&c[c_offset], ldc)
					}
				}(col_start, col_end, x_trans, y_trans, m, k, alpha, a, lda, b, ldb,
					shared_y, beta, mut c, ldc, mut wg)
			}
			col0_end := math.min(n, (col_blocks / worker_count) * 6)
			unsafe {
				C.vsl_blas_dgemm_avx2_shared_b(x_trans, y_trans, col0_end, m, k, alpha,
					&b[0], ldb, &a[0], lda, shared_y, beta, &c[0], ldc)
			}
			wg.wait()
			unsafe {
				C.vsl_blas_dgemm_avx2_free_shared(shared_y)
			}
			return true
		}
	}
	unsafe {
		C.vsl_blas_dgemm_avx2(x_trans, y_trans, n, m, k, alpha, &b[0], ldb, &a[0], lda,
			beta, &c[0], ldc)
	}
	return true
}
