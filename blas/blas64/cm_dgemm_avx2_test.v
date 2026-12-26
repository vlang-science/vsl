module blas64

import math
import time

// cm_dgemm_test_ref computes the column-major GEMM with plain scalar loops,
// independent of the AVX2 dispatch.
fn cm_dgemm_test_ref(ta Transpose, tb Transpose, m int, n int, k int, alpha f64, a []f64,
	lda int, b []f64, ldb int, beta f64, mut c []f64, ldc int) {
	if m == 0 || n == 0 || ((alpha == 0 || k == 0) && beta == 1) {
		return
	}
	if beta == 0 {
		for j in 0 .. n {
			for i in 0 .. m {
				c[i + j * ldc] = 0
			}
		}
	} else if beta != 1 {
		for j in 0 .. n {
			for i in 0 .. m {
				c[i + j * ldc] *= beta
			}
		}
	}
	if alpha == 0 || k == 0 {
		return
	}
	a_trans := ta == .trans || ta == .conj_trans
	b_trans := tb == .trans || tb == .conj_trans
	for j in 0 .. n {
		for i in 0 .. m {
			mut sum := 0.0
			for l in 0 .. k {
				av := if a_trans { a[l + i * lda] } else { a[i + l * lda] }
				bv := if b_trans { b[j + l * ldb] } else { b[l + j * ldb] }
				sum += av * bv
			}
			c[i + j * ldc] += alpha * sum
		}
	}
}

fn cm_dgemm_test_fill(mut x []f64, seed u64) {
	mut s := seed
	for i in 0 .. x.len {
		s = s * 6364136223846793005 + 1442695040888963407
		x[i] = f64((s >> 33) & 0xffff) / 32768.0 - 1.0
	}
}

fn cm_dgemm_test_max_diff(x []f64, y []f64) f64 {
	mut max_d := 0.0
	for i in 0 .. x.len {
		d := math.abs(x[i] - y[i])
		if d > max_d {
			max_d = d
		}
	}
	return max_d
}

fn cm_dgemm_test_case(ta Transpose, tb Transpose, m int, n int, k int, alpha f64, beta f64,
	lda_pad int, ldb_pad int, ldc_pad int, seed u64) {
	a_trans := ta == .trans || ta == .conj_trans
	b_trans := tb == .trans || tb == .conj_trans
	a_rows := if a_trans { k } else { m }
	a_cols := if a_trans { m } else { k }
	b_rows := if b_trans { n } else { k }
	b_cols := if b_trans { k } else { n }
	lda := math.max(1, a_rows) + lda_pad
	ldb := math.max(1, b_rows) + ldb_pad
	ldc := math.max(1, m) + ldc_pad
	a_len := math.max(1, (a_cols - 1) * lda + a_rows)
	b_len := math.max(1, (b_cols - 1) * ldb + b_rows)
	c_len := math.max(1, (n - 1) * ldc + m)
	mut a := []f64{len: a_len}
	mut b := []f64{len: b_len}
	mut c0 := []f64{len: c_len}
	cm_dgemm_test_fill(mut a, seed)
	cm_dgemm_test_fill(mut b, seed + 1)
	cm_dgemm_test_fill(mut c0, seed + 2)
	mut c_ref := c0.clone()
	mut c_got := c0.clone()
	cm_dgemm_test_ref(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, mut c_ref, ldc)
	cm_dgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, mut c_got, ldc)
	diff := cm_dgemm_test_max_diff(c_ref, c_got)
	assert diff < 1e-12, 'cm_dgemm mismatch ta=${int(ta)} tb=${int(tb)} m=${m} n=${n} k=${k} alpha=${alpha} beta=${beta} lda=${lda} ldb=${ldb} ldc=${ldc} diff=${diff}'
}

fn test_cm_dgemm_avx2_all_trans_alpha_beta_padded_ld() {
	shapes := [
		[0, 5, 7],
		[5, 0, 7],
		[5, 7, 0],
		[1, 1, 1],
		[7, 9, 13],
		[16, 16, 16],
		[17, 23, 19],
		[32, 25, 37],
		[48, 48, 48],
		[64, 40, 56],
		[37, 64, 29],
	]
	trans := [Transpose.no_trans, Transpose.trans, Transpose.conj_trans, Transpose.conj_no_trans]
	ab := [[f64(1.0), 0.0], [1.0, 1.0], [0.7, -0.3], [0.0, 0.5], [0.0, 0.0], [0.3, 0.0]]
	mut seed := u64(9973)
	for shape in shapes {
		for ta in trans {
			for tb in trans {
				for abp in ab {
					cm_dgemm_test_case(ta, tb, shape[0], shape[1], shape[2], abp[0],
						abp[1], 3, 5, 7, seed)
					seed += 17
				}
			}
		}
	}
}

fn test_cm_dgemm_avx2_dispatch_speedup() {
	if C.vsl_blas_avx2_fma_supported() == 0 {
		return
	}
	m, n, k := 200, 200, 200
	mut a := []f64{len: m * k}
	mut b := []f64{len: k * n}
	mut c0 := []f64{len: m * n}
	cm_dgemm_test_fill(mut a, 13579)
	cm_dgemm_test_fill(mut b, 24680)
	cm_dgemm_test_fill(mut c0, 11223)
	mut c_ref := c0.clone()
	mut c_fast := c0.clone()
	iters := 6
	t0 := time.now().unix_nano()
	for _ in 0 .. iters {
		cm_dgemm_test_ref(.no_trans, .trans, m, n, k, 0.7, a, m, b, k, -0.3,
			mut c_ref, m)
	}
	t_ref := time.now().unix_nano() - t0
	t1 := time.now().unix_nano()
	for _ in 0 .. iters {
		cm_dgemm(.no_trans, .trans, m, n, k, 0.7, a, m, b, k, -0.3, mut c_fast, m)
	}
	t_fast := time.now().unix_nano() - t1
	assert cm_dgemm_test_max_diff(c_ref, c_fast) < 1e-10
	assert f64(t_ref) > 3.0 * f64(t_fast), 'AVX2 cm_dgemm expected >3x speedup over scalar; scalar=${t_ref}ns avx2=${t_fast}ns'
}
