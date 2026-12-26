#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#if (defined(__GNUC__) || defined(__clang__)) && !defined(__TINYC__) \
	&& (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define VSL_CM_DTRSM_HAS_AVX2_FMA 1
#endif

#define VSL_CM_DTRSM_NR 8

#if defined(VSL_CM_DTRSM_HAS_AVX2_FMA)

__attribute__((target("avx2,fma")))
static void vsl_cm_dtrsm_scale_col(double *x, int n, double factor) {
	__m256d vf = _mm256_set1_pd(factor);
	int i = 0;
	for (; i + 4 <= n; i += 4) {
		__m256d v = _mm256_loadu_pd(x + i);
		_mm256_storeu_pd(x + i, _mm256_mul_pd(v, vf));
	}
	for (; i < n; ++i) {
		x[i] *= factor;
	}
}

// side == right: every column of B is contiguous along m, so the panel update
// for one RHS column is a vectorized AXPY chain across m.
__attribute__((target("avx2,fma")))
static void vsl_cm_dtrsm_right(int lower, int a_trans, int non_unit, int m, int n,
	double alpha, const double *a, int lda, double *b, int ldb) {
	if (alpha != 1.0) {
		for (int j = 0; j < n; ++j) {
			vsl_cm_dtrsm_scale_col(b + (size_t)j * (size_t)ldb, m, alpha);
		}
	}
	int k_before = (lower ^ a_trans) == 0;
	int j_start = k_before ? 0 : n - 1;
	int j_step = k_before ? 1 : -1;
	for (int j = j_start; j >= 0 && j < n; j += j_step) {
		double *bj = b + (size_t)j * (size_t)ldb;
		double diag = a[(size_t)j * (size_t)lda + j];
		int k_lo = k_before ? 0 : j + 1;
		int k_hi = k_before ? j : n;
		if (!a_trans && non_unit) {
			vsl_cm_dtrsm_scale_col(bj, m, 1.0 / diag);
		}
		int p = 0;
		for (; p + 4 <= m; p += 4) {
			__m256d cv = _mm256_loadu_pd(bj + p);
			for (int k = k_lo; k < k_hi; ++k) {
				double av = a_trans ? a[(size_t)k * (size_t)lda + j]
									: a[(size_t)j * (size_t)lda + k];
				if (av == 0.0) {
					continue;
				}
				__m256d bv = _mm256_loadu_pd(b + (size_t)k * (size_t)ldb + p);
				cv = _mm256_fnmadd_pd(_mm256_set1_pd(av), bv, cv);
			}
			if (a_trans && non_unit) {
				cv = _mm256_div_pd(cv, _mm256_set1_pd(diag));
			}
			_mm256_storeu_pd(bj + p, cv);
		}
		for (; p < m; ++p) {
			double cv = bj[p];
			for (int k = k_lo; k < k_hi; ++k) {
				double av = a_trans ? a[(size_t)k * (size_t)lda + j]
									: a[(size_t)j * (size_t)lda + k];
				if (av == 0.0) {
					continue;
				}
				cv -= av * b[(size_t)k * (size_t)ldb + p];
			}
			if (a_trans && non_unit) {
				cv /= diag;
			}
			bj[p] = cv;
		}
	}
}

// side == left: pack up to NR RHS columns as contiguous rows so both the A
// column and the RHS rows are contiguous along the solved index i.
__attribute__((target("avx2,fma")))
static void vsl_cm_dtrsm_left(int lower, int a_trans, int non_unit, int m, int n,
	double alpha, const double *a, int lda, double *b, int ldb, double *pack) {
	if (alpha != 1.0) {
		for (int j = 0; j < n; ++j) {
			vsl_cm_dtrsm_scale_col(b + (size_t)j * (size_t)ldb, m, alpha);
		}
	}
	int ascending = lower ^ a_trans;
	int ii_start = ascending ? 0 : m - 1;
	int ii_step = ascending ? 1 : -1;
	for (int j0 = 0; j0 < n; j0 += VSL_CM_DTRSM_NR) {
		int nr = (n - j0 < VSL_CM_DTRSM_NR) ? (n - j0) : VSL_CM_DTRSM_NR;
		for (int r = 0; r < nr; ++r) {
			const double *src = b + (size_t)(j0 + r) * (size_t)ldb;
			double *dst = pack + (size_t)r * (size_t)m;
			for (int i = 0; i < m; ++i) {
				dst[i] = src[i];
			}
		}
		for (int ii = ii_start; ii >= 0 && ii < m; ii += ii_step) {
			int k_lo = lower ? ii + 1 : 0;
			int k_hi = lower ? m : ii;
			const double *acol = a + (size_t)ii * (size_t)lda;
			if (!a_trans) {
				if (non_unit) {
					double diag = acol[ii];
					for (int r = 0; r < nr; ++r) {
						pack[(size_t)r * (size_t)m + ii] /= diag;
					}
				}
				for (int r = 0; r < nr; ++r) {
					double *row = pack + (size_t)r * (size_t)m;
					double tmp = row[ii];
					int k = k_lo;
					for (; k + 4 <= k_hi; k += 4) {
						__m256d coeff = _mm256_mul_pd(_mm256_loadu_pd(acol + k),
							_mm256_set1_pd(tmp));
						__m256d cv = _mm256_loadu_pd(row + k);
						_mm256_storeu_pd(row + k, _mm256_sub_pd(cv, coeff));
					}
					for (; k < k_hi; ++k) {
						row[k] -= acol[k] * tmp;
					}
				}
			} else {
				__m256d acc[VSL_CM_DTRSM_NR];
				for (int r = 0; r < nr; ++r) {
					acc[r] = _mm256_setzero_pd();
				}
				int k = k_lo;
				for (; k + 4 <= k_hi; k += 4) {
					__m256d av = _mm256_loadu_pd(acol + k);
					for (int r = 0; r < nr; ++r) {
						__m256d rv = _mm256_loadu_pd(pack + (size_t)r * (size_t)m + k);
						acc[r] = _mm256_fmadd_pd(av, rv, acc[r]);
					}
				}
				for (int r = 0; r < nr; ++r) {
					__attribute__((aligned(32))) double t[4];
					_mm256_store_pd(t, acc[r]);
					double sum = t[0] + t[1] + t[2] + t[3];
					double *row = pack + (size_t)r * (size_t)m;
					for (int kt = k; kt < k_hi; ++kt) {
						sum += acol[kt] * row[kt];
					}
					double res = row[ii] - sum;
					if (non_unit) {
						res /= acol[ii];
					}
					row[ii] = res;
				}
			}
		}
		for (int r = 0; r < nr; ++r) {
			double *dst = b + (size_t)(j0 + r) * (size_t)ldb;
			const double *src = pack + (size_t)r * (size_t)m;
			for (int i = 0; i < m; ++i) {
				dst[i] = src[i];
			}
		}
	}
}

#endif

// vsl_blas64_cm_dtrsm_avx2_supported reports whether the AVX2+FMA kernel can
// run on this CPU.
int vsl_blas64_cm_dtrsm_avx2_supported(void) {
#if defined(VSL_CM_DTRSM_HAS_AVX2_FMA)
	__builtin_cpu_init();
	return (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
#else
	return 0;
#endif
}

// vsl_blas64_cm_dtrsm_avx2 handles column-major DTRSM with the AVX2+FMA
// kernels. Returns 1 on success, 0 when the CPU or build lacks AVX2+FMA so the
// caller can use the pure-V implementation.
int vsl_blas64_cm_dtrsm_avx2(int side, int uplo, int trans, int diag, int m, int n,
	double alpha, const double *a, int lda, double *b, int ldb) {
#if defined(VSL_CM_DTRSM_HAS_AVX2_FMA)
	if (m < 4 || n < 4 || side < 141 || side > 142 || uplo < 121 || uplo > 122
		|| trans < 111 || trans > 113 || diag < 131 || diag > 132) {
		return 0;
	}
	__builtin_cpu_init();
	if (!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))) {
		return 0;
	}
	int lower = (uplo == 122);
	int a_trans = (trans != 111);
	int non_unit = (diag == 131);
	if (side == 142) {
		vsl_cm_dtrsm_right(lower, a_trans, non_unit, m, n, alpha, a, lda, b, ldb);
		return 1;
	}
	size_t pack_elems = (size_t)VSL_CM_DTRSM_NR * (size_t)m;
	if (pack_elems > (SIZE_MAX - 64u) / sizeof(double)) {
		return 0;
	}
	size_t pack_bytes = pack_elems * sizeof(double);
	__attribute__((aligned(64))) double stack_pack[VSL_CM_DTRSM_NR * 128];
	double *pack = stack_pack;
	void *heap = NULL;
	if (pack_bytes > sizeof(stack_pack)) {
		heap = calloc(pack_bytes + 64u, 1u);
		if (!heap) {
			return 0;
		}
		pack = (double *)(((uintptr_t)heap + 63u) & ~(uintptr_t)63u);
	}
	vsl_cm_dtrsm_left(lower, a_trans, non_unit, m, n, alpha, a, lda, b, ldb, pack);
	free(heap);
	return 1;
#else
	(void)side;
	(void)uplo;
	(void)trans;
	(void)diag;
	(void)m;
	(void)n;
	(void)alpha;
	(void)a;
	(void)lda;
	(void)b;
	(void)ldb;
	return 0;
#endif
}
