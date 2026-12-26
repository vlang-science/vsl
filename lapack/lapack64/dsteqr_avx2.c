#include <stddef.h>
#include <stdint.h>

#if (defined(__GNUC__) || defined(__clang__)) && !defined(__TINYC__) \
	&& (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define VSL_DSTEQR_HAS_AVX2 1
#endif

static int vsl_dsteqr_cpu_checked = 0;
static int vsl_dsteqr_cpu_has_avx2_fma = 0;

static int vsl_lapack_dsteqr_avx2_fma_supported(void) {
	if (!vsl_dsteqr_cpu_checked) {
		vsl_dsteqr_cpu_checked = 1;
#if defined(VSL_DSTEQR_HAS_AVX2)
		__builtin_cpu_init();
		vsl_dsteqr_cpu_has_avx2_fma = __builtin_cpu_supports("avx2")
			&& __builtin_cpu_supports("fma");
#endif
	}
	return vsl_dsteqr_cpu_has_avx2_fma;
}

static void vsl_dsteqr_rot_pair_scalar(int n, double cj, double sj, double *r0, double *r1) {
	for (int i = 0; i < n; ++i) {
		double t1 = r1[i];
		double t2 = r0[i];
		r1[i] = cj * t1 - sj * t2;
		r0[i] = sj * t1 + cj * t2;
	}
}

#if defined(VSL_DSTEQR_HAS_AVX2)
__attribute__((target("avx2,fma")))
static void vsl_dsteqr_rot_pair_avx2(int n, double cj, double sj, double *r0, double *r1) {
	const __m256d vc = _mm256_set1_pd(cj);
	const __m256d vs = _mm256_set1_pd(sj);
	int i = 0;
	for (; i + 8 <= n; i += 8) {
		__m256d a0 = _mm256_loadu_pd(r0 + i);
		__m256d a1 = _mm256_loadu_pd(r0 + i + 4);
		__m256d b0 = _mm256_loadu_pd(r1 + i);
		__m256d b1 = _mm256_loadu_pd(r1 + i + 4);
		__m256d n10 = _mm256_fmsub_pd(vc, b0, _mm256_mul_pd(vs, a0));
		__m256d n11 = _mm256_fmsub_pd(vc, b1, _mm256_mul_pd(vs, a1));
		__m256d n00 = _mm256_fmadd_pd(vs, b0, _mm256_mul_pd(vc, a0));
		__m256d n01 = _mm256_fmadd_pd(vs, b1, _mm256_mul_pd(vc, a1));
		_mm256_storeu_pd(r1 + i, n10);
		_mm256_storeu_pd(r1 + i + 4, n11);
		_mm256_storeu_pd(r0 + i, n00);
		_mm256_storeu_pd(r0 + i + 4, n01);
	}
	for (; i + 4 <= n; i += 4) {
		__m256d a0 = _mm256_loadu_pd(r0 + i);
		__m256d b0 = _mm256_loadu_pd(r1 + i);
		__m256d n10 = _mm256_fmsub_pd(vc, b0, _mm256_mul_pd(vs, a0));
		__m256d n00 = _mm256_fmadd_pd(vs, b0, _mm256_mul_pd(vc, a0));
		_mm256_storeu_pd(r1 + i, n10);
		_mm256_storeu_pd(r0 + i, n00);
	}
	for (; i < n; ++i) {
		double t1 = r1[i];
		double t2 = r0[i];
		r1[i] = cj * t1 - sj * t2;
		r0[i] = sj * t1 + cj * t2;
	}
}
#endif

static void vsl_lapack_dsteqr_rot_rows_scalar(int n, int mm, int lo, int forward,
                                              const double *work, double *zt) {
	if (forward) {
		for (int j = lo; j < lo + mm - 1; ++j) {
			double cj = work[j];
			double sj = work[n - 1 + j];
			if (cj != 1.0 || sj != 0.0) {
				vsl_dsteqr_rot_pair_scalar(n, cj, sj, zt + (size_t)j * n,
					zt + (size_t)(j + 1) * n);
			}
		}
		return;
	}
	for (int j = lo + mm - 2; j >= lo; --j) {
		double cj = work[j];
		double sj = work[n - 1 + j];
		if (cj != 1.0 || sj != 0.0) {
			vsl_dsteqr_rot_pair_scalar(n, cj, sj, zt + (size_t)j * n, zt + (size_t)(j + 1) * n);
		}
	}
}

#if defined(VSL_DSTEQR_HAS_AVX2)
__attribute__((target("avx2,fma")))
static void vsl_lapack_dsteqr_rot_rows_avx2(int n, int mm, int lo, int forward,
                                            const double *work, double *zt) {
	if (forward) {
		for (int j = lo; j < lo + mm - 1; ++j) {
			double cj = work[j];
			double sj = work[n - 1 + j];
			if (cj != 1.0 || sj != 0.0) {
				vsl_dsteqr_rot_pair_avx2(n, cj, sj, zt + (size_t)j * n, zt + (size_t)(j + 1) * n);
			}
		}
		return;
	}
	for (int j = lo + mm - 2; j >= lo; --j) {
		double cj = work[j];
		double sj = work[n - 1 + j];
		if (cj != 1.0 || sj != 0.0) {
			vsl_dsteqr_rot_pair_avx2(n, cj, sj, zt + (size_t)j * n, zt + (size_t)(j + 1) * n);
		}
	}
}
#endif

void vsl_lapack_dsteqr_rot_rows(int n, int mm, int lo, int forward, const double *work,
                                double *zt) {
#if defined(VSL_DSTEQR_HAS_AVX2)
	if (vsl_lapack_dsteqr_avx2_fma_supported()) {
		vsl_lapack_dsteqr_rot_rows_avx2(n, mm, lo, forward, work, zt);
		return;
	}
#endif
	vsl_lapack_dsteqr_rot_rows_scalar(n, mm, lo, forward, work, zt);
}
