#include <stddef.h>
#include <stdint.h>

#if (defined(__GNUC__) || defined(__clang__)) && !defined(__TINYC__) \
	&& (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define VSL_SPARSE_CG_HAS_AVX2_FMA 1
#endif

#if defined(VSL_SPARSE_CG_HAS_AVX2_FMA)

static int vsl_sparse_cg_cpu_checked = 0;
static int vsl_sparse_cg_cpu_has_avx2_fma = 0;

static inline int vsl_sparse_cg_avx2_supported(void) {
	if (!vsl_sparse_cg_cpu_checked) {
		vsl_sparse_cg_cpu_checked = 1;
		__builtin_cpu_init();
		vsl_sparse_cg_cpu_has_avx2_fma = __builtin_cpu_supports("avx2")
			&& __builtin_cpu_supports("fma");
	}
	return vsl_sparse_cg_cpu_has_avx2_fma;
}

__attribute__((target("avx2,fma")))
static inline double vsl_cg_hsum_pd(__m256d v) {
	__m128d lo = _mm256_castpd256_pd128(v);
	__m128d hi = _mm256_extractf128_pd(v, 1);
	__m128d s = _mm_add_pd(lo, hi);
	__m128d shuf = _mm_unpackhi_pd(s, s);
	return _mm_cvtsd_f64(_mm_add_sd(s, shuf));
}

__attribute__((target("avx2,fma")))
static double vsl_cg_update_xr_norm2_avx2_impl(int n, double alpha, const double * restrict p,
	const double * restrict ap, double * restrict x, double * restrict r) {
	__m256d va = _mm256_set1_pd(alpha);
	__m256d vna = _mm256_set1_pd(-alpha);
	__m256d acc0 = _mm256_setzero_pd();
	__m256d acc1 = _mm256_setzero_pd();
	int i = 0;
	for (; i + 8 <= n; i += 8) {
		__m256d x0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(p + i), _mm256_loadu_pd(x + i));
		__m256d x1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(p + i + 4), _mm256_loadu_pd(x + i + 4));
		_mm256_storeu_pd(x + i, x0);
		_mm256_storeu_pd(x + i + 4, x1);
		__m256d r0 = _mm256_fmadd_pd(vna, _mm256_loadu_pd(ap + i), _mm256_loadu_pd(r + i));
		__m256d r1 = _mm256_fmadd_pd(vna, _mm256_loadu_pd(ap + i + 4), _mm256_loadu_pd(r + i + 4));
		_mm256_storeu_pd(r + i, r0);
		_mm256_storeu_pd(r + i + 4, r1);
		acc0 = _mm256_fmadd_pd(r0, r0, acc0);
		acc1 = _mm256_fmadd_pd(r1, r1, acc1);
	}
	for (; i + 4 <= n; i += 4) {
		__m256d x0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(p + i), _mm256_loadu_pd(x + i));
		_mm256_storeu_pd(x + i, x0);
		__m256d r0 = _mm256_fmadd_pd(vna, _mm256_loadu_pd(ap + i), _mm256_loadu_pd(r + i));
		_mm256_storeu_pd(r + i, r0);
		acc0 = _mm256_fmadd_pd(r0, r0, acc0);
	}
	double sum = vsl_cg_hsum_pd(_mm256_add_pd(acc0, acc1));
	for (; i < n; ++i) {
		x[i] += alpha * p[i];
		double ri = r[i] - alpha * ap[i];
		r[i] = ri;
		sum += ri * ri;
	}
	return sum;
}

__attribute__((target("avx2,fma")))
static void vsl_cg_update_direction_avx2_impl(int n, double beta, const double * restrict z,
	double * restrict p) {
	__m256d vb = _mm256_set1_pd(beta);
	int i = 0;
	for (; i + 8 <= n; i += 8) {
		__m256d p0 = _mm256_fmadd_pd(vb, _mm256_loadu_pd(p + i), _mm256_loadu_pd(z + i));
		__m256d p1 = _mm256_fmadd_pd(vb, _mm256_loadu_pd(p + i + 4), _mm256_loadu_pd(z + i + 4));
		_mm256_storeu_pd(p + i, p0);
		_mm256_storeu_pd(p + i + 4, p1);
	}
	for (; i + 4 <= n; i += 4) {
		__m256d p0 = _mm256_fmadd_pd(vb, _mm256_loadu_pd(p + i), _mm256_loadu_pd(z + i));
		_mm256_storeu_pd(p + i, p0);
	}
	for (; i < n; ++i) {
		p[i] = z[i] + beta * p[i];
	}
}

__attribute__((target("avx2,fma")))
static double vsl_cg_apply_precond_dot_avx2_impl(int n, const double * restrict r,
	const double * restrict inv_diag, double * restrict z) {
	__m256d acc0 = _mm256_setzero_pd();
	__m256d acc1 = _mm256_setzero_pd();
	int i = 0;
	for (; i + 8 <= n; i += 8) {
		__m256d r0 = _mm256_loadu_pd(r + i);
		__m256d r1 = _mm256_loadu_pd(r + i + 4);
		__m256d z0 = _mm256_mul_pd(r0, _mm256_loadu_pd(inv_diag + i));
		__m256d z1 = _mm256_mul_pd(r1, _mm256_loadu_pd(inv_diag + i + 4));
		_mm256_storeu_pd(z + i, z0);
		_mm256_storeu_pd(z + i + 4, z1);
		acc0 = _mm256_fmadd_pd(r0, z0, acc0);
		acc1 = _mm256_fmadd_pd(r1, z1, acc1);
	}
	for (; i + 4 <= n; i += 4) {
		__m256d r0 = _mm256_loadu_pd(r + i);
		__m256d z0 = _mm256_mul_pd(r0, _mm256_loadu_pd(inv_diag + i));
		_mm256_storeu_pd(z + i, z0);
		acc0 = _mm256_fmadd_pd(r0, z0, acc0);
	}
	double sum = vsl_cg_hsum_pd(_mm256_add_pd(acc0, acc1));
	for (; i < n; ++i) {
		double zi = r[i] * inv_diag[i];
		z[i] = zi;
		sum += r[i] * zi;
	}
	return sum;
}

__attribute__((target("avx2,fma")))
static double vsl_cg_dot_avx2_impl(int n, const double * restrict u, const double * restrict v) {
	__m256d acc0 = _mm256_setzero_pd();
	__m256d acc1 = _mm256_setzero_pd();
	int i = 0;
	for (; i + 8 <= n; i += 8) {
		acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(u + i), _mm256_loadu_pd(v + i), acc0);
		acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(u + i + 4), _mm256_loadu_pd(v + i + 4), acc1);
	}
	for (; i + 4 <= n; i += 4) {
		acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(u + i), _mm256_loadu_pd(v + i), acc0);
	}
	double sum = vsl_cg_hsum_pd(_mm256_add_pd(acc0, acc1));
	for (; i < n; ++i) {
		sum += u[i] * v[i];
	}
	return sum;
}

__attribute__((target("avx2,fma")))
static double vsl_cg_csr_matvec_dot_avx2_impl(int m, const intptr_t * restrict row_ptrs,
	const intptr_t * restrict col_idx, const double * restrict vals, const double * restrict p,
	double * restrict ap) {
	double curvature = 0.0;
	intptr_t row_start = row_ptrs[0];
	for (int row = 0; row < m; ++row) {
		intptr_t row_end = row_ptrs[row + 1];
		intptr_t k = row_start;
		double sum0 = 0.0;
		double sum1 = 0.0;
		double sum2 = 0.0;
		double sum3 = 0.0;
		for (; k + 4 <= row_end; k += 4) {
			sum0 += vals[k] * p[col_idx[k]];
			sum1 += vals[k + 1] * p[col_idx[k + 1]];
			sum2 += vals[k + 2] * p[col_idx[k + 2]];
			sum3 += vals[k + 3] * p[col_idx[k + 3]];
		}
		double sum = (sum0 + sum1) + (sum2 + sum3);
		for (; k < row_end; ++k) {
			sum += vals[k] * p[col_idx[k]];
		}
		ap[row] = sum;
		curvature += p[row] * sum;
		row_start = row_end;
	}
	return curvature;
}

#endif

int vsl_la_cg_update_xr_norm2_avx2(int n, double alpha, const double *p, const double *ap,
	double *x, double *r, double *out_norm2) {
#if defined(VSL_SPARSE_CG_HAS_AVX2_FMA)
	if (vsl_sparse_cg_avx2_supported()) {
		*out_norm2 = vsl_cg_update_xr_norm2_avx2_impl(n, alpha, p, ap, x, r);
		return 1;
	}
#else
	(void)n;
	(void)alpha;
	(void)p;
	(void)ap;
	(void)x;
	(void)r;
	(void)out_norm2;
#endif
	return 0;
}

int vsl_la_cg_update_direction_avx2(int n, double beta, const double *z, double *p) {
#if defined(VSL_SPARSE_CG_HAS_AVX2_FMA)
	if (vsl_sparse_cg_avx2_supported()) {
		vsl_cg_update_direction_avx2_impl(n, beta, z, p);
		return 1;
	}
#else
	(void)n;
	(void)beta;
	(void)z;
	(void)p;
#endif
	return 0;
}

int vsl_la_cg_apply_precond_dot_avx2(int n, const double *r, const double *inv_diag, double *z,
	double *out_dot) {
#if defined(VSL_SPARSE_CG_HAS_AVX2_FMA)
	if (vsl_sparse_cg_avx2_supported()) {
		*out_dot = vsl_cg_apply_precond_dot_avx2_impl(n, r, inv_diag, z);
		return 1;
	}
#else
	(void)n;
	(void)r;
	(void)inv_diag;
	(void)z;
	(void)out_dot;
#endif
	return 0;
}

int vsl_la_cg_dot_avx2(int n, const double *u, const double *v, double *out_dot) {
#if defined(VSL_SPARSE_CG_HAS_AVX2_FMA)
	if (vsl_sparse_cg_avx2_supported()) {
		*out_dot = vsl_cg_dot_avx2_impl(n, u, v);
		return 1;
	}
#else
	(void)n;
	(void)u;
	(void)v;
	(void)out_dot;
#endif
	return 0;
}

int vsl_la_cg_csr_matvec_dot_avx2(int m, const intptr_t *row_ptrs, const intptr_t *col_idx,
	const double *vals, const double *p, double *ap, double *out_curv) {
#if defined(VSL_SPARSE_CG_HAS_AVX2_FMA)
	if (vsl_sparse_cg_avx2_supported()) {
		*out_curv = vsl_cg_csr_matvec_dot_avx2_impl(m, row_ptrs, col_idx, vals, p, ap);
		return 1;
	}
#else
	(void)m;
	(void)row_ptrs;
	(void)col_idx;
	(void)vals;
	(void)p;
	(void)ap;
	(void)out_curv;
#endif
	return 0;
}
