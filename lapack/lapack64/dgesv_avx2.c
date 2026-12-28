#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#if (defined(__GNUC__) || defined(__clang__)) && !defined(__TINYC__) \
	&& (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define VSL_DGESV_HAS_AVX2_FMA 1
#endif

#if defined(VSL_DGESV_HAS_AVX2_FMA)

extern void vsl_blas_dgemm_avx2(int a_trans, int b_trans, int m, int n, int k, double alpha,
	const double *a, int lda, const double *b, int ldb, double beta, double *c, int ldc);

static int vsl_dgesv_cpu_checked = 0;
static int vsl_dgesv_cpu_has_avx2_fma = 0;

#define VSL_DGESV_PAD_POOL_SLOTS 8
#define VSL_DGESV_PAD_MAX_DOUBLES 2200000u

typedef struct {
	void *raw_ptr;
	double *aligned_ptr;
	size_t cap_doubles;
	int in_use;
} vsl_dgesv_pad_slot;

static vsl_dgesv_pad_slot vsl_dgesv_pad_pool[VSL_DGESV_PAD_POOL_SLOTS];

static double *vsl_dgesv_acquire_pad(size_t needed_doubles, int *out_slot) {
	*out_slot = -1;
	if (needed_doubles == 0 || needed_doubles > VSL_DGESV_PAD_MAX_DOUBLES) {
		return NULL;
	}
	if (needed_doubles > (SIZE_MAX - 64u) / sizeof(double)) {
		return NULL;
	}
	for (int s = 0; s < VSL_DGESV_PAD_POOL_SLOTS; ++s) {
		if (__atomic_exchange_n(&vsl_dgesv_pad_pool[s].in_use, 1, __ATOMIC_ACQUIRE) == 0) {
			if (vsl_dgesv_pad_pool[s].cap_doubles < needed_doubles) {
				size_t alloc_bytes = needed_doubles * sizeof(double) + 64u;
				void *new_raw = calloc(alloc_bytes, 1u);
				if (!new_raw) {
					__atomic_store_n(&vsl_dgesv_pad_pool[s].in_use, 0, __ATOMIC_RELEASE);
					return NULL;
				}
				free(vsl_dgesv_pad_pool[s].raw_ptr);
				vsl_dgesv_pad_pool[s].raw_ptr = new_raw;
				vsl_dgesv_pad_pool[s].aligned_ptr =
					(double *)(((uintptr_t)new_raw + 63u) & ~(uintptr_t)63u);
				vsl_dgesv_pad_pool[s].cap_doubles = needed_doubles;
			}
			*out_slot = s;
			return vsl_dgesv_pad_pool[s].aligned_ptr;
		}
	}
	return NULL;
}

static void vsl_dgesv_release_pad(int slot) {
	if (slot >= 0) {
		__atomic_store_n(&vsl_dgesv_pad_pool[slot].in_use, 0, __ATOMIC_RELEASE);
	}
}

// Choosing a padded stride shifted by one 64-byte cache line (8 doubles) when
// lda is a multiple of 64 doubles eliminates 8-way L1d set-associativity
// thrashing on power-of-two sizes (128, 256, 512, 1024).
static int vsl_dgesv_should_pad(int m, int n, int lda) {
	return (m >= 64 && n >= 64 && (lda & 63) == 0);
}

static int vsl_dgesv_padded_ld(int n) {
	int ldp = ((n + 7) & ~7);
	if ((ldp & 63) == 0) {
		ldp += 8;
	}
	return ldp;
}

__attribute__((target("avx2,fma")))
static void vsl_dgesv_copy_rows(int m, int n, const double *src, int lds, double *dst, int ldd) {
	for (int i = 0; i < m; ++i) {
		const double *s = src + (size_t)i * (size_t)lds;
		double *d = dst + (size_t)i * (size_t)ldd;
		int j = 0;
		for (; j + 8 <= n; j += 8) {
			__m256d v0 = _mm256_loadu_pd(s + j);
			__m256d v1 = _mm256_loadu_pd(s + j + 4);
			_mm256_storeu_pd(d + j, v0);
			_mm256_storeu_pd(d + j + 4, v1);
		}
		for (; j + 4 <= n; j += 4) {
			_mm256_storeu_pd(d + j, _mm256_loadu_pd(s + j));
		}
		for (; j < n; ++j) {
			d[j] = s[j];
		}
	}
}

static int vsl_dgesv_avx2_fma_supported(void) {
	if (!vsl_dgesv_cpu_checked) {
		vsl_dgesv_cpu_checked = 1;
		__builtin_cpu_init();
		vsl_dgesv_cpu_has_avx2_fma = __builtin_cpu_supports("avx2")
			&& __builtin_cpu_supports("fma");
	}
	return vsl_dgesv_cpu_has_avx2_fma;
}

__attribute__((target("avx2,fma")))
static void vsl_rm_swap_rows_avx2(int n, double *r0, double *r1) {
	int j = 0;
	for (; j + 8 <= n; j += 8) {
		__m256d a0 = _mm256_loadu_pd(r0 + j);
		__m256d a1 = _mm256_loadu_pd(r0 + j + 4);
		__m256d b0 = _mm256_loadu_pd(r1 + j);
		__m256d b1 = _mm256_loadu_pd(r1 + j + 4);
		_mm256_storeu_pd(r0 + j, b0);
		_mm256_storeu_pd(r0 + j + 4, b1);
		_mm256_storeu_pd(r1 + j, a0);
		_mm256_storeu_pd(r1 + j + 4, a1);
	}
	for (; j + 4 <= n; j += 4) {
		__m256d a0 = _mm256_loadu_pd(r0 + j);
		__m256d b0 = _mm256_loadu_pd(r1 + j);
		_mm256_storeu_pd(r0 + j, b0);
		_mm256_storeu_pd(r1 + j, a0);
	}
	for (; j < n; ++j) {
		double t = r0[j];
		r0[j] = r1[j];
		r1[j] = t;
	}
}

__attribute__((target("avx2,fma")))
static void vsl_rm_dlaswp_avx2(int n, double *a, int lda, int k1, int k2, const intptr_t *ipiv,
	int incx) {
	if (n <= 0) {
		return;
	}
	if (incx == 1) {
		for (int k = k1; k < k2; ++k) {
			int piv = (int)ipiv[k];
			if (piv != k) {
				vsl_rm_swap_rows_avx2(n, a + (size_t)k * (size_t)lda,
					a + (size_t)piv * (size_t)lda);
			}
		}
		return;
	}
	for (int k = k2 - 1; k >= k1; --k) {
		int piv = (int)ipiv[k];
		if (piv != k) {
			vsl_rm_swap_rows_avx2(n, a + (size_t)k * (size_t)lda,
				a + (size_t)piv * (size_t)lda);
		}
	}
}

// Unblocked row-major LU factorization with partial pivoting on an m x n panel,
// specialized for narrow panels (n <= 12) where the pivot row fits in YMM registers.
__attribute__((target("avx2,fma")))
static void vsl_rm_dgetf2_avx2(int m, int n, double *a, int lda, intptr_t *ipiv,
	int abort_on_singular, int *info) {
	int mn = m < n ? m : n;
	const double sfmin = 2.2250738585072014e-308;

	for (int k = 0; k < mn; ++k) {
		int piv = k;
		double maxv = fabs(a[(size_t)k * (size_t)lda + k]);
		int i = k + 1;
		for (; i + 4 <= m; i += 4) {
			double v0 = fabs(a[(size_t)(i + 0) * (size_t)lda + k]);
			double v1 = fabs(a[(size_t)(i + 1) * (size_t)lda + k]);
			double v2 = fabs(a[(size_t)(i + 2) * (size_t)lda + k]);
			double v3 = fabs(a[(size_t)(i + 3) * (size_t)lda + k]);
			if (v0 > maxv) {
				maxv = v0;
				piv = i + 0;
			}
			if (v1 > maxv) {
				maxv = v1;
				piv = i + 1;
			}
			if (v2 > maxv) {
				maxv = v2;
				piv = i + 2;
			}
			if (v3 > maxv) {
				maxv = v3;
				piv = i + 3;
			}
		}
		for (; i < m; ++i) {
			double v = fabs(a[(size_t)i * (size_t)lda + k]);
			if (v > maxv) {
				maxv = v;
				piv = i;
			}
		}

		ipiv[k] = piv;
		if (maxv == 0.0) {
			if (*info == 0) {
				*info = k + 1;
			}
			if (abort_on_singular) {
				return;
			}
			continue;
		}

		double *rk_base = a + (size_t)k * (size_t)lda;
		if (piv != k) {
			vsl_rm_swap_rows_avx2(n, rk_base, a + (size_t)piv * (size_t)lda);
		}

		if (k + 1 >= m) {
			continue;
		}

		double diag = rk_base[k];
		int use_inv = (fabs(diag) >= sfmin);
		double inv_diag = use_inv ? (1.0 / diag) : 0.0;
		int rem = n - (k + 1);
		const double *rk = rk_base + (k + 1);

		if (rem == 0) {
			for (int r = k + 1; r < m; ++r) {
				double *rr = a + (size_t)r * (size_t)lda;
				rr[k] = use_inv ? (rr[k] * inv_diag) : (rr[k] / diag);
			}
		} else if (rem == 1) {
			double u0 = rk[0];
			for (int r = k + 1; r < m; ++r) {
				double *rr = a + (size_t)r * (size_t)lda;
				double f = use_inv ? (rr[k] * inv_diag) : (rr[k] / diag);
				rr[k] = f;
				rr[k + 1] -= f * u0;
			}
		} else if (rem == 2) {
			double u0 = rk[0];
			double u1 = rk[1];
			for (int r = k + 1; r < m; ++r) {
				double *rr = a + (size_t)r * (size_t)lda;
				double f = use_inv ? (rr[k] * inv_diag) : (rr[k] / diag);
				rr[k] = f;
				rr[k + 1] -= f * u0;
				rr[k + 2] -= f * u1;
			}
		} else if (rem == 3) {
			double u0 = rk[0];
			double u1 = rk[1];
			double u2 = rk[2];
			for (int r = k + 1; r < m; ++r) {
				double *rr = a + (size_t)r * (size_t)lda;
				double f = use_inv ? (rr[k] * inv_diag) : (rr[k] / diag);
				rr[k] = f;
				rr[k + 1] -= f * u0;
				rr[k + 2] -= f * u1;
				rr[k + 3] -= f * u2;
			}
		} else if (rem == 4) {
			__m256d v0 = _mm256_loadu_pd(rk);
			int r = k + 1;
			for (; r + 2 <= m; r += 2) {
				double *r0 = a + (size_t)r * (size_t)lda;
				double *r1 = r0 + lda;
				double f0 = use_inv ? (r0[k] * inv_diag) : (r0[k] / diag);
				double f1 = use_inv ? (r1[k] * inv_diag) : (r1[k] / diag);
				r0[k] = f0;
				r1[k] = f1;
				__m256d x0 = _mm256_loadu_pd(r0 + k + 1);
				__m256d x1 = _mm256_loadu_pd(r1 + k + 1);
				x0 = _mm256_fnmadd_pd(_mm256_set1_pd(f0), v0, x0);
				x1 = _mm256_fnmadd_pd(_mm256_set1_pd(f1), v0, x1);
				_mm256_storeu_pd(r0 + k + 1, x0);
				_mm256_storeu_pd(r1 + k + 1, x1);
			}
			for (; r < m; ++r) {
				double *r0 = a + (size_t)r * (size_t)lda;
				double f0 = use_inv ? (r0[k] * inv_diag) : (r0[k] / diag);
				r0[k] = f0;
				__m256d x0 = _mm256_loadu_pd(r0 + k + 1);
				x0 = _mm256_fnmadd_pd(_mm256_set1_pd(f0), v0, x0);
				_mm256_storeu_pd(r0 + k + 1, x0);
			}
		} else if (rem <= 8) {
			int tail_off = rem - 4;
			__m256d v0 = _mm256_loadu_pd(rk);
			__m256d v1 = _mm256_loadu_pd(rk + tail_off);
			int r = k + 1;
			for (; r + 2 <= m; r += 2) {
				double *r0 = a + (size_t)r * (size_t)lda;
				double *r1 = r0 + lda;
				double f0 = use_inv ? (r0[k] * inv_diag) : (r0[k] / diag);
				double f1 = use_inv ? (r1[k] * inv_diag) : (r1[k] / diag);
				r0[k] = f0;
				r1[k] = f1;
				__m256d vf0 = _mm256_set1_pd(f0);
				__m256d vf1 = _mm256_set1_pd(f1);
				double *d0 = r0 + k + 1;
				double *d1 = r1 + k + 1;
				__m256d x00 = _mm256_loadu_pd(d0);
				__m256d x01 = _mm256_loadu_pd(d0 + tail_off);
				__m256d x10 = _mm256_loadu_pd(d1);
				__m256d x11 = _mm256_loadu_pd(d1 + tail_off);
				x00 = _mm256_fnmadd_pd(vf0, v0, x00);
				x01 = _mm256_fnmadd_pd(vf0, v1, x01);
				x10 = _mm256_fnmadd_pd(vf1, v0, x10);
				x11 = _mm256_fnmadd_pd(vf1, v1, x11);
				_mm256_storeu_pd(d0, x00);
				_mm256_storeu_pd(d0 + tail_off, x01);
				_mm256_storeu_pd(d1, x10);
				_mm256_storeu_pd(d1 + tail_off, x11);
			}
			for (; r < m; ++r) {
				double *r0 = a + (size_t)r * (size_t)lda;
				double f0 = use_inv ? (r0[k] * inv_diag) : (r0[k] / diag);
				r0[k] = f0;
				__m256d vf0 = _mm256_set1_pd(f0);
				double *d0 = r0 + k + 1;
				__m256d x00 = _mm256_loadu_pd(d0);
				__m256d x01 = _mm256_loadu_pd(d0 + tail_off);
				x00 = _mm256_fnmadd_pd(vf0, v0, x00);
				x01 = _mm256_fnmadd_pd(vf0, v1, x01);
				_mm256_storeu_pd(d0, x00);
				_mm256_storeu_pd(d0 + tail_off, x01);
			}
		} else if (rem <= 12) {
			int tail_off = rem - 4;
			__m256d v0 = _mm256_loadu_pd(rk);
			__m256d v1 = _mm256_loadu_pd(rk + 4);
			__m256d v2 = _mm256_loadu_pd(rk + tail_off);
			for (int r = k + 1; r < m; ++r) {
				double *r0 = a + (size_t)r * (size_t)lda;
				double f0 = use_inv ? (r0[k] * inv_diag) : (r0[k] / diag);
				r0[k] = f0;
				__m256d vf0 = _mm256_set1_pd(f0);
				double *d0 = r0 + k + 1;
				__m256d x0 = _mm256_loadu_pd(d0);
				__m256d x1 = _mm256_loadu_pd(d0 + 4);
				__m256d x2 = _mm256_loadu_pd(d0 + tail_off);
				x0 = _mm256_fnmadd_pd(vf0, v0, x0);
				x1 = _mm256_fnmadd_pd(vf0, v1, x1);
				x2 = _mm256_fnmadd_pd(vf0, v2, x2);
				_mm256_storeu_pd(d0, x0);
				_mm256_storeu_pd(d0 + 4, x1);
				_mm256_storeu_pd(d0 + tail_off, x2);
			}
		} else {
			for (int r = k + 1; r < m; ++r) {
				double *r0 = a + (size_t)r * (size_t)lda;
				double f0 = use_inv ? (r0[k] * inv_diag) : (r0[k] / diag);
				r0[k] = f0;
				__m256d vf0 = _mm256_set1_pd(f0);
				double *d0 = r0 + k + 1;
				int j = 0;
				for (; j + 8 <= rem; j += 8) {
					__m256d x0 = _mm256_loadu_pd(d0 + j);
					__m256d x1 = _mm256_loadu_pd(d0 + j + 4);
					x0 = _mm256_fnmadd_pd(vf0, _mm256_loadu_pd(rk + j), x0);
					x1 = _mm256_fnmadd_pd(vf0, _mm256_loadu_pd(rk + j + 4), x1);
					_mm256_storeu_pd(d0 + j, x0);
					_mm256_storeu_pd(d0 + j + 4, x1);
				}
				for (; j + 4 <= rem; j += 4) {
					__m256d x0 = _mm256_loadu_pd(d0 + j);
					x0 = _mm256_fnmadd_pd(vf0, _mm256_loadu_pd(rk + j), x0);
					_mm256_storeu_pd(d0 + j, x0);
				}
				for (; j < rem; ++j) {
					d0[j] -= f0 * rk[j];
				}
			}
		}
	}
}

// Row-major left lower unit TRSM: solves L * X = B (m x n), overwriting B.
// Uses recursive splitting to turn large solves into AVX2+FMA dgemm updates,
// and a 4-row-blocked register kernel for small triangles.
__attribute__((target("avx2,fma")))
static void vsl_rm_dtrsm_llnu_avx2(int m, int n, const double *l, int ldl, double *b, int ldb) {
	if (m <= 1 || n <= 0) {
		return;
	}
	if (m > 16 && n >= 8) {
		int m1 = m / 2;
		if (m1 >= 16) {
			m1 &= ~7;
		} else if (m1 >= 8) {
			m1 &= ~3;
		}
		int m2 = m - m1;
		vsl_rm_dtrsm_llnu_avx2(m1, n, l, ldl, b, ldb);
		vsl_blas_dgemm_avx2(0, 0, m2, n, m1, -1.0, l + (size_t)m1 * (size_t)ldl, ldl, b, ldb,
			1.0, b + (size_t)m1 * (size_t)ldb, ldb);
		vsl_rm_dtrsm_llnu_avx2(m2, n, l + (size_t)m1 * (size_t)ldl + m1, ldl,
			b + (size_t)m1 * (size_t)ldb, ldb);
		return;
	}

	int j = 0;
	for (; j + 8 <= n; j += 8) {
		int i = 0;
		for (; i + 4 <= m; i += 4) {
			const double *l0 = l + (size_t)(i + 0) * (size_t)ldl;
			const double *l1 = l0 + ldl;
			const double *l2 = l1 + ldl;
			const double *l3 = l2 + ldl;
			double *br0 = b + (size_t)(i + 0) * (size_t)ldb + j;
			double *br1 = br0 + ldb;
			double *br2 = br1 + ldb;
			double *br3 = br2 + ldb;
			__m256d c00 = _mm256_loadu_pd(br0);
			__m256d c01 = _mm256_loadu_pd(br0 + 4);
			__m256d c10 = _mm256_loadu_pd(br1);
			__m256d c11 = _mm256_loadu_pd(br1 + 4);
			__m256d c20 = _mm256_loadu_pd(br2);
			__m256d c21 = _mm256_loadu_pd(br2 + 4);
			__m256d c30 = _mm256_loadu_pd(br3);
			__m256d c31 = _mm256_loadu_pd(br3 + 4);
			for (int k = 0; k < i; ++k) {
				const double *bk = b + (size_t)k * (size_t)ldb + j;
				__m256d x0 = _mm256_loadu_pd(bk);
				__m256d x1 = _mm256_loadu_pd(bk + 4);
				__m256d a0 = _mm256_broadcast_sd(l0 + k);
				__m256d a1 = _mm256_broadcast_sd(l1 + k);
				__m256d a2 = _mm256_broadcast_sd(l2 + k);
				__m256d a3 = _mm256_broadcast_sd(l3 + k);
				c00 = _mm256_fnmadd_pd(a0, x0, c00);
				c01 = _mm256_fnmadd_pd(a0, x1, c01);
				c10 = _mm256_fnmadd_pd(a1, x0, c10);
				c11 = _mm256_fnmadd_pd(a1, x1, c11);
				c20 = _mm256_fnmadd_pd(a2, x0, c20);
				c21 = _mm256_fnmadd_pd(a2, x1, c21);
				c30 = _mm256_fnmadd_pd(a3, x0, c30);
				c31 = _mm256_fnmadd_pd(a3, x1, c31);
			}
			_mm256_storeu_pd(br0, c00);
			_mm256_storeu_pd(br0 + 4, c01);
			__m256d l10 = _mm256_broadcast_sd(l1 + i);
			c10 = _mm256_fnmadd_pd(l10, c00, c10);
			c11 = _mm256_fnmadd_pd(l10, c01, c11);
			_mm256_storeu_pd(br1, c10);
			_mm256_storeu_pd(br1 + 4, c11);
			__m256d l20 = _mm256_broadcast_sd(l2 + i);
			__m256d l21 = _mm256_broadcast_sd(l2 + i + 1);
			c20 = _mm256_fnmadd_pd(l20, c00, c20);
			c21 = _mm256_fnmadd_pd(l20, c01, c21);
			c20 = _mm256_fnmadd_pd(l21, c10, c20);
			c21 = _mm256_fnmadd_pd(l21, c11, c21);
			_mm256_storeu_pd(br2, c20);
			_mm256_storeu_pd(br2 + 4, c21);
			__m256d l30 = _mm256_broadcast_sd(l3 + i);
			__m256d l31 = _mm256_broadcast_sd(l3 + i + 1);
			__m256d l32 = _mm256_broadcast_sd(l3 + i + 2);
			c30 = _mm256_fnmadd_pd(l30, c00, c30);
			c31 = _mm256_fnmadd_pd(l30, c01, c31);
			c30 = _mm256_fnmadd_pd(l31, c10, c30);
			c31 = _mm256_fnmadd_pd(l31, c11, c31);
			c30 = _mm256_fnmadd_pd(l32, c20, c30);
			c31 = _mm256_fnmadd_pd(l32, c21, c31);
			_mm256_storeu_pd(br3, c30);
			_mm256_storeu_pd(br3 + 4, c31);
		}
		for (; i < m; ++i) {
			const double *li = l + (size_t)i * (size_t)ldl;
			double *bri = b + (size_t)i * (size_t)ldb + j;
			__m256d c0 = _mm256_loadu_pd(bri);
			__m256d c1 = _mm256_loadu_pd(bri + 4);
			for (int k = 0; k < i; ++k) {
				const double *bk = b + (size_t)k * (size_t)ldb + j;
				__m256d a0 = _mm256_broadcast_sd(li + k);
				c0 = _mm256_fnmadd_pd(a0, _mm256_loadu_pd(bk), c0);
				c1 = _mm256_fnmadd_pd(a0, _mm256_loadu_pd(bk + 4), c1);
			}
			_mm256_storeu_pd(bri, c0);
			_mm256_storeu_pd(bri + 4, c1);
		}
	}
	for (; j + 4 <= n; j += 4) {
		for (int i = 1; i < m; ++i) {
			const double *li = l + (size_t)i * (size_t)ldl;
			double *bri = b + (size_t)i * (size_t)ldb + j;
			__m256d c0 = _mm256_loadu_pd(bri);
			for (int k = 0; k < i; ++k) {
				const double *bk = b + (size_t)k * (size_t)ldb + j;
				c0 = _mm256_fnmadd_pd(_mm256_broadcast_sd(li + k), _mm256_loadu_pd(bk), c0);
			}
			_mm256_storeu_pd(bri, c0);
		}
	}
	for (; j < n; ++j) {
		for (int i = 1; i < m; ++i) {
			const double *li = l + (size_t)i * (size_t)ldl;
			double sum = b[(size_t)i * (size_t)ldb + j];
			for (int k = 0; k < i; ++k) {
				sum -= li[k] * b[(size_t)k * (size_t)ldb + j];
			}
			b[(size_t)i * (size_t)ldb + j] = sum;
		}
	}
}

// Row-major left upper non-unit TRSM: solves U * X = B (m x n), overwriting B.
__attribute__((target("avx2,fma")))
static void vsl_rm_dtrsm_lun_avx2(int m, int n, const double *u, int ldu, double *b, int ldb) {
	if (m <= 0 || n <= 0) {
		return;
	}
	if (m > 16 && n >= 8) {
		int m1 = m / 2;
		if (m1 >= 16) {
			m1 &= ~7;
		} else if (m1 >= 8) {
			m1 &= ~3;
		}
		int m2 = m - m1;
		vsl_rm_dtrsm_lun_avx2(m2, n, u + (size_t)m1 * (size_t)ldu + m1, ldu,
			b + (size_t)m1 * (size_t)ldb, ldb);
		vsl_blas_dgemm_avx2(0, 0, m1, n, m2, -1.0, u + m1, ldu, b + (size_t)m1 * (size_t)ldb, ldb,
			1.0, b, ldb);
		vsl_rm_dtrsm_lun_avx2(m1, n, u, ldu, b, ldb);
		return;
	}

	int j = 0;
	for (; j + 8 <= n; j += 8) {
		for (int i = m - 1; i >= 0; --i) {
			const double *ui = u + (size_t)i * (size_t)ldu;
			double *bri = b + (size_t)i * (size_t)ldb + j;
			__m256d c0 = _mm256_loadu_pd(bri);
			__m256d c1 = _mm256_loadu_pd(bri + 4);
			for (int k = i + 1; k < m; ++k) {
				const double *bk = b + (size_t)k * (size_t)ldb + j;
				__m256d a0 = _mm256_broadcast_sd(ui + k);
				c0 = _mm256_fnmadd_pd(a0, _mm256_loadu_pd(bk), c0);
				c1 = _mm256_fnmadd_pd(a0, _mm256_loadu_pd(bk + 4), c1);
			}
			__m256d inv_d = _mm256_set1_pd(1.0 / ui[i]);
			_mm256_storeu_pd(bri, _mm256_mul_pd(c0, inv_d));
			_mm256_storeu_pd(bri + 4, _mm256_mul_pd(c1, inv_d));
		}
	}
	for (; j + 4 <= n; j += 4) {
		for (int i = m - 1; i >= 0; --i) {
			const double *ui = u + (size_t)i * (size_t)ldu;
			double *bri = b + (size_t)i * (size_t)ldb + j;
			__m256d c0 = _mm256_loadu_pd(bri);
			for (int k = i + 1; k < m; ++k) {
				const double *bk = b + (size_t)k * (size_t)ldb + j;
				c0 = _mm256_fnmadd_pd(_mm256_broadcast_sd(ui + k), _mm256_loadu_pd(bk), c0);
			}
			__m256d inv_d = _mm256_set1_pd(1.0 / ui[i]);
			_mm256_storeu_pd(bri, _mm256_mul_pd(c0, inv_d));
		}
	}
	for (; j < n; ++j) {
		for (int i = m - 1; i >= 0; --i) {
			const double *ui = u + (size_t)i * (size_t)ldu;
			double sum = b[(size_t)i * (size_t)ldb + j];
			for (int k = i + 1; k < m; ++k) {
				sum -= ui[k] * b[(size_t)k * (size_t)ldb + j];
			}
			b[(size_t)i * (size_t)ldb + j] = sum / ui[i];
		}
	}
}

__attribute__((target("avx2,fma")))
static inline __m256d vsl_hsum4_pd(__m256d s0, __m256d s1, __m256d s2, __m256d s3) {
	__m256d t01 = _mm256_hadd_pd(s0, s1);
	__m256d t23 = _mm256_hadd_pd(s2, s3);
	__m256d lo = _mm256_permute2f128_pd(t01, t23, 0x20);
	__m256d hi = _mm256_permute2f128_pd(t01, t23, 0x31);
	return _mm256_add_pd(lo, hi);
}

// Fast contiguous single-RHS forward solve L * x = x (unit lower triangular).
__attribute__((target("avx2,fma")))
static void vsl_rm_dtrsv_llnu_avx2(int n, const double *l, int ldl, double *x) {
	int i = 0;
	for (; i + 4 <= n; i += 4) {
		const double *r0 = l + (size_t)(i + 0) * (size_t)ldl;
		const double *r1 = r0 + ldl;
		const double *r2 = r1 + ldl;
		const double *r3 = r2 + ldl;
		__m256d s0 = _mm256_setzero_pd();
		__m256d s1 = _mm256_setzero_pd();
		__m256d s2 = _mm256_setzero_pd();
		__m256d s3 = _mm256_setzero_pd();
		int j = 0;
		for (; j + 4 <= i; j += 4) {
			__m256d vx = _mm256_loadu_pd(x + j);
			s0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0 + j), vx, s0);
			s1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1 + j), vx, s1);
			s2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2 + j), vx, s2);
			s3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3 + j), vx, s3);
		}
		__attribute__((aligned(32))) double sums[4];
		_mm256_store_pd(sums, vsl_hsum4_pd(s0, s1, s2, s3));
		double d0 = sums[0];
		double d1 = sums[1];
		double d2 = sums[2];
		double d3 = sums[3];
		for (; j < i; ++j) {
			double xj = x[j];
			d0 += r0[j] * xj;
			d1 += r1[j] * xj;
			d2 += r2[j] * xj;
			d3 += r3[j] * xj;
		}
		double x0 = x[i + 0] - d0;
		double x1 = x[i + 1] - d1 - r1[i] * x0;
		double x2 = x[i + 2] - d2 - r2[i] * x0 - r2[i + 1] * x1;
		double x3 = x[i + 3] - d3 - r3[i] * x0 - r3[i + 1] * x1 - r3[i + 2] * x2;
		x[i + 0] = x0;
		x[i + 1] = x1;
		x[i + 2] = x2;
		x[i + 3] = x3;
	}
	for (; i < n; ++i) {
		const double *ri = l + (size_t)i * (size_t)ldl;
		__m256d s0 = _mm256_setzero_pd();
		int j = 0;
		for (; j + 4 <= i; j += 4) {
			s0 = _mm256_fmadd_pd(_mm256_loadu_pd(ri + j), _mm256_loadu_pd(x + j), s0);
		}
		__attribute__((aligned(32))) double t[4];
		_mm256_store_pd(t, s0);
		double sum = (t[0] + t[1]) + (t[2] + t[3]);
		for (; j < i; ++j) {
			sum += ri[j] * x[j];
		}
		x[i] -= sum;
	}
}

// Fast contiguous single-RHS backward solve U * x = x (non-unit upper triangular).
__attribute__((target("avx2,fma")))
static void vsl_rm_dtrsv_lun_avx2(int n, const double *u, int ldu, double *x) {
	int i = n - 4;
	for (; i >= 0; i -= 4) {
		const double *r0 = u + (size_t)(i + 0) * (size_t)ldu;
		const double *r1 = r0 + ldu;
		const double *r2 = r1 + ldu;
		const double *r3 = r2 + ldu;
		__m256d s0 = _mm256_setzero_pd();
		__m256d s1 = _mm256_setzero_pd();
		__m256d s2 = _mm256_setzero_pd();
		__m256d s3 = _mm256_setzero_pd();
		int j = i + 4;
		for (; j + 4 <= n; j += 4) {
			__m256d vx = _mm256_loadu_pd(x + j);
			s0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0 + j), vx, s0);
			s1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1 + j), vx, s1);
			s2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2 + j), vx, s2);
			s3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3 + j), vx, s3);
		}
		__attribute__((aligned(32))) double sums[4];
		_mm256_store_pd(sums, vsl_hsum4_pd(s0, s1, s2, s3));
		double d0 = sums[0];
		double d1 = sums[1];
		double d2 = sums[2];
		double d3 = sums[3];
		for (; j < n; ++j) {
			double xj = x[j];
			d0 += r0[j] * xj;
			d1 += r1[j] * xj;
			d2 += r2[j] * xj;
			d3 += r3[j] * xj;
		}
		double x3 = (x[i + 3] - d3) / r3[i + 3];
		double x2 = (x[i + 2] - d2 - r2[i + 3] * x3) / r2[i + 2];
		double x1 = (x[i + 1] - d1 - r1[i + 2] * x2 - r1[i + 3] * x3) / r1[i + 1];
		double x0 = (x[i + 0] - d0 - r0[i + 1] * x1 - r0[i + 2] * x2 - r0[i + 3] * x3) / r0[i];
		x[i + 3] = x3;
		x[i + 2] = x2;
		x[i + 1] = x1;
		x[i + 0] = x0;
	}
	for (i += 3; i >= 0; --i) {
		const double *ri = u + (size_t)i * (size_t)ldu;
		__m256d s0 = _mm256_setzero_pd();
		int j = i + 1;
		for (; j + 4 <= n; j += 4) {
			s0 = _mm256_fmadd_pd(_mm256_loadu_pd(ri + j), _mm256_loadu_pd(x + j), s0);
		}
		__attribute__((aligned(32))) double t[4];
		_mm256_store_pd(t, s0);
		double sum = (t[0] + t[1]) + (t[2] + t[3]);
		for (; j < n; ++j) {
			sum += ri[j] * x[j];
		}
		x[i] = (x[i] - sum) / ri[i];
	}
}

// Recursive row-major LU factorization with partial pivoting.
__attribute__((target("avx2,fma")))
static void vsl_rm_dgetrf_rec(int m, int n, double *a, int lda, intptr_t *ipiv,
	int abort_on_singular, int *info) {
	int mn = m < n ? m : n;
	if (mn <= 12) {
		vsl_rm_dgetf2_avx2(m, n, a, lda, ipiv, abort_on_singular, info);
		return;
	}
	int n1 = mn / 2;
	if (n1 >= 16) {
		n1 &= ~7;
	} else if (n1 >= 8) {
		n1 &= ~3;
	}
	int n2 = n - n1;

	// 1. Factor left m x n1 panel.
	vsl_rm_dgetrf_rec(m, n1, a, lda, ipiv, abort_on_singular, info);
	if (abort_on_singular && *info != 0) {
		return;
	}

	// 2. Apply panel pivots to right n2 columns.
	vsl_rm_dlaswp_avx2(n2, a + n1, lda, 0, n1, ipiv, 1);

	// 3. Solve L11 * U12 = A12.
	vsl_rm_dtrsm_llnu_avx2(n1, n2, a, lda, a + n1, lda);

	if (m > n1) {
		// 4. Trailing submatrix update A22 -= L21 * U12 via packed AVX2+FMA dgemm.
		vsl_blas_dgemm_avx2(0, 0, m - n1, n2, n1, -1.0, a + (size_t)n1 * (size_t)lda, lda, a + n1,
			lda, 1.0, a + (size_t)n1 * (size_t)lda + n1, lda);

		// 5. Factor bottom-right (m - n1) x n2 submatrix.
		int info2 = 0;
		vsl_rm_dgetrf_rec(m - n1, n2, a + (size_t)n1 * (size_t)lda + n1, lda, ipiv + n1,
			abort_on_singular, &info2);
		int mn2 = (m - n1) < n2 ? (m - n1) : n2;
		for (int i = 0; i < mn2; ++i) {
			ipiv[n1 + i] += n1;
		}
		if (info2 != 0 && *info == 0) {
			*info = n1 + info2;
		}
		if (abort_on_singular && info2 != 0) {
			return;
		}

		// 6. Apply bottom-right pivots to left n1 columns.
		vsl_rm_dlaswp_avx2(n1, a, lda, n1, n1 + mn2, ipiv, 1);
	}
}

#endif

// vsl_lapack_dgetrf_rm_avx2 performs row-major LU factorization with partial
// pivoting using recursive AVX2+FMA kernels. Returns 1 if executed, 0 to fall back.
int vsl_lapack_dgetrf_rm_avx2(int m, int n, double *a, int lda, intptr_t *ipiv, int one_based,
	int abort_on_singular, int *out_info) {
#if defined(VSL_DGESV_HAS_AVX2_FMA)
	if (!vsl_dgesv_avx2_fma_supported()) {
		return 0;
	}
	int mn = m < n ? m : n;
	int info = 0;
	if (mn > 0) {
		int pad_slot = -1;
		double *work = NULL;
		int ldp = lda;
		if (vsl_dgesv_should_pad(m, n, lda)) {
			ldp = vsl_dgesv_padded_ld(n);
			work = vsl_dgesv_acquire_pad((size_t)m * (size_t)ldp, &pad_slot);
		}
		if (work != NULL) {
			vsl_dgesv_copy_rows(m, n, a, lda, work, ldp);
			vsl_rm_dgetrf_rec(m, n, work, ldp, ipiv, abort_on_singular, &info);
			vsl_dgesv_copy_rows(m, n, work, ldp, a, lda);
			vsl_dgesv_release_pad(pad_slot);
		} else {
			vsl_rm_dgetrf_rec(m, n, a, lda, ipiv, abort_on_singular, &info);
		}
		if (one_based) {
			int count = (abort_on_singular && info > 0) ? info : mn;
			for (int i = 0; i < count; ++i) {
				ipiv[i] += 1;
			}
		}
	}
	*out_info = info;
	return 1;
#else
	(void)m;
	(void)n;
	(void)a;
	(void)lda;
	(void)ipiv;
	(void)one_based;
	(void)abort_on_singular;
	(void)out_info;
	return 0;
#endif
}

// vsl_lapack_dgetrs_rm_no_trans_avx2 solves A * X = B using row-major LU factors
// (no-transpose case). ipiv is 0-based when one_based == 0, 1-based otherwise.
int vsl_lapack_dgetrs_rm_no_trans_avx2(int n, int nrhs, const double *a, int lda,
	const intptr_t *ipiv, int one_based, double *b, int ldb) {
#if defined(VSL_DGESV_HAS_AVX2_FMA)
	if (!vsl_dgesv_avx2_fma_supported()) {
		return 0;
	}
	if (n <= 0 || nrhs <= 0) {
		return 1;
	}
	if (nrhs == 1 && ldb == 1) {
		for (int k = 0; k < n; ++k) {
			int piv = (int)ipiv[k] - one_based;
			if (piv != k) {
				double t = b[k];
				b[k] = b[piv];
				b[piv] = t;
			}
		}
		vsl_rm_dtrsv_llnu_avx2(n, a, lda, b);
		vsl_rm_dtrsv_lun_avx2(n, a, lda, b);
		return 1;
	}
	for (int k = 0; k < n; ++k) {
		int piv = (int)ipiv[k] - one_based;
		if (piv != k) {
			vsl_rm_swap_rows_avx2(nrhs, b + (size_t)k * (size_t)ldb,
				b + (size_t)piv * (size_t)ldb);
		}
	}
	vsl_rm_dtrsm_llnu_avx2(n, nrhs, a, lda, b, ldb);
	vsl_rm_dtrsm_lun_avx2(n, nrhs, a, lda, b, ldb);
	return 1;
#else
	(void)n;
	(void)nrhs;
	(void)a;
	(void)lda;
	(void)ipiv;
	(void)one_based;
	(void)b;
	(void)ldb;
	return 0;
#endif
}

// vsl_lapack_dgesv_rm_avx2 solves A * X = B in place for row-major A and B.
// Returns 1 if handled by AVX2+FMA, 0 to fall back to pure V.
int vsl_lapack_dgesv_rm_avx2(int n, int nrhs, double *a, int lda, intptr_t *ipiv, int one_based,
	double *b, int ldb, int *out_info) {
#if defined(VSL_DGESV_HAS_AVX2_FMA)
	if (!vsl_dgesv_avx2_fma_supported()) {
		return 0;
	}
	int info = 0;
	if (n == 0) {
		*out_info = 0;
		return 1;
	}
	int pad_slot = -1;
	double *work = NULL;
	int ldp = lda;
	if (vsl_dgesv_should_pad(n, n, lda)) {
		ldp = vsl_dgesv_padded_ld(n);
		work = vsl_dgesv_acquire_pad((size_t)n * (size_t)ldp, &pad_slot);
	}
	double *af = work != NULL ? work : a;
	int ldaf = work != NULL ? ldp : lda;
	if (work != NULL) {
		vsl_dgesv_copy_rows(n, n, a, lda, work, ldp);
	}
	vsl_rm_dgetrf_rec(n, n, af, ldaf, ipiv, 1, &info);
	if (info != 0) {
		if (work != NULL) {
			vsl_dgesv_copy_rows(n, n, work, ldp, a, lda);
			vsl_dgesv_release_pad(pad_slot);
		}
		if (one_based) {
			for (int i = 0; i < info; ++i) {
				ipiv[i] += 1;
			}
		}
		*out_info = info;
		return 1;
	}
	if (nrhs > 0) {
		if (nrhs == 1 && ldb == 1) {
			for (int k = 0; k < n; ++k) {
				int piv = (int)ipiv[k];
				if (piv != k) {
					double t = b[k];
					b[k] = b[piv];
					b[piv] = t;
				}
			}
			vsl_rm_dtrsv_llnu_avx2(n, af, ldaf, b);
			vsl_rm_dtrsv_lun_avx2(n, af, ldaf, b);
		} else {
			vsl_rm_dlaswp_avx2(nrhs, b, ldb, 0, n, ipiv, 1);
			vsl_rm_dtrsm_llnu_avx2(n, nrhs, af, ldaf, b, ldb);
			vsl_rm_dtrsm_lun_avx2(n, nrhs, af, ldaf, b, ldb);
		}
	}
	if (work != NULL) {
		vsl_dgesv_copy_rows(n, n, work, ldp, a, lda);
		vsl_dgesv_release_pad(pad_slot);
	}
	if (one_based) {
		for (int i = 0; i < n; ++i) {
			ipiv[i] += 1;
		}
	}
	*out_info = 0;
	return 1;
#else
	(void)n;
	(void)nrhs;
	(void)a;
	(void)lda;
	(void)ipiv;
	(void)one_based;
	(void)b;
	(void)ldb;
	(void)out_info;
	return 0;
#endif
}
