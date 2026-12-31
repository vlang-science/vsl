module la

import math

const gemm_tile_m = 64
const gemm_tile_n = 64
const gemm_tile_k = 64

// dot_fast computes the pure-V dot product of `u` and `v` using 4-wide
// unrolled accumulators and zero heap allocations.
@[direct_array_access]
pub fn dot_fast(u []f64, v []f64) f64 {
	if u.len != v.len {
		panic('la.dot_fast: u.len (${u.len}) != v.len (${v.len})')
	}
	n := u.len
	mut sum0 := 0.0
	mut sum1 := 0.0
	mut sum2 := 0.0
	mut sum3 := 0.0
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		sum0 += u[i] * v[i]
		sum1 += u[i + 1] * v[i + 1]
		sum2 += u[i + 2] * v[i + 2]
		sum3 += u[i + 3] * v[i + 3]
	}
	mut total := (sum0 + sum1) + (sum2 + sum3)
	for ; i < n; i++ {
		total += u[i] * v[i]
	}
	return total
}

// axpy_fast computes `y[i] += alpha * x[i]` in place using a 4-wide unrolled
// pure-V loop with zero heap allocations.
@[direct_array_access]
pub fn axpy_fast(alpha f64, x []f64, mut y []f64) {
	if x.len != y.len {
		panic('la.axpy_fast: x.len (${x.len}) != y.len (${y.len})')
	}
	n := x.len
	if alpha == 0.0 || n == 0 {
		return
	}
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		y[i] += alpha * x[i]
		y[i + 1] += alpha * x[i + 1]
		y[i + 2] += alpha * x[i + 2]
		y[i + 3] += alpha * x[i + 3]
	}
	for ; i < n; i++ {
		y[i] += alpha * x[i]
	}
}

// nrm2_fast returns the Euclidean norm of `x` using a 4-wide unrolled pure-V
// fast path with automatic scaling fallback to prevent overflow or underflow.
@[direct_array_access]
pub fn nrm2_fast(x []f64) f64 {
	n := x.len
	if n == 0 {
		return 0.0
	}
	mut sum0 := 0.0
	mut sum1 := 0.0
	mut sum2 := 0.0
	mut sum3 := 0.0
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		x0 := x[i]
		x1 := x[i + 1]
		x2 := x[i + 2]
		x3 := x[i + 3]
		sum0 += x0 * x0
		sum1 += x1 * x1
		sum2 += x2 * x2
		sum3 += x3 * x3
	}
	mut ssq := (sum0 + sum1) + (sum2 + sum3)
	for ; i < n; i++ {
		xi := x[i]
		ssq += xi * xi
	}
	if math.is_nan(ssq) {
		// Check whether an input is genuinely NaN vs overflow in intermediate sum.
		for v in x {
			if math.is_nan(v) {
				return v
			}
		}
	}
	// Fast path for normal finite magnitudes (no overflow/underflow risk).
	if ssq > 1.0e-290 && ssq < 1.0e+290 {
		return math.sqrt(ssq)
	}
	if ssq == 0.0 {
		// Verify no non-zero subnormal underflowed when squared.
		mut any_nonzero := false
		for v in x {
			if v != 0.0 {
				any_nonzero = true
				break
			}
		}
		if !any_nonzero {
			return 0.0
		}
	}
	// Overflow/underflow-safe scaled fallback.
	mut scale := 0.0
	mut scaled_ssq := 1.0
	mut has_non_zero := false
	for v in x {
		if math.is_nan(v) {
			return v
		}
		av := math.abs(v)
		if av == 0.0 {
			continue
		}
		if math.is_inf(av, 1) {
			return av
		}
		if !has_non_zero {
			scale = av
			scaled_ssq = 1.0
			has_non_zero = true
		} else if scale < av {
			ratio := scale / av
			scaled_ssq = 1.0 + scaled_ssq * ratio * ratio
			scale = av
		} else {
			ratio := av / scale
			scaled_ssq += ratio * ratio
		}
	}
	if !has_non_zero {
		return 0.0
	}
	return scale * math.sqrt(scaled_ssq)
}

// add_inplace computes `out[i] = a[i] + b[i]` in place using a 4-wide unrolled
// loop with zero heap allocations. Aliasing `out` with `a` or `b` is safe.
@[direct_array_access]
pub fn add_inplace(mut out []f64, a []f64, b []f64) {
	if a.len != b.len || out.len != a.len {
		panic('la.add_inplace: length mismatch out=${out.len}, a=${a.len}, b=${b.len}')
	}
	n := a.len
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		out[i] = a[i] + b[i]
		out[i + 1] = a[i + 1] + b[i + 1]
		out[i + 2] = a[i + 2] + b[i + 2]
		out[i + 3] = a[i + 3] + b[i + 3]
	}
	for ; i < n; i++ {
		out[i] = a[i] + b[i]
	}
}

// mul_inplace computes `out[i] = a[i] * b[i]` in place using a 4-wide unrolled
// loop with zero heap allocations. Aliasing `out` with `a` or `b` is safe.
@[direct_array_access]
pub fn mul_inplace(mut out []f64, a []f64, b []f64) {
	if a.len != b.len || out.len != a.len {
		panic('la.mul_inplace: length mismatch out=${out.len}, a=${a.len}, b=${b.len}')
	}
	n := a.len
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		out[i] = a[i] * b[i]
		out[i + 1] = a[i + 1] * b[i + 1]
		out[i + 2] = a[i + 2] * b[i + 2]
		out[i + 3] = a[i + 3] * b[i + 3]
	}
	for ; i < n; i++ {
		out[i] = a[i] * b[i]
	}
}

// fma_inplace computes `out[i] = a[i] * b[i] + c[i]` in place using a 4-wide
// unrolled loop with zero heap allocations. Aliasing `out` with inputs is safe.
@[direct_array_access]
pub fn fma_inplace(mut out []f64, a []f64, b []f64, c []f64) {
	if a.len != b.len || a.len != c.len || out.len != a.len {
		panic('la.fma_inplace: length mismatch out=${out.len}, a=${a.len}, b=${b.len}, c=${c.len}')
	}
	n := a.len
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		out[i] = a[i] * b[i] + c[i]
		out[i + 1] = a[i + 1] * b[i + 1] + c[i + 1]
		out[i + 2] = a[i + 2] * b[i + 2] + c[i + 2]
		out[i + 3] = a[i + 3] * b[i + 3] + c[i + 3]
	}
	for ; i < n; i++ {
		out[i] = a[i] * b[i] + c[i]
	}
}

// matvec_fast computes `y = a * x` in place using a 4-wide unrolled pure-V
// row-major kernel with zero heap allocations.
@[direct_array_access]
pub fn matvec_fast(mut y []f64, a &Matrix[f64], x []f64) {
	if a.m < 0 || a.n < 0 || a.data.len < a.m * a.n {
		panic('la.matvec_fast: invalid matrix storage ${a.m}x${a.n} (data=${a.data.len})')
	}
	if x.len != a.n || y.len != a.m {
		panic('la.matvec_fast: dimension mismatch a=${a.m}x${a.n}, x=${x.len}, y=${y.len}')
	}
	rows := a.m
	cols := a.n
	adata := a.data
	for i in 0 .. rows {
		row_off := i * cols
		mut s0 := 0.0
		mut s1 := 0.0
		mut s2 := 0.0
		mut s3 := 0.0
		mut j := 0
		for ; j + 4 <= cols; j += 4 {
			s0 += adata[row_off + j] * x[j]
			s1 += adata[row_off + j + 1] * x[j + 1]
			s2 += adata[row_off + j + 2] * x[j + 2]
			s3 += adata[row_off + j + 3] * x[j + 3]
		}
		mut sum := (s0 + s1) + (s2 + s3)
		for ; j < cols; j++ {
			sum += adata[row_off + j] * x[j]
		}
		y[i] = sum
	}
}

// gemm_tiled computes `c = alpha * a * b + beta * c` using a cache-blocked
// pure-V i-k-j kernel with 4-wide unrolled inner updates and zero allocations.
@[direct_array_access]
pub fn gemm_tiled(mut c Matrix[f64], alpha f64, a &Matrix[f64], b &Matrix[f64], beta f64) {
	if a.m < 0 || a.n < 0 || b.m < 0 || b.n < 0 || c.m < 0 || c.n < 0 || a.n != b.m
		|| c.m != a.m || c.n != b.n || a.data.len < a.m * a.n || b.data.len < b.m * b.n
		|| c.data.len < c.m * c.n {
		panic('la.gemm_tiled: incompatible matrix dimensions a=${a.m}x${a.n}, b=${b.m}x${b.n}, c=${c.m}x${c.n}')
	}
	m := a.m
	n := b.n
	k_dim := a.n
	if m == 0 || n == 0 {
		return
	}
	total_c := m * n
	if beta == 0.0 {
		for idx in 0 .. total_c {
			c.data[idx] = 0.0
		}
	} else if beta != 1.0 {
		for idx in 0 .. total_c {
			c.data[idx] *= beta
		}
	}
	if alpha == 0.0 || k_dim == 0 {
		return
	}
	adata := a.data
	bdata := b.data
	for ii := 0; ii < m; ii += gemm_tile_m {
		i_end := math.min(ii + gemm_tile_m, m)
		for kk := 0; kk < k_dim; kk += gemm_tile_k {
			k_end := math.min(kk + gemm_tile_k, k_dim)
			for jj := 0; jj < n; jj += gemm_tile_n {
				j_end := math.min(jj + gemm_tile_n, n)
				for i := ii; i < i_end; i++ {
					a_row := i * k_dim
					c_row := i * n
					for k := kk; k < k_end; k++ {
						aik := alpha * adata[a_row + k]
						if aik == 0.0 {
							continue
						}
						b_row := k * n
						mut j := jj
						for ; j + 4 <= j_end; j += 4 {
							c.data[c_row + j] += aik * bdata[b_row + j]
							c.data[c_row + j + 1] += aik * bdata[b_row + j + 1]
							c.data[c_row + j + 2] += aik * bdata[b_row + j + 2]
							c.data[c_row + j + 3] += aik * bdata[b_row + j + 3]
						}
						for ; j < j_end; j++ {
							c.data[c_row + j] += aik * bdata[b_row + j]
						}
					}
				}
			}
		}
	}
}
