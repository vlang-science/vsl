module float64

import simd

// axpy_unitary computes y[i] += alpha * x[i] for unitary strides.
// Length validation allows direct indexed access in the hot loop.
@[direct_array_access]
pub fn axpy_unitary(alpha f64, x []f64, mut y []f64) {
	if y.len < x.len {
		panic('axpy_unitary: destination is shorter than source')
	}
	va := simd.splat_f64x4(alpha)
	mut i := 0
	for ; i + 8 <= x.len; i += 8 {
		vx0 := simd.load_f64x4_at(x, i)
		vy0 := simd.load_f64x4_at(y, i)
		vx1 := simd.load_f64x4_at(x, i + 4)
		vy1 := simd.load_f64x4_at(y, i + 4)
		vx0.mul_add(va, vy0).store_at(mut y, i)
		vx1.mul_add(va, vy1).store_at(mut y, i + 4)
	}
	for ; i + 4 <= x.len; i += 4 {
		vx := simd.load_f64x4_at(x, i)
		vy := simd.load_f64x4_at(y, i)
		vx.mul_add(va, vy).store_at(mut y, i)
	}
	for ; i < x.len; i++ {
		y[i] += alpha * x[i]
	}
}

// axpy_unitary_to computes dst[i] = alpha * x[i] + y[i] for unitary strides.
// Length validation allows direct indexed access in the hot loop.
@[direct_array_access]
pub fn axpy_unitary_to(mut dst []f64, alpha f64, x []f64, y []f64) {
	if dst.len < x.len || y.len < x.len {
		panic('axpy_unitary_to: destination or addend is shorter than source')
	}
	va := simd.splat_f64x4(alpha)
	mut i := 0
	for ; i + 8 <= x.len; i += 8 {
		vx0 := simd.load_f64x4_at(x, i)
		vy0 := simd.load_f64x4_at(y, i)
		vx1 := simd.load_f64x4_at(x, i + 4)
		vy1 := simd.load_f64x4_at(y, i + 4)
		vx0.mul_add(va, vy0).store_at(mut dst, i)
		vx1.mul_add(va, vy1).store_at(mut dst, i + 4)
	}
	for ; i + 4 <= x.len; i += 4 {
		vx := simd.load_f64x4_at(x, i)
		vy := simd.load_f64x4_at(y, i)
		vx.mul_add(va, vy).store_at(mut dst, i)
	}
	for ; i < x.len; i++ {
		dst[i] = alpha * x[i] + y[i]
	}
}

// axpy_inc computes y[iy + i*incY] += alpha * x[ix + i*incX] for strided slices.
@[noalloc]
pub fn axpy_inc(alpha f64, x []f64, mut y []f64, n u32, incX u32, incY u32, ix u32, iy u32) {
	mut ix_ := ix
	mut iy_ := iy
	for i := 0; i < int(n); i++ {
		y[iy_] = y[iy_] + alpha * x[ix_]
		ix_ = ix_ + incX
		iy_ = iy_ + incY
	}
}

// axpy_inc_to computes dst[idst + i*incdst] = alpha * x[ix + i*incX] + y[iy + i*incY].
@[noalloc]
pub fn axpy_inc_to(mut dst []f64, incdst u32, idst u32, alpha f64, x []f64, y []f64, n u32, incX u32, incY u32, ix u32, iy u32) {
	mut ix_ := ix
	mut iy_ := iy
	mut idst_ := idst
	for i := 0; i < int(n); i++ {
		dst[idst_] = alpha * x[ix_] + y[iy_]
		ix_ += incX
		iy_ += incY
		idst_ += incdst
	}
}
