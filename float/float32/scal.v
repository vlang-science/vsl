module float32

import simd

// scal_unitary scales each element of x in place by alpha.
@[direct_array_access]
pub fn scal_unitary(alpha f32, mut x []f32) {
	va := simd.splat_f32x8(alpha)
	mut i := 0
	for ; i + 8 <= x.len; i += 8 {
		(simd.load_f32x8_at(x, i) * va).store_at(mut x, i)
	}
	for ; i < x.len; i++ {
		x[i] *= alpha
	}
}

// scal_unitary_to writes alpha * x[i] into dst[i] for unitary strides.
@[direct_array_access]
pub fn scal_unitary_to(mut dst []f32, alpha f32, x []f32) {
	if dst.len < x.len {
		panic('scal_unitary_to: destination is shorter than source')
	}
	va := simd.splat_f32x8(alpha)
	mut i := 0
	for ; i + 8 <= x.len; i += 8 {
		(simd.load_f32x8_at(x, i) * va).store_at(mut dst, i)
	}
	for ; i < x.len; i++ {
		dst[i] = alpha * x[i]
	}
}

// scal_inc scales strided elements of x in place by alpha.
@[noalloc]
pub fn scal_inc(alpha f32, mut x []f32, n u32, incx u32) {
	mut ix := u32(0)
	for i := 0; i < int(n); i++ {
		x[ix] = x[ix] * alpha
		ix = ix + incx
	}
}

// scal_inc_to writes strided alpha * x elements into strided dst elements.
@[noalloc]
pub fn scal_inc_to(mut dst []f32, incdst u32, alpha f32, x []f32, n u32, incx u32) {
	mut ix := 0
	mut idst := u32(0)
	for i := 0; i < int(n); i++ {
		dst[idst] = alpha * x[ix]
		ix += int(incx)
		idst += incdst
	}
}
