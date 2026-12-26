module signal

import math

fn scalar_convolve_full_ref(a []f64, b []f64) []f64 {
	mut out := []f64{len: a.len + b.len - 1}
	for i, va in a {
		for j, vb in b {
			out[i + j] += va * vb
		}
	}
	return out
}

fn test_convolve_simd_matches_scalar_for_tail_lengths() {
	lengths := [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33]
	for na in lengths {
		for nb in [1, 3, 4, 5, 9, 17] {
			mut a := []f64{len: na}
			mut b := []f64{len: nb}
			for i in 0 .. na {
				a[i] = if i % 5 == 0 { 0.0 } else { f64(i - na / 2) * 0.25 }
			}
			for j in 0 .. nb {
				b[j] = f64(j - nb / 2) * 0.5 + 0.1
			}
			ref := scalar_convolve_full_ref(a, b)
			got := convolve(a, b, .full)!
			assert got.len == ref.len
			for k in 0 .. ref.len {
				assert math.abs(got[k] - ref[k]) <= 1e-12
			}
		}
	}
}
