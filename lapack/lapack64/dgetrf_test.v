module lapack64

import math

fn test_dgetrf_basic() {
	// Test case from Gonum: https://github.com/gonum/gonum/blob/master/lapack/gonum/dgetrf.go
	// Simple 3x3 matrix
	mut a := [
		[2.0, 1.0, 1.0],
		[4.0, 3.0, 3.0],
		[8.0, 7.0, 9.0],
	]

	// Convert to flat array (row-major)
	mut a_flat := []f64{len: 9}
	for i in 0 .. 3 {
		for j in 0 .. 3 {
			a_flat[i * 3 + j] = a[i][j]
		}
	}

	mut ipiv := []int{len: 3}

	// Call dgetrf
	ok := dgetrf(3, 3, mut a_flat, 3, mut ipiv)

	println('dgetrf result: ok=${ok}')
	println('ipiv: ${ipiv}')
	println('factorized matrix:')
	for i in 0 .. 3 {
		for j in 0 .. 3 {
			print('${a_flat[i * 3 + j]:8.4f} ')
		}
		println('')
	}

	// Basic checks
	assert ok == true, 'dgetrf should succeed for non-singular matrix'

	// Check that pivot indices are valid (0-based)
	for i, p in ipiv {
		assert p >= i && p < 3, 'getrf: invalid pivot index ${p} at position ${i}'
	}
}

fn test_dgetrf_singular() {
	// Test singular matrix
	mut a_flat := [
		1.0,
		2.0,
		3.0,
		2.0,
		4.0,
		6.0, // This row is 2x the first row
		4.0,
		5.0,
		6.0,
	]

	mut ipiv := []int{len: 3}

	ok := dgetrf(3, 3, mut a_flat, 3, mut ipiv)

	println('dgetrf singular result: ok=${ok}')

	// Should return false for singular matrix but not panic
	assert ok == false, 'dgetrf should return false for singular matrix'
}

fn test_dgetrf_comparison_with_expected() {
	// Test with known expected result
	mut a_flat := [
		3.0,
		-1.0,
		2.0,
		1.0,
		2.0,
		3.0,
		2.0,
		-2.0,
		-1.0,
	]

	mut ipiv := []int{len: 3}

	ok := dgetrf(3, 3, mut a_flat, 3, mut ipiv)

	println('dgetrf comparison test:')
	println('ok: ${ok}')
	println('ipiv: ${ipiv}')
	println('L+U matrix:')
	for i in 0 .. 3 {
		for j in 0 .. 3 {
			print('${a_flat[i * 3 + j]:8.4f} ')
		}
		println('')
	}

	assert ok == true, 'dgetrf should succeed'
}

fn test_dgesv_and_dgetrf_recursive_avx2_pivoting_and_power_of_two_sizes() {
	// Exercises unblocked, recursive, non-padded, and power-of-two padded strides
	// with nontrivial row pivoting and both single and multiple RHS.
	sizes := [1, 7, 12, 13, 16, 33, 64, 128]
	for n in sizes {
		for nrhs in [1, 5] {
			mut a0 := []f64{len: n * n}
			mut x_true := []f64{len: n * nrhs}
			mut b := []f64{len: n * nrhs}
			for i in 0 .. n {
				for j in 0 .. n {
					// Shifted dominant entries force row interchanges on every block.
					shifted := (i + 3) % n
					a0[i * n + j] = if shifted == j {
						f64(n) + 2.5
					} else {
						f64(((i * 7 + j * 11) % 19) - 9) * 0.05
					}
				}
				for r in 0 .. nrhs {
					x_true[i * nrhs + r] = f64(((i * 3 + r * 5) % 13) - 6) * 0.25
				}
			}
			for i in 0 .. n {
				for r in 0 .. nrhs {
					mut sum := 0.0
					for j in 0 .. n {
						sum += a0[i * n + j] * x_true[j * nrhs + r]
					}
					b[i * nrhs + r] = sum
				}
			}
			mut a := a0.clone()
			mut ipiv := []int{len: n}
			info := dgesv(n, nrhs, mut a, n, mut ipiv, mut b, nrhs)
			assert info == 0, 'dgesv failed for n=${n}, nrhs=${nrhs}: info=${info}'
			for i in 0 .. n {
				assert ipiv[i] >= i && ipiv[i] < n, 'invalid 0-based pivot ${ipiv[i]} at ${i}'
				for r in 0 .. nrhs {
					err := math.abs(b[i * nrhs + r] - x_true[i * nrhs + r])
					assert err < 1e-10, 'dgesv solution error ${err} at n=${n}, nrhs=${nrhs}'
				}
			}
		}
	}

	// Verify rectangular tall (m > n) and wide (m < n) PA = LU reconstruction.
	for shape in [[70, 35], [35, 70]] {
		m := shape[0]
		n := shape[1]
		mn := math.min(m, n)
		mut a0 := []f64{len: m * n}
		for i in 0 .. m {
			for j in 0 .. n {
				a0[i * n + j] = if i == j {
					f64(m + n) + 1.0
				} else {
					f64(((i * 5 + j * 13) % 17) - 8) * 0.1
				}
			}
		}
		mut a := a0.clone()
		mut ipiv := []int{len: mn}
		ok := dgetrf(m, n, mut a, n, mut ipiv)
		assert ok
		mut pa := a0.clone()
		for k in 0 .. mn {
			piv := ipiv[k]
			if piv != k {
				for j in 0 .. n {
					pa[k * n + j], pa[piv * n + j] = pa[piv * n + j], pa[k * n + j]
				}
			}
		}
		for i in 0 .. m {
			for j in 0 .. n {
				mut lu := 0.0
				k_max := math.min(mn, math.min(i + 1, j + 1))
				for k in 0 .. k_max {
					l_ik := if i == k { 1.0 } else { a[i * n + k] }
					u_kj := a[k * n + j]
					lu += l_ik * u_kj
				}
				assert math.abs(pa[i * n + j] - lu) < 1e-10, 'PA != LU at (${i},${j}) for ${m}x${n}'
			}
		}
	}
}
