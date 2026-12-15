module fun

import math

fn assert_bessel_close(actual f64, expected f64, tolerance f64) {
	assert math.abs(actual - expected) <= tolerance, 'got ${actual}, expected ${expected}'
}

fn assert_bessel_rel_close(actual f64, expected f64, tolerance f64) {
	assert math.abs(actual - expected) <= tolerance * math.abs(expected), 'got ${actual}, expected ${expected}'
}

// Reference values generated offline with mpmath (50 digits) from
// j_v(x) = sqrt(pi/(2x)) J_{v+1/2}(x).
fn test_spherical_bessel_jv_reference_values() {
	assert_bessel_close(spherical_bessel_jv(0.3, 0.5)!, 0.60621119410113680494, 1e-12)
	assert_bessel_close(spherical_bessel_jv(0.3, 1.0)!, 0.6702165863194510369, 1e-12)
	assert_bessel_close(spherical_bessel_jv(0.3, 3.0)!, 0.17609343554643500065, 1e-12)
	assert_bessel_close(spherical_bessel_jv(0.3, 10.0)!, -0.01231998924176012241, 1e-12)
	assert_bessel_close(spherical_bessel_jv(0.3, 30.0)!, -0.031749183184305333886, 1e-12)
	assert_bessel_close(spherical_bessel_jv(0.3, 50.0)!, -0.013379919963844545172, 1e-12)
	assert_bessel_close(spherical_bessel_jv(1.7, 0.5)!, 0.033963652490357188185, 1e-12)
	assert_bessel_close(spherical_bessel_jv(1.7, 1.0)!, 0.10399589970281022974, 1e-12)
	assert_bessel_close(spherical_bessel_jv(1.7, 10.0)!, 0.096788908138452996919, 1e-12)
	assert_bessel_close(spherical_bessel_jv(1.7, 20.0)!, -0.049457919925486312181, 1e-12)
	assert_bessel_close(spherical_bessel_jv(1.7, 30.0)!, 0.025471335350476735885, 1e-12)
	assert_bessel_close(spherical_bessel_jv(2.25, 1.0)!, 0.039386945492035757156, 1e-12)
	assert_bessel_close(spherical_bessel_jv(2.25, 5.0)!, 0.17524756496689034868, 1e-12)
	// x = 24 with order 2.25 exercises the downward-recurrence branch.
	assert_bessel_close(spherical_bessel_jv(2.25, 24.0)!, 0.040985169066488400093, 1e-12)
	// The power series loses a few digits to cancellation at order 3.7.
	assert_bessel_rel_close(spherical_bessel_jv(3.7, 12.0)!, 0.050963428420328759956, 1e-10)
}

// Reference values generated offline with mpmath (50 digits) from
// y_v(x) = sqrt(pi/(2x)) Y_{v+1/2}(x).
fn test_spherical_bessel_yv_reference_values() {
	assert_bessel_close(spherical_bessel_yv(0.3, 0.5)!, -2.2193698126234624922, 1e-12)
	assert_bessel_close(spherical_bessel_yv(0.3, 1.0)!, -0.82169024912232680259, 1e-12)
	assert_bessel_close(spherical_bessel_yv(0.3, 10.0)!, 0.099335252805871131169, 1e-11)
	// x = 20 stays on the reflection branch, x = 30 and 50 use the asymptotic one.
	assert_bessel_close(spherical_bessel_yv(0.3, 20.0)!, -0.038605271426011376362, 1e-12)
	assert_bessel_close(spherical_bessel_yv(0.3, 30.0)!, 0.010165672513249891226, 1e-12)
	assert_bessel_close(spherical_bessel_yv(0.3, 50.0)!, -0.014866368982356809064, 1e-12)
	assert_bessel_close(spherical_bessel_yv(1.7, 0.5)!, -13.864666943937695187, 1e-11)
	assert_bessel_close(spherical_bessel_yv(1.7, 3.0)!, -0.18051249022984372197, 1e-12)
	assert_bessel_close(spherical_bessel_yv(1.7, 20.0)!, -0.0082660366603987360486, 1e-12)
	assert_bessel_close(spherical_bessel_yv(1.7, 30.0)!, 0.021567605969569134443, 1e-12)
	assert_bessel_close(spherical_bessel_yv(2.25, 2.0)!, -0.84980288314209194532, 1e-12)
	assert_bessel_close(spherical_bessel_yv(2.25, 15.0)!, -0.044016582072253701052, 1e-12)
	// Reflection branch at order 4.2: cancellation limits relative accuracy.
	assert_bessel_rel_close(spherical_bessel_yv(3.7, 12.0)!, -0.069299281519717185749, 1e-10)
}

// Reference values generated offline with mpmath (50 digits) from
// i_v(x) = sqrt(pi/(2x)) I_{v+1/2}(x).
fn test_spherical_bessel_iv_reference_values() {
	assert_bessel_close(spherical_bessel_iv(0.3, 0.5)!, 0.64980877156375062091, 1e-12)
	assert_bessel_close(spherical_bessel_iv(0.3, 1.0)!, 0.88511330952304007587, 1e-12)
	assert_bessel_close(spherical_bessel_iv(0.3, 5.0)!, 14.202020793084032966, 1e-11)
	assert_bessel_rel_close(spherical_bessel_iv(0.3, 10.0)!, 1078.887389978449764, 1e-12)
	assert_bessel_close(spherical_bessel_iv(1.7, 1.0)!, 0.12158706651073442224, 1e-12)
	assert_bessel_close(spherical_bessel_iv(2.25, 2.0)!, 0.25976273948864720061, 1e-12)
}

// Reference values generated offline with mpmath (50 digits) from
// k_v(x) = sqrt(pi/(2x)) K_{v+1/2}(x).
fn test_spherical_bessel_kv_reference_values() {
	assert_bessel_close(spherical_bessel_kv(0.3, 0.5)!, 2.3943159200511078407, 1e-12)
	assert_bessel_close(spherical_bessel_kv(0.3, 1.0)!, 0.66449700564414670268, 1e-12)
	// K_0.8(10) is ~1e-5: the reflection formula cancels, so absolute
	// accuracy is what the underlying bessel_kv can hold here.
	assert_bessel_close(spherical_bessel_kv(0.3, 10.0)!, 7.2653288439235985561e-6, 1e-11)
	assert_bessel_rel_close(spherical_bessel_kv(0.3, 25.0)!, 8.7930586502392462386e-13, 1e-11)
	assert_bessel_rel_close(spherical_bessel_kv(0.3, 40.0)!, 1.6763779058950976799e-19, 1e-10)
	assert_bessel_close(spherical_bessel_kv(1.7, 1.0)!, 2.6442568984574613746, 1e-12)
	assert_bessel_rel_close(spherical_bessel_kv(1.7, 20.0)!, 1.8105329538699796583e-10, 1e-11)
	assert_bessel_close(spherical_bessel_kv(2.25, 5.0)!, 0.0040921282016435699689, 1e-14)
}

fn test_spherical_bessel_closed_forms_order_zero() {
	for x in [f64(0.5), 1.0, 3.0] {
		assert_bessel_close(spherical_bessel_jv(0.0, x)!, math.sin(x) / x, 1e-14)
		assert_bessel_close(spherical_bessel_yv(0.0, x)!, -math.cos(x) / x, 1e-14)
		assert_bessel_close(spherical_bessel_iv(0.0, x)!, math.sinh(x) / x, 1e-14)
		assert_bessel_close(spherical_bessel_kv(0.0, x)!, math.exp(-x) / x, 1e-14)
	}
}

fn test_spherical_bessel_spherical_to_cylindrical_relation() {
	for v in [f64(0.3), 1.7, 2.25] {
		for x in [f64(0.5), 1.0, 5.0] {
			scale := math.sqrt(math.pi / (2.0 * x))
			assert_bessel_close(spherical_bessel_jv(v, x)!, scale * bessel_jv(v + 0.5, x)!, 1e-12)
			assert_bessel_close(spherical_bessel_yv(v, x)!, scale * bessel_yv(v + 0.5, x)!, 1e-12)
			assert_bessel_close(spherical_bessel_iv(v, x)!, scale * bessel_iv(v + 0.5, x)!, 1e-12)
			assert_bessel_close(spherical_bessel_kv(v, x)!, scale * bessel_kv(v + 0.5, x)!, 1e-12)
		}
	}
}

fn test_spherical_bessel_integer_order_routing() {
	for n in 0 .. 3 {
		for x in [f64(0.5), 2.0, 10.0] {
			assert spherical_bessel_jv(f64(n), x)! == spherical_bessel_jn(n, x)
			assert spherical_bessel_yv(f64(n), x)! == spherical_bessel_yn(n, x)
			assert spherical_bessel_iv(f64(n), x)! == spherical_bessel_in(n, x)
			assert spherical_bessel_kv(f64(n), x)! == spherical_bessel_kn(n, x)
		}
	}
}

fn test_spherical_bessel_half_integer_routing() {
	x := 2.0
	scale := math.sqrt(math.pi / (2.0 * x))
	for n in 0 .. 3 {
		assert_bessel_close(spherical_bessel_jv(f64(n) + 0.5, x)!, scale * bessel_jn(n + 1, x), 1e-14)
		assert_bessel_close(spherical_bessel_yv(f64(n) + 0.5, x)!, scale * bessel_yn(n + 1, x), 1e-14)
		assert_bessel_close(spherical_bessel_iv(f64(n) + 0.5, x)!, scale * bessel_in(n + 1, x), 1e-14)
		assert_bessel_close(spherical_bessel_kv(f64(n) + 0.5, x)!, scale * bessel_kn(n + 1, x), 1e-14)
	}
}

fn test_spherical_bessel_recurrence() {
	for v in [f64(1.3), 2.25, 3.7] {
		x := 3.0
		j_left := spherical_bessel_jv(v - 1.0, x)! + spherical_bessel_jv(v + 1.0, x)!
		assert_bessel_close(j_left, (2.0 * v + 1.0) / x * spherical_bessel_jv(v, x)!, 1e-9)
		y_left := spherical_bessel_yv(v - 1.0, x)! + spherical_bessel_yv(v + 1.0, x)!
		assert_bessel_close(y_left, (2.0 * v + 1.0) / x * spherical_bessel_yv(v, x)!, 1e-9)
		i_left := spherical_bessel_iv(v - 1.0, x)! - spherical_bessel_iv(v + 1.0, x)!
		assert_bessel_close(i_left, (2.0 * v + 1.0) / x * spherical_bessel_iv(v, x)!, 1e-9)
		k_left := spherical_bessel_kv(v - 1.0, x)! - spherical_bessel_kv(v + 1.0, x)!
		assert_bessel_close(k_left, -(2.0 * v + 1.0) / x * spherical_bessel_kv(v, x)!, 1e-9)
	}
}

fn test_spherical_bessel_special_values_at_zero() {
	assert spherical_bessel_jv(0.0, 0.0)! == 1.0
	assert spherical_bessel_jv(2.5, 0.0)! == 0.0
	assert spherical_bessel_iv(0.0, 0.0)! == 1.0
	assert spherical_bessel_iv(2.5, 0.0)! == 0.0
	assert math.is_inf(spherical_bessel_yv(0.0, 0.0)!, -1)
	assert math.is_inf(spherical_bessel_yv(0.3, 0.0)!, -1)
	assert math.is_inf(spherical_bessel_kv(0.0, 0.0)!, 1)
	assert math.is_inf(spherical_bessel_kv(0.3, 0.0)!, 1)
}

fn test_spherical_bessel_iv_reports_overflow() {
	if _ := spherical_bessel_iv(0.0, 1000.0) {
		assert false, 'expected an overflow error for a large argument'
	}
}

fn test_spherical_bessel_jv_rejects_negative_order() {
	spherical_bessel_jv(-0.5, 1.0) or {
		return
	}
	assert false, 'expected a negative order to be rejected'
}

fn test_spherical_bessel_yv_rejects_negative_argument() {
	spherical_bessel_yv(0.3, -1.0) or {
		return
	}
	assert false, 'expected a negative argument to be rejected'
}

fn test_spherical_bessel_kv_rejects_nan_argument() {
	spherical_bessel_kv(0.3, math.nan()) or {
		return
	}
	assert false, 'expected a NaN argument to be rejected'
}

fn test_spherical_bessel_iv_rejects_infinite_order() {
	spherical_bessel_iv(math.inf(1), 1.0) or {
		return
	}
	assert false, 'expected a non-finite order to be rejected'
}

fn test_spherical_bessel_yv_rejects_near_half_integer_order() {
	spherical_bessel_yv(1.50001, 2.0) or {
		return
	}
	assert false, 'expected an order near a half-integer to be rejected'
}

fn test_spherical_bessel_kv_rejects_near_half_integer_order() {
	spherical_bessel_kv(2.50001, 2.0) or {
		return
	}
	assert false, 'expected an order near a half-integer to be rejected'
}
