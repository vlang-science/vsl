module main

import vsl.deriv
import vsl.float.float64
import vsl.func
import math
import math.complex as cmplx

fn pow(x f64, _ []f64) f64 {
	return math.pow(x, 1.5)
}

fn quartic(x f64, _ []f64) f64 {
	return x * x * x * x - 3.0 * x
}

fn exponential(z cmplx.Complex) cmplx.Complex {
	return z.exp()
}

fn main() {
	f := func.Fn.new(f: pow)
	println('f(x) = x^(3/2)')

	mut expected := 1.5 * math.sqrt(2.0)
	mut result, mut abserr := deriv.central(f, 2.0, 1e-8)
	println('x = 2.0')
	println("f'(x) = ${result} +/- ${abserr}")
	println('exact = ${expected}')

	assert float64.soclose(result, expected, abserr)

	expected = 0.0
	result, abserr = deriv.forward(f, 0.0, 1e-8)
	println('x = 0.0')
	println("f'(x) = ${result} +/- ${abserr}")
	println('exact = ${expected}')

	assert float64.soclose(result, expected, abserr)

	quartic_fn := func.Fn.new(f: quartic)
	fd := deriv.finite_difference(quartic_fn, 1.5, 1e-2, deriv.FiniteDifferenceOptions{
		order:     6
		direction: deriv.FiniteDifferenceDirection.central
	}) or {
		eprintln('could not estimate the finite difference: ${err}')
		return
	}
	expected = 4.0 * 1.5 * 1.5 * 1.5 - 3.0
	println('sixth-order central difference of x^4 - 3x at x = 1.5')
	println("f'(x) = ${fd.value} +/- ${fd.error} (${fd.evaluations} evaluations)")
	println('exact = ${expected}')

	assert math.abs(fd.value - expected) < 1e-6

	cs, cs_err := deriv.complex_step(exponential, 1.0, 1e-15) or {
		eprintln('could not estimate the complex-step derivative: ${err}')
		return
	}
	expected = math.exp(1.0)
	println('complex-step derivative of exp at x = 1.0')
	println("f'(x) = ${cs} +/- ${cs_err}")
	println('exact = ${expected}')

	assert math.abs(cs - expected) < 1e-10
}
