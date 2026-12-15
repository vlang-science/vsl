module main

import vsl.poly

fn report(name string, curve poly.Interpolator) {
	at_half := curve.eval(0.5) or {
		eprintln('${name}: eval failed: ${err}')
		return
	}
	slope := curve.derivative(0.5) or {
		eprintln('${name}: derivative failed: ${err}')
		return
	}
	area := curve.integral(0.0, 3.0) or {
		eprintln('${name}: integral failed: ${err}')
		return
	}
	println("${name}: f(0.5)=${at_half:.8f}, f'(0.5)=${slope:.8f}, integral[0,3]=${area:.8f}")
}

// report_range samples a curve and prints its minimum and maximum, which shows
// whether a method stays inside the data range on a step.
fn report_range(name string, curve poly.Interpolator, a f64, b f64) {
	mut lowest := curve.eval(a) or {
		eprintln('${name}: eval failed: ${err}')
		return
	}
	mut highest := lowest
	for step in 1 .. 101 {
		query := a + (b - a) * f64(step) / 100.0
		value := curve.eval(query) or {
			eprintln('${name}: eval failed: ${err}')
			return
		}
		if value < lowest {
			lowest = value
		}
		if value > highest {
			highest = value
		}
	}
	println('${name}: range over [${a}, ${b}] = [${lowest:.8f}, ${highest:.8f}]')
}

fn main() {
	x := [f64(0.0), 1.0, 2.0, 3.0]
	y := [f64(0.0), 1.0, 4.0, 9.0]

	mut linear := poly.LinearInterpolator.new(x, y) or {
		eprintln('linear construction failed: ${err}')
		return
	}
	report('linear', &linear)

	mut natural := poly.CubicSpline.new(x, y, .natural, 0.0, 0.0) or {
		eprintln('natural spline failed: ${err}')
		return
	}
	report('natural spline', &natural)

	mut clamped := poly.CubicSpline.new(x, y, .clamped, 0.0, 6.0) or {
		eprintln('clamped spline failed: ${err}')
		return
	}
	report('clamped spline', &clamped)

	mut pchip := poly.PchipInterpolator.new(x, y) or {
		eprintln('PCHIP failed: ${err}')
		return
	}
	report('PCHIP', &pchip)

	mut polynomial := poly.PolynomialInterpolator.new(x, y) or {
		eprintln('polynomial interpolation failed: ${err}')
		return
	}
	report('polynomial', &polynomial)

	mut local := poly.LocalPolynomialInterpolator.new(x, y, 2) or {
		eprintln('local polynomial interpolation failed: ${err}')
		return
	}
	report('local polynomial (degree 2)', &local)

	// On a step the natural spline leaves the data range, while the
	// shape-preserving PCHIP stays inside it.
	step_x := [f64(0.0), 1.0, 2.0, 3.0, 4.0]
	step_y := [f64(0.0), 0.0, 1.0, 1.0, 0.0]
	println('step data: [0, 0, 1, 1, 0]')
	mut step_natural := poly.CubicSpline.new(step_x, step_y, .natural, 0.0, 0.0) or {
		eprintln('natural step spline failed: ${err}')
		return
	}
	report_range('natural spline', &step_natural, 0.0, 4.0)
	mut step_pchip := poly.PchipInterpolator.new(step_x, step_y) or {
		eprintln('PCHIP step interpolation failed: ${err}')
		return
	}
	report_range('PCHIP', &step_pchip, 0.0, 4.0)
}
