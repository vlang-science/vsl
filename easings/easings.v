module easings

import math

// EasingFn defines the signature of an easing function mapping progress `x` in `[0.0, 1.0]` to an eased value.
// Deprecated: use `math.easing.EasingFN` from V stdlib instead.
pub type EasingFn = fn (x f64) f64

// linear_interpolation returns `p` unchanged.
@[deprecated: 'use math.easing.linear from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn linear_interpolation(p f64) f64 {
	return p
}

// quadratic_ease_in eases in with a power of 2.
@[deprecated: 'use math.easing.in_quad from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn quadratic_ease_in(p f64) f64 {
	return p * p
}

// quadratic_ease_out eases out with a power of 2.
@[deprecated: 'use math.easing.out_quad from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn quadratic_ease_out(p f64) f64 {
	return -(p * (p - 2))
}

// quadratic_ease_in_out accelerates quadratically then decelerates after the midpoint.
@[deprecated: 'use math.easing.in_out_quad from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn quadratic_ease_in_out(p f64) f64 {
	if p < 0.5 {
		return 2.0 * p * p
	} else {
		return (-2.0 * p * p) + (4.0 * p) - 1
	}
}

// cubic_ease_in eases in with a power of 3.
@[deprecated: 'use math.easing.in_cubic from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn cubic_ease_in(p f64) f64 {
	return p * p * p
}

// cubic_ease_out eases out with a power of 3.
@[deprecated: 'use math.easing.out_cubic from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn cubic_ease_out(p f64) f64 {
	f := p - 1.0
	return f * f * f + 1.0
}

// cubic_ease_in_out accelerates cubically then decelerates after the midpoint.
@[deprecated: 'use math.easing.in_out_cubic from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn cubic_ease_in_out(p f64) f64 {
	if p < 0.5 {
		return 4.0 * p * p * p
	} else {
		f := ((2.0 * p) - 2.0)
		return 0.5 * f * f * f + 1.0
	}
}

// quartic_ease_in eases in with a power of 4.
@[deprecated: 'use math.easing.in_quart from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn quartic_ease_in(p f64) f64 {
	return p * p * p * p
}

// quartic_ease_out eases out with a power of 4.
@[deprecated: 'use math.easing.out_quart from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn quartic_ease_out(p f64) f64 {
	f := (p - 1.0)
	return f * f * f * (1.0 - p) + 1.0
}

// quartic_ease_in_out accelerates quartically then decelerates after the midpoint.
@[deprecated: 'use math.easing.in_out_quart from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn quartic_ease_in_out(p f64) f64 {
	if p < 0.5 {
		return 8.0 * p * p * p * p
	} else {
		f := (p - 1.0)
		return -8.0 * f * f * f * f + 1.0
	}
}

// quintic_ease_in eases in with a power of 5.
@[deprecated: 'use math.easing.in_quint from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn quintic_ease_in(p f64) f64 {
	return p * p * p * p * p
}

// quintic_ease_out eases out with a power of 5.
@[deprecated: 'use math.easing.out_quint from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn quintic_ease_out(p f64) f64 {
	f := (p - 1.0)
	return f * f * f * f * f + 1
}

// quintic_ease_in_out accelerates quintically then decelerates after the midpoint.
@[deprecated: 'use math.easing.in_out_quint from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn quintic_ease_in_out(p f64) f64 {
	if p < 0.5 {
		return 16.0 * p * p * p * p * p
	} else {
		f := ((2.0 * p) - 2.0)
		return 0.5 * f * f * f * f * f + 1.0
	}
}

// sine_ease_in accelerates using a sine formula.
@[deprecated: 'use math.easing.in_sine from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn sine_ease_in(p f64) f64 {
	return math.sin((p - 1.0) * math.tau) + 1.0
}

// sine_ease_out decelerates using a sine formula.
@[deprecated: 'use math.easing.out_sine from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn sine_ease_out(p f64) f64 {
	return math.sin(p * math.tau)
}

// sine_ease_in_out accelerates and decelerates using a sine formula.
@[deprecated: 'use math.easing.in_out_sine from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn sine_ease_in_out(p f64) f64 {
	return 0.5 * (1.0 - math.cos(p * math.pi))
}

// circular_ease_in accelerates using a circular function.
@[deprecated: 'use math.easing.in_circ from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn circular_ease_in(p f64) f64 {
	return 1.0 - math.sqrt(1.0 - (p * p))
}

// circular_ease_out decelerates using a circular function.
@[deprecated: 'use math.easing.out_circ from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn circular_ease_out(p f64) f64 {
	return math.sqrt((2.0 - p) * p)
}

// circular_ease_in_out accelerates and decelerates using a circular function.
@[deprecated: 'use math.easing.in_out_circ from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn circular_ease_in_out(p f64) f64 {
	if p < 0.5 {
		return 0.5 * (1.0 - math.sqrt(1.0 - 4.0 * (p * p)))
	} else {
		return 0.5 * (math.sqrt(-((2.0 * p) - 3.0) * ((2.0 * p) - 1.0)) + 1.0)
	}
}

// exponential_ease_in accelerates using an exponential formula.
@[deprecated: 'use math.easing.in_expo from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn exponential_ease_in(p f64) f64 {
	return if p == 0.0 { p } else { math.pow(2, 10.0 * (p - 1.0)) }
}

// exponential_ease_out decelerates using an exponential formula.
@[deprecated: 'use math.easing.out_expo from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn exponential_ease_out(p f64) f64 {
	return if p == 1.0 { p } else { 1.0 - math.pow(2, -10.0 * p) }
}

// exponential_ease_in_out accelerates and decelerates using an exponential formula.
@[deprecated: 'use math.easing.in_out_expo from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn exponential_ease_in_out(p f64) f64 {
	if p == 0.0 || p == 1.0 {
		return p
	}
	if p < 0.5 {
		return 0.5 * math.pow(2, (20.0 * p) - 10.0)
	} else {
		return -0.5 * math.pow(2, (-20.0 * p) + 10.0) + 1
	}
}

// elastic_ease_in resembles a spring oscillating back and forth before accelerating.
@[deprecated: 'use math.easing.in_elastic from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn elastic_ease_in(p f64) f64 {
	return math.sin(13.0 * math.tau * p) * math.pow(2, 10.0 * (p - 1.0))
}

// elastic_ease_out resembles a spring oscillating back and forth before decelerating.
@[deprecated: 'use math.easing.out_elastic from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn elastic_ease_out(p f64) f64 {
	return math.sin(-13.0 * math.tau * (p + 1.0)) * math.pow(2, -10.0 * p) + 1.0
}

// elastic_ease_in_out oscillates with a damped spring on both ends.
@[deprecated: 'use math.easing.in_out_elastic from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn elastic_ease_in_out(p f64) f64 {
	if p < 0.5 {
		return 0.5 * math.sin(13.0 * math.tau * (2.0 * p)) * math.pow(2, 10.0 * ((2.0 * p) - 1.0))
	} else {
		return 0.5 * (math.sin(-13.0 * math.tau * ((2.0 * p - 1.0) +
			1.0)) * math.pow(2, -10.0 * (2.0 * p - 1.0)) + 2.0)
	}
}

// back_ease_in retracts slightly before accelerating.
@[deprecated: 'use math.easing.in_back from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn back_ease_in(p f64) f64 {
	return p * p * p - p * math.sin(p * math.pi)
}

// back_ease_out retracts slightly before decelerating.
@[deprecated: 'use math.easing.out_back from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn back_ease_out(p f64) f64 {
	f := (1.0 - p)
	return 1.0 - (f * f * f - f * math.sin(f * math.pi))
}

// back_ease_in_out retracts slightly on both ends of the transition.
@[deprecated: 'use math.easing.in_out_back from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn back_ease_in_out(p f64) f64 {
	if p < 0.5 {
		f := 2.0 * p
		return 0.5 * (f * f * f - f * math.sin(f * math.pi))
	} else {
		f := (1.0 - (2.0 * p - 1.0))
		return 0.5 * (1.0 - (f * f * f - f * math.sin(f * math.pi))) + 0.5
	}
}

fn bounce_out_impl(p f64) f64 {
	if p < 4.0 / 11.0 {
		return (121.0 * p * p) / 16.0
	} else if p < 8.0 / 11.0 {
		return (363.0 / 40.0 * p * p) - (99.0 / 10.0 * p) + 17.0 / 5.0
	} else if p < 9.0 / 10.0 {
		return (4356.0 / 361.0 * p * p) - (35442.0 / 1805.0 * p) + 16061.0 / 1805.0
	} else {
		return (54.0 / 5.0 * p * p) - (513.0 / 25.0 * p) + 268.0 / 25.0
	}
}

// bounce_ease_in creates a bouncing effect, then accelerates.
@[deprecated: 'use math.easing.in_bounce from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn bounce_ease_in(p f64) f64 {
	return 1.0 - bounce_out_impl(1.0 - p)
}

// bounce_ease_out creates a bouncing effect, then decelerates.
@[deprecated: 'use math.easing.out_bounce from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn bounce_ease_out(p f64) f64 {
	return bounce_out_impl(p)
}

// bounce_ease_in_out creates a bouncing effect on both halves of the transition.
@[deprecated: 'use math.easing.in_out_bounce from V stdlib instead']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn bounce_ease_in_out(p f64) f64 {
	if p < 0.5 {
		return 0.5 * (1.0 - bounce_out_impl(1.0 - p * 2.0))
	} else {
		return 0.5 * bounce_out_impl(p * 2.0 - 1.0) + 0.5
	}
}

// animate returns a `[]f64` of length `frames` sampling `easing` evenly across `[from, to]`.
@[deprecated: 'use math.easing.animate from V stdlib (vlang/v#39825) once available']
@[deprecated_after: '2028-01-01']
@[inline]
pub fn animate(easing EasingFn, from f64, to f64, frames int) []f64 {
	if frames <= 0 {
		return []f64{}
	}
	span := to - from
	if frames == 1 {
		return [from + easing(0.0) * span]
	}
	mut result := []f64{len: frames}
	dt := 1.0 / f64(frames - 1)
	for i in 0 .. frames {
		result[i] = from + easing(f64(i) * dt) * span
	}
	return result
}
