module ode

import math

// ODEFunctionInto writes the derivative vector for state at time t into out
// without allocating a new slice on each evaluation.
pub type ODEFunctionInto = fn (t f64, state []f64, params []f64, mut out []f64)

// RK45Status reports why the Dormand-Prince adaptive integrator stopped.
pub enum RK45Status {
	converged
	max_steps
	max_evaluations
	non_finite_function_value
	invalid_function_output
	precision_limit
	non_finite_estimate
	event_detected
	non_finite_event_value
}

// RK45Params configures an adaptive Dormand-Prince 5(4) initial-value solve.
@[params]
pub struct RK45Params {
pub:
	t_start         f64
	t_end           f64
	initial_state   []f64 @[required]
	function_params []f64
	output_times    []f64
	initial_step    f64
	max_step        f64
	abs_tol         f64 = 1e-9
	rel_tol         f64 = 1e-6
	max_steps       int = 100000
	max_evals       int = 400000
	event_function  ?ODEEventFunction
}

// RK45Result contains the last accepted state and adaptive-step diagnostics.
pub struct RK45Result {
pub:
	t              f64
	state          []f64
	sampled_times  []f64
	sampled_states [][]f64
	error_norm     f64
	n_calls        int
	n_event_calls  int
	n_steps        int
	n_accepted     int
	n_rejected     int
	status         RK45Status
}

struct RK45EvaluationState {
mut:
	calls          int
	event_calls    int
	status         RK45Status
	limit          int
	direction      f64
	output_times   []f64
	output_index   int
	sampled_times  []f64
	sampled_states [][]f64
}

// Dormand-Prince 5(4) Butcher tableau constants.
const dp_c2 = 1.0 / 5.0
const dp_c3 = 3.0 / 10.0
const dp_c4 = 4.0 / 5.0
const dp_c5 = 8.0 / 9.0

const dp_a21 = 1.0 / 5.0

const dp_a31 = 3.0 / 40.0
const dp_a32 = 9.0 / 40.0

const dp_a41 = 44.0 / 45.0
const dp_a42 = -56.0 / 15.0
const dp_a43 = 32.0 / 9.0

const dp_a51 = 19372.0 / 6561.0
const dp_a52 = -25360.0 / 2187.0
const dp_a53 = 64448.0 / 6561.0
const dp_a54 = -212.0 / 729.0

const dp_a61 = 9017.0 / 3168.0
const dp_a62 = -355.0 / 33.0
const dp_a63 = 46732.0 / 5247.0
const dp_a64 = 49.0 / 176.0
const dp_a65 = -5103.0 / 18656.0

const dp_b1 = 35.0 / 384.0
const dp_b3 = 500.0 / 1113.0
const dp_b4 = 125.0 / 192.0
const dp_b5 = -2187.0 / 6784.0
const dp_b6 = 11.0 / 84.0

// Error estimator weights e = b - b_hat (5th order minus 4th order).
const dp_e1 = 71.0 / 57600.0
const dp_e3 = -71.0 / 16695.0
const dp_e4 = 71.0 / 1920.0
const dp_e5 = -17253.0 / 339200.0
const dp_e6 = 22.0 / 525.0
const dp_e7 = -1.0 / 40.0

// Hairer-Norsett-Wanner 4th-order dense output coefficients.
const dp_d1 = -12715105075.0 / 11282082432.0
const dp_d3 = 87487479700.0 / 32700410799.0
const dp_d4 = -10690763975.0 / 1880347072.0
const dp_d5 = 701980252875.0 / 199316789632.0
const dp_d6 = -1453857185.0 / 822651844.0
const dp_d7 = 69997945.0 / 29380423.0

// Fast IEEE-754 base-2 logarithm and exponential approximations for the PI
// step-size controller multiplier (clamped to [0.2, 5.0]); avoids libm pow()
// overhead on every adaptive step without affecting RK45 stage or error math.
const dp_log2_min_err = -13.287712379549449 // log2(1e-4)

@[inline]
fn rk45_abs(x f64) f64 {
	return math.f64_from_bits(math.f64_bits(x) & u64(0x7fff_ffff_ffff_ffff))
}

@[inline]
fn rk45_fast_log2(x f64) f64 {
	bits := math.f64_bits(x)
	exp_i := i64((bits >> 52) & u64(0x7ff)) - 1023
	m := math.f64_from_bits((bits & u64(0x000f_ffff_ffff_ffff)) | u64(0x3ff0_0000_0000_0000))
	u := (m - 1.0) / (m + 1.0)
	u2 := u * u
	ln_m := 2.0 * u * (1.0 + u2 * (0.3333333333333333 + u2 * 0.2))
	return f64(exp_i) + ln_m * 1.4426950408889634
}

@[inline]
fn rk45_fast_exp2(y f64) f64 {
	yc := if y < -10.0 {
		-10.0
	} else if y > 10.0 {
		10.0
	} else {
		y
	}
	ki := int(yc)
	k := if f64(ki) > yc { ki - 1 } else { ki }
	f := yc - f64(k)
	p := 1.0 +
		f * (0.6931471805599453 + f * (0.2402265069591007 + f * (0.05550410866482158 + f * 0.009618129107628477)))
	return p * math.f64_from_bits(u64(k + 1023) << 52)
}

// solve_rk45 integrates y'=f(t,y) from t_start to t_end using adaptive
// Dormand-Prince 5(4) steps with FSAL stage reuse and a PI step-size controller.
@[direct_array_access]
pub fn solve_rk45(f ODEFunction, params RK45Params) !RK45Result {
	if !finite_value(params.t_start) || !finite_value(params.t_end)
		|| params.initial_state.len == 0 || !finite_value(params.initial_step)
		|| !finite_value(params.max_step) || !finite_value(params.abs_tol)
		|| !finite_value(params.rel_tol) || params.initial_step < 0.0 || params.max_step < 0.0
		|| params.abs_tol < 0.0 || params.rel_tol < 0.0
		|| (params.abs_tol == 0.0 && params.rel_tol == 0.0) || params.max_steps < 1
		|| params.max_evals < 1 {
		return error('invalid RK45 parameters')
	}
	for value in params.initial_state {
		if !finite_value(value) {
			return error('RK45 initial state must contain only finite values')
		}
	}
	for value in params.function_params {
		if !finite_value(value) {
			return error('RK45 function parameters must contain only finite values')
		}
	}
	direction := if params.t_start <= params.t_end { 1.0 } else { -1.0 }
	if !valid_output_times(params.output_times, params.t_start, params.t_end, direction) {
		return error('RK45 output times must be finite, ordered, and within the integration interval')
	}
	mut evaluation := RK45EvaluationState{
		limit:        params.max_evals
		direction:    direction
		output_times: if params.output_times.len > 0 {
			params.output_times.clone()
		} else {
			[]f64{}
		}
	}
	if evaluation.output_times.len > 0 {
		rk45_sample_initial_state(params.t_start, params.initial_state, mut evaluation)
	}
	mut event_value := 0.0
	mut has_event := false
	if event_function := params.event_function {
		has_event = true
		event_value = rk45_evaluate_event(event_function, params.t_start, params.initial_state,
			params.function_params, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(params.t_start, params.initial_state, 0.0, evaluation, 0, 0,
				0, evaluation.status)
		}
		if event_value == 0.0 {
			return rk45_result(params.t_start, params.initial_state, 0.0, evaluation, 0, 0,
				0, .event_detected)
		}
	}
	if params.t_start == params.t_end {
		return rk45_result(params.t_end, params.initial_state, 0.0, evaluation, 0, 0, 0,
			.converged)
	}
	span := math.abs(params.t_end - params.t_start)
	if !finite_value(span) {
		return error('RK45 integration span must be finite')
	}

	dim := params.initial_state.len
	mut state := params.initial_state.clone()
	mut t := params.t_start
	mut k1 := rk45_evaluate(f, t, state, params.function_params, mut evaluation)
	if evaluation.status != .converged {
		return rk45_result(t, state, 0.0, evaluation, 0, 0, 0, evaluation.status)
	}

	mut step_size := if params.initial_step > 0.0 {
		params.initial_step
	} else {
		rk45_select_initial_step(f, t, state, k1, direction, span, params, mut evaluation)
	}
	if evaluation.status != .converged {
		return rk45_result(t, state, 0.0, evaluation, 0, 0, 0, evaluation.status)
	}
	if params.max_step > 0.0 {
		step_size = math.min(step_size, params.max_step)
	}
	step_size = math.min(step_size, span)

	mut stage := []f64{len: dim}
	mut candidate := []f64{len: dim}
	mut n_steps := 0
	mut n_accepted := 0
	mut n_rejected := 0
	mut last_error_norm := 0.0
	mut prev_log_error := 0.0
	mut has_prev_error := false
	mut step_rejected := false

	t_end := params.t_end
	abs_tol := params.abs_tol
	rel_tol := params.rel_tol
	max_step := params.max_step
	max_steps := params.max_steps
	fn_params := params.function_params
	has_outputs := evaluation.output_times.len > 0
	inv_dim := 1.0 / f64(dim)

	if dim == 2 && !has_event && !has_outputs {
		return rk45_integrate_2d(f, t, t_end, direction, span, step_size, abs_tol, rel_tol,
			max_step, max_steps, fn_params, mut state, k1, mut stage, mut candidate, mut
			evaluation)
	}

	for t != t_end {
		if n_steps >= max_steps {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_steps)
		}
		remaining := math.abs(t_end - t)
		step := direction * math.min(step_size, remaining)
		if step == 0.0 || t + step == t {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .precision_limit)
		}
		reaches_end := step_size >= remaining
		step_end := if reaches_end { t_end } else { t + step }
		n_steps++

		for i in 0 .. dim {
			stage[i] = state[i] + step * dp_a21 * k1[i]
		}
		if !finite_state(stage) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		k2 := rk45_evaluate(f, t + step * dp_c2, stage, fn_params, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		for i in 0 .. dim {
			stage[i] = state[i] + step * (dp_a31 * k1[i] + dp_a32 * k2[i])
		}
		if !finite_state(stage) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		k3 := rk45_evaluate(f, t + step * dp_c3, stage, fn_params, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		for i in 0 .. dim {
			stage[i] = state[i] + step * (dp_a41 * k1[i] + dp_a42 * k2[i] + dp_a43 * k3[i])
		}
		if !finite_state(stage) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		k4 := rk45_evaluate(f, t + step * dp_c4, stage, fn_params, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		for i in 0 .. dim {
			stage[i] = state[i] +
				step * (dp_a51 * k1[i] + dp_a52 * k2[i] + dp_a53 * k3[i] + dp_a54 * k4[i])
		}
		if !finite_state(stage) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		k5 := rk45_evaluate(f, t + step * dp_c5, stage, fn_params, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		for i in 0 .. dim {
			stage[i] = state[i] +
				step * (dp_a61 * k1[i] + dp_a62 * k2[i] + dp_a63 * k3[i] + dp_a64 * k4[i] + dp_a65 * k5[i])
		}
		if !finite_state(stage) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		k6 := rk45_evaluate(f, step_end, stage, fn_params, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		for i in 0 .. dim {
			candidate[i] = state[i] +
				step * (dp_b1 * k1[i] + dp_b3 * k3[i] + dp_b4 * k4[i] + dp_b5 * k5[i] + dp_b6 * k6[i])
		}
		if !finite_state(candidate) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}

		// FSAL stage k7 = f(step_end, candidate); reused as k1 on next accepted step.
		k7 := rk45_evaluate(f, step_end, candidate, fn_params, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		mut error_sq := 0.0
		for i in 0 .. dim {
			error_val := step * (dp_e1 * k1[i] + dp_e3 * k3[i] + dp_e4 * k4[i] +
				dp_e5 * k5[i] + dp_e6 * k6[i] + dp_e7 * k7[i])
			scale := abs_tol + rel_tol * math.max(math.abs(state[i]), math.abs(candidate[i]))
			if scale == 0.0 {
				if error_val != 0.0 {
					error_sq = math.inf(1)
					break
				}
			} else {
				ratio := error_val / scale
				error_sq += ratio * ratio
			}
		}
		last_error_norm = math.sqrt(error_sq * inv_dim)
		if math.is_nan(last_error_norm) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}

		if last_error_norm <= 1.0 {
			if has_event || evaluation.output_index < evaluation.output_times.len {
				step_start := t
				step_start_state := state.clone()
				mut reached_event := false
				mut event_time := step_end
				mut event_state := []f64{}
				if event_function := params.event_function {
					next_event_value := rk45_evaluate_event(event_function, step_end, candidate,
						fn_params, mut evaluation)
					if evaluation.status != .converged {
						return rk45_result(step_start, step_start_state, last_error_norm,
							evaluation, n_steps, n_accepted, n_rejected, evaluation.status)
					}
					if event_crossed(event_value, next_event_value) {
						location := rk45_localize_event(event_function, step_start,
							step_start_state, step_end, candidate, k1, k3, k4, k5, k6, k7,
							event_value, next_event_value, fn_params, mut evaluation)
						if evaluation.status != .converged {
							return rk45_result(step_start, step_start_state, last_error_norm,
								evaluation, n_steps, n_accepted, n_rejected, evaluation.status)
						}
						event_time = location.t
						event_state = location.state
						reached_event = true
					} else {
						event_value = next_event_value
					}
				}
				if evaluation.output_index < evaluation.output_times.len {
					rk45_sample_interval(step_start, step_start_state, step_end, candidate, k1,
						k3, k4, k5, k6, k7, if reached_event { event_time } else { step_end },
						mut evaluation)
					if evaluation.status != .converged {
						return rk45_result(step_start, step_start_state, last_error_norm,
							evaluation, n_steps, n_accepted, n_rejected, evaluation.status)
					}
				}
				if reached_event {
					n_accepted++
					return rk45_result(event_time, event_state, last_error_norm, evaluation,
						n_steps, n_accepted, n_rejected, .event_detected)
				}
			}
			for i in 0 .. dim {
				state[i] = candidate[i]
			}
			unsafe {
				k1 = k7
			}
			t = step_end
			n_accepted++
			if t == t_end {
				return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
					n_rejected, .converged)
			}
			step_size, prev_log_error = rk45_pi_next_step_fast(step_size, last_error_norm,
				prev_log_error, has_prev_error, step_rejected, max_step, span)
			has_prev_error = true
			step_rejected = false
		} else {
			n_rejected++
			step_rejected = true
			has_prev_error = false
			factor := if !finite_value(last_error_norm) {
				0.1
			} else {
				math.max(0.1, math.min(0.5, 0.9 * rk45_fast_exp2(-0.2 * rk45_fast_log2(last_error_norm))))
			}
			step_size = math.min(step_size * factor, span)
			if max_step > 0.0 {
				step_size = math.min(step_size, max_step)
			}
		}
		if step_size == 0.0 || !finite_value(step_size) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .precision_limit)
		}
	}
	return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
		n_rejected, .converged)
}

fn rk45_select_initial_step(f ODEFunction, t0 f64, y0 []f64, f0 []f64, direction f64, span f64, params RK45Params, mut evaluation RK45EvaluationState) f64 {
	dim := y0.len
	mut d0_sq := 0.0
	mut d1_sq := 0.0
	mut scale := []f64{len: dim}
	for i in 0 .. dim {
		sc := params.abs_tol + params.rel_tol * math.abs(y0[i])
		scale[i] = if sc > 0.0 { sc } else { 1.0 }
		r0 := y0[i] / scale[i]
		r1 := f0[i] / scale[i]
		d0_sq += r0 * r0
		d1_sq += r1 * r1
	}
	d0 := math.sqrt(d0_sq / f64(dim))
	d1 := math.sqrt(d1_sq / f64(dim))
	mut h0 := if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { 0.01 * (d0 / d1) }
	h0 = math.min(h0, span)
	if params.max_step > 0.0 {
		h0 = math.min(h0, params.max_step)
	}
	mut y1 := []f64{len: dim}
	for i in 0 .. dim {
		y1[i] = y0[i] + direction * h0 * f0[i]
	}
	if !finite_state(y1) {
		return math.max(1e-6, h0 * 0.1)
	}
	f1 := rk45_evaluate(f, t0 + direction * h0, y1, params.function_params, mut evaluation)
	if evaluation.status != .converged {
		return h0
	}
	mut d2_sq := 0.0
	for i in 0 .. dim {
		diff := (f1[i] - f0[i]) / scale[i]
		d2_sq += diff * diff
	}
	d2 := math.sqrt(d2_sq / f64(dim)) / h0
	max_d12 := math.max(d1, d2)
	h1 := if max_d12 <= 1e-15 {
		math.max(1e-6, h0 * 1e-3)
	} else {
		math.pow(0.01 / max_d12, 0.2)
	}
	mut initial := math.min(100.0 * h0, h1)
	if !finite_value(initial) || initial <= 0.0 {
		initial = span / 100.0
	}
	return math.min(initial, span)
}

@[inline]
fn rk45_pi_next_step_fast(step_size f64, error_norm f64, prev_log_error f64, has_prev_error bool, step_rejected bool, max_step f64, span f64) (f64, f64) {
	max_factor := if step_rejected { 1.0 } else { 5.0 }
	mut factor := max_factor
	mut next_log_error := dp_log2_min_err
	if error_norm > 0.0 {
		log_err := rk45_fast_log2(error_norm)
		next_log_error = if error_norm > 1e-4 { log_err } else { dp_log2_min_err }
		exp_arg := if has_prev_error {
			0.04 * prev_log_error - 0.17 * log_err
		} else {
			-0.2 * log_err
		}
		raw := 0.9 * rk45_fast_exp2(exp_arg)
		factor = if raw > max_factor {
			max_factor
		} else if raw < 0.2 {
			0.2
		} else {
			raw
		}
	}
	mut next := step_size * factor
	if !finite_value(next) {
		next = span
	}
	if next > span {
		next = span
	}
	if max_step > 0.0 && next > max_step {
		next = max_step
	}
	return next, next_log_error
}

fn rk45_sample_initial_state(t f64, state []f64, mut evaluation RK45EvaluationState) {
	for evaluation.output_index < evaluation.output_times.len
		&& evaluation.output_times[evaluation.output_index] == t {
		evaluation.sampled_times << t
		evaluation.sampled_states << state.clone()
		evaluation.output_index++
	}
}

fn rk45_sample_interval(start f64, start_state []f64, end f64, end_state []f64, k1 []f64, k3 []f64, k4 []f64, k5 []f64, k6 []f64, k7 []f64, sample_end f64, mut evaluation RK45EvaluationState) {
	mut output_index := evaluation.output_index
	mut step_sample_times := []f64{}
	mut step_sample_states := [][]f64{}
	for output_index < evaluation.output_times.len {
		sample_time := evaluation.output_times[output_index]
		if (evaluation.direction > 0.0 && sample_time > sample_end)
			|| (evaluation.direction < 0.0 && sample_time < sample_end) {
			break
		}
		sampled_state := rk45_interpolate_state(start, start_state, end, end_state, k1, k3, k4,
			k5, k6, k7, sample_time)
		if !finite_state(sampled_state) {
			evaluation.status = .non_finite_estimate
			return
		}
		step_sample_times << sample_time
		step_sample_states << sampled_state
		output_index++
	}
	for sample_time in step_sample_times {
		evaluation.sampled_times << sample_time
	}
	for sampled_state in step_sample_states {
		evaluation.sampled_states << sampled_state
	}
	evaluation.output_index = output_index
}

fn rk45_interpolate_state(start f64, start_state []f64, end f64, end_state []f64, k1 []f64, k3 []f64, k4 []f64, k5 []f64, k6 []f64, k7 []f64, t f64) []f64 {
	if t == start {
		return start_state.clone()
	}
	if t == end {
		return end_state.clone()
	}
	h := end - start
	theta := (t - start) / h
	one_minus_theta := 1.0 - theta
	mut sampled_state := []f64{len: start_state.len}
	for i in 0 .. start_state.len {
		rcont1 := start_state[i]
		rcont2 := end_state[i] - start_state[i]
		rcont3 := h * k1[i] - rcont2
		rcont4 := 2.0 * rcont2 - h * (k1[i] + k7[i])
		rcont5 := h * (dp_d1 * k1[i] + dp_d3 * k3[i] + dp_d4 * k4[i] + dp_d5 * k5[i] +
			dp_d6 * k6[i] + dp_d7 * k7[i])
		sampled_state[i] = rcont1 + theta * (rcont2 + one_minus_theta * (rcont3 +
			theta * (rcont4 + one_minus_theta * rcont5)))
	}
	return sampled_state
}

fn rk45_localize_event(f ODEEventFunction, start f64, start_state []f64, end f64, end_state []f64, k1 []f64, k3 []f64, k4 []f64, k5 []f64, k6 []f64, k7 []f64, start_value f64, end_value f64, params []f64, mut evaluation RK45EvaluationState) EventLocation {
	if end_value == 0.0 {
		return EventLocation{
			t:     end
			state: end_state.clone()
		}
	}
	mut left := start
	mut right := end
	mut left_value := start_value
	mut right_value := end_value
	for {
		midpoint := left + (right - left) * 0.5
		if midpoint == left || midpoint == right {
			break
		}
		midpoint_state := rk45_interpolate_state(start, start_state, end, end_state, k1, k3,
			k4, k5, k6, k7, midpoint)
		if !finite_state(midpoint_state) {
			evaluation.status = .non_finite_estimate
			return EventLocation{
				t:     midpoint
				state: midpoint_state
			}
		}
		midpoint_value := rk45_evaluate_event(f, midpoint, midpoint_state, params, mut evaluation)
		if evaluation.status != .converged || midpoint_value == 0.0 {
			return EventLocation{
				t:     midpoint
				state: midpoint_state
			}
		}
		if (left_value < 0.0 && midpoint_value < 0.0)
			|| (left_value > 0.0 && midpoint_value > 0.0) {
			left = midpoint
			left_value = midpoint_value
		} else {
			right = midpoint
			right_value = midpoint_value
		}
	}
	if math.abs(left_value) <= math.abs(right_value) {
		return EventLocation{
			t:     left
			state: rk45_interpolate_state(start, start_state, end, end_state, k1, k3, k4, k5,
				k6, k7, left)
		}
	}
	return EventLocation{
		t:     right
		state: rk45_interpolate_state(start, start_state, end, end_state, k1, k3, k4, k5, k6,
			k7, right)
	}
}

fn rk45_evaluate(f ODEFunction, t f64, state []f64, params []f64, mut evaluation RK45EvaluationState) []f64 {
	if evaluation.calls + evaluation.event_calls >= evaluation.limit {
		evaluation.status = .max_evaluations
		return []f64{}
	}
	values := f(t, state, params)
	evaluation.calls++
	if values.len != state.len {
		evaluation.status = .invalid_function_output
		return []f64{}
	}
	for value in values {
		if !finite_value(value) {
			evaluation.status = .non_finite_function_value
			return []f64{}
		}
	}
	return values
}

fn rk45_evaluate_event(f ODEEventFunction, t f64, state []f64, params []f64, mut evaluation RK45EvaluationState) f64 {
	if evaluation.calls + evaluation.event_calls >= evaluation.limit {
		evaluation.status = .max_evaluations
		return 0.0
	}
	value := f(t, state.clone(), params)
	evaluation.event_calls++
	if !finite_value(value) {
		evaluation.status = .non_finite_event_value
	}
	return value
}

fn rk45_result(t f64, state []f64, error_norm f64, evaluation RK45EvaluationState, n_steps int, n_accepted int, n_rejected int, status RK45Status) RK45Result {
	return RK45Result{
		t:              t
		state:          state.clone()
		sampled_times:  if evaluation.sampled_times.len > 0 {
			evaluation.sampled_times.clone()
		} else {
			[]f64{}
		}
		sampled_states: if evaluation.sampled_states.len > 0 {
			evaluation.sampled_states.clone()
		} else {
			[][]f64{}
		}
		error_norm:     error_norm
		n_calls:        evaluation.calls
		n_event_calls:  evaluation.event_calls
		n_steps:        n_steps
		n_accepted:     n_accepted
		n_rejected:     n_rejected
		status:         status
	}
}

@[direct_array_access]
fn rk45_integrate_2d(f ODEFunction, t_init f64, t_end f64, direction f64, span f64, step_init f64, abs_tol f64, rel_tol f64, max_step f64, max_steps int, fn_params []f64, mut state []f64, k1 []f64, mut stage []f64, mut candidate []f64, mut evaluation RK45EvaluationState) RK45Result {
	mut t := t_init
	mut step_size := step_init
	mut y0 := state[0]
	mut y1 := state[1]
	mut k1_0 := k1[0]
	mut k1_1 := k1[1]
	mut eval_calls := evaluation.calls
	eval_limit := evaluation.limit
	mut n_steps := 0
	mut n_accepted := 0
	mut n_rejected := 0
	mut last_error_norm := 0.0
	mut prev_log_error := 0.0
	mut has_prev_error := false
	mut step_rejected := false

	for t != t_end {
		if n_steps >= max_steps {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_steps)
		}
		remaining := rk45_abs(t_end - t)
		step := direction * if step_size < remaining { step_size } else { remaining }
		if step == 0.0 || t + step == t {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .precision_limit)
		}
		step_end := if step_size >= remaining { t_end } else { t + step }
		n_steps++

		// Stage 2
		s2_0 := y0 + step * dp_a21 * k1_0
		s2_1 := y1 + step * dp_a21 * k1_1
		if !finite_value(s2_0) || !finite_value(s2_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		stage[0] = s2_0
		stage[1] = s2_1
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		k2 := f(t + step * dp_c2, stage, fn_params)
		eval_calls++
		if k2.len != 2 {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .invalid_function_output)
		}
		k2_0 := k2[0]
		k2_1 := k2[1]
		if !finite_value(k2_0) || !finite_value(k2_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		// Stage 3
		s3_0 := y0 + step * (dp_a31 * k1_0 + dp_a32 * k2_0)
		s3_1 := y1 + step * (dp_a31 * k1_1 + dp_a32 * k2_1)
		if !finite_value(s3_0) || !finite_value(s3_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		stage[0] = s3_0
		stage[1] = s3_1
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		k3 := f(t + step * dp_c3, stage, fn_params)
		eval_calls++
		if k3.len != 2 {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .invalid_function_output)
		}
		k3_0 := k3[0]
		k3_1 := k3[1]
		if !finite_value(k3_0) || !finite_value(k3_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		// Stage 4
		s4_0 := y0 + step * (dp_a41 * k1_0 + dp_a42 * k2_0 + dp_a43 * k3_0)
		s4_1 := y1 + step * (dp_a41 * k1_1 + dp_a42 * k2_1 + dp_a43 * k3_1)
		if !finite_value(s4_0) || !finite_value(s4_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		stage[0] = s4_0
		stage[1] = s4_1
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		k4 := f(t + step * dp_c4, stage, fn_params)
		eval_calls++
		if k4.len != 2 {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .invalid_function_output)
		}
		k4_0 := k4[0]
		k4_1 := k4[1]
		if !finite_value(k4_0) || !finite_value(k4_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		// Stage 5
		s5_0 := y0 + step * (dp_a51 * k1_0 + dp_a52 * k2_0 + dp_a53 * k3_0 + dp_a54 * k4_0)
		s5_1 := y1 + step * (dp_a51 * k1_1 + dp_a52 * k2_1 + dp_a53 * k3_1 + dp_a54 * k4_1)
		if !finite_value(s5_0) || !finite_value(s5_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		stage[0] = s5_0
		stage[1] = s5_1
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		k5 := f(t + step * dp_c5, stage, fn_params)
		eval_calls++
		if k5.len != 2 {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .invalid_function_output)
		}
		k5_0 := k5[0]
		k5_1 := k5[1]
		if !finite_value(k5_0) || !finite_value(k5_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		// Stage 6
		s6_0 := y0 +
			step * (dp_a61 * k1_0 + dp_a62 * k2_0 + dp_a63 * k3_0 + dp_a64 * k4_0 + dp_a65 * k5_0)
		s6_1 := y1 +
			step * (dp_a61 * k1_1 + dp_a62 * k2_1 + dp_a63 * k3_1 + dp_a64 * k4_1 + dp_a65 * k5_1)
		if !finite_value(s6_0) || !finite_value(s6_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		stage[0] = s6_0
		stage[1] = s6_1
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		k6 := f(step_end, stage, fn_params)
		eval_calls++
		if k6.len != 2 {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .invalid_function_output)
		}
		k6_0 := k6[0]
		k6_1 := k6[1]
		if !finite_value(k6_0) || !finite_value(k6_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		// Candidate + FSAL stage 7
		c0 := y0 +
			step * (dp_b1 * k1_0 + dp_b3 * k3_0 + dp_b4 * k4_0 + dp_b5 * k5_0 + dp_b6 * k6_0)
		c1 := y1 +
			step * (dp_b1 * k1_1 + dp_b3 * k3_1 + dp_b4 * k4_1 + dp_b5 * k5_1 + dp_b6 * k6_1)
		if !finite_value(c0) || !finite_value(c1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		candidate[0] = c0
		candidate[1] = c1
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		k7 := f(step_end, candidate, fn_params)
		eval_calls++
		if k7.len != 2 {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .invalid_function_output)
		}
		k7_0 := k7[0]
		k7_1 := k7[1]
		if !finite_value(k7_0) || !finite_value(k7_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		e0 := step * (dp_e1 * k1_0 + dp_e3 * k3_0 + dp_e4 * k4_0 + dp_e5 * k5_0 + dp_e6 * k6_0 +
			dp_e7 * k7_0)
		e1 := step * (dp_e1 * k1_1 + dp_e3 * k3_1 + dp_e4 * k4_1 + dp_e5 * k5_1 + dp_e6 * k6_1 +
			dp_e7 * k7_1)
		ay0 := rk45_abs(y0)
		ac0 := rk45_abs(c0)
		sc0 := abs_tol + rel_tol * if ay0 > ac0 { ay0 } else { ac0 }
		ay1 := rk45_abs(y1)
		ac1 := rk45_abs(c1)
		sc1 := abs_tol + rel_tol * if ay1 > ac1 { ay1 } else { ac1 }
		mut error_sq := 0.0
		if sc0 == 0.0 {
			if e0 != 0.0 {
				error_sq = math.inf(1)
			}
		} else {
			r0 := e0 / sc0
			error_sq = r0 * r0
		}
		if sc1 == 0.0 {
			if e1 != 0.0 {
				error_sq = math.inf(1)
			}
		} else {
			r1 := e1 / sc1
			error_sq += r1 * r1
		}
		last_error_norm = math.sqrt(error_sq * 0.5)
		if math.is_nan(last_error_norm) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}

		if last_error_norm <= 1.0 {
			y0 = c0
			y1 = c1
			k1_0 = k7_0
			k1_1 = k7_1
			t = step_end
			n_accepted++
			if t == t_end {
				state[0] = y0
				state[1] = y1
				evaluation.calls = eval_calls
				return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
					n_rejected, .converged)
			}
			step_size, prev_log_error = rk45_pi_next_step_fast(step_size, last_error_norm,
				prev_log_error, has_prev_error, step_rejected, max_step, span)
			has_prev_error = true
			step_rejected = false
		} else {
			n_rejected++
			step_rejected = true
			has_prev_error = false
			factor := if !finite_value(last_error_norm) {
				0.1
			} else {
				raw := 0.9 * rk45_fast_exp2(-0.2 * rk45_fast_log2(last_error_norm))
				if raw > 0.5 {
					0.5
				} else if raw < 0.1 {
					0.1
				} else {
					raw
				}
			}
			step_size *= factor
			if step_size > span {
				step_size = span
			}
			if max_step > 0.0 && step_size > max_step {
				step_size = max_step
			}
		}
		if step_size == 0.0 || !finite_value(step_size) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .precision_limit)
		}
	}
	state[0] = y0
	state[1] = y1
	evaluation.calls = eval_calls
	return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted, n_rejected,
		.converged)
}

// solve_rk45_into integrates y'=f(t,y) from t_start to t_end using adaptive
// Dormand-Prince 5(4) steps with FSAL stage reuse and a PI step-size controller,
// reusing preallocated scratch buffers for zero per-step RHS allocations.
@[direct_array_access]
pub fn solve_rk45_into(f ODEFunctionInto, params RK45Params) !RK45Result {
	if !finite_value(params.t_start) || !finite_value(params.t_end)
		|| params.initial_state.len == 0 || !finite_value(params.initial_step)
		|| !finite_value(params.max_step) || !finite_value(params.abs_tol)
		|| !finite_value(params.rel_tol) || params.initial_step < 0.0 || params.max_step < 0.0
		|| params.abs_tol < 0.0 || params.rel_tol < 0.0
		|| (params.abs_tol == 0.0 && params.rel_tol == 0.0) || params.max_steps < 1
		|| params.max_evals < 1 {
		return error('invalid RK45 parameters')
	}
	for value in params.initial_state {
		if !finite_value(value) {
			return error('RK45 initial state must contain only finite values')
		}
	}
	for value in params.function_params {
		if !finite_value(value) {
			return error('RK45 function parameters must contain only finite values')
		}
	}
	direction := if params.t_start <= params.t_end { 1.0 } else { -1.0 }
	if !valid_output_times(params.output_times, params.t_start, params.t_end, direction) {
		return error('RK45 output times must be finite, ordered, and within the integration interval')
	}
	mut evaluation := RK45EvaluationState{
		limit:        params.max_evals
		direction:    direction
		output_times: if params.output_times.len > 0 {
			params.output_times.clone()
		} else {
			[]f64{}
		}
	}
	if evaluation.output_times.len > 0 {
		rk45_sample_initial_state(params.t_start, params.initial_state, mut evaluation)
	}
	mut event_value := 0.0
	mut has_event := false
	if event_function := params.event_function {
		has_event = true
		event_value = rk45_evaluate_event(event_function, params.t_start, params.initial_state,
			params.function_params, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(params.t_start, params.initial_state, 0.0, evaluation, 0, 0,
				0, evaluation.status)
		}
		if event_value == 0.0 {
			return rk45_result(params.t_start, params.initial_state, 0.0, evaluation, 0, 0,
				0, .event_detected)
		}
	}
	if params.t_start == params.t_end {
		return rk45_result(params.t_end, params.initial_state, 0.0, evaluation, 0, 0, 0,
			.converged)
	}
	span := rk45_abs(params.t_end - params.t_start)
	if !finite_value(span) {
		return error('RK45 integration span must be finite')
	}

	dim := params.initial_state.len
	mut state := params.initial_state.clone()
	mut k1 := []f64{len: dim}
	mut stage := []f64{len: dim}
	mut candidate := []f64{len: dim}
	mut t := params.t_start
	rk45_evaluate_into(f, t, state, params.function_params, mut k1, mut evaluation)
	if evaluation.status != .converged {
		return rk45_result(t, state, 0.0, evaluation, 0, 0, 0, evaluation.status)
	}

	mut step_size := if params.initial_step > 0.0 {
		params.initial_step
	} else {
		rk45_select_initial_step_into(f, t, state, k1, direction, span, params, mut stage, mut
			candidate, mut evaluation)
	}
	if evaluation.status != .converged {
		return rk45_result(t, state, 0.0, evaluation, 0, 0, 0, evaluation.status)
	}
	if params.max_step > 0.0 && step_size > params.max_step {
		step_size = params.max_step
	}
	if step_size > span {
		step_size = span
	}

	t_end := params.t_end
	abs_tol := params.abs_tol
	rel_tol := params.rel_tol
	max_step := params.max_step
	max_steps := params.max_steps
	fn_params := params.function_params
	has_outputs := evaluation.output_times.len > 0

	if dim == 2 && !has_event && !has_outputs {
		return rk45_into_integrate_2d(f, t, t_end, direction, span, step_size, abs_tol, rel_tol,
			max_step, max_steps, fn_params, mut state, mut k1, mut stage, mut candidate, mut
			evaluation)
	}

	mut k2 := []f64{len: dim}
	mut k3 := []f64{len: dim}
	mut k4 := []f64{len: dim}
	mut k5 := []f64{len: dim}
	mut k6 := []f64{len: dim}
	mut k7 := []f64{len: dim}
	mut n_steps := 0
	mut n_accepted := 0
	mut n_rejected := 0
	mut last_error_norm := 0.0
	mut prev_log_error := 0.0
	mut has_prev_error := false
	mut step_rejected := false
	inv_dim := 1.0 / f64(dim)

	for t != t_end {
		if n_steps >= max_steps {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_steps)
		}
		remaining := rk45_abs(t_end - t)
		step := direction * if step_size < remaining { step_size } else { remaining }
		if step == 0.0 || t + step == t {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .precision_limit)
		}
		step_end := if step_size >= remaining { t_end } else { t + step }
		n_steps++

		for i in 0 .. dim {
			stage[i] = state[i] + step * dp_a21 * k1[i]
		}
		if !finite_state(stage) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		rk45_evaluate_into(f, t + step * dp_c2, stage, fn_params, mut k2, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		for i in 0 .. dim {
			stage[i] = state[i] + step * (dp_a31 * k1[i] + dp_a32 * k2[i])
		}
		if !finite_state(stage) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		rk45_evaluate_into(f, t + step * dp_c3, stage, fn_params, mut k3, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		for i in 0 .. dim {
			stage[i] = state[i] + step * (dp_a41 * k1[i] + dp_a42 * k2[i] + dp_a43 * k3[i])
		}
		if !finite_state(stage) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		rk45_evaluate_into(f, t + step * dp_c4, stage, fn_params, mut k4, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		for i in 0 .. dim {
			stage[i] = state[i] +
				step * (dp_a51 * k1[i] + dp_a52 * k2[i] + dp_a53 * k3[i] + dp_a54 * k4[i])
		}
		if !finite_state(stage) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		rk45_evaluate_into(f, t + step * dp_c5, stage, fn_params, mut k5, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		for i in 0 .. dim {
			stage[i] = state[i] +
				step * (dp_a61 * k1[i] + dp_a62 * k2[i] + dp_a63 * k3[i] + dp_a64 * k4[i] + dp_a65 * k5[i])
		}
		if !finite_state(stage) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		rk45_evaluate_into(f, step_end, stage, fn_params, mut k6, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		for i in 0 .. dim {
			candidate[i] = state[i] +
				step * (dp_b1 * k1[i] + dp_b3 * k3[i] + dp_b4 * k4[i] + dp_b5 * k5[i] + dp_b6 * k6[i])
		}
		if !finite_state(candidate) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}

		rk45_evaluate_into(f, step_end, candidate, fn_params, mut k7, mut evaluation)
		if evaluation.status != .converged {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, evaluation.status)
		}

		mut error_sq := 0.0
		for i in 0 .. dim {
			error_val := step * (dp_e1 * k1[i] + dp_e3 * k3[i] + dp_e4 * k4[i] +
				dp_e5 * k5[i] + dp_e6 * k6[i] + dp_e7 * k7[i])
			as_i := rk45_abs(state[i])
			ac_i := rk45_abs(candidate[i])
			scale := abs_tol + rel_tol * if as_i > ac_i { as_i } else { ac_i }
			if scale == 0.0 {
				if error_val != 0.0 {
					error_sq = math.inf(1)
					break
				}
			} else {
				ratio := error_val / scale
				error_sq += ratio * ratio
			}
		}
		last_error_norm = math.sqrt(error_sq * inv_dim)
		if math.is_nan(last_error_norm) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}

		if last_error_norm <= 1.0 {
			if has_event || evaluation.output_index < evaluation.output_times.len {
				step_start := t
				step_start_state := state.clone()
				mut reached_event := false
				mut event_time := step_end
				mut event_state := []f64{}
				if event_function := params.event_function {
					next_event_value := rk45_evaluate_event(event_function, step_end, candidate,
						fn_params, mut evaluation)
					if evaluation.status != .converged {
						return rk45_result(step_start, step_start_state, last_error_norm,
							evaluation, n_steps, n_accepted, n_rejected, evaluation.status)
					}
					if event_crossed(event_value, next_event_value) {
						location := rk45_localize_event(event_function, step_start,
							step_start_state, step_end, candidate, k1, k3, k4, k5, k6, k7,
							event_value, next_event_value, fn_params, mut evaluation)
						if evaluation.status != .converged {
							return rk45_result(step_start, step_start_state, last_error_norm,
								evaluation, n_steps, n_accepted, n_rejected, evaluation.status)
						}
						event_time = location.t
						event_state = location.state
						reached_event = true
					} else {
						event_value = next_event_value
					}
				}
				if evaluation.output_index < evaluation.output_times.len {
					rk45_sample_interval(step_start, step_start_state, step_end, candidate, k1,
						k3, k4, k5, k6, k7, if reached_event { event_time } else { step_end },
						mut evaluation)
					if evaluation.status != .converged {
						return rk45_result(step_start, step_start_state, last_error_norm,
							evaluation, n_steps, n_accepted, n_rejected, evaluation.status)
					}
				}
				if reached_event {
					n_accepted++
					return rk45_result(event_time, event_state, last_error_norm, evaluation,
						n_steps, n_accepted, n_rejected, .event_detected)
				}
			}
			for i in 0 .. dim {
				state[i] = candidate[i]
				k1[i] = k7[i]
			}
			t = step_end
			n_accepted++
			if t == t_end {
				return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
					n_rejected, .converged)
			}
			step_size, prev_log_error = rk45_pi_next_step_fast(step_size, last_error_norm,
				prev_log_error, has_prev_error, step_rejected, max_step, span)
			has_prev_error = true
			step_rejected = false
		} else {
			n_rejected++
			step_rejected = true
			has_prev_error = false
			factor := if !finite_value(last_error_norm) {
				0.1
			} else {
				raw := 0.9 * rk45_fast_exp2(-0.2 * rk45_fast_log2(last_error_norm))
				if raw > 0.5 {
					0.5
				} else if raw < 0.1 {
					0.1
				} else {
					raw
				}
			}
			step_size *= factor
			if step_size > span {
				step_size = span
			}
			if max_step > 0.0 && step_size > max_step {
				step_size = max_step
			}
		}
		if step_size == 0.0 || !finite_value(step_size) {
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .precision_limit)
		}
	}
	return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
		n_rejected, .converged)
}

@[direct_array_access]
fn rk45_into_integrate_2d(f ODEFunctionInto, t_init f64, t_end f64, direction f64, span f64, step_init f64, abs_tol f64, rel_tol f64, max_step f64, max_steps int, fn_params []f64, mut state []f64, mut k_buf []f64, mut stage []f64, mut candidate []f64, mut evaluation RK45EvaluationState) RK45Result {
	mut t := t_init
	mut step_size := step_init
	mut y0 := state[0]
	mut y1 := state[1]
	mut k1_0 := k_buf[0]
	mut k1_1 := k_buf[1]
	mut eval_calls := evaluation.calls
	eval_limit := evaluation.limit
	mut n_steps := 0
	mut n_accepted := 0
	mut n_rejected := 0
	mut last_error_norm := 0.0
	mut prev_log_error := 0.0
	mut has_prev_error := false
	mut step_rejected := false

	for t != t_end {
		if n_steps >= max_steps {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_steps)
		}
		remaining := rk45_abs(t_end - t)
		step := direction * if step_size < remaining { step_size } else { remaining }
		if step == 0.0 || t + step == t {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .precision_limit)
		}
		step_end := if step_size >= remaining { t_end } else { t + step }
		n_steps++

		// Stage 2
		s2_0 := y0 + step * dp_a21 * k1_0
		s2_1 := y1 + step * dp_a21 * k1_1
		if !finite_value(s2_0) || !finite_value(s2_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		stage[0] = s2_0
		stage[1] = s2_1
		f(t + step * dp_c2, stage, fn_params, mut k_buf)
		eval_calls++
		k2_0 := k_buf[0]
		k2_1 := k_buf[1]
		if !finite_value(k2_0) || !finite_value(k2_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		// Stage 3
		s3_0 := y0 + step * (dp_a31 * k1_0 + dp_a32 * k2_0)
		s3_1 := y1 + step * (dp_a31 * k1_1 + dp_a32 * k2_1)
		if !finite_value(s3_0) || !finite_value(s3_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		stage[0] = s3_0
		stage[1] = s3_1
		f(t + step * dp_c3, stage, fn_params, mut k_buf)
		eval_calls++
		k3_0 := k_buf[0]
		k3_1 := k_buf[1]
		if !finite_value(k3_0) || !finite_value(k3_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		// Stage 4
		s4_0 := y0 + step * (dp_a41 * k1_0 + dp_a42 * k2_0 + dp_a43 * k3_0)
		s4_1 := y1 + step * (dp_a41 * k1_1 + dp_a42 * k2_1 + dp_a43 * k3_1)
		if !finite_value(s4_0) || !finite_value(s4_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		stage[0] = s4_0
		stage[1] = s4_1
		f(t + step * dp_c4, stage, fn_params, mut k_buf)
		eval_calls++
		k4_0 := k_buf[0]
		k4_1 := k_buf[1]
		if !finite_value(k4_0) || !finite_value(k4_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		// Stage 5
		s5_0 := y0 + step * (dp_a51 * k1_0 + dp_a52 * k2_0 + dp_a53 * k3_0 + dp_a54 * k4_0)
		s5_1 := y1 + step * (dp_a51 * k1_1 + dp_a52 * k2_1 + dp_a53 * k3_1 + dp_a54 * k4_1)
		if !finite_value(s5_0) || !finite_value(s5_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		stage[0] = s5_0
		stage[1] = s5_1
		f(t + step * dp_c5, stage, fn_params, mut k_buf)
		eval_calls++
		k5_0 := k_buf[0]
		k5_1 := k_buf[1]
		if !finite_value(k5_0) || !finite_value(k5_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		// Stage 6
		s6_0 := y0 +
			step * (dp_a61 * k1_0 + dp_a62 * k2_0 + dp_a63 * k3_0 + dp_a64 * k4_0 + dp_a65 * k5_0)
		s6_1 := y1 +
			step * (dp_a61 * k1_1 + dp_a62 * k2_1 + dp_a63 * k3_1 + dp_a64 * k4_1 + dp_a65 * k5_1)
		if !finite_value(s6_0) || !finite_value(s6_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		stage[0] = s6_0
		stage[1] = s6_1
		f(step_end, stage, fn_params, mut k_buf)
		eval_calls++
		k6_0 := k_buf[0]
		k6_1 := k_buf[1]
		if !finite_value(k6_0) || !finite_value(k6_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		// Candidate + FSAL stage 7
		c0 := y0 +
			step * (dp_b1 * k1_0 + dp_b3 * k3_0 + dp_b4 * k4_0 + dp_b5 * k5_0 + dp_b6 * k6_0)
		c1 := y1 +
			step * (dp_b1 * k1_1 + dp_b3 * k3_1 + dp_b4 * k4_1 + dp_b5 * k5_1 + dp_b6 * k6_1)
		if !finite_value(c0) || !finite_value(c1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}
		if eval_calls >= eval_limit {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .max_evaluations)
		}
		candidate[0] = c0
		candidate[1] = c1
		f(step_end, candidate, fn_params, mut k_buf)
		eval_calls++
		k7_0 := k_buf[0]
		k7_1 := k_buf[1]
		if !finite_value(k7_0) || !finite_value(k7_1) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_function_value)
		}

		e0 := step * (dp_e1 * k1_0 + dp_e3 * k3_0 + dp_e4 * k4_0 + dp_e5 * k5_0 + dp_e6 * k6_0 +
			dp_e7 * k7_0)
		e1 := step * (dp_e1 * k1_1 + dp_e3 * k3_1 + dp_e4 * k4_1 + dp_e5 * k5_1 + dp_e6 * k6_1 +
			dp_e7 * k7_1)
		ay0 := rk45_abs(y0)
		ac0 := rk45_abs(c0)
		sc0 := abs_tol + rel_tol * if ay0 > ac0 { ay0 } else { ac0 }
		ay1 := rk45_abs(y1)
		ac1 := rk45_abs(c1)
		sc1 := abs_tol + rel_tol * if ay1 > ac1 { ay1 } else { ac1 }
		mut error_sq := 0.0
		if sc0 == 0.0 {
			if e0 != 0.0 {
				error_sq = math.inf(1)
			}
		} else {
			r0 := e0 / sc0
			error_sq = r0 * r0
		}
		if sc1 == 0.0 {
			if e1 != 0.0 {
				error_sq = math.inf(1)
			}
		} else {
			r1 := e1 / sc1
			error_sq += r1 * r1
		}
		last_error_norm = math.sqrt(error_sq * 0.5)
		if math.is_nan(last_error_norm) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .non_finite_estimate)
		}

		if last_error_norm <= 1.0 {
			y0 = c0
			y1 = c1
			k1_0 = k7_0
			k1_1 = k7_1
			t = step_end
			n_accepted++
			if t == t_end {
				state[0] = y0
				state[1] = y1
				evaluation.calls = eval_calls
				return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
					n_rejected, .converged)
			}
			step_size, prev_log_error = rk45_pi_next_step_fast(step_size, last_error_norm,
				prev_log_error, has_prev_error, step_rejected, max_step, span)
			has_prev_error = true
			step_rejected = false
		} else {
			n_rejected++
			step_rejected = true
			has_prev_error = false
			factor := if !finite_value(last_error_norm) {
				0.1
			} else {
				raw := 0.9 * rk45_fast_exp2(-0.2 * rk45_fast_log2(last_error_norm))
				if raw > 0.5 {
					0.5
				} else if raw < 0.1 {
					0.1
				} else {
					raw
				}
			}
			step_size *= factor
			if step_size > span {
				step_size = span
			}
			if max_step > 0.0 && step_size > max_step {
				step_size = max_step
			}
		}
		if step_size == 0.0 || !finite_value(step_size) {
			state[0] = y0
			state[1] = y1
			evaluation.calls = eval_calls
			return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted,
				n_rejected, .precision_limit)
		}
	}
	state[0] = y0
	state[1] = y1
	evaluation.calls = eval_calls
	return rk45_result(t, state, last_error_norm, evaluation, n_steps, n_accepted, n_rejected,
		.converged)
}

@[direct_array_access]
fn rk45_evaluate_into(f ODEFunctionInto, t f64, state []f64, params []f64, mut out []f64, mut evaluation RK45EvaluationState) {
	if evaluation.calls + evaluation.event_calls >= evaluation.limit {
		evaluation.status = .max_evaluations
		return
	}
	f(t, state, params, mut out)
	evaluation.calls++
	for i in 0 .. out.len {
		if !finite_value(out[i]) {
			evaluation.status = .non_finite_function_value
			return
		}
	}
}

@[direct_array_access]
fn rk45_select_initial_step_into(f ODEFunctionInto, t0 f64, y0 []f64, f0 []f64, direction f64, span f64, params RK45Params, mut y1 []f64, mut f1 []f64, mut evaluation RK45EvaluationState) f64 {
	dim := y0.len
	mut d0_sq := 0.0
	mut d1_sq := 0.0
	for i in 0 .. dim {
		sc := params.abs_tol + params.rel_tol * rk45_abs(y0[i])
		s := if sc > 0.0 { sc } else { 1.0 }
		r0 := y0[i] / s
		r1 := f0[i] / s
		d0_sq += r0 * r0
		d1_sq += r1 * r1
	}
	d0 := math.sqrt(d0_sq / f64(dim))
	d1 := math.sqrt(d1_sq / f64(dim))
	mut h0 := if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { 0.01 * (d0 / d1) }
	if h0 > span {
		h0 = span
	}
	if params.max_step > 0.0 && h0 > params.max_step {
		h0 = params.max_step
	}
	for i in 0 .. dim {
		y1[i] = y0[i] + direction * h0 * f0[i]
	}
	if !finite_state(y1) {
		return math.max(1e-6, h0 * 0.1)
	}
	rk45_evaluate_into(f, t0 + direction * h0, y1, params.function_params, mut f1, mut evaluation)
	if evaluation.status != .converged {
		return h0
	}
	mut d2_sq := 0.0
	for i in 0 .. dim {
		sc := params.abs_tol + params.rel_tol * rk45_abs(y0[i])
		s := if sc > 0.0 { sc } else { 1.0 }
		diff := (f1[i] - f0[i]) / s
		d2_sq += diff * diff
	}
	d2 := math.sqrt(d2_sq / f64(dim)) / h0
	max_d12 := if d1 > d2 { d1 } else { d2 }
	h1 := if max_d12 <= 1e-15 {
		math.max(1e-6, h0 * 1e-3)
	} else {
		math.pow(0.01 / max_d12, 0.2)
	}
	mut initial := math.min(100.0 * h0, h1)
	if !finite_value(initial) || initial <= 0.0 {
		initial = span / 100.0
	}
	return math.min(initial, span)
}
