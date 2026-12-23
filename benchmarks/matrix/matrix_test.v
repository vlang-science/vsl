module matrix

import math
import x.json2

fn ok(case_id string, impl string, median f64) map[string]json2.Any {
	mut r := map[string]json2.Any{}
	r['suite'] = json2.Any('s')
	r['case'] = json2.Any(case_id)
	r['impl'] = json2.Any(impl)
	r['status'] = json2.Any('ok')
	r['median_ms'] = json2.Any(median)
	return r
}

fn ok_with(case_id string, impl string, median f64, extra map[string]json2.Any) map[string]json2.Any {
	mut r := ok(case_id, impl, median)
	for k, v in extra {
		r[k] = v
	}
	return r
}

fn approx_eq(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn test_parse_records_ignores_other_lines() {
	text := 'header\nVSLBENCH {"suite":"a","case":"b","impl":"vsl"}\nVSLBENCH not-json\n'
	recs := parse_records(text)
	assert recs.len == 1
	assert recs[0]['suite'] or { json2.null } == json2.Any('a')
	assert recs[0]['case'] or { json2.null } == json2.Any('b')
	assert recs[0]['impl'] or { json2.null } == json2.Any('vsl')
}

fn test_parse_blas_converts_units() {
	text := 'ddot                           | n=100          | 1.50 μs         | checksum=3.0\n'
	rows := parse_blas(text, 'vsl')
	assert rows.len == 1
	assert (rows[0]['case'] or { json2.null }).str() == 'ddot_n=100'
	mean_ms := finite_f64(rows[0]['mean_ms'] or { json2.null }) or { -1.0 }
	assert approx_eq(mean_ms, 0.0015, 1e-12)
	chk := finite_f64(rows[0]['checksum'] or { json2.null }) or { -1.0 }
	assert chk == 3.0
}

fn test_parse_numpy_pipe_pairs_v_and_numpy_rows() {
	v_rows, _ := parse_numpy_pipe('gemm | 128x128 | 1.5 | 2.8\n', 'matmul', {
		'gemm': 'gemm'
	})
	_, ref_rows := parse_numpy_pipe('numpy gemm 128x128 | 2.50 ms | 1.7 GFLOPS\n', 'matmul', {
		'gemm': 'gemm'
	})
	assert v_rows.len == 1 && ref_rows.len == 1
	assert (v_rows[0]['case'] or { json2.null }).str() == (ref_rows[0]['case'] or { json2.null }).str()
	gf := finite_f64(ref_rows[0]['gflops'] or { json2.null }) or { -1.0 }
	assert gf == 1.7
}

fn test_parse_lapack_row() {
	rows := parse_lapack('dgesv 64x64 | median 0.123 ms | checksum 1.5\n', 'lapack', 'vsl')
	assert rows.len == 1
	med := finite_f64(rows[0]['median_ms'] or { json2.null }) or { -1.0 }
	assert med == 0.123
}

fn test_parse_fft_selects_titled_table() {
	text := 'VSL PocketFFT real f64 forward transform\nsize,iterations,mean_us\n256,100,5.0\n'
	rows := parse_fft(text, 'VSL PocketFFT real f64', 'vsl')
	assert rows.len == 1
	mean_ms := finite_f64(rows[0]['mean_ms'] or { json2.null }) or { -1.0 }
	assert approx_eq(mean_ms, 0.005, 1e-12)
}

fn test_ratio_is_reference_over_primary() {
	result := build_result('c', {
		'vsl':   ok('c', 'vsl', 2.0)
		'numpy': ok('c', 'numpy', 6.0)
	}, 'vsl')
	assert (result['status'] or { json2.null }).str() == 'pass'
	ratio := finite_f64(result['numpy_over_vsl'] or { json2.null }) or { -1.0 }
	assert approx_eq(ratio, 3.0, 1e-12)
	assert (result['ratio_statistic'] or { json2.null }).str() == 'median'
}

fn test_mismatching_outputs_withhold_ratio_and_fail() {
	primary := ok_with('c', 'vsl', 2.0, {
		'check_x':       json2.Any([json2.Any(1.0), json2.Any(2.0)])
		'check_tol_abs': json2.Any(1e-9)
	})
	other := ok_with('c', 'numpy', 6.0, {
		'check_x': json2.Any([json2.Any(1.0), json2.Any(2.5)])
	})
	result := build_result('c', {
		'vsl':   primary
		'numpy': other
	}, 'vsl')
	assert (result['status'] or { json2.null }).str() == 'fail'
	assert (result['correctness_status'] or { json2.null }).str() == 'fail'
	ratio := result['numpy_over_vsl'] or { panic('missing key') }
	assert ratio is json2.Null
}

fn test_matching_outputs_pass_with_error_reported() {
	primary := ok_with('c', 'vsl', 2.0, {
		'check_x':       json2.Any([json2.Any(1.0)])
		'check_tol_rel': json2.Any(1e-6)
	})
	other := ok_with('c', 'numpy', 6.0, {
		'check_x': json2.Any([json2.Any(1.0 + 1e-9)])
	})
	result := build_result('c', {
		'vsl':   primary
		'numpy': other
	}, 'vsl')
	assert (result['correctness_status'] or { json2.null }).str() == 'pass'
	max_err := finite_f64(result['max_abs_error'] or { json2.null }) or { 1.0 }
	assert max_err < 1e-8
}

fn test_skipped_reference_is_listed_and_does_not_fake_ratio() {
	skipped := skipped_case('s', 'c', 'gsl', 'no gsl')
	result := build_result('c', {
		'vsl': ok('c', 'vsl', 2.0)
		'gsl': skipped
	}, 'vsl')
	assert (result['status'] or { json2.null }).str() == 'pass'
	assert 'gsl_over_vsl' !in result
	refs := (result['skipped_references'] or { json2.Any([]json2.Any{}) }).as_array()
	assert refs.len == 1
	assert (refs[0].as_map()['impl'] or { json2.null }).str() == 'gsl'
	assert (refs[0].as_map()['reason'] or { json2.null }).str() == 'no gsl'
}

fn test_skipped_primary_propagates_reason() {
	result := build_result('c', {
		'vsl-cuda': skipped_case('cuda', 'c', 'vsl-cuda', 'no GPU')
	}, 'vsl-cuda')
	assert (result['status'] or { json2.null }).str() == 'skipped'
	assert (result['skip_reason'] or { json2.null }).str() == 'no GPU'
}

fn test_gpu_ratios_include_transfer_inclusive_variants() {
	primary := ok_with('c', 'vsl-cuda', 1.0, {
		'end_to_end_ms':     json2.Any(4.0)
		'resident_total_ms': json2.Any(2.0)
	})
	result := build_result('c', {
		'vsl-cuda': primary
		'numpy':    ok('c', 'numpy', 8.0)
	}, 'vsl-cuda')
	assert approx_eq(finite_f64(result['numpy_over_vsl_cuda'] or { json2.null }) or { -1.0 },
		8.0, 1e-12)
	assert approx_eq(finite_f64(result['numpy_over_vsl_cuda_end_to_end'] or { json2.null }) or {
		-1.0
	}, 2.0, 1e-12)
	assert approx_eq(finite_f64(result['numpy_over_vsl_cuda_resident_total'] or { json2.null }) or {
		-1.0
	}, 4.0, 1e-12)
}

fn test_failed_primary_validation_is_a_failure() {
	primary := ok_with('c', 'vsl-cuda', 1.0, {
		'correctness_status': json2.Any('fail')
	})
	result := build_result('c', {
		'vsl-cuda': primary
	}, 'vsl-cuda')
	assert (result['status'] or { json2.null }).str() == 'fail'
}

fn test_cuda_gate_reports_reason_without_gpu() {
	msg := cuda_gate({
		'available': json2.Any(false)
		'reason':    json2.Any('nvidia-smi not found')
	}) or { '' }
	assert msg.contains('nvidia-smi')
	assert cuda_gate({
		'available':    json2.Any(true)
		'cuda_headers': json2.Any(true)
	}) == none
	msg2 := cuda_gate({
		'available':    json2.Any(true)
		'cuda_headers': json2.Any(false)
	}) or { '' }
	assert msg2.contains('headers')
}

fn test_markdown_and_json_are_strict() {
	results := aggregate([
		ok_with('c', 'vsl', 2.0, {
			'shape': json2.Any('1x1')
		}),
		ok('c', 'numpy', 4.0),
	], {
		's': 'vsl'
	})
	mut res_any := []json2.Any{}
	for r in results['s'] {
		res_any << json2.Any(r)
	}
	mut bench := map[string]json2.Any{}
	bench['benchmark'] = json2.Any('s')
	bench['title'] = json2.Any('S')
	bench['description'] = json2.Any('d')
	bench['unit'] = json2.Any('ms')
	bench['baseline'] = json2.Any([json2.Any('numpy')])
	bench['results'] = json2.Any(res_any)

	mut payload := map[string]json2.Any{}
	payload['schema_version'] = json2.Any(3)
	payload['generated_at'] = json2.Any('now')
	payload['environment'] = json2.Any({
		'gpu': json2.Any({
			'available': json2.Any(false)
			'reason':    json2.Any('x')
		})
		'gsl': json2.Any(map[string]json2.Any{})
	})
	payload['builds'] = json2.Any([]json2.Any{})
	payload['benchmarks'] = json2.Any([json2.Any(bench)])

	encoded := json2.encode(sanitize_json(json2.Any(payload)), prettify: true)
	assert encoded.contains('"schema_version": 3')
	md := render_markdown(payload)
	assert md.contains('numpy 4 ms (2x)')
}
