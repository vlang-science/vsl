module matrix

import math
import os
import regex
import runtime
import strconv
import time
import x.json2

pub const schema_version = 3
pub const prefix = 'VSLBENCH '
pub const correctness_fail_exit = 1

// SuiteSpec describes one benchmark suite in the VSL benchmark matrix.
pub struct SuiteSpec {
pub:
	name        string
	title       string
	primary     string
	description string
	baselines   []string
}

// BuildEntry records the outcome of compiling one benchmark binary.
pub struct BuildEntry {
pub mut:
	suite           string
	source          string
	command         string
	compile_seconds f64
	status          string
	error           string
}

// Runner executes V, C, and Python baseline commands for a matrix run.
pub struct Runner {
pub mut:
	v_cmd        []string
	v_src_root   string
	bench_dir    string
	build_dir    string
	python       string
	threads      int
	march_native bool
	quick        bool
	builds       []BuildEntry
}

// default_suites returns all supported benchmark suite names in canonical order.
pub fn default_suites() []string {
	return ['blas', 'matmul', 'gemv', 'conv2d', 'lapack', 'fft', 'cuda', 'ml', 'special', 'ode']
}

// all_suites returns the ordered metadata for every benchmark suite.
pub fn all_suites() []SuiteSpec {
	return [
		SuiteSpec{
			name:        'blas'
			title:       'BLAS (levels 1-3)'
			primary:     'vsl'
			description: 'benchmarks/blas_bench.v; VSL only, no matched reference'
			baselines:   []
		},
		SuiteSpec{
			name:        'matmul'
			title:       'GEMM vs NumPy'
			primary:     'vsl'
			description: 'benchmarks/vs_numpy/matmul_bench.v + numpy_baseline.py matmul'
			baselines:   ['numpy']
		},
		SuiteSpec{
			name:        'gemv'
			title:       'GEMV vs NumPy'
			primary:     'vsl'
			description: 'benchmarks/vs_numpy/gemv_bench.v + numpy_baseline.py gemv'
			baselines:   ['numpy']
		},
		SuiteSpec{
			name:        'conv2d'
			title:       'Conv2D vs NumPy'
			primary:     'vsl'
			description: 'benchmarks/vs_numpy/conv2d_bench.v + numpy_baseline.py conv2d'
			baselines:   ['numpy']
		},
		SuiteSpec{
			name:        'lapack'
			title:       'LAPACK vs SciPy'
			primary:     'vsl'
			description: 'benchmarks/vs_scipy/lapack_bench.v + scipy_lapack_baseline.py'
			baselines:   ['scipy']
		},
		SuiteSpec{
			name:        'fft'
			title:       'Real FFT vs NumPy'
			primary:     'vsl'
			description: 'benchmarks/fft_bench.v + fft_numpy_baseline.py'
			baselines:   ['numpy']
		},
		SuiteSpec{
			name:        'cuda'
			title:       'CUDA variants (#528)'
			primary:     'vsl-cuda'
			description: 'benchmarks/cuda_matrix_bench.v (-d cuda) + vs_numpy/cuda_baseline.py; also reports the VSL CPU backend'
			baselines:   ['numpy', 'vsl-cpu']
		},
		SuiteSpec{
			name:        'ml'
			title:       'Estimators vs scikit-learn (#529)'
			primary:     'vsl'
			description: 'benchmarks/vs_sklearn/ml_bench.v + sklearn_baseline.py'
			baselines:   ['scikit-learn']
		},
		SuiteSpec{
			name:        'special'
			title:       'Special functions vs GSL and SciPy (#529)'
			primary:     'vsl'
			description: 'benchmarks/vs_gsl/special_bench.v + gsl_special_bench.c + scipy_baseline.py special'
			baselines:   ['scipy', 'gsl']
		},
		SuiteSpec{
			name:        'ode'
			title:       'ODE solvers vs GSL and SciPy (#529)'
			primary:     'vsl'
			description: 'benchmarks/vs_gsl/ode_bench.v + gsl_ode_bench.c + scipy_baseline.py ode'
			baselines:   ['scipy', 'gsl']
		},
	]
}

// suite_by_name finds a SuiteSpec by name.
pub fn suite_by_name(name string) ?SuiteSpec {
	for s in all_suites() {
		if s.name == name {
			return s
		}
	}
	return none
}

fn is_finite(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

// finite_f64 extracts a finite f64 from a json2.Any value.
pub fn finite_f64(val json2.Any) ?f64 {
	match val {
		f64 {
			if is_finite(val) {
				return val
			}
			return none
		}
		i64 {
			return f64(val)
		}
		int {
			return f64(val)
		}
		u64 {
			return f64(val)
		}
		u32 {
			return f64(val)
		}
		i32 {
			return f64(val)
		}
		else {
			return none
		}
	}
}

fn any_str(m map[string]json2.Any, key string) string {
	val := m[key] or { return '' }
	if val is string {
		return val
	}
	return ''
}

fn any_bool(m map[string]json2.Any, key string) bool {
	val := m[key] or { return false }
	if val is bool {
		return val
	}
	return false
}

// sanitize_json recursively converts non-finite floats into json2.null for strict JSON output.
pub fn sanitize_json(val json2.Any) json2.Any {
	match val {
		f64 {
			if !is_finite(val) {
				return json2.null
			}
			return val
		}
		[]json2.Any {
			mut out := []json2.Any{cap: val.len}
			for item in val {
				out << sanitize_json(item)
			}
			return json2.Any(out)
		}
		map[string]json2.Any {
			mut out := map[string]json2.Any{}
			for k, v in val {
				out[k] = sanitize_json(v)
			}
			return json2.Any(out)
		}
		else {
			return val
		}
	}
}

// parse_records collects every `VSLBENCH {json}` line from text.
pub fn parse_records(text string) []map[string]json2.Any {
	mut records := []map[string]json2.Any{}
	for line in text.split_into_lines() {
		if !line.starts_with(prefix) {
			continue
		}
		payload := line[prefix.len..]
		decoded := json2.decode[json2.Any](payload) or { continue }
		if decoded is map[string]json2.Any {
			records << decoded
		}
	}
	return records
}

// parse_time_ms parses a number with an optional time unit (ns, us, ms, s) into milliseconds.
pub fn parse_time_ms(text string) ?f64 {
	trimmed := text.trim_space()
	if trimmed == '' {
		return none
	}
	mut num_part := trimmed
	mut factor := 1.0
	if trimmed.ends_with('ns') {
		num_part = trimmed[..trimmed.len - 2].trim_space()
		factor = 1e-6
	} else if trimmed.ends_with('μs') {
		num_part = trimmed[..trimmed.len - 'μs'.len].trim_space()
		factor = 1e-3
	} else if trimmed.ends_with('us') {
		num_part = trimmed[..trimmed.len - 2].trim_space()
		factor = 1e-3
	} else if trimmed.ends_with('ms') {
		num_part = trimmed[..trimmed.len - 2].trim_space()
		factor = 1.0
	} else if trimmed.ends_with('s') {
		num_part = trimmed[..trimmed.len - 1].trim_space()
		factor = 1e3
	}
	val := strconv.atof64(num_part) or { return none }
	if !is_finite(val) {
		return none
	}
	return val * factor
}

fn make_ok_row(suite string, case_id string, impl string, mean_ms f64, op string, shape string) map[string]json2.Any {
	mut r := map[string]json2.Any{}
	r['suite'] = json2.Any(suite)
	r['case'] = json2.Any(case_id)
	r['impl'] = json2.Any(impl)
	r['status'] = json2.Any('ok')
	r['mean_ms'] = json2.Any(mean_ms)
	r['timing_statistic'] = json2.Any('mean')
	r['op'] = json2.Any(op)
	r['shape'] = json2.Any(shape)
	r['dtype'] = json2.Any('f64')
	r['device'] = json2.Any('cpu')
	return r
}

fn is_separator_cell(s string) bool {
	if s == '' {
		return true
	}
	for ch in s.bytes() {
		if ch != `-` && ch != `+` && ch != ` ` {
			return false
		}
	}
	return true
}

fn is_lower_alnum_underscore(s string) bool {
	if s == '' {
		return false
	}
	for ch in s.bytes() {
		if !((ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`) || ch == `_`) {
			return false
		}
	}
	return true
}

fn is_shape_digits(s string) bool {
	parts := s.split('x')
	if parts.len < 2 {
		return false
	}
	for part in parts {
		if part == '' {
			return false
		}
		for ch in part.bytes() {
			if ch < `0` || ch > `9` {
				return false
			}
		}
	}
	return true
}

// parse_blas parses `op | size | time | extra` rows from blas_bench.v.
pub fn parse_blas(text string, impl string) []map[string]json2.Any {
	mut out := []map[string]json2.Any{}
	for line in text.split_into_lines() {
		raw_parts := line.split('|')
		if raw_parts.len < 3 {
			continue
		}
		mut parts := []string{cap: raw_parts.len}
		for p in raw_parts {
			parts << p.trim_space()
		}
		if parts[0] == 'Operation' || is_separator_cell(parts[0]) {
			continue
		}
		ms := parse_time_ms(parts[2]) or { continue }
		if !is_lower_alnum_underscore(parts[0]) {
			continue
		}
		mut row := make_ok_row('blas', '${parts[0]}_${parts[1]}', impl, ms, parts[0], parts[1])
		if parts.len > 3 {
			if parts[3].ends_with('GFLOPS') {
				gf := strconv.atof64(parts[3].fields()[0]) or { math.nan() }
				if is_finite(gf) {
					row['gflops'] = json2.Any(gf)
				}
			} else if parts[3].starts_with('checksum=') {
				cs := strconv.atof64(parts[3].all_after('checksum=')) or { math.nan() }
				if is_finite(cs) {
					row['checksum'] = json2.Any(cs)
				}
			}
		}
		out << row
	}
	return out
}

// parse_numpy_pipe parses vs_numpy V rows and NumPy rows into (v_rows, ref_rows).
pub fn parse_numpy_pipe(text string, suite string, v_names map[string]string) ([]map[string]json2.Any, []map[string]json2.Any) {
	mut v_rows := []map[string]json2.Any{}
	mut ref_rows := []map[string]json2.Any{}
	mut np_re := regex.regex_opt(r'^numpy ([A-Za-z0-9_]+) (\S+)$') or { return v_rows, ref_rows }
	for line in text.split_into_lines() {
		raw_parts := line.split('|')
		if raw_parts.len < 3 {
			continue
		}
		mut parts := []string{cap: raw_parts.len}
		for p in raw_parts {
			parts << p.trim_space()
		}
		if np_re.matches_string(parts[0]) {
			op := np_re.get_group_by_id(parts[0], 0)
			shape := np_re.get_group_by_id(parts[0], 1)
			ms := parse_time_ms(parts[1]) or { continue }
			mut row := make_ok_row(suite, '${op}_${shape}', 'numpy', ms, op, shape)
			for field_text in parts[2..] {
				if field_text.ends_with('GFLOPS') {
					gf := strconv.atof64(field_text.fields()[0]) or { math.nan() }
					if is_finite(gf) {
						row['gflops'] = json2.Any(gf)
					}
				}
				if field_text.contains('checksum=') {
					cs := strconv.atof64(field_text.all_after('checksum=')) or { math.nan() }
					if is_finite(cs) {
						row['checksum'] = json2.Any(cs)
					}
				}
			}
			ref_rows << row
			continue
		}
		if parts[0] in v_names && is_shape_digits(parts[1]) {
			ms := strconv.atof64(parts[2]) or { continue }
			if !is_finite(ms) {
				continue
			}
			mut row := make_ok_row(suite, '${parts[0]}_${parts[1]}', 'vsl', ms, parts[0], parts[1])
			if parts.len > 3 {
				gf := strconv.atof64(parts[3]) or { math.nan() }
				if is_finite(gf) {
					row['gflops'] = json2.Any(gf)
				}
			}
			v_rows << row
		}
	}
	return v_rows, ref_rows
}

// parse_lapack parses `dgesv 64x64 | median 0.123 ms | checksum 1.0` rows.
pub fn parse_lapack(text string, suite string, impl string) []map[string]json2.Any {
	mut out := []map[string]json2.Any{}
	mut re := regex.regex_opt(r'^(\S+) (\d+x\d+) \| median ([0-9.eE+\-]+) ms \| checksum ([0-9.eE+\-]+)\s*$') or {
		return out
	}
	for line in text.split_into_lines() {
		if !re.matches_string(line) {
			continue
		}
		op := re.get_group_by_id(line, 0)
		shape := re.get_group_by_id(line, 1)
		med := strconv.atof64(re.get_group_by_id(line, 2)) or { continue }
		chk := strconv.atof64(re.get_group_by_id(line, 3)) or { continue }
		mut r := map[string]json2.Any{}
		r['suite'] = json2.Any(suite)
		r['case'] = json2.Any('${op}_${shape}')
		r['impl'] = json2.Any(impl)
		r['status'] = json2.Any('ok')
		r['median_ms'] = json2.Any(med)
		r['timing_statistic'] = json2.Any('median')
		r['checksum'] = json2.Any(chk)
		r['op'] = json2.Any(op)
		r['shape'] = json2.Any(shape)
		r['dtype'] = json2.Any('f64')
		r['device'] = json2.Any('cpu')
		out << r
	}
	return out
}

// parse_fft parses CSV `size,iterations,mean_us` rows following title_prefix.
pub fn parse_fft(text string, title_prefix string, impl string) []map[string]json2.Any {
	mut out := []map[string]json2.Any{}
	mut active := false
	mut row_re := regex.regex_opt(r'^\d+,\d+,[0-9.eE+\-]+$') or { return out }
	for line in text.split_into_lines() {
		if line.starts_with(title_prefix) {
			active = true
			continue
		}
		if active && row_re.matches_string(line) {
			parts := line.split(',')
			size := parts[0]
			iters := parts[1].int()
			mean_us := strconv.atof64(parts[2]) or { continue }
			mut row := make_ok_row('fft', 'rfft_f64_${size}', impl, mean_us / 1000.0, 'rfft',
				size)
			row['iterations'] = json2.Any(iters)
			out << row
		} else if active && line.trim_space() != '' && !line.starts_with('size,') {
			break
		}
	}
	return out
}

// sanitize_name normalizes implementation names for JSON field prefixes.
pub fn sanitize_name(name string) string {
	if name == 'scikit-learn' {
		return 'sklearn'
	}
	lower := name.to_lower()
	mut out := []u8{cap: lower.len}
	mut last_under := true
	for ch in lower.bytes() {
		if (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`) {
			out << ch
			last_under = false
		} else if !last_under {
			out << `_`
			last_under = true
		}
	}
	return out.bytestr().trim('_')
}

// record_ms returns the primary timing value and statistic label ('median' or 'mean').
pub fn record_ms(record map[string]json2.Any) (?f64, string) {
	for pair in [['median_ms', 'median'], ['mean_ms', 'mean']] {
		if val := record[pair[0]] {
			if f := finite_f64(val) {
				if f > 0 {
					return f, pair[1]
				}
			}
		}
	}
	return none, ''
}

// compare_checks compares `check_*` vectors between primary and reference records.
pub fn compare_checks(primary map[string]json2.Any, other map[string]json2.Any) (?f64, string) {
	tol_abs := if v := primary['check_tol_abs'] {
		finite_f64(v) or { 0.0 }
	} else {
		0.0
	}
	tol_rel := if v := primary['check_tol_rel'] {
		finite_f64(v) or { 0.0 }
	} else {
		0.0
	}
	mut worst := 0.0
	mut reason := ''
	mut compared := 0
	for key, val in primary {
		if !key.starts_with('check_') || key in ['check_tol_abs', 'check_tol_rel'] {
			continue
		}
		if val !is []json2.Any {
			continue
		}
		ref_val := other[key] or { continue }
		if ref_val !is []json2.Any {
			continue
		}
		p_arr := val.as_array()
		r_arr := ref_val.as_array()
		if r_arr.len != p_arr.len {
			return worst, '${key}: length ${p_arr.len} != ${r_arr.len}'
		}
		for idx := 0; idx < p_arr.len; idx++ {
			a := finite_f64(p_arr[idx]) or { return worst, '${key}: non-finite value' }
			b := finite_f64(r_arr[idx]) or { return worst, '${key}: non-finite value' }
			compared++
			err_val := math.abs(a - b)
			if err_val > worst {
				worst = err_val
			}
			if err_val > tol_abs + tol_rel * math.abs(b) && reason == '' {
				reason = '${key}: |${a:.6g} - ${b:.6g}| = ${err_val:.3g} exceeds ${tol_abs:g} + ${tol_rel:g}*|ref|'
			}
		}
	}
	if compared == 0 {
		return none, ''
	}
	return worst, reason
}

// build_result pairs every implementation measured for one case into a single result map.
pub fn build_result(case_id string, records map[string]map[string]json2.Any, primary string) map[string]json2.Any {
	has_base := primary in records
	mut anchor := map[string]json2.Any{}
	if has_base {
		anchor = records[primary].clone()
	} else {
		for _, rec in records {
			anchor = rec.clone()
			break
		}
	}

	mut result := map[string]json2.Any{}
	result['case'] = json2.Any(case_id)
	for key in ['op', 'dtype', 'shape', 'device', 'backend'] {
		if val := anchor[key] {
			if val !is json2.Null {
				result[key] = val
			}
		}
	}
	result['primary'] = json2.Any(primary)

	mut rec_map := map[string]json2.Any{}
	for impl_name, rec in records {
		rec_map[impl_name] = json2.Any(rec)
	}
	result['records'] = json2.Any(rec_map)
	result['skip_reason'] = json2.null

	if !has_base || any_str(anchor, 'status') == 'skipped' {
		result['status'] = json2.Any('skipped')
		skip_msg := if has_base {
			s := any_str(anchor, 'skip_reason')
			if s != '' { s } else { '${primary} produced no result' }
		} else {
			'${primary} produced no result'
		}
		result['skip_reason'] = json2.Any(skip_msg)
		result['correctness_status'] = json2.Any('not_checked')
		return result
	}
	if any_str(anchor, 'status') == 'fail' || any_str(anchor, 'correctness_status') == 'fail' {
		result['status'] = json2.Any('fail')
		result['correctness_status'] = json2.Any('fail')
		fail_msg := any_str(anchor, 'fail_reason')
		result['fail_reason'] = json2.Any(if fail_msg != '' {
			fail_msg
		} else {
			'correctness validation failed'
		})
		return result
	}

	prefix_name := sanitize_name(primary)
	ms, statistic := record_ms(anchor)
	result['${prefix_name}_median_ms'] = anchor['median_ms'] or { json2.null }
	result['${prefix_name}_mean_ms'] = anchor['mean_ms'] or { json2.null }
	result['${prefix_name}_stddev_ms'] = anchor['stddev_ms'] or { json2.null }
	for extra in ['gflops', 'checksum', 'peak_rss_kib', 'alloc_cold_ms', 'alloc_pooled_ms', 'h2d_ms',
		'warmup_first_launch_ms', 'd2h_ms', 'resident_total_ms', 'end_to_end_ms'] {
		if val := anchor[extra] {
			result['${prefix_name}_${extra}'] = val
		}
	}
	result['ratio_statistic'] = if statistic != '' { json2.Any(statistic) } else { json2.null }
	end_note := if 'end_to_end_ms' in anchor {
		' The plain ratio uses kernel-only time; *_resident_total adds H2D+D2H and *_end_to_end uses the pooled public API call.'
	} else {
		''
	}
	result['ratio_definition'] = json2.Any('<reference time> / ${primary} time, same statistic; > 1 means the reference took longer in this measurement.${end_note}')

	mut status := 'pass'
	mut correctness := 'not_checked'
	mut failures := []string{}
	mut skipped_refs := []json2.Any{}
	mut has_worst := false
	mut worst := 0.0

	for name, record in records {
		if name == primary {
			continue
		}
		key := sanitize_name(name)
		if any_str(record, 'status') == 'skipped' {
			mut skip_obj := map[string]json2.Any{}
			skip_obj['impl'] = json2.Any(name)
			sr := any_str(record, 'skip_reason')
			skip_obj['reason'] = json2.Any(if sr != '' { sr } else { 'skipped' })
			skipped_refs << json2.Any(skip_obj)
			continue
		}
		if any_str(record, 'status') == 'fail' || any_str(record, 'correctness_status') == 'fail' {
			fr := any_str(record, 'fail_reason')
			failures << '${name}: ${if fr != '' { fr } else { 'failed its own validation' }}'
			continue
		}
		for extra in ['median_ms', 'mean_ms', 'stddev_ms', 'gflops', 'checksum', 'peak_rss_kib'] {
			if val := record[extra] {
				result['${key}_${extra}'] = val
			}
		}
		err_val, reason := compare_checks(anchor, record)
		if err_val != none {
			if reason != '' {
				correctness = 'fail'
			} else if correctness != 'fail' {
				correctness = 'pass'
			}
			if !has_worst || err_val > worst {
				worst = err_val
				has_worst = true
			}
			if reason != '' {
				failures << '${name}: ${reason}'
				result['${key}_over_${prefix_name}'] = json2.null
				continue
			}
		}
		other_ms, other_stat := record_ms(record)
		if other_ms != none && other_stat == 'median' {
			for variant in ['resident_total', 'end_to_end'] {
				if t_val := anchor['${variant}_ms'] {
					if total := finite_f64(t_val) {
						if total > 0 {
							result['${key}_over_${prefix_name}_${variant}'] = json2.Any(other_ms / total)
						}
					}
				}
			}
		}
		if ms != none && other_ms != none {
			if other_stat != statistic {
				alt_key := if other_stat == 'mean' { 'mean_ms' } else { 'median_ms' }
				mut ratio_base := ms
				if alt_val := anchor[alt_key] {
					if a := finite_f64(alt_val) {
						if a > 0 {
							ratio_base = a
						}
					}
				}
				result['${key}_over_${prefix_name}'] = json2.Any(other_ms / ratio_base)
				result['${key}_ratio_statistic'] = json2.Any(other_stat)
			} else {
				result['${key}_over_${prefix_name}'] = json2.Any(other_ms / ms)
			}
		}
	}

	if has_worst {
		result['max_abs_error'] = json2.Any(worst)
	}
	if any_str(anchor, 'correctness_status') == 'pass' && correctness == 'not_checked' {
		correctness = 'pass'
	}
	if failures.len > 0 {
		status = 'fail'
		correctness = 'fail'
		result['fail_reason'] = json2.Any(failures.join('; '))
		mut keys_to_clear := []string{}
		for k, _ in result {
			if k.contains('_over_') {
				keys_to_clear << k
			}
		}
		for k in keys_to_clear {
			result[k] = json2.null
		}
	}
	result['status'] = json2.Any(status)
	result['correctness_status'] = json2.Any(correctness)
	if skipped_refs.len > 0 {
		result['skipped_references'] = json2.Any(skipped_refs)
	}
	return result
}

// aggregate groups records by suite and case, then pairs implementations.
pub fn aggregate(records []map[string]json2.Any, primary_by_suite map[string]string) map[string][]map[string]json2.Any {
	mut grouped := map[string]map[string]map[string]map[string]json2.Any{}
	for rec in records {
		s := any_str(rec, 'suite')
		c := any_str(rec, 'case')
		impl := any_str(rec, 'impl')
		if s !in grouped {
			grouped[s] = map[string]map[string]map[string]json2.Any{}
		}
		if c !in grouped[s] {
			grouped[s][c] = map[string]map[string]json2.Any{}
		}
		grouped[s][c][impl] = rec
	}
	mut out := map[string][]map[string]json2.Any{}
	for s, cases in grouped {
		primary := primary_by_suite[s] or { 'vsl' }
		mut list := []map[string]json2.Any{}
		for c, impls in cases {
			list << build_result(c, impls, primary)
		}
		out[s] = list
	}
	return out
}

// skipped_case creates an explicit skipped record.
pub fn skipped_case(suite string, case_id string, impl string, reason string) map[string]json2.Any {
	mut r := map[string]json2.Any{}
	r['suite'] = json2.Any(suite)
	r['case'] = json2.Any(case_id)
	r['impl'] = json2.Any(impl)
	r['status'] = json2.Any('skipped')
	r['skip_reason'] = json2.Any(reason)
	return r
}

// cuda_gate returns a human-readable skip reason when CUDA benchmarks cannot run.
pub fn cuda_gate(gpu map[string]json2.Any) ?string {
	if !any_bool(gpu, 'available') {
		reason := any_str(gpu, 'reason')
		return 'no usable NVIDIA GPU: ${if reason != '' { reason } else { 'unknown' }}'
	}
	if !any_bool(gpu, 'cuda_headers') {
		return 'CUDA toolkit headers (cuda_runtime.h) not found under /opt/cuda or /usr/local/cuda'
	}
	return none
}

fn fmt_ms(val json2.Any) string {
	f := finite_f64(val) or { return 'n/a' }
	return '${f:.4g}'
}

// result_row renders one Markdown table row for a paired result.
pub fn result_row(result map[string]json2.Any) string {
	primary := sanitize_name(any_str(result, 'primary'))
	mut ms_val := json2.Any(json2.null)
	if v := result['${primary}_median_ms'] {
		if v !is json2.Null {
			ms_val = v
		}
	}
	if ms_val is json2.Null {
		if v := result['${primary}_mean_ms'] {
			ms_val = v
		}
	}
	ms_text := if ms_val is json2.Null { '' } else { fmt_ms(ms_val) }

	over_tag := '_over_${primary}'
	mut grouped := map[string][]string{}
	mut group_order := []string{}
	for key, val in result {
		if !key.contains(over_tag) || key.ends_with('_ratio_statistic') {
			continue
		}
		idx := key.index(over_tag) or { continue }
		name := key[..idx]
		variant := key[idx + over_tag.len..]
		e2e := result['${primary}_end_to_end_ms'] or { json2.null }
		kernel_only := e2e !is json2.Null
		clean_var := variant.trim_left('_').replace('_', '-')
		label := if clean_var != '' {
			clean_var
		} else if kernel_only {
			'kernel-only'
		} else {
			''
		}
		ratio_text := if f := finite_f64(val) { '${f:.3g}x' } else { 'withheld' }
		combined := if label != '' { '${label} ${ratio_text}' } else { ratio_text }
		if name !in grouped {
			grouped[name] = []string{}
			group_order << name
		}
		grouped[name] << combined
	}

	mut refs := []string{}
	for name in group_order {
		mut ref_ms := json2.Any(json2.null)
		if v := result['${name}_median_ms'] {
			if v !is json2.Null {
				ref_ms = v
			}
		}
		if ref_ms is json2.Null {
			if v := result['${name}_mean_ms'] {
				ref_ms = v
			}
		}
		refs << '${name} ${fmt_ms(ref_ms)} ms (${grouped[name].join(', ')})'
	}
	if skipped_val := result['skipped_references'] {
		if skipped_val is []json2.Any {
			for item in skipped_val.as_array() {
				im := item.as_map()
				refs << '${any_str(im, 'impl')} skipped'
			}
		}
	}

	mut note := any_str(result, 'skip_reason')
	if note == '' {
		note = any_str(result, 'fail_reason')
	}
	note = note.replace('|', '/')
	if note.len > 160 {
		note = note[..160]
	}

	return '| ${any_str(result, 'case')} | ${any_str(result, 'shape')} | ${any_str(result, 'status')} | ${ms_text} | ${refs.join('; ')} | ${note} |'
}

fn str_or_none(m map[string]json2.Any, key string) string {
	val := m[key] or { return 'None' }
	if val is json2.Null {
		return 'None'
	}
	return val.str()
}

// render_markdown renders a full matrix payload to a Markdown report.
pub fn render_markdown(payload map[string]json2.Any) string {
	env := (payload['environment'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	gpu := (env['gpu'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	gsl := (env['gsl'] or { json2.Any(map[string]json2.Any{}) }).as_map()

	mut lines := [
		'# VSL benchmark matrix',
		'',
		'Generated ${any_str(payload, 'generated_at')} by `benchmarks/run_matrix.vsh` (schema ${payload['schema_version'] or { json2.Any(schema_version) }}).',
		'',
		'- Host: ${str_or_none(env, 'processor')} (${str_or_none(env, 'logical_cpu_count')} logical CPUs), ${str_or_none(env, 'os')}',
		'- V: ${str_or_none(env, 'v_version')}; flags `${str_or_none(env, 'v_flags')}`; C compiler: ${str_or_none(env, 'c_compiler')}',
		'- Reference threads: ${str_or_none(env, 'threads')} (OPENBLAS/OMP/MKL pinned); VSL CPU paths measured are single-threaded',
		'- Python ${str_or_none(env, 'python_version')}, NumPy ${str_or_none(env, 'numpy_version')}, SciPy ${str_or_none(env, 'scipy_version')}, scikit-learn ${str_or_none(env, 'sklearn_version')}, GSL ${str_or_none(gsl, 'version')}',
	]
	if any_bool(gpu, 'available') {
		lines << '- GPU: ${str_or_none(gpu, 'name')}, driver ${str_or_none(gpu, 'driver_version')}, memory ${str_or_none(gpu, 'memory_total')}, nvcc ${str_or_none(gpu, 'nvcc_release')}'
	} else {
		lines << '- GPU: unavailable (${str_or_none(gpu, 'reason')})'
	}
	lines << ''
	lines << 'Ratios are `reference time / VSL time` for the same statistic as measured on this host; a value above 1'
	lines << 'means the reference took longer in that one measurement. They describe these workloads only and do not rank libraries.'
	lines << ''

	benchmarks := (payload['benchmarks'] or { json2.Any([]json2.Any{}) }).as_array()
	for bench_any in benchmarks {
		bench := bench_any.as_map()
		lines << '## ${any_str(bench, 'title')}'
		lines << ''
		lines << any_str(bench, 'description')
		lines << ''
		lines << '| case | shape | status | VSL ms | references | note |'
		lines << '| --- | --- | --- | ---: | --- | --- |'
		results := (bench['results'] or { json2.Any([]json2.Any{}) }).as_array()
		for r_any in results {
			lines << result_row(r_any.as_map())
		}
		lines << ''
		for r_any in results {
			r := r_any.as_map()
			recs := (r['records'] or { json2.Any(map[string]json2.Any{}) }).as_map()
			detail_any := recs['vsl-cuda'] or { continue }
			detail := detail_any.as_map()
			if any_str(detail, 'status') == 'ok' {
				max_err := finite_f64(detail['max_abs_error'] or { json2.null }) or { 0.0 }
				lines << '- `${any_str(r, 'case')}` phases (ms): alloc cold ${fmt_ms(detail['alloc_cold_ms'] or { json2.null })}, pooled ${fmt_ms(detail['alloc_pooled_ms'] or { json2.null })}; H2D ${fmt_ms(detail['h2d_ms'] or { json2.null })}; first-launch warm-up ${fmt_ms(detail['warmup_first_launch_ms'] or { json2.null })}; kernel ${fmt_ms(detail['median_ms'] or { json2.null })}; D2H ${fmt_ms(detail['d2h_ms'] or { json2.null })}; pooled end-to-end API ${fmt_ms(detail['end_to_end_ms'] or { json2.null })}; ${str_or_none(detail, 'precision')}; CUDA ${str_or_none(detail, 'cuda_runtime_version')}, driver supports ${str_or_none(detail, 'cuda_driver_version_supported')}, cuBLAS ${str_or_none(detail, 'cublas_version')}, cuDNN ${str_or_none(detail, 'cudnn_version')}; max |error| ${max_err:.3g}'
			}
		}
		lines << ''
	}

	builds := (payload['builds'] or { json2.Any([]json2.Any{}) }).as_array()
	if builds.len > 0 {
		lines << '## Builds'
		lines << ''
		lines << '| suite | source | status | compile s |'
		lines << '| --- | --- | --- | ---: |'
		for b_any in builds {
			b := b_any.as_map()
			err_text := any_str(b, 'error')
			status_str := any_str(b, 'status') + if err_text != '' { ': ${err_text}' } else { '' }
			lines << '| ${any_str(b, 'suite')} | ${any_str(b, 'source')} | ${status_str} | ${b['compile_seconds'] or { json2.Any(0.0) }} |'
		}
		lines << ''
	}

	return lines.join('\n').trim_right('\n') + '\n'
}

fn run_text(args []string) ?string {
	if args.len == 0 {
		return none
	}
	res := os.exec(args)
	if res.exit_code != 0 {
		return none
	}
	return res.output.trim_space()
}

fn cpu_model() string {
	if content := os.read_file('/proc/cpuinfo') {
		for line in content.split_into_lines() {
			if line.starts_with('model name') {
				return line.all_after(':').trim_space()
			}
		}
	}
	return os.uname().machine
}

// detect_gpu probes NVIDIA GPU and CUDA toolkit availability.
pub fn detect_gpu() map[string]json2.Any {
	mut out := map[string]json2.Any{}
	smi := os.find_abs_path_of_executable('nvidia-smi') or {
		out['available'] = json2.Any(false)
		out['reason'] = json2.Any('nvidia-smi not found')
		return out
	}
	smi_out := run_text([smi, '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader']) or {
		out['available'] = json2.Any(false)
		out['reason'] = json2.Any('nvidia-smi reported no usable device')
		return out
	}
	first_line := smi_out.split_into_lines()[0] or { '' }
	parts := first_line.split(',')
	if parts.len < 3 {
		out['available'] = json2.Any(false)
		out['reason'] = json2.Any('nvidia-smi reported no usable device')
		return out
	}
	nvcc := os.find_abs_path_of_executable('nvcc') or {
		if os.exists('/opt/cuda/bin/nvcc') { '/opt/cuda/bin/nvcc' } else { '' }
	}
	mut nvcc_rel := json2.Any(json2.null)
	if nvcc != '' {
		if ver := run_text([nvcc, '--version']) {
			mut re := regex.regex_opt(r'release ([0-9.]+)') or { regex.RE{} }
			if re.matches_string(ver) || ver.contains('release ') {
				start, end := re.find(ver)
				if start >= 0 && end > start {
					nvcc_rel = json2.Any(ver[start..end].all_after('release ').trim_space())
				}
			}
		}
	}
	headers := os.exists('/opt/cuda/include/cuda_runtime.h')
		|| os.exists('/usr/local/cuda/include/cuda_runtime.h')
	out['available'] = json2.Any(true)
	out['name'] = json2.Any(parts[0].trim_space())
	out['driver_version'] = json2.Any(parts[1].trim_space())
	out['memory_total'] = json2.Any(parts[2].trim_space())
	out['nvcc_release'] = nvcc_rel
	out['cuda_headers'] = json2.Any(headers)
	return out
}

// gsl_info probes GSL availability via pkg-config.
pub fn gsl_info() map[string]json2.Any {
	mut out := map[string]json2.Any{}
	ver := run_text(['pkg-config', '--modversion', 'gsl']) or {
		out['available'] = json2.Any(false)
		out['reason'] = json2.Any('pkg-config could not find gsl (install libgsl development files)')
		return out
	}
	out['available'] = json2.Any(true)
	out['version'] = json2.Any(ver)
	out['cflags'] = json2.Any(run_text(['pkg-config', '--cflags', 'gsl']) or { '' })
	out['libs'] = json2.Any(run_text(['pkg-config', '--libs', 'gsl']) or { '-lgsl -lgslcblas' })
	return out
}

// environment_metadata collects host, compiler, and dependency metadata.
pub fn environment_metadata(v_cmd []string, python string, threads int, march_native bool, quick bool) map[string]json2.Any {
	u := os.uname()
	mut env := map[string]json2.Any{}
	env['os'] = json2.Any('${u.sysname}-${u.release}-${u.machine}')
	env['machine'] = json2.Any(u.machine)
	env['processor'] = json2.Any(cpu_model())
	env['logical_cpu_count'] = json2.Any(runtime.nr_cpus())
	py_ver := run_text([python, '-c', 'import platform; print(platform.python_version())']) or { '' }
	env['python_version'] = if py_ver != '' { json2.Any(py_ver) } else { json2.null }
	mut v_args := v_cmd.clone()
	v_args << 'version'
	v_ver := run_text(v_args) or { '' }
	env['v_version'] = if v_ver != '' { json2.Any(v_ver) } else { json2.null }
	gcc_ver := run_text(['gcc', '--version']) or { '' }
	gcc_first := if gcc_ver != '' { gcc_ver.split_into_lines()[0] or { '' } } else { '' }
	env['c_compiler'] = if gcc_first != '' { json2.Any(gcc_first) } else { json2.null }
	env['v_flags'] = json2.Any('-no-parallel -cc gcc -prod' +
		if march_native { ' -cflags -march=native' } else { '' })
	env['march_native'] = json2.Any(march_native)
	env['threads'] = json2.Any(threads)
	env['openblas_num_threads'] = json2.Any('${threads}')
	env['omp_num_threads'] = json2.Any('${threads}')
	env['gpu'] = json2.Any(detect_gpu())
	env['gsl'] = json2.Any(gsl_info())
	env['numpy_version'] = json2.null
	env['scipy_version'] = json2.null
	env['sklearn_version'] = json2.null
	env['quick'] = json2.Any(quick)
	return env
}

fn (r &Runner) child_env() map[string]string {
	mut env := os.environ()
	for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'] {
		env[key] = '${r.threads}'
	}
	if r.quick {
		env['VSL_BENCH_QUICK'] = '1'
	}
	return env
}

fn run_process_capture(command []string, env map[string]string, cwd string) (int, string, string) {
	if command.len == 0 {
		return 1, '', 'empty command'
	}
	exe := os.find_abs_path_of_executable(command[0]) or { command[0] }
	mut p := os.new_process(exe)
	if command.len > 1 {
		p.set_args(command[1..])
	}
	if cwd != '' {
		p.set_work_folder(cwd)
	}
	p.set_environment(env)
	p.set_redirect_stdio()
	p.run()
	stdout_text := p.stdout_slurp()
	stderr_text := p.stderr_slurp()
	p.wait()
	code := p.code
	p.close()
	return code, stdout_text, stderr_text
}

fn shell_join(args []string) string {
	mut parts := []string{cap: args.len}
	for a in args {
		if a == '' || a.contains(' ') || a.contains("'") || a.contains('"') {
			parts << "'" + a.replace("'", '\'"\'"\'') + "'"
		} else {
			parts << a
		}
	}
	return parts.join(' ')
}

fn safe_stem(suite string, source string) string {
	stem := os.base(source).all_before_last('.')
	raw := '${suite}_${stem}'
	mut out := []u8{cap: raw.len}
	for ch in raw.bytes() {
		if (ch >= `A` && ch <= `Z`) || (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`) {
			out << ch
		} else {
			out << `_`
		}
	}
	return out.bytestr()
}

// compile_v compiles a V benchmark program with -prod and records the build entry.
pub fn (mut r Runner) compile_v(suite string, source string, flags []string) ?string {
	name := safe_stem(suite, source) + $if windows { '.exe' } $else { '' }
	out_bin := os.join_path(r.build_dir, name)
	mut cmd := r.v_cmd.clone()
	cmd << ['-no-parallel', '-cc', 'gcc', '-prod']
	if r.march_native {
		cmd << ['-cflags', '-march=native']
	}
	cmd << flags
	src_path := os.join_path(r.v_src_root.trim_right('/\\'), source)
	cmd << ['-o', out_bin, src_path]

	sw := time.new_stopwatch()
	code, out_s, err_s := run_process_capture(cmd, r.child_env(), '')
	elapsed := math.round(f64(sw.elapsed().milliseconds()) / 100.0) / 10.0
	is_ok := code == 0 && os.exists(out_bin)
	mut entry := BuildEntry{
		suite:           suite
		source:          source
		command:         shell_join(cmd)
		compile_seconds: elapsed
		status:          if is_ok { 'ok' } else { 'fail' }
	}
	if !is_ok {
		combined := out_s + '\n' + err_s
		mut err_line := ''
		for l in combined.split_into_lines() {
			if l.to_lower().contains('error') {
				err_line = l
				break
			}
		}
		if err_line == '' {
			trimmed := if err_s.trim_space() != '' {
				err_s.trim_space()
			} else {
				out_s.trim_space()
			}
			err_line = if trimmed.len > 300 { trimmed[trimmed.len - 300..] } else { trimmed }
		}
		entry.error = if err_line.len > 300 { err_line[..300] } else { err_line }
	}
	r.builds << entry
	return if is_ok { out_bin } else { none }
}

// compile_c compiles a C GSL benchmark program with -O3 and records the build entry.
pub fn (mut r Runner) compile_c(suite string, source string, gsl map[string]json2.Any) ?string {
	name := safe_stem(suite, source) + $if windows { '.exe' } $else { '' }
	out_bin := os.join_path(r.build_dir, name)
	mut cmd := ['gcc', '-O3', '-o', out_bin, os.join_path(r.bench_dir, source)]
	for f in any_str(gsl, 'cflags').fields() {
		cmd << f
	}
	for f in any_str(gsl, 'libs').fields() {
		cmd << f
	}
	cmd << '-lm'

	sw := time.new_stopwatch()
	code, _, err_s := run_process_capture(cmd, os.environ(), '')
	elapsed := math.round(f64(sw.elapsed().milliseconds()) / 100.0) / 10.0
	is_ok := code == 0 && os.exists(out_bin)
	mut entry := BuildEntry{
		suite:           suite
		source:          source
		command:         shell_join(cmd)
		compile_seconds: elapsed
		status:          if is_ok { 'ok' } else { 'fail' }
	}
	if !is_ok {
		trimmed := err_s.trim_space()
		entry.error = if trimmed.len > 300 { trimmed[trimmed.len - 300..] } else { trimmed }
	}
	r.builds << entry
	return if is_ok { out_bin } else { none }
}

// run_cmd executes a binary or Python baseline and returns (stdout, failure_reason).
pub fn (r &Runner) run_cmd(command []string, cwd string) (string, string) {
	code, stdout_s, stderr_s := run_process_capture(command, r.child_env(), cwd)
	if code != 0 {
		err_lines := stderr_s.trim_space().split_into_lines()
		mut missing := ''
		for l in err_lines {
			if l.contains('No module named') || l.contains('ModuleNotFoundError') {
				missing = l
			}
		}
		mut reason := ''
		if missing != '' {
			reason = 'python dependency missing: ${missing}'
		} else if err_lines.len > 0 {
			reason = err_lines[err_lines.len - 1]
		} else {
			reason = 'exit status ${code}'
		}
		if reason.len > 300 {
			reason = reason[..300]
		}
		return stdout_s, reason
	}
	return stdout_s, ''
}

fn baseline_python(r &Runner, script string, script_args []string) (string, string) {
	mut cmd := [r.python, os.join_path(r.bench_dir, script)]
	cmd << script_args
	return r.run_cmd(cmd, r.bench_dir)
}

fn collect_blas(mut r Runner) []map[string]json2.Any {
	bin := r.compile_v('blas', 'blas_bench.v', []) or {
		return [skipped_case('blas', 'all', 'vsl', 'benchmark failed to compile; see builds')]
	}
	text, failure := r.run_cmd([bin], '')
	if failure != '' {
		return [skipped_case('blas', 'all', 'vsl', failure)]
	}
	return parse_blas(text, 'vsl')
}

fn collect_numpy_suite(mut r Runner, suite string, source string, baseline_arg string, v_names map[string]string) []map[string]json2.Any {
	bin := r.compile_v(suite, source, []) or {
		return [skipped_case(suite, 'all', 'vsl', 'benchmark failed to compile; see builds')]
	}
	text, failure := r.run_cmd([bin], '')
	if failure != '' {
		return [skipped_case(suite, 'all', 'vsl', failure)]
	}
	v_rows, _ := parse_numpy_pipe(text, suite, v_names)
	mut records := v_rows.clone()
	base_text, base_failure := baseline_python(r, 'vs_numpy/numpy_baseline.py', [baseline_arg])
	if base_failure != '' {
		for vr in v_rows {
			records << skipped_case(suite, any_str(vr, 'case'), 'numpy', base_failure)
		}
	} else {
		_, ref_rows := parse_numpy_pipe(base_text, suite, v_names)
		records << ref_rows
	}
	return records
}

fn collect_lapack(mut r Runner) []map[string]json2.Any {
	suite := 'lapack'
	bin := r.compile_v(suite, 'vs_scipy/lapack_bench.v', []) or {
		return [skipped_case(suite, 'all', 'vsl', 'benchmark failed to compile; see builds')]
	}
	text, failure := r.run_cmd([bin], '')
	if failure != '' {
		return [skipped_case(suite, 'all', 'vsl', failure)]
	}
	mut v_rows := parse_lapack(text, suite, 'vsl')
	base_text, base_failure := baseline_python(r, 'vs_scipy/scipy_lapack_baseline.py', [])
	if base_failure != '' {
		for vr in v_rows {
			v_rows << skipped_case(suite, any_str(vr, 'case'), 'scipy', base_failure)
		}
		return v_rows
	}
	v_rows << parse_lapack(base_text, suite, 'scipy')
	return v_rows
}

fn collect_fft(mut r Runner) []map[string]json2.Any {
	bin := r.compile_v('fft', 'fft_bench.v', []) or {
		return [skipped_case('fft', 'all', 'vsl', 'benchmark failed to compile; see builds')]
	}
	text, failure := r.run_cmd([bin], '')
	if failure != '' {
		return [skipped_case('fft', 'all', 'vsl', failure)]
	}
	mut v_rows := parse_fft(text, 'VSL PocketFFT real f64', 'vsl')
	base_text, base_failure := baseline_python(r, 'fft_numpy_baseline.py', [])
	if base_failure != '' {
		for vr in v_rows {
			v_rows << skipped_case('fft', any_str(vr, 'case'), 'numpy', base_failure)
		}
		return v_rows
	}
	v_rows << parse_fft(base_text, 'NumPy real f64 rfft', 'numpy')
	return v_rows
}

fn collect_cuda(mut r Runner, gpu map[string]json2.Any) []map[string]json2.Any {
	if reason := cuda_gate(gpu) {
		return [skipped_case('cuda', 'all', 'vsl-cuda', reason)]
	}
	bin := r.compile_v('cuda', 'cuda_matrix_bench.v', ['-d', 'cuda']) or {
		return [
			skipped_case('cuda', 'all', 'vsl-cuda', 'CUDA benchmark failed to compile; see builds'),
		]
	}
	text, failure := r.run_cmd([bin], '')
	mut records := parse_records(text)
	if failure != '' && records.len == 0 {
		return [skipped_case('cuda', 'all', 'vsl-cuda', 'CUDA benchmark failed: ${failure}')]
	}
	py_args := if r.quick { ['--quick'] } else { []string{} }
	base_text, base_failure := baseline_python(r, 'vs_numpy/cuda_baseline.py', py_args)
	if base_failure != '' {
		mut extra := []map[string]json2.Any{}
		for rec in records {
			if any_str(rec, 'impl') == 'vsl-cuda' {
				extra << skipped_case('cuda', any_str(rec, 'case'), 'numpy', base_failure)
			}
		}
		records << extra
	} else {
		records << parse_records(base_text)
	}
	return records
}

fn collect_ml(mut r Runner) []map[string]json2.Any {
	suite := 'ml'
	bin := r.compile_v(suite, 'vs_sklearn/ml_bench.v', []) or {
		return [skipped_case(suite, 'all', 'vsl', 'benchmark failed to compile; see builds')]
	}
	mut records := []map[string]json2.Any{}
	for case_name in ['linreg', 'logreg', 'kmeans', 'pca'] {
		text, failure := r.run_cmd([bin, case_name], '')
		parsed := parse_records(text)
		if parsed.len > 0 {
			records << parsed
		} else {
			records << skipped_case(suite, case_name, 'vsl', if failure != '' {
				failure
			} else {
				'no output'
			})
		}
		base_text, base_failure := baseline_python(r, 'vs_sklearn/sklearn_baseline.py', [
			case_name,
		])
		base := parse_records(base_text)
		if base.len > 0 {
			records << base
		} else {
			records << skipped_case(suite, case_name, 'scikit-learn', if base_failure != '' {
				base_failure
			} else {
				'no output'
			})
		}
	}
	return records
}

fn collect_gsl_pair(mut r Runner, suite string, v_source string, c_source string, py_arg string, gsl map[string]json2.Any) []map[string]json2.Any {
	bin := r.compile_v(suite, v_source, []) or {
		return [skipped_case(suite, 'all', 'vsl', 'benchmark failed to compile; see builds')]
	}
	text, failure := r.run_cmd([bin], '')
	mut records := parse_records(text)
	if failure != '' && records.len == 0 {
		return [skipped_case(suite, 'all', 'vsl', failure)]
	}
	base_text, base_failure := baseline_python(r, 'vs_gsl/scipy_baseline.py', [py_arg])
	base := parse_records(base_text)
	if base.len > 0 {
		records << base
	} else {
		mut skips := []map[string]json2.Any{}
		for rec in records {
			if any_str(rec, 'impl') == 'vsl' {
				skips << skipped_case(suite, any_str(rec, 'case'), 'scipy', if base_failure != '' {
					base_failure
				} else {
					'no output'
				})
			}
		}
		records << skips
	}

	if !any_bool(gsl, 'available') {
		mut skips := []map[string]json2.Any{}
		for rec in records {
			if any_str(rec, 'impl') == 'vsl' {
				skips << skipped_case(suite, any_str(rec, 'case'), 'gsl', any_str(gsl, 'reason'))
			}
		}
		records << skips
		return records
	}
	gsl_bin := r.compile_c(suite, c_source, gsl) or {
		mut skips := []map[string]json2.Any{}
		for rec in records {
			if any_str(rec, 'impl') == 'vsl' {
				skips << skipped_case(suite, any_str(rec, 'case'), 'gsl', '${c_source} failed to compile; see builds')
			}
		}
		records << skips
		return records
	}
	gsl_text, gsl_failure := r.run_cmd([gsl_bin], '')
	gsl_records := parse_records(gsl_text)
	if gsl_records.len > 0 {
		records << gsl_records
	} else {
		records << skipped_case(suite, 'all', 'gsl', if gsl_failure != '' {
			gsl_failure
		} else {
			'no output'
		})
	}
	return records
}

// run_suite executes one named benchmark suite and returns its raw VSLBENCH records.
pub fn run_suite(mut r Runner, suite_name string, gpu map[string]json2.Any, gsl map[string]json2.Any) []map[string]json2.Any {
	match suite_name {
		'blas' {
			return collect_blas(mut r)
		}
		'matmul' {
			return collect_numpy_suite(mut r, 'matmul', 'vs_numpy/matmul_bench.v', 'matmul', {
				'gemm': 'gemm'
			})
		}
		'gemv' {
			return collect_numpy_suite(mut r, 'gemv', 'vs_numpy/gemv_bench.v', 'gemv', {
				'gemv': 'gemv'
			})
		}
		'conv2d' {
			return collect_numpy_suite(mut r, 'conv2d', 'vs_numpy/conv2d_bench.v', 'conv2d', {
				'conv2d': 'conv2d'
			})
		}
		'lapack' {
			return collect_lapack(mut r)
		}
		'fft' {
			return collect_fft(mut r)
		}
		'cuda' {
			return collect_cuda(mut r, gpu)
		}
		'ml' {
			return collect_ml(mut r)
		}
		'special' {
			return collect_gsl_pair(mut r, 'special', 'vs_gsl/special_bench.v', 'vs_gsl/gsl_special_bench.c',
				'special', gsl)
		}
		'ode' {
			return collect_gsl_pair(mut r, 'ode', 'vs_gsl/ode_bench.v', 'vs_gsl/gsl_ode_bench.c',
				'ode', gsl)
		}
		else {
			return []
		}
	}
}

// collect_versions populates environment version fields from emitted records.
pub fn collect_versions(mut env map[string]json2.Any, records []map[string]json2.Any) {
	pairs := [
		['numpy_version', 'numpy_version'],
		['scipy_version', 'scipy_version'],
		['scikit_learn_version', 'sklearn_version'],
	]
	for rec in records {
		for p in pairs {
			val := any_str(rec, p[0])
			cur := env[p[1]] or { json2.null }
			if val != '' && cur is json2.Null {
				env[p[1]] = json2.Any(val)
			}
		}
	}
}

// merge_files combines multiple matrix JSON files into one merged matrix payload.
pub fn merge_files(paths []string) !map[string]json2.Any {
	mut merged := map[string]json2.Any{}
	mut envs := map[string]json2.Any{}
	mut benches := []json2.Any{}
	mut initialized := false

	for path in paths {
		raw := os.read_file(path)!
		decoded := json2.decode[json2.Any](raw)!
		payload := decoded.as_map()
		lib := any_str(payload, 'library')
		library := if lib != '' { lib } else { 'unknown' }
		if !initialized {
			merged['schema_version'] = json2.Any(schema_version)
			merged['library'] = json2.Any('merged')
			merged['generated_at'] = payload['generated_at'] or { json2.null }
			initialized = true
		}
		envs[library] = payload['environment'] or { json2.null }
		bench_arr := (payload['benchmarks'] or { json2.Any([]json2.Any{}) }).as_array()
		for b_any in bench_arr {
			mut bm := b_any.as_map().clone()
			if 'library' !in bm {
				bm['library'] = json2.Any(library)
			}
			benches << json2.Any(bm)
		}
	}
	if !initialized {
		return map[string]json2.Any{}
	}
	merged['environments'] = json2.Any(envs)
	merged['benchmarks'] = json2.Any(benches)
	return merged
}

// builds_to_any converts BuildEntry structs into JSON maps.
pub fn builds_to_any(builds []BuildEntry) []json2.Any {
	mut out := []json2.Any{cap: builds.len}
	for b in builds {
		mut m := map[string]json2.Any{}
		m['suite'] = json2.Any(b.suite)
		m['source'] = json2.Any(b.source)
		m['command'] = json2.Any(b.command)
		m['compile_seconds'] = json2.Any(b.compile_seconds)
		m['status'] = json2.Any(b.status)
		if b.error != '' {
			m['error'] = json2.Any(b.error)
		}
		out << json2.Any(m)
	}
	return out
}
