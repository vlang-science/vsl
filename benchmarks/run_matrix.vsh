#!/usr/bin/env -S v run

// VSL benchmark matrix aggregator (vlang-science/vsl#528, #529).

import matrix
import os
import time
import x.json2

fn print_usage() {
	println('usage: run_matrix.vsh [--suite SUITE] [--list] [--quick] [--json-out PATH] [--md-out PATH] [--v-cmd CMD] [--v-src-root DIR] [--build-dir DIR] [--python PY] [--threads N] [--march-native] [--merge JSON...] [--no-fail-on-mismatch]')
}

fn main() {
	bench_dir := os.abs_path(os.dir(@FILE))
	default_suites := matrix.default_suites()

	mut selected_suites := []string{}
	mut list_only := false
	mut quick := false
	mut json_out := ''
	mut md_out := ''
	mut v_cmd_str := os.getenv_opt('VSL_BENCH_V') or { 'v' }
	mut v_src_root := os.getenv_opt('VSL_BENCH_V_SRC') or { bench_dir }
	mut build_dir := ''
	mut python := os.find_abs_path_of_executable('python3') or { 'python3' }
	mut threads := 1
	mut march_native := false
	mut merge_paths := []string{}
	mut no_fail_on_mismatch := false

	args := os.args[1..]
	mut i := 0
	for i < args.len {
		arg := args[i]
		match arg {
			'-h', '--help' {
				print_usage()
				return
			}
			'--list' {
				list_only = true
				i++
			}
			'--quick' {
				quick = true
				i++
			}
			'--march-native' {
				march_native = true
				i++
			}
			'--no-fail-on-mismatch' {
				no_fail_on_mismatch = true
				i++
			}
			'--suite' {
				if i + 1 >= args.len {
					eprintln('error: --suite requires an argument')
					exit(2)
				}
				val := args[i + 1]
				if val != 'all' && val !in default_suites {
					eprintln('error: invalid --suite choice: ${val}')
					exit(2)
				}
				selected_suites << val
				i += 2
			}
			'--json-out' {
				if i + 1 >= args.len {
					eprintln('error: --json-out requires an argument')
					exit(2)
				}
				json_out = args[i + 1]
				i += 2
			}
			'--md-out' {
				if i + 1 >= args.len {
					eprintln('error: --md-out requires an argument')
					exit(2)
				}
				md_out = args[i + 1]
				i += 2
			}
			'--v-cmd' {
				if i + 1 >= args.len {
					eprintln('error: --v-cmd requires an argument')
					exit(2)
				}
				v_cmd_str = args[i + 1]
				i += 2
			}
			'--v-src-root' {
				if i + 1 >= args.len {
					eprintln('error: --v-src-root requires an argument')
					exit(2)
				}
				v_src_root = args[i + 1]
				i += 2
			}
			'--build-dir' {
				if i + 1 >= args.len {
					eprintln('error: --build-dir requires an argument')
					exit(2)
				}
				build_dir = args[i + 1]
				i += 2
			}
			'--python' {
				if i + 1 >= args.len {
					eprintln('error: --python requires an argument')
					exit(2)
				}
				python = args[i + 1]
				i += 2
			}
			'--threads' {
				if i + 1 >= args.len {
					eprintln('error: --threads requires an argument')
					exit(2)
				}
				threads = args[i + 1].int()
				i += 2
			}
			'--merge' {
				i++
				for i < args.len && !args[i].starts_with('-') {
					merge_paths << args[i]
					i++
				}
				if merge_paths.len == 0 {
					eprintln('error: --merge requires at least one JSON file')
					exit(2)
				}
			}
			else {
				eprintln('error: unrecognized argument: ${arg}')
				exit(2)
			}
		}
	}

	if list_only {
		for s in matrix.all_suites() {
			println('${s.name:-8} ${s.title}: ${s.description}')
		}
		return
	}

	if merge_paths.len > 0 {
		if json_out == '' {
			eprintln('error: --merge requires --json-out')
			exit(2)
		}
		merged := matrix.merge_files(merge_paths) or {
			eprintln('merge failed: ${err}')
			exit(1)
		}
		encoded := json2.encode(matrix.sanitize_json(json2.Any(merged)), prettify: true) + '\n'
		os.write_file(json_out, encoded) or {
			eprintln('failed to write ${json_out}: ${err}')
			exit(1)
		}
		return
	}

	selected := if selected_suites.len == 0 || 'all' in selected_suites {
		default_suites
	} else {
		selected_suites
	}

	v_cmd := v_cmd_str.fields()
	temp_build := build_dir == ''
	actual_build_dir := if build_dir != '' {
		build_dir
	} else {
		os.join_path(os.temp_dir(), 'vsl-bench-${os.getpid()}-${time.now().unix_nano()}')
	}
	os.mkdir_all(actual_build_dir) or {
		eprintln('failed to create build dir ${actual_build_dir}: ${err}')
		exit(1)
	}
	defer {
		if temp_build {
			os.rmdir_all(actual_build_dir) or {}
		}
	}

	mut env := matrix.environment_metadata(v_cmd, python, threads, march_native, quick)
	gpu := (env['gpu'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	gsl := (env['gsl'] or { json2.Any(map[string]json2.Any{}) }).as_map()

	mut runner := matrix.Runner{
		v_cmd:        v_cmd
		v_src_root:   v_src_root
		bench_dir:    bench_dir
		build_dir:    actual_build_dir
		python:       python
		threads:      threads
		march_native: march_native
		quick:        quick
	}

	mut benchmarks := []json2.Any{}
	mut all_records := []map[string]json2.Any{}
	mut exit_code := 0

	for name in selected {
		spec := matrix.suite_by_name(name) or { continue }
		eprintln('== ${name}: ${spec.title}')
		records := matrix.run_suite(mut runner, name, gpu, gsl)
		all_records << records
		agg := matrix.aggregate(records, {
			name: spec.primary
		})
		mut results := (agg[name] or { []map[string]json2.Any{} }).clone()
		for idx_i := 0; idx_i < results.len; idx_i++ {
			for idx_j := idx_i + 1; idx_j < results.len; idx_j++ {
				ca := (results[idx_i]['case'] or { json2.null }).str()
				cb := (results[idx_j]['case'] or { json2.null }).str()
				if cb < ca {
					tmp := results[idx_i]
					results[idx_i] = results[idx_j]
					results[idx_j] = tmp
				}
			}
		}
		mut results_any := []json2.Any{cap: results.len}
		for r in results {
			if (r['status'] or { json2.null }).str() == 'fail' {
				exit_code = matrix.correctness_fail_exit
			}
			results_any << json2.Any(r)
		}
		mut baselines_any := []json2.Any{cap: spec.baselines.len}
		for b in spec.baselines {
			baselines_any << json2.Any(b)
		}
		mut bench_entry := map[string]json2.Any{}
		bench_entry['benchmark'] = json2.Any(name)
		bench_entry['title'] = json2.Any(spec.title)
		bench_entry['description'] = json2.Any(spec.description)
		bench_entry['unit'] = json2.Any('ms')
		bench_entry['baseline'] = json2.Any(baselines_any)
		bench_entry['results'] = json2.Any(results_any)
		benchmarks << json2.Any(bench_entry)
	}

	matrix.collect_versions(mut env, all_records)
	mut payload := map[string]json2.Any{}
	payload['schema_version'] = json2.Any(matrix.schema_version)
	payload['library'] = json2.Any('vsl')
	payload['generated_at'] = json2.Any(time.utc().format_rfc3339())
	payload['environment'] = json2.Any(env)
	payload['builds'] = json2.Any(matrix.builds_to_any(runner.builds))
	payload['benchmarks'] = json2.Any(benchmarks)

	if json_out != '' {
		encoded := json2.encode(matrix.sanitize_json(json2.Any(payload)), prettify: true) + '\n'
		os.write_file(json_out, encoded) or {
			eprintln('failed to write ${json_out}: ${err}')
			exit(1)
		}
	}

	markdown := matrix.render_markdown(payload)
	if md_out != '' {
		os.write_file(md_out, markdown) or {
			eprintln('failed to write ${md_out}: ${err}')
			exit(1)
		}
	} else {
		println(markdown)
	}

	if no_fail_on_mismatch {
		exit(0)
	}
	exit(exit_code)
}
