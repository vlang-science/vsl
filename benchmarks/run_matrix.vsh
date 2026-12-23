#!/usr/bin/env -S v run

// VSL benchmark matrix aggregator (vlang-science/vsl#528, #529).

import flag
import matrix
import os
import time
import x.json2

fn main() {
	bench_dir := os.abs_path(os.dir(@FILE))
	default_suites := matrix.default_suites()
	default_python := os.find_abs_path_of_executable('python3') or { 'python3' }

	mut fp := flag.new_flag_parser(os.args)
	fp.application('run_matrix.vsh')
	fp.description('VSL benchmark matrix aggregator (vlang-science/vsl#528, #529).')
	fp.skip_executable()

	selected_suites := fp.string_multi('suite', 0, 'suite to run (repeatable; default all)')
	list_only := fp.bool('list', 0, false, 'list suites and exit')
	quick := fp.bool('quick', 0, false, 'smaller CUDA sizes (sets VSL_BENCH_QUICK=1)')
	json_out := fp.string('json-out', 0, '', 'write the JSON matrix here')
	md_out := fp.string('md-out', 0, '', 'write the Markdown table here')
	v_cmd_str := fp.string('v-cmd', 0, os.getenv_opt('VSL_BENCH_V') or { 'v' }, 'command prefix that runs V')
	v_src_root := fp.string('v-src-root', 0, os.getenv_opt('VSL_BENCH_V_SRC') or { bench_dir },
		'directory V uses to find benchmark sources')
	build_dir := fp.string('build-dir', 0, '', 'directory for compiled binaries (default: temporary)')
	python := fp.string('python', 0, default_python, 'Python used for baselines')
	threads := fp.int('threads', 0, 1, 'thread count pinned for reference libraries')
	march_native := fp.bool('march-native', 0, false, 'add -cflags -march=native (local runs only)')
	merge_mode := fp.bool('merge', 0, false, 'merge matrices (e.g. VSL and VTL) into --json-out and exit')
	no_fail_on_mismatch := fp.bool('no-fail-on-mismatch', 0, false, 'exit 0 even when outputs disagree')
	help := fp.bool('help', `h`, false, 'display this help and exit')

	if help {
		println(fp.usage())
		return
	}
	free_args := fp.finalize() or {
		eprintln('error: ${err}')
		exit(2)
	}

	if list_only {
		for s in matrix.all_suites() {
			println('${s.name:-8} ${s.title}: ${s.description}')
		}
		return
	}

	if merge_mode {
		if json_out == '' || free_args.len == 0 {
			eprintln('error: --merge requires --json-out and at least one JSON file')
			exit(2)
		}
		merged := matrix.merge_files(free_args) or {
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
	if free_args.len > 0 {
		eprintln('error: unexpected positional arguments: ${free_args.join(' ')}')
		exit(2)
	}
	for s in selected_suites {
		if s != 'all' && s !in default_suites {
			eprintln('error: invalid --suite choice: ${s}')
			exit(2)
		}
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
		results.sort_with_compare(fn (a &map[string]json2.Any, b &map[string]json2.Any) int {
			ca := unsafe { ((*a)['case'] or { json2.null }).str() }
			cb := unsafe { ((*b)['case'] or { json2.null }).str() }
			if ca < cb {
				return -1
			}
			if ca > cb {
				return 1
			}
			return 0
		})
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
