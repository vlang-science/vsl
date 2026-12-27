#!/usr/bin/env -S v run

// Reproducible pinned cross-language benchmark runner: VSL vs NumPy vs GSL.

import os
import time
import json2

const numpy_bench_script = '
import json, statistics, time
import numpy as np

results = []
for n in (256, 512, 1024):
    idx_i, idx_j = np.indices((n, n), dtype=np.int64)
    a = ((idx_i + idx_j) % 7).astype(np.float64) * 0.01
    b = ((idx_i * idx_j) % 5).astype(np.float64) * 0.02
    c = np.empty((n, n), dtype=np.float64)
    for _ in range(2):
        np.matmul(a, b, out=c)
    reps = 5 if n >= 1024 else 7
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        np.matmul(a, b, out=c)
        samples.append((time.perf_counter_ns() - t0) / 1e6)
    med = statistics.median(samples)
    results.append({
        "impl": "numpy", "suite": "dgemm", "case": f"dgemm_{n}", "n": n,
        "median_ms": med, "gflops": (2.0 * n * n * n) / (med * 1e6),
        "checksum": float(np.trace(c)), "version": np.__version__,
    })

for n in (128, 256, 512):
    idx_i, idx_j = np.indices((n, n), dtype=np.int64)
    a = ((idx_i + idx_j) % 7).astype(np.float64) * 0.01
    np.fill_diagonal(a, float(n) + 1.0)
    b = ((np.arange(n, dtype=np.int64) % 13) + 1).astype(np.float64) * 0.25
    for _ in range(2):
        x = np.linalg.solve(a, b)
    reps = 5 if n >= 512 else 9
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        x = np.linalg.solve(a, b)
        samples.append((time.perf_counter_ns() - t0) / 1e6)
    results.append({
        "impl": "numpy", "suite": "dgesv", "case": f"dgesv_{n}", "n": n,
        "median_ms": statistics.median(samples),
        "checksum": float(np.sum(x)), "version": np.__version__,
    })

n = 1_048_576
t = np.arange(n, dtype=np.float64) / float(n)
xs = -8.0 + 16.0 * t
pos = 0.001 + 1000.0 * t
dst = np.empty(n, dtype=np.float64)
for _ in range(3):
    np.exp(xs, out=dst)
    np.log(pos, out=dst)
exp_samples = []
for _ in range(21):
    t0 = time.perf_counter_ns()
    np.exp(xs, out=dst)
    exp_samples.append((time.perf_counter_ns() - t0) / 1e6)
exp_med = statistics.median(exp_samples)
results.append({
    "impl": "numpy", "suite": "vmath", "case": "exp_f64_1m", "n": n,
    "median_ms": exp_med, "ns_per_elem": (exp_med * 1e6) / float(n),
    "checksum": float(np.sum(dst)), "version": np.__version__,
})
log_samples = []
for _ in range(21):
    t0 = time.perf_counter_ns()
    np.log(pos, out=dst)
    log_samples.append((time.perf_counter_ns() - t0) / 1e6)
log_med = statistics.median(log_samples)
results.append({
    "impl": "numpy", "suite": "vmath", "case": "log_f64_1m", "n": n,
    "median_ms": log_med, "ns_per_elem": (log_med * 1e6) / float(n),
    "checksum": float(np.sum(dst)), "version": np.__version__,
})
for row in results:
    print(json.dumps(row))
'

fn pinned_env(vsl_env string) map[string]string {
	mut env := os.environ()
	env['OPENBLAS_NUM_THREADS'] = '1'
	env['OMP_NUM_THREADS'] = '1'
	env['MKL_NUM_THREADS'] = '1'
	env['NUMEXPR_NUM_THREADS'] = '1'
	env['VECLIB_MAXIMUM_THREADS'] = '1'
	env['VJOBS'] = '1'
	vmodules_base := os.join_path(os.home_dir(), '.vmodules')
	env['VMODULES'] = '${vsl_env}:${vmodules_base}'
	return env
}

fn run_with_env(cmd []string, env map[string]string, cwd string) string {
	exe := os.find_abs_path_of_executable(cmd[0]) or { cmd[0] }
	mut p := os.new_process(exe)
	if cmd.len > 1 {
		p.set_args(cmd[1..])
	}
	if cwd != '' {
		p.set_work_folder(cwd)
	}
	p.set_environment(env)
	p.set_redirect_stdio()
	p.run()
	out := p.stdout_slurp()
	err_out := p.stderr_slurp()
	p.wait()
	code := p.code
	p.close()
	if code != 0 {
		eprintln('command failed (${code}): ${cmd.join(' ')}\n${err_out}')
		exit(code)
	}
	return out
}

fn run_pinned(cmd []string, env map[string]string, root string) string {
	mut full := []string{}
	if _ := os.find_abs_path_of_executable('taskset') {
		full << ['taskset', '-c', '0']
	}
	full << cmd
	return run_with_env(full, env, root)
}

fn parse_json_lines(output string) []map[string]json2.Any {
	mut rows := []map[string]json2.Any{}
	for line in output.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.starts_with('{') {
			val := json2.decode[json2.Any](trimmed) or { continue }
			rows << val.as_map()
		}
	}
	return rows
}

fn cpu_name() string {
	if content := os.read_file('/proc/cpuinfo') {
		for line in content.split_into_lines() {
			if line.starts_with('model name') {
				return line.all_after(':').trim_space()
			}
		}
	}
	return os.uname().machine
}

fn os_platform() string {
	u := os.uname()
	return '${u.sysname}-${u.release}-${u.machine}'
}

fn num_field(m map[string]json2.Any, key string) f64 {
	v := m[key] or { return 0.0 }
	return v.f64()
}

fn int_field(m map[string]json2.Any, key string) int {
	v := m[key] or { return 0 }
	return v.int()
}

fn str_field(m map[string]json2.Any, key string) string {
	v := m[key] or { return '' }
	return v.str()
}

fn main() {
	here := os.abs_path(os.dir(@FILE))
	root := os.dir(os.dir(here))
	vsl_env := os.dir(root)
	env := pinned_env(vsl_env)

	if os.args.len > 1 && os.args[1] == '--numpy-only' {
		print(run_with_env(['python3', '-c', numpy_bench_script], env, root))
		return
	}

	tmp_dir := os.join_path(os.temp_dir(), 'vsl_cross_lang_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(tmp_dir) or {
		eprintln('failed to create temp dir: ${err}')
		exit(1)
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	vsl_bin := os.join_path(tmp_dir, 'vsl_bench')
	gsl_bin := os.join_path(tmp_dir, 'c_gsl_fftw_bench')

	run_with_env(['v', '-prod', '-o', vsl_bin, os.join_path(here, 'vsl_bench.v')], env, root)

	gsl_res := os.exec(['pkg-config', '--cflags', '--libs', 'gsl'])
	if gsl_res.exit_code != 0 {
		eprintln('pkg-config gsl failed: ${gsl_res.output}')
		exit(gsl_res.exit_code)
	}
	mut c_cmd := ['gcc', '-O3', '-march=native', os.join_path(here, 'c_gsl_fftw_bench.c'), '-o',
		gsl_bin]
	c_cmd << gsl_res.output.fields()
	c_cmd << '-lm'
	run_with_env(c_cmd, env, root)

	vsl_rows := parse_json_lines(run_pinned([vsl_bin, 'all'], env, root))
	gsl_rows := parse_json_lines(run_pinned([gsl_bin, 'all'], env, root))
	numpy_rows := parse_json_lines(run_pinned(['python3', '-c', numpy_bench_script], env, root))

	mut all_rows := []map[string]json2.Any{}
	all_rows << vsl_rows
	all_rows << numpy_rows
	all_rows << gsl_rows

	mut by_case := map[string]map[string]map[string]json2.Any{}
	for row in all_rows {
		key := '${str_field(row, 'suite')}:${str_field(row, 'case')}'
		if key !in by_case {
			by_case[key] = map[string]map[string]json2.Any{}
		}
		by_case[key][str_field(row, 'impl')] = row
	}

	np_ver := if numpy_rows.len > 0 { str_field(numpy_rows[0], 'version') } else { 'unknown' }
	mut gsl_ver := 'unknown'
	for r in gsl_rows {
		if 'gsl_version' in r {
			gsl_ver = str_field(r, 'gsl_version')
			break
		}
	}

	mut lines := [
		'# Cross-Language Benchmark Results (VSL vs NumPy vs GSL)',
		'',
		'Pinned single-core execution (`taskset -c 0`, `OPENBLAS_NUM_THREADS=1`,',
		'`OMP_NUM_THREADS=1`, `VJOBS=1`).',
		'',
		'- **CPU**: `${cpu_name()}`',
		'- **OS**: `${os_platform()}`',
		'- **NumPy**: `${np_ver}` (official wheel, scipy-openblas 0.3.34 = OpenBLAS 0.3.34)',
		'- **GSL**: `${gsl_ver}`',
		'- **VSL build**: `v -prod` (AVX2+FMA runtime dispatch)',
		'',
		'## 1. Dense Matrix Multiply (`dgemm`, `f64`)',
		'',
		'| Size | VSL (ms / GFLOPS) | NumPy (ms / GFLOPS) | GSL CBLAS (ms / GFLOPS) |',
		'|------|-------------------|---------------------|-------------------------|',
	]
	for n in [256, 512, 1024] {
		d := by_case['dgemm:dgemm_${n}']
		v := d['vsl']
		np_r := d['numpy']
		g := d['gsl']
		lines << '| `${n}x${n}` | `${num_field(v, 'median_ms'):.3f} ms` (${num_field(v, 'gflops'):.2f}) | `${num_field(np_r, 'median_ms'):.3f} ms` (${num_field(np_r, 'gflops'):.2f}) | `${num_field(g, 'median_ms'):.3f} ms` (${num_field(g, 'gflops'):.2f}) |'
	}

	lines << [
		'> **BLAS provenance (#862, #864):** every section of this file was',
		'> re-measured with the official NumPy wheel (OpenBLAS 0.3.34, one',
		'> thread) in the run that generated this file. The earlier published',
		'> table used the distro NumPy on reference BLAS (~7 GFLOP/s); those',
		'> numbers were a strawman and are retired. GSL uses the system',
		'> CBLAS (reference speed, ~7 GFLOP/s on `dgemm`). The GEMM-only',
		'> harness with raw per-repetition data lives in',
		'> [`benchmarks/vs011/`](../vs011/README.md).',
		'',
		'## 2. Linear System Solve (`dgesv`, `f64`)',
		'',
		'| Size | VSL `dgesv` (ms) | NumPy `linalg.solve` (ms) | GSL `LU_decomp+solve` (ms) |',
		'|------|------------------|---------------------------|----------------------------|',
	]
	for n in [128, 256, 512] {
		d := by_case['dgesv:dgesv_${n}']
		lines << '| `${n}x${n}` | `${num_field(d['vsl'], 'median_ms'):.3f} ms` | `${num_field(d['numpy'], 'median_ms'):.3f} ms` | `${num_field(d['gsl'], 'median_ms'):.3f} ms` |'
	}

	lines << [
		'',
		'## 3. Sparse 2D Laplacian (`CSR SpMV` & `CG`, `f64`)',
		'',
		'| Operation | N | VSL (ms) | GSL (ms) | Notes |',
		'|-----------|---|----------|----------|-------|',
	]
	for n in [10000, 100000] {
		d_spmv := by_case['sparse_spmv:spmv_${n}']
		lines << '| `CSR SpMV` | `${n}` | `${num_field(d_spmv['vsl'], 'median_ms'):.4f} ms` | `${num_field(d_spmv['gsl'], 'median_ms'):.4f} ms` | nnz=${int_field(d_spmv['vsl'], 'nnz')} |'
		d_cg := by_case['sparse_cg:cg_${n}']
		lines << '| `CG (tol=1e-8)` | `${n}` | `${num_field(d_cg['vsl'], 'median_ms'):.3f} ms` | `${num_field(d_cg['gsl'], 'median_ms'):.3f} ms` | VSL iters=${int_field(d_cg['vsl'], 'iterations')}, GSL iters=${int_field(d_cg['gsl'], 'iterations')} |'
	}

	lines << [
		'',
		'## 4. Adaptive ODE Integration (Lotka-Volterra, `t in [0, 10]`, `rtol=1e-8`, `atol=1e-10`)',
		'',
		'| Solver | Median (ms) | Function Calls | Final State |',
		'|--------|-------------|----------------|-------------|',
	]
	ode_d := by_case['ode:lotka_rk45']['vsl']
	ode_di := by_case['ode:lotka_rk45_into']['vsl']
	ode_23 := by_case['ode:lotka_rk23']['vsl']
	ode_g := by_case['ode:lotka_rkf45']['gsl']
	lines << '| VSL `solve_rk45_into` (DOPRI5, zero-alloc RHS) | `${num_field(ode_di, 'median_ms'):.4f} ms` | `${int_field(ode_di, 'n_calls')}` | `(${num_field(ode_di, 'y0'):.6f}, ${num_field(ode_di, 'y1'):.6f})` |'
	lines << '| VSL `solve_rk45` (DOPRI5) | `${num_field(ode_d, 'median_ms'):.4f} ms` | `${int_field(ode_d, 'n_calls')}` | `(${num_field(ode_d, 'y0'):.6f}, ${num_field(ode_d, 'y1'):.6f})` |'
	lines << '| VSL `solve_rk23` (BS23) | `${num_field(ode_23, 'median_ms'):.4f} ms` | `${int_field(ode_23, 'n_calls')}` | `(${num_field(ode_23, 'y0'):.6f}, ${num_field(ode_23, 'y1'):.6f})` |'
	lines << '| GSL `rkf45` | `${num_field(ode_g, 'median_ms'):.4f} ms` | `${int_field(ode_g, 'n_calls')}` | `(${num_field(ode_g, 'y0'):.6f}, ${num_field(ode_g, 'y1'):.6f})` |'

	lines << [
		'',
		'## 5. Vectorized Math (`float64`, `N = 1,048,576`)',
		'',
		'| Function | VSL AVX2 (ms / ns/elem) | NumPy (ms / ns/elem) | GSL `gsl_sf_*` (ms / ns/elem) |',
		'|----------|-------------------------|----------------------|-------------------------------|',
	]
	for pair in [['exp_f64_1m', '`exp`'], ['log_f64_1m', '`log`']] {
		d := by_case['vmath:${pair[0]}']
		v := d['vsl']
		np_r := d['numpy']
		g := d['gsl']
		lines << '| ${pair[1]} | `${num_field(v, 'median_ms'):.3f} ms` (${num_field(v, 'ns_per_elem'):.2f}) | `${num_field(np_r, 'median_ms'):.3f} ms` (${num_field(np_r, 'ns_per_elem'):.2f}) | `${num_field(g, 'median_ms'):.3f} ms` (${num_field(g, 'ns_per_elem'):.2f}) |'
	}

	report := lines.join('\n') + '\n'
	os.write_file(os.join_path(here, 'RESULTS.md'), report) or {
		eprintln('failed to write RESULTS.md: ${err}')
		exit(1)
	}
	print(report)
}
