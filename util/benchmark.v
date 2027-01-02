module util

import benchmark

// Benchmark utilities for VSL

// Config configures generic benchmark runs.
@[deprecated: 'use vlib/benchmark or x.benchmark for generic benchmarking; vsl.util focuses on scientific FLOPS helpers']
@[deprecated_after: '2028-01-01']
pub struct Config {
pub:
	sizes       []int
	iterations  int = 10
	warmup_runs int = 3
}

// format_time formats a duration in nanoseconds using human-readable units.
pub fn format_time(ns f64) string {
	if ns < 1000 {
		return '${ns:.2f} ns'
	} else if ns < 1000000 {
		return '${ns / 1000:.2f} μs'
	} else if ns < 1000000000 {
		return '${ns / 1000000:.2f} ms'
	} else {
		return '${ns / 1000000000:.2f} s'
	}
}

// calculate_gflops_gemm calculates GFLOPS for dense matrix multiplication (`2 * m * n * k`).
pub fn calculate_gflops_gemm(m int, n int, k int, time_ns f64) f64 {
	ops := f64(2 * m * n * k) // 2*m*n*k floating point operations
	time_s := time_ns / 1e9
	return ops / time_s / 1e9
}

// calculate_gflops_gemv calculates GFLOPS for matrix-vector multiplication (`2 * m * n`).
pub fn calculate_gflops_gemv(m int, n int, time_ns f64) f64 {
	ops := f64(2 * m * n) // 2*m*n floating point operations
	time_s := time_ns / 1e9
	return ops / time_s / 1e9
}

// run_benchmark executes `f` with warmup and timed iterations, returning mean duration in nanoseconds.
@[deprecated: 'use vlib/benchmark or x.benchmark.setup() for generic benchmarking']
@[deprecated_after: '2028-01-01']
pub fn run_benchmark(config Config, f fn ()) f64 {
	mut b := benchmark.new_benchmark()

	// Warmup runs
	for _ in 0 .. config.warmup_runs {
		f()
	}

	// Actual benchmark
	b.step()
	for _ in 0 .. config.iterations {
		b.step()
		f()
		b.stop()
	}

	return f64(b.total_duration()) / f64(config.iterations)
}

// print_header prints a formatted benchmark section banner.
pub fn print_header(title string) {
	println('\n${'='.repeat(80)}')
	println('  ${title}')
	println('${'='.repeat(80)}')
}

// print_result prints one formatted benchmark result row.
pub fn print_result(operation string, size string, time_ns f64, extra string) {
	time_str := format_time(time_ns)
	println('${operation:-30} | ${size:-15} | ${time_str:-15} | ${extra}')
}

// print_table_header prints the column header for benchmark tables.
pub fn print_table_header() {
	println('${'Operation':-30} | ${'Size':-15} | ${'Time':-15} | ${'Extra Info':-20}')
	println('${'-'.repeat(30)}-+-${'-'.repeat(15)}-+-${'-'.repeat(15)}-+-${'-'.repeat(20)}')
}
