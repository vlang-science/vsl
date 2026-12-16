# Migrating from GSL to VSL

The GNU Scientific Library (GSL) is a C library, so migration is as much about
C idioms (`gsl_*_alloc`, structs passed by pointer) as about algorithms. VSL
provides V-native equivalents for part of GSL's surface; this guide maps the
common ones and names the gaps.

Reference: GSL 2.8. VSL: `v0.2.0` on `main`.

## Concept map

| GSL | VSL |
| --- | --- |
| `gsl_root_fsolver` (bisection, brent) | `roots.Bisection`, `roots.Brent` |
| `gsl_root_fdfsolver` (newton) | `roots.newton`, `roots.newton_bisection` |
| `gsl_sf_*` special functions | `fun.bessel_j0`, `fun.erf`, `fun.gamma`, ... |
| `gsl_stats_*` | `stats.summarize`, `stats.quantile`, `stats.percentile` |
| `gsl_histogram` | `dist.Histogram`, `dist.WeightedHistogram` |
| `gsl_fft_*` | `fft.create_complex_plan_f64`, `fft.forward_complex_f64` |
| `gsl_linalg`, `gsl_blas` | `la`, `blas`, `lapack` |
| `gsl_interp_*` | `poly`, `fun.DataInterp` |
| `gsl_poly_*` | `poly` |
| `gsl_deriv` | `deriv` (coverage: [#564](https://github.com/vlang-science/vsl/issues/564)) |
| `gsl_integration` | `integrate.adaptive_gauss_kronrod`, `.trapezoidal`, `.simpson` |
| `gsl_odeiv2` | `ode.solve_rk45`, `.solve_rk23`, `.solve_implicit_euler` |
| `gsl_min` | `roots` (see the multivariate minimization tutorial) |
| `gsl_randist` | `dist.poisson_pmf`, `.cauchy_pdf`, ... (coverage: [#572](https://github.com/vlang-science/vsl/issues/572)) |
| `gsl_rng` | `dist` generators and vlib `rand` |
| `gsl_filter_*` | `signal.lfilter`, `.filtfilt`, `.convolve` |
| `gsl_wavelet` | `signal.haar_forward`, `.daubechies2_forward` (coverage: [#560](https://github.com/vlang-science/vsl/issues/560)) |
| `gsl_permutation`, sorting | V's built-in `sort` and `arrays` |

## Root finding

GSL creates an `fsolver` with an allocated function pointer and iterates until
`gsl_root_test_interval` converges. VSL's `Brent` is a struct with a V function
value:

```v
import math
import vsl.func
import vsl.roots

fn f_cos(x f64, params []f64) f64 {
	return math.cos(x)
}

fn main() {
	f := func.Fn.new(f: f_cos)
	mut solver := roots.Brent.new(f)
	it := solver.solve()!
	println('root=${it.x:.6f} f=${it.fx:.2e}')
}
```

Bracketing and iteration limits live in `roots.BrentParams` (pass them with
`roots.Brent.new_with_params`). The result is a `BrentIteration` with `x`, `fx`,
the bracket and a status, replacing GSL's out-parameters.

## Statistics and histograms

```v
import vsl.dist
import vsl.stats

fn main() {
	values := [1.0, 2.0, 3.0, 4.0, 100.0]
	summary := stats.summarize(values, 0)!
	println('mean=${summary.mean:.3f} std=${summary.stddev:.3f}')
	println('median=${stats.quantile(values, 0.5)!:.3f}')
	println('p90=${stats.percentile(values, 90.0)!:.3f}')

	edges := dist.histogram_bin_edges(values, .auto)!
	mut hist := dist.Histogram.new(edges)
	hist.count(values, true)!
	println(hist.density(values.len)!)
}
```

`stats.summarize` takes a `ddof` argument (0 = population, 1 = sample), and the
`*_with_policy` variants choose how NaN/Inf are handled.

## FFT

GSL's `gsl_fft_complex_radix2_forward` becomes a plan plus a call:

```v
import vsl.fft

fn main() {
	mut data := [f64(1.0), 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0] // interleaved re/im
	plan := fft.create_complex_plan_f64(data.len / 2)!
	fft.forward_complex_f64(plan, mut data)
	fft.destroy_plan(plan)
	println(data)
}
```

## Memory and error handling

GSL requires explicit allocation and deallocation (`*_alloc` / `*_free`), and
signals errors through integer return codes checked by the caller. VSL returns
`!` results instead, so `or { ... }` replaces return-code checks, and V's
ownership/GC removes the manual free step. `unsafe` C interop is only needed
when VSL itself wraps a C backend.

## What is missing

- Signal processing has a dedicated `signal/` module; the remaining SciPy/GSL
  filter and wavelet coverage is tracked in
  [#560](https://github.com/vlang-science/vsl/issues/560).
- Probability distributions cover a subset of GSL's `randist`
  ([#572](https://github.com/vlang-science/vsl/issues/572)).
- Numerical differentiation covers a limited set of functions
  ([#564](https://github.com/vlang-science/vsl/issues/564)).
- Multidimensional image processing (`ndimage`) has no GSL counterpart, but the
  SciPy side is tracked in
  [#585](https://github.com/vlang-science/vsl/issues/585).

## Next steps

- [SciPy and GSL parity tracker](../SCIPY_GSL_PARITY.md)
- [Root finding tutorial](../scientific-computing/03-root-finding.md)
- [FFT signal processing](../scientific-computing/01-fft-signal-processing.md)
- [sklearn migration guide](../machine-learning/09-sklearn-migration.md)
