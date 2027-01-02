# Changelog

All notable changes to `vlang-science/vsl` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2027-01-02

Paired patch release with `vlang-science/vtl` `v0.2.1`.

### Added
- `util/arena_scratch.c.v`: Adopted V stdlib `vlib/arena` via `util.ArenaWorkspace`
  and `util.with_arena_scratch` for bounded-memory scratch scopes (#939).
- `float/decimal`: Added exact round-trip stdlib interop (`Decimal.from_stdlib`
  and `to_stdlib_decimal`) with V's `math.decimal` (#939).
- CI: Added optional simulated H100 CUDA LayerNorm validation workflow (#905).

### Deprecated
- `easings`: Marked `vsl.easings` functions with `@[deprecated]` and
  `@[deprecated_after: '2028-01-01']` in favor of V stdlib `math.easing`,
  including a migration table in `easings/README.md` (#939).
- `util/benchmark.v`: Deprecated generic `util.Config` and `util.run_benchmark`
  in favor of `vlib/benchmark` / `x.benchmark`, retaining scientific FLOPS helpers
  (#939).

## [0.2.0] - 2027-01-01

Graduates the `0.2.0-beta.*` series (`v0.2.0-beta.1` through `v0.2.0-beta.10`) to the
first stable `v0.2.0` release, paired in lockstep with `vlang-science/vtl` `v0.2.0`.

### Highlights
- **Linear Algebra, BLAS/LAPACK & Fast Kernels**: Runtime-dispatched AVX2+FMA
  BLAS/math kernels, L2-blocked `dgemm`/`cm_dgemm`/`cm_dtrsm`, level-3 BLAS blocked
  `dgetrf` and `dpotrf`, `lapack64.dgesdd` divide-and-conquer SVD, unblocked LQ
  factorization, zero-copy strided `MatrixView`, CSR sparse arithmetic and multi-RHS
  sparse LU/iterative solvers, zero-alloc `ScratchArena` (`la/scratch.v`), and
  zero-alloc 4-wide unrolled pure-V kernels (`dot_fast`, `axpy_fast`, `nrm2_fast`,
  `add_inplace`, `mul_inplace`, `fma_inplace`, `matvec_fast`, `gemm_tiled`).
- **Statistics & Distributions**: Zero-alloc shift-centered, division-free 4-wide
  unrolled `summary_fast`, `mean_variance_std`, and `summary_fast_omit_nonfinite`
  with non-finite/overflow guards, plus origin-anchored mergeable streaming
  covariance and correlation.
- **GPU & Multi-Backend Compute**: Pooled CUDA residency/transfer telemetry,
  out-of-the-box Windows `-d cuda` builds, `cuda.checked_byte_size` overflow guards,
  clean `cuda/gpu` compilation, gated CUDA LayerNorm GPU checks, plus Vulkan and
  OpenCL/VCL compute backends.
- **ML & Preprocessing**: Gradient boosting classifier and regressor, `ColumnTransformer`,
  polynomial and Huber regression, agglomerative clustering, truncated SVD, and
  scikit-learn / GSL migration guides.
- **Signal Processing, FFT & Wavelets**: STFT/ISTFT spectrogram, Butterworth IIR
  filter design, Daubechies-2 wavelets, periodic spectral operations on all nonempty
  lengths, and local polynomial interpolation.
- **Special Functions, Calculus & Arbitrary Precision**: Neural-network activation and
  loss functions (`mse`, `mae`, `bce`, `huber`), real-order spherical Bessel functions,
  log-domain toolkit, Bose/Fermi occupation functions, configurable finite differences,
  complex-step derivatives, forward dual-number arithmetic, and arbitrary-precision
  decimal (`float`).
- **Tooling, Toolchain & Ecosystem Standards**: Upgraded to V `0.5.3` (`vlib/simd`,
  `sync.parallel_for`), migrated scripts to `.vsh`, added BLAS/LAPACK correctness
  oracle and reproducible benchmark matrix, parallel macOS CI (`pure-v` / `c-backend`),
  and organization governance docs (`MAINTAINERS.md`, `CITATION.cff`, `CODE_OF_CONDUCT.md`).

### Changed
- Graduated from `0.2.0-beta.10` to stable `0.2.0`, paired in lockstep with
  `vtl@v0.2.0`.

## [0.2.0-beta.10] - 2026-12-31

### Added
- `la/scratch.v`: Added zero-alloc `ScratchArena` and refactored
  `la/{bicgstab,blas,densesol,sparse_iterative,sparse_solvers}.v` and
  `diff/diff.v` to reuse scratch buffers in-place with tightened bounds guards,
  plus `benchmarks/scratch_la_bench.v` and `la/scratch_test.v` (#929).
- `la/fast_kernels.v`: Added zero-alloc 4-wide unrolled pure-V kernels
  `dot_fast`, `axpy_fast`, overflow/underflow-safe `nrm2_fast`, aliasing-safe
  `add_inplace`, `mul_inplace`, `fma_inplace`, `matvec_fast`, and cache-tiled
  i-k-j `gemm_tiled` with `beta` accumulation, plus unit tests in
  `la/fast_kernels_test.v` (#930).
- `stats/fast_summary.v`: Added zero-alloc shift-centered, division-free
  4-wide unrolled `summary_fast`, `mean_variance_std`, and
  `summary_fast_omit_nonfinite` with non-finite and overflow guards, plus unit
  tests in `stats/fast_summary_test.v` (#930).

### Changed
- Lockstep beta release paired with `vtl@v0.2.0-beta.10`.
- `ci`: Fixed `matrix.flags` (`--prod`) forwarding to `vsl/bin/test`, split
  macOS `pure-v` and `c-backend` jobs for parallel execution, and batched
  Homebrew installs (#930).

## [0.2.0-beta.9] - 2026-12-29

### Fixed
- `cuda`: made plain `-d cuda` builds work out of the box on Windows (#926, by
  `@quaesitor-scientiam`).
- `cuda`: fixed `add_scalar_cuda`, made `cuda/gpu` compile cleanly, checked element counts
  before device buffer size computations (`cuda.checked_byte_size`), and gated CUDA
  LayerNorm GPU checks cleanly (#927, by `@quaesitor-scientiam`).

### Changed
- Lockstep beta release paired with `vtl@v0.2.0-beta.9`.

## [0.2.0-beta.8] - 2026-12-28

### Added
- `fun`: neural-network activation functions, loss functions (`mse`, `mae`, `bce`, `huber`),
  real-order spherical Bessel functions, log-domain toolkit, logit BCE, and Bose/Fermi
  occupation functions.
- `deriv`: configurable finite differences, complex-step derivatives, forward dual-number
  arithmetic, and transfer-matrix power sensitivity.
- `la`: zero-copy strided `MatrixView`, sparse COO export, transpose, and stationary solvers.
- `ml` & `preprocessing`: `ColumnTransformer`, polynomial and Huber regression, agglomerative
  clustering, truncated SVD, and scikit-learn / GSL migration guides.
- `poly`, `signal`, & `stats`: local polynomial interpolation, Butterworth IIR filter design,
  Daubechies-2 wavelets, periodic spectral operations on all nonempty lengths, and
  origin-anchored mergeable streaming covariance and correlation.
- Benchmarks & docs: BLAS/LAPACK baseline harness and correctness oracle, reproducible
  GEMM/GEMV/FFT harness with OpenBLAS provenance, and verified 30-second README quick start.

### Changed
- Upgraded V toolchain to `0.5.3` master, adopting `vlib/simd` and `sync.parallel_for`.
- Migrated tooling and benchmark orchestrators to V (`.vsh`).

### Fixed
- Fixed BLAS/LAPACK oracle correctness bugs, blocked `dsytrd` upper rank-2k panel offset,
  non-square matrix row indexing in `la`, negative strides in `float/ge.v` under 64-bit `int`,
  `spherical_bessel_jn` small-argument normalization, and overflow/large-offset cancellation in
  batch moments and covariance.

### Performance
- Vectorized column-major `cm_dgemm` and `cm_dtrsm` with AVX2+FMA, L2-blocked `dgemm` B-strip
  loop, level-3 BLAS blocked `dgetrf` and `dpotrf` updates, vectorized `dlarf` panel updates
  and `dsteqr` eigenvector rotations, and accelerated `dgesv`, sparse CG, RK45 ODE, and
  multi-threaded `sgemm_f32`.

## [0.2.0-beta.7] - 2026-12-11

### Added
- Organization standards backfill: `MAINTAINERS.md`, `CHANGELOG.md`, `CITATION.cff`,
  `CODE_OF_CONDUCT.md`, consolidated `benchmarks/RESULTS.md`, and `Makefile`.
- Gradient boosting classifier/regressor (`ml`), STFT/ISTFT spectrogram (`signal`),
  unblocked LQ factorization (`lapack`), arbitrary-precision decimal (`float`), and CSR sparse
  arithmetic and multi-RHS sparse LU (`la`).

## [0.2.0-beta.6] - 2026-12-10

### Added
- Lockstep beta release paired with `vtl@v0.2.0-beta.6` and V `0.5.3` (`60dc762`).
- Runtime-dispatched AVX2+FMA BLAS/math kernels, `lapack64.dgesdd` divide-and-conquer SVD,
  sparse iterative/direct solvers, pooled CUDA residency/transfer telemetry, and unified
  benchmark matrix (`benchmarks/run_matrix.py`).

## [0.1.51] - 2025-11-12

### Added
- Foundation numerical modules (`blas`, `lapack`, `la`, `fft`, `fun`, `ode`, `integrate`,
  `roots`, `poly`, `dist`, `stats`, `ml`, `compute`, `cuda`, `vulkan`, `vcl`).
