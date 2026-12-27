# Cross-Language Benchmark Results (VSL vs NumPy vs GSL)

Pinned single-core execution (`taskset -c 0`, `OPENBLAS_NUM_THREADS=1`,
`OMP_NUM_THREADS=1`, `VJOBS=1`).

- **CPU**: `AMD Ryzen 9 5900X 12-Core Processor`
- **OS**: `Linux-7.3.8-arch1-1-x86_64-with-glibc2.44`
- **NumPy**: `2.5.5` (official wheel, scipy-openblas 0.3.34 = OpenBLAS 0.3.34)
- **GSL**: `2.9`
- **VSL build**: `v -prod` (AVX2+FMA runtime dispatch)

## 1. Dense Matrix Multiply (`dgemm`, `f64`)

| Size | VSL (ms / GFLOPS) | NumPy (ms / GFLOPS) | GSL CBLAS (ms / GFLOPS) |
|------|-------------------|---------------------|-------------------------|
| `256x256` | `0.542 ms` (61.96) | `0.495 ms` (67.80) | `4.418 ms` (7.59) |
| `512x512` | `3.991 ms` (67.26) | `4.035 ms` (66.53) | `36.014 ms` (7.45) |
| `1024x1024` | `31.852 ms` (67.42) | `33.243 ms` (64.60) | `293.288 ms` (7.32) |
> **BLAS provenance (#862, #864):** every section of this file was
> re-measured with the official NumPy wheel (OpenBLAS 0.3.34, one
> thread) in the run that generated this file. The earlier published
> table used the distro NumPy on reference BLAS (~7 GFLOP/s); those
> numbers were a strawman and are retired. GSL uses the system
> CBLAS (reference speed, ~7 GFLOP/s on `dgemm`). The GEMM-only
> harness with raw per-repetition data lives in
> [`benchmarks/vs011/`](../vs011/README.md).

## 2. Linear System Solve (`dgesv`, `f64`)

| Size | VSL `dgesv` (ms) | NumPy `linalg.solve` (ms) | GSL `LU_decomp+solve` (ms) |
|------|------------------|---------------------------|----------------------------|
| `128x128` | `0.049 ms` | `0.076 ms` | `0.239 ms` |
| `256x256` | `0.296 ms` | `0.409 ms` | `1.232 ms` |
| `512x512` | `1.963 ms` | `2.802 ms` | `12.171 ms` |

## 3. Sparse 2D Laplacian (`CSR SpMV` & `CG`, `f64`)

| Operation | N | VSL (ms) | GSL (ms) | Notes |
|-----------|---|----------|----------|-------|
| `CSR SpMV` | `10000` | `0.0217 ms` | `0.0300 ms` | nnz=49600 |
| `CG (tol=1e-8)` | `10000` | `5.319 ms` | `8.929 ms` | VSL iters=187, GSL iters=187 |
| `CSR SpMV` | `100000` | `0.1765 ms` | `0.2779 ms` | nnz=498600 |
| `CG (tol=1e-8)` | `100000` | `184.706 ms` | `363.146 ms` | VSL iters=752, GSL iters=752 |

## 4. Adaptive ODE Integration (Lotka-Volterra, `t in [0, 10]`, `rtol=1e-8`, `atol=1e-10`)

| Solver | Median (ms) | Function Calls | Final State |
|--------|-------------|----------------|-------------|
| VSL `solve_rk45_into` (DOPRI5, zero-alloc RHS) | `0.0261 ms` | `2186` | `(0.287213, 0.449777)` |
| VSL `solve_rk45` (DOPRI5) | `0.0670 ms` | `2186` | `(0.287213, 0.449777)` |
| VSL `solve_rk23` (BS23) | `1.1893 ms` | `23508` | `(0.287213, 0.449778)` |
| GSL `rkf45` | `0.0339 ms` | `2497` | `(0.287213, 0.449777)` |

## 5. Vectorized Math (`float64`, `N = 1,048,576`)

| Function | VSL AVX2 (ms / ns/elem) | NumPy (ms / ns/elem) | GSL `gsl_sf_*` (ms / ns/elem) |
|----------|-------------------------|----------------------|-------------------------------|
| `exp` | `1.421 ms` (1.36) | `3.391 ms` (3.23) | `6.072 ms` (5.79) |
| `log` | `1.595 ms` (1.52) | `2.819 ms` (2.69) | `5.776 ms` (5.51) |
