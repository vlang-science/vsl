# Interpolation methods

Compare the tabulated-data interpolators from `vsl.poly` on the same samples
through the generic `Interpolator` interface. For each method the example
reports the value, derivative, and exact integral over the sample range. A
second section interpolates a step and prints each curve's range, showing that
the natural spline leaves the data range while PCHIP stays inside it.

## When each method is suitable

| Method | Use when |
|---|---|
| `LinearInterpolator` | Samples are dense, speed matters, and corners at the knots are acceptable. |
| `CubicSpline` with `.natural` | The data is smooth and no endpoint slope is known; the second derivative is zero at both ends. |
| `CubicSpline` with `.clamped` | The endpoint slopes are known (for example from a physical boundary condition). |
| `CubicSpline` with `.periodic` | The data is cyclic and `y[0] == y[last]` (angles, seasons, closed contours). |
| `PchipInterpolator` | The data is monotone or has sharp steps and overshoot must be avoided; it preserves shape but is only C1. |
| `PolynomialInterpolator` | There are few knots and the underlying function is smooth; it fits every knot exactly but can oscillate with many knots. |
| `LocalPolynomialInterpolator` | There are many or noisy samples; each interval uses only a small window, trading global smoothness for local robustness. |

All methods reject extrapolation outside `[x[0], x[last]]` and NaN queries, and
their `integral` is analytic rather than quadrature.

Run it from the V modules directory:

```sh
cd ~/.vmodules
v run ./vsl/examples/interpolate_methods/main.v
```

See the [`vsl.poly` API](../../poly/README.md) for boundary conditions,
extrapolation policy, and numerical notes.
