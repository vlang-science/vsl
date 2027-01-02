# Easing Functions

> [!IMPORTANT]
> **`vsl.easings` is deprecated** in favor of V's standard library [`math.easing`](https://modules.vlang.io/math.easing.html).
> Existing functions remain available throughout `v0.2.x` for backward compatibility and are planned for removal in `v1.0.0`.
> The `animate()` frame-sampling helper has been upstreamed to `vlang/v` (`math.easing.animate`, PR [#39825](https://github.com/vlang/v/pull/39825)).

## Migration to `math.easing`

| `vsl.easings` (deprecated) | V stdlib `math.easing` |
| --- | --- |
| `easings.EasingFn` | `easing.EasingFN` |
| `easings.linear_interpolation` | `easing.linear` |
| `easings.quadratic_ease_{in,out,in_out}` | `easing.{in,out,in_out}_quad` |
| `easings.cubic_ease_{in,out,in_out}` | `easing.{in,out,in_out}_cubic` |
| `easings.quartic_ease_{in,out,in_out}` | `easing.{in,out,in_out}_quart` |
| `easings.quintic_ease_{in,out,in_out}` | `easing.{in,out,in_out}_quint` |
| `easings.sine_ease_{in,out,in_out}` | `easing.{in,out,in_out}_sine` |
| `easings.circular_ease_{in,out,in_out}` | `easing.{in,out,in_out}_circ` |
| `easings.exponential_ease_{in,out,in_out}` | `easing.{in,out,in_out}_expo` |
| `easings.elastic_ease_{in,out,in_out}` | `easing.{in,out,in_out}_elastic` |
| `easings.back_ease_{in,out,in_out}` | `easing.{in,out,in_out}_back` |
| `easings.bounce_ease_{in,out,in_out}` | `easing.{in,out,in_out}_bounce` |
| `easings.animate` | `easing.animate` (upstreamed in `vlang/v#39825`) |

Note: `math.easing` follows the canonical [easings.net](https://easings.net/) formulas (fixing historical formula discrepancies in `vsl.easings.sine_ease_in` and `sine_ease_out`).

## Legacy Usage

```v
module main

import vsl.easings

println(easings.animate(easings.bounce_ease_out, 0, 100, 100))
```

## Credits

Based on the works of:

- [ScientificC/CMathL](https://github.com/ScientificC/cmathl)
- [James Tomasino](https://github.com/jamestomasino/veasing)
- [Robert Penner](http://robertpenner.com/easing/)
- [George McGinley Smith](http://gsgd.co.uk/sandbox/jquery/easing/)
- [James Padolsey](http://james.padolsey.com/demos/jquery/easing/)
- [Matt Gallagher](http://cocoawithlove.com/2008/09/parametric-acceleration-curves-in-core.html)
