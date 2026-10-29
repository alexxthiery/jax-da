# Geometry

A geometry records what the flat state index means, so a localized method can compute distances without knowing the model.
States stay flat, `(..., D)`; the layout lives in `ssm.geometry` and in each dynamics' `geometry`.

| Geometry | Layout | `distances(indices=None)` |
|----------|--------|---------------------------|
| `Unstructured(dim)` | none; the default of `StateSpaceModel` | raises `NotImplementedError` |
| `Ring(n)` | site `i` at position `i` on a periodic ring | shortest wrapped distance, `(n, p)` |
| `Torus2D(height, width)` | row-major grid, `flat = i * width + j` | Euclidean distance on the torus, `(height * width, p)` |

`distances(indices)` returns the distance from every site to each target site in `indices` (all sites when `None`), in grid units.
It is a NumPy array computed from static sizes, so build a localization taper from it once, outside `jit`.
`Torus2D.coordinates(indices)` gives the grid coordinates `(i, j)` of flat indices.

```python
import jax_da as jd

ssm = jd.problems.lorenz96(obs_every=4)
sites = ssm.observation.map.indices          # Selector indices, a static tuple
d = ssm.geometry.distances(sites)            # (40, 10) wrapped distances from every site to each sensor
```

`Lorenz96` and `KuramotoSivashinsky` are on a `Ring`, `KolmogorovFlow` on a `Torus2D`, and `advection_diffusion` on either; `Lorenz63`, `Lorenz96TwoScale`, and `delayed` models are `Unstructured`.
