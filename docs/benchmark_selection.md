# Choosing a harder benchmark

Choose the failure mechanism before increasing dimension or reducing observations.
The table pairs each mechanism with a model and a diagnostic; these are candidate stress tests, not measured difficulty rankings.

| Question | Model or construction | Diagnostic |
|---|---|---|
| Does an update use information absent from a covariance gain? | [Quadratic observations](quadratic_observation.md) | Posterior CDF, second moment and both resolved modes |
| Does a longer forecast expose useful nonlinear structure? | [Lorenz-96](lorenz96.md), increasing `dt` with controlled RK4 step size | Forecast shape, calibration, analysis skill and filter failures |
| Does a spatial update use distant or missing observations correctly? | Lorenz-96 with fewer or irregular fixed sensors | Error versus distance to a sensor, observed/unobserved scores, local joint scores |
| Can an update handle unresolved dynamics? | [Two-scale Lorenz-96](lorenz96_two_scale.md) truth and a declared reduced forecast model | Slow-variable bias, spread and temporal errors |
| Does spatial processing transfer beyond a small ring? | Larger Lorenz-96 rings at fixed observation density | Local dependence, error versus sensor distance, dimension transfer and runtime |
| Is a failure already present in a linear spatial problem? | [Advection-diffusion](advection_diffusion.md) | Exact filtering/smoothing means and covariances via the Kalman oracle |

The quadratic diagnostic separates a nonlinear likelihood from chaotic forecasting; Lorenz-96 tests their interaction with spatial reconstruction.
The [stochastic-volatility and Poisson presets](problems.md) also supply non-additive likelihoods; they test likelihood handling rather than the ring geometry.
[Kuramoto-Sivashinsky](kuramoto_sivashinsky.md) and [Kolmogorov flow](kolmogorov.md) pose the same questions on PDEs, at higher cost.
A larger ring at the same sensor density is not automatically a harder local update.

## Lorenz-96 settings that vary one factor

These four configurations vary one factor at a time.
Observation-noise std 0.1 and per-interval model-error std 0.2 are explicit choices here, not package defaults.

| Setting | `dt` | `substeps` | `obs_every` | Sensors out of 40 |
|---|---:|---:|---:|---:|
| Reference | 0.05 | 4 | 4 | 10 |
| Longer forecast | 0.10 | 8 | 4 | 10 |
| Longer forecast again | 0.20 | 16 | 4 | 10 |
| Sparser sensors | 0.05 | 4 | 8 | 5 |

```python
import jax_da as jd

model = jd.problems.lorenz96(
    dim=40, obs_every=4, dt=0.10, substeps=8,
    obs_std=0.1, model_error_std=0.2,
    n_spinup=2000, attractor_seed=0,
)
```

`substeps` controls integration accuracy independently of observation frequency.
Increasing `dt` without increasing `substeps` also coarsens RK4, confounding a harder forecast with numerical error.
The table holds the integration step at 0.0125; check finer steps before interpreting a new regime.

`n_spinup` counts complete model intervals, not internal RK4 steps, so changing `dt` changes its physical duration unless the count is adjusted.
For example, 2,000 intervals of length 0.10 are 200 model-time units; this value is illustrative, not verified sufficient.
Filter burn-in is a separate operation, owned by the consuming project.

`model_error_std` is a noise kick per observation interval, not a continuous-time diffusion intensity.
The table keeps each kick's magnitude fixed and changes their frequency per physical time unit.
Holding a continuous-time noise intensity fixed instead is a different experiment; declare the noise discretization and scale consistently.

## Irregular sensors

For irregular fixed sensors, replace the observation law with an `Additive` law whose map is `Selector(40, indices)` and whose noise has the corresponding dimension.
Contiguous unobserved gaps distinguish interpolation across gaps from a regular thinning pattern.
Time-varying sensor outages are not represented by the current time-homogeneous interface; do not fill missing measurements with zero.
