# Choosing a harder benchmark

Choose the failure mechanism before increasing dimension or reducing observations.
The presets provide models and likelihoods; consuming projects provide filters, training, comparison protocols and run records.
The situations below are candidate stress tests, not measured difficulty rankings or evidence that one architecture will win.
For repeated architecture comparisons, this guide prioritizes scalar diagnostics and inexpensive ODE models; PDE experiments are outside the proposed screening sequence.

| Question | Model or construction | Diagnostic |
|---|---|---|
| Does an update use information absent from a covariance gain? | [Quadratic observations](quadratic_observation.md) | Posterior CDF, second moment and both resolved modes |
| Does a longer forecast expose useful nonlinear structure? | [Lorenz-96](lorenz96.md), increasing `dt` with controlled RK4 step size | Forecast shape, calibration, analysis skill and filter failures |
| Does a spatial update use distant or missing observations correctly? | Lorenz-96 with fewer or irregular fixed sensors | Error versus distance to a sensor, observed/unobserved scores, local joint scores |
| Can an update handle unresolved dynamics? | [Two-scale Lorenz-96](lorenz96_two_scale.md) truth and a declared reduced forecast model | Slow-variable bias, spread and temporal errors |
| Does spatial processing transfer beyond a small ring? | Larger Lorenz-96 rings at fixed observation density | Local dependence, error versus sensor distance, dimension transfer and runtime |
| Is a failure already present in a linear spatial problem? | [Advection-diffusion](advection_diffusion.md) | Exact filtering/smoothing means and covariances via the Kalman oracle |

The quadratic diagnostic separates a nonlinear likelihood from chaotic forecasting.
Lorenz-96 tests their interaction with spatial reconstruction.
Two-scale Lorenz-96 is a later model-error diagnostic if the cheaper tests leave that question unresolved.
The package also supplies [Kuramoto-Sivashinsky](kuramoto_sivashinsky.md) and [Kolmogorov flow](kolmogorov.md), but they are outside this low-cost campaign.
Existing [stochastic-volatility and Poisson presets](problems.md) also supply non-additive likelihoods; they test likelihood handling rather than the ring geometry.

## Low-cost order of work

1. Retain a linear-Gaussian problem with the exact Kalman oracle as a correctness and calibration control.
2. Screen the Lorenz-96 settings below using classical baselines first, then compare neural architectures on at most two selected settings.
   Start with one seed to check timing, integrator accuracy and numerical failures; use three paired seeds for the architecture screening.
   A one-seed timing pilot is not evidence of a skill advantage.
3. Isolate one learned-model component and include an ordinary-network capacity control; separate architecture from output-head, loss and supervision changes.
   Start with one informative setting and add reference-setting or low-data fits only when the first comparison warrants them.
4. Use quadratic observations or known Gaussian-mixture priors only when a specific low-dimensional correctness question needs a resolved posterior.
   Such synthetic priors do not introduce mixture fitting into the assimilation method and are not prerequisites for spatial architecture studies.
   The [GaussianMixture law](laws.md) exists, but no dedicated mixture-conditioning oracle is implemented or required by this sequence.
   Matching a Gaussian and a mixture's mean/covariance can expose differences in their exact posteriors, but equal Kalman gains do not imply identical updated ensembles or establish a need for learned pooling.
5. Test larger rings and contiguous sensor gaps only after a useful architecture contrast appears.
   Keep local sensor density and observation-noise conventions explicit; a larger dimension is not automatically a harder local update.

Avoid a Cartesian sweep of architecture, noise, interval, sensor pattern and ensemble size.
Change one component at a time with matched training cases, optimization budgets, supervision and checkpoint-selection policies within each setting, using fixed validation windows.
Keep data augmentation or target-generation changes as separate training-regime comparisons.
Measure compilation, steady-state execution and memory separately before selecting repeat budgets.
These are screening recommendations; they do not authorize runs or establish a preferred architecture.

## A small Lorenz-96 screening

These four configurations vary one factor at a time.
They fix observation-noise std at 0.1 and per-interval model-error std at 0.2 to make those choices explicit; these are screening proposals, not new package defaults.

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
The table holds the integration step at 0.0125; still check finer steps before interpreting a new regime.

`n_spinup` counts complete model intervals in jax-da, not internal RK4 steps.
Changing `dt` changes its physical duration unless the count is adjusted.
For example, 2,000 intervals of length 0.10 correspond to 200 model-time units; this value is illustrative, not verified sufficient.
Filter burn-in is a separate operation owned by the consuming project.
This construction is not a claim of bitwise compatibility with another project's simulator, initialization or random keys.

`model_error_std` is a noise kick per observation interval, not a continuous-time diffusion intensity.
The table keeps each kick's magnitude fixed and changes their frequency per physical time unit.
If the scientific question instead holds a continuous-time noise intensity fixed, declare the noise discretization and scale consistently; these are different experiments.
Record both the number of training cases and their physical duration.

For irregular fixed sensors, replace the observation law with an `Additive` law whose map is `Selector(40, indices)` and whose noise has the corresponding dimension.
Contiguous unobserved gaps distinguish interpolation across gaps from a regular thinning pattern.
Time-varying sensor outages are not represented by the current time-homogeneous interface; do not silently fill missing measurements with zero.

## Compare without hiding the failure

Screen classical baselines before a neural sweep, retaining failed and divergent attempts.
Tune localization and inflation on validation for each setting; do not carry reference-setting tuning into every stress test without labeling that transfer experiment.
Keep architecture comparisons paired within a setting and keep test data sealed during screening.
Separate training on each setting from transfer to an unseen setting.

Report CRPS, RMSE, coverage and spread alongside spatial joint scores when dependence is the claim.
Separate observed from unobserved locations and inspect large-gap regions.
On the scalar quadratic diagnostic, compare to resolved posterior distributions because mean RMSE cannot distinguish a symmetric two-mode posterior from a collapsed mean.
Poor classical accuracy alone does not establish nonlinear headroom: upstream forecast bias, finite-ensemble sampling, localization and optimization can also explain a gap.

A fixed-backbone analysis comparison measures an update on supplied forecasts.
Self-cycling the learned analyses is a separate stability experiment, not an automatic consequence of a better one-step score.
