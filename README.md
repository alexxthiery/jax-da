# jax-da

State-space models, scoring, oracles, and standard ensemble analysis baselines in JAX.

jax-da simulates benchmark data assimilation problems, exposes their transition and observation densities, scores ensembles against the truth, and computes exact Kalman answers for linear-Gaussian models.
Bring your own filter, smoother, or sampler, or use the standard EnKF, ETKF, and LETKF analysis updates in `jax_da.filters`.
Models trace under `jit` and `vmap`, and `grad` differentiates them in every continuous parameter ([the static exceptions](docs/parameter_learning.md#what-is-static)).

## Installation

```bash
git clone https://github.com/alexxthiery/jax-da.git
cd jax-da
pip install -e '.[dev]'        # add ,pde for Kuramoto-Sivashinsky and Kolmogorov flow (Exponax)
```

## Quick start

```python
import jax
import jax_da

ssm = jax_da.problems.lorenz96()                      # D = 40, F = 8, every site observed, R = I
traj = ssm.simulate(jax.random.PRNGKey(0), 200)       # traj.states (T, D), traj.observations (T, p)

# An algorithm uses the model's methods, batched over ensemble members ...
k_init, k_forecast, k_run = jax.random.split(jax.random.PRNGKey(1), 3)   # one key per random draw
ensemble = ssm.sample_initial(k_init, (40,))           # (N, D) draws of x_0
forecast = ssm.sample_transition(k_forecast, ensemble) # (N, D) draws of x_1 | x_0
log_w = ssm.log_likelihood(traj.observations[0], forecast)   # (N,) log p(y_1 | x_1)

# ... and any (T, N, D) ensemble is scored the same way; here a free run without assimilation.
def step(members, k):
    members = ssm.sample_transition(k, members)
    return members, members

_, free_run = jax.lax.scan(step, ensemble, jax.random.split(k_run, 200))
print(jax_da.metrics.rmse(free_run, traj.states).mean())
```

Complete algorithms written against this interface are in [examples/](examples/): a bootstrap particle filter checked against the Kalman oracle, a stochastic EnKF on Lorenz-96, and the same particle filter on a nonlinear model defined by two plain functions ([docs/function_models.md](docs/function_models.md)); the particle filter also runs unchanged on the stochastic volatility and Poisson presets.

## Ensemble analysis baselines

The updates are plain functions: supply a forecast ensemble, one observation, and the model's observation law.
The caller owns the forecast loop and tuning.

```python
import jax
import jax.numpy as jnp
import jax_da as jd

ssm = jd.problems.lorenz96(dim=8, obs_every=2, n_spinup=100)
truth = ssm.simulate(jax.random.PRNGKey(0), 1)
forecast = ssm.sample_transition(
    jax.random.PRNGKey(2), ssm.sample_initial(jax.random.PRNGKey(1), (12,)))

analysis = jd.filters.etkf(forecast, truth.observations[0], ssm.observation)
distances = ssm.geometry.distances(ssm.observation.map.indices)
weights = jd.localization.gaspari_cohn(distances, cutoff=4.0)
indices, local_weights = jd.localization.compact(weights)
local_analysis = jd.filters.letkf(
    forecast, truth.observations[0], ssm.observation, local_weights,
    observation_indices=indices, inflation=1.05)
```

All three baselines accept nonlinear additive Gaussian observations and nonzero noise means.
Inflation multiplies forecast anomalies; its default is 1.
LETKF weights describe observation influence on each state coordinate and are supplied explicitly.
LETKF accepts hard neighborhoods, Gaspari-Cohn tapers, or custom weights, in dense or compact form.
`cutoff` in the built-in tapers means the full support distance.
Compact neighborhoods limit independent-error local solves to the observations actually used.
Stochastic EnKF also accepts a positive semidefinite state `covariance_taper` for affine observations; this covariance localization is distinct from LETKF observation weighting.
Covariance-tapered EnKF uses dense state algebra, and no domain-linear total-cost claim is made for arbitrary models or geometry construction.
The [specification and acceptance tests](docs/assimilation.md) explain correlated errors, exact optional likelihood factors for local methods, and the boundary between model structure and algorithm choices.
A complete caller-owned forecast loop is in [examples/letkf_lorenz96.py](examples/letkf_lorenz96.py), tested against a free run with the same initial members and forecast keys.

## Unified interface

A `StateSpaceModel` is three laws, where one step is one assimilation interval:

$$
x_0 \sim \text{initial}, \qquad x_t \mid x_{t-1} \sim \text{transition}, \qquad y_t \mid x_t \sim \text{observation}, \qquad t = 1, \dots, T.
$$

```python
import jax_da as jd

ssm = jd.StateSpaceModel(
    initial=jd.Gaussian.isotropic(40, 1.0, loc=8.0),
    transition=jd.Additive(jd.Lorenz96(dim=40), jd.Gaussian.isotropic(40, 0.1)),        # x_t = M(x_{t-1}) + eta
    observation=jd.Additive(jd.Selector.every(40, 2), jd.Gaussian.isotropic(20, 1.0)),  # y_t = h(x_t) + eps
    geometry=jd.Ring(40),                                                              # optional, for localization
)
```

States are flat, `(..., D)`; leading axes are batch axes, so ensembles need no special handling.

Mistakes fail early and loud: wrong shapes, non-positive scales, non-symmetric or non-definite covariances, invalid counts, and NaN inputs raise `ValueError` with a message naming the problem, instead of returning NaN or a plausible wrong answer.
Shapes are checked everywhere; values are checked whenever they are concrete, that is outside `jit` ([docs/design.md](docs/design.md#decisions)).

| Method | Shapes | Returns |
|--------|--------|---------|
| `state_dim`, `obs_dim` | `int` | $D$ and $p$ |
| `sample_initial(key, shape=())` | `shape + (D,)` | draws of $x_0$ |
| `log_initial_density(x0)` | `-> (...)` | $\log p(x_0)$ |
| `mean_transition(x)` | `(..., D) -> (..., D)` | $E[x_{t+1} \mid x_t]$ |
| `sample_transition(key, x)` | `(..., D) -> (..., D)` | draw of $x_{t+1} \mid x_t$ |
| `log_transition_density(x_next, x)` | `-> (...)` | $\log p(x_{t+1} \mid x_t)$; raises for deterministic transitions |
| `observe_mean(x)` | `(..., D) -> (..., p)` | $E[y_t \mid x_t]$ |
| `sample_observation(key, x)` | `(..., D) -> (..., p)` | draw of $y_t \mid x_t$ |
| `log_likelihood(y, x)` | `-> (...)` | $\log p(y_t \mid x_t)$ |
| `simulate(key, n_steps, x0=None)` | `Trajectory` | `initial (D,)`, `states (T, D)`, `observations (T, p)` |

Details: [docs/state_space_model.md](docs/state_space_model.md).
The model is built from three kinds of object, each usable on its own and each defined by a small protocol in `jax_da/protocols.py`, so your own classes plug in without subclassing:

| Kind | Members | Built-ins | Docs |
|------|---------|-----------|------|
| Map $\mathbb{R}^m \to \mathbb{R}^n$ | `in_dim` ($m$), `dim` ($n$), `map(x)` | `Linear` (affine), `Selector`, `Elementwise`, `Function` (any JAX function), `LocalMap` (scalar patch sensors), and the dynamics below | [docs/maps.md](docs/maps.md) |
| Law on $\mathbb{R}^d$ | `dim`, `sample`, `log_prob`; most built-ins add `loc`, `cov` | `Gaussian` (isotropic, diagonal, full), `StudentT`, `Cauchy`, `Laplace`, `GaussianMixture`, `PointMass`, `Embedded` (noise on a subspace), `History` | [docs/laws.md](docs/laws.md) |
| Conditional law | `in_dim`, `dim`, `sample(key, x)`, `log_prob(out, x)`, `mean(x)` | `Additive` ($f(x) + \varepsilon$), `Multiplicative` ($e^{g(x)} \odot \varepsilon$), `Poisson`, `Precomposed`, `Lagged` | [docs/laws.md](docs/laws.md#conditional-laws) |

## Dynamics

| Dynamics | State dimension | Geometry | Docs |
|----------|-----------------|----------|------|
| `Lorenz63` | 3 | none | [docs/lorenz63.md](docs/lorenz63.md) |
| `Lorenz96` | configurable | ring | [docs/lorenz96.md](docs/lorenz96.md) |
| `Lorenz96TwoScale` | $K(1 + J)$ | none | [docs/lorenz96_two_scale.md](docs/lorenz96_two_scale.md) |
| `KuramotoSivashinsky` | grid points | ring | [docs/kuramoto_sivashinsky.md](docs/kuramoto_sivashinsky.md) |
| `KolmogorovFlow` | resolution$^2$ | 2D torus | [docs/kolmogorov.md](docs/kolmogorov.md) |
| `TanhSquared` | configurable | none | [docs/problems.md](docs/problems.md) (`nonlinear_poisson`) |

Each is a map over one interval with a `geometry`; the chaotic ones add `initial_condition(key)` and `spinup(x, n_steps)`.
Linear dynamics are `Linear`, and any JAX function is `Function` ([docs/function_models.md](docs/function_models.md)).
`geometry.distances(indices)` gives the distances localized methods need ([docs/geometry.md](docs/geometry.md)).

## Presets

`jax_da.problems` returns ready-made models with documented settings: `linear_gaussian`, `linear_gaussian_full` (dense $A$ and $H$, full $Q$, $R$, $P_0$), `advection_diffusion` (high-dimensional, spatially structured, exact; [docs/advection_diffusion.md](docs/advection_diffusion.md)), `quadratic_observation` (a constructed sign-ambiguity diagnostic; [docs/quadratic_observation.md](docs/quadratic_observation.md)), `stochastic_volatility` and `nonlinear_poisson` (non-additive observations, for particle methods), `integrated_random_walk` (position observed, noise on a high derivative), `lorenz63`, `lorenz96`, `lorenz96_two_scale`, `kuramoto_sivashinsky`, `kolmogorov`.
See [docs/problems.md](docs/problems.md).
The [benchmark-selection guide](docs/benchmark_selection.md) explains harder forecast gaps, sparse sensors and nonlinear likelihood tests, including integration and spin-up controls.

`jd.delayed(ssm, L)` turns any model into its delayed-observation version ($y_t$ observes $x_{t-L}$), and `Embedded` puts noise on a subspace; together with `integrated_random_walk` and the `forcing_mask` option of `advection_diffusion` they build models where observations see only noise injected several steps earlier, a known failure mode of particle methods ([docs/partial_noise.md](docs/partial_noise.md)).

## Scoring

`jax_da.metrics`: `rmse`, `spread`, `crps` and `energy_score` (standard and fair), `crps_gaussian`, `coverage`, `spread_skill_ratio`, `rank_histogram` (including optional tie handling), `anomaly_correlation`, `normalized_innovation_squared`, and `variogram_score` for spatial dependence.
See [docs/metrics.md](docs/metrics.md).

## Oracle

`KalmanOracle.from_ssm(ssm)` gives exact filtering and smoothing distributions and the log-evidence of a linear-Gaussian model.
See [docs/kalman_oracle.md](docs/kalman_oracle.md).

## Parameter learning

Models are differentiable in their continuous parameters under `jit`: differentiate a loss with respect to a preset's arguments, or with respect to the whole model as a pytree, which optimizers such as `optax` take directly.
See [docs/parameter_learning.md](docs/parameter_learning.md) for a maximum-likelihood example and the few static exceptions.

## Design

Scope, conventions, and what is deliberately left out: [docs/design.md](docs/design.md).
Adding a model: [CONTRIBUTING.md](CONTRIBUTING.md).
