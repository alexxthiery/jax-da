# Parameter learning

Models are differentiable in their continuous parameters, under `jit`, on CPU and GPU.
There are two routes; both are tested against finite differences in `tests/test_parameter_learning.py`.

## Through a preset's arguments

Build the model inside the loss from traced scalars.
Preset parameter arithmetic is `jax.numpy` and value checks skip traced values, so the whole computation compiles.
Optimize constrained parameters through an unconstrained one, here the log of each standard deviation.

Maximum likelihood of the two noise levels of `linear_gaussian`, with the exact log-evidence from `KalmanOracle`:

```python
import jax
import jax.numpy as jnp
import jax_da as jd

jax.config.update("jax_enable_x64", True)
truth = jd.problems.linear_gaussian(obs_std=0.5, model_error_std=0.3)
y = truth.simulate(jax.random.PRNGKey(0), 1000).observations


def loss(log_std):
    model = jd.problems.linear_gaussian(obs_std=jnp.exp(log_std[0]), model_error_std=jnp.exp(log_std[1]))
    return -jd.KalmanOracle.from_ssm(model).filter(y).log_evidence / y.shape[0]


step = jax.jit(jax.value_and_grad(loss))
log_std = jnp.zeros(2)
for _ in range(200):
    value, grad = step(log_std)
    log_std = log_std - 0.5 * grad
estimate = jnp.exp(log_std)  # about (0.51, 0.28): the maximum-likelihood estimate from 1000 observations
```

## Through the whole model

A model is a pytree whose numeric fields are its parameters.
`jax.grad(loss)(model)` returns a model of the same structure holding derivatives, and optimizers such as `optax` build their state the same way:

```python
x = truth.simulate(jax.random.PRNGKey(1), 1).states[0]
grads = jax.grad(lambda m: m.log_likelihood(y[0], x))(truth)
grads.observation.noise.std  # one derivative per observed component
```

Leaves are named by field path (`jax.tree_util.tree_flatten_with_path` gives `.observation.noise.std`), so a subset of parameters can be selected, for example to build an optimizer mask.
Validation runs when an object is constructed, not when JAX rebuilds one (`jax_da.struct`), so these derivative-holding models are allowed.
The flip side: a model produced by an update step is not re-validated, so keep a standard deviation positive by learning its logarithm.
Fields are stored in their working form: a full covariance as its Cholesky factor `scale_tril`, an isotropic std broadcast to one value per component.

## What is static

Sizes, `obs_every`, `order`, `discretization`, seeds, `n_spinup`, `substeps`, `lags`, and the sensor and forcing patterns set the structure of the model; they are Python values, not parameters.
Random matrices drawn from a `seed` (`linear_gaussian_full`, `nonlinear_poisson`) are fixed; the scalars that rescale them are differentiable.

Known exceptions:

- `advection_diffusion` with `forcing_mask`: its stationary initial law has a value-dependent rank and is computed in NumPy, so only `obs_std` can be traced.
- Kuramoto-Sivashinsky and Kolmogorov flow: dynamics parameters define a cached Exponax stepper and are static; observation and model-error stds are differentiable.
- `lorenz63`: `dt` sets the number of RK4 substeps, so it is static.
- Laws without a density (`PointMass`, `Embedded`, a deterministic transition) have no likelihood term to differentiate; use the Kalman log-evidence for linear-Gaussian models, or a filter's likelihood estimate.

A traced standard deviation always keeps its noise term: the structure of a chaotic preset (noise or none) is decided by a concrete `model_error_std == 0` only.
Chaotic presets start from a spun-up attractor point, so differentiating a preset argument such as `forcing` also differentiates the spin-up, whose sensitivity grows exponentially with `n_spinup`.
To learn dynamics, use the whole-model route instead: the attractor point is then a fixed leaf (`model.initial.loc`) and `forcing` a separate one (`model.transition.map.forcing`).
