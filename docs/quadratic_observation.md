# Quadratic observations

`problems.quadratic_observation()` is a scalar diagnostic for nonlinear Bayesian updates.
It uses a stationary Gaussian AR(1) state and a sign-ambiguous observation:

$$
x_0 \sim N(0,s^2), \qquad
x_t = \phi x_{t-1} + \eta_t, \qquad
y_t = x_t^2 + \varepsilon_t,
$$

where $\eta_t \sim N(0,q^2)$ and $\varepsilon_t \sim N(0,r^2)$ are independent over time and of each other, and $s^2=q^2/(1-\phi^2)$.
The scalar state and observation retain the package's trailing dimension of length one.

| Argument | Default | Meaning |
|---|---:|---|
| `phi` | 0.9 | Real scalar AR coefficient, with absolute value less than one |
| `model_error_std` | 0.5 | Positive finite real scalar transition-noise standard deviation $q$ |
| `obs_std` | 0.1 | Positive finite real scalar observation-noise standard deviation $r$ |

This is a constructed diagnostic, not a literature-calibrated physical model.
The dynamics are linear; the observation is nonlinear.
Initialization is stationary for the latent dynamics, so no dynamical burn-in is needed for this preset.
That does not establish convergence of an assimilation algorithm initialized on it.

## What the update must learn

For a symmetric scalar prior with finite third moment, $\operatorname{Cov}(x,x^2)=0$.
A population Kalman gain based on this covariance is zero, even though an observation of the square can strongly change the distribution.
A finite ensemble can have a nonzero sample gain; that sampling fluctuation is not the population Bayesian update.

For the stationary Gaussian prior and one observation $y$, the posterior has density

$$
p(x\mid y) \propto
\exp\left(-\frac{x^2}{2s^2}-\frac{(y-x^2)^2}{2r^2}\right).
$$

If $y>r^2/(2s^2)$, its two modes are at $\pm\sqrt{y-r^2/(2s^2)}$.
Otherwise its mode is at zero.
The posterior mean is zero in either case, so agreement of posterior means cannot establish that an update has learned the distribution.
Report CRPS, posterior second moments, central probability and mode occupancy or CDF error against a resolved reference.
Correct sign probabilities alone do not establish correct mode locations or widths.

## Resolve a one-observation reference

With the development extra installed, the following evaluates the model's prior and likelihood on a scalar grid.
The stationary latent marginal is also the predictive prior for the first observation, because no earlier data have been assimilated.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import trapezoid

import jax_da as jd

jax.config.update("jax_enable_x64", True)
model = jd.problems.quadratic_observation()
observation = jnp.array([1.44])
grid = np.linspace(-6.0, 6.0, 32769)
states = jnp.asarray(grid[:, None])
log_density = np.asarray(model.log_initial_density(states)
                         + model.log_likelihood(observation, states))
weights = np.exp(log_density - log_density.max())
posterior = weights / trapezoid(weights, grid)
positive = grid >= 0
second_moment = trapezoid(grid ** 2 * posterior, grid)
positive_probability = trapezoid(posterior[positive], grid[positive])
print(f"posterior second moment: {second_moment:.6f}")
print(f"positive probability: {positive_probability:.6f}")
```

This is numerical quadrature, not an exact nonlinear filtering oracle.
Enlarge the domain and refine the grid until the requested summaries stabilize, and cross-check selected cases with adaptive quadrature.
The tests use independent SciPy Gaussian densities and infinite-domain adaptive quadrature, including positive, zero and negative observations.
They also check the documented stationary variance, literal noise laws, time alignment and JAX transformations.

After assimilating earlier observations, use the resulting predictive distribution rather than substituting the stationary Gaussian again.
A full filtering reference requires propagation and normalization at every step and is not supplied here.
The [Kalman oracle](kalman_oracle.md) does not apply to this nonlinear observation model.

When learning a noise scale, differentiate that scalar and replace it in the law inside the objective.
The existing positive-scale validation can reject a whole-model gradient pytree, whose scale derivatives need not be positive.
The tests check state gradients and scalar-scale gradients against their analytic formulas.
Construction also supports traced scalar parameters under `jit`, `vmap` and scalar differentiation; parameter-value checks apply when values are concrete, as elsewhere in the package.
