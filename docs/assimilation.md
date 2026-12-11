# Ensemble analysis updates and local observations

Specification and acceptance criteria for the first reusable assimilation baselines.
Models remain usable independently of these functions.
Scope decisions are recorded in [design.md](design.md).

## Public usage

`jax_da.filters` provides `enkf(forecast, y, observation, key, *, inflation=1.0)`, `etkf(forecast, y, observation, *, inflation=1.0)`, and `letkf(forecast, y, observation, localization, *, inflation=1.0)`.
EnKF additionally accepts `covariance_taper=None`; LETKF additionally accepts `observation_indices=None`.
Each returns an analysis ensemble `(N, D)` from a forecast `(N, D)` and one observation `(p,)`, with `N >= 2`.
Forecasts, observations, predictions, and noise scales use their common floating dtype; an entirely float32 calculation remains float32.
Leading replication axes are handled with `vmap`; cycling belongs to the caller, using `sample_transition` and `lax.scan`.
No filter classes, driver protocol, experiment manager, or new dependencies are introduced.

The initial baselines require `Additive` observations with Gaussian noise, including nonlinear maps and nonzero noise means.
They evaluate the observation mean on each member; they require neither a matrix representation nor model derivatives.
Inflation multiplies forecast anomalies, so covariance is multiplied by its square; the observation map is evaluated after inflation.
The default is no inflation.
Randomness is explicit and confined to the stochastic EnKF's independent, zero-mean Gaussian observation perturbations.
EnKF draws these errors directly at the analysis dtype and adds them to the already-centered innovation, avoiding cancellation from a large noise location.

For centered forecast and predicted-observation matrices `X` and `Y`, with members as rows, the stochastic gain uses sample cross-covariances with denominator `N - 1`.
ETKF uses `S = (N - 1) I + Y R^{-1} Y^T`, mean weights `S^{-1} Y R^{-1} (y - mean_prediction)`, and the symmetric transform `sqrt(N - 1) S^{-1/2}`.
Matrix inverses are expressed as solves.
The symmetric matrix function must support derivatives at repeated positive eigenvalues.
The ETKF coupling is the symmetric ensemble transform; it must not be described as the full-rank regularized reference map of `pfflow`.

## Localization semantics

`localization` is an explicit `(D, p)` array of finite weights in `[0, 1]` supplied by the caller.
Boolean masks and integer 0/1 arrays are also accepted; weights are cast to the analysis dtype after eager range validation.
Row `j` specifies the influence of observations on state coordinate `j`.
For independent errors, weight `w` scales observation precision by `w`, equivalently changing its variance to `R_aa / w`.
Zero weight omits an observation; an all-zero row leaves the inflated forecast coordinate unchanged.
All-one weights reproduce ETKF member by member.
No sensor location is inferred from a footprint, and no default radius is chosen.

For correlated errors, first select the active observations `J`, then use the marginal covariance `R_JJ`.
With positive weights on this set, define the effective precision as `diag(sqrt(w_J)) R_JJ^{-1} diag(sqrt(w_J))`.
This is the specified extension of variance inflation to correlated errors, rather than a unique convention for every localized filter.
It agrees with ordinary marginal assimilation for binary weights and is positive definite on the active set.
Derivatives apply within a fixed active set; for correlated errors, changing which weights are exactly zero can change the marginal model discontinuously.
Never take a submatrix of the full precision to represent omission.
Dense weights remain supported.
For compact neighborhoods, pass integer `observation_indices` and matching weights of shape `(D, L)`, where `L` is the maximum neighborhood size.
Index `-1` pads a neighborhood and must have weight zero; valid indices within a row must be distinct.
Empty neighborhoods have zero weights and retain the inflated forecast column.
Both representations evaluate the observation map once on the ensemble, then process state coordinates with `lax.map` to bound temporary memory.
Compact independent-error analyses use local arrays of width `L`, avoiding a full sweep over all observations for each coordinate.
This does not establish linear cost for arbitrary observation maps, dense geometry construction, or correlated errors.

## Distance weights and covariance localization

`jax_da.localization.hard_cutoff(distances, cutoff)` includes distances up to and including the cutoff.
`gaspari_cohn(distances, cutoff)` provides the smooth compactly supported [Gaspari and Cohn (1999)](https://doi.org/10.1002/qj.49712555417) weight.
For both helpers, `cutoff` is the full support distance in the same units as the supplied nonnegative distances.
Gaspari-Cohn is zero at and beyond that distance; its value halfway there is `5/24`.
This convention avoids confusing the support distance with the half-width used in the original polynomial formula.
Both functions work under `jit`; callers can also supply any other finite weights in `[0, 1]`.
`compact(weights)` constructs padded observation indices and matching weights outside `jit`, returning two arrays that can be passed to LETKF.
Compacting fixes the active topology; rebuild it when that topology changes.

Observation weighting and covariance tapering are separate operations and do not generally give the same update.
For affine observations represented by `Linear` or `Selector`, stochastic EnKF accepts a state covariance taper `(D, D)` and uses `P_loc = taper * sample_covariance` to form both `P_loc H^T` and `H P_loc H^T + R`.
The taper must be a finite symmetric positive semidefinite correlation matrix with unit diagonal, up to dtype-scaled roundoff.
It is a dense reference implementation; it introduces no scalable covariance representation.
Nonlinear observation maps must use LETKF observation localization in this implementation; silently substituting a Jacobian or tapering a gain would specify a different method.
The forecast particles themselves are not redrawn to have covariance `P_loc`.
Consequently, the expected stochastic analysis covariance follows the actual ensemble-update formula, and is not generally the Kalman posterior covariance obtained by pretending the prior ensemble has covariance `P_loc`.
Distance weights valid for LETKF need not form a positive semidefinite state covariance taper, particularly with arbitrary geometries or hard cutoffs.
Ring and torus distances preserve their existing grid-unit convention; custom sensor positions, anisotropy, and variable-specific scales can be reflected in caller-supplied distances or weights.

The ensemble transform and local construction follow [Hunt, Kostelich, and Szunyogh (2007)](https://doi.org/10.1016/j.physd.2006.11.008).

## Optional observation structure

The ordinary `Map`, `Law`, and `ConditionalLaw` protocols stay unchanged.
Gaussian laws expose `log_prob_parts(x)`: diagonal and isotropic laws return independent scalar contributions `(..., p)`; full covariance returns one joint contribution `(..., 1)`.
All constants are included, and summing the contributions gives the total log density.
The full-covariance representation stays joint even when its current entries happen to be diagonal.

`Additive.log_prob_parts(y, x)` delegates to a noise law exposing that capability, after subtracting the observation map.
`Additive.factors` initially supports Gaussian noise and returns a tuple of `LikelihoodFactor` records with `law`, `state_indices`, and `observation_indices`.
The law consumes only the selected local state and observation arguments.
State footprints may overlap, while observation groups partition the outputs.
Full Gaussian errors yield one joint factor, preserving correlations.
Independent errors yield scalar factors; an opaque map conservatively uses the entire state for each factor.
Records are derived from the current model on access, with no separately maintained likelihood or stale numeric cache.

`LocalMap(map, in_dim, indices)` applies a scalar-output map to each fixed-width state patch in `indices`.
The inner map must preserve all leading batch and patch axes and return exactly one value per patch; its actual output shape is checked on every call.
Its numeric map parameters remain pytree children, while indices are static tuples of tuples.
This supplies genuinely local evaluation for point sensors and sensors spanning several coordinates without imposing metadata on arbitrary functions.
Selectors and componentwise transformations of supported local maps preserve their known footprints.
These dependencies are not physical sensor locations.

`pfflow` consumes these factors to construct its quadratic fits, residuals, neighborhoods, and auxiliary force estimates.
Those algorithm choices do not enter `jax-da` models.
LETKF uses predicted observations and noise covariance and need not request a likelihood factorization.
Independent heterogeneous groups, arbitrary factor graphs, changing observation availability, and automatic dependency inference are outside this first implementation.

## Acceptance tests

- ETKF mean and covariance agree with Gaussian conditioning computed directly from raw fixture constants, with noncommuting covariances and nonzero offsets.
- A separate analytic rank-one ensemble transform identifies the symmetric coupling, beyond covariance matching.
- Stochastic EnKF agrees member by member with a hand gain calculation using the declared random perturbations, and its replicated covariance agrees with the Gaussian target within Monte Carlo standard error.
- Nonlinear observation maps use memberwise predictions after inflation.
- LETKF binary neighborhoods agree with separately conditioned scalar marginals, including correlated errors and empty neighborhoods.
- LETKF fractional weights agree with hand effective-covariance calculations; all-one weights agree with the independently checked global update.
- Updates trace under `jit` and `vmap`; deterministic update gradients agree with finite differences, including repeated ensemble-space eigenvalues.
- Invalid ensemble ranks, shapes, counts, real types, finite values, observation families, inflation, and localization weights fail with messages naming the problem.
- Rebuilt Gaussian noise parameters are checked at analysis entry, including when every local neighborhood is empty.
- Local factors reproduce independent SciPy densities and hand gradients; overlapping footprints and full correlated noise are explicit cases.
- A local factor accepts patch-sized inputs, and declared map parameters remain differentiable through factor construction.
- Existing custom models and existing tests continue to work.
- Gaspari-Cohn agrees with independent numerical integration of a normalized three-dimensional radial-tent self-convolution, including derivatives at the polynomial join.
- Compact local analyses agree member by member with dense weights and with independent Gaussian conditioning, including permuted sensor indices, padding, and correlated errors.
- Covariance-tapered stochastic EnKF agrees with a hand gain calculation using the tapered state covariance in both gain terms; replicated analysis covariance follows the actual particle update.

## Two consumers of the same model

This example uses the cubic sensor of `pf_flow` without embedding its transport algorithm in the model.

```python
import jax
import jax.numpy as jnp
import jax_da as jd

sensor = jd.Function(lambda u: u + 0.2 * u**3, in_dim=1, dim=1)
observation = jd.Additive(
    jd.LocalMap(sensor, in_dim=4, indices=((0,), (2,))),
    jd.Gaussian.diagonal(jnp.array([0.5, 0.8])),
)
forecast = jax.random.normal(jax.random.PRNGKey(3), (8, 4))
y = jnp.array([0.3, -0.6])

# A transport method can fit and differentiate each factor on its own footprint.
factor = observation.factors[0]
local_y = y[jnp.array(factor.observation_indices)]
local_x = forecast[0, jnp.array(factor.state_indices)]
force = jax.grad(lambda u: factor.law.log_prob(local_y, u))(local_x)

# LETKF consumes the same observation law; localization remains a caller choice.
distances = jd.Ring(4).distances((0, 2))
weights = jd.localization.hard_cutoff(distances, cutoff=1)
indices, local_weights = jd.localization.compact(weights)
analysis = jd.filters.letkf(forecast, y, observation, local_weights,
                           observation_indices=indices)
```

The gradient above is the full factor gradient; `pfflow` subtracts its own fitted quadratic gradient before estimating residual velocities.

## Reusing settings from other implementations

The inspected [flow-da revision](https://github.com/hchen19/flow-da/tree/7e4d4de70efe9aec5e133603a9e854422c7ddb61/src/baselines) is useful as a reference for DEnKF, EnKF-N, tuning, and experiment organization.
Its Gaspari-Cohn `radius` is the half-width: support ends at `2 * radius`.
The equivalent setting here is `cutoff = 2 * radius`, not the same numeric radius.
Its ensemble filters form observation predictions before their state-anomaly inflation and may add ensemble-repair jitter.
The functions here predict after inflation and perform only their stated updates.
Retune baselines under the declared conventions rather than transferring tuned parameter values or treating similarly named methods as identical implementations.
