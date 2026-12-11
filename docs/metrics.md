# Metrics

Scores of an ensemble against the truth, in `jax_da.metrics`.
An ensemble has shape `(..., N, D)` and the truth `(..., D)`, where `...` is usually time.
Per-time scores return `(...)`; average them over the window you score.
Inputs are real and finite, with positive member and state dimensions; score-specific requirements can be stricter.
Shapes are checked under `jit`; numerical values are checked only when concrete, so invalid runtime values inside compiled code can still produce NaN or inf.
The `fair` and `normalize` options require booleans that are static under `jit`, supplied through a closure or `static_argnames`.
`coverage` requires a scalar level strictly between zero and one.
`crps_gaussian` requires matching nonempty state axes and positive standard deviations.

| Function | Returns | Definition |
|----------|---------|------------|
| `rmse(ensemble, truth)` | `(...)` | $\sqrt{\operatorname{mean}_d (\bar x_d - y_d)^2}$ |
| `spread(ensemble)` | `(...)` | $\sqrt{\operatorname{mean}_d \operatorname{Var}_n x_{nd}}$ with `ddof=1` |
| `crps(ensemble, truth, fair=False)` | `(...)` | $E\lvert X - y \rvert - \tfrac12 E \lvert X - X' \rvert$, averaged over components |
| `crps_gaussian(mean, std, truth)` | `(...)` | closed form for independent Gaussian forecasts |
| `energy_score(ensemble, truth, fair=False)` | `(...)` | $E\lVert X - y \rVert - \tfrac12 E\lVert X - X' \rVert$; equals CRPS when $D = 1$ |
| `coverage(ensemble, truth, level=0.9)` | `(...)` | fraction of components inside the central empirical `level` interval |
| `spread_skill_ratio(ensemble, truth)` | scalar | $\sqrt{\tfrac{N+1}{N}\, \overline{\operatorname{Var}} / \overline{(\bar x - y)^2}}$ over all leading axes |
| `rank_histogram(ensemble, truth, tie_method="strict")` | `(N + 1,)` | rank counts; optional averaged tie mass |
| `anomaly_correlation(ensemble, truth, climatology)` | `(...)` | ensemble-mean anomaly cosine against an explicit reference |
| `normalized_innovation_squared(predicted_observations, observations, noise_cov, normalize=False)` | `(...)` | innovation Mahalanobis square; optionally divided by observation dimension |
| `variogram_score(ensemble, truth, p=0.5, pairs=None, weights=None)` | `(...)` | weighted mean squared spatial-increment discrepancy |

`crps(..., fair=True)` uses $N(N-1)$ instead of $N^2$ in the second term: it is unbiased for the CRPS of the distribution the members are drawn from, so ensembles of different sizes compare fairly (Ferro 2014).

For iid truth and members from the same law with finite variance, the $(N+1)/N$ factor in `spread_skill_ratio` makes its population-moment ratio 1 at every $N$ (Fortin et al. 2014).
An estimate from a finite scoring window fluctuates around that calibration target.
Zero aggregate mean squared error makes the ratio undefined; an eager call raises rather than returning NaN or inf.
Below 1 means under-dispersed, above 1 over-dispersed.
Exchangeable truth and members give a flat `rank_histogram` in expectation.
A flat histogram alone does not establish forecast calibration.
U-shaped, dome-shaped, and sloped histograms can indicate under-dispersion, over-dispersion, and bias, respectively.

`energy_score` needs $O(N^2 D)$ memory per leading index.

## Additional diagnostics and scoring contracts

`anomaly_correlation(ensemble, truth, climatology)` returns the cosine between the ensemble-mean anomaly and truth anomaly over the state axis.
The climatology is an explicit finite `(D,)` reference, normally estimated from independent training or climatology data; it is never inferred from the scored truth.
This is not a Pearson correlation that recenters each spatial field.
Zero anomaly norms make ACC undefined: an eager call raises, while invalid traced values follow the library's normal NaN propagation policy.

`normalized_innovation_squared(predicted_observations, observations, noise_cov, normalize=False)` returns the innovation quadratic form using the sample covariance with denominator `N - 1`, plus the supplied observation-error covariance.
Inputs have shapes `(..., N, p)`, `(..., p)`, and `(p, p)`; the result has shape `(...)`.
Use forecast observation means, including a nonzero noise mean when appropriate, not samples with observation noise already added.
`noise_cov` may be positive semidefinite, but the resulting innovation covariance must be positive definite.
No jitter or pseudoinverse is silently introduced.
`normalize=True` divides by `p`.
The chi-square reference requires exact Gaussian predictive moments and pre-assimilation innovations; it does not hold automatically for finite-ensemble estimates or analysis residuals reusing the same observation.
This diagnostic uses dense observation-space covariance algebra; use explicitly chosen observation subsets when a full covariance calculation is too expensive.

`rank_histogram(..., tie_method="average")` spreads each tied case uniformly over all admissible ranks.
This is deterministic expected tie handling, not extra randomization.
The existing default `tie_method="strict"` retains the original counts of members strictly below truth.
Tie handling is a static option under `jit`.

`energy_score(..., fair=True)` uses `N(N - 1)` for the pairwise term, matching the fair CRPS convention and requiring at least two members.
The default empirical-distribution score is unchanged.
Unbiasedness of the fair estimator assumes iid members from the forecast law, independently of the verifying truth; dependence among transformed ensemble members is not removed by the correction.

`variogram_score(ensemble, truth, p=0.5, pairs=None, weights=None)` measures spatial increment discrepancies following [Scheuerer and Hamill (2015)](https://doi.org/10.1175/MWR-D-14-00269.1).
For selected coordinate pairs `(i, j)`, it computes the weighted mean of `(abs(truth_i - truth_j)**p - mean_n abs(x_ni - x_nj)**p)**2`.
Weights must be nonnegative with positive sum, and pairs and weights must be fixed independently of the realized forecast and truth when interpreting this as a proper score.
The normalized weighted mean is the library's convention; the unnormalized sum differs by the total pair weight.
The default uses all unordered distinct pairs and requires `D >= 2`.
Explicit integer pairs `(P, 2)` and weights `(P,)` allow fixed local edges without allocating all state pairs.
Memory is `O(N P)` per leading index; large spatial domains should supply a local pair list.
The exponent `p` is a positive finite scalar; derivatives at coincident increments use a declared zero convention because fractional powers are nonsmooth there.
Variogram scores cannot detect a spatially uniform shift of the forecast, and should accompany marginal accuracy and calibration diagnostics.
The ensemble estimate retains finite-member effects; no fair correction is claimed for this initial variogram implementation.

## Evaluation practice

All per-case metrics already accept extra leading axes, including `(initialization, lead, N, D)` forecast ensembles, without a separate lead-time scoring framework.
Aggregate over the intended scoring window or initialization axis explicitly.
For aggregate diagnostics such as SSR and rank histograms, use `vmap` over lead if a separate diagnostic is needed for each lead.
Spatial subsets, observed versus unobserved coordinates, and local energy scores can be evaluated by slicing the same arrays.
Paired confidence intervals across independent data seeds and forecast/setup/analysis timing breakdowns belong in consuming experiments.
Warm up compiled functions and synchronize device work when measuring those phases; keep evaluation costs separate from filter-cycle costs.

```python
import jax
import jax.numpy as jnp
import jax_da as jd

ensemble = jax.random.normal(jax.random.PRNGKey(0), (2, 6, 4))
truth = jax.random.normal(jax.random.PRNGKey(1), (2, 4))
acc = jd.metrics.anomaly_correlation(ensemble, truth, climatology=jnp.zeros(4))
fair_energy = jd.metrics.energy_score(ensemble, truth, fair=True)

# Nearest-neighbor pairs on a ring keep the pair list linear in state dimension.
sites = jnp.arange(4)
pairs = jnp.stack([sites, (sites + 1) % 4], axis=-1)
spatial_score = jd.metrics.variogram_score(ensemble, truth, pairs=pairs)
rank_counts = jd.metrics.rank_histogram(ensemble, truth, tie_method="average")

observation = jd.Additive(jd.Selector(4, (0, 2)),
                         jd.Gaussian.isotropic(2, 0.5, loc=0.2))
observed = observation.sample(jax.random.PRNGKey(2), truth)
nis = jd.metrics.normalized_innovation_squared(
    observation.mean(ensemble), observed, observation.noise.cov(), normalize=True)
```

## Related implementation conventions

The inspection of [flow-da](https://github.com/hchen19/flow-da/tree/7e4d4de70efe9aec5e133603a9e854422c7ddb61/src/evaluation) motivated ACC, NIS, and optional tie handling.
Its spread is the mean of pointwise population standard deviations; this library retains the RMS of pointwise sample standard deviations.
Its default SSR uses population variance without the finite-member correction used here.
These are different conventions, so similarly named summaries cannot be compared without reconciling their definitions.
Unlike that implementation, ACC here requires an external climatology, NIS has no implicit regularization or singular fallback, and all numerical scores remain JAX functions.
The mathematical definitions were implemented independently; no source dependency on `flow-da` is introduced.
