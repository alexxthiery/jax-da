"""Scores of an ensemble forecast against the truth.

Conventions: an ensemble has shape ``(..., N, D)`` and the truth ``(..., D)``,
where ``...`` is usually time. Per-time scores return shape ``(...)``;
average them over the window you care about. Calibration summaries
(``spread_skill_ratio``, ``rank_histogram``) aggregate over all leading axes.
All functions are pure JAX and trace under ``jit`` and ``vmap``.
"""

import math

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import solve_triangular
from jax.scipy.stats import norm

from jax_da._validation import check_finite, check_positive, check_static_bool, is_concrete, real_array


def _ensemble_array(ensemble):
    ensemble = real_array(ensemble, "ensemble")
    if ensemble.ndim < 2:
        raise ValueError(f"Expected ensemble (..., N, D), got {ensemble.shape}")
    if ensemble.shape[-2] < 1 or ensemble.shape[-1] < 1:
        raise ValueError("ensemble must have positive member and state dimensions")
    return ensemble


def _real_inputs(ensemble, truth):
    ensemble, truth = _ensemble_array(ensemble), real_array(truth, "truth")
    if ensemble.shape[:-2] + ensemble.shape[-1:] != truth.shape:
        raise ValueError(
            f"Expected ensemble (..., N, D) and truth (..., D) with matching ... and D, "
            f"got {tuple(ensemble.shape)} and {tuple(truth.shape)}.")
    return ensemble, truth


def rmse(ensemble: Array, truth: Array) -> Array:
    """Root mean square error of the ensemble mean over components, shape ``(...)``."""
    ensemble, truth = _real_inputs(ensemble, truth)
    return jnp.sqrt(jnp.mean((ensemble.mean(-2) - truth) ** 2, axis=-1))


def _require_two_members(ensemble: Array) -> None:
    # The unbiased (ddof=1) variance of a single member is NaN.
    if ensemble.ndim < 2 or ensemble.shape[-2] < 2:
        raise ValueError(f"Expected ensemble (..., N, D) with N >= 2, got {tuple(ensemble.shape)}.")


def _norm(diff: Array) -> Array:
    """Euclidean norm over the last axis, with gradient 0 instead of NaN where it is zero."""
    squared = jnp.sum(diff ** 2, axis=-1)
    return jnp.where(squared > 0, jnp.sqrt(jnp.where(squared > 0, squared, 1.0)), 0.0)


def spread(ensemble: Array) -> Array:
    """``sqrt(mean_d Var_n x)`` with the unbiased (``ddof=1``) variance, shape ``(...)``."""
    ensemble = _ensemble_array(ensemble)
    _require_two_members(ensemble)
    return jnp.sqrt(jnp.mean(jnp.var(ensemble, axis=-2, ddof=1), axis=-1))


def crps(ensemble: Array, truth: Array, fair: bool = False) -> Array:
    """Continuous ranked probability score, averaged over components, shape ``(...)``.

    ``CRPS = E|X - y| - 1/2 E|X - X'|`` for ensemble members ``X, X'``. The
    default treats the ensemble as the forecast distribution; ``fair=True``
    divides the second term by ``N (N - 1)`` instead of ``N**2``, giving an
    unbiased estimate of the CRPS of the distribution the members are drawn
    from (Ferro 2014), so ensembles of different sizes compare fairly.
    Computed in ``O(N log N)`` by sorting.
    """
    ensemble, truth = _real_inputs(ensemble, truth)
    check_static_bool(fair, "fair")
    n = ensemble.shape[-2]
    if fair and n < 2:
        raise ValueError(f"fair CRPS needs at least two members, got N = {n}")
    term1 = jnp.mean(jnp.abs(ensemble - truth[..., None, :]), axis=-2)
    # sum_{i,j} |x_i - x_j| = 2 sum_k (2k - n - 1) x_(k) for sorted members x_(1..n).
    weights = (2 * jnp.arange(1, n + 1) - n - 1).astype(ensemble.dtype)
    pair_sum = 2 * jnp.einsum("k,...kd->...d", weights, jnp.sort(ensemble, axis=-2))
    term2 = pair_sum / (2 * n * (n - 1) if fair else 2 * n * n)
    return jnp.mean(term1 - term2, axis=-1)


def crps_gaussian(mean: Array, std: Array, truth: Array) -> Array:
    """Closed-form CRPS of independent Gaussian forecasts, averaged over components, shape ``(...)``.

    ``CRPS(N(mu, s^2), y) = s [z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)]`` with
    ``z = (y - mu) / s`` (Gneiting et al. 2005).
    """
    mean, std, truth = (real_array(x, name) for x, name in
                        ((mean, "mean"), (std, "std"), (truth, "truth")))
    if not (jnp.shape(mean) == jnp.shape(std) == jnp.shape(truth)):
        raise ValueError(f"mean, std, and truth must have the same shape, got "
                         f"{jnp.shape(mean)}, {jnp.shape(std)}, {jnp.shape(truth)}")
    if mean.ndim < 1 or mean.shape[-1] < 1:
        raise ValueError("mean, std, and truth must have a positive state dimension")
    check_positive(std, "std")
    z = (truth - mean) / std
    per = std * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))
    return jnp.mean(per, axis=-1)


def energy_score(ensemble: Array, truth: Array, fair: bool = False) -> Array:
    """Energy score ``E||X - y|| - 1/2 E||X - X'||``, shape ``(...)``.

    The multivariate generalization of CRPS (Gneiting and Raftery 2007);
    it equals CRPS when ``D = 1``. With fair=True, exclude self-pairs and use
    N(N - 1), matching fair CRPS for iid members. The flag is static under jit.
    Memory is ``O(N^2 D)`` per leading index.
    """
    ensemble, truth = _real_inputs(ensemble, truth)
    check_static_bool(fair, "fair")
    if fair:
        _require_two_members(ensemble)
    # The pairwise diagonal is exactly zero, and so is a member equal to the truth: _norm keeps grad finite there.
    term1 = _norm(ensemble - truth[..., None, :]).mean(-1)
    n = ensemble.shape[-2]
    denominator = n * (n - 1) if fair else n * n
    term2 = _norm(ensemble[..., :, None, :] - ensemble[..., None, :, :]).sum((-1, -2)) / denominator
    return term1 - 0.5 * term2


def coverage(ensemble: Array, truth: Array, level: float = 0.9) -> Array:
    """Fraction of components inside the central ``level`` interval of the ensemble, shape ``(...)``.

    Interval bounds are the empirical ``(1 - level) / 2`` and ``(1 + level) / 2``
    quantiles of the members, with linear interpolation.
    """
    ensemble, truth = _real_inputs(ensemble, truth)
    level = real_array(level, "level")
    if level.ndim != 0:
        raise ValueError("level must be a scalar in (0, 1)")
    if is_concrete(level) and not 0 < level < 1:
        raise ValueError(f"level must lie in (0, 1), got {level}")
    lower = jnp.quantile(ensemble, (1 - level) / 2, axis=-2)
    upper = jnp.quantile(ensemble, (1 + level) / 2, axis=-2)
    return jnp.mean((truth >= lower) & (truth <= upper), axis=-1)


def spread_skill_ratio(ensemble: Array, truth: Array) -> Array:
    """``sqrt((N + 1) / N * mean Var_n x / mean (mean_n x - y)^2)``, aggregated over all leading axes.

    Variance uses ``ddof=1``. With the ``(N + 1) / N`` factor a calibrated
    ensemble (truth and iid members from the same law) has population ratio 1
    for every ``N`` (Fortin et al. 2014); a finite scoring window fluctuates.
    Zero mean squared error makes the ratio undefined and raises eagerly.
    Below 1: under-dispersed; above 1: over-dispersed.
    """
    ensemble, truth = _real_inputs(ensemble, truth)
    _require_two_members(ensemble)
    n = ensemble.shape[-2]
    var = jnp.mean(jnp.var(ensemble, axis=-2, ddof=1))
    mse = jnp.mean((ensemble.mean(-2) - truth) ** 2)
    check_finite(mse, "spread_skill_ratio mean squared error")
    if is_concrete(mse) and float(mse) == 0:
        raise ValueError("spread_skill_ratio is undefined for zero mean squared error")
    result = jnp.sqrt((n + 1) / n * var / mse)
    check_finite(result, "spread_skill_ratio")
    return result


def rank_histogram(ensemble: Array, truth: Array, tie_method: str = "strict") -> Array:
    """Counts of the truth's rank among the members, shape ``(N + 1,)``, over all leading axes and components.

    Rank ``k`` means ``k`` members lie strictly below the truth. A calibrated
    ensemble gives a flat histogram; U-shaped means under-dispersed, dome-shaped
    over-dispersed, sloped biased. Ties have probability zero for continuous
    ensembles. Default strict handling counts ties as "not below". With the
    static option tie_method="average", each case contributes equal mass to
    all admissible ranks; counts are then floating point.
    """
    ensemble, truth = _real_inputs(ensemble, truth)
    if tie_method not in ("strict", "average"):
        raise ValueError("tie_method must be 'strict' or 'average'")
    n = ensemble.shape[-2]
    ranks = jnp.sum(ensemble < truth[..., None, :], axis=-2)
    if tie_method == "strict":
        return jnp.bincount(ranks.ravel(), length=n + 1)
    tied = jnp.sum(ensemble == truth[..., None, :], axis=-2)
    mass = 1.0 / (tied + 1)
    # Range additions avoid allocating a (number_of_cases, N+1) indicator array.
    changes = jnp.zeros(n + 2, dtype=mass.dtype)
    changes = changes.at[ranks.ravel()].add(mass.ravel())
    changes = changes.at[(ranks + tied + 1).ravel()].add(-mass.ravel())
    return jnp.cumsum(changes)[:-1]


def anomaly_correlation(ensemble: Array, truth: Array, climatology: Array) -> Array:
    """Anomaly cosine over state coordinates, with an explicit external climatology.

    Args:
        ensemble: Forecast or analysis ensemble, shape (..., N, D).
        truth: Verifying states, shape (..., D).
        climatology: Reference mean, shape (D,), normally from independent data.

    Returns:
        Pattern correlations, shape (...,). Raises outside jit when an anomaly
        norm is zero; this case is mathematically undefined, not perfect skill.
    """
    ensemble, truth = _real_inputs(ensemble, truth)
    climatology = real_array(climatology, "climatology")
    if climatology.shape != (ensemble.shape[-1],):
        raise ValueError(f"climatology must have shape ({ensemble.shape[-1]},)")
    forecast_anomaly, truth_anomaly = ensemble.mean(-2) - climatology, truth - climatology
    denominator = _norm(forecast_anomaly) * _norm(truth_anomaly)
    check_finite(denominator, "anomaly norm")
    if is_concrete(denominator) and np.any(np.asarray(denominator) == 0):
        raise ValueError("anomaly correlation is undefined for a zero anomaly norm")
    return jnp.clip(jnp.sum(forecast_anomaly * truth_anomaly, axis=-1) / denominator, -1., 1.)


def normalized_innovation_squared(predicted_observations: Array, observations: Array,
                                  noise_cov: Array, normalize: bool = False) -> Array:
    """Observation-space innovation quadratic form using forecast sample moments.

    Args:
        predicted_observations: Memberwise observation means, shape (..., N, p),
            N >= 2. Include any nonzero observation-noise mean exactly once.
        observations: Observed values, shape (..., p).
        noise_cov: Observation-error covariance, shape (p, p), symmetric PSD.
        normalize: Static flag; divide the quadratic form by p when true.

    Returns:
        NIS values, shape (...,). The total innovation covariance must be positive
        definite; no regularization or pseudoinverse is supplied implicitly.
    """
    predicted, observed = _real_inputs(predicted_observations, observations)
    check_static_bool(normalize, "normalize")
    _require_two_members(predicted)
    noise_cov = real_array(noise_cov, "noise_cov")
    p = predicted.shape[-1]
    if noise_cov.shape != (p, p):
        raise ValueError(f"noise_cov must have shape ({p}, {p})")
    if is_concrete(noise_cov):
        covariance = np.asarray(noise_cov)
        tolerance = 100 * p * np.finfo(covariance.dtype).eps * np.abs(covariance).max()
        if not np.allclose(covariance, covariance.T, rtol=0, atol=tolerance):
            raise ValueError("noise_cov must be symmetric")
        if np.linalg.eigvalsh((covariance + covariance.T) / 2).min() < -tolerance:
            raise ValueError("noise_cov must be positive semidefinite")
    dtype = jnp.result_type(predicted, observed, noise_cov)
    predicted, observed, noise_cov = predicted.astype(dtype), observed.astype(dtype), noise_cov.astype(dtype)
    mean = predicted.mean(-2)
    anomalies = predicted - mean[..., None, :]
    covariance = jnp.einsum("...ni,...nj->...ij", anomalies, anomalies) / (predicted.shape[-2] - 1)
    covariance = covariance + (noise_cov + noise_cov.T) / 2
    factor = jnp.linalg.cholesky((covariance + jnp.swapaxes(covariance, -1, -2)) / 2)
    check_finite(factor, "innovation covariance Cholesky factor (must be positive definite)")
    whitened = solve_triangular(factor, (observed - mean)[..., None], lower=True)[..., 0]
    result = jnp.sum(whitened ** 2, axis=-1) / (p if normalize else 1)
    check_finite(result, "normalized innovation squared")
    return result


def _absolute_power(increments, p):
    absolute = jnp.abs(increments)
    # Exact values with an explicit zero derivative convention at the fractional
    # power's nondifferentiable origin, avoiding an inactive 0**(p-1) infinity.
    return jnp.where(absolute > 0, jnp.where(absolute > 0, absolute, 1.) ** p, 0.)


def variogram_score(ensemble: Array, truth: Array, p=0.5, pairs=None, weights=None) -> Array:
    """Weighted mean squared spatial-increment discrepancy (Scheuerer & Hamill, 2015).

    Args:
        ensemble: Ensemble, shape (..., N, D).
        truth: Verifying states, shape (..., D).
        p: Positive finite scalar increment exponent, typically 0.5, 1, or 2.
        pairs: Integer coordinate pairs, shape (P, 2). Defaults to all unordered
            distinct pairs. Explicit local pairs avoid quadratic state storage.
        weights: Nonnegative pair weights, shape (P,), with positive sum; defaults
            to uniform weights. Fix pairs and weights independently of outcomes.

    Returns:
        Scores of shape (...,), normalized by total pair weight. Memory O(N P)
        per leading index. Common spatial shifts are invisible to this score;
        combine it with marginal scores. Zero increments use zero derivatives.
    """
    ensemble, truth = _real_inputs(ensemble, truth)
    p = real_array(p, "p")
    if p.ndim != 0:
        raise ValueError("p must be a positive finite scalar")
    check_positive(p, "p")
    d = ensemble.shape[-1]
    if pairs is None:
        if d < 2:
            raise ValueError("variogram_score needs at least two state coordinates")
        pairs = jnp.asarray(np.stack(np.triu_indices(d, 1), axis=-1))
    else:
        try:
            pairs = jnp.asarray(pairs)
        except (TypeError, ValueError) as error:
            raise ValueError("pairs must be integer coordinate indices") from error
        if not jnp.issubdtype(pairs.dtype, jnp.integer):
            raise ValueError("pairs must be integer coordinate indices")
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.shape[0] < 1:
            raise ValueError("pairs must have shape (P, 2), P >= 1")
        if is_concrete(pairs):
            indices = np.asarray(pairs)
            if np.any((indices < 0) | (indices >= d)):
                raise ValueError("pairs must contain valid state coordinate indices")
            if np.any(indices[:, 0] == indices[:, 1]):
                raise ValueError("pairs must select distinct coordinates within each pair")
    if weights is None:
        weights = jnp.ones(pairs.shape[0], dtype=ensemble.dtype)
    else:
        weights = real_array(weights, "weights", allow_bool=True)
        if weights.shape != (pairs.shape[0],):
            raise ValueError(f"weights must have shape ({pairs.shape[0]},)")
        if is_concrete(weights) and (np.any(np.asarray(weights) < 0) or float(weights.sum()) <= 0):
            raise ValueError("weights must be nonnegative with positive sum")
    i, j = pairs[:, 0], pairs[:, 1]
    predicted = _absolute_power(ensemble[..., i] - ensemble[..., j], p).mean(-2)
    realized = _absolute_power(truth[..., i] - truth[..., j], p)
    result = jnp.sum(weights * (realized - predicted) ** 2, axis=-1) / weights.sum()
    check_finite(result, "variogram score")
    return result
