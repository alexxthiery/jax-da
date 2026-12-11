"""Ensemble analysis updates; forecasting and cycling stay with the caller.

See docs/assimilation.md for conventions and Hunt et al. (2007),
doi:10.1016/j.physd.2006.11.008, for the symmetric ensemble transform.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import cho_factor, cho_solve

from jax_da._validation import check_finite, check_positive, is_concrete, real_array as _real
from jax_da.conditional import Additive
from jax_da.laws import Gaussian
from jax_da.maps import Linear, Selector


def _state_taper(taper, dimension, dtype):
    taper = _real(taper, "covariance_taper")
    if taper.shape != (dimension, dimension):
        raise ValueError(f"covariance_taper must have shape ({dimension}, {dimension})")
    if is_concrete(taper):
        array = np.asarray(taper)
        tolerance = 100 * np.finfo(array.dtype).eps
        if not np.allclose(array, array.T, rtol=0, atol=tolerance):
            raise ValueError("covariance_taper must be symmetric")
        if not np.allclose(np.diag(array), 1, rtol=0, atol=tolerance):
            raise ValueError("covariance_taper must have unit diagonal")
        if np.linalg.eigvalsh((array + array.T) / 2).min() < -dimension * tolerance:
            raise ValueError("covariance_taper must be positive semidefinite")
    return ((taper + taper.T) / 2).astype(dtype)


def _prepare(forecast, y, observation, inflation):
    forecast, y = _real(forecast, "forecast"), _real(y, "y")
    inflation = _real(inflation, "inflation")
    if forecast.ndim != 2 or forecast.shape[0] < 2 or forecast.shape[1] < 1:
        raise ValueError("forecast must have shape (N, D) with N >= 2 and D >= 1")
    if not isinstance(observation, Additive) or not isinstance(observation.noise, Gaussian):
        raise ValueError("observation must be Additive with Gaussian noise")
    if forecast.shape[1] != observation.in_dim:
        raise ValueError(f"forecast state dimension must be {observation.in_dim}")
    if y.shape != (observation.dim,):
        raise ValueError(f"y must have shape ({observation.dim},), got {y.shape}")
    # Tree rebuilds bypass constructor validation. Check parameters before
    # LETKF can take an all-empty-neighborhood shortcut.
    noise = observation.noise
    location = _real(noise.loc, "observation.noise.loc")
    if location.shape != (observation.dim,):
        raise ValueError("observation.noise.loc must have shape (p,)")
    if noise.scale_tril is None:
        scale = _real(noise.std, "observation.noise.std")
        if scale.shape != (observation.dim,):
            raise ValueError("observation.noise.std must have shape (p,)")
        check_positive(scale, "observation.noise.std")
    else:
        scale = _real(noise._lower, "observation.noise.scale_tril")
        if scale.shape != (observation.dim, observation.dim):
            raise ValueError("observation.noise.scale_tril must have shape (p, p)")
        check_positive(jnp.diag(scale), "observation.noise.scale_tril diagonal")
    if inflation.ndim != 0:
        raise ValueError("inflation must be a positive finite scalar anomaly multiplier")
    check_positive(inflation, "inflation")
    inflation = inflation.astype(forecast.dtype)
    mean = forecast.mean(0)
    # This equivalent form preserves the input bit for bit when inflation == 1.
    forecast = forecast + (inflation - 1) * (forecast - mean)
    predicted = _real(observation.mean(forecast), "observation mean")
    if predicted.shape != (forecast.shape[0], observation.dim):
        raise ValueError("observation mean must have shape (N, p)")
    dtype = jnp.result_type(forecast, y, predicted, scale)
    forecast, mean = forecast.astype(dtype), mean.astype(dtype)
    predicted, y = predicted.astype(dtype), y.astype(dtype)
    return forecast, mean, forecast - mean, predicted, predicted - predicted.mean(0), y - predicted.mean(0)


@jax.custom_jvp
def _symmetric_inverse_sqrt(matrix):
    values, vectors = jnp.linalg.eigh(matrix)
    return (vectors * jax.lax.rsqrt(values)) @ vectors.T


@_symmetric_inverse_sqrt.defjvp
def _inverse_sqrt_jvp(primals, tangents):
    (matrix,), (tangent,) = primals, tangents
    values, vectors = jnp.linalg.eigh(matrix)
    roots = jnp.sqrt(values)
    inverse_sqrt = (vectors / roots) @ vectors.T
    # The divided difference of t^(-1/2) has this nonsingular form even at
    # repeated eigenvalues; differentiating eigenvectors directly gives NaN.
    denominator = roots[:, None] * roots[None, :] * (roots[:, None] + roots[None, :])
    tangent = (tangent + tangent.T) / 2
    derivative = -vectors @ ((vectors.T @ tangent @ vectors) / denominator) @ vectors.T
    return inverse_sqrt, derivative


def _transform(anomalies, precision_y, precision_innovation):
    n = anomalies.shape[0]
    system = (n - 1) * jnp.eye(n, dtype=anomalies.dtype) + anomalies @ precision_y
    system = (system + system.T) / 2
    mean_weights = cho_solve(cho_factor(system, lower=True), anomalies @ precision_innovation)
    transform = jnp.sqrt(n - 1.0) * _symmetric_inverse_sqrt(system)
    return mean_weights, transform


def _checked_result(result):
    check_finite(result, "analysis (check conditioning and observation parameters)")
    return result


def enkf(forecast: Array, y: Array, observation, key: Array, *, inflation=1.0,
         covariance_taper=None) -> Array:
    """Stochastic EnKF analysis with independent perturbed observations.

    Args:
        forecast: Ensemble, shape (N, D), N >= 2.
        y: Observation, shape (p,).
        observation: Additive conditional law with Gaussian noise.
        key: Key for independent zero-mean observation perturbations.
        inflation: Positive scalar multiplying forecast anomalies before prediction.
        covariance_taper: Optional PSD correlation taper, shape (D, D), for
            Linear or Selector observation maps. Tapers the state covariance
            used in both gain terms, rather than tapering the resulting gain.

    Returns:
        Analysis ensemble, shape (N, D). Use vmap for replicated ensembles.
    """
    f, _, x, prediction, z, _ = _prepare(forecast, y, observation, inflation)
    if covariance_taper is None:
        cross = x.T @ z / (f.shape[0] - 1)
        observation_cov = z.T @ z / (f.shape[0] - 1)
    else:
        if not isinstance(observation.map, (Linear, Selector)):
            raise ValueError("covariance_taper requires a Linear or Selector observation map; "
                             "use LETKF observation localization for nonlinear maps")
        taper = _state_taper(covariance_taper, f.shape[1], f.dtype)
        localized = taper * (x.T @ x / (f.shape[0] - 1))
        matrix = observation.map.matrix
        cross = localized @ matrix.T
        observation_cov = matrix @ cross
    system = observation_cov + observation.noise.cov()
    gain = cho_solve(cho_factor(system, lower=True), cross.T).T
    # Draw centered errors directly: adding and subtracting a large noise
    # location can erase perturbations. Match the analysis precision explicitly.
    noise = observation.noise
    draws = jax.random.normal(key, prediction.shape, dtype=f.dtype)
    perturbations = draws * noise.std if noise.scale_tril is None else draws @ noise._lower.T
    return _checked_result(f + ((jnp.asarray(y) - prediction) + perturbations) @ gain.T)


def etkf(forecast: Array, y: Array, observation, *, inflation=1.0) -> Array:
    """Symmetric ensemble transform Kalman analysis (Hunt et al., 2007).

    Args:
        forecast: Ensemble, shape (N, D), N >= 2.
        y: Observation, shape (p,).
        observation: Additive conditional law with Gaussian noise.
        inflation: Positive scalar multiplying forecast anomalies before prediction.

    Returns:
        Analysis ensemble, shape (N, D), with a symmetric ensemble-space transform.
    """
    _, mean, x, _, z, innovation = _prepare(forecast, y, observation, inflation)
    noise = observation.noise
    if noise.scale_tril is None:
        precision_y = z.T / noise.std[:, None] ** 2
        precision_innovation = innovation / noise.std ** 2
    else:
        chol = cho_factor(noise.cov(), lower=True)
        precision_y = cho_solve(chol, z.T)
        precision_innovation = cho_solve(chol, innovation)
    weights, transform = _transform(z, precision_y, precision_innovation)
    return _checked_result(mean + weights @ x + transform @ x)


def letkf(forecast: Array, y: Array, observation, localization: Array, *, inflation=1.0,
          observation_indices=None) -> Array:
    """Local ETKF with caller-supplied observation precision weights.

    Zero weights omit observations. Correlated errors use the active marginal
    covariance before tapering, not a block of the global precision. Compact
    neighborhoods avoid visiting every observation in each local analysis.

    Args:
        forecast: Ensemble, shape (N, D), N >= 2.
        y: Observation, shape (p,).
        observation: Additive conditional law with Gaussian noise.
        localization: Weights in [0, 1], shape (D, p), or (D, L) with indices.
        inflation: Positive scalar multiplying forecast anomalies before prediction.
        observation_indices: Optional integer indices, shape (D, L). Index -1
            pads shorter neighborhoods and must have weight zero. Valid indices
            must be distinct within each row. Build outside jit with localization.compact.

    Returns:
        Analysis ensemble, shape (N, D). An empty neighborhood retains the
        corresponding inflated forecast column exactly.
    """
    f, mean, x, _, z, innovation = _prepare(forecast, y, observation, inflation)
    localization = _real(localization, "localization", allow_bool=True)
    if observation_indices is None:
        if localization.shape != (f.shape[1], observation.dim):
            raise ValueError(f"localization must have shape ({f.shape[1]}, {observation.dim})")
        observation_indices = jnp.broadcast_to(jnp.arange(observation.dim), localization.shape)
    else:
        try:
            observation_indices = jnp.asarray(observation_indices)
        except (TypeError, ValueError) as error:
            raise ValueError("observation_indices must be integer indices") from error
        if not jnp.issubdtype(observation_indices.dtype, jnp.integer):
            raise ValueError("observation_indices must be integer indices")
        if (localization.ndim != 2 or localization.shape[0] != f.shape[1]
                or localization.shape[1] < 1 or observation_indices.shape != localization.shape):
            raise ValueError("observation_indices and localization must have matching shape (D, L), L >= 1")
        if is_concrete(observation_indices):
            indices = np.asarray(observation_indices)
            if np.any((indices < -1) | (indices >= observation.dim)):
                raise ValueError("observation_indices must be -1 or valid observation indices")
            if any(len(set(row[row >= 0])) != np.count_nonzero(row >= 0) for row in indices):
                raise ValueError("observation_indices within each row must be distinct")
            if is_concrete(localization) and np.any((indices == -1) & (np.asarray(localization) != 0)):
                raise ValueError("observation_indices padding -1 must have zero localization weight")
    if is_concrete(localization) and np.any((np.asarray(localization) < 0) | (np.asarray(localization) > 1)):
        raise ValueError("localization weights must lie in [0, 1]")
    localization = localization.astype(f.dtype)
    noise = observation.noise
    covariance = None if noise.scale_tril is None else noise.cov()

    def column(inputs):
        values, anomalies, center, w, indices = inputs
        indices = jnp.maximum(indices, 0)
        local_z, local_innovation = z[:, indices], innovation[indices]

        def update(_):
            if covariance is None:
                precision = w / noise.std[indices] ** 2
                py, pi = precision[:, None] * local_z.T, precision * local_innovation
            else:
                active = w > 0
                # Inactive observations form an independent identity block. This
                # fixed-shape solve equals solving only the active marginal R_JJ.
                local_cov = covariance[indices[:, None], indices[None, :]]
                marginal = jnp.where(active[:, None] & active[None, :], local_cov, 0)
                marginal = marginal + jnp.diag((~active).astype(covariance.dtype))
                chol = cho_factor(marginal, lower=True)
                root = jnp.sqrt(w)
                py = root[:, None] * cho_solve(chol, root[:, None] * local_z.T)
                pi = root * cho_solve(chol, root * local_innovation)
            weights, transform = _transform(local_z, py, pi)
            return center + weights @ anomalies + transform @ anomalies

        return jax.lax.cond(jnp.any(w > 0), update, lambda _: values, operand=None)

    result = jax.lax.map(column, (f.T, x.T, mean, localization, observation_indices)).T
    return _checked_result(result)
