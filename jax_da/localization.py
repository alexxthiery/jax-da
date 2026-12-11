"""Distance weights and compact observation neighborhoods, independent of a filter.

Gaspari-Cohn: doi:10.1002/qj.49712555417. Here cutoff is the full support
distance, twice the half-width in the original piecewise polynomial.
"""

import jax.numpy as jnp
import numpy as np

from jax_da._validation import check_positive, is_concrete, real_array


def _distance_inputs(distances, cutoff):
    distances, cutoff = real_array(distances, "distances"), real_array(cutoff, "cutoff")
    if cutoff.ndim != 0:
        raise ValueError("cutoff must be a positive finite scalar full support distance")
    check_positive(cutoff, "cutoff")
    if is_concrete(distances) and np.any(np.asarray(distances) < 0):
        raise ValueError("distances must be nonnegative")
    return distances, cutoff


def hard_cutoff(distances, cutoff):
    """Return 0/1 weights for distances <= cutoff, preserving the input shape.

    Args:
        distances: Finite nonnegative distances, any shape.
        cutoff: Positive scalar maximum included distance, in the same units.

    Returns:
        Floating weights with the same shape as distances. Traces under jit.
    """
    distances, cutoff = _distance_inputs(distances, cutoff)
    return (distances <= cutoff).astype(jnp.result_type(distances, cutoff, 1.0))


def gaspari_cohn(distances, cutoff):
    """Gaspari-Cohn weights, zero at and beyond the full support distance.

    Args:
        distances: Finite nonnegative distances, any shape.
        cutoff: Positive scalar full support distance, in the same units.

    Returns:
        Weights in [0, 1], same shape as distances. At cutoff / 2 the weight
        is 5/24. Supports jit, vmap, and differentiation of the smooth taper.
    """
    distances, cutoff = _distance_inputs(distances, cutoff)
    # Bound inactive polynomial evaluation and avoid division by zero in the
    # inactive outer branch. Both matter for finite gradients under jnp.where.
    r = jnp.minimum(2 * (distances / cutoff), 2.)
    inner = 1 + r ** 2 * (-5 / 3 + r * (5 / 8 + r * (1 / 2 - r / 4)))
    q = jnp.where(r < 1, 1., r)
    # Algebraically factored form avoids cancellation of O(1) terms near
    # support, where the true weight is O((2-q)^4), especially in float32.
    outer = (2 - q) ** 4 * (2 * q ** 2 + 4 * q - 1) / (24 * q)
    result = jnp.where(r < 1, inner, jnp.where(distances < cutoff, outer, 0.))
    return jnp.clip(result, 0., 1.)


def compact(weights):
    """Build padded observation indices and local weights outside jit.

    Args:
        weights: Concrete weights in [0, 1], shape (D, p), D and p positive.

    Returns:
        Pair (observation_indices, local_weights), each shape (D, L), where
        L is the largest active neighborhood size, or 1 when all are empty.
        Padding uses index -1 with weight zero. Sensor order is preserved.
        Pass these arrays to filters.letkf; rebuild when active topology changes.
    """
    weights = real_array(weights, "weights", allow_bool=True)
    if not is_concrete(weights):
        raise ValueError("compact must run outside jit on concrete weights")
    array = np.asarray(weights)
    if array.ndim != 2 or min(array.shape) < 1:
        raise ValueError("weights must have shape (D, p) with D and p positive")
    if np.any((array < 0) | (array > 1)):
        raise ValueError("weights must lie in [0, 1]")
    width = max(1, int(np.count_nonzero(array, axis=1).max()))
    indices = np.full((array.shape[0], width), -1, dtype=np.int32)
    local = np.zeros((array.shape[0], width), dtype=array.dtype)
    for j, row in enumerate(array):
        selected = np.flatnonzero(row > 0)
        indices[j, :len(selected)] = selected
        local[j, :len(selected)] = row[selected]
    return jnp.asarray(indices), jnp.asarray(local)
