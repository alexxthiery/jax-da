"""Internal validation: fail early and loud, without breaking JAX transformations.

Policy (see docs/design.md):

- shapes are always checked, including under ``jit`` (shapes are static);
- values (positivity, finiteness, symmetry, integer counts) are checked when
  concrete, that is outside ``jit``; inside ``jit`` they cannot be inspected;
- checks run in ``__post_init__``, which runs on construction only: JAX rebuilds
  (gradients, optimizer states, batched leaves) skip it (``jax_da.struct``);
- dimensions are read from trailing axes, so an object constructed inside
  ``vmap`` and returned batched keeps its dimensions.
"""

import jax
import jax.numpy as jnp
import numpy as np

_NUMERIC = (int, float, np.ndarray, np.generic, jax.Array)


def real_array(value, name, *, allow_bool=False):
    """Convert real inputs without silently dropping complex parts or promoting floats."""
    try:
        value = jnp.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain real numbers") from error
    numeric = jnp.issubdtype(value.dtype, jnp.number)
    if (not numeric and not (allow_bool and value.dtype == jnp.bool_)) or jnp.iscomplexobj(value):
        raise ValueError(f"{name} must contain real numbers")
    check_finite(value, name)
    if jnp.issubdtype(value.dtype, jnp.floating):
        return value
    return value.astype(jnp.result_type(value, 1.0))


def check_event_shape(x: jax.Array, event_shape: tuple[int, ...], name: str = "x") -> None:
    """Require the trailing axes of ``x`` to match one event.

    Leading batch axes are unrestricted, including axes of length zero.
    Only shape metadata is compared, so under ``jit`` the check runs while
    tracing and adds nothing to the compiled computation. It must not be
    skipped for tracers.

    Args:
        x: Array of shape ``batch_shape + event_shape``.
        event_shape: Expected trailing dimensions, e.g. ``(state_dim,)``.
        name: Argument name used in the error message.

    Raises:
        ValueError: If ``x`` has too few axes or its trailing axes differ.
    """
    n = len(event_shape)
    if x.ndim < n or tuple(x.shape[x.ndim - n:]) != tuple(event_shape):
        raise ValueError(
            f"Expected {name}.shape[-{len(event_shape)}:] == {tuple(event_shape)}, "
            f"got shape {tuple(x.shape)}."
        )


def is_numeric(value) -> bool:
    """A number or array, concrete or traced."""
    return isinstance(value, _NUMERIC)


def is_concrete(value) -> bool:
    """A number or array whose values Python can inspect: numeric and not a JAX tracer.

    Plain Python ints are concrete: ``StudentT(3, df=-1)`` must raise.
    """
    return is_numeric(value) and not isinstance(value, jax.core.Tracer)


def check_finite(value, name: str) -> None:
    """Raise if a concrete value contains NaN or inf."""
    if is_concrete(value) and not bool(np.all(np.isfinite(np.asarray(value)))):
        raise ValueError(f"{name} must be finite; it contains NaN or inf (shape {np.shape(value)})")


def check_positive(value, name: str) -> None:
    """Raise unless every entry of a concrete value is finite and positive."""
    if is_concrete(value):
        arr = np.asarray(value)
        if not (np.all(np.isfinite(arr)) and np.all(arr > 0)):
            raise ValueError(f"{name} must be positive and finite, got {value}")


def check_static_bool(value, name: str) -> None:
    """Require a boolean algorithm option, closed over or static under jit."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool; under jit use static_argnames or a closure")


def is_int(value) -> bool:
    """A Python or NumPy integer; ``bool`` is excluded although Python treats ``True`` as 1."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def check_positive_int(value, name: str) -> None:
    """Raise unless ``value`` is a positive integer: a size, a lag, or a loop count."""
    if not is_int(value) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def check_nonnegative_int(value, name: str) -> None:
    """Raise unless ``value`` is an integer ``>= 0``: a step count that may be zero."""
    if not is_int(value) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")


def per_component(obj, name: str, dim: int) -> None:
    """Normalize the parameter ``obj.<name>`` to shape ``(..., dim)`` and check its shape.

    A scalar is broadcast to ``(dim,)``, so a law's ``loc`` or ``scale`` always
    has the state's trailing shape; anything else must end in ``dim``. A
    length-1 vector for ``dim > 1`` is rejected rather than silently broadcast.
    ``dim`` itself must be a positive integer, so every law that calls this
    validates its dimension. Call it from ``__post_init__`` of a
    ``jax_da.struct.dataclass``.
    """
    check_positive_int(dim, "dim")
    value = real_array(getattr(obj, name), name)
    shape = np.shape(value)
    if shape == ():
        object.__setattr__(obj, name, jnp.broadcast_to(value, (dim,)))
    elif shape[-1] != dim:
        raise ValueError(f"{name} must be a scalar or have trailing shape ({dim},), got shape {shape}")
    else:
        object.__setattr__(obj, name, value)


def require_map(value, role: str) -> None:
    """Raise unless ``value`` is a map: a plain function gets a hint to wrap it with ``Function``."""
    from jax_da.protocols import Map

    if isinstance(value, Map):
        return
    if callable(value):
        raise ValueError(f"{role} must be a map with in_dim, dim, and __call__; wrap a plain "
                         f"function with jd.Function(fn, in_dim, dim)")
    raise ValueError(f"{role} must be a map with in_dim, dim, and __call__, got {type(value).__name__}; "
                     f"wrap a matrix with jd.Linear(matrix)")


def require_law(value, role: str) -> None:
    """Raise unless ``value`` is a law (``dim``, ``sample``, ``log_prob``), for example not an array of stds."""
    from jax_da.protocols import Law

    if not isinstance(value, Law):
        raise ValueError(f"{role} must be a law with dim, sample(key, shape), and log_prob(x), got "
                         f"{type(value).__name__}; for Gaussian noise use jd.Gaussian.isotropic(dim, std)")

