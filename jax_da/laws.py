"""Probability laws on R^d: initial laws, and the noise inside conditional laws.

Every law has a location ``loc`` (default 0) and:

- ``sample(key, shape=())`` returning draws of shape ``shape + (dim,)``;
- ``log_prob(x)`` mapping ``(..., dim)`` to ``(...)``;
- ``variance()`` (per component, shape ``(dim,)``) and ``cov()`` (``(dim, dim)``),
  which raise ``NotImplementedError`` when the second moment does not exist.

``loc`` is the mean for laws that have one (all but ``Cauchy``, where it is the
median). Heavy-tailed laws use the textbook ``scale`` parameter; ``with_std``
builds one with a given standard deviation, to compare against a Gaussian of
equal spread.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax_da import struct
from jax import Array
from jax.custom_derivatives import SymbolicZero
from jax.scipy.special import gammaln

from jax_da._validation import (
    check_event_shape,
    check_finite,
    check_positive,
    check_positive_int,
    is_concrete,
    per_component,
    real_array,
    require_law,
)


def _check_loc(law) -> None:
    per_component(law, "loc", law.dim)
    check_finite(law.loc, "loc")


@struct.dataclass
class Gaussian:
    """Gaussian with mean ``loc``, iid-scalar, diagonal, or full covariance.

    Build with ``Gaussian.isotropic``, ``Gaussian.diagonal``, or ``Gaussian.full``,
    each taking an optional ``loc``.
    For iid or diagonal noise ``scale_tril`` is None and ``std`` holds the
    per-component standard deviation (normalized to shape ``(dim,)``); for full
    covariance ``std`` is None and ``scale_tril`` is the Cholesky factor.

    Attributes:
        dim: Dimension.
        std: Per-component standard deviation, or None.
        scale_tril: Lower Cholesky factor of the covariance, ``(dim, dim)``, or None.
        loc: Mean; a scalar is broadcast to ``(dim,)``.
    """

    dim: int = struct.field(pytree_node=False)
    std: Array | None = None
    scale_tril: Array | None = None
    loc: Array = 0.0

    def __post_init__(self):
        if self.std is not None and self.scale_tril is not None:
            raise ValueError("Gaussian takes std or scale_tril, not both")
        if self.std is None and self.scale_tril is None:
            raise ValueError("Gaussian has neither std nor scale_tril; build it with "
                             "Gaussian.isotropic, diagonal, or full")
        if self.std is not None:
            per_component(self, "std", self.dim)
            check_positive(self.std, "std")
        if self.scale_tril is not None:
            check_positive_int(self.dim, "dim")
            if jnp.iscomplexobj(self.scale_tril):
                raise ValueError("scale_tril must contain real numbers")
            if np.shape(self.scale_tril)[-2:] != (self.dim, self.dim):
                raise ValueError(f"scale_tril must have trailing shape ({self.dim}, {self.dim}), "
                                 f"got {np.shape(self.scale_tril)}")
            if is_concrete(self.scale_tril):
                factor = np.asarray(self.scale_tril)
                if not np.all(np.isfinite(factor)):
                    raise ValueError("covariance must be finite and symmetric positive definite; "
                                     "its Cholesky factorization failed")
                if np.any(np.triu(factor, 1) != 0):
                    raise ValueError("scale_tril must be lower triangular (a Cholesky factor); "
                                     "build a full-covariance Gaussian with Gaussian.full(cov)")
                if np.any(np.diagonal(factor, axis1=-2, axis2=-1) <= 0):
                    raise ValueError("scale_tril must have a positive diagonal")
            object.__setattr__(self, "scale_tril", real_array(self.scale_tril, "scale_tril"))
        _check_loc(self)

    @classmethod
    def isotropic(cls, dim: int, std: float, loc=0.0) -> "Gaussian":
        if np.ndim(std) != 0:
            raise ValueError(f"isotropic std must be a scalar, got shape {np.shape(std)}; use Gaussian.diagonal")
        return cls(dim=dim, std=real_array(std, "std"), loc=loc)

    @classmethod
    def diagonal(cls, std: Array, loc=0.0) -> "Gaussian":
        if np.ndim(std) != 1:
            raise ValueError(f"diagonal std must be a vector of shape (d,), got shape {np.shape(std)}")
        std = real_array(std, "std")
        return cls(dim=int(std.shape[0]), std=std, loc=loc)

    @classmethod
    def full(cls, cov: Array, loc=0.0) -> "Gaussian":
        raw = jnp.asarray(cov)
        if jnp.iscomplexobj(raw):
            raise ValueError("cov must contain real numbers")
        # Round-off asymmetry of a computed covariance (A P A^T + Q) scales with the input precision.
        eps = float(jnp.finfo(raw.dtype).eps) if jnp.issubdtype(raw.dtype, jnp.floating) else 0.0
        cov = raw.astype(float)
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] < 1:
            raise ValueError(f"cov must be a square matrix, got shape {cov.shape}")
        if is_concrete(cov):
            c = np.asarray(cov)
            if not np.all(np.isfinite(c)):
                raise ValueError("cov must be finite and symmetric positive definite; it contains NaN or inf")
            if np.abs(c - c.T).max() > max(1e-8, 100 * eps) * np.abs(c).max():
                raise ValueError(f"cov must be symmetric; max |cov - cov.T| = {np.abs(c - c.T).max():.3g}")
        return cls(dim=int(cov.shape[0]), scale_tril=jnp.linalg.cholesky(cov), loc=loc)

    @property
    def _lower(self) -> Array:
        """``scale_tril`` with its upper triangle zeroed: a gradient step on a rebuilt model can fill it."""
        return jnp.tril(self.scale_tril)

    def sample(self, key: Array, shape: tuple[int, ...] = ()) -> Array:
        z = jax.random.normal(key, shape + (self.dim,))
        if self.scale_tril is None:
            return self.loc + self.std * z
        return self.loc + z @ self._lower.T

    def log_prob(self, x: Array) -> Array:
        return self.log_prob_parts(x).sum(-1)

    def log_prob_parts(self, x: Array) -> Array:
        """Exact contributions (..., dim), or (..., 1) for a full covariance.

        A full covariance is one joint factor, even if currently diagonal.
        Includes all constants; summing the last axis gives log_prob(x).
        """
        x = real_array(x, "x")
        check_event_shape(x, (self.dim,))
        if self.scale_tril is not None:
            e = x - self.loc
            flat = e.reshape(-1, self.dim)
            white = jax.scipy.linalg.solve_triangular(self._lower, flat.T, lower=True).T.reshape(e.shape)
            log_det = jnp.log(jnp.abs(jnp.diag(self._lower))).sum()
            return (-0.5 * (white ** 2).sum(-1) - log_det - 0.5 * self.dim * math.log(2 * math.pi))[..., None]
        std = jnp.broadcast_to(self.std, (self.dim,))
        return -0.5 * ((x - self.loc) / std) ** 2 - jnp.log(std) - 0.5 * math.log(2 * math.pi)

    def variance(self) -> Array:
        if self.scale_tril is None:
            return jnp.broadcast_to(self.std ** 2, (self.dim,))
        return (self._lower ** 2).sum(-1)

    def cov(self) -> Array:
        if self.scale_tril is None:
            return jnp.diag(self.variance())
        return self._lower @ self._lower.T


@struct.dataclass
class StudentT:
    """Independent Student-t components with ``df`` degrees of freedom and scale ``scale``.

    Variance per component is ``scale**2 * df / (df - 2)`` for ``df > 2`` and
    undefined otherwise.

    Attributes:
        dim: Dimension.
        df: Degrees of freedom, positive.
        scale: Scale, scalar or ``(dim,)``.
        loc: Location (the mean when ``df > 1``), scalar or ``(dim,)``.
    """

    dim: int = struct.field(pytree_node=False)
    df: float = 4.0
    scale: Array = 1.0
    loc: Array = 0.0

    def __post_init__(self):
        check_positive(self.df, "df")
        per_component(self, "scale", self.dim)
        check_positive(self.scale, "scale")
        _check_loc(self)

    @classmethod
    def with_std(cls, dim: int, df: float, std: float, loc=0.0) -> "StudentT":
        if is_concrete(df) and df <= 2:
            raise ValueError(f"Student-t with df={df} has no finite std")
        return cls(dim=dim, df=df, scale=std * jnp.sqrt((df - 2) / df), loc=loc)

    def sample(self, key: Array, shape: tuple[int, ...] = ()) -> Array:
        return self.loc + self.scale * jax.random.t(key, self.df, shape + (self.dim,))

    def log_prob(self, x: Array) -> Array:
        check_event_shape(x, (self.dim,))
        scale = jnp.broadcast_to(self.scale, (self.dim,))
        df = self.df
        z = (x - self.loc) / scale
        per = (gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * jnp.log(df * jnp.pi)
               - jnp.log(scale) - (df + 1) / 2 * jnp.log1p(z ** 2 / df))
        return per.sum(-1)

    def variance(self) -> Array:
        if is_concrete(self.df) and self.df <= 2:
            raise NotImplementedError(f"Student-t with df={self.df} has infinite variance")
        return jnp.broadcast_to(self.scale ** 2 * self.df / (self.df - 2), (self.dim,))

    def cov(self) -> Array:
        return jnp.diag(self.variance())


@struct.dataclass
class Cauchy:
    """Independent Cauchy components (Student-t with one degree of freedom).

    Attributes:
        dim: Dimension.
        scale: Scale, scalar or ``(dim,)``.
        loc: Location (the median), scalar or ``(dim,)``.
    """

    dim: int = struct.field(pytree_node=False)
    scale: Array = 1.0
    loc: Array = 0.0

    def __post_init__(self):
        per_component(self, "scale", self.dim)
        check_positive(self.scale, "scale")
        _check_loc(self)

    def sample(self, key: Array, shape: tuple[int, ...] = ()) -> Array:
        return self.loc + self.scale * jax.random.cauchy(key, shape + (self.dim,))

    def log_prob(self, x: Array) -> Array:
        check_event_shape(x, (self.dim,))
        scale = jnp.broadcast_to(self.scale, (self.dim,))
        return (-jnp.log(jnp.pi * scale) - jnp.log1p(((x - self.loc) / scale) ** 2)).sum(-1)

    def variance(self) -> Array:
        raise NotImplementedError("Cauchy noise has no variance")

    def cov(self) -> Array:
        raise NotImplementedError("Cauchy noise has no covariance")


@struct.dataclass
class Laplace:
    """Independent Laplace (double-exponential) components with scale ``scale``.

    Variance per component is ``2 * scale**2``.

    Attributes:
        dim: Dimension.
        scale: Scale, scalar or ``(dim,)``.
        loc: Mean, scalar or ``(dim,)``.
    """

    dim: int = struct.field(pytree_node=False)
    scale: Array = 1.0
    loc: Array = 0.0

    def __post_init__(self):
        per_component(self, "scale", self.dim)
        check_positive(self.scale, "scale")
        _check_loc(self)

    @classmethod
    def with_std(cls, dim: int, std: float, loc=0.0) -> "Laplace":
        return cls(dim=dim, scale=std / math.sqrt(2.0), loc=loc)

    def sample(self, key: Array, shape: tuple[int, ...] = ()) -> Array:
        return self.loc + self.scale * jax.random.laplace(key, shape + (self.dim,))

    def log_prob(self, x: Array) -> Array:
        check_event_shape(x, (self.dim,))
        scale = jnp.broadcast_to(self.scale, (self.dim,))
        return (-jnp.log(2 * scale) - jnp.abs(x - self.loc) / scale).sum(-1)

    def variance(self) -> Array:
        return jnp.broadcast_to(2 * self.scale ** 2, (self.dim,))

    def cov(self) -> Array:
        return jnp.diag(self.variance())


@jax.custom_jvp
def _log_mixture(p, log_a, log_b):
    """``log((1 - p) a + p b)``, stable in the tails; its derivative is exact at the allowed value ``p = 0``.

    Autodiff of the ``log(p)`` term gives ``0 * inf = NaN`` there, and weighting with
    ``logsumexp(b=...)`` drops the term, so the derivative is written out.
    """
    return jnp.logaddexp(jnp.log1p(-p) + log_a, jnp.log(p) + log_b)


def _log_mixture_jvp(primals, tangents):
    p, log_a, log_b = primals
    dp, da, db = tangents
    out = _log_mixture(p, log_a, log_b)
    tangent = jnp.zeros_like(out)
    # Component weights are formed in log space, so p = 0 gives 0 instead of 0 * inf in the tails.
    if not isinstance(da, SymbolicZero):
        tangent = tangent + jnp.exp(jnp.log1p(-p) + log_a - out) * da
    if not isinstance(db, SymbolicZero):
        tangent = tangent + jnp.exp(jnp.log(p) + log_b - out) * db
    # d/dp = (b - a) / mixture is huge in the tails at p = 0; form it only when p is differentiated.
    if not isinstance(dp, SymbolicZero):
        tangent = tangent + (jnp.exp(log_b - out) - jnp.exp(log_a - out)) * dp
    return out, tangent


_log_mixture.defjvp(_log_mixture_jvp, symbolic_zeros=True)


@struct.dataclass
class GaussianMixture:
    """Contaminated Gaussian, independently per component (Tukey's outlier model).

    Each component is ``N(loc, std**2)`` with probability ``1 - outlier_prob`` and
    ``N(loc, (outlier_scale * std)**2)`` with probability ``outlier_prob``.

    Attributes:
        dim: Dimension.
        std: Standard deviation of the main component, scalar or ``(dim,)``.
        outlier_prob: Contamination probability in [0, 1).
        outlier_scale: Std multiplier of the outlier component, > 0.
        loc: Mean of both components, scalar or ``(dim,)``.
    """

    dim: int = struct.field(pytree_node=False)
    std: Array = 1.0
    outlier_prob: float = 0.05
    outlier_scale: float = 10.0
    loc: Array = 0.0

    def __post_init__(self):
        per_component(self, "std", self.dim)
        check_positive(self.std, "std")
        check_positive(self.outlier_scale, "outlier_scale")
        if is_concrete(self.outlier_prob) and not 0 <= self.outlier_prob < 1:
            raise ValueError(f"outlier_prob must lie in [0, 1), got {self.outlier_prob}")
        _check_loc(self)

    def sample(self, key: Array, shape: tuple[int, ...] = ()) -> Array:
        k_mask, k_z = jax.random.split(key)
        full = shape + (self.dim,)
        outlier = jax.random.uniform(k_mask, full) < self.outlier_prob
        scale = self.std * jnp.where(outlier, self.outlier_scale, 1.0)
        return self.loc + scale * jax.random.normal(k_z, full)

    def log_prob(self, x: Array) -> Array:
        check_event_shape(x, (self.dim,))
        std = jnp.broadcast_to(self.std, (self.dim,))
        e = x - self.loc

        def normal(s):
            return -0.5 * (e / s) ** 2 - jnp.log(s) - 0.5 * math.log(2 * math.pi)

        per = _log_mixture(self.outlier_prob, normal(std), normal(self.outlier_scale * std))
        return per.sum(-1)

    def variance(self) -> Array:
        factor = 1 - self.outlier_prob + self.outlier_prob * self.outlier_scale ** 2
        return jnp.broadcast_to(self.std ** 2 * factor, (self.dim,))

    def cov(self) -> Array:
        return jnp.diag(self.variance())


@struct.dataclass
class PointMass:
    """All mass at ``value``: a known initial state.

    It has no density, so ``log_prob`` raises; its covariance is zero, so the
    Kalman oracle treats it as an exactly known state. For a deterministic
    transition use ``Additive(map)`` with no noise instead.

    Attributes:
        value: The point, shape ``(dim,)``.
    """

    value: Array

    def __post_init__(self):
        if np.ndim(self.value) < 1:
            raise ValueError(f"PointMass value must have shape (..., dim), got shape {np.shape(self.value)}")
        check_finite(self.value, "PointMass value")
        object.__setattr__(self, "value", jnp.asarray(self.value))  # a list has no .shape

    @property
    def dim(self) -> int:
        return int(self.value.shape[-1])

    @property
    def loc(self) -> Array:
        return self.value

    def sample(self, key: Array, shape: tuple[int, ...] = ()) -> Array:
        return jnp.broadcast_to(self.value, shape + (self.dim,))

    def log_prob(self, x: Array) -> Array:
        raise ValueError("a point mass has no density")

    def variance(self) -> Array:
        return jnp.zeros(self.dim)

    def cov(self) -> Array:
        return jnp.zeros((self.dim, self.dim))


@struct.dataclass
class Embedded:
    """The law of ``matrix @ z`` with ``z ~ law``: noise confined to a subspace of ``R^dim``.

    Use it for process noise that enters only some directions, for example the
    velocity of a position-velocity model or a few Fourier modes of a PDE. When
    ``matrix`` has fewer columns than rows the law is singular, with no density on
    ``R^dim``; ``log_prob`` always raises (for a square invertible ``matrix`` use
    ``Gaussian.full(matrix @ cov @ matrix.T)``), while sampling, ``loc``, and ``cov``
    work and the Kalman oracle accepts it when ``law`` is Gaussian. Singular noise is
    declared explicitly this way; ``Gaussian.full`` still rejects a singular
    covariance.

    Attributes:
        law: Law of ``z``, dimension ``r``.
        matrix: Shape ``(dim, r)``.
    """

    law: object
    matrix: Array

    def __post_init__(self):
        require_law(self.law, "Embedded law")
        if np.ndim(self.matrix) < 2:
            raise ValueError(f"matrix must have shape (dim, r), got shape {np.shape(self.matrix)}")
        check_finite(self.matrix, "matrix")
        object.__setattr__(self, "matrix", jnp.asarray(self.matrix))  # a list has no .shape
        if np.shape(self.matrix)[-1] != self.law.dim:
            raise ValueError(f"matrix must have {self.law.dim} columns to embed a law of dimension {self.law.dim}, "
                             f"got shape {np.shape(self.matrix)}")

    @property
    def dim(self) -> int:
        return int(self.matrix.shape[-2])

    @property
    def loc(self) -> Array:
        return jnp.broadcast_to(self.law.loc, (self.law.dim,)) @ self.matrix.T

    def sample(self, key: Array, shape: tuple[int, ...] = ()) -> Array:
        return self.law.sample(key, shape) @ self.matrix.T

    def log_prob(self, x: Array) -> Array:
        raise ValueError("an Embedded law is confined to a subspace and has no density on R^dim")

    def variance(self) -> Array:
        return jnp.diag(self.cov())

    def cov(self) -> Array:
        return self.matrix @ self.law.cov() @ self.matrix.T


@struct.dataclass
class History:
    """Law of the first ``lags + 1`` states of a trajectory, stacked newest first: ``(x_L, ..., x_1, x_0)``.

    ``x_0 ~ initial`` and ``x_k | x_{k-1} ~ transition``. It is the initial law of a
    model on stacked histories (see ``jax_da.delayed``). ``log_prob`` is the chain
    density ``log p(x_0) + sum_k log p(x_k | x_{k-1})`` and raises when a factor has
    no density.

    Attributes:
        initial: Law of ``x_0`` on ``R^D``.
        transition: Conditional law on ``R^D``.
        lags: ``L >= 1`` (static).
    """

    initial: object
    transition: object
    lags: int = struct.field(pytree_node=False)

    def __post_init__(self):
        check_positive_int(self.lags, "lags")
        if not self.transition.in_dim == self.transition.dim == self.initial.dim:
            raise ValueError(f"transition must map R^D to R^D with D = initial.dim = {self.initial.dim}, "
                             f"got in_dim={self.transition.in_dim}, dim={self.transition.dim}")

    @property
    def block(self) -> int:
        return self.initial.dim

    @property
    def dim(self) -> int:
        return (self.lags + 1) * self.block

    def sample(self, key: Array, shape: tuple[int, ...] = ()) -> Array:
        keys = jax.random.split(key, self.lags + 1)
        states = [self.initial.sample(keys[0], shape)]
        for k in range(1, self.lags + 1):
            states.append(self.transition.sample(keys[k], states[-1]))
        return jnp.concatenate(states[::-1], axis=-1)

    def log_prob(self, x: Array) -> Array:
        check_event_shape(x, (self.dim,))
        D = self.block
        oldest_first = [x[..., (self.lags - k) * D:(self.lags - k + 1) * D] for k in range(self.lags + 1)]
        total = self.initial.log_prob(oldest_first[0])
        for k in range(1, self.lags + 1):
            total = total + self.transition.log_prob(oldest_first[k], oldest_first[k - 1])
        return total

    def variance(self) -> Array:
        raise NotImplementedError("History has no closed-form moments in general; "
                                  "KalmanOracle computes them for linear-Gaussian parts")

    def cov(self) -> Array:
        return self.variance()

