"""Distance tapers against an independent convolution integral, not stored code outputs."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad

from jax_da.localization import compact, gaspari_cohn, hard_cutoff


def radial_tent_convolution(separation):
    """Normalized 3D self-convolution of (1 - |x|)_+.

    Integrate in spherical coordinates about the first center. The angular
    change of variable t = |x - center2| gives the primitive t^2/2 - t^3/3.
    The squared radial tent integrates to 2*pi/15 on R^3.
    """
    if separation == 0:
        return 1.
    def integrand(r):
        lower, upper = abs(r - separation), min(1., r + separation)
        if lower >= upper:
            return 0.
        primitive = lambda t: t ** 2 / 2 - t ** 3 / 3
        return r * (1 - r) * (primitive(upper) - primitive(lower))
    return 15 / separation * quad(integrand, 0, 1, epsabs=1e-12,
                                  points=[p for p in (separation, 1 - separation, separation - 1)
                                          if 0 < p < 1])[0]


def test_gaspari_cohn_matches_the_radial_convolution_and_full_support_convention():
    distances = np.array([0., 0.1, 0.25, 0.5, 0.65, 0.9, 1., 1.2])
    expected = [radial_tent_convolution(2 * d) for d in distances]
    actual = gaspari_cohn(jnp.asarray(distances), cutoff=1.)
    # Adaptive 1D quadrature resolves piecewise-cubic integrands to 1e-12.
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(actual[3], 5 / 24, atol=1e-14)
    np.testing.assert_array_equal(actual[-2:], [0., 0.])
    np.testing.assert_allclose(gaspari_cohn(7 * jnp.asarray(distances), 7.), actual, atol=1e-14)


def test_gaspari_cohn_jit_vmap_and_derivative_at_the_polynomial_join():
    distances = jnp.array([0., 0.3, 1., 1.8, 2.])
    expected = np.array([radial_tent_convolution(float(d)) for d in distances])
    np.testing.assert_allclose(jax.jit(gaspari_cohn)(distances, 2.), expected, atol=1e-11)
    np.testing.assert_allclose(jax.vmap(lambda d: gaspari_cohn(d, 2.))(distances), expected, atol=1e-11)
    np.testing.assert_allclose(jax.jit(jax.grad(lambda d: gaspari_cohn(d, 2.)))(1.), -17 / 24, atol=1e-13)
    np.testing.assert_allclose(jax.jit(jax.grad(lambda c: gaspari_cohn(1., c)))(2.), 17 / 48, atol=1e-13)
    np.testing.assert_array_equal(jax.jit(gaspari_cohn)(jnp.array([0., 1e30]), 2.), [1., 0.])


def test_hard_cutoff_is_inclusive_and_compaction_preserves_sensor_order_and_empty_rows():
    weights = hard_cutoff(jnp.array([[0., 1., 3.], [3., 3., 3.], [2., 0., 1.]]), 1.)
    expected = np.array([[1., 1., 0.], [0., 0., 0.], [0., 1., 1.]])
    np.testing.assert_array_equal(jax.jit(hard_cutoff)(jnp.array([0., 1., 2.]), 1.), [1., 1., 0.])
    np.testing.assert_array_equal(weights, expected)
    indices, local = compact(weights)
    np.testing.assert_array_equal(indices, [[0, 1], [-1, -1], [1, 2]])
    reconstructed = np.zeros_like(expected)
    for j, row in enumerate(np.asarray(indices)):
        for k, index in enumerate(row):
            if index >= 0:
                reconstructed[j, index] = local[j, k]
    np.testing.assert_array_equal(reconstructed, expected)
    indices, local = compact(jnp.zeros((2, 3)))
    np.testing.assert_array_equal(indices, [[-1], [-1]])
    np.testing.assert_array_equal(local, [[0.], [0.]])


def test_float32_gaspari_cohn_resolves_small_weights_near_the_cutoff():
    distances = jnp.array([0.99, 0.999], dtype=jnp.float32)
    expected = [radial_tent_convolution(2 * float(d)) for d in distances]
    # Computing the expanded polynomial subtracts O(1) terms to get weights
    # around 1e-8 and 1e-12, losing all float32 significance. The convolution
    # oracle resolves the small overlap directly.
    np.testing.assert_allclose(gaspari_cohn(distances, 1.), expected, rtol=2e-5, atol=0)
