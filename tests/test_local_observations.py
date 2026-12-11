"""Exact optional likelihood factors, including genuinely local evaluations."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import multivariate_normal, norm

import jax_da as jd


def test_gaussian_parts_include_constants_and_nonzero_means():
    x = jnp.array([[-0.2, 0.7], [1.3, -1.1]])
    law = jd.Gaussian.diagonal(jnp.array([0.4, 1.2]), loc=jnp.array([0.3, -0.5]))
    expected = norm.logpdf(x, loc=[0.3, -0.5], scale=[0.4, 1.2])
    np.testing.assert_allclose(law.log_prob_parts(x), expected, atol=1e-12)
    np.testing.assert_allclose(law.log_prob(x), expected.sum(-1), atol=1e-12)
    np.testing.assert_allclose(jax.jit(lambda dist, z: dist.log_prob_parts(z))(law, x), expected, atol=1e-12)


def test_point_sensor_factors_preserve_indices_and_literal_likelihood():
    obs = jd.Additive(jd.Elementwise(jd.Selector(5, (3, 1)), kind="polynomial", degree=3),
                      jd.Gaussian.diagonal(jnp.array([0.4, 0.7]), loc=jnp.array([0.2, -0.1])))
    x = jnp.array([0.3, -0.4, 1.2, 0.8, -0.9])
    y = jnp.array([0.7, -0.2])
    factors = obs.factors
    assert [part.state_indices for part in factors] == [(3,), (1,)]
    assert [part.observation_indices for part in factors] == [(0,), (1,)]
    expected = norm.logpdf(y, loc=np.array([0.5 * 0.8 + 0.8 ** 3 / 8 + 0.2,
                                          0.5 * -0.4 + (-0.4) ** 3 / 8 - 0.1]), scale=[0.4, 0.7])
    actual = jnp.stack([part.law.log_prob(y[jnp.array(part.observation_indices)],
                                        x[jnp.array(part.state_indices)]) for part in factors])
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(obs.log_prob_parts(y, x), expected, atol=1e-12)
    np.testing.assert_allclose(obs.log_prob(y, x), expected.sum(), atol=1e-12)


def test_overlapping_patch_sensors_evaluate_and_differentiate_locally():
    # The local function accepts exactly two coordinates. A full-state fallback
    # cannot pass this test, and overlapping footprints must not double-count.
    def sensor(patch):
        assert patch.shape == (2,)
        return jnp.array([patch[0] + patch[1] ** 3])
    local = jd.LocalMap(jd.Function(sensor, 2, 1), in_dim=4, indices=((0, 1), (1, 3)))
    obs = jd.Additive(local, jd.Gaussian.isotropic(2, 0.6))
    x, y = jnp.array([0.5, -0.4, 1.2, 0.7]), jnp.array([0.8, -0.2])
    expected_predictions = jnp.array([0.5 + (-0.4) ** 3, -0.4 + 0.7 ** 3])
    np.testing.assert_allclose(local(x), expected_predictions, atol=1e-12)
    assert [part.state_indices for part in obs.factors] == [(0, 1), (1, 3)]
    part = obs.factors[1]
    patch = x[jnp.array(part.state_indices)]
    fn = lambda values: part.law.log_prob(y[1:], values)
    expected_gradient = (-0.2 - expected_predictions[1]) / 0.6 ** 2 * jnp.array([1., 3 * 0.7 ** 2])
    np.testing.assert_allclose(jax.jit(jax.grad(fn))(patch), expected_gradient, atol=1e-12)
    np.testing.assert_allclose(jax.jit(jax.vmap(local))(jnp.stack([x, x + 1])),
                               jnp.stack([local(x), local(x + 1)]), atol=1e-12)


def test_correlated_noise_remains_one_joint_factor():
    covariance = np.array([[0.7, 0.3], [0.3, 1.1]])
    obs = jd.Additive(jd.Selector(4, (2, 0)), jd.Gaussian.full(jnp.asarray(covariance)))
    x, y = jnp.array([0.5, -0.3, 0.8, 1.1]), jnp.array([-0.2, 0.4])
    expected = multivariate_normal.logpdf(y, mean=[0.8, 0.5], cov=covariance)
    assert len(obs.factors) == 1
    part = obs.factors[0]
    assert part.state_indices == tuple(range(4))
    assert part.observation_indices == (0, 1)
    np.testing.assert_allclose(part.law.log_prob(y, x), expected, atol=1e-12)
    np.testing.assert_allclose(obs.log_prob_parts(y, x), [expected], atol=1e-12)


def test_opaque_maps_are_conservative_and_parameters_are_not_captured_as_constants():
    # A numeric Linear matrix may be learned, so its current zero entries cannot
    # justify a smaller footprint. Factor construction must preserve its leaves.
    x, y = jnp.array([0.2, -0.7, 1.3]), jnp.array([0.4, -0.6])
    def loss(coefficient):
        matrix = jnp.array([[coefficient, 0., 0.], [0.2, -0.4, 0.7]])
        obs = jd.Additive(jd.Linear(matrix), jd.Gaussian.isotropic(2, 0.5))
        part = obs.factors[0]
        assert part.state_indices == (0, 1, 2)
        return part.law.log_prob(y[:1], x)
    expected = (0.4 - 0.8 * 0.2) * 0.2 / 0.5 ** 2
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(0.8), expected, atol=1e-12)


def test_local_numeric_map_parameters_survive_model_pytree_transforms():
    def loss(coefficient):
        local = jd.LocalMap(jd.Linear(jnp.array([[coefficient, 0.5]])), 3, ((0, 1), (1, 2)))
        obs = jd.Additive(local, jd.Gaussian.isotropic(2, 0.7))
        factor = obs.factors[1]
        return factor.law.log_prob(jnp.array([0.8]), jnp.array([-0.3, 1.2]))
    expected = (0.8 - (0.9 * -0.3 + 0.5 * 1.2)) * -0.3 / 0.7 ** 2
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(0.9), expected, atol=1e-12)
