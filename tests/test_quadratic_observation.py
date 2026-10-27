"""Quadratic observations: literal densities, stationary laws and resolved posterior modes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad, trapezoid
from scipy.stats import norm

import jax_da as jd


def test_quadratic_documented_defaults():
    model = jd.problems.quadratic_observation()
    assert model.state_dim == model.obs_dim == 1
    np.testing.assert_array_equal(model.transition.map.matrix, [[0.9]])
    np.testing.assert_array_equal(model.transition.noise.std, [0.5])
    np.testing.assert_array_equal(model.observation.noise.std, [0.1])
    np.testing.assert_allclose(model.initial.cov(), [[0.5 ** 2 / (1 - 0.9 ** 2)]], rtol=1e-12)


@pytest.mark.parametrize("phi, model_error_std, obs_std", [(0.9, 0.5, 0.1), (-0.6, 0.7, 0.2)])
def test_quadratic_preset_matches_literal_gaussian_laws(phi, model_error_std, obs_std):
    model = jd.problems.quadratic_observation(phi, model_error_std, obs_std)
    states = jnp.array([[[-1.7], [0.3]], [[1.1], [-0.8]]])
    next_states = states + 0.4
    observations = jnp.array([0.9])
    prior_std = model_error_std / np.sqrt(1 - phi ** 2)
    np.testing.assert_allclose(model.initial.cov(), [[prior_std ** 2]], rtol=1e-12)
    np.testing.assert_allclose(model.mean_transition(states), phi * states, rtol=1e-12)
    np.testing.assert_allclose(model.observe_mean(states), np.asarray(states) ** 2, rtol=1e-12)
    np.testing.assert_allclose(model.log_initial_density(states), norm.logpdf(states[..., 0], scale=prior_std))
    np.testing.assert_allclose(model.log_transition_density(next_states, states),
                               norm.logpdf(next_states[..., 0], loc=phi * states[..., 0], scale=model_error_std))
    np.testing.assert_allclose(model.log_likelihood(observations, states),
                               norm.logpdf(0.9, loc=np.asarray(states[..., 0]) ** 2, scale=obs_std))
    np.testing.assert_allclose(phi ** 2 * prior_std ** 2 + model_error_std ** 2, prior_std ** 2)


def test_quadratic_likelihood_survives_jit_vmap_and_differentiation():
    model = jd.problems.quadratic_observation(obs_std=0.3)
    states = jnp.array([[-1.2], [0.4], [1.7]])
    observation = jnp.array([0.8])
    expected = norm.logpdf(0.8, loc=np.asarray(states[:, 0]) ** 2, scale=0.3)
    np.testing.assert_allclose(jax.jit(lambda law, values: law.log_likelihood(observation, values))(model, states),
                               expected, rtol=1e-12)
    np.testing.assert_allclose(jax.vmap(lambda state: model.log_likelihood(observation, state))(states), expected)
    derivative = jax.grad(lambda state: model.log_likelihood(observation, state))(states[0])
    np.testing.assert_allclose(derivative, 2 * (-1.2) * (0.8 - (-1.2) ** 2) / 0.3 ** 2, rtol=1e-12)

    def log_likelihood_at_scale(std):
        observation_law = model.observation.replace(noise=model.observation.noise.replace(std=std))
        return model.replace(observation=observation_law).log_likelihood(observation, states).sum()

    scale_derivative = jax.grad(log_likelihood_at_scale)(0.3)
    expected_std_derivative = np.sum(-1 / 0.3 + (0.8 - np.asarray(states[:, 0]) ** 2) ** 2 / 0.3 ** 3)
    np.testing.assert_allclose(scale_derivative, expected_std_derivative, rtol=1e-12)
    shapes = jax.tree.map(jnp.shape, model)
    assert shapes.transition.map.matrix == (1, 1)
    assert shapes.observation.noise.std == (1,)


def test_quadratic_simulation_uses_the_documented_noise_and_time_alignment():
    model = jd.problems.quadratic_observation(phi=-0.6, model_error_std=0.7, obs_std=0.2)
    key = jax.random.PRNGKey(17)
    trajectory = model.simulate(key, 5)
    initial_key, steps_key = jax.random.split(key)
    step_keys = jax.random.split(steps_key, (5, 2))
    previous = 0.7 / np.sqrt(1 - (-0.6) ** 2) * jax.random.normal(initial_key, (1,))
    np.testing.assert_allclose(trajectory.initial, previous, rtol=1e-12)
    for step in range(5):
        current = -0.6 * previous + 0.7 * jax.random.normal(step_keys[step, 0], (1,))
        observation = current ** 2 + 0.2 * jax.random.normal(step_keys[step, 1], (1,))
        np.testing.assert_allclose(trajectory.states[step], current, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(trajectory.observations[step], observation, rtol=1e-12, atol=1e-12)
        previous = current


def test_quadratic_construction_supports_traced_and_batched_parameters():
    variance = jax.jit(lambda coefficient: jd.problems.quadratic_observation(phi=coefficient).initial.variance())
    np.testing.assert_allclose(variance(0.7), [0.5 ** 2 / (1 - 0.7 ** 2)], rtol=1e-12)
    coefficients = jnp.array([-0.6, 0.3, 0.8])
    models = jax.vmap(lambda coefficient: jd.problems.quadratic_observation(phi=coefficient))(coefficients)
    np.testing.assert_allclose(models.initial.std[:, 0] ** 2, 0.5 ** 2 / (1 - np.asarray(coefficients) ** 2),
                               rtol=1e-12)
    def initial_log_density(coefficient):
        model = jd.problems.quadratic_observation(phi=coefficient)
        return model.log_initial_density(jnp.array([1.2]))

    derivative = jax.grad(initial_log_density)(0.7)
    prior_variance = 0.5 ** 2 / (1 - 0.7 ** 2)
    expected = 0.7 / (1 - 0.7 ** 2) * (1.2 ** 2 / prior_variance - 1)
    np.testing.assert_allclose(derivative, expected, rtol=1e-12)


@pytest.mark.parametrize("observation", [-0.2, 0.0, 1.44])
def test_quadratic_one_step_posterior_matches_independent_quadrature(observation):
    prior_variance = 0.7 ** 2 / (1 - (-0.6) ** 2)
    model = jd.problems.quadratic_observation(phi=-0.6, model_error_std=0.7, obs_std=0.2)
    grid = np.linspace(-6.0, 6.0, 32769)
    log_density = np.asarray(model.log_initial_density(jnp.asarray(grid[:, None]))
                             + model.log_likelihood(jnp.array([observation]), jnp.asarray(grid[:, None])))
    shift = log_density.max()
    weights = np.exp(log_density - shift)
    grid_normalizer = trapezoid(weights, grid)
    posterior = weights / grid_normalizer

    def reference_kernel(state):
        return norm.pdf(state, scale=np.sqrt(prior_variance)) * norm.pdf(observation, loc=state ** 2, scale=0.2)

    normalizer = quad(reference_kernel, -np.inf, np.inf, epsabs=1e-12)[0]
    second_moment = quad(lambda state: state ** 2 * reference_kernel(state),
                         -np.inf, np.inf, epsabs=1e-12)[0] / normalizer
    np.testing.assert_allclose(np.exp(shift) * grid_normalizer, normalizer, rtol=1e-10)
    np.testing.assert_allclose(trapezoid(grid ** 2 * posterior, grid), second_moment, rtol=1e-10)
    np.testing.assert_allclose(trapezoid(grid * posterior, grid), 0.0, atol=1e-12)
    np.testing.assert_allclose(trapezoid(posterior[grid >= 0], grid[grid >= 0]), 0.5, atol=1e-12)
    if observation == 1.44:
        mode = np.sqrt(observation - 0.2 ** 2 / (2 * prior_variance))
        assert abs(abs(grid[np.argmax(posterior)]) - mode) < grid[1] - grid[0]
        assert posterior[len(grid) // 2] < 1e-4 * posterior.max()
        assert second_moment > 1.5 * prior_variance
        prior_cross_covariance = quad(lambda state: state ** 3 * norm.pdf(state, scale=np.sqrt(prior_variance)),
                                      -np.inf, np.inf)[0]
        assert prior_cross_covariance == pytest.approx(0.0, abs=1e-12)


def test_quadratic_page_example_runs_and_matches_independent_quadrature():
    """Executes every code block of docs/quadratic_observation.md (one namespace), then checks its summaries."""
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs" / "quadratic_observation.md").read_text()
    namespace = {}
    for block in re.findall(r"```python\n(.*?)```", text, flags=re.S):
        exec(compile(block, "docs/quadratic_observation.md", "exec"), namespace)
    prior_std = 0.5 / np.sqrt(1 - 0.9 ** 2)  # the page uses the preset defaults and y = 1.44

    def reference_kernel(state):
        return norm.pdf(state, scale=prior_std) * norm.pdf(1.44, loc=state ** 2, scale=0.1)

    normalizer = quad(reference_kernel, -np.inf, np.inf, epsabs=1e-12)[0]
    second_moment = quad(lambda state: state ** 2 * reference_kernel(state), -np.inf, np.inf, epsabs=1e-12)[0]
    np.testing.assert_allclose(namespace["second_moment"], second_moment / normalizer, rtol=1e-9)
    np.testing.assert_allclose(namespace["positive_probability"], 0.5, atol=1e-12)  # the posterior is symmetric
