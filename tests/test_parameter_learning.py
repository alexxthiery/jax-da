"""Parameter learning: models are differentiable in their continuous parameters, under jit.

Two routes must work. A whole model is a pytree, so ``jax.grad(loss)(model)`` and
optimizer states built from it (``tree.map(zeros_like, model)``) are rebuilt
models whose leaves are derivatives, not parameters; rebuilding must not run
validation. And a preset built inside a loss from a traced scalar must trace
under ``jit``, so its parameter arithmetic is ``jax.numpy`` and its value checks
skip tracers. Gradients are checked against central finite differences.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_da as jd
from jax_da import problems

KEY = jax.random.PRNGKey(0)


def test_rebuilt_models_hold_derivatives_without_validation_but_construction_still_validates():
    model = problems.quadratic_observation()
    y, x = jnp.array([1.44]), jnp.array([0.3])
    grads = jax.grad(lambda m: m.log_likelihood(y, x))(model)
    # d/dr log N(y; x^2, r^2) = (y - x^2)^2 / r^3 - 1 / r, by hand.
    r = 0.1
    np.testing.assert_allclose(grads.observation.noise.std, [(1.44 - 0.09) ** 2 / r ** 3 - 1 / r], rtol=1e-12)
    assert float(grads.transition.noise.std[0]) == 0.0  # the likelihood does not depend on it
    zeros = jax.tree.map(jnp.zeros_like, model)  # what optimizer.init builds
    assert float(zeros.observation.noise.std[0]) == 0.0
    stepped = jax.tree.map(lambda p, g: p + 1e-5 * g, model, grads)  # one ascent step, as optax applies it
    assert float(stepped.log_likelihood(y, x)) > float(model.log_likelihood(y, x))
    with pytest.raises(ValueError, match="std must be positive"):
        jd.Gaussian(dim=1, std=jnp.zeros(1))


def test_leaves_are_named_by_their_field_path():
    # Paths select which parameters to learn (an optimizer mask); a misaligned key would name the wrong leaf.
    model = problems.linear_gaussian()
    leaves = {jax.tree_util.keystr(path): leaf for path, leaf in jax.tree_util.tree_flatten_with_path(model)[0]}
    assert leaves[".observation.noise.std"] is model.observation.noise.std
    assert leaves[".transition.map.matrix"] is model.transition.map.matrix


def test_whole_model_gradient_of_the_oracle_evidence_equals_the_scalar_route():
    # obs_std is broadcast to one std per observed component, so the scalar derivative is their sum.
    data = problems.linear_gaussian().simulate(KEY, 50).observations

    def evidence(model):
        return jd.KalmanOracle.from_ssm(model).filter(data).log_evidence

    whole = jax.jit(jax.grad(evidence))(problems.linear_gaussian())
    scalar = jax.jit(jax.grad(lambda s: evidence(problems.linear_gaussian(obs_std=s))))(0.5)
    np.testing.assert_allclose(whole.observation.noise.std.sum(), scalar, rtol=1e-10)


def test_oracle_evidence_gradient_points_to_the_true_noise_level():
    # Maximum likelihood is consistent: with 2000 observations the score has a clear sign
    # on each side of the true obs_std = 0.5.
    data = problems.linear_gaussian().simulate(KEY, 2000).observations
    score = jax.jit(jax.grad(lambda s: jd.KalmanOracle.from_ssm(problems.linear_gaussian(obs_std=s))
                             .filter(data).log_evidence))
    assert float(score(0.3)) > 0 > float(score(0.8))


# (preset, parameter, value, other keyword arguments): every continuous preset argument except the
# static ones listed in docs/parameter_learning.md. Sizes are reduced to keep the suite fast.
CASES = [
    ("linear_gaussian", "obs_std", 0.5, {}),
    ("linear_gaussian", "model_error_std", 0.3, {}),
    ("linear_gaussian", "initial_std", 1.0, {}),
    ("linear_gaussian", "decay", 0.98, {}),
    ("linear_gaussian", "angle", 0.2, {}),
    ("linear_gaussian_full", "spectral_radius", 0.95, {}),
    ("linear_gaussian_full", "model_error_std", 0.3, {}),
    ("linear_gaussian_full", "obs_std", 0.5, {}),
    ("linear_gaussian_full", "initial_std", 1.0, {}),
    ("advection_diffusion", "velocity", 1.0, {"grid_shape": (32,), "obs_every": 4}),
    ("advection_diffusion", "diffusivity", 0.1, {"grid_shape": (32,), "obs_every": 4}),
    ("advection_diffusion", "damping", 0.02, {"grid_shape": (32,), "obs_every": 4}),
    ("advection_diffusion", "noise_length", 10.0, {"grid_shape": (32,), "obs_every": 4}),
    ("advection_diffusion", "model_error_std", 0.2, {"grid_shape": (32,), "obs_every": 4}),
    ("advection_diffusion", "dt", 1.0, {"grid_shape": (8, 8), "obs_every": 4}),
    ("advection_diffusion", "obs_std", 0.5, {"grid_shape": (32,), "obs_every": 4}),
    ("advection_diffusion", "nugget", 0.01, {"grid_shape": (32,), "obs_every": 4}),
    ("integrated_random_walk", "dt", 0.7, {"order": 3}),
    ("integrated_random_walk", "noise_std", 1.3, {"order": 3}),
    ("integrated_random_walk", "obs_std", 1.0, {"order": 3}),
    ("integrated_random_walk", "initial_std", 1.0, {"order": 3}),
    ("stochastic_volatility", "phi", 0.98, {"dim": 2}),
    ("stochastic_volatility", "sigma", 0.15, {"dim": 2}),
    ("stochastic_volatility", "beta", 0.8, {"dim": 2}),
    ("stochastic_volatility", "mu", 0.3, {"dim": 2}),
    ("nonlinear_poisson", "rho", 0.55, {}),
    ("nonlinear_poisson", "alpha", 0.55, {}),
    ("nonlinear_poisson", "q", 0.45, {}),
    ("quadratic_observation", "phi", 0.9, {}),
    ("quadratic_observation", "model_error_std", 0.5, {}),
    ("quadratic_observation", "obs_std", 0.1, {}),
    ("lorenz63", "obs_std", 2 ** 0.5, {"model_error_std": 0.1, "n_spinup": 50}),
    ("lorenz63", "model_error_std", 0.1, {"n_spinup": 50}),
    ("lorenz63", "initial_std", 1.0, {"model_error_std": 0.1, "n_spinup": 50}),
    ("lorenz96", "forcing", 8.0, {"dim": 8, "model_error_std": 0.1, "n_spinup": 20}),
    ("lorenz96", "model_error_std", 0.1, {"dim": 8, "n_spinup": 20}),
    ("lorenz96", "obs_std", 1.0, {"dim": 8, "model_error_std": 0.1, "n_spinup": 20}),
    ("lorenz96", "dt", 0.05, {"dim": 8, "model_error_std": 0.1, "n_spinup": 20}),
    ("lorenz96", "initial_std", 1.0, {"dim": 8, "model_error_std": 0.1, "n_spinup": 20}),
    ("lorenz96_two_scale", "dt", 0.05, {"n_slow": 4, "n_fast": 4, "n_spinup": 5}),
    ("lorenz96_two_scale", "forcing", 20.0, {"n_slow": 4, "n_fast": 4, "n_spinup": 5}),
    ("lorenz96_two_scale", "obs_std", 1.0, {"n_slow": 4, "n_fast": 4, "n_spinup": 5}),
    ("lorenz96_two_scale", "initial_std", 0.5, {"n_slow": 4, "n_fast": 4, "n_spinup": 5}),
]
# Exponax-backed presets on small grids; only their stds are continuous arguments.
PDE_CASES = [
    ("kuramoto_sivashinsky", "obs_std", 0.7, {"num_points": 32, "model_error_std": 0.1, "n_spinup": 5}),
    ("kuramoto_sivashinsky", "model_error_std", 0.1, {"num_points": 32, "n_spinup": 5}),
    ("kuramoto_sivashinsky", "initial_std", 0.1, {"num_points": 32, "model_error_std": 0.1, "n_spinup": 5}),
    ("kolmogorov", "obs_std", 0.1, {"resolution": 16, "obs_per_side": 4, "n_spinup": 5}),
    ("kolmogorov", "model_error_std", 0.2, {"resolution": 16, "obs_per_side": 4, "n_spinup": 5}),
    ("kolmogorov", "initial_std", 0.1, {"resolution": 16, "obs_per_side": 4, "n_spinup": 5}),
]


@pytest.mark.parametrize("preset, name, value, kwargs",
                         CASES + [pytest.param(*case, marks=pytest.mark.pde) for case in PDE_CASES],
                         ids=[f"{c[0]}-{c[1]}" for c in CASES + PDE_CASES])
def test_jitted_parameter_gradient_matches_finite_differences(preset, name, value, kwargs):
    build = getattr(problems, preset)
    traj = build(**kwargs).simulate(KEY, 4)

    def log_joint(v):
        m = build(**kwargs, **{name: v})
        total = m.log_likelihood(traj.observations, traj.states).sum()
        if m.transition.noise is not None:  # a deterministic transition has no density
            total = total + m.log_transition_density(traj.states[1:], traj.states[:-1]).sum()
        if isinstance(m.initial, jd.Gaussian):  # PointMass and Embedded have no density
            total = total + m.log_initial_density(traj.initial)
        return total

    grad = float(jax.jit(jax.grad(log_joint))(value))
    h = 1e-5 * max(1.0, abs(value))
    finite_difference = float((log_joint(value + h) - log_joint(value - h)) / (2 * h))
    assert np.isfinite(grad)
    np.testing.assert_allclose(grad, finite_difference, rtol=1e-5, atol=1e-6)


def test_parameter_learning_page_runs_and_recovers_the_noise_levels():
    """Executes every code block of docs/parameter_learning.md (one namespace), then checks the estimate."""
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs" / "parameter_learning.md").read_text()
    namespace = {}
    for block in re.findall(r"```python\n(.*?)```", text, flags=re.S):
        exec(compile(block, "docs/parameter_learning.md", "exec"), namespace)
    # Maximum likelihood from 1000 observations of a fixed seed: (0.510, 0.282) for truth (0.5, 0.3).
    np.testing.assert_allclose(namespace["estimate"], [0.5, 0.3], rtol=0.1)
    assert namespace["grads"].observation.noise.std.shape == (2,)
