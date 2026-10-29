"""Fail early and loud: every realistic mistake raises ValueError with a message naming the problem.

Each case below returned a plausible-looking result (or a cryptic broadcasting
error) before validation was added. The match string pins the message, so a
check that raises for the wrong reason does not pass.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_da as jd
from jax_da import metrics

KEY = jax.random.PRNGKey(0)
OBS = jd.Additive(jd.Selector.every(4, 2), jd.Gaussian.isotropic(2, 1.0))
TRANSITION = jd.Additive(jd.Linear(0.9 * jnp.eye(4)), jd.Gaussian.isotropic(4, 0.1))
MODEL = jd.StateSpaceModel(jd.Gaussian.isotropic(4, 1.0), TRANSITION, OBS)

CONSTRUCTION = {
    "full cov not positive definite": (lambda: jd.Gaussian.full(jnp.array([[1.0, 2.0], [2.0, 1.0]])), "positive definite"),
    "full cov asymmetric": (lambda: jd.Gaussian.full(jnp.array([[1.0, 0.9], [0.0, 1.0]])), "symmetric"),
    "full cov not square": (lambda: jd.Gaussian.full(jnp.ones((2, 3))), "square"),
    "scale_tril not lower triangular": (lambda: jd.Gaussian(dim=2, scale_tril=jnp.ones((2, 2))), "lower triangular"),
    "full cov with NaN": (lambda: jd.Gaussian.full(jnp.array([[jnp.nan, 0.0], [0.0, 1.0]])), "positive definite"),
    "diagonal std not a vector": (lambda: jd.Gaussian.diagonal(jnp.ones((2, 2))), "std"),
    "direct std length != dim": (lambda: jd.Gaussian(dim=3, std=jnp.ones(2)), r"std.*\(3,\)"),
    "loc length != dim": (lambda: jd.Gaussian.isotropic(3, 1.0, loc=jnp.ones(2)), r"loc.*\(3,\)"),
    "loc length 1 for dim 3": (lambda: jd.Gaussian.isotropic(3, 1.0, loc=jnp.ones(1)), r"loc.*\(3,\)"),
    "Gaussian without std or scale_tril": (lambda: jd.Gaussian(dim=3).sample(KEY), "isotropic, diagonal, or full"),
    "StudentT negative int df": (lambda: jd.StudentT(3, df=-1), "df must be positive"),
    "StudentT zero int scale": (lambda: jd.StudentT(3, scale=0), "scale must be positive"),
    "StudentT scale length != dim": (lambda: jd.StudentT(3, scale=jnp.ones(2)), r"scale.*\(3,\)"),
    "Laplace negative int scale": (lambda: jd.Laplace(2, scale=-1), "scale must be positive"),
    "Cauchy NaN loc": (lambda: jd.Cauchy(2, loc=jnp.array([0.0, jnp.nan])), "loc.*finite"),
    "PointMass scalar value": (lambda: jd.PointMass(jnp.array(1.0)), "PointMass value"),
    "Linear offset wrong length": (lambda: jd.Linear(jnp.eye(3), offset=jnp.ones(2)), r"offset.*\(3,\)"),
    "Linear offset length 1 for dim 3": (lambda: jd.Linear(jnp.eye(3), offset=jnp.ones(1)), r"offset.*\(3,\)"),
    "Linear matrix not 2D": (lambda: jd.Linear(jnp.ones(3)), "matrix"),
    "Linear matrix with NaN": (lambda: jd.Linear(jnp.array([[1.0, jnp.nan]])), "matrix.*finite"),
    "Selector duplicate indices": (lambda: jd.Selector(4, (1, 1)), "distinct"),
    "Selector non-integer indices": (lambda: jd.Selector(4, (0.5, 1.0)), "integer"),
    "Selector.every stride 0": (lambda: jd.Selector.every(4, 0), "stride"),
    "TanhSquared non-square B": (lambda: jd.TanhSquared(jnp.ones((3, 4))), "square"),
    "Additive with a plain function": (lambda: jd.Additive(lambda x: x, jd.Gaussian.isotropic(2, 1.0)), "jd.Function"),
    "Poisson with a plain function": (lambda: jd.Poisson(lambda x: x), "jd.Function"),
    "initial law is conditional": (lambda: jd.StateSpaceModel(TRANSITION, TRANSITION, OBS), "initial"),
    "transition is not conditional": (lambda: jd.StateSpaceModel(jd.Gaussian.isotropic(4, 1.0), jd.Gaussian.isotropic(4, 1.0), OBS), "transition"),
    "Lorenz96 dim below 4": (lambda: jd.Lorenz96(dim=3), "dim >= 4"),
    "Lorenz96 NaN dt": (lambda: jd.Lorenz96(dim=8, dt=jnp.nan), "dt must be positive"),
    "Lorenz96 negative dt": (lambda: jd.Lorenz96(dim=8, dt=-0.05), "dt must be positive"),
    "Lorenz63 infinite sigma": (lambda: jd.Lorenz63(sigma=jnp.inf), "sigma must be finite"),
    "Lorenz96TwoScale zero amplitude_b": (lambda: jd.Lorenz96TwoScale(amplitude_b=0.0), "amplitude_b must be positive"),
    "TanhSquared offset wrong length": (lambda: jd.TanhSquared(jnp.eye(3), offset=jnp.ones(2)), r"offset.*\(3,\)"),
    "TanhSquared offset length 1 for dim 3": (lambda: jd.TanhSquared(jnp.eye(3), offset=jnp.ones(1)), r"offset.*\(3,\)"),
    "TanhSquared NaN rho": (lambda: jd.TanhSquared(jnp.eye(3), rho=jnp.nan), "rho must be finite"),
    "Additive with a matrix as map": (lambda: jd.Additive(jnp.eye(2), jd.Gaussian.isotropic(2, 1.0)), "jd.Linear"),
    "Additive with an array as noise": (lambda: jd.Additive(jd.Linear(jnp.eye(2)), jnp.ones(2)), "noise must be a law"),
    "Multiplicative with an array as noise": (lambda: jd.Multiplicative(jd.Linear(jnp.eye(2)), jnp.ones(2)), "noise must be a law"),
    "Embedded with an array as law": (lambda: jd.Embedded(jnp.ones(2), jnp.ones((3, 2))), "law must be a law"),
    "initial is an array": (lambda: jd.StateSpaceModel(jnp.zeros(4), TRANSITION, OBS), "initial must be a law"),
    "Embedded matrix columns != law dim": (lambda: jd.Embedded(jd.Gaussian.isotropic(3, 1.0), jnp.ones((4, 2))), "3 columns"),
    "Embedded matrix not 2D": (lambda: jd.Embedded(jd.Gaussian.isotropic(2, 1.0), jnp.ones(3)), "matrix"),
    "Embedded matrix with NaN": (lambda: jd.Embedded(jd.Gaussian.isotropic(2, 1.0), jnp.array([[jnp.nan, 0.0]])), "matrix.*finite"),
    "Precomposed map dim != law in_dim": (lambda: jd.Precomposed(OBS, jd.Selector(6, (0, 1))), "in_dim"),
    "Lagged non-square transition": (lambda: jd.Lagged(OBS, 2), "R\\^D"),
    "History transition size != initial": (lambda: jd.History(jd.Gaussian.isotropic(3, 1.0), TRANSITION, 2), "initial.dim = 3"),
}

# Sizes, lags, and counts, each swept over 2.5, 0, and True. Before validation these were accepted
# (True counts as 1), truncated (int(2.5)), or failed later with a TypeError far from the argument.
SIZES = {
    "Unstructured dim": (lambda v: jd.Unstructured(v), "dim"),
    "Ring n": (lambda v: jd.Ring(v), "n"),
    "Torus2D height": (lambda v: jd.Torus2D(v, 3), "height"),
    "Torus2D width": (lambda v: jd.Torus2D(3, v), "width"),
    "Gaussian dim": (lambda v: jd.Gaussian.isotropic(v, 1.0), "dim"),
    "StudentT dim": (lambda v: jd.StudentT(v), "dim"),
    "Cauchy dim": (lambda v: jd.Cauchy(v), "dim"),
    "Laplace dim": (lambda v: jd.Laplace(v), "dim"),
    "GaussianMixture dim": (lambda v: jd.GaussianMixture(v), "dim"),
    "Selector in_dim": (lambda v: jd.Selector(v, (0,)), "in_dim"),
    "Selector.every stride": (lambda v: jd.Selector.every(4, v), "stride"),
    "Elementwise degree": (lambda v: jd.Elementwise(jd.Selector(2, (0, 1)), degree=v), "degree"),
    "Function in_dim": (lambda v: jd.Function(jnp.sin, v, 2), "in_dim"),
    "Function dim": (lambda v: jd.Function(jnp.sin, 2, v), "dim"),
    "Lagged lags": (lambda v: jd.Lagged(TRANSITION, v), "lags"),
    "History lags": (lambda v: jd.History(jd.Gaussian.isotropic(4, 1.0), TRANSITION, v), "lags"),
    "delayed lags": (lambda v: jd.delayed(MODEL, v), "lags"),
    "simulate n_steps": (lambda v: MODEL.simulate(KEY, v), "n_steps"),
    "Lorenz63 substeps": (lambda v: jd.Lorenz63(substeps=v), "substeps"),
    "Lorenz96 dim": (lambda v: jd.Lorenz96(dim=v), "dim"),
    "Lorenz96 substeps": (lambda v: jd.Lorenz96(dim=8, substeps=v), "substeps"),
    "Lorenz96TwoScale n_slow": (lambda v: jd.Lorenz96TwoScale(n_slow=v), "n_slow"),
    "Lorenz96TwoScale n_fast": (lambda v: jd.Lorenz96TwoScale(n_fast=v), "n_fast"),
    "Lorenz96TwoScale substeps": (lambda v: jd.Lorenz96TwoScale(substeps=v), "substeps"),
    "KuramotoSivashinsky num_points": (lambda v: jd.KuramotoSivashinsky(num_points=v), "num_points"),
    "KuramotoSivashinsky order": (lambda v: jd.KuramotoSivashinsky(order=v), "order"),
    "KolmogorovFlow resolution": (lambda v: jd.KolmogorovFlow(resolution=v), "resolution"),
    "KolmogorovFlow forcing_wavenumber": (lambda v: jd.KolmogorovFlow(forcing_wavenumber=v), "forcing_wavenumber"),
    "linear_gaussian dim": (lambda v: jd.problems.linear_gaussian(dim=v), "dim"),
    "linear_gaussian_full state_dim": (lambda v: jd.problems.linear_gaussian_full(state_dim=v), "state_dim"),
    "linear_gaussian_full obs_dim": (lambda v: jd.problems.linear_gaussian_full(obs_dim=v), "obs_dim"),
    "advection_diffusion grid_shape": (lambda v: jd.problems.advection_diffusion((v,)), "grid_shape entry"),
    "advection_diffusion obs_every": (lambda v: jd.problems.advection_diffusion((16,), obs_every=v), "obs_every"),
    "integrated_random_walk order": (lambda v: jd.problems.integrated_random_walk(order=v), "order"),
    "kolmogorov obs_per_side": (lambda v: jd.problems.kolmogorov(obs_per_side=v), "obs_per_side"),
    "stochastic_volatility dim": (lambda v: jd.problems.stochastic_volatility(dim=v), "dim"),
    "nonlinear_poisson state_dim": (lambda v: jd.problems.nonlinear_poisson(state_dim=v), "state_dim"),
    "nonlinear_poisson obs_dim": (lambda v: jd.problems.nonlinear_poisson(obs_dim=v), "obs_dim"),
}

# Step counts that may be zero (no spin-up), swept over 2.5, -1, and True.
STEP_COUNTS = {
    "dynamics spinup n_steps": (lambda v: jd.Lorenz96(dim=8).spinup(jnp.ones(8), v), "n_steps"),
    "preset n_spinup": (lambda v: jd.problems.lorenz96(dim=8, n_spinup=v), "n_spinup"),
}

CALLS = {
    "Poisson negative count": (lambda: jd.Poisson(jd.Linear(jnp.eye(2))).log_prob(jnp.array([-1.0, 2.0]), jnp.zeros(2)), "counts"),
    "Poisson fractional count": (lambda: jd.Poisson(jd.Linear(jnp.eye(2))).log_prob(jnp.array([0.5, 2.0]), jnp.zeros(2)), "counts"),
    "simulate NaN x0": (lambda: MODEL.simulate(KEY, 3, x0=jnp.full(4, jnp.nan)), "x0.*finite"),
    "oracle observations wrong width": (lambda: jd.KalmanOracle.from_ssm(MODEL).filter(jnp.zeros((5, 3))), r"observations.*\(T, 2\)"),
    "oracle observations 1D": (lambda: jd.KalmanOracle.from_ssm(MODEL).filter(jnp.zeros(5)), r"observations.*\(T, 2\)"),
    "oracle observations NaN": (lambda: jd.KalmanOracle.from_ssm(MODEL).filter(jnp.full((5, 2), jnp.nan)), "observations.*finite"),
    "oracle smoother with singular prediction": (
        lambda: jd.KalmanOracle.from_ssm(MODEL.replace(initial=jd.PointMass(jnp.ones(4)),
                                                       transition=jd.Additive(jd.Linear(0.9 * jnp.eye(4))))).smooth(jnp.zeros((5, 2))),
        "singular"),
    "oracle filter with singular innovation": (
        lambda: jd.KalmanOracle.from_ssm(jd.StateSpaceModel(jd.PointMass(jnp.ones(2)), jd.Additive(jd.Linear(0.9 * jnp.eye(2))),
                                                            jd.Additive(jd.Selector(2, (0,))))).filter(jnp.zeros((3, 1))),
        "singular"),
    "spread_skill_ratio one member": (lambda: metrics.spread_skill_ratio(jnp.ones((5, 1, 3)), jnp.zeros((5, 3))), "N >= 2"),
    "metrics NaN ensemble":(lambda: metrics.rmse(jnp.full((3, 5, 2), jnp.nan), jnp.zeros((3, 2))), "ensemble.*finite"),
    "metrics NaN truth": (lambda: metrics.crps(jnp.zeros((3, 5, 2)), jnp.full((3, 2), jnp.nan)), "truth.*finite"),
    "crps_gaussian zero std": (lambda: metrics.crps_gaussian(jnp.zeros(2), jnp.zeros(2), jnp.ones(2)), "std must be positive"),
    "Embedded log_prob": (lambda: jd.Embedded(jd.Gaussian.isotropic(1, 1.0), jnp.ones((2, 1))).log_prob(jnp.zeros(2)), "no density"),
    "crps_gaussian shape mismatch": (lambda: metrics.crps_gaussian(jnp.zeros(3), jnp.ones(2), jnp.ones(2)), "same shape"),
}

PRESETS = {
    "linear_gaussian obs_every 0": (lambda: jd.problems.linear_gaussian(obs_every=0), "obs_every"),
    "lorenz96 obs_every 0": (lambda: jd.problems.lorenz96(obs_every=0), "obs_every"),
    "linear_gaussian_full negative model_error_std": (lambda: jd.problems.linear_gaussian_full(model_error_std=-0.3), "model_error_std"),
    "linear_gaussian_full zero obs_std": (lambda: jd.problems.linear_gaussian_full(obs_std=0.0), "obs_std"),
    "integrated_random_walk negative noise_std": (lambda: jd.problems.integrated_random_walk(noise_std=-1.0), "noise_std"),
    "advection_diffusion negative model_error_std": (lambda: jd.problems.advection_diffusion((16,), model_error_std=-0.2), "model_error_std"),
    "advection_diffusion negative dt": (lambda: jd.problems.advection_diffusion((16,), dt=-1.0), "dt"),
    "advection_diffusion negative diffusivity": (lambda: jd.problems.advection_diffusion((16,), diffusivity=-1.0), "diffusivity"),
    "advection_diffusion grid_shape as an int": (lambda: jd.problems.advection_diffusion(256), r"grid_shape must be \(n,\)"),
    "advection_diffusion nugget above 1": (lambda: jd.problems.advection_diffusion((16,), nugget=1.5), "nugget"),
    "stochastic_volatility beta 0": (lambda: jd.problems.stochastic_volatility(beta=0.0), "beta"),
    "stochastic_volatility sigma negative": (lambda: jd.problems.stochastic_volatility(sigma=-0.1), "sigma"),
    "advection_diffusion empty forcing_mask": (lambda: jd.problems.advection_diffusion((16,), forcing_mask=np.zeros(16, dtype=bool)), "forcing_mask"),
    "advection_diffusion forcing_mask wrong shape": (lambda: jd.problems.advection_diffusion((16,), forcing_mask=np.ones(8, dtype=bool)), "forcing_mask"),
    "integrated_random_walk dt 0": (lambda: jd.problems.integrated_random_walk(dt=0.0), "dt"),
    "integrated_random_walk unknown discretization": (lambda: jd.problems.integrated_random_walk(discretization="rk4"), "discretization"),
}


@pytest.mark.parametrize("name", CONSTRUCTION)
def test_invalid_construction_raises(name):
    build, message = CONSTRUCTION[name]
    with pytest.raises(ValueError, match=message):
        build()


@pytest.mark.parametrize("value", [2.5, 0, True])
@pytest.mark.parametrize("name", SIZES)
def test_sizes_must_be_positive_integers(name, value):
    build, argument = SIZES[name]
    with pytest.raises(ValueError, match=rf"\b{argument} must be a positive (odd )?integer"):
        build(value)


@pytest.mark.parametrize("value", [2.5, -1, True])
@pytest.mark.parametrize("name", STEP_COUNTS)
def test_step_counts_must_be_nonnegative_integers(name, value):
    build, argument = STEP_COUNTS[name]
    with pytest.raises(ValueError, match=rf"\b{argument} must be a nonnegative integer"):
        build(value)


def test_zero_spinup_is_allowed():
    model = jd.problems.lorenz96(dim=8, n_spinup=0, attractor_seed=3)
    np.testing.assert_array_equal(model.initial.loc, jd.Lorenz96(dim=8).initial_condition(jax.random.PRNGKey(3)))


@pytest.mark.parametrize("name", CALLS)
def test_invalid_call_raises(name):
    call, message = CALLS[name]
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize("name", PRESETS)
def test_invalid_preset_argument_raises(name):
    build, message = PRESETS[name]
    with pytest.raises(ValueError, match=message):
        build()


@pytest.mark.parametrize("options, message", [
    ({"phi": 1.0}, "phi.*scalar.*< 1"),
    ({"phi": -1.0}, "phi.*scalar.*< 1"),
    ({"phi": np.nan}, "phi.*scalar.*< 1"),
    ({"phi": np.inf}, "phi.*scalar.*< 1"),
    ({"phi": np.array([0.9])}, "phi.*scalar"),
    ({"model_error_std": 0.0}, "model_error_std.*positive"),
    ({"model_error_std": -0.1}, "model_error_std.*positive"),
    ({"model_error_std": np.nan}, "model_error_std.*finite"),
    ({"model_error_std": np.array([0.5])}, "model_error_std.*scalar"),
    ({"obs_std": 0.0}, "obs_std.*positive"),
    ({"obs_std": np.inf}, "obs_std.*finite"),
    ({"obs_std": np.array([0.1])}, "obs_std.*scalar"),
])
def test_invalid_quadratic_observation_parameters(options, message):
    with pytest.raises(ValueError, match=message):
        jd.problems.quadratic_observation(**options)


@pytest.mark.parametrize("parameter", ["phi", "model_error_std", "obs_std"])
@pytest.mark.parametrize("value", [0.2 + 0.1j, "0.2", True, None])
def test_quadratic_parameters_must_be_real_scalars(parameter, value):
    with pytest.raises(ValueError, match=f"{parameter}.*real scalar"):
        jd.problems.quadratic_observation(**{parameter: value})


def test_python_lists_are_accepted_wherever_arrays_are():
    # Before conversion at construction, these built and then failed far away ('list' has no .shape).
    x = jnp.array([1.0, 2.0])
    np.testing.assert_allclose(jd.Linear([[0.0, 1.0], [1.0, 0.0]], offset=[1.0, -1.0])(x), [3.0, 0.0])
    np.testing.assert_allclose(jd.Gaussian.isotropic(2, 1.0, loc=[5.0, -5.0]).sample(KEY, (20_000,)).mean(0), [5.0, -5.0], atol=0.05)
    assert jd.PointMass([1.0, 2.0]).dim == 2
    assert jd.Embedded(jd.Gaussian.isotropic(1, 1.0), [[1.0], [0.0]]).dim == 2
    np.testing.assert_allclose(jd.TanhSquared([[0.0, 0.0], [0.0, 0.0]], rho=1.0, offset=[0.0, 0.0])(x), x)


def test_valid_models_still_work_under_jit_vmap_and_rebuilds():
    """The checks above must not break the transformations the library promises."""
    traced = jax.jit(lambda m, k: m.simulate(k, 5).states)(MODEL, KEY)
    assert bool(jnp.all(jnp.isfinite(traced)))
    batched = jax.vmap(lambda s: jd.Gaussian.isotropic(3, s, loc=1.0))(jnp.array([0.5, 1.0]))
    assert batched.loc.shape == (2, 3)
    shapes = jax.tree.map(jnp.shape, MODEL)  # tuples as leaves: a common debugging rebuild
    assert shapes.geometry == MODEL.geometry
    grad = jax.grad(lambda s: jd.StudentT(3, df=4.0, scale=s).log_prob(jnp.ones(3)))(0.7)
    assert bool(jnp.isfinite(grad))
