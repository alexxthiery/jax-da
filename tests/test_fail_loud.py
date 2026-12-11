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


@pytest.mark.parametrize("name", ["enkf", "etkf", "letkf"])
@pytest.mark.parametrize("argument, value, message", [
    ("forecast", jnp.ones((1, 2)), "forecast.*N >= 2"),
    ("forecast", jnp.ones(2), "forecast.*shape"),
    ("forecast", jnp.ones((3, 0)), "forecast.*D >= 1"),
    ("forecast", jnp.ones((3, 3)), "forecast.*dimension"),
    ("forecast", jnp.full((3, 2), jnp.nan), "forecast.*finite"),
    ("forecast", jnp.ones((3, 2), dtype=complex), "forecast.*real"),
    ("y", jnp.ones((1, 2)), "y.*shape"),
    ("y", jnp.full(2, jnp.inf), "y.*finite"),
    ("y", jnp.ones(2, dtype=complex), "y.*real"),
    ("inflation", 0., "inflation.*positive"),
    ("inflation", -1., "inflation.*positive"),
    ("inflation", jnp.nan, "inflation.*finite"),
    ("inflation", jnp.ones(2), "inflation.*scalar"),
    ("inflation", 1j, "inflation.*real"),
    ("inflation", True, "inflation.*real"),
    ("inflation", "1.0", "inflation.*real"),
    ("inflation", None, "inflation.*real"),
])
def test_analysis_rejects_invalid_arguments(name, argument, value, message):
    options = dict(forecast=jnp.arange(6.).reshape(3, 2), y=jnp.ones(2),
                   observation=jd.Additive(jd.Selector(2, (0, 1)), jd.Gaussian.isotropic(2, 0.5)))
    options[argument] = value
    if name == "enkf":
        options["key"] = KEY
    if name == "letkf":
        options["localization"] = jnp.ones((2, 2))
    with pytest.raises(ValueError, match=message):
        getattr(jd.filters, name)(**options)


@pytest.mark.parametrize("observation", [jd.Additive(jd.Selector(2, (0, 1))),
                                        jd.Additive(jd.Selector(2, (0, 1)), jd.StudentT(2)),
                                        jd.Poisson(jd.Selector(2, (0, 1)))])
@pytest.mark.parametrize("name", ["enkf", "etkf", "letkf"])
def test_analysis_names_the_required_observation_family(name, observation):
    options = {"key": KEY} if name == "enkf" else {}
    if name == "letkf":
        options["localization"] = jnp.ones((2, 2))
    with pytest.raises(ValueError, match="observation.*Additive.*Gaussian"):
        getattr(jd.filters, name)(jnp.ones((3, 2)), jnp.ones(2), observation, **options)


@pytest.mark.parametrize("weights, message", [(jnp.ones((2, 1)), "localization.*shape"),
                                             (jnp.full((2, 2), -0.1), "localization.*\\[0, 1\\]"),
                                             (jnp.full((2, 2), 1.1), "localization.*\\[0, 1\\]"),
                                             (jnp.full((2, 2), jnp.nan), "localization.*finite"),
                                             (jnp.ones((2, 2), dtype=complex), "localization.*real")])
def test_letkf_rejects_invalid_localization(weights, message):
    obs = jd.Additive(jd.Selector(2, (0, 1)), jd.Gaussian.isotropic(2, 0.5))
    with pytest.raises(ValueError, match=message):
        jd.filters.letkf(jnp.ones((3, 2)), jnp.ones(2), obs, weights)


@pytest.mark.parametrize("options, message", [
    ({"in_dim": 0}, "in_dim.*positive integer"),
    ({"map": lambda x: x}, "LocalMap map.*map"),
    ({"map": jd.Selector(2, (0, 1))}, "LocalMap map.*dim == 1"),
    ({"indices": ()}, "indices.*nonempty"),
    ({"indices": [(0, 1)]}, "indices.*tuple"),
    ({"indices": ((0,),)}, "indices.*length"),
    ({"indices": ((0, 3),)}, "indices.*integers"),
    ({"indices": ((0, True),)}, "indices.*integers"),
    ({"indices": ((0, 0),)}, "indices.*distinct"),
])
def test_local_map_rejects_invalid_structure(options, message):
    arguments = dict(map=jd.Linear(jnp.array([[1., 0.5]])), in_dim=3, indices=((0, 1), (1, 2)))
    arguments.update(options)
    with pytest.raises(ValueError, match=message):
        jd.LocalMap(**arguments)


@pytest.mark.parametrize("options, message", [
    ({"law": jd.Gaussian.isotropic(1, 1.)}, "law.*conditional"),
    ({"state_indices": [0]}, "state_indices.*tuple"),
    ({"observation_indices": ()}, "observation_indices.*length"),
    ({"state_indices": (-1,)}, "state_indices.*nonnegative"),
    ({"observation_indices": (True,)}, "observation_indices.*integers"),
])
def test_likelihood_factor_rejects_invalid_structure(options, message):
    arguments = dict(law=jd.Additive(jd.Selector(1, (0,)), jd.Gaussian.isotropic(1, 1.)),
                     state_indices=(0,), observation_indices=(0,))
    arguments.update(options)
    with pytest.raises(ValueError, match=message):
        jd.LikelihoodFactor(**arguments)


def test_optional_factor_capabilities_fail_explicitly_when_unsupported():
    for noise in (None, jd.StudentT(2)):
        obs = jd.Additive(jd.Selector(2, (0, 1)), noise)
        with pytest.raises(ValueError, match="noise.*log_prob_parts"):
            obs.log_prob_parts(jnp.ones(2), jnp.zeros(2))
        with pytest.raises(ValueError, match="factors.*Gaussian"):
            _ = obs.factors
    obs = jd.Additive(jd.Selector(2, (0, 1)), jd.Gaussian.isotropic(2, 1.))
    with pytest.raises(ValueError, match="out.shape"):
        obs.log_prob_parts(jnp.ones(3), jnp.zeros(2))
    with pytest.raises(ValueError, match="x.shape"):
        obs.log_prob_parts(jnp.ones(2), jnp.zeros(3))
    with pytest.raises(ValueError, match="x.shape"):
        obs.noise.log_prob_parts(jnp.zeros(3))


@pytest.mark.parametrize("name", ["enkf", "etkf", "letkf"])
@pytest.mark.parametrize("bad_prediction", ["unbatched", "nonfinite"])
def test_analysis_rejects_invalid_observation_predictions(name, bad_prediction):
    class Unbatched:
        in_dim = dim = 2

        def __call__(self, x):
            return jnp.zeros(2)  # ignores the ensemble axis: a realistic custom-map mistake

    map = (Unbatched() if bad_prediction == "unbatched" else
           jd.Function(lambda x: jnp.full(2, jnp.inf), 2, 2))
    obs = jd.Additive(map, jd.Gaussian.isotropic(2, 0.5))
    options = {"key": KEY} if name == "enkf" else {}
    if name == "letkf":
        options["localization"] = jnp.ones((2, 2))
    message = "observation mean.*shape" if bad_prediction == "unbatched" else "observation mean.*finite"
    with pytest.raises(ValueError, match=message):
        getattr(jd.filters, name)(jnp.ones((3, 2)), jnp.ones(2), obs, **options)


@pytest.mark.parametrize("name", ["enkf", "etkf", "letkf"])
def test_eager_analysis_detects_invalid_noise_from_a_model_rebuild(name):
    noise = jd.Gaussian.isotropic(2, 0.5)
    original_std = noise.std
    # Optimizer/tree rebuilds deliberately skip constructor checks. A corrupted
    # noise scale must still be detected before the analysis update.
    noise = jax.tree.map(lambda value: jnp.full_like(value, jnp.nan)
                        if value is original_std else value, noise)
    obs = jd.Additive(jd.Selector(2, (0, 1)), noise)
    options = {"key": KEY} if name == "enkf" else {}
    if name == "letkf":
        options["localization"] = jnp.ones((2, 2))
    with pytest.raises(ValueError, match="observation.noise.std.*finite"):
        getattr(jd.filters, name)(jnp.arange(6.).reshape(3, 2), jnp.ones(2), obs, **options)


@pytest.mark.parametrize("name", ["hard_cutoff", "gaspari_cohn"])
@pytest.mark.parametrize("argument, value, message", [
    ("distances", jnp.array([-1., 0.]), "distances.*nonnegative"),
    ("distances", jnp.array([jnp.nan]), "distances.*finite"),
    ("distances", jnp.array([1j]), "distances.*real"),
    ("cutoff", 0., "cutoff.*positive"),
    ("cutoff", -1., "cutoff.*positive"),
    ("cutoff", jnp.inf, "cutoff.*finite"),
    ("cutoff", jnp.array([1.]), "cutoff.*scalar"),
    ("cutoff", "1.0", "cutoff.*real"),
])
def test_distance_weights_reject_invalid_inputs(name, argument, value, message):
    options = dict(distances=jnp.array([0., 1.]), cutoff=2.)
    options[argument] = value
    with pytest.raises(ValueError, match=message):
        getattr(jd.localization, name)(**options)


@pytest.mark.parametrize("weights, message", [
    (jnp.ones(2), "weights.*shape"),
    (jnp.ones((0, 2)), "weights.*positive"),
    (jnp.ones((2, 0)), "weights.*positive"),
    (jnp.array([[1.1]]), "weights.*\\[0, 1\\]"),
    (jnp.array([[-0.1]]), "weights.*\\[0, 1\\]"),
    (jnp.array([[jnp.inf]]), "weights.*finite"),
    (jnp.array([[1j]]), "weights.*real"),
])
def test_compaction_rejects_invalid_weights(weights, message):
    with pytest.raises(ValueError, match=message):
        jd.localization.compact(weights)


def test_compaction_is_explicitly_outside_jit():
    with pytest.raises(ValueError, match="compact.*outside jit"):
        jax.jit(jd.localization.compact)(jnp.ones((2, 3)))


@pytest.mark.parametrize("indices, weights, message", [
    (jnp.ones((2, 1)), jnp.ones((2, 1)), "observation_indices.*integer"),
    (jnp.ones((2, 1), dtype=bool), jnp.ones((2, 1)), "observation_indices.*integer"),
    ("bad", jnp.ones((2, 1)), "observation_indices.*integer"),
    (jnp.zeros((2, 2), dtype=int), jnp.ones((2, 1)), "observation_indices.*shape"),
    (jnp.array([[0], [-2]]), jnp.ones((2, 1)), "observation_indices.*valid"),
    (jnp.array([[0], [2]]), jnp.ones((2, 1)), "observation_indices.*valid"),
    (jnp.array([[0, 0], [0, 1]]), jnp.ones((2, 2)), "observation_indices.*distinct"),
    (jnp.array([[0], [-1]]), jnp.ones((2, 1)), "padding.*zero"),
    (jnp.zeros((2, 0), dtype=int), jnp.ones((2, 0)), "observation_indices.*shape"),
])
def test_letkf_rejects_invalid_compact_neighborhoods(indices, weights, message):
    obs = jd.Additive(jd.Selector(2, (0, 1)), jd.Gaussian.isotropic(2, 0.5))
    with pytest.raises(ValueError, match=message):
        jd.filters.letkf(jnp.ones((3, 2)), jnp.ones(2), obs, weights, observation_indices=indices)


@pytest.mark.parametrize("taper, message", [
    (jnp.ones((3, 2)), "covariance_taper.*shape"),
    (jnp.array([[1., 0.3], [0., 1.]]), "covariance_taper.*symmetric"),
    (2 * jnp.eye(2), "covariance_taper.*unit diagonal"),
    (jnp.array([[1., 1.2], [1.2, 1.]]), "covariance_taper.*positive semidefinite"),
    (jnp.full((2, 2), jnp.nan), "covariance_taper.*finite"),
    (jnp.eye(2, dtype=complex), "covariance_taper.*real"),
])
def test_enkf_rejects_invalid_covariance_tapers(taper, message):
    obs = jd.Additive(jd.Selector(2, (0, 1)), jd.Gaussian.isotropic(2, 0.5))
    with pytest.raises(ValueError, match=message):
        jd.filters.enkf(jnp.ones((3, 2)), jnp.ones(2), obs, KEY, covariance_taper=taper)


def test_enkf_covariance_taper_does_not_silently_linearize_nonlinear_observations():
    obs = jd.Additive(jd.Function(lambda x: x ** 2, 2, 2), jd.Gaussian.isotropic(2, 0.5))
    with pytest.raises(ValueError, match="covariance_taper.*Linear or Selector"):
        jd.filters.enkf(jnp.ones((3, 2)), jnp.ones(2), obs, KEY, covariance_taper=jnp.eye(2))


METRIC_ADDITIONS = {
    "acc": lambda e, y: metrics.anomaly_correlation(e, y, jnp.zeros(2)),
    "nis": lambda e, y: metrics.normalized_innovation_squared(e, y, jnp.eye(2)),
    "variogram": lambda e, y: metrics.variogram_score(e, y),
    "fair energy": lambda e, y: metrics.energy_score(e, y, fair=True),
    "average ranks": lambda e, y: metrics.rank_histogram(e, y, tie_method="average"),
}


@pytest.mark.parametrize("name", METRIC_ADDITIONS)
@pytest.mark.parametrize("ensemble, truth, message", [
    (jnp.ones((3, 2), dtype=complex), jnp.ones(2), "ensemble.*real"),
    (jnp.ones((3, 2)), jnp.ones(2, dtype=complex), "truth.*real"),
    (jnp.full((3, 2), jnp.nan), jnp.ones(2), "ensemble.*finite"),
    (jnp.ones((3, 2)), jnp.full(2, jnp.inf), "truth.*finite"),
    (jnp.ones((3, 2)), jnp.ones(3), "matching"),
    (jnp.ones((0, 2)), jnp.ones(2), "ensemble.*positive"),
    (jnp.ones((3, 0)), jnp.ones(0), "ensemble.*positive"),
])
def test_new_metric_inputs_fail_with_the_argument_named(name, ensemble, truth, message):
    with pytest.raises(ValueError, match=message):
        METRIC_ADDITIONS[name](ensemble, truth)


@pytest.mark.parametrize("climatology, message", [
    (jnp.ones(1), "climatology.*shape"),
    (jnp.full(2, jnp.nan), "climatology.*finite"),
    (jnp.ones(2, dtype=complex), "climatology.*real"),
])
def test_acc_rejects_invalid_climatology(climatology, message):
    with pytest.raises(ValueError, match=message):
        metrics.anomaly_correlation(jnp.arange(6.).reshape(3, 2), jnp.ones(2), climatology)


@pytest.mark.parametrize("ensemble, truth", [(jnp.zeros((3, 2)), jnp.ones(2)),
                                            (jnp.ones((3, 2)), jnp.zeros(2))])
def test_acc_does_not_invent_a_score_for_zero_anomaly_norms(ensemble, truth):
    with pytest.raises(ValueError, match="undefined.*zero anomaly norm"):
        metrics.anomaly_correlation(ensemble, truth, jnp.zeros(2))


@pytest.mark.parametrize("covariance, message", [
    (jnp.ones(2), "noise_cov.*shape"),
    (jnp.array([[1., 0.2], [0., 1.]]), "noise_cov.*symmetric"),
    (jnp.array([[1., 2.], [2., 1.]]), "noise_cov.*positive semidefinite"),
    (jnp.full((2, 2), jnp.nan), "noise_cov.*finite"),
    (jnp.eye(2, dtype=complex), "noise_cov.*real"),
])
def test_nis_rejects_invalid_noise_covariance(covariance, message):
    with pytest.raises(ValueError, match=message):
        metrics.normalized_innovation_squared(jnp.arange(6.).reshape(3, 2), jnp.ones(2), covariance)


def test_nis_does_not_use_a_pseudoinverse_for_a_singular_innovation_covariance():
    with pytest.raises(ValueError, match="innovation covariance.*positive definite"):
        metrics.normalized_innovation_squared(jnp.zeros((3, 2)), jnp.ones(2), jnp.zeros((2, 2)))


@pytest.mark.parametrize("name", ["nis", "fair energy"])
def test_covariance_and_fair_scores_require_two_members(name):
    with pytest.raises(ValueError, match="N >= 2"):
        METRIC_ADDITIONS[name](jnp.ones((1, 2)), jnp.ones(2))


def test_rank_tie_method_is_explicit():
    with pytest.raises(ValueError, match="tie_method"):
        metrics.rank_histogram(jnp.ones((3, 2)), jnp.ones(2), tie_method="random")


@pytest.mark.parametrize("options, message", [
    ({"p": 0.}, "p.*positive"),
    ({"p": -0.5}, "p.*positive"),
    ({"p": jnp.nan}, "p.*finite"),
    ({"p": jnp.array([0.5])}, "p.*scalar"),
    ({"pairs": jnp.array([[0., 1.]])}, "pairs.*integer"),
    ({"pairs": "bad"}, "pairs.*integer"),
    ({"pairs": jnp.array([0, 1])}, "pairs.*shape"),
    ({"pairs": jnp.zeros((0, 2), dtype=int)}, "pairs.*shape"),
    ({"pairs": jnp.array([[-1, 0]])}, "pairs.*valid"),
    ({"pairs": jnp.array([[0, 2]])}, "pairs.*valid"),
    ({"pairs": jnp.array([[0, 0]])}, "pairs.*distinct"),
    ({"weights": jnp.ones(2)}, "weights.*shape"),
    ({"weights": jnp.zeros(1)}, "weights.*positive sum"),
    ({"weights": -jnp.ones(1)}, "weights.*nonnegative"),
    ({"weights": jnp.array([jnp.inf])}, "weights.*finite"),
    ({"weights": jnp.ones(1, dtype=complex)}, "weights.*real"),
])
def test_variogram_rejects_invalid_exponents_pairs_and_weights(options, message):
    with pytest.raises(ValueError, match=message):
        metrics.variogram_score(jnp.arange(6.).reshape(3, 2), jnp.ones(2), **options)


def test_variogram_requires_a_spatial_pair():
    with pytest.raises(ValueError, match="at least two state coordinates"):
        metrics.variogram_score(jnp.ones((3, 1)), jnp.ones(1))


@pytest.mark.parametrize("name, call, message", [
    ("complex rmse", lambda: metrics.rmse(jnp.ones((3, 2), dtype=complex), jnp.zeros(2)), "ensemble.*real"),
    ("complex crps", lambda: metrics.crps(jnp.ones((3, 2), dtype=complex), jnp.zeros(2)), "ensemble.*real"),
    ("empty spread", lambda: metrics.spread(jnp.empty((3, 0))), "positive.*dimensions"),
    ("zero over zero SSR", lambda: metrics.spread_skill_ratio(jnp.ones((3, 2)), jnp.ones(2)), "undefined.*zero"),
    ("positive over zero SSR", lambda: metrics.spread_skill_ratio(jnp.array([[0., 0.], [2., 2.]]), jnp.ones(2)), "undefined.*zero"),
    ("vector coverage level", lambda: metrics.coverage(jnp.ones((3, 2)), jnp.zeros(2), jnp.array([.5, .9])), "level.*scalar"),
    ("empty Gaussian CRPS", lambda: metrics.crps_gaussian(jnp.empty(0), jnp.empty(0), jnp.empty(0)), "positive.*dimension"),
    ("truthy fair", lambda: metrics.energy_score(jnp.ones((3, 2)), jnp.zeros(2), fair="yes"), "fair.*bool"),
    ("NaN normalize", lambda: metrics.normalized_innovation_squared(jnp.ones((3, 2)), jnp.zeros(2), jnp.eye(2), normalize=np.nan), "normalize.*bool"),
    ("complex covariance", lambda: jd.Gaussian.full(jnp.eye(2, dtype=complex)), "cov.*real"),
    ("complex likelihood", lambda: jd.Gaussian.isotropic(2, 1.).log_prob_parts(jnp.ones(2, dtype=complex)), "x.*real"),
])
def test_readiness_probe_rejects_undefined_or_silently_coerced_inputs(name, call, message):
    # Each input previously returned NaN, inf, a coerced score, or a cryptic error.
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize("bad_shape", ["extra output", "lost batch"])
def test_local_map_checks_actual_output_contract(bad_shape):
    class BrokenMap:
        in_dim = dim = 1

        def __call__(self, x):
            return jnp.concatenate((x, x), axis=-1) if bad_shape == "extra output" else x[0]

    mapping = jd.LocalMap(BrokenMap(), 2, ((0,), (1,)))
    with pytest.raises(ValueError, match="LocalMap map output.*shape"):
        mapping(jnp.ones((3, 2)))


def test_local_map_rejects_nonfinite_states():
    mapping = jd.LocalMap(jd.Selector(1, (0,)), 2, ((0,), (1,)))
    with pytest.raises(ValueError, match="x.*finite"):
        mapping(jnp.array([jnp.nan, 1.]))


@pytest.mark.parametrize("method, value", [("letkf", jnp.nan), ("etkf", -1.)])
def test_analysis_validates_rebuilt_noise_even_without_active_observations(method, value):
    noise = jd.Gaussian.isotropic(2, 1.)
    invalid = jax.tree.map(lambda leaf: jnp.full_like(leaf, value) if leaf is noise.std else leaf, noise)
    obs = jd.Additive(jd.Selector(2, (0, 1)), invalid)
    with pytest.raises(ValueError, match="observation.noise.std.*(finite|positive)"):
        if method == "letkf":
            jd.filters.letkf(jnp.ones((3, 2)), jnp.zeros(2), obs, jnp.zeros((2, 2)))
        else:
            jd.filters.etkf(jnp.ones((3, 2)), jnp.zeros(2), obs)


@pytest.mark.parametrize("std", [1j, jnp.array([1j, 1j])])
def test_gaussian_std_does_not_discard_imaginary_components(std):
    with pytest.raises(ValueError, match="std.*real"):
        jd.Gaussian(dim=2, std=std)


@pytest.mark.parametrize("factor", [jnp.diag(jnp.array([1., 0.])), -jnp.eye(2)])
def test_gaussian_cholesky_factor_requires_positive_diagonal(factor):
    with pytest.raises(ValueError, match="scale_tril.*positive diagonal"):
        jd.Gaussian(dim=2, scale_tril=factor)


@pytest.mark.parametrize("name", ["crps", "energy_score"])
@pytest.mark.parametrize("flag", ["yes", 1, None, jnp.array(True)])
def test_fair_flag_is_a_static_boolean(name, flag):
    with pytest.raises(ValueError, match="fair.*bool"):
        getattr(metrics, name)(jnp.ones((3, 2)), jnp.zeros(2), fair=flag)


def test_analysis_rejects_complex_predictions():
    obs = jd.Additive(jd.Function(lambda x: x + 1j, 2, 2), jd.Gaussian.isotropic(2, 1.))
    with pytest.raises(ValueError, match="observation mean.*real"):
        jd.filters.etkf(jnp.ones((3, 2)), jnp.zeros(2), obs)


def test_spread_skill_requires_a_nonempty_scoring_window():
    with pytest.raises(ValueError, match="spread_skill_ratio.*finite"):
        metrics.spread_skill_ratio(jnp.empty((0, 3, 2)), jnp.empty((0, 2)))


@pytest.mark.parametrize("field, value, message", [
    ("loc", jnp.ones(1), "loc.*shape"),
    ("loc", jnp.full(2, jnp.nan), "loc.*finite"),
    ("std", jnp.ones(1), "std.*shape"),
    ("std", jnp.ones(2, dtype=complex), "std.*real"),
    ("scale_tril", jnp.ones((1, 1)), "scale_tril.*shape"),
    ("scale_tril", -jnp.eye(2), "scale_tril.*positive"),
    ("scale_tril", jnp.full((2, 2), jnp.nan), "scale_tril.*finite"),
    ("scale_tril", jnp.eye(2, dtype=complex), "scale_tril.*real"),
])
def test_empty_local_analysis_cannot_hide_corrupted_noise_parameters(field, value, message):
    noise = jd.Gaussian.full(jnp.eye(2)) if field == "scale_tril" else jd.Gaussian.isotropic(2, 1.)
    original = getattr(noise, field)
    noise = jax.tree.map(lambda leaf: value if leaf is original else leaf, noise)
    obs = jd.Additive(jd.Selector(2, (0, 1)), noise)
    with pytest.raises(ValueError, match="observation.noise." + message):
        jd.filters.letkf(jnp.ones((3, 2)), jnp.zeros(2), obs, jnp.zeros((2, 2)))


def test_direct_cholesky_factor_cannot_be_complex():
    with pytest.raises(ValueError, match="scale_tril.*real"):
        jd.Gaussian(dim=2, scale_tril=jnp.eye(2, dtype=complex))


def test_empty_covariance_has_no_gaussian_dimension():
    with pytest.raises(ValueError, match="cov.*square"):
        jd.Gaussian.full(jnp.empty((0, 0)))
