"""End-to-end acceptance: algorithms written against the public API reach the exact answers."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import jax_da

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from bootstrap_pf_linear import bootstrap_pf  # noqa: E402
from enkf_lorenz96 import enkf  # noqa: E402
from letkf_lorenz96 import letkf as cycle_letkf  # noqa: E402


def test_particle_filter_is_consistent_with_the_kalman_oracle():
    ssm = jax_da.problems.linear_gaussian(dim=2, obs_every=1)
    traj = ssm.simulate(jax.random.PRNGKey(0), 10)
    exact = jax_da.KalmanOracle.from_ssm(ssm).filter(traj.observations)
    runs = 32
    keys = jax.random.split(jax.random.PRNGKey(1), runs)
    means, log_ev = jax.jit(jax.vmap(lambda k: bootstrap_pf(ssm, traj.observations, k, 5000)))(keys)
    # Filtering means: PF bias is O(1/N); the run average is within a few standard errors of the oracle.
    z = (means.mean(0) - exact.means) / (means.std(0, ddof=1) / np.sqrt(runs))
    assert float(jnp.abs(z).max()) < 4.5
    # Evidence: the PF estimate of Z (not log Z) is unbiased.
    ratio = jnp.exp(log_ev - exact.log_evidence)
    assert abs(float(ratio.mean()) - 1.0) < 4 * float(ratio.std(ddof=1)) / np.sqrt(runs)


def test_enkf_tracks_lorenz96_below_the_observation_noise():
    ssm = jax_da.problems.lorenz96()
    traj = ssm.simulate(jax.random.PRNGKey(0), 400)
    analyses = jax.jit(enkf, static_argnums=3)(ssm, traj.observations, jax.random.PRNGKey(1), 40)
    rmse = float(jax_da.metrics.rmse(analyses, traj.states)[100:].mean())
    assert rmse < 0.4  # observation noise std is 1.0
    assert 0.7 < float(jax_da.metrics.spread_skill_ratio(analyses[100:], traj.states[100:])) < 1.3


def test_enkf_matches_the_kalman_oracle_with_biased_observation_noise():
    # Without inflation and with many members the stochastic EnKF converges to the Kalman filter; a nonzero
    # noise mean must enter the innovation exactly once.
    base = jax_da.problems.linear_gaussian(dim=2, obs_every=1)
    ssm = base.replace(observation=jax_da.Additive(base.observation.map, jax_da.Gaussian.isotropic(2, 0.5, loc=2.0)))
    traj = ssm.simulate(jax.random.PRNGKey(0), 20)
    exact = jax_da.KalmanOracle.from_ssm(ssm).filter(traj.observations)
    analyses = jax.jit(enkf, static_argnums=3)(ssm, traj.observations, jax.random.PRNGKey(1), 4000, inflation=1.0)
    # Monte Carlo error of the mean is about posterior std / sqrt(N) = 0.4 / 63; a +loc bias would be 2.
    assert float(jnp.abs(analyses.mean(1) - exact.means).max()) < 0.1


def test_letkf_improves_over_a_free_run_with_sparse_spatial_observations():
    ssm = jax_da.problems.lorenz96(obs_every=2)
    truth = ssm.simulate(jax.random.PRNGKey(4), 200)
    key = jax.random.PRNGKey(5)
    distances = ssm.geometry.distances(ssm.observation.map.indices)
    weights = jnp.asarray(distances <= 4, dtype=truth.states.dtype)
    analyses = jax.jit(cycle_letkf, static_argnums=3)(ssm, truth.observations, key, 16, weights,
                                                   inflation=1.05)
    # Positive control against an otherwise identical simulation without analysis.
    # Same initial members and forecast keys isolate the effect of assimilation.
    k_init, k_run = jax.random.split(key)
    initial = ssm.sample_initial(k_init, (16,))
    def free_step(members, k):
        forecast = ssm.sample_transition(k, members)
        return forecast, forecast
    _, free = jax.lax.scan(free_step, initial, jax.random.split(k_run, 200))
    score = slice(50, None)
    skill = jax_da.metrics.rmse(analyses, truth.states)[score].mean()
    free_skill = jax_da.metrics.rmse(free, truth.states)[score].mean()
    assert float(skill) < 0.6 * float(free_skill)


def test_function_defined_model_is_filtered_by_the_generic_particle_filter():
    from custom_model import run

    rmse, truth_std = run(2000, n_steps=100)
    assert rmse < 0.5 * truth_std  # positive control: assimilation must beat the climatological spread


def test_generic_particle_filter_runs_on_non_additive_observation_models():
    # Positive control: on stochastic volatility and Poisson counts the filter must beat the truth's spread.
    for ssm in (jax_da.problems.stochastic_volatility(), jax_da.problems.nonlinear_poisson()):
        traj = ssm.simulate(jax.random.PRNGKey(0), 200)
        means, log_ev = jax.jit(bootstrap_pf, static_argnums=3)(ssm, traj.observations, jax.random.PRNGKey(1), 2000)
        rmse = float(jnp.sqrt(((means - traj.states) ** 2).mean()))
        assert np.isfinite(float(log_ev)) and rmse < 0.75 * float(traj.states.std())
