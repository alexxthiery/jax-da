"""Stochastic (perturbed-observation) EnKF on the Lorenz-96 preset.

The loop forecasts with ``ssm.sample_transition`` and delegates each analysis
to ``jax_da.filters.enkf``. Scoring uses ``jax_da.metrics``.

    python examples/enkf_lorenz96.py
"""

import jax
import jax.numpy as jnp

import jax_da


def enkf(ssm, observations, key, n_members, inflation=1.05):
    """Analysis ensembles ``(T, N, D)`` of a perturbed-observation EnKF with multiplicative inflation."""
    k_init, k_run = jax.random.split(key)
    ensemble = ssm.sample_initial(k_init, (n_members,))

    def step(ensemble, inputs):
        y, k = inputs
        k_fc, k_obs = jax.random.split(k)
        forecast = ssm.sample_transition(k_fc, ensemble)
        analysis = jax_da.filters.enkf(forecast, y, ssm.observation, k_obs, inflation=inflation)
        return analysis, analysis

    keys = jax.random.split(k_run, observations.shape[0])
    _, analyses = jax.lax.scan(step, ensemble, (observations, keys))
    return analyses


def main():
    ssm = jax_da.problems.lorenz96()
    traj = ssm.simulate(jax.random.PRNGKey(0), 1000)
    analyses = jax.jit(enkf, static_argnums=3)(ssm, traj.observations, jax.random.PRNGKey(1), 40)
    scored = slice(200, None)  # skip the filter's spin-up
    print(f"observation noise std   {float(jnp.sqrt(ssm.observation.noise.variance()[0])):.3f}")
    print(f"analysis RMSE           {float(jax_da.metrics.rmse(analyses, traj.states)[scored].mean()):.3f}")
    print(f"analysis CRPS           {float(jax_da.metrics.crps(analyses, traj.states)[scored].mean()):.3f}")
    print(f"spread-skill ratio      {float(jax_da.metrics.spread_skill_ratio(analyses[scored], traj.states[scored])):.3f}")


if __name__ == "__main__":
    main()
