"""Local ETKF on Lorenz-96 with sparse sensors and explicit neighborhood weights.

Run from an installed checkout: python examples/letkf_lorenz96.py.
The loop is an example, not a required cycling interface.
"""

import jax
import jax.numpy as jnp

import jax_da as jd


def letkf(ssm, observations, key, n_members, localization, inflation=1.0,
          observation_indices=None):
    """Cycle LETKF; return analysis ensembles (T, N, D)."""
    k_init, k_run = jax.random.split(key)
    initial = ssm.sample_initial(k_init, (n_members,))

    def step(members, inputs):
        y, k = inputs
        forecast = ssm.sample_transition(k, members)
        analysis = jd.filters.letkf(forecast, y, ssm.observation, localization,
                                    inflation=inflation, observation_indices=observation_indices)
        return analysis, analysis

    keys = jax.random.split(k_run, observations.shape[0])
    return jax.lax.scan(step, initial, (observations, keys))[1]


def main():
    ssm = jd.problems.lorenz96(obs_every=2)
    truth = ssm.simulate(jax.random.PRNGKey(4), 200)
    distances = ssm.geometry.distances(ssm.observation.map.indices)
    weights = jd.localization.gaspari_cohn(distances, cutoff=8.0)
    indices, local_weights = jd.localization.compact(weights)
    analyses = jax.jit(letkf, static_argnums=3)(
        ssm, truth.observations, jax.random.PRNGKey(5), 16, local_weights,
        inflation=1.05, observation_indices=indices)
    score = slice(50, None)
    print(f"analysis RMSE  {float(jd.metrics.rmse(analyses, truth.states)[score].mean()):.3f}")
    print(f"analysis CRPS  {float(jd.metrics.crps(analyses, truth.states)[score].mean()):.3f}")


if __name__ == "__main__":
    main()
