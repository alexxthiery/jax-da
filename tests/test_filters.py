"""Analysis updates against raw Gaussian conditioning and explicit ensemble calculations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_da as jd
from jax_da.filters import enkf, etkf, letkf


# Unequal dimensions, nonzero offsets, and correlated errors expose transpose,
# centering, ddof, and diagonal-only implementations.
FORECAST = np.array([[1.0, -2.0, 0.5], [-0.5, 1.0, 2.0], [2.0, 0.3, -1.0],
                     [0.2, 2.0, 1.5], [-1.0, -0.7, -0.2]])
H = np.array([[1.0, 0.2, -0.3], [0.4, -0.8, 0.5]])
OFFSET = np.array([0.3, -0.2])
NOISE_MEAN = np.array([-0.4, 0.7])
R = np.array([[0.5, 0.23], [0.23, 0.8]])
OBS = np.array([1.4, -0.6])


def observation():
    return jd.Additive(jd.Linear(jnp.asarray(H), offset=jnp.asarray(OFFSET)),
                       jd.Gaussian.full(jnp.asarray(R), loc=jnp.asarray(NOISE_MEAN)))


def condition(forecast, matrix, covariance, y, offset):
    """State-space Kalman formulas, independent of ensemble-space implementation."""
    mean = forecast.mean(0)
    prior = np.cov(forecast, rowvar=False)
    gain = np.linalg.solve(matrix @ prior @ matrix.T + covariance, matrix @ prior).T
    return (mean + gain @ (y - matrix @ mean - offset),
            prior - gain @ matrix @ prior)


def inflated(multiplier):
    return FORECAST.mean(0) + multiplier * (FORECAST - FORECAST.mean(0))


@pytest.mark.parametrize("inflation", [1.0, 1.2])
def test_etkf_matches_raw_gaussian_conditioning(inflation):
    analysis = etkf(jnp.asarray(FORECAST), jnp.asarray(OBS), observation(), inflation=inflation)
    mean, covariance = condition(inflated(inflation), H, R, OBS, OFFSET + NOISE_MEAN)
    # Tiny well-conditioned matrices: eigensolves and covariance reductions accumulate
    # tens of float64 rounding errors, safely below this 1e-12 tolerance.
    np.testing.assert_allclose(analysis.mean(0), mean, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.cov(analysis, rowvar=False), covariance, atol=1e-12, rtol=1e-12)


def test_etkf_uses_the_symmetric_ensemble_transform():
    # For one observation the inverse square root has an analytic rank-one form.
    # Covariance matching alone would also accept a rotated or Cholesky transform.
    f = inflated(1.0)
    x = f - f.mean(0)
    h = H[:1]
    v = (x @ h.T).ravel()
    variance = 0.7
    lam = v @ v / ((len(f) - 1) * variance)
    transform = np.eye(len(f)) + ((1 + lam) ** -0.5 - 1) * np.outer(v, v) / (v @ v)
    mean, _ = condition(f, h, np.array([[variance]]), OBS[:1], OFFSET[:1])
    obs = jd.Additive(jd.Linear(jnp.asarray(h), offset=jnp.asarray(OFFSET[:1])),
                      jd.Gaussian.isotropic(1, np.sqrt(variance)))
    actual = etkf(jnp.asarray(f), jnp.asarray(OBS[:1]), obs)
    np.testing.assert_allclose(actual, mean + transform @ x, rtol=1e-12, atol=1e-12)


def test_enkf_matches_hand_gain_and_declared_random_draws():
    key = jax.random.PRNGKey(41)
    f = inflated(1.1)
    x = f - f.mean(0)
    predictions = f @ H.T + OFFSET + NOISE_MEAN
    anomalies = predictions - predictions.mean(0)
    cross = x.T @ anomalies / (len(f) - 1)
    gain = np.linalg.solve(anomalies.T @ anomalies / (len(f) - 1) + R, cross.T).T
    perturbations = np.asarray(jax.random.normal(key, (len(f), 2))) @ np.linalg.cholesky(R).T
    expected = f + (OBS + perturbations - predictions) @ gain.T
    actual = enkf(jnp.asarray(FORECAST), jnp.asarray(OBS), observation(), key, inflation=1.1)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_enkf_covariance_is_correct_in_expectation_over_perturbations():
    keys = jax.random.split(jax.random.PRNGKey(19), 2048)
    analyses = jax.jit(jax.vmap(lambda k: enkf(jnp.asarray(FORECAST), jnp.asarray(OBS), observation(), k)))(keys)
    centered = np.asarray(analyses) - np.asarray(analyses).mean(1, keepdims=True)
    covariances = np.einsum("rnd,rne->rde", centered, centered) / (len(FORECAST) - 1)
    _, expected = condition(FORECAST, H, R, OBS, OFFSET + NOISE_MEAN)
    # The sample covariance is unbiased across perturbation replicates. A 5-sigma
    # threshold covers the nine comparisons and rejects missing perturbations.
    se = covariances.std(0, ddof=1) / np.sqrt(len(keys))
    assert np.max(np.abs(covariances.mean(0) - expected) / se) < 5
    # Sensitivity control: a 20% excess perturbation covariance (about 10%
    # excess standard deviation) must fail the same statistical threshold.
    prior = np.cov(FORECAST, rowvar=False)
    gain = np.linalg.solve(H @ prior @ H.T + R, H @ prior).T
    wrong = expected + 0.2 * gain @ R @ gain.T
    assert np.max(np.abs(covariances.mean(0) - wrong) / se) > 5


@pytest.mark.parametrize("method", [etkf, enkf])
def test_nonlinear_predictions_are_evaluated_after_inflation(method):
    f = inflated(1.25)
    prediction = f[:, :1] ** 2 + 0.6
    x, z = f - f.mean(0), prediction - prediction.mean(0)
    variance = 0.4
    gain = x.T @ z / (len(f) - 1) / ((z.T @ z).item() / (len(f) - 1) + variance)
    expected_mean = f.mean(0) + gain[:, 0] * (OBS[0] - prediction.mean())
    obs = jd.Additive(jd.Function(lambda state: state[:1] ** 2, 3, 1),
                      jd.Gaussian.isotropic(1, np.sqrt(variance), loc=0.6))
    if method is etkf:
        actual = method(jnp.asarray(FORECAST), jnp.asarray(OBS[:1]), obs, inflation=1.25)
        np.testing.assert_allclose(actual.mean(0), expected_mean, rtol=1e-12, atol=1e-12)
    else:
        key = jax.random.PRNGKey(5)
        perturbations = np.sqrt(variance) * np.asarray(jax.random.normal(key, (len(f), 1)))
        expected = f + (OBS[:1] + perturbations - prediction) @ gain.T
        np.testing.assert_allclose(method(jnp.asarray(FORECAST), jnp.asarray(OBS[:1]), obs, key,
                                         inflation=1.25), expected, rtol=1e-12, atol=1e-12)


def test_letkf_binary_weights_use_marginal_covariance_and_leave_empty_rows_alone():
    # Off-diagonal R is essential: a block of R^{-1} would condition on the
    # excluded sensor and give an overconfident local update.
    weights = np.array([[1., 0.], [1., 1.], [0., 0.]])
    analysis = letkf(jnp.asarray(FORECAST), jnp.asarray(OBS), observation(), jnp.asarray(weights))
    for j in (0, 1):
        indices = np.flatnonzero(weights[j])
        mean, covariance = condition(FORECAST, H[indices], R[np.ix_(indices, indices)],
                                     OBS[indices], (OFFSET + NOISE_MEAN)[indices])
        np.testing.assert_allclose(analysis[:, j].mean(), mean[j], atol=1e-12)
        np.testing.assert_allclose(np.var(analysis[:, j], ddof=1), covariance[j, j], atol=1e-12)
    np.testing.assert_array_equal(analysis[:, 2], FORECAST[:, 2])


def test_letkf_fractional_weights_match_hand_effective_covariances():
    weights = np.array([[0.3, 0.8], [0.9, 0.4], [0.2, 1.]])
    analysis = letkf(jnp.asarray(FORECAST), jnp.asarray(OBS), observation(), jnp.asarray(weights))
    for j, w in enumerate(weights):
        effective = R / np.sqrt(w[:, None] * w[None, :])
        mean, covariance = condition(FORECAST, H, effective, OBS, OFFSET + NOISE_MEAN)
        np.testing.assert_allclose(analysis[:, j].mean(), mean[j], atol=1e-12)
        np.testing.assert_allclose(np.var(analysis[:, j], ddof=1), covariance[j, j], atol=1e-12)


def test_all_observations_recover_global_transform_and_empty_rows_keep_inflation():
    f, y, obs = jnp.asarray(FORECAST), jnp.asarray(OBS), observation()
    np.testing.assert_allclose(letkf(f, y, obs, jnp.ones((3, 2)), inflation=1.2),
                               etkf(f, y, obs, inflation=1.2), atol=1e-12)
    np.testing.assert_allclose(letkf(f, y, obs, jnp.zeros((3, 2)), inflation=1.2),
                               inflated(1.2), atol=1e-15)


@pytest.mark.parametrize("name", ["enkf", "etkf", "letkf"])
def test_updates_jit_and_vmap_without_changing_the_update(name):
    f, y, obs = jnp.asarray(FORECAST), jnp.asarray(OBS), observation()
    if name == "enkf":
        fn = lambda values: enkf(values, y, obs, jax.random.PRNGKey(2))
    elif name == "letkf":
        fn = lambda values: letkf(values, y, obs, jnp.array([[1., 0.], [0.4, 1.], [0., 0.]]))
    else:
        fn = lambda values: etkf(values, y, obs)
    np.testing.assert_allclose(jax.jit(fn)(f), fn(f), atol=1e-12)
    batch = jnp.stack([f, f + 0.2])
    np.testing.assert_allclose(jax.jit(jax.vmap(fn))(batch), jnp.stack([fn(v) for v in batch]), atol=1e-12)


@pytest.mark.parametrize("localized", [False, True])
def test_transform_gradients_remain_correct_at_repeated_eigenvalues(localized):
    # Five members, one sensor: S has a fourfold repeated eigenvalue N - 1.
    f = jnp.asarray(FORECAST)
    def loss(std):
        obs = jd.Additive(jd.Selector(3, (0,)), jd.Gaussian.isotropic(1, std))
        if localized:
            result = letkf(f, jnp.array([0.7]), obs, jnp.array([[1.], [0.4], [0.8]]))
        else:
            result = etkf(f, jnp.array([0.7]), obs)
        return jnp.sum(result * jnp.arange(15).reshape(5, 3))
    # Central differences have O(h^2) truncation and O(eps/h) rounding error.
    h = 1e-5
    expected = (loss(0.8 + h) - loss(0.8 - h)) / (2 * h)
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(0.8), expected, rtol=2e-7, atol=2e-8)


@pytest.mark.parametrize("localized", [False, True])
def test_cycling_deterministic_updates_matches_the_kalman_oracle(localized):
    # Deterministic affine forecasts propagate sample moments exactly. Starting
    # the oracle from those same moments yields an exact cycling comparison
    # without Monte Carlo tolerances.
    A = jnp.array([[0.9, 0.1, 0.], [-0.2, 0.8, 0.1], [0., 0.2, 0.7]])
    ssm = jd.StateSpaceModel(jd.Gaussian.full(jnp.asarray(np.cov(FORECAST, rowvar=False)),
                                           loc=jnp.asarray(FORECAST.mean(0))),
                            jd.Additive(jd.Linear(A, offset=0.1)), observation())
    measurements = jnp.array([[0.8, -0.4], [-0.2, 0.5], [0.6, 0.1], [-0.8, -0.3]])
    def step(members, y):
        forecast = ssm.mean_transition(members)
        analysis = (letkf(forecast, y, ssm.observation, jnp.ones((3, 2))) if localized
                    else etkf(forecast, y, ssm.observation))
        return analysis, analysis
    _, analyses = jax.jit(lambda f: jax.lax.scan(step, f, measurements))(jnp.asarray(FORECAST))
    exact = jd.KalmanOracle.from_ssm(ssm).filter(measurements)
    np.testing.assert_allclose(analyses.mean(1), exact.means, rtol=1e-11, atol=1e-12)
    actual_covs = np.stack([np.cov(members, rowvar=False) for members in analyses])
    np.testing.assert_allclose(actual_covs, exact.covs, rtol=1e-11, atol=1e-12)


def test_one_local_observation_model_supports_parts_and_letkf():
    # The paper's cubic sensor needs no algorithm-specific model class.
    local = jd.LocalMap(jd.Function(lambda patch: patch + 0.2 * patch ** 3, 1, 1),
                        3, ((0,), (2,)))
    obs = jd.Additive(local, jd.Gaussian.diagonal(jnp.array([0.5, 0.8])))
    f, y = jnp.asarray(FORECAST), jnp.asarray(OBS)
    expected_prediction = FORECAST[:, [0, 2]] + 0.2 * FORECAST[:, [0, 2]] ** 3
    x = FORECAST - FORECAST.mean(0)
    z = expected_prediction - expected_prediction.mean(0)
    cross = x.T @ z / (len(f) - 1)
    gain = np.linalg.solve(z.T @ z / (len(f) - 1) + np.diag([0.25, 0.64]), cross.T).T
    expected_mean = FORECAST.mean(0) + gain @ (OBS - expected_prediction.mean(0))
    analysis = letkf(f, y, obs, jnp.ones((3, 2)))
    np.testing.assert_allclose(analysis.mean(0), expected_mean, atol=1e-12)
    np.testing.assert_allclose(obs.log_prob_parts(y, f).sum(-1), obs.log_prob(y, f), atol=1e-12)
    for factor in obs.factors:
        assert factor.law.in_dim == 1


def test_diagonal_noise_and_float32_updates_match_raw_conditioning():
    # Exercise the independent-error fast path at the library's default precision.
    # Operations on these well-conditioned matrices accumulate O(100 eps32).
    obs = jd.Additive(jd.Linear(jnp.asarray(H, dtype=jnp.float32)),
                      jd.Gaussian.diagonal(jnp.array([0.5, 0.8], dtype=jnp.float32)))
    # Constructor-normalized offsets/loc follow the global precision, so explicitly
    # cast the whole model to represent an ordinary float32 application.
    obs = jax.tree.map(lambda leaf: leaf.astype(jnp.float32), obs)
    f, y = jnp.asarray(FORECAST, dtype=jnp.float32), jnp.asarray(OBS, dtype=jnp.float32)
    for update in (lambda: etkf(f, y, obs), lambda: letkf(f, y, obs, jnp.ones((3, 2), dtype=jnp.float32))):
        analysis = update()
        mean, covariance = condition(FORECAST, H, np.diag([0.25, 0.64]), OBS, np.zeros(2))
        assert analysis.dtype == jnp.float32
        np.testing.assert_allclose(analysis.mean(0), mean, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(np.cov(analysis, rowvar=False), covariance, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("dtype", [jnp.bool_, jnp.int32, jnp.float64])
def test_letkf_accepts_natural_mask_dtypes_without_promoting_the_analysis(dtype):
    obs = jd.Additive(jd.Selector(3, (0, 2)), jd.Gaussian.isotropic(2, 0.5))
    obs = jax.tree.map(lambda leaf: leaf.astype(jnp.float32), obs)
    f, y = jnp.asarray(FORECAST, dtype=jnp.float32), jnp.asarray(OBS, dtype=jnp.float32)
    weights = jnp.array([[1, 0], [1, 1], [0, 0]], dtype=dtype)
    analysis = jax.jit(letkf)(f, y, obs, weights, inflation=1)
    h = np.eye(3)[[0, 2]]
    for j in (0, 1):
        indices = np.flatnonzero(np.asarray(weights[j]))
        mean, covariance = condition(FORECAST, h[indices], 0.25 * np.eye(len(indices)),
                                     OBS[indices], np.zeros(len(indices)))
        np.testing.assert_allclose(analysis[:, j].mean(), mean[j], rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(np.var(analysis[:, j], ddof=1), covariance[j, j], rtol=2e-5, atol=2e-6)
    assert analysis.dtype == jnp.float32
    np.testing.assert_array_equal(analysis[:, 2], f[:, 2])


def test_letkf_promotes_mixed_model_precision_consistently_across_empty_neighborhoods():
    # A float32 forecast with the library's default float64 test-model parameters
    # must not give different branch result types for empty and active rows.
    obs = jd.Additive(jd.Selector(3, (0, 2)), jd.Gaussian.isotropic(2, 0.5))
    f = jnp.asarray(FORECAST, dtype=jnp.float32)
    actual = jax.jit(letkf)(f, jnp.asarray(OBS), obs, jnp.array([[1., 0.], [1., 1.], [0., 0.]]))
    expected = letkf(f.astype(jnp.float64), jnp.asarray(OBS), obs,
                     jnp.array([[1., 0.], [1., 1.], [0., 0.]]))
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-7)


@pytest.mark.parametrize("full_errors", [False, True])
def test_compact_letkf_matches_local_gaussian_conditioning_and_dense_member_coupling(full_errors):
    obs = (observation() if full_errors else
           jd.Additive(observation().map, jd.Gaussian.diagonal(jnp.sqrt(jnp.diag(jnp.asarray(R))),
                                                             loc=jnp.asarray(NOISE_MEAN))))
    f, y = jnp.asarray(FORECAST), jnp.asarray(OBS)
    weights = jnp.array([[0.4, 0.], [0.7, 0.6], [0., 0.]])
    # Reverse one local sensor order and pad empty rows. Original sensor indices
    # must be used for both innovations and covariance blocks.
    indices = jnp.array([[0, -1], [1, 0], [-1, -1]])
    local = jnp.array([[0.4, 0.], [0.6, 0.7], [0., 0.]])
    actual = jax.jit(letkf)(f, y, obs, local, observation_indices=indices)
    np.testing.assert_allclose(actual, letkf(f, y, obs, weights), atol=1e-12)
    noise_cov = R if full_errors else np.diag(np.diag(R))
    for j in (0, 1):
        selected = np.flatnonzero(np.asarray(weights[j]))
        w = np.asarray(weights[j])[selected]
        effective = noise_cov[np.ix_(selected, selected)] / np.sqrt(w[:, None] * w[None, :])
        mean, covariance = condition(FORECAST, H[selected], effective, OBS[selected],
                                     (OFFSET + NOISE_MEAN)[selected])
        np.testing.assert_allclose(actual[:, j].mean(), mean[j], atol=1e-12)
        np.testing.assert_allclose(np.var(actual[:, j], ddof=1), covariance[j, j], atol=1e-12)
    np.testing.assert_array_equal(actual[:, 2], FORECAST[:, 2])


def test_covariance_localized_enkf_uses_the_tapered_state_covariance_in_both_gain_terms():
    taper = np.array([[1., 0.3, 0.1], [0.3, 1., 0.2], [0.1, 0.2, 1.]])
    key = jax.random.PRNGKey(17)
    f = inflated(1.1)
    localized = taper * np.cov(f, rowvar=False)
    gain = np.linalg.solve(H @ localized @ H.T + R, H @ localized).T
    perturbations = np.asarray(jax.random.normal(key, (len(f), 2))) @ np.linalg.cholesky(R).T
    expected = f + (OBS + perturbations - f @ H.T - OFFSET - NOISE_MEAN) @ gain.T
    actual = jax.jit(enkf)(jnp.asarray(FORECAST), jnp.asarray(OBS), observation(), key,
                           covariance_taper=jnp.asarray(taper), inflation=1.1)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(enkf(jnp.asarray(FORECAST), jnp.asarray(OBS), observation(), key,
                                   covariance_taper=jnp.ones((3, 3))),
                               enkf(jnp.asarray(FORECAST), jnp.asarray(OBS), observation(), key), atol=1e-12)


def test_localized_enkf_covariance_follows_the_actual_particle_update():
    taper = np.eye(3)
    prior = np.cov(FORECAST, rowvar=False)
    localized = taper * prior
    gain = np.linalg.solve(H @ localized @ H.T + R, H @ localized).T
    residual_map = np.eye(3) - gain @ H
    expected = residual_map @ prior @ residual_map.T + gain @ R @ gain.T
    keys = jax.random.split(jax.random.PRNGKey(31), 2048)
    analyses = jax.jit(jax.vmap(lambda k: enkf(jnp.asarray(FORECAST), jnp.asarray(OBS), observation(), k,
                                             covariance_taper=jnp.asarray(taper))))(keys)
    centered = np.asarray(analyses) - np.asarray(analyses).mean(1, keepdims=True)
    covs = np.einsum("rnd,rne->rde", centered, centered) / (len(FORECAST) - 1)
    se = covs.std(0, ddof=1) / np.sqrt(len(keys))
    assert np.max(np.abs(covs.mean(0) - expected) / se) < 5


def test_identity_covariance_taper_prevents_updates_to_other_sites_for_a_point_sensor():
    obs = jd.Additive(jd.Selector(3, (0,)), jd.Gaussian.isotropic(1, 0.5))
    result = enkf(jnp.asarray(FORECAST), jnp.array([1.2]), obs, jax.random.PRNGKey(9),
                  covariance_taper=jnp.eye(3))
    np.testing.assert_array_equal(result[:, 1:], FORECAST[:, 1:])


@pytest.mark.parametrize("method", [etkf, letkf])
def test_small_ensemble_conditions_a_singular_state_covariance_without_regularization(method):
    # N=3 < D=5: a state-covariance inverse is undefined, but conditioning in
    # observation space is exact. Nonzero offsets and correlated R also matter.
    forecast = np.array([[1., -2., .5, 3., -.4], [-.5, 1., 2., -.7, .8],
                         [2., .3, -1., .4, 1.1]])
    matrix = np.array([[1., .2, -.3, .4, -.6], [.4, -.8, .5, -.2, .3]])
    mean, covariance = condition(forecast, matrix, R, OBS, OFFSET + NOISE_MEAN)
    obs = jd.Additive(jd.Linear(jnp.asarray(matrix), offset=jnp.asarray(OFFSET)),
                      jd.Gaussian.full(jnp.asarray(R), loc=jnp.asarray(NOISE_MEAN)))
    options = {"localization": jnp.ones((5, 2))} if method is letkf else {}
    actual = jax.jit(lambda f: method(f, jnp.asarray(OBS), obs, **options))(jnp.asarray(forecast))
    # These small innovation matrices are well conditioned; 1e-12 covers
    # the float64 solves, eigendecomposition, and covariance reductions.
    np.testing.assert_allclose(actual.mean(0), mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.cov(actual, rowvar=False), covariance, rtol=1e-12, atol=1e-12)


def test_enkf_retains_centered_perturbations_with_a_large_noise_mean():
    # Every predicted offset is exactly representable at 2**55. Adding a small
    # perturbation to that location first erases it, even though the innovation
    # itself is small and its correct stochastic update is well conditioned.
    forecast = np.array([[-16.], [-8.], [0.], [8.], [16.]])
    location, std = 2.**55, .5
    key = jax.random.PRNGKey(41)
    variance = np.var(forecast, ddof=1)
    gain = variance / (variance + std**2)
    perturbations = std * np.asarray(jax.random.normal(key, forecast.shape, dtype=jnp.float64))
    expected = forecast * (1 - gain) + gain * perturbations
    obs = jd.Additive(jd.Selector(1, (0,)), jd.Gaussian.isotropic(1, std, loc=location))
    for update in (enkf, jax.jit(enkf)):
        actual = update(jnp.asarray(forecast), jnp.array([location]), obs, key)
        # All large-number subtractions are exact; only the scalar gain and
        # final additions contribute ordinary float64 rounding.
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("correlated", [False, True])
def test_enkf_float32_draws_and_update_match_a_raw_gain_calculation(correlated):
    covariance = R if correlated else np.diag([.25, .64])
    noise = (jd.Gaussian.full(jnp.asarray(covariance), loc=jnp.asarray(NOISE_MEAN)) if correlated else
             jd.Gaussian.diagonal(jnp.array([.5, .8]), loc=jnp.asarray(NOISE_MEAN)))
    obs = jd.Additive(jd.Linear(jnp.asarray(H), offset=jnp.asarray(OFFSET)), noise)
    obs = jax.tree.map(lambda leaf: leaf.astype(jnp.float32), obs)
    forecast, y = jnp.asarray(FORECAST, dtype=jnp.float32), jnp.asarray(OBS, dtype=jnp.float32)
    key = jax.random.PRNGKey(41)
    prior = np.cov(np.asarray(forecast), rowvar=False)
    gain = np.linalg.solve(H @ prior @ H.T + covariance, H @ prior).T
    prediction = np.asarray(forecast) @ H.T + OFFSET + NOISE_MEAN
    draws = np.asarray(jax.random.normal(key, (len(FORECAST), 2), dtype=jnp.float32))
    expected = np.asarray(forecast) + (OBS - prediction + draws @ np.linalg.cholesky(covariance).T) @ gain.T
    for update in (enkf, jax.jit(enkf)):
        actual = update(forecast, y, obs, key)
        assert actual.dtype == jnp.float32
        # O(100 eps32) covers the small covariance reductions and solves.
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
