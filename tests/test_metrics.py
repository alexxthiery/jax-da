"""Scores against definitions, closed forms, and calibrated ensembles."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, stats

from jax_da import metrics


def calibrated(key, n_time, n_members, dim):
    """Truth and members drawn iid from the same per-time Gaussian: exchangeable by construction."""
    k1, k2, k3 = jax.random.split(key, 3)
    center = 3 * jax.random.normal(k1, (n_time, 1, dim))
    members = center + jax.random.normal(k2, (n_time, n_members, dim))
    truth = center[:, 0] + jax.random.normal(k3, (n_time, dim))
    return members, truth


def test_rmse_and_spread_hand_values():
    ens = jnp.array([[[1.0, 2.0], [3.0, 6.0]]])  # one time, N=2, D=2
    truth = jnp.array([[0.0, 0.0]])
    np.testing.assert_allclose(metrics.rmse(ens, truth), [np.sqrt((4 + 16) / 2)])
    np.testing.assert_allclose(metrics.spread(ens), [np.sqrt((2 + 8) / 2)])


@pytest.mark.parametrize("fair", [False, True])
def test_crps_matches_pairwise_definition(fair):
    ens = jax.random.normal(jax.random.PRNGKey(0), (3, 7, 4))
    truth = jax.random.normal(jax.random.PRNGKey(1), (3, 4))
    x, y = np.asarray(ens), np.asarray(truth)
    term1 = np.abs(x - y[:, None]).mean(1)
    pair = np.abs(x[:, :, None] - x[:, None, :]).sum((1, 2))
    term2 = pair / (2 * 7 * (6 if fair else 7))
    np.testing.assert_allclose(metrics.crps(ens, truth, fair=fair), (term1 - term2).mean(-1), rtol=1e-12)


def test_crps_gaussian_matches_integral_definition():
    mu, s, y = 0.3, 1.7, -0.8
    integrand = lambda z: (stats.norm(mu, s).cdf(z) - (z >= y)) ** 2
    ref = integrate.quad(integrand, -np.inf, y)[0] + integrate.quad(integrand, y, np.inf)[0]
    assert float(metrics.crps_gaussian(jnp.array([mu]), jnp.array([s]), jnp.array([y]))) == pytest.approx(ref, rel=1e-8)


def test_large_ensemble_crps_converges_to_closed_form():
    # Monte Carlo standard error of E|X - y| is about 1.2 / sqrt(2e5) = 0.003; allow three.
    ens = 0.3 + 1.7 * jax.random.normal(jax.random.PRNGKey(2), (200_000, 1))
    assert float(metrics.crps(ens, jnp.array([-0.8]))) == pytest.approx(
        float(metrics.crps_gaussian(jnp.array([0.3]), jnp.array([1.7]), jnp.array([-0.8]))), abs=0.009)


def test_fair_crps_is_unbiased_for_small_ensembles():
    # Expected over draws: fair CRPS of N=4 members equals the Gaussian CRPS; the standard one is biased up.
    ens = jax.random.normal(jax.random.PRNGKey(3), (100_000, 4, 1))
    truth = jnp.full((100_000, 1), 0.5)
    exact = float(metrics.crps_gaussian(jnp.zeros(1), jnp.ones(1), jnp.array([0.5])))
    assert float(metrics.crps(ens, truth, fair=True).mean()) == pytest.approx(exact, rel=5e-3)
    assert float(metrics.crps(ens, truth).mean()) > exact * 1.05


def test_energy_score_matches_pairwise_euclidean_definition():
    ens = jax.random.normal(jax.random.PRNGKey(9), (2, 6, 3))
    truth = jax.random.normal(jax.random.PRNGKey(10), (2, 3))
    x, y = np.asarray(ens), np.asarray(truth)
    term1 = np.linalg.norm(x - y[:, None], axis=-1).mean(-1)
    term2 = np.linalg.norm(x[:, :, None] - x[:, None, :], axis=-1).mean((-1, -2))
    np.testing.assert_allclose(metrics.energy_score(ens, truth), term1 - 0.5 * term2, rtol=1e-12)


def test_energy_score_gradient_is_finite_and_matches_finite_differences():
    # The pairwise term has |x_i - x_i| = 0 on its diagonal, where the derivative of a norm is undefined.
    ens = jax.random.normal(jax.random.PRNGKey(11), (6, 3))
    truth = jax.random.normal(jax.random.PRNGKey(12), (3,))
    grad = jax.grad(lambda e: metrics.energy_score(e, truth))(ens)
    assert bool(jnp.all(jnp.isfinite(grad)))
    h, i, j = 1e-6, 2, 1
    bump = jnp.zeros_like(ens).at[i, j].set(h)
    fd = (metrics.energy_score(ens + bump, truth) - metrics.energy_score(ens - bump, truth)) / (2 * h)
    np.testing.assert_allclose(grad[i, j], fd, rtol=1e-6)
    # A member equal to the truth is the same kink in the first term.
    assert bool(jnp.all(jnp.isfinite(jax.grad(lambda e: metrics.energy_score(e, ens[0]))(ens))))


def test_spread_skill_ratio_gradient_with_a_collapsed_step_matches_finite_differences():
    # An ensemble with zero spread at one time (for example started from a point mass) is a smooth point of
    # the variance, so the gradient must be finite there.
    ens = jax.random.normal(jax.random.PRNGKey(13), (3, 5, 2)).at[0].set(1.0)
    truth = jax.random.normal(jax.random.PRNGKey(14), (3, 2))
    grad = jax.grad(lambda e: metrics.spread_skill_ratio(e, truth))(ens)
    h = 1e-6
    for index in [(0, 0, 0), (0, 3, 1), (2, 1, 0)]:
        bump = jnp.zeros_like(ens).at[index].set(h)
        fd = (metrics.spread_skill_ratio(ens + bump, truth) - metrics.spread_skill_ratio(ens - bump, truth)) / (2 * h)
        np.testing.assert_allclose(grad[index], fd, rtol=1e-5, atol=1e-9)


def test_coverage_vmaps_over_the_level():
    ens, truth = calibrated(jax.random.PRNGKey(3), 50, 20, 2)
    levels = jnp.array([0.5, 0.9])
    batched = jax.vmap(lambda level: metrics.coverage(ens, truth, level))(levels)
    np.testing.assert_allclose(batched, [metrics.coverage(ens, truth, float(level)) for level in levels])


def test_energy_score_equals_crps_in_one_dimension():
    ens = jax.random.normal(jax.random.PRNGKey(4), (5, 9, 1))
    truth = jax.random.normal(jax.random.PRNGKey(5), (5, 1))
    np.testing.assert_allclose(metrics.energy_score(ens, truth), metrics.crps(ens, truth), rtol=1e-12)


@pytest.mark.parametrize("n_members", [3, 10, 40])
def test_calibrated_ensembles_score_as_calibrated(n_members):
    ens, truth = calibrated(jax.random.PRNGKey(n_members), 20_000, n_members, 2)
    assert float(metrics.spread_skill_ratio(ens, truth)) == pytest.approx(1.0, abs=0.02)
    counts = np.asarray(metrics.rank_histogram(ens, truth))
    assert counts.sum() == 40_000
    assert stats.chisquare(counts).pvalue > 1e-3


def test_coverage_is_nominal_for_large_calibrated_ensembles():
    ens, truth = calibrated(jax.random.PRNGKey(6), 4000, 400, 3)
    for level in (0.5, 0.9):
        assert float(metrics.coverage(ens, truth, level).mean()) == pytest.approx(level, abs=0.015)


def test_underdispersed_ensemble_detected():
    ens, truth = calibrated(jax.random.PRNGKey(7), 5000, 10, 2)
    narrow = ens.mean(-2, keepdims=True) + 0.3 * (ens - ens.mean(-2, keepdims=True))
    assert float(metrics.spread_skill_ratio(narrow, truth)) < 0.5
    counts = np.asarray(metrics.rank_histogram(narrow, truth))
    assert counts[0] + counts[-1] > 3 * counts[1:-1].mean() * 2


def test_shape_mismatch_rejected_and_jit_traces():
    with pytest.raises(ValueError):
        metrics.crps(jnp.zeros((5, 3, 2)), jnp.zeros((5, 3)))
    ens, truth = calibrated(jax.random.PRNGKey(8), 4, 6, 3)
    np.testing.assert_allclose(jax.jit(metrics.crps)(ens, truth), metrics.crps(ens, truth))


def test_acc_uses_explicit_climatology_and_does_not_recenter_spatial_fields():
    ensemble = jnp.array([[1., 3., 5.], [3., 5., 7.]])
    truth, climatology = jnp.array([3., 1., 5.]), jnp.array([1., 2., 3.])
    # Anomalies (1,2,3) and (2,-1,2) have nonzero spatial means. Pearson
    # centering would give zero rather than the anomaly cosine 2/sqrt(14).
    np.testing.assert_allclose(metrics.anomaly_correlation(ensemble, truth, climatology),
                               2 / np.sqrt(14), rtol=1e-12)
    fn = lambda e, t: metrics.anomaly_correlation(e, t, climatology)
    batch_e, batch_t = jnp.stack([ensemble, ensemble + 0.3]), jnp.stack([truth, truth - 0.2])
    reference = []
    for e, t in zip(np.asarray(batch_e), np.asarray(batch_t)):
        a, b = e.mean(0) - np.asarray(climatology), t - np.asarray(climatology)
        reference.append(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    np.testing.assert_allclose(jax.jit(fn)(batch_e, batch_t), reference, atol=1e-12)
    np.testing.assert_allclose(jax.jit(jax.vmap(fn))(batch_e, batch_t), reference, atol=1e-12)


@pytest.mark.parametrize("normalize", [False, True])
def test_nis_matches_raw_full_covariance_conditioning_with_batched_predictions(normalize):
    predicted = np.array([[[0.2, -0.4], [1.4, 0.7], [-0.3, 1.2]],
                          [[-0.5, 0.1], [0.7, 1.3], [1.1, -0.8]]])
    observed = np.array([[1.8, -0.6], [0.2, 1.7]])
    noise = np.array([[0.4, 0.13], [0.13, 0.7]])
    expected = []
    for e, y in zip(predicted, observed):
        innovation = y - e.mean(0)
        expected.append(innovation @ np.linalg.solve(np.cov(e, rowvar=False) + noise, innovation))
    expected = np.asarray(expected) / (2 if normalize else 1)
    fn = lambda e, y: metrics.normalized_innovation_squared(e, y, jnp.asarray(noise), normalize=normalize)
    actual = jax.jit(fn)(jnp.asarray(predicted), jnp.asarray(observed))
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    np.testing.assert_allclose(jax.vmap(fn)(jnp.asarray(predicted), jnp.asarray(observed)), expected, rtol=1e-12)


def test_nis_allows_singular_noise_when_the_total_covariance_is_positive_definite():
    # The literal moments of these four points are (0, I), so zero R needs no jitter.
    ensemble = jnp.asarray(np.sqrt(1.5) * np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]]))
    observed = jnp.array([1.2, -0.7])
    np.testing.assert_allclose(metrics.normalized_innovation_squared(ensemble, observed, jnp.zeros((2, 2))),
                               1.2 ** 2 + 0.7 ** 2, rtol=1e-12)


def test_nis_known_gaussian_predictive_moments_have_the_chi_square_mean():
    p = 3
    ensemble = np.sqrt((2 * p - 1) / 2) * np.concatenate([np.eye(p), -np.eye(p)])
    noise = np.array([[0.4, 0.1, 0.], [0.1, 0.5, 0.1], [0., 0.1, 0.6]])
    rng = np.random.default_rng(31)
    observations = rng.standard_normal((20_000, p)) @ np.linalg.cholesky(np.eye(p) + noise).T
    # The predictive moments are exact by construction; this is not a claim
    # that NIS with estimated random moments has an exact chi-square law.
    values = jax.jit(jax.vmap(lambda y: metrics.normalized_innovation_squared(
        jnp.asarray(ensemble), y, jnp.asarray(noise))))(jnp.asarray(observations))
    standard_error = np.sqrt(2 * p / len(observations))
    assert abs(float(values.mean()) - p) < 5 * standard_error


def test_average_rank_ties_assign_each_case_one_unit_of_mass():
    ensemble = jnp.array([[0., 1., 2., 2.], [0., 2., 2., 4.], [0., 3., 2., 6.]])
    truth = jnp.array([0., 2., 1., 4.])
    np.testing.assert_array_equal(metrics.rank_histogram(ensemble, truth), [2, 2, 0, 0])
    fn = lambda e, t: metrics.rank_histogram(e, t, tie_method="average")
    np.testing.assert_allclose(jax.jit(fn)(ensemble, truth), [1.25, 1.25, 1.25, 0.25], atol=1e-14)
    collapsed = jnp.zeros((4, 2))
    np.testing.assert_allclose(fn(collapsed, jnp.zeros(2)), np.full(5, 2 / 5), atol=1e-14)


def test_average_rank_without_ties_matches_strict_counts():
    ensemble, truth = calibrated(jax.random.PRNGKey(61), 10, 5, 2)
    np.testing.assert_allclose(metrics.rank_histogram(ensemble, truth, tie_method="average"),
                               metrics.rank_histogram(ensemble, truth), atol=1e-12)


def test_fair_energy_score_matches_independent_distances_and_fair_crps_in_one_dimension():
    from scipy.spatial.distance import cdist

    x = np.array([[-0.5, 1.2], [0.7, -0.4], [1.8, 0.6]])
    y = np.array([0.3, -0.2])
    expected = cdist(x, y[None]).mean() - cdist(x, x).sum() / (2 * 3 * 2)
    np.testing.assert_allclose(jax.jit(lambda e, t: metrics.energy_score(e, t, fair=True))(
        jnp.asarray(x), jnp.asarray(y)), expected, rtol=1e-12)
    np.testing.assert_allclose(metrics.energy_score(jnp.asarray(x[:, :1]), jnp.asarray(y[:1]), fair=True),
                               metrics.crps(jnp.asarray(x[:, :1]), jnp.asarray(y[:1]), fair=True), rtol=1e-12)


@pytest.mark.parametrize("p", [0.5, 1., 2.])
def test_variogram_matches_independent_pairwise_definition_and_weight_normalization(p):
    ensemble = np.array([[0., 0., 1.], [1., 2., 4.], [3., 1., -1.]])
    truth = np.array([1., -1., 2.])
    pairs = np.array([[0, 1], [1, 2]])
    weights = np.array([0.25, 0.75])
    expected = 0.
    for (i, j), w in zip(pairs, weights):
        increment = sum(abs(row[i] - row[j]) ** p for row in ensemble) / len(ensemble)
        expected += w * (abs(truth[i] - truth[j]) ** p - increment) ** 2
    fn = lambda x, y: metrics.variogram_score(x, y, p=p, pairs=jnp.asarray(pairs), weights=jnp.asarray(weights))
    np.testing.assert_allclose(jax.jit(fn)(jnp.asarray(ensemble), jnp.asarray(truth)), expected, rtol=1e-12)
    np.testing.assert_allclose(metrics.variogram_score(jnp.asarray(ensemble), jnp.asarray(truth), p=p,
        pairs=jnp.asarray(pairs), weights=jnp.asarray(7 * weights)), expected, rtol=1e-12)
    if p == 1:
        np.testing.assert_allclose(expected, 19 / 12, rtol=1e-12)


def test_variogram_detects_dependence_errors_hidden_by_identical_marginals():
    correlated = jnp.array([[-1., -1.], [1., 1.]])
    anticorrelated = jnp.array([[-1., 1.], [1., -1.]])
    truth = jnp.array([-1., -1.])
    np.testing.assert_allclose(metrics.crps(correlated, truth), metrics.crps(anticorrelated, truth))
    np.testing.assert_allclose(metrics.variogram_score(correlated, truth), 0., atol=1e-14)
    np.testing.assert_allclose(metrics.variogram_score(anticorrelated, truth), 2., atol=1e-14)
    # Uniform forecast bias cancels from every increment: this score cannot
    # replace marginal accuracy checks.
    np.testing.assert_allclose(metrics.variogram_score(anticorrelated + 10, truth), 2., atol=1e-14)


def test_variogram_leading_axes_and_local_pairs_require_no_new_scoring_driver():
    ensemble = jnp.array([[[0., 1., 3.], [1., 3., 2.]], [[0.4, -0.3, 1.2], [0.7, 0.9, -0.2]]])
    truth = jnp.array([[0.2, 0.5, 1.3], [0.6, -0.8, 0.7]])
    reference = []
    for e, y in zip(np.asarray(ensemble), np.asarray(truth)):
        total = sum((abs(y[i] - y[j]) ** 0.5
                     - sum(abs(row[i] - row[j]) ** 0.5 for row in e) / len(e)) ** 2
                    for i in range(3) for j in range(i + 1, 3))
        reference.append(total / 3)
    np.testing.assert_allclose(jax.jit(metrics.variogram_score)(ensemble, truth), reference, rtol=1e-12)
    np.testing.assert_allclose(jax.vmap(metrics.variogram_score)(ensemble, truth), reference, rtol=1e-12)
    # Existing scores also accept initialization and lead axes directly.
    batch, targets = jnp.stack([ensemble, ensemble + 0.2]), jnp.stack([truth, truth - 0.1])
    np.testing.assert_allclose(metrics.rmse(batch, targets),
                               jnp.stack([metrics.rmse(e, y) for e, y in zip(batch, targets)]))


def test_new_smooth_metric_gradients_match_finite_differences():
    ensemble = jnp.array([[0.2, -0.3, 1.1], [1., 2.2, 4.], [3., 1.3, -1.2]])
    truth = jnp.array([1.2, -0.7, 2.1])
    functions = [lambda e: metrics.anomaly_correlation(e, truth, jnp.array([0.3, -0.1, 0.5])),
                 lambda e: metrics.normalized_innovation_squared(e, truth, 0.5 * jnp.eye(3)),
                 lambda e: metrics.variogram_score(e, truth),
                 lambda e: metrics.energy_score(e, truth, fair=True)]
    h = 1e-6  # central differences: O(h^2) truncation and O(eps/h) rounding
    bump = jnp.zeros_like(ensemble).at[1, 0].set(h)
    for fn in functions:
        expected = (fn(ensemble + bump) - fn(ensemble - bump)) / (2 * h)
        np.testing.assert_allclose(jax.jit(jax.grad(fn))(ensemble)[1, 0], expected, rtol=1e-5, atol=1e-8)
    # Fractional increment powers are nonsmooth at zero; the documented zero
    # derivative convention should avoid NaN gradients there.
    assert bool(jnp.all(jnp.isfinite(jax.grad(lambda e: metrics.variogram_score(e, jnp.array([0., 1.])))(
        jnp.ones((3, 2))))))


def test_multiple_batch_axes_match_literal_scores_under_jit_and_vmap():
    # A loop over raw cases catches accidental reductions across lead/time axes;
    # comparing a batched score with that same score in a loop would not.
    ensemble = np.array([[[[0., 1.], [2., 4.], [-1., 2.]],
                          [[.4, -.3], [.7, .9], [1.2, 2.3]]],
                         [[[1., 2.], [3., 5.], [0., 3.]],
                          [[1.4, .7], [1.7, 1.9], [2.2, 3.3]]]])
    truth = np.array([[[.2, .5], [.6, -.8]], [[.4, -.2], [1.6, .3]]])
    expected_crps = np.empty((2, 2))
    expected_rmse = np.empty((2, 2))
    for index in np.ndindex(2, 2):
        e, y = ensemble[index], truth[index]
        expected_crps[index] = sum(sum(abs(v - t) for v in column) / 3
            - sum(abs(a - b) for a in column for b in column) / 18
            for column, t in zip(e.T, y)) / 2
        expected_rmse[index] = np.sqrt(sum((sum(column) / 3 - t) ** 2
                                               for column, t in zip(e.T, y)) / 2)
    for fn, reference in ((metrics.crps, expected_crps), (metrics.rmse, expected_rmse)):
        for apply in (jax.jit(fn), jax.jit(jax.vmap(jax.vmap(fn)))):
            np.testing.assert_allclose(apply(jnp.asarray(ensemble), jnp.asarray(truth)), reference,
                                       rtol=1e-12, atol=1e-12)
