"""Noise laws: log_prob against SciPy, sampling moments, covariance contracts."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, stats

from jax_da.laws import Cauchy, Gaussian, GaussianMixture, Laplace, StudentT

D = 3
LOC = jnp.array([0.4, -1.2, 2.0])  # nonzero, distinct locations so a dropped loc cannot cancel
LAWS = {
    "gaussian_iso": Gaussian.isotropic(D, 0.7, loc=0.3),
    "gaussian_diag": Gaussian.diagonal(jnp.array([0.5, 1.0, 2.0]), loc=LOC),
    "gaussian_full": Gaussian.full(jnp.array([[1.0, 0.3, 0.0], [0.3, 2.0, 0.4], [0.0, 0.4, 0.5]]), loc=LOC),
    "student_t": StudentT(D, df=5.0, scale=0.8, loc=LOC),
    "cauchy": Cauchy(D, scale=0.6, loc=LOC),
    "laplace": Laplace(D, scale=0.9, loc=LOC),
    "mixture": GaussianMixture(D, std=0.5, outlier_prob=0.1, outlier_scale=6.0, loc=LOC),
}


def scipy_logpdf(name, law, x):
    x, loc = np.asarray(x), np.asarray(law.loc)
    if name == "gaussian_full":
        return stats.multivariate_normal(loc, np.asarray(law.cov())).logpdf(x)
    if name.startswith("gaussian"):
        return stats.norm(loc, np.asarray(law.std)).logpdf(x).sum(-1)
    if name == "student_t":
        return stats.t(law.df, loc=loc, scale=np.asarray(law.scale)).logpdf(x).sum(-1)
    if name == "cauchy":
        return stats.cauchy(loc=loc, scale=np.asarray(law.scale)).logpdf(x).sum(-1)
    if name == "laplace":
        return stats.laplace(loc=loc, scale=np.asarray(law.scale)).logpdf(x).sum(-1)
    p, s = law.outlier_prob, np.asarray(law.std)
    density = (1 - p) * stats.norm(loc, s).pdf(x) + p * stats.norm(loc, law.outlier_scale * s).pdf(x)
    return np.log(density).sum(-1)


@pytest.mark.parametrize("name", LAWS)
def test_log_prob_matches_scipy_on_batches(name):
    law = LAWS[name]
    x = LOC + jax.random.normal(jax.random.PRNGKey(0), (4, 5, D)) * 1.5
    np.testing.assert_allclose(law.log_prob(x), scipy_logpdf(name, law, x), rtol=1e-10, atol=1e-10)
    assert law.log_prob(x).shape == (4, 5)


LAWS_1D = {
    "gaussian": Gaussian.isotropic(1, 0.7),
    "student_t": StudentT(1, df=5.0, scale=0.8),
    "cauchy": Cauchy(1, scale=0.6),
    "laplace": Laplace(1, scale=0.9),
    "mixture": GaussianMixture(1, std=0.5, outlier_prob=0.1, outlier_scale=6.0),
}


@pytest.mark.parametrize("name", LAWS_1D)
def test_one_dimensional_density_integrates_to_one(name):
    law = LAWS_1D[name]
    total, _ = integrate.quad(lambda v: float(jnp.exp(law.log_prob(jnp.array([v])))), -np.inf, np.inf, limit=200)
    assert abs(total - 1.0) < 1e-6


@pytest.mark.parametrize("name", [n for n in LAWS if n != "cauchy"])
def test_sample_moments_match_cov(name):
    law = LAWS[name]
    n = 200_000
    x = law.sample(jax.random.PRNGKey(1), (n,))
    assert x.shape == (n, D)
    # The sample mean has standard error sqrt(var / n); allow five.
    np.testing.assert_allclose(x.mean(0), law.loc, atol=5 * float(np.sqrt(np.max(law.variance()) / n)))
    np.testing.assert_allclose(np.cov(np.asarray(x).T), law.cov(), rtol=0.1, atol=0.02)


def test_cauchy_sample_median_and_iqr():
    x = np.asarray(Cauchy(1, scale=0.6, loc=-0.7).sample(jax.random.PRNGKey(2), (200_000,)))[:, 0]
    np.testing.assert_allclose(np.median(x), -0.7, atol=0.01)
    np.testing.assert_allclose(np.subtract(*np.percentile(x, [75, 25])), 2 * 0.6, rtol=0.02)


def test_undefined_second_moments_raise():
    with pytest.raises(NotImplementedError):
        Cauchy(D).cov()
    with pytest.raises(NotImplementedError):
        StudentT(D, df=2.0).variance()


def test_with_std_constructors_set_the_standard_deviation():
    np.testing.assert_allclose(StudentT.with_std(D, 5.0, 0.3).variance(), 0.09)
    np.testing.assert_allclose(Laplace.with_std(D, 0.3).variance(), 0.09)


def test_invalid_parameters_and_shapes_rejected():
    with pytest.raises(ValueError):
        Gaussian.isotropic(D, -1.0)
    with pytest.raises(ValueError):
        GaussianMixture(D, outlier_prob=1.0)
    with pytest.raises(ValueError):
        LAWS["laplace"].log_prob(jnp.zeros((2, D + 1)))


def test_laws_trace_under_jit_vmap_grad():
    law = LAWS["student_t"]
    x = jnp.ones((7, D))
    np.testing.assert_allclose(jax.jit(lambda l, v: l.log_prob(v))(law, x), law.log_prob(x))
    # Gradient with respect to a parameter equals a central finite difference.
    f = lambda df: StudentT(D, df=df, scale=0.8).log_prob(x[0])
    eps = 1e-6
    np.testing.assert_allclose(jax.grad(f)(5.0), (f(5.0 + eps) - f(5.0 - eps)) / (2 * eps), rtol=1e-6)
    # vmap over a parameter equals evaluating each value separately.
    scales = jnp.array([0.5, 1.0, 2.0])
    batched = jax.vmap(lambda s: Laplace(D, scale=s).log_prob(x[0]))(scales)
    np.testing.assert_allclose(batched, [Laplace(D, scale=float(s)).log_prob(x[0]) for s in scales], rtol=1e-12)


def test_full_gaussian_methods_agree_after_a_rebuild_fills_the_upper_triangle():
    # A gradient step on a whole model adds the gradient of every method, so scale_tril can gain
    # upper-triangle entries; log_prob, cov, and sample must keep describing one law.
    law = LAWS["gaussian_full"]
    stepped = jax.tree.map(lambda p: p + 0.1 * jnp.ones_like(p), law)
    x = jnp.array([0.1, -0.5, 1.7])
    cov = np.asarray(stepped.cov())
    assert np.allclose(cov, np.tril(np.asarray(stepped.scale_tril)) @ np.tril(np.asarray(stepped.scale_tril)).T)
    np.testing.assert_allclose(stepped.log_prob(x), stats.multivariate_normal(stepped.loc, cov).logpdf(x), rtol=1e-12)
    draws = stepped.sample(jax.random.PRNGKey(0), (200_000,))
    np.testing.assert_allclose(np.cov(np.asarray(draws).T), cov, atol=0.03)


def test_full_covariance_accepts_float32_round_off_but_not_real_asymmetry():
    # A P A^T + Q computed in float32 (the library default) is symmetric only to about 1e-7.
    rng = np.random.default_rng(0)
    A, P = rng.standard_normal((5, 5)).astype(np.float32), rng.standard_normal((5, 5)).astype(np.float32)
    cov = A @ (P @ P.T) @ A.T + np.eye(5, dtype=np.float32)
    assert np.abs(cov - cov.T).max() > 1e-8 * np.abs(cov).max()  # the case that used to be rejected
    np.testing.assert_allclose(Gaussian.full(cov).cov(), cov, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="symmetric"):
        Gaussian.full(cov + 1e-3 * np.triu(np.ones((5, 5), dtype=np.float32), 1) * np.abs(cov).max())
    with pytest.raises(ValueError, match="symmetric"):  # the tolerance is relative, so small scales are not exempt
        Gaussian.full(1e-9 * np.array([[1.0, 0.5], [0.0, 1.0]]))


def test_student_t_with_std_traces_in_df():
    variance = jax.jit(lambda df: StudentT.with_std(2, df, 0.3).variance())(5.0)
    np.testing.assert_allclose(variance, [0.09, 0.09], rtol=1e-6)


def test_mixture_gradient_is_exact_at_zero_outlier_prob_and_matches_finite_differences_inside():
    x = jnp.array([0.3, 2.5, -1.0])

    def f(p, std, loc):
        return GaussianMixture(D, std=std, outlier_prob=p, outlier_scale=6.0, loc=loc).log_prob(x)

    # d/dp log((1 - p) N1 + p N2) at p = 0 is N2 / N1 - 1 per component (one-sided: p >= 0).
    n1, n2 = stats.norm(0, 0.5).pdf(np.asarray(x)), stats.norm(0, 3.0).pdf(np.asarray(x))
    np.testing.assert_allclose(jax.grad(f)(0.0, 0.5, 0.0), (n2 / n1 - 1).sum(), rtol=1e-10)
    # Inside the domain every parameter's gradient equals a central finite difference.
    point, h = (0.05, 0.5, 0.2), 1e-6
    grads = jax.grad(f, argnums=(0, 1, 2))(*point)
    for i, g in enumerate(grads):
        up, down = list(point), list(point)
        up[i], down[i] = point[i] + h, point[i] - h
        np.testing.assert_allclose(g, (f(*up) - f(*down)) / (2 * h), rtol=1e-6)


def test_mixture_at_zero_outlier_prob_has_the_gaussian_gradient_far_in_the_tails():
    # At x = 40 the outlier-to-core density ratio exp(0.495 x^2) overflows float64; the mixture is N(loc, std^2).
    x, std, loc = 40.0, 1.0, 0.0

    def f(x, std, loc):
        return GaussianMixture(1, std=std, outlier_prob=0.0, outlier_scale=10.0, loc=loc).log_prob(jnp.array([x]))

    grads = jax.jit(jax.grad(f, argnums=(0, 1, 2)))(x, std, loc)
    # d/dx, d/dstd, d/dloc of log N(x; loc, std^2), by hand.
    np.testing.assert_allclose(grads, [-(x - loc) / std ** 2, (x - loc) ** 2 / std ** 3 - 1 / std, (x - loc) / std ** 2],
                               rtol=1e-12)
    np.testing.assert_allclose(jax.jacfwd(f)(x, std, loc), -(x - loc) / std ** 2, rtol=1e-12)
