"""Mutation check: apply plausible bugs one at a time and confirm the test suite catches each.

A suite that passes on buggy code is decorative. Each mutant below is a
realistic mistake (off-by-one, wrong sign, dropped term, swapped axis); the
suite runs on a temporary copy of the repository with that one change.

    python tools/mutate.py            # all mutants: one test-suite run each, in parallel
    python tools/mutate.py M03 M20    # selected mutants
    python tools/mutate.py -j 4       # at most 4 concurrent suite runs (default: half the cores)

Run on request only: an occasional audit of the suite, not a step of every change.
Every mutant must be KILLED. A mutant whose pattern no longer matches the
source fails loudly: update its pattern then. When proving a new test, add its mutant first and see it SURVIVE (the gap is real),
then write the test and see that test kill it; a kill by an unrelated test
(the FAILED line names it) is incidental and does not count.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (id and description, file under jax_da/, original text, mutated text, needs Exponax)
MUTANTS = [
    ("M01 simulate observes x_t-1", "ssm.py", "self.sample_observation(keys[1], x_next)", "self.sample_observation(keys[1], x)", False),
    ("M02 initial law ignores loc", "laws.py", "return self.loc + self.std * z", "return self.std * z", False),
    ("M03 RK4 weights", "dynamics/_integrate.py", "k1 + 2.0 * k2 + 2.0 * k3 + k4", "k1 + k2 + k3 + k4", False),
    ("M04 L96 index sign", "dynamics/lorenz96.py", "jnp.roll(x, 2, axis=-1)) * jnp.roll(x, 1, axis=-1)", "jnp.roll(x, -2, axis=-1)) * jnp.roll(x, 1, axis=-1)", False),
    ("M05 two-scale coupling sign", "dynamics/lorenz96_two_scale.py", "+ coupling * jnp.repeat(X", "- coupling * jnp.repeat(X", False),
    ("M06 Gaussian logdet dropped", "laws.py", "return (-0.5 * (e / std) ** 2 - jnp.log(std)).sum(-1)", "return (-0.5 * (e / std) ** 2).sum(-1)", False),
    ("M07 StudentT exponent", "laws.py", "- (df + 1) / 2 * jnp.log1p", "- df / 2 * jnp.log1p", False),
    ("M08 mixture outlier inverted", "laws.py", "jax.random.uniform(k_mask, full) < self.outlier_prob", "jax.random.uniform(k_mask, full) > self.outlier_prob", False),
    ("M09 Laplace with_std", "laws.py", "scale=std / math.sqrt(2.0)", "scale=std / 2.0", False),
    ("M10 polynomial exponent", "maps.py", "** (self.degree - 1))", "** self.degree)", False),
    ("M11 Selector.every offset", "maps.py", "tuple(range(offset, in_dim, stride))", "tuple(range(offset + 1, in_dim, stride))", False),
    ("M12 torus axes swapped", "geometry.py", "np.divmod(targets, self.width)", "np.divmod(targets, self.height)", False),
    ("M13 CRPS sort weights", "metrics.py", "(2 * jnp.arange(1, n + 1) - n - 1)", "(2 * jnp.arange(1, n + 1) - n)", False),
    ("M14 spread-skill factor dropped", "metrics.py", "jnp.sqrt((n + 1) / n * var / mse)", "jnp.sqrt(var / mse)", False),
    ("M15 coverage quantile", "metrics.py", "jnp.quantile(ensemble, (1 - level) / 2, axis=-2)", "jnp.quantile(ensemble, 1 - level, axis=-2)", False),
    ("M16 rank uses <=", "metrics.py", "jnp.sum(ensemble < truth[..., None, :], axis=-2)", "jnp.sum(ensemble <= truth[..., None, :], axis=-2) - 1", False),
    ("M17 oracle evidence logdet", "oracles.py", "+ log_det + y.shape[0]", "+ y.shape[0]", False),
    ("M18 oracle smoother gain", "oracles.py", "G = jnp.linalg.solve(P_pred_next, A @ P).T", "G = jnp.linalg.solve(P_pred_next, A @ P)", False),
    ("M19 oracle ignores Q", "oracles.py", "P_pred = A @ P @ A.T + Q", "P_pred = A @ P @ A.T", False),
    ("M20 PDE inner step count", "dynamics/_exponax.py", "    return round(n)\n", "    return round(n) - 1\n", True),
    ("M21 Kolmogorov drag sign", "dynamics/kolmogorov.py", "drag=self.drag,", "drag=-self.drag,", True),
    ("M22 preset ignores obs_every", "problems.py", "Selector.every(dim, obs_every), obs_std", "Selector.every(dim, 1), obs_std", False),
    ("M23 transition noise dropped", "conditional.py", "return center + self.noise.sample(key, center.shape[:-1])", "return center", False),
    ("M24 energy score half", "metrics.py", "return term1 - 0.5 * term2", "return term1 - term2", False),
    ("M26 climatology missing 1/(1-|a|^2)", "problems.py", "sigma = q / (1 - jnp.abs(a) ** 2)", "sigma = q", False),
    ("M27 advection direction flipped", "problems.py", "jnp.exp(-1j * c * ki * dt))", "jnp.exp(1j * c * ki * dt))", False),
    ("M28 Nyquist translation factor 1", "problems.py", "jnp.where(nyquist, jnp.cos(c * ki * dt),", "jnp.where(nyquist, 1.0,", False),
    ("M29 Function not vectorized", "maps.py", "out = jnp.vectorize(self.fn, signature=\"(d)->(e)\")(x)", "out = self.fn(x)", False),
    ("M25 oracle drops Q correlations", "oracles.py", "P_pred = A @ P @ A.T + Q", "P_pred = A @ P @ A.T + jnp.diag(jnp.diag(Q))", False),
    ("M30 Additive mean ignores noise loc", "conditional.py", "return self.map(x) if self.noise is None else self.map(x) + self.noise.loc", "return self.map(x)", False),
    ("M31 Multiplicative Jacobian dropped", "conditional.py", "self.noise.log_prob(out * jnp.exp(-log_s)) - log_s.sum(-1)", "self.noise.log_prob(out * jnp.exp(-log_s))", False),
    ("M32 Poisson factorial dropped", "conditional.py", "- jnp.exp(log_rate) - gammaln(out + 1.0)", "- jnp.exp(log_rate)", False),
    ("M33 oracle ignores offset", "oracles.py", "m_pred = A @ m + b", "m_pred = A @ m", False),
    ("M34 Linear dim from leading axis", "maps.py", "return int(self.matrix.shape[-2])", "return int(self.matrix.shape[0])", False),
    ("M35 SV prior not stationary", "problems.py", "sigma / jnp.sqrt(1 - phi ** 2)", "sigma", False),
    ("M36 Laplace log_prob ignores loc", "laws.py", "jnp.abs(x - self.loc) / scale", "jnp.abs(x) / scale", False),
    ("M37 Cauchy sample ignores loc", "laws.py", "return self.loc + self.scale * jax.random.cauchy", "return self.scale * jax.random.cauchy", False),
    ("M38 mixture log_prob ignores loc", "laws.py", "std = jnp.broadcast_to(self.std, (self.dim,))\n        e = x - self.loc", "std = jnp.broadcast_to(self.std, (self.dim,))\n        e = x", False),
    ("M39 energy score uses L1 norm", "metrics.py", "_norm(ensemble - truth[..., None, :]).mean(-1)", "jnp.abs(ensemble - truth[..., None, :]).sum(-1).mean(-1)", False),
    ("M40 simulate ignores x0", "ssm.py", "x0 = self.sample_initial(k_init) if x0 is None else jnp.asarray(x0)", "x0 = self.sample_initial(k_init)", False),
    ("M41 Multiplicative mean ignores scale", "conditional.py", "return jnp.exp(self.log_scale(x)) * self.noise.loc", "return self.noise.loc + 0.0 * self.log_scale(x)", False),
    ("M42 PointMass covariance not zero", "laws.py", "return jnp.zeros((self.dim, self.dim))", "return jnp.eye(self.dim)", False),
    ("M43 lorenz63 preset obs std", "problems.py", "obs_std: float = 2 ** 0.5", "obs_std: float = 1.0", False),
    ("M44 two-scale coupling default", "dynamics/lorenz96_two_scale.py", "coupling_h: float = 1.0", "coupling_h: float = 0.5", False),
    ("M45 linear_gaussian preset obs noise", "problems.py", "Additive(observe, Gaussian.isotropic(observe.dim, obs_std))", "Additive(observe, Gaussian.isotropic(observe.dim, model_error_std))", False),
    ("M46 KS preset network", "problems.py", "def kuramoto_sivashinsky(num_points: int = 128, obs_every: int = 8,", "def kuramoto_sivashinsky(num_points: int = 128, obs_every: int = 4,", True),
    ("M47 Kolmogorov preset index order", "problems.py", "indices = tuple(i * resolution + j for i in side for j in side)", "indices = tuple(j * resolution + i for i in side for j in side)", True),
    ("M48 arctan replaced by tanh", "maps.py", "return jnp.arctan(z)", "return jnp.tanh(z)", False),
    ("M49 spin-up one step short", "dynamics/_integrate.py", "x, None, length=n_steps)[0]", "x, None, length=n_steps - 1)[0]", False),
    ("M50 ring distance not wrapped", "geometry.py", "return np.minimum(delta, self.n - delta).astype(np.float64)", "return delta.astype(np.float64)", False),
    ("M51 Embedded loc drops law loc", "laws.py", "return jnp.broadcast_to(self.law.loc, (self.law.dim,)) @ self.matrix.T", "return jnp.zeros(self.law.dim) @ self.matrix.T", False),
    ("M52 History stacked oldest first", "laws.py", "return jnp.concatenate(states[::-1], axis=-1)", "return jnp.concatenate(states, axis=-1)", False),
    ("M53 History density arguments swapped", "laws.py", "self.transition.log_prob(oldest_first[k], oldest_first[k - 1])", "self.transition.log_prob(oldest_first[k - 1], oldest_first[k])", False),
    ("M54 Lagged shifts the wrong blocks", "conditional.py", "return x[..., : self.lags * self.block]", "return x[..., self.block:]", False),
    ("M55 Lagged density ignores the shift", "conditional.py", "consistent = jnp.all(out[..., self.block:] == self._shifted(x), axis=-1)", "consistent = jnp.ones(out.shape[:-1], dtype=bool)", False),
    ("M56 oracle companion shift misplaced", "oracles.py", ".at[D:, : n - D].set(jnp.eye(n - D))", ".at[D:, D:].set(jnp.eye(n - D))", False),
    ("M57 oracle Precomposed offset dropped", "oracles.py", "return H @ M, H @ offset + c, R", "return H @ M, c, R", False),
    ("M58 oracle History cross-covariance", "oracles.py", "jnp.linalg.matrix_power(A, j - k) @ covs[k]", "jnp.linalg.matrix_power(A.T, j - k) @ covs[k]", False),
    ("M59 oracle History oldest-first placement", "oracles.py", "rj, rk = (L - j) * D, (L - k) * D", "rj, rk = j * D, k * D", False),
    ("M60 delayed observes the newest block", "transforms.py", "tuple(range(lags * D, (lags + 1) * D))", "tuple(range(D))", False),
    ("M61 IRW exact Q denominator", "problems.py", "factorial[n - 1 - j] * e)", "factorial[n - 1 - j] * (e + 1))", False),
    ("M62 IRW exact A missing factorial", "problems.py", "dt ** power / factorial[power]", "dt ** power", False),
    ("M63 IRW Euler noise on position", "problems.py", "np.eye(n)[:, -1:]", "np.eye(n)[:, :1]", False),
    ("M64 forcing mask inverted", "problems.py", "forced = np.flatnonzero(mask)", "forced = np.flatnonzero(~mask)", False),
    ("M65 low-rank factor without sqrt", "problems.py", "factor = vectors[:, keep] * np.sqrt(values[keep])", "factor = vectors[:, keep] * values[keep]", False),
]



def run(mutant, work: Path) -> tuple[bool, str]:
    name, rel, old, new, pde = mutant
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"))
    path = work / "jax_da" / rel
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"{name}: pattern not found exactly once in jax_da/{rel}; update the mutant")
    path.write_text(text.replace(old, new))
    # Mutants already run in parallel, so each suite runs serially (-n 0).
    cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-n", "0", "-p", "no:cacheprovider",
           *(["-m", "pde"] if pde else [])]
    result = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    if result.returncode == 4:  # a usage error (for example a missing plugin) would count as a kill
        raise SystemExit(f"{name}: pytest could not start: {result.stderr.strip()}")
    first_failure = next((line for line in result.stdout.splitlines() if line.startswith("FAILED")), "")
    return result.returncode != 0, first_failure


def run_isolated(mutant) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        return run(mutant, Path(tmp) / "repo")


def main(args: list[str]) -> int:
    jobs = max(1, (os.cpu_count() or 2) // 2)
    if "-j" in args:
        i = args.index("-j")
        jobs = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    unknown = set(args) - {m[0].split()[0] for m in MUTANTS}
    if unknown:
        raise SystemExit(f"unknown mutant ids {sorted(unknown)}; ids are M01..M{len(MUTANTS):02d} (case-sensitive)")
    mutants = [m for m in MUTANTS if not args or m[0].split()[0] in args]
    survivors = []
    # Each mutant runs its suite in a subprocess on its own copy, so threads suffice.
    with ThreadPoolExecutor(jobs) as pool:
        for mutant, (killed, failure) in zip(mutants, pool.map(run_isolated, mutants)):
            print(f"{'KILLED  ' if killed else 'SURVIVED'} {mutant[0]}  {failure[:100]}", flush=True)
            if not killed:
                survivors.append(mutant[0])
    print(f"\n{len(mutants) - len(survivors)}/{len(mutants)} killed")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
