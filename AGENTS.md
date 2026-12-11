# AGENTS.md

State-space models, scoring, oracles, and standard ensemble analysis baselines in JAX.
The model interface remains independent of the optional baselines in `jax_da.filters`.
Read in this order: this file, the [README](README.md) (interface table), `jax_da/protocols.py` (the Map, Law, and ConditionalLaw contracts), [docs/design.md](docs/design.md) (scope and decisions).

## Quick reference

- **Package:** `jax_da` (import name), `jax-da` (distribution name)
- **Python:** >=3.10
- **Core deps:** JAX, NumPy; optional `pde` extra (Exponax) for KS and Kolmogorov
- **Build:** hatchling
- **License:** MIT

## Commands

```bash
# Tests from a source checkout (pyproject puts the repo root on the path), one worker per available
# CPU up to 8, on CPU unless JAX_PLATFORMS is set; needs the dev extra (pytest-xdist)
python -m pytest

# Optional: reuse compilations across runs (about half the time on a warm cache); pick a per-user path
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax-da

# Serial run, for pdb, print output, or a single test
python -m pytest -n 0 tests/test_laws.py

# Core serial suite when pytest-xdist and optional PDE dependencies are absent
python -m pytest -o addopts= -m 'not pde'

# Exponax-backed models
python -m pytest -m pde

# Mutation check, only when the maintainer asks for one (one test-suite run per mutant)
python tools/mutate.py -j 8

# Editable install (needed to run examples/ or any script outside the repo; or set PYTHONPATH=<repo>)
pip install -e '.[dev,pde]'
```

## Where to start

| Task | Start from |
|------|------------|
| Add a dynamics, map, law, conditional law, or preset | [CONTRIBUTING.md](CONTRIBUTING.md) (one checklist each) |
| Define a model from plain JAX functions | [docs/function_models.md](docs/function_models.md) |
| Exact answers for a linear-Gaussian model | [docs/kalman_oracle.md](docs/kalman_oracle.md) |
| Learn a model parameter by gradient | [docs/parameter_learning.md](docs/parameter_learning.md) |
| Choose or harden a benchmark | [docs/benchmark_selection.md](docs/benchmark_selection.md), [docs/partial_noise.md](docs/partial_noise.md) |
| Score an ensemble | [docs/metrics.md](docs/metrics.md) |
| Write an algorithm against the interface | `examples/` (particle filter, EnKF) |
| Use or change EnKF, ETKF, LETKF, or local observation factors | [docs/assimilation.md](docs/assimilation.md), `tests/test_filters.py`, `tests/test_local_observations.py` |
| Distance tapers or compact local neighborhoods | [docs/assimilation.md](docs/assimilation.md), `jax_da/localization.py`, `tests/test_localization.py` |

## Architecture

```text
jax_da/
  __init__.py           re-exports the public API
  protocols.py          Map, Law, ConditionalLaw, Geometry contracts
  struct.py             pytree dataclass (validates on construction, never on JAX rebuilds)
  ssm.py                StateSpaceModel (initial, transition, observation, geometry), Trajectory
  maps.py               Linear (affine), Selector, Elementwise, Function, LocalMap
  laws.py               Gaussian, StudentT, Cauchy, Laplace, GaussianMixture, PointMass, Embedded, History
  conditional.py        Additive, Multiplicative, Poisson, Precomposed, Lagged
                        LikelihoodFactor records from Additive.factors
  filters.py            standalone EnKF, ETKF, LETKF analysis functions
  localization.py       hard cutoff, Gaspari-Cohn, compact observation neighborhoods
  dynamics/             nonlinear maps, one file each: lorenz63, lorenz96, lorenz96_two_scale,
                        ks, kolmogorov, tanh_squared; _integrate (RK4, spin-up), _exponax (cached steppers)
  geometry.py           Unstructured, Ring, Torus2D
  metrics.py            ensemble scores
  oracles.py            KalmanOracle (affine linear-Gaussian)
  problems.py           presets
  transforms.py         delayed (any model to its delayed-observation version)
  _validation.py        shape checks, concrete-value parameter checks
docs/                   design.md plus one page per object
examples/               algorithms written against the public API (not part of the package)
tests/                  test_interface.py (every object) plus one file per module
tools/mutate.py         mutation check of the test suite
```

Cycling, experiment management, and research methods stay in `examples/` or consuming projects.
The specification and acceptance criteria are in [docs/assimilation.md](docs/assimilation.md).

## Code conventions

- One object per file in `jax_da/dynamics/`; `jax_da/__init__.py` re-exports the public API.
- Objects are `jax_da.struct.dataclass`. Numeric parameters are pytree children; sizes, modes, and loop counts are `struct.field(pytree_node=False)`.
- Fail early and loud: every mistake raises `ValueError` with a message naming it; never return NaN or a plausible wrong answer. Shapes are checked always; values (`check_positive`, `check_finite`, symmetry, counts) when `is_concrete`, that is outside `jit`. Add each new check to `tests/test_fail_loud.py` with a `match=` on its message.
- Validation lives in `__post_init__`, which runs on construction only; JAX rebuilds (gradients, optimizer states) skip it. Read dimensions from trailing axes (`shape[-1]`) and normalize per-component parameters with `per_component`.
- Analysis entry points recheck observation-noise parameters because tree rebuilds can bypass construction checks; an empty local neighborhood must not conceal an invalid noise model.
- Reviews and audits go in ignored `_reviews/` or `_audits/` folders beside the code they examine; tracked documents must not link to them.
- Write numerics in `jax.numpy` so continuous parameters stay differentiable under `jit`: no NumPy on a parameter, no Python `if` on a parameter value (guard value checks with `is_concrete`). NumPy is for static structure only (sizes, indices, seeded random matrices). Add each new continuous preset argument to `CASES` in `tests/test_parameter_learning.py`.
- Every public method on states checks its trailing shape with `check_event_shape` (`jax_da/_validation.py`), directly or through the map it wraps; never reshape or broadcast a malformed input.
- States are flat `(..., D)`; leading axes are batch axes; structured layouts are described by `geometry`, not by the array shape.
- Explicit PRNG keys; no global random state.
- Google-style docstrings with shapes in Args/Returns; comments explain why, not what.
- Tests compare against independent references (closed forms, quadrature, Monte Carlo, the Kalman oracle), not stored outputs.

## Testing

Every test protects a claim with an independent oracle; pick from what the existing tests use:

| Object | Oracle used |
|--------|-------------|
| laws | SciPy log-densities (with nonzero `loc`), 1D quadrature, Monte Carlo moments, finite-difference gradients |
| conditional laws | SciPy densities of the scaled noise and of Poisson counts, sampling moments |
| ODE dynamics | energy budgets, fixed points, hand-computed right-hand sides, RK4 order, Lyapunov exponent |
| PDE dynamics | conserved mean (KS), drag decay of mean vorticity (Kolmogorov), flow over `dt` equals two flows over `dt/2` |
| `StateSpaceModel` | hand Gaussian formulas, exact noiseless alignment, residual laws |
| `KalmanOracle` | brute-force conditioning of the joint Gaussian built from raw constants (Gaussian and point-mass starts); Selector equals its dense matrix |
| analysis baselines | raw Gaussian conditioning, analytic rank-one transform, replicated perturbation moments, sequential Kalman answers |
| local factors | SciPy densities, hand patch gradients, exact partition and conservative footprint checks |
| presets | documented settings (matrices, networks, noise levels) checked exactly; stationarity and climatology statistics |
| misuse | `tests/test_fail_loud.py`: one realistic mistake per case, `match=` on the message |
| parameter learning | jitted gradients of every continuous preset argument vs central finite differences; whole-model gradients vs the scalar route and a hand derivative; maximum likelihood with the oracle |
| metrics | pairwise definitions, closed-form Gaussian CRPS, calibrated synthetic ensembles, literal innovation covariance solves, explicit anomaly cosines, and dependence controls with identical marginals |
| end to end | `examples/` particle filter vs the oracle (statistical, over 32 runs) |

Monte Carlo tolerances come from the expected standard error, not from trial and error.
A test that only checks shape, finiteness, or "runs" is not enough for a behavior; pair it with one of the oracles above.

Mutation testing is opt-in: run it only when the maintainer asks, not by default for new tests or commits.
When asked, prove a test is useful this way:

1. Add a mutant to `tools/mutate.py`: the most plausible wrong implementation of the behavior.
2. Run `python tools/mutate.py <id>` and see it SURVIVE; this proves the gap.
3. Write the test; run the mutant again and see it KILLED by that test (the first FAILED line names it).
4. A kill by an unrelated test is incidental, not protection; check by rerunning with that test file ignored.
5. A full run (`python tools/mutate.py -j 8`) is an occasional audit of the whole suite, also on request only.

## Gotchas

- `tests/conftest.py` enables float64 and selects CPU (unless `JAX_PLATFORMS` is set); library defaults stay float32.
- `-n auto` counts the CPUs the process may use (a batch job's allocation on Linux), capped at 8 in `tests/conftest.py`; `-n N` or `PYTEST_XDIST_AUTO_NUM_WORKERS` overrides it.
- KS and Kolmogorov parameters are static: changing one builds a new Exponax stepper (cached per configuration).
- `dt` of a PDE model must be a multiple of `dt_inner`.
- `examples/` import `jax_da` as an installed package; tests add the repo root to the path via `pyproject.toml`.
- `Selector.indices` is a static tuple, so it hashes and can drive indexing under `jit`.
