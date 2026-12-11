# Contributing

## Adding a dynamics

For a one-off model, wrap a JAX function with `Function` (see `docs/function_models.md`); write a class when the model should expose structure or have differentiable parameters.

1. Create `jax_da/dynamics/<name>.py` with a `jax_da.struct.dataclass` satisfying `jax_da.protocols.Map` (with `in_dim == dim`); `tanh_squared.py` is the short template, `lorenz96.py` the ODE one.
   - Fields: numeric parameters are pytree children (they can be swept with `vmap` and differentiated); sizes, `substeps`, and anything that sets a loop count or a solver are `struct.field(pytree_node=False)`.
   - Members: `dim`, `in_dim`, and `geometry` properties; `__call__(x)` over one interval starting with `check_event_shape(x, (self.dim,))`; for chaotic systems `initial_condition(key)` and `spinup(x, n_steps)`.
   - `__call__` must accept any leading batch axes; read dimensions from trailing array axes.
   - Write the numerics in `jax.numpy` with no Python control flow on parameter values, so parameters are differentiable under `jit` ([docs/parameter_learning.md](docs/parameter_learning.md)).
   - Fail loud: validate parameters in `__post_init__` with the helpers in `jax_da/_validation.py` (`check_positive`, `check_finite`, `per_component`), and add each check to `tests/test_fail_loud.py`.
2. Export it from `jax_da/dynamics/__init__.py` and `jax_da/__init__.py`.
3. Add it to `MAPS` in `tests/test_interface.py`, and add tests with at least one check against an independent reference: a conservation law or energy budget, a fixed point, a hand-computed right-hand side, or a published statistic.
4. Write `docs/<name>.md` (equations, field table, references) and add a row to the README table.
5. To ship a ready-made model, add a preset (below).

## Adding a map, law, or conditional law

1. Follow the existing classes in `maps.py`, `laws.py`, or `conditional.py`: a `jax_da.struct.dataclass` satisfying the contract in `jax_da/protocols.py`, validated in `__post_init__`, with numerics in `jax.numpy`.
2. Export it from `jax_da/__init__.py`.
3. Add it to `MAPS`, `LAWS`, or `CONDITIONAL` and to the public set in `test_every_public_component_is_covered` (`tests/test_interface.py`); test `log_prob` against SciPy, or a map against hand values and finite differences.
4. Add each validation to `tests/test_fail_loud.py`.
5. Add a row to the table in `docs/laws.md` or `docs/maps.md`, and name the object in the README component table.
6. If `KalmanOracle` should accept it (a linear map or a Gaussian law), extend `jax_da/oracles.py` and test it in `tests/test_oracles.py` against brute-force conditioning of the joint Gaussian.

## Adding a preset

A preset is a function in `jax_da/problems.py` that returns a `StateSpaceModel` with documented settings: a standard setting from the literature (cite it), or a textbook or diagnostic construction stated as such (`quadratic_observation` is one).

1. Take sizes and noise levels as keyword arguments with documented defaults; validate sizes with `check_positive_int` and scales with `check_positive`; draw any random matrix from `numpy.random.default_rng(seed)`.
2. Name the static arguments (sizes, modes, solver settings, seeds) in the docstring; continuous arguments must be differentiable.
3. Add a row to the table in `docs/problems.md` and the name to the README preset list.
4. In `tests/test_problems.py`, check the documented settings exactly (matrices, observation network, noise levels) and one statistical property (stationarity or climatology).
5. Add each continuous argument to `CASES` in `tests/test_parameter_learning.py`, each size to `SIZES` in `tests/test_fail_loud.py`, and each other check to `tests/test_fail_loud.py`.

## Tests

For analysis baselines and local likelihood structure, read [docs/assimilation.md](docs/assimilation.md) first.
Write an independent-oracle acceptance test and observe its failure before adding the implementation.
Keep analysis functions in `jax_da/filters.py`, model structure in maps and laws, and cycling in the caller.
Update the specification and README when the supported behavior changes.

```bash
python -m pytest            # default suite, in parallel (pytest-xdist)
python -m pytest -n 0       # serially, for debugging
python -m pytest -o addopts= -m 'not pde'  # core serial suite without pytest-xdist or Exponax
python -m pytest -m pde     # Exponax-backed models
```

Tests compare against independent references, never against stored outputs of the code itself; a shape-only or "runs without error" test does not protect a behavior.
`tools/mutate.py` holds plausible bugs that the suite must catch; mutation runs are an occasional, on-request audit, not a step of every change (workflow in `AGENTS.md`).
Every new validation gets a case in `tests/test_fail_loud.py` with a `match=` on its message.
Monte Carlo checks set their tolerance from the standard error they expect.
