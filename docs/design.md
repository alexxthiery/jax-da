# jax-da design

jax-da is a library of state-space models for testing data assimilation algorithms in JAX.
It simulates data, samples and evaluates transition and observation densities, scores ensembles against the truth, and gives exact answers where they exist.
It also provides standalone standard ensemble analysis updates without coupling the model interface to a filter.
This page records scope and the decisions behind the interface; the interface itself is in the [README](../README.md), and the component contracts are in `jax_da/protocols.py`.

## Scope

In: state-space models and their building blocks (maps, laws, conditional laws, geometry), trajectory simulation, presets, ensemble scores, the Kalman oracle, and standard ensemble analysis updates.

Out: a cycling driver or method protocol, research-specific algorithms, training, plotting, experiment management, and disk caching.
Examples in `examples/` own their forecast and analysis loops.

## Decisions

**Standard baselines as plain functions (2026-12-11).** The maintainer expanded the scope to include robust EnKF, ETKF, and LETKF updates, replacing the exclusion of assimilation algorithms.
Their conventions, optional observation structure, and independent-oracle acceptance criteria are specified in [assimilation.md](assimilation.md).
No filter hierarchy or cycling protocol is introduced.

**Optional exact local structure.** Gaussian likelihood contributions and explicit local sensor maps support consuming algorithms without changing the core protocols.
Observation factors describe probability laws and their dependencies; algorithms own neighborhoods, extraction, and taper choices.
Correlated Gaussian errors remain joint, and arbitrary maps keep conservative full-state dependencies.

**Explicit localization strategies.** LETKF uses observation precision weights, with dense or compact observation neighborhoods.
The stochastic EnKF can instead form its gain from a tapered state covariance for affine observations.
These operations have separate arguments and tests; arbitrary distance weights are not assumed to be positive semidefinite covariance tapers.
Built-in distance tapers use the full support distance as their `cutoff`.

**No driver.** An earlier draft had a cycling driver and a method protocol.
Any such protocol constrains which algorithms fit (lookahead filters, smoothers, variational windows, learned forecasters), while a library of models constrains none of them.
Each project writes its own loop, which is a few lines of `lax.scan` (see `examples/`).

**A model is three laws.** `initial`, `transition`, and `observation` are a law and two conditional laws, so transitions and observations are the same kind of object.
The classical form $f(x) + \varepsilon$ is one implementation (`Additive`, which exposes the map and noise that Kalman-type methods need); state-dependent scales (`Multiplicative`) and counts (`Poisson`) are others, and a new kind of transition or observation is a new small class, not an interface change.

**One step is one assimilation interval.** Every map covers its model's `dt`, and observations exist at every step.
Sparser observation in time means a larger `dt`, not a masked observation sequence.
This keeps `simulate` and every algorithm loop free of bookkeeping.

**Explicit initial law.** $x_0$ has its own law (`PointMass` when known), so $p(x_0)$ has a density whenever a filter or sampler needs one.
Chaotic presets put it around a point on the attractor reached by a deterministic spin-up from `attractor_seed`.

**Point masses raise.** A deterministic transition (`Additive(map)`) or a `PointMass` has no density, and its `log_prob` raises instead of returning a fake value.

**Flat states, structural typing, geometry on the model.** States are always `(..., D)`; the spatial layout is the model's `geometry` field, not the array shape, so every algorithm sees one convention.
Maps, laws, and conditional laws are duck-typed against `jax_da.protocols`, so user-written components plug in without subclassing.

**Fail early and loud.** A mistake raises `ValueError` with a message naming the problem and, where there is one, the fix; it never returns a plausible-looking wrong answer.
Shapes are checked everywhere, including under `jit`.
Values are checked whenever they are concrete, that is outside `jit`: positivity and finiteness of parameters, symmetry and positive definiteness of covariances, integer and distinct indices, nonnegative integer counts, finite metric inputs, and finite oracle results.
Inside `jit` values cannot be inspected, so a NaN produced there propagates; run once outside `jit` when in doubt.
Per-component parameters (`std`, `scale`, `loc`, `offset`) are normalized to shape `(dim,)` at construction, so a length-1 vector is rejected instead of silently broadcast.
`tests/test_fail_loud.py` holds one case per mistake.

**Singular laws are explicit.** Noise on a subspace and singular stationary laws are `Embedded` laws with a declared range; `Gaussian.full` keeps rejecting a singular covariance, so singularity never enters by accident.
A stacked-history model starts from the first states of a genuine trajectory (`History`), so its delayed observations have exactly the base model's law.

**Validation on construction, not on rebuilds.** `__post_init__` checks run when an object is constructed (directly, through a named constructor, or with `replace`).
JAX rebuilds (`jax.grad` of a model, optimizer states, `tree.map`, batched outputs of `vmap`) skip them (`jax_da/struct.py`): their leaves are derivatives, moments, or placeholders, not parameters.
The cost is that a model produced by an optimizer step is not re-checked; learn constrained parameters through unconstrained ones ([parameter_learning.md](parameter_learning.md)).

**Differentiable parameters.** Numerics are `jax.numpy`, and value checks skip traced values, so every continuous parameter of a model or preset is differentiable under `jit` on any device.
NumPy builds only static structure: sizes, indices, and matrices drawn from a seed.

**Out of scope for now.** Time-varying models (a transition depending on $t$) and non-flat states (a discrete mode with a continuous state, as in switching linear dynamical systems).

**Static PDE parameters.** Kuramoto-Sivashinsky and Kolmogorov parameters define an Exponax spectral stepper, so they are static fields and the stepper is cached per configuration.
The cache is built under `jax.ensure_compile_time_eval`, so a first build inside `jit` cannot leak tracers.

**Explicit scoring conventions.** `spread_skill_ratio` includes the $(N+1)/N$ factor; `crps` and `energy_score` offer fair estimators under their iid assumptions.
ACC requires an external climatology, NIS does not silently regularize singular innovation covariance, and variogram scoring complements marginal scores with selected spatial increments.
The definitions and finite-ensemble limitations are in [metrics.md](metrics.md).

## Conventions

- `jax_da.struct.dataclass` objects: numeric parameters are pytree children (sweep with `vmap`, differentiate with `grad`); sizes, modes, and loop counts are static.
- Explicit PRNG keys; `simulate` splits all keys before its `lax.scan`, so a trajectory depends only on its key.
- float32 by default; tests enable float64 for reference comparisons.
- Trailing shapes are checked and raise `ValueError`; inputs are never reshaped to make them fit.
- Tests compare against independent references (closed forms, SciPy, quadrature, conservation laws, Monte Carlo with standard-error tolerances, brute-force conditioning), never against stored outputs.
