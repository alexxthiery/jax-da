"""Frozen dataclasses that are JAX pytrees, for models, laws, and maps.

Fields are pytree children (numeric parameters: differentiable, batchable)
unless declared ``field(pytree_node=False)`` (sizes, modes, loop counts: static).

Validation in ``__post_init__`` runs when an object is constructed, never when
JAX rebuilds one. Rebuilt objects hold values that are not parameters, such as
gradients, optimizer moments, batched leaves, or shape placeholders, so
``jax.grad(loss)(model)`` and ``optax.adam(lr).init(model)`` work on any model.
The flip side: an object produced by a JAX transformation (for example an
optimizer update) is not re-validated; keep constrained parameters valid by
optimizing an unconstrained one (``std = exp(log_std)``).

The API matches ``flax.struct``: ``@dataclass``, ``field(pytree_node=False)``,
and ``obj.replace(**changes)`` (which constructs, so it validates).
"""

import dataclasses

import jax


def field(pytree_node: bool = True, **kwargs):
    """A dataclass field; ``pytree_node=False`` makes it static (part of the tree structure)."""
    return dataclasses.field(metadata={"pytree_node": pytree_node}, **kwargs)


def dataclass(cls):
    """Make ``cls`` a frozen dataclass registered as a pytree whose rebuilds skip ``__init__``."""
    cls = dataclasses.dataclass(frozen=True)(cls)
    fields = dataclasses.fields(cls)
    children = tuple(f.name for f in fields if f.metadata.get("pytree_node", True))
    static = tuple(f.name for f in fields if not f.metadata.get("pytree_node", True))

    def flatten_with_keys(obj):
        return ([(jax.tree_util.GetAttrKey(name), getattr(obj, name)) for name in children],
                tuple(getattr(obj, name) for name in static))

    def flatten(obj):
        return [getattr(obj, name) for name in children], tuple(getattr(obj, name) for name in static)

    def unflatten(static_values, child_values):
        obj = object.__new__(cls)
        for name, value in zip(static, static_values):
            object.__setattr__(obj, name, value)
        for name, value in zip(children, child_values):
            object.__setattr__(obj, name, value)
        return obj

    jax.tree_util.register_pytree_with_keys(cls, flatten_with_keys, unflatten, flatten)
    cls.replace = lambda self, **changes: dataclasses.replace(self, **changes)
    return cls
