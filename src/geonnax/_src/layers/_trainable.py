"""Which arrays of a model an optimiser may update."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
from functax.transform import SphericalHarmonicTransform, SphericalWaveletTransform
from jax.tree_util import DictKey, GetAttrKey, SequenceKey
from jaxtyping import PyTree


# functax does not mark its fields, so its tables are named here
_FUNCTAX_TABLES: dict[type, tuple[str, ...]] = {
    SphericalHarmonicTransform: ("synth", "analy"),
    SphericalWaveletTransform: ("filters",),
}


def _is_frozen(node: Any, name: str) -> bool:
    """Whether the field `name` of `node` is a table or a state, not a parameter."""
    for cls, names in _FUNCTAX_TABLES.items():
        if isinstance(node, cls) and name in names:
            return True
    field = getattr(type(node), "__dataclass_fields__", {}).get(name)
    return field is not None and not field.metadata.get("trainable", True)


def trainable_filter(model: PyTree) -> PyTree:
    """Mark the arrays of a model that an optimiser may update.

    Some layers hold arrays that are not parameters: the matrices of a transform,
    the frequencies of a random-feature map, the state of a power iteration.
    `jax.lax.stop_gradient` makes their gradient zero, but it does not keep them
    fixed. Weight decay needs no gradient, `θ ← θ − η λ θ`, so AdamW shrinks them
    a little at every step. Leave them out of the optimiser with this filter.

    A field is left out when its class declares it with
    `eqx.field(metadata={"trainable": False})`, wherever the module sits in the
    model. The tables of functax's spherical transforms are left out too.

    Args:
        model: Any pytree that holds Equinox modules.

    Returns:
        A pytree of booleans with the structure of `model`: `True` for each
        floating or complex array that is a parameter, `False` for every other
        leaf. Pass it to `eqx.partition`, or to pipekit-train's
        `EquinoxModelOp(model, trainable=...)`.

    Examples:
        The frequencies `B` of an encoder stay out, the weights of the layer
        behind it stay in:

        >>> import equinox as eqx, jax, jax.random as jr
        >>> from geonnax import GaussianFourierEncoder
        >>> from geonnax.layers import trainable_filter
        >>> encoder = GaussianFourierEncoder.init(2, 8, sigma=1.0, key=jr.key(0))
        >>> model = (encoder, eqx.nn.Linear(16, 1, key=jr.key(1)))
        >>> spec = trainable_filter(model)
        >>> spec[0].B, spec[1].weight
        (False, True)

        Give the optimiser the first half only:

        >>> params, frozen = eqx.partition(model, spec)
        >>> [p.shape for p in jax.tree.leaves(params)]
        [(1, 16), (1,)]
        >>> eqx.combine(params, frozen)[0].B.shape
        (8, 2)
    """

    def trainable(path: tuple[Any, ...], leaf: Any) -> bool:
        if not eqx.is_inexact_array(leaf):
            return False
        node = model
        for key in path:
            if isinstance(key, GetAttrKey):
                if _is_frozen(node, key.name):
                    return False
                node = getattr(node, key.name)
            elif isinstance(key, SequenceKey):
                node = node[key.idx]
            elif isinstance(key, DictKey):
                node = node[key.key]
            else:
                # a node of another kind does not say how to reach its children
                return True
        return True

    return jax.tree_util.tree_map_with_path(trainable, model)
