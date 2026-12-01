"""Sinusoidal representation networks (Sitzmann et al., NeurIPS 2020).

The classes here are pure `equinox.Module` cores. The Bayesian wrapper that
swaps each layer's `W` and `b` for NumPyro sample sites lives downstream in
pyrox.
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from geonnax._src._checks import require_positive as _require_positive


SirenLayerType = Literal["first", "hidden", "last"]


class SirenLayerSpec(NamedTuple):
    """Static per-layer metadata shared by deterministic and Bayesian SIRENs.

    The record holds the init regime, the layer widths, the frequency `ω` and
    the constant `c` that set the initialisation of one layer.

    Args:
        layer_type: Init regime `"first"`, `"hidden"` or `"last"`.
        in_features: Input width `d_in`.
        out_features: Output width `d_out`.
        omega: Frequency multiplier `ω` inside the sine.
        c: Constant `c` from Theorem 1 of Sitzmann et al. (2020).

    Examples:
        A first-layer spec, read back field by field:

        >>> from geonnax.fields import SirenLayerSpec
        >>> spec = SirenLayerSpec("first", 2, 16, 30.0, 6.0)
        >>> spec.out_features
        16

        Being a tuple, a spec unpacks like one:

        >>> layer_type, d_in, d_out, omega, c = spec
        >>> layer_type
        'first'

        The `omega` field sets the sine frequency:

        >>> spec.omega
        30.0
    """

    layer_type: SirenLayerType
    in_features: int
    out_features: int
    omega: float
    c: float


def siren_W_limit(
    layer_type: SirenLayerType,
    in_features: int,
    omega: float,
    c: float = 6.0,
) -> float:
    """Return the half-width `a` of the `U(-a, a)` weight init for a SIREN layer.

    Implements the three-regime prescription of Sitzmann et al. (2020),
    Theorem 1, with `d_in = in_features`:

        first:   a = 1 / d_in
        hidden:  a = √(c / d_in) / ω
        last:    a = √(c / d_in)

    Args:
        layer_type: One of `"first"`, `"hidden"`, `"last"`.
        in_features: Input dimension `d_in` of the layer.
        omega: Frequency multiplier `ω`; it only affects the hidden limit.
        c: Constant `c` from Theorem 1.

    Returns:
        The half-width `a` such that `W ~ U(-a, a)`.

    Raises:
        ValueError: If `layer_type` is not one of the three valid values.

    Examples:
        The first-layer limit is `1 / d_in`:

        >>> from geonnax._src.fields._siren import siren_W_limit
        >>> siren_W_limit("first", 4, omega=30.0)
        0.25

        The hidden limit divides by `ω`, so it is smaller than the last-layer
        limit at the same width:

        >>> siren_W_limit("hidden", 4, 30.0) < siren_W_limit("last", 4, 30.0)
        True

        An unknown regime is rejected:

        >>> siren_W_limit("middle", 4, 30.0)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: layer_type must be 'first', 'hidden', or 'last', got 'middle'
    """
    # a = 1 / d_in
    if layer_type == "first":
        return 1.0 / in_features
    # a = √(c / d_in) / ω
    if layer_type == "hidden":
        return math.sqrt(c / in_features) / omega
    # a = √(c / d_in)
    if layer_type == "last":
        return math.sqrt(c / in_features)
    raise ValueError(
        f"layer_type must be 'first', 'hidden', or 'last', got {layer_type!r}"
    )


def build_siren_specs(
    in_features: int,
    hidden_features: int,
    out_features: int,
    depth: int,
    first_omega: float,
    hidden_omega: float,
    c: float,
) -> tuple[SirenLayerSpec, ...]:
    """Produce the per-layer specs of a SIREN: first, hidden layers, then last.

    Args:
        in_features: Input width `d_in`.
        hidden_features: Hidden width `H`.
        out_features: Output width `d_out`.
        depth: Layer count `L` including the readout; the first and last layers
            are always present, so `L ≥ 2`.
        first_omega: First-layer frequency `ω₀`.
        hidden_omega: Hidden and readout frequency `ω`.
        c: Constant `c` from Theorem 1.

    Returns:
        A tuple of `depth` `SirenLayerSpec` records, in layer order.

    Examples:
        A depth-four SIREN has one first layer, two hidden layers and one last
        layer:

        >>> from geonnax._src.fields._siren import build_siren_specs
        >>> specs = build_siren_specs(2, 16, 1, 4, 30.0, 30.0, 6.0)
        >>> [s.layer_type for s in specs]
        ['first', 'hidden', 'hidden', 'last']

        With `depth=2` there are no hidden layers, so the widths run straight
        from the input to the output:

        >>> two = build_siren_specs(2, 16, 1, 2, 30.0, 30.0, 6.0)
        >>> [(s.in_features, s.out_features) for s in two]
        [(2, 16), (16, 1)]

        The first layer carries `first_omega` and every later layer carries
        `hidden_omega`:

        >>> [s.omega for s in build_siren_specs(2, 16, 1, 3, 10.0, 30.0, 6.0)]
        [10.0, 30.0, 30.0]
    """
    specs: list[SirenLayerSpec] = []
    for i in range(depth):
        # first layer: d_in → H, frequency ω₀
        if i == 0:
            specs.append(
                SirenLayerSpec("first", in_features, hidden_features, first_omega, c)
            )
        # readout: H → d_out, no activation, so its ω is never applied
        elif i == depth - 1:
            specs.append(
                SirenLayerSpec("last", hidden_features, out_features, hidden_omega, c)
            )
        # hidden layers: H → H, frequency ω
        else:
            specs.append(
                SirenLayerSpec(
                    "hidden", hidden_features, hidden_features, hidden_omega, c
                )
            )
    return tuple(specs)


class SirenDense(eqx.Module):
    """Sine-activated dense layer, the single primitive of a SIREN.

    The layer computes an affine map and then, unless it is the readout, a sine
    activation:

        y = sin(ω (W x + b))    for the `first` and `hidden` regimes
        y = W x + b             for the `last` regime

    Each regime has its own weight init (Sitzmann et al., 2020, Theorem 1):

    - `first`: `W ~ U(-1/d_in, 1/d_in)`.
    - `hidden`: `W ~ U(-a, a)` with `a = √(c / d_in) / ω`.
    - `last`: `W ~ U(-√(c / d_in), √(c / d_in))`.

    The bias is `b ~ U(-1/√d_in, 1/√d_in)` in every regime.

    Args:
        W: Weight matrix `W ∈ ℝ^(d_in×d_out)`.
        b: Bias vector `b ∈ ℝ^(d_out)`.
        omega: Frequency multiplier `ω` applied inside the sine.
        in_features: Input dimension `d_in`.
        out_features: Output dimension `d_out`.
        layer_type: One of `"first"`, `"hidden"`, `"last"`.
        c: Constant `c` from Theorem 1, default `6.0`.

    Examples:
        A first-layer map from three to eight features, with a sine activation:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.fields import SirenDense
        >>> layer = SirenDense.init(3, 8, key=jr.PRNGKey(0), layer_type="first")
        >>> layer(jnp.ones(3)).shape
        (8,)

        The readout has no activation, so its output is the raw affine map:

        >>> last = SirenDense.init(8, 1, key=jr.PRNGKey(0), layer_type="last")
        >>> last(jnp.ones(8)).shape
        (1,)

        Composition with `vmap` over a batch of points:

        >>> import jax
        >>> jax.vmap(layer)(jnp.ones((5, 3))).shape
        (5, 8)
    """

    W: Float[Array, "in_features out_features"]
    b: Float[Array, " out_features"]
    omega: float = eqx.field(static=True)
    in_features: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    layer_type: SirenLayerType = eqx.field(static=True)
    c: float = eqx.field(static=True, default=6.0)

    @classmethod
    def init(
        cls,
        in_features: int,
        out_features: int,
        *,
        key: Array,
        omega: float = 30.0,
        layer_type: SirenLayerType = "hidden",
        c: float = 6.0,
    ) -> SirenDense:
        """Construct a `SirenDense` with the Sitzmann init for its regime.

        Args:
            in_features: Input dimension `d_in`.
            out_features: Output dimension `d_out`.
            key: PRNG key, split once for the weight and once for the bias.
            omega: Frequency multiplier `ω`.
            layer_type: Init regime `"first"`, `"hidden"` or `"last"`.
            c: Constant `c` from Theorem 1.

        Returns:
            A `SirenDense` layer with `W` and `b` drawn from the regime's law.

        Raises:
            ValueError: If a width, `omega` or `c` is not positive, or if
                `layer_type` is not a valid regime.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax._src.fields._siren import SirenDense
            >>> layer = SirenDense.init(
            ...     3, 8, key=jr.PRNGKey(0), layer_type="first"
            ... )
            >>> layer(jnp.ones(3)).shape
            (8,)
        """
        _require_positive(
            in_features=in_features,
            out_features=out_features,
            omega=omega,
            c=c,
        )
        k_w, k_b = jax.random.split(key)
        # siren_W_limit validates layer_type
        w_limit = siren_W_limit(layer_type, in_features, omega, c)
        # W ~ U(-a, a)
        W = jax.random.uniform(
            k_w, (in_features, out_features), minval=-w_limit, maxval=w_limit
        )
        # b_lim = 1 / √d_in
        b_limit = 1.0 / math.sqrt(in_features)
        # b ~ U(-b_lim, b_lim)
        b = jax.random.uniform(k_b, (out_features,), minval=-b_limit, maxval=b_limit)
        return cls(
            W=W,
            b=b,
            omega=omega,
            in_features=in_features,
            out_features=out_features,
            layer_type=layer_type,
            c=c,
        )

    def __call__(self, x: Float[Array, " D_in"]) -> Float[Array, " D_out"]:
        """Apply the layer, `sin(ω (W x + b))`, or `W x + b` for the readout.

        Args:
            x: Input vector `x ∈ ℝ^(d_in)`.

        Returns:
            The output vector `y ∈ ℝ^(d_out)`.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax._src.fields._siren import SirenDense
            >>> layer = SirenDense.init(4, 5, key=jr.PRNGKey(0))
            >>> layer(jnp.ones(4)).shape
            (5,)
        """
        # pre = xᵀ W + b
        pre = einx.dot("i, i o -> o", x, self.W) + self.b
        # the readout has no activation
        if self.layer_type == "last":
            return pre
        # y = sin(ω pre)
        return jnp.sin(self.omega * pre)


class SIREN(eqx.Module):
    """Multi-layer sinusoidal representation network (Sitzmann et al., NeurIPS 2020).

    The topology is a stack of sine-activated layers and a linear readout:

        z₁ = sin(ω₀ (W₀ x + b₀))
        zᵢ₊₁ = sin(ω (Wᵢ zᵢ + bᵢ)),    i = 1 … L−2
        y = W_{L−1} z_{L−1} + b_{L−1}

    Each layer uses the Theorem 1 init regime of `SirenDense`: `"first"` for the
    first layer, `"hidden"` for the intermediate layers and `"last"` for the
    readout. The depth `L` counts all layers including the readout, so `L = 2`
    gives one first layer and one readout with no hidden layers, and `L = 5`
    gives one first layer, three hidden layers and one readout. `L` must be at
    least 2.

    Args:
        layers: The `L` `SirenDense` layers, in order.
        in_features: Input dimension `d_in`.
        hidden_features: Hidden width `H`.
        out_features: Output dimension `d_out`.
        depth: Layer count `L` including the readout.
        first_omega: First-layer frequency `ω₀`.
        hidden_omega: Hidden and readout frequency `ω`.

    Examples:
        A depth-four network from two inputs to one output:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.fields import SIREN
        >>> net = SIREN.init(2, 16, 1, depth=4, key=jr.PRNGKey(0))
        >>> net(jnp.zeros(2)).shape
        (1,)

        The depth counts the readout, so this network has four layers in all:
        one first layer, two hidden layers and one readout.

        >>> len(net.layers)
        4

        Composition with `vmap` over a batch of coordinates:

        >>> import jax
        >>> jax.vmap(net)(jnp.zeros((6, 2))).shape
        (6, 1)
    """

    layers: list[SirenDense]
    in_features: int = eqx.field(static=True)
    hidden_features: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    first_omega: float = eqx.field(static=True)
    hidden_omega: float = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        depth: int,
        key: Array,
        first_omega: float = 30.0,
        hidden_omega: float = 30.0,
        c: float = 6.0,
    ) -> SIREN:
        """Construct a SIREN with the correct per-layer init regimes.

        Args:
            in_features: Input dimension `d_in`.
            hidden_features: Hidden width `H`.
            out_features: Output dimension `d_out`.
            depth: Layer count `L` including the readout; must be at least 2.
            key: PRNG key, split once for each layer.
            first_omega: First-layer frequency `ω₀`.
            hidden_omega: Hidden and readout frequency `ω`.
            c: Constant `c` from Theorem 1.

        Returns:
            The initialised `SIREN`.

        Raises:
            ValueError: If `depth < 2`, or a width, frequency or `c` is not
                positive.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax._src.fields._siren import SIREN
            >>> net = SIREN.init(2, 16, 1, depth=4, key=jr.PRNGKey(0))
            >>> net(jnp.zeros(2)).shape
            (1,)
            >>> len(net.layers)
            4

            A depth below two has no first and last layer, so it is rejected:

            >>> SIREN.init(  # doctest: +IGNORE_EXCEPTION_DETAIL
            ...     2, 16, 1, depth=1, key=jr.PRNGKey(0)
            ... )
            Traceback (most recent call last):
            ValueError: depth must be >= 2 (first + last); got depth=1
        """
        if depth < 2:
            raise ValueError(f"depth must be >= 2 (first + last); got depth={depth}")
        _require_positive(
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            first_omega=first_omega,
            hidden_omega=hidden_omega,
            c=c,
        )
        specs = build_siren_specs(
            in_features,
            hidden_features,
            out_features,
            depth,
            first_omega,
            hidden_omega,
            c,
        )
        keys = jax.random.split(key, depth)
        layers = [
            SirenDense.init(
                spec.in_features,
                spec.out_features,
                key=k,
                omega=spec.omega,
                layer_type=spec.layer_type,
                c=spec.c,
            )
            for spec, k in zip(specs, keys, strict=True)
        ]
        return cls(
            layers=layers,
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            depth=depth,
            first_omega=first_omega,
            hidden_omega=hidden_omega,
        )

    def __call__(self, x: Float[Array, " D_in"]) -> Float[Array, " D_out"]:
        """Run the full forward pass, composing the sine-activated layers.

        Args:
            x: Input vector `x ∈ ℝ^(d_in)`.

        Returns:
            The output vector `y ∈ ℝ^(d_out)`.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax.fields import SIREN
            >>> net = SIREN.init(3, 32, 2, depth=3, key=jr.PRNGKey(0))
            >>> net(jnp.ones(3)).shape
            (2,)
        """
        # z₁ = sin(ω₀ (W₀ x + b₀)), zᵢ₊₁ = sin(ω (Wᵢ zᵢ + bᵢ)), y = W_L z_L + b_L
        z = x
        for layer in self.layers:
            z = layer(z)
        return z


__all__ = [
    "SIREN",
    "SirenDense",
    "SirenLayerSpec",
    "SirenLayerType",
    "build_siren_specs",
    "siren_W_limit",
]
