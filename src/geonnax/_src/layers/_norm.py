"""Normalization layers beyond Equinox's built-ins."""

from __future__ import annotations

import einx
import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float


class GlobalResponseNorm(eqx.Module):
    """Global Response Normalization (Woo et al., 2023, "ConvNeXt-V2").

    The layer computes a per-channel global response, the L2 norm over the
    spatial positions. It divides each response by its mean over channels, then
    rescales and shifts every channel with learnable `gamma` and `beta` and adds
    an identity residual. This encourages feature diversity across channels at
    negligible cost and starts as the identity transform.

    For a channel-first field `x ∈ ℝ^(C×*spatial)`, with spatial norm
    `g_c = ‖x_c‖₂`, channel mean `ḡ = (1/C) ∑_c g_c` and normalised response
    `n_c = g_c / (ḡ + ε)`:

        y = γ ⊙ (x ⊙ n) + β + x

    Args:
        gamma: Per-channel scale `γ`, shape `(C, *ones)`.
        beta: Per-channel shift `β`, shape `(C, *ones)`.
        num_spatial_dims: Number of trailing spatial axes.
        eps: Numerical floor `ε`.

    Examples:
        Initialised to the identity, so it returns its input unchanged at first:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import GlobalResponseNorm
        >>> grn = GlobalResponseNorm.init(4, 2)
        >>> x = jr.normal(jr.PRNGKey(0), (4, 6, 6))
        >>> bool(jnp.allclose(grn(x), x))
        True

        A one-dimensional field with `C = 3` and `N = 8` points:

        >>> grn_1d = GlobalResponseNorm.init(3, 1)
        >>> grn_1d(jnp.ones((3, 8))).shape
        (3, 8)

        Composition with `vmap` over a batch of fields:

        >>> import jax
        >>> batched = jax.vmap(grn)(jnp.ones((2, 4, 6, 6)))
        >>> batched.shape
        (2, 4, 6, 6)
    """

    gamma: Float[Array, "C *ones"]
    beta: Float[Array, "C *ones"]
    num_spatial_dims: int = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    @classmethod
    def init(
        cls, channels: int, num_spatial_dims: int, *, eps: float = 1e-6
    ) -> GlobalResponseNorm:
        """Construct a GRN initialised to the identity transform.

        Args:
            channels: Number of channels `C`.
            num_spatial_dims: Number of trailing spatial axes.
            eps: Numerical floor `ε`.

        Returns:
            A layer with `γ = 0` and `β = 0`, which is the identity at start.
        """
        shape = (channels,) + (1,) * num_spatial_dims
        return cls(
            gamma=jnp.zeros(shape),
            beta=jnp.zeros(shape),
            num_spatial_dims=num_spatial_dims,
            eps=eps,
        )

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *spatial"]:
        """Apply the global response normalisation to a channel-first field.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)`.

        Returns:
            The field `y` of the same shape as `x`.
        """
        # the spatial axes are 1..num_spatial_dims; their count varies, so einx
        # cannot name them and the reduction stays with jnp
        axes = tuple(range(1, self.num_spatial_dims + 1))
        # g = √(∑ᵢ xᵢ² + ε)
        gx = jnp.sqrt(jnp.sum(x**2, axis=axes, keepdims=True) + self.eps)
        # n = g / (ḡ + ε)
        nx = gx / (einx.mean("[c] ... -> 1 ...", gx) + self.eps)
        # y = γ ⊙ (x ⊙ n) + β + x
        return self.gamma * (x * nx) + self.beta + x


__all__ = ["GlobalResponseNorm"]
