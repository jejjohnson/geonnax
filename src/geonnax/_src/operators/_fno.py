"""Fourier Neural Operator (Li et al., 2021) and its blocks.

Holds `DomainPadding`, `FNOBlock` and `FNO`. The spectral weights can be factorised
(CP, Tucker, TT), which gives the Tensorized FNO (Kossaifi et al., 2023).
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from geonnax._src.layers._factorized import Factorization
from geonnax._src.layers._primitives import pointwise
from geonnax._src.layers._spectral import SpectralConv


class DomainPadding(eqx.Module):
    """Zero-pad spatial axes by a fraction of their size, then crop back.

    The FNO's FFT is implicitly periodic, so opposite boundaries of a non-periodic
    field couple unless the input is padded first. For a field
    `x ∈ ℝ^(C×n₁×⋯×n_d)` and padding fraction `p`, each axis grows from `sᵢ` to
    `sᵢ + round(p sᵢ)`, and the crop restores `sᵢ`.

    Args:
        padding: Fraction `p` of each spatial extent to append, for example `0.0625`.
        num_spatial_dims: Number of trailing spatial axes `d`.

    Examples:
        Pad an 8 × 8 field by a quarter of each side, then crop it back:

        >>> import jax.numpy as jnp
        >>> from geonnax.operators import DomainPadding
        >>> dp = DomainPadding(padding=0.25, num_spatial_dims=2)
        >>> padded = dp.pad(jnp.ones((3, 8, 8)))
        >>> padded.shape
        (3, 10, 10)
        >>> dp.unpad(padded, (8, 8)).shape
        (3, 8, 8)

        A one-dimensional field pads only its single axis:

        >>> dp_1d = DomainPadding(padding=0.5, num_spatial_dims=1)
        >>> dp_1d.pad(jnp.ones((2, 8))).shape
        (2, 12)

        Composition with `jax.vmap` over a batch:

        >>> import jax
        >>> jax.vmap(dp.pad)(jnp.ones((4, 3, 8, 8))).shape
        (4, 3, 10, 10)
    """

    padding: float = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)

    def pad(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *padded"]:
        """Append `round(p sᵢ)` zeros at the end of each spatial axis `i`.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)`.

        Returns:
            The padded field `x̃ ∈ ℝ^(C×*padded)`.
        """
        # pᵢ = round(p sᵢ)
        pads = [round(self.padding * s) for s in x.shape[1:]]
        # x̃ = [x, 0] along each spatial axis
        config = [(0, 0), *((0, p) for p in pads)]
        return jnp.pad(x, config)

    def unpad(
        self, x: Float[Array, "C *padded"], spatial: tuple[int, ...]
    ) -> Float[Array, "C *spatial"]:
        """Crop a padded field back to the original `spatial` extents.

        Args:
            x: Padded field `x̃ ∈ ℝ^(C×*padded)`.
            spatial: Original extents `(s₁, …, s_d)` of the spatial axes.

        Returns:
            The cropped field `x ∈ ℝ^(C×*spatial)`.
        """
        # x = x̃[:, :s₁, …, :s_d]
        return x[(slice(None), *(slice(0, s) for s in spatial))]


class FNOBlock(eqx.Module):
    """One Fourier layer: a spectral convolution plus a pointwise skip.

    The layer maps `v ∈ ℝ^(C×*spatial)` to `σ(𝓚 v + W v)`. The global term is
    `𝓚 = 𝓕⁻¹ R 𝓕`, which acts on the retained Fourier modes, and `W` is a local
    `1×1` channel mix. The last block of an FNO omits `σ`, so the output stays
    linear before the projection (Li et al., 2021).

    Args:
        spectral: Global spectral mixing `𝓚`, a `SpectralConv`.
        pointwise: Local `1×1` channel-mixing skip `W`.
        activation: Pointwise nonlinearity `σ`, static.
        use_activation: Whether to apply `σ`, static; `False` for a linear block.

    Examples:
        A block keeps the channel width and the grid:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax._src.operators._fno import FNOBlock
        >>> blk = FNOBlock.init(8, (6, 6), key=jr.PRNGKey(0))
        >>> blk(jnp.ones((8, 32, 32))).shape
        (8, 32, 32)

        A one-dimensional block with six retained modes:

        >>> blk_1d = FNOBlock.init(8, (6,), key=jr.PRNGKey(0))
        >>> blk_1d(jnp.ones((8, 32))).shape
        (8, 32)

        Composition with `jax.vmap` over a batch:

        >>> import jax
        >>> jax.vmap(blk)(jnp.ones((4, 8, 32, 32))).shape
        (4, 8, 32, 32)
    """

    spectral: SpectralConv
    pointwise: eqx.nn.Conv
    activation: Callable[[Array], Array] = eqx.field(static=True)
    use_activation: bool = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        channels: int,
        n_modes: tuple[int, ...],
        *,
        key: Array,
        factorization: Factorization = "dense",
        rank: float | int = 0.5,
        activation: Callable[[Array], Array] = jax.nn.gelu,
        use_activation: bool = True,
    ) -> FNOBlock:
        """Construct a Fourier block at fixed channel width `C`.

        Args:
            channels: Channel width `C`, kept on input and output.
            n_modes: Retained Fourier modes per spatial axis; its length sets the
                spatial rank.
            key: PRNG key, split between the spectral and the pointwise weights.
            factorization: Spectral-weight form, `"dense"`, `"cp"`, `"tucker"` or
                `"tt"`.
            rank: Rank of the factorised forms; ignored when dense.
            activation: Pointwise nonlinearity `σ`.
            use_activation: Whether to apply `σ`.

        Returns:
            An `FNOBlock` on `C` channels.
        """
        k_sp, k_pw = jax.random.split(key)
        spectral = SpectralConv.init(
            channels,
            channels,
            n_modes,
            key=k_sp,
            factorization=factorization,
            rank=rank,
        )
        skip = pointwise(len(n_modes), channels, channels, key=k_pw)
        return cls(
            spectral=spectral,
            pointwise=skip,
            activation=activation,
            use_activation=use_activation,
        )

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *spatial"]:
        """Apply the spectral and pointwise terms, then the activation."""
        # h = 𝓚 x + W x
        h = self.spectral(x) + self.pointwise(x)
        # y = σ(h), or y = h for a linear block
        return self.activation(h) if self.use_activation else h


class FNO(eqx.Module):
    """Fourier Neural Operator: lifting, Fourier blocks, then projection.

    The operator maps `x ∈ ℝ^(C_in×*spatial)` to `y ∈ ℝ^(C_out×*spatial)` through

        v₀ = P x,    v_{l+1} = σ(𝓚_l v_l + W_l v_l),    y = Q₂ σ(Q₁ v_L),

    where `P` is the lifting, `Q₁` and `Q₂` the projection, `𝓚_l` the spectral
    convolution of block `l`, and `σ` is omitted on the last block. Each spatial
    extent must exceed twice its mode count. The spectral weights act on the
    retained modes only, so the same parameters evaluate at any resolution above
    that count: train on one grid, apply on another (Li et al., 2021).

    Args:
        lifting: Pointwise map `P`, from `C_in` to `C_hidden` channels.
        blocks: The Fourier layers.
        proj1: First projection `Q₁`, from `C_hidden` to the projection width.
        proj2: Second projection `Q₂`, to `C_out` channels.
        domain_padding: Optional non-periodic padding wrapper, or `None`.
        activation: Pointwise nonlinearity `σ`, static.
        num_spatial_dims: Number of spatial axes `d`, static.
        in_channels: Input channels `C_in`, static.
        out_channels: Output channels `C_out`, static.
        hidden_channels: Hidden channel width `C_hidden`, static.

    Examples:
        A 2D operator mapping a 3-channel field to 1 channel, evaluated at two
        resolutions with the *same* parameters:

        >>> import jax, jax.numpy as jnp, jax.random as jr
        >>> from geonnax.operators import FNO
        >>> op = FNO.init(3, 1, (8, 8), key=jr.PRNGKey(0),
        ...               hidden_channels=16, n_layers=3)
        >>> op(jnp.ones((3, 32, 32))).shape
        (1, 32, 32)

        The same parameters on a finer grid, which the operator is invariant to:

        >>> op(jnp.ones((3, 64, 64))).shape
        (1, 64, 64)

        Composition with `jax.vmap` over a batch:

        >>> jax.vmap(op)(jnp.ones((4, 3, 32, 32))).shape
        (4, 1, 32, 32)

        Tensorized weights (Tucker form) and domain padding for non-periodic
        fields:

        >>> op = FNO.init(2, 2, (6, 6), key=jr.PRNGKey(0), hidden_channels=8,
        ...               n_layers=2, factorization="tucker", rank=0.5,
        ...               domain_padding=0.1)
        >>> op(jnp.ones((2, 40, 40))).shape
        (2, 40, 40)

    References:
        Li et al. (2021), the Fourier neural operator; Kossaifi et al. (2023), the
        tensorized form.
    """

    lifting: eqx.nn.Conv
    blocks: list[FNOBlock]
    proj1: eqx.nn.Conv
    proj2: eqx.nn.Conv
    domain_padding: DomainPadding | None
    activation: Callable[[Array], Array] = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    hidden_channels: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        n_modes: tuple[int, ...],
        *,
        key: Array,
        hidden_channels: int = 32,
        n_layers: int = 4,
        projection_channels: int | None = None,
        factorization: Factorization = "dense",
        rank: float | int = 0.5,
        activation: Callable[[Array], Array] = jax.nn.gelu,
        domain_padding: float = 0.0,
    ) -> FNO:
        """Construct an FNO.

        Args:
            in_channels: Number of input channels `C_in`.
            out_channels: Number of output channels `C_out`.
            n_modes: Retained Fourier modes per spatial axis; its length sets the
                spatial rank.
            key: PRNG key.
            hidden_channels: Channel width of the Fourier blocks.
            n_layers: Number of Fourier blocks.
            projection_channels: Hidden width of the projection MLP; defaults to
                `hidden_channels`.
            factorization: Spectral-weight form, `"dense"`, `"cp"`, `"tucker"` or
                `"tt"`.
            rank: Rank of the factorised forms; ignored when dense.
            activation: Pointwise nonlinearity `σ`.
            domain_padding: Fraction of spatial padding for non-periodic inputs;
                `0` disables it.

        Returns:
            An `FNO` from `C_in` to `C_out` channels.

        Raises:
            ValueError: If `n_layers < 1` or `n_modes` is empty.
        """
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}.")
        if len(n_modes) == 0:
            raise ValueError("n_modes must be non-empty.")
        d = len(n_modes)
        projection_channels = projection_channels or hidden_channels

        k_lift, k_p1, k_p2, k_blocks = jax.random.split(key, 4)
        lifting = pointwise(d, in_channels, hidden_channels, key=k_lift)
        bkeys = jax.random.split(k_blocks, n_layers)
        blocks = [
            FNOBlock.init(
                hidden_channels,
                n_modes,
                key=bkeys[i],
                factorization=factorization,
                rank=rank,
                activation=activation,
                # The last Fourier block stays linear before projection.
                use_activation=i < n_layers - 1,
            )
            for i in range(n_layers)
        ]
        proj1 = pointwise(d, hidden_channels, projection_channels, key=k_p1)
        proj2 = pointwise(d, projection_channels, out_channels, key=k_p2)

        dp = (
            DomainPadding(padding=domain_padding, num_spatial_dims=d)
            if domain_padding > 0.0
            else None
        )
        return cls(
            lifting=lifting,
            blocks=blocks,
            proj1=proj1,
            proj2=proj2,
            domain_padding=dp,
            activation=activation,
            num_spatial_dims=d,
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
        )

    def __call__(
        self, x: Float[Array, "C_in *spatial"]
    ) -> Float[Array, "C_out *spatial"]:
        """Apply the lifting, the Fourier blocks and the projection to one field."""
        spatial = x.shape[1:]
        # pad before the FFT, so its periodicity does not wrap the boundary
        if self.domain_padding is not None:
            x = self.domain_padding.pad(x)

        # v₀ = P x
        x = self.lifting(x)
        for block in self.blocks:
            # vₗ₊₁ = blockₗ(vₗ)
            x = block(x)
        # v ← σ(Q₁ v)
        x = self.activation(self.proj1(x))
        # y = Q₂ v
        x = self.proj2(x)

        # crop the padding, so the output grid matches the input grid
        if self.domain_padding is not None:
            x = self.domain_padding.unpad(x, spatial)
        return x


FourierNeuralOperator = FNO
"""Verbose alias for `FNO`."""
