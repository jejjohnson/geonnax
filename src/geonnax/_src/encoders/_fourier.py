"""Random Fourier encoders: orthogonal random features and Gaussian Fourier features.

`orthogonal_blocks` draws orthogonal frequency blocks, `OrthogonalRandomFeatures`
is the fixed feature map built on them, and `GaussianFourierEncoder` draws its
frequency matrix once in `init`. The feature maps `rff_forward` and
`rff_cosine_forward` live in `functax.basis.features`.
"""

from __future__ import annotations

import math

import einx
import equinox as eqx
import functax.basis.features as _features
import jax
import jax.numpy as jnp
from functax.basis.features import rff_forward
from jaxtyping import Array, Float, PRNGKeyArray

from geonnax._src._checks import (
    promote_to_floating as _promote_to_floating,
)


def orthogonal_blocks(
    in_features: int,
    n_blocks: int,
    *,
    key: jax.Array,
) -> Float[Array, "D_in D_orf"]:
    """Build the ORF frequency matrix `W = [Q₁S₁, …, Q_K S_K]`.

    Each block is a Haar-orthogonal `D × D` matrix `Q_k` with its *columns*
    scaled by independent chi-distributed magnitudes `S_k = diag(s_k)`. The RFF
    forward uses `z = xᵀW`, so columns of `W` carry the per-feature frequencies:
    scaling columns (not rows) preserves the ORF construction where each
    frequency vector is an orthogonal unit direction times its own chi magnitude.

    The result has shape `(D, K·D)`, since each Haar block contributes `D`
    frequency columns.

    Args:
        in_features: Input dimension `D`.
        n_blocks: Number of Haar blocks `K`.
        key: PRNG key for the Haar draws and the chi scales.

    Returns:
        The frequency matrix `W ∈ ℝ^(D×KD)`.

    Examples:
        >>> import jax.random as jr
        >>> from geonnax.encoders import orthogonal_blocks
        >>> W = orthogonal_blocks(3, 2, key=jr.PRNGKey(0))
        >>> W.shape
        (3, 6)

        A single block of a one-dimensional input:

        >>> orthogonal_blocks(1, 1, key=jr.PRNGKey(0)).shape
        (1, 1)

        Composition with `vmap` over a batch of keys:

        >>> import jax
        >>> keys = jr.split(jr.PRNGKey(0), 4)
        >>> jax.vmap(lambda k: orthogonal_blocks(3, 2, key=k))(keys).shape
        (4, 3, 6)
    """
    D = in_features
    blocks: list[Float[Array, "D_in D_in"]] = []
    for _ in range(n_blocks):
        key, k_qr, k_chi = jax.random.split(key, 3)
        # G = Q R, keeping the orthogonal factor Q
        G = jax.random.normal(k_qr, (D, D))
        Q, _ = jnp.linalg.qr(G)
        # s_i = √(∑ⱼ gᵢⱼ²), a chi draw with D degrees of freedom per column
        chi = jnp.sqrt(einx.sum("d [m]", jax.random.normal(k_chi, (D, D)) ** 2))
        # Q_k S_k, scaling each column of Q_k by its own magnitude
        blocks.append(einx.multiply("d m, m -> d m", Q, chi))
    # W = [Q₁S₁, …, Q_K S_K]
    # not einx: the blocks are a Python list whose length is the block count
    return jnp.concatenate(blocks, axis=-1)


class OrthogonalRandomFeatures(eqx.Module):
    """Orthogonal Random Features (Yu et al., 2016), a variance-reduced RFF.

    Frequencies are drawn from blocks of Haar-orthogonal matrices scaled by
    independent chi-distributed magnitudes, giving the same RBF kernel
    approximation as plain `RBFFourierFeatures` *in expectation* but with
    provably lower variance for finite `n_features`.

    Frozen at construction time: no priors, no SVI on `W`. The frequency matrix
    is built once from a `key` and stored as a static array.

    The feature map is the shared RFF map
    `φ(x) = √(1/F) [cos(Wᵀx/ℓ), sin(Wᵀx/ℓ)]`, with `F = n_features`, so calling
    the module on an `(in_features,)` vector yields a `(2F,)` feature vector.

    Args:
        in_features: Input dimension `D`.
        n_features: Number of feature pairs `F`. Must satisfy
            `n_features % in_features == 0` so that ORF blocks tile cleanly.
        lengthscale: Fixed kernel lengthscale `ℓ` (no prior; pass a value).
        W: Pre-built frequency matrix of shape `(in_features, n_features)`.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.encoders import OrthogonalRandomFeatures
        >>> orf = OrthogonalRandomFeatures.init(4, 8, key=jr.PRNGKey(0))
        >>> orf(jnp.ones(4)).shape
        (16,)

        A one-dimensional input with a single block:

        >>> orf_1d = OrthogonalRandomFeatures.init(1, 3, key=jr.PRNGKey(0))
        >>> orf_1d(jnp.ones(1)).shape
        (6,)

        Composition with `vmap` over a batch of points:

        >>> import jax
        >>> jax.vmap(orf)(jnp.ones((5, 4))).shape
        (5, 16)
    """

    in_features: int = eqx.field(static=True)
    n_features: int = eqx.field(static=True)
    lengthscale: Float[Array, ""]
    W: Float[Array, "D_in D_orf"]

    @classmethod
    def init(
        cls,
        in_features: int,
        n_features: int,
        *,
        key: jax.Array,
        lengthscale: float = 1.0,
    ) -> OrthogonalRandomFeatures:
        """Build the frozen ORF frequency matrix and wrap it in the module.

        `n_features` must be divisible by `in_features` so the Haar-orthogonal
        blocks tile cleanly.

        Args:
            in_features: Input dimension `D`.
            n_features: Number of feature pairs `F`, a multiple of `D`.
            key: PRNG key for the frequency matrix.
            lengthscale: Fixed kernel lengthscale `ℓ`, which must be positive.

        Returns:
            A new `OrthogonalRandomFeatures` with its frequency matrix drawn.

        Raises:
            ValueError: If a size or the lengthscale is not positive, or if
                `n_features` is not a multiple of `in_features`.

        Examples:
            >>> import jax.random as jr
            >>> from geonnax.encoders import OrthogonalRandomFeatures
            >>> orf = OrthogonalRandomFeatures.init(4, 8, key=jr.PRNGKey(0))
            >>> orf.W.shape
            (4, 8)
        """
        if lengthscale <= 0:
            raise ValueError(f"lengthscale must be > 0, got {lengthscale}.")
        if in_features <= 0 or n_features <= 0:
            raise ValueError(
                "in_features and n_features must be > 0; got "
                f"in_features={in_features}, n_features={n_features}."
            )
        if n_features % in_features != 0:
            raise ValueError(
                f"n_features ({n_features}) must be divisible by in_features "
                f"({in_features}) so ORF blocks tile cleanly."
            )
        n_blocks = n_features // in_features
        W = orthogonal_blocks(in_features, n_blocks, key=key)
        return cls(
            in_features=in_features,
            n_features=n_features,
            lengthscale=jnp.asarray(lengthscale),
            W=W,
        )

    def __call__(self, x: Float[Array, " D_in"]) -> Float[Array, " D_rff"]:
        """Map `x` to its ORF feature vector `(2F,)`.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax.encoders import OrthogonalRandomFeatures
            >>> orf = OrthogonalRandomFeatures.init(2, 4, key=jr.PRNGKey(0))
            >>> orf(jnp.ones(2)).shape
            (8,)
        """
        # φ(x) = √(1/F) [cos(Wᵀx/ℓ), sin(Wᵀx/ℓ)]
        return _features.rff_forward(self.W, self.lengthscale, self.n_features, x)


class GaussianFourierEncoder(eqx.Module):
    """Gaussian random Fourier-feature positional encoding (Tancik et al., 2020).

    γ(x) = [cos(2πBx), sin(2πBx)],    B_ij ~ 𝒩(0, σ²)

    with `B ∈ ℝ^(M×D)` drawn once in `init` and held as a frozen leaf (read through
    `jax.lax.stop_gradient`; with weight decay, also leave it out of the optimiser
    with `geonnax.layers.trainable_filter`). The scale `σ` sets the bandwidth an MLP
    behind the encoding can fit: the induced neural tangent kernel is stationary with
    spectral density `≈ 𝒩(0, σ²)` in frequency, so a larger `σ` resolves finer
    structure and overfits noise sooner. Inputs should be rescaled to roughly unit
    range first (for example with `LonLatScale`).

    Unlike `OrthogonalRandomFeatures`, which approximates a kernel with a
    lengthscale and a `1/√M` factor, this is an unnormalised positional encoding
    for coordinate networks. It shares the feature map: the forward is
    `√M · rff_forward(Bᵀ, ℓ = 1/(2π), M, x)`.

    Args:
        B: Frequency matrix, shape `(num_frequencies, in_features)`; frozen.
        in_features: Input dimension `D`.
        num_frequencies: Number of frequencies `M`; the output has `2M` entries.

    References:
        Tancik, M., et al. (2020). Fourier features let networks learn high
        frequency functions in low dimensional domains. *NeurIPS*.

    Examples:
        >>> import jax, jax.numpy as jnp, jax.random as jr
        >>> from geonnax import GaussianFourierEncoder
        >>> enc = GaussianFourierEncoder.init(3, 64, sigma=10.0, key=jr.PRNGKey(0))
        >>> enc(jnp.array([0.1, 0.2, 0.3])).shape
        (128,)

        A one-dimensional input with two frequencies:

        >>> enc_1d = GaussianFourierEncoder.init(1, 2, sigma=1.0, key=jr.PRNGKey(0))
        >>> enc_1d(jnp.zeros(1)).shape
        (4,)

        Composition with `vmap` over a batch of points:

        >>> jax.vmap(enc)(jnp.zeros((5, 3))).shape
        (5, 128)
    """

    B: Float[Array, "M D"] = eqx.field(metadata={"trainable": False})
    in_features: int = eqx.field(static=True)
    num_frequencies: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_features: int,
        num_frequencies: int,
        sigma: float,
        *,
        key: PRNGKeyArray,
    ) -> GaussianFourierEncoder:
        """Draw the frequency matrix `B ~ 𝒩(0, σ²)` once.

        Args:
            in_features: Input dimension `D` (`>= 1`).
            num_frequencies: Number of frequencies `M` (`>= 1`).
            sigma: Standard deviation `σ` of the frequencies (`> 0`).
            key: PRNG key for `B`.

        Returns:
            A new `GaussianFourierEncoder`.

        Raises:
            ValueError: If a size is below 1 or `sigma` is not positive.
        """
        if in_features < 1 or num_frequencies < 1:
            raise ValueError(
                "in_features and num_frequencies must be >= 1; "
                f"got {in_features} and {num_frequencies}."
            )
        if not (math.isfinite(sigma) and sigma > 0.0):
            raise ValueError(f"sigma must be finite and > 0; got {sigma}.")
        B = sigma * jax.random.normal(key, (num_frequencies, in_features))
        return cls(B=B, in_features=in_features, num_frequencies=num_frequencies)

    @property
    def num_features(self) -> int:
        """Output width, `2M`."""
        return 2 * self.num_frequencies

    def __call__(self, x: Float[Array, " D"]) -> Float[Array, " two_M"]:
        """Encode one point.

        Args:
            x: Input of shape `(in_features,)`.

        Returns:
            `[cos(2πBx), sin(2πBx)]`, shape `(2M,)`.

        Raises:
            ValueError: If `x` is not of shape `(in_features,)`.

        Examples:
            At the origin `cos(0) = 1` and `sin(0) = 0`, so the cosine half is all ones:

            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax import GaussianFourierEncoder
            >>> enc = GaussianFourierEncoder.init(2, 4, sigma=1.0, key=jr.PRNGKey(0))
            >>> (enc(jnp.zeros(2)) + 0.0).tolist()
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        """
        if x.shape != (self.in_features,):
            raise ValueError(
                f"x must have shape ({self.in_features},); got {x.shape}. "
                "Use jax.vmap to encode a batch."
            )
        x = _promote_to_floating(x)
        # The phase reaches tens of radians, so it is formed in at least
        # float32 (half precision would ruin it) and cast back afterwards.
        work = jnp.promote_types(x.dtype, jnp.float32)
        # Wᵀ = Bᵀ, frozen so no gradient flows into the frequencies
        W = einx.id("m d -> d m", jax.lax.stop_gradient(self.B).astype(work))
        m = self.num_frequencies
        # φ(x) = √(1/M) [cos(Wᵀx/ℓ), sin(Wᵀx/ℓ)] with ℓ = 1/(2π), so Wᵀx/ℓ = 2πBx
        # The √M below undoes the 1/√M kernel scaling of the shared map.
        feats = rff_forward(W, 1.0 / (2.0 * jnp.pi), m, x.astype(work))
        # γ(x) = √M φ(x)
        return (jnp.sqrt(jnp.asarray(m, dtype=work)) * feats).astype(x.dtype)
