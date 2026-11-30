"""Random Fourier encoders: orthogonal random features and Gaussian Fourier features.

``orthogonal_blocks`` draws orthogonal frequency blocks, `OrthogonalRandomFeatures`
is the fixed feature map built on them, and `GaussianFourierEncoder` draws its
frequency matrix once in ``init``. The feature maps ``rff_forward`` and
``rff_cosine_forward`` live in `functax.basis.features`.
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
    """Build the ORF frequency matrix as ``[Q_1 S_1, ..., Q_K S_K]``.

    Each block is a Haar-orthogonal ``D x D`` matrix with its *columns*
    scaled by independent chi-distributed magnitudes. The RFF forward uses
    ``z = x @ W`` so columns of ``W`` carry the per-feature frequencies:
    scaling columns (not rows) preserves the ORF construction where each
    frequency vector is an orthogonal unit direction times its own chi
    magnitude.

    The result has shape ``(D, n_blocks * D)`` — each Haar block
    contributes ``D`` frequency columns.

    Examples:
        >>> import jax.random as jr
        >>> from geonnax.encoders import orthogonal_blocks
        >>> W = orthogonal_blocks(3, 2, key=jr.PRNGKey(0))
        >>> W.shape
        (3, 6)
    """
    D = in_features
    blocks: list[Float[Array, "D_in D_in"]] = []
    for _ in range(n_blocks):
        key, k_qr, k_chi = jax.random.split(key, 3)
        G = jax.random.normal(k_qr, (D, D))
        Q, _ = jnp.linalg.qr(G)
        # Chi-distributed scale per column (sqrt of chi-squared with df=D).
        chi = jnp.sqrt(jnp.sum(jax.random.normal(k_chi, (D, D)) ** 2, axis=-1))  # (D,)
        blocks.append(Q * chi[None, :])
    return jnp.concatenate(blocks, axis=-1)  # (D, n_blocks * D)


class OrthogonalRandomFeatures(eqx.Module):
    r"""Orthogonal Random Features (Yu et al., 2016) — variance-reduced RFF.

    Frequencies are drawn from blocks of Haar-orthogonal matrices scaled by
    independent chi-distributed magnitudes, giving the same RBF kernel
    approximation as plain ``RBFFourierFeatures`` *in expectation* but
    with provably lower variance for finite ``n_features``.

    Frozen at construction time — no priors, no SVI on ``W``. The frequency
    matrix is built once from a ``key`` and stored as a static array.

    Attributes:
        in_features: Input dimension $D$.
        n_features: Number of feature pairs. Must satisfy
            ``n_features % in_features == 0`` so that ORF blocks tile cleanly.
        lengthscale: Fixed kernel lengthscale (no prior; pass a value).
        W: Pre-built frequency matrix of shape ``(in_features, n_features)``.

    The feature map is the shared RFF map
    $\phi(x) = \sqrt{1/D}\,[\cos(W^\top x/\ell),\,\sin(W^\top x/\ell)]$,
    so calling the module on a ``(in_features,)`` vector yields a
    ``(2 * n_features,)`` feature vector.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.encoders import OrthogonalRandomFeatures
        >>> orf = OrthogonalRandomFeatures.init(4, 8, key=jr.PRNGKey(0))
        >>> orf(jnp.ones(4)).shape
        (16,)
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

        ``n_features`` must be divisible by ``in_features`` so the
        Haar-orthogonal blocks tile cleanly.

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
        r"""Map ``x`` to its ORF feature vector ``(2 * n_features,)``.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax.encoders import OrthogonalRandomFeatures
            >>> orf = OrthogonalRandomFeatures.init(2, 4, key=jr.PRNGKey(0))
            >>> orf(jnp.ones(2)).shape
            (8,)
        """
        # (D_in,) -> (2 * n_features,)
        return _features.rff_forward(self.W, self.lengthscale, self.n_features, x)


class GaussianFourierEncoder(eqx.Module):
    r"""Gaussian random Fourier-feature positional encoding (Tancik et al., 2020).

    $$
    \gamma(x) = \big[\cos(2\pi B x),\ \sin(2\pi B x)\big],
    \qquad B_{ij} \sim \mathcal{N}(0, \sigma^2),
    $$

    with $B \in \mathbb{R}^{M \times D}$ drawn once in `init` and held as a
    frozen leaf (read through `jax.lax.stop_gradient`). The scale $\sigma$
    sets the bandwidth an MLP behind the encoding can fit: the induced neural
    tangent kernel is stationary with spectral density
    $\approx \mathcal{N}(0, \sigma^2)$ in frequency, so a larger $\sigma$
    resolves finer structure and overfits noise sooner. Inputs should be
    rescaled to roughly unit range first (for example with `LonLatScale`).

    Unlike `OrthogonalRandomFeatures`, which approximates a kernel with a
    lengthscale and a $1/\sqrt{M}$ factor, this is an unnormalised positional
    encoding for coordinate networks. It shares the feature map: the forward
    is $\sqrt{M}\,$`rff_forward`$(B^\top, \ell = 1/(2\pi), M, x)$.

    Attributes:
        B: Frequency matrix, shape ``(num_frequencies, in_features)``; frozen.
        in_features: Input dimension $D$.
        num_frequencies: Number of frequencies $M$; the output has $2M$
            entries.

    References:
        Tancik, M., et al. (2020). Fourier features let networks learn high
        frequency functions in low dimensional domains. *NeurIPS*.

    Examples:
        >>> import jax, jax.numpy as jnp, jax.random as jr
        >>> from geonnax import GaussianFourierEncoder
        >>> enc = GaussianFourierEncoder.init(3, 64, sigma=10.0, key=jr.PRNGKey(0))
        >>> enc(jnp.array([0.1, 0.2, 0.3])).shape
        (128,)
        >>> jax.vmap(enc)(jnp.zeros((5, 3))).shape
        (5, 128)
    """

    B: Float[Array, "M D"]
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
        """Draw the frequency matrix B ~ N(0, σ²) once.

        Args:
            in_features: Input dimension (``>= 1``).
            num_frequencies: Number of frequencies $M$ (``>= 1``).
            sigma: Standard deviation of the frequencies (``> 0``).
            key: PRNG key for $B$.

        Returns:
            A new `GaussianFourierEncoder`.

        Raises:
            ValueError: If a size is below 1 or ``sigma`` is not positive.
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
        """Output width, ``2 * num_frequencies``."""
        return 2 * self.num_frequencies

    def __call__(self, x: Float[Array, " D"]) -> Float[Array, " two_M"]:
        """Encode one point.

        Args:
            x: Input of shape ``(in_features,)``.

        Returns:
            ``[cos(2πBx), sin(2πBx)]``, shape ``(2 * num_frequencies,)``.

        Raises:
            ValueError: If ``x`` is not of shape ``(in_features,)``.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax import GaussianFourierEncoder
            >>> enc = GaussianFourierEncoder.init(2, 4, sigma=1.0, key=jr.PRNGKey(0))
            >>> (enc(jnp.zeros(2)) + 0.0).tolist()  # cos(0) = 1, sin(0) = 0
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
        W = einx.id("m d -> d m", jax.lax.stop_gradient(self.B).astype(work))
        # The shared map is sqrt(1/M)·[cos(xW/ℓ), sin(xW/ℓ)]; ℓ = 1/(2π) gives the
        # 2πBx phase, and the sqrt(M) undoes its kernel-approximation scaling.
        m = self.num_frequencies
        feats = rff_forward(W, 1.0 / (2.0 * jnp.pi), m, x.astype(work))
        return (jnp.sqrt(jnp.asarray(m, dtype=work)) * feats).astype(x.dtype)
