"""Band-limited resampling and an aliasing-reduced pointwise activation.

These are the two primitives of the convolutional neural operator (Raonić et
al., NeurIPS 2023, arXiv:2302.01178, SM A.4). Unlike `Downsample` and
`Upsample`, which rearrange channels losslessly, they change the number of
samples of the same function on a periodic domain `[0, 1)^d`.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


def _band_slices(n_in: int, n_out: int, *, last: bool) -> list[tuple[slice, slice]]:
    """Input and output slice pairs of the modes one axis keeps when resampled."""
    if n_in == n_out:
        return [(slice(None), slice(None))]
    # m = ⌊(min(n_in, n_out) + 1) / 2⌋ counts the k ≥ 0 with |k| < min / 2
    # the Nyquist bin of an even grid has no conjugate partner, so it is dropped
    # and the kept spectrum stays Hermitian
    m = (min(n_in, n_out) + 1) // 2
    pairs = [(slice(0, m), slice(0, m))]
    # the rfft-halved last axis holds only k ≥ 0, every other axis also keeps k < 0
    if not last and m > 1:
        pairs.append((slice(n_in - m + 1, n_in), slice(n_out - m + 1, n_out)))
    return pairs


def band_limited_resize(
    x: Float[Array, "C *spatial"], out_spatial: tuple[int, ...]
) -> Float[Array, "C *out_spatial"]:
    """Resample a periodic field onto a new grid by Fourier truncation or padding.

    The samples `x_j` on the grid `j / N` of `[0, 1)^d` are read as the
    trigonometric polynomial with discrete Fourier coefficients
    `x̂_k = (∏_a N_a)⁻¹ ∑_j x_j e^(-2πi k·j/N)`, which is then evaluated on the
    grid `j / M`:

        y_j = ∑_{k ∈ K} x̂_k e^(2πi k·j/M),   K = ∏_a K_a,

    with `K_a` every bin of axis `a` when `M_a = N_a`, and otherwise
    `K_a = {k : |k| < min(N_a, M_a)/2}`. Downsampling crops the high modes (an
    ideal low-pass), upsampling zero-pads them (band-limited interpolation). The
    Nyquist bin of an even grid is dropped on a resized axis because it has no
    conjugate partner on the other grid.

    Algorithm:
        1. Take the Fourier coefficients `x̂ = rfftn(x)`, scaled by `1 / ∏_a N_a`.
        2. Allocate `ŷ` on the half-spectrum of the new grid, filled with zeros.
        3. For every combination of per-axis kept-mode slice pairs, copy
           `x̂[in]` to `ŷ[out]`, truncating or zero-padding.
        4. Return `y = irfftn(ŷ)` on the grid `M`, with no further scaling.

    Consequences: a field whose spectrum lies in `|k_a| < min(N_a, M_a)/2` is
    resampled exactly, and resizing up then back down is the identity on any
    field without Nyquist content. Down then up is a projection, not an identity.

    The domain is assumed periodic: a non-periodic field has a jump at the
    boundary and resampling it rings (Gibbs). The resampling is the ideal (sinc)
    filter in the Fourier domain; CNO's reference implementation uses
    windowed-sinc filters instead (Raonić et al., NeurIPS 2023,
    arXiv:2302.01178, SM A.4 and C.1.4).

    Args:
        x: One channel-first example `x ∈ ℝ^(C×*spatial)`.
        out_spatial: Target grid extents `M`, one per spatial axis of `x`.

    Returns:
        The resampled field `y ∈ ℝ^(C×*out_spatial)`, in the floating dtype of
        the transform (`x`'s dtype for a floating `x`).

    Raises:
        ValueError: If `x` has no spatial axis, `out_spatial` has a different
            length than `x.shape[1:]`, or any target extent is below 1.

    Examples:
        A sine with three periods on 16 samples, resampled exactly onto 40
        samples:

        >>> import jax, jax.numpy as jnp
        >>> from geonnax.layers import band_limited_resize
        >>> s = jnp.arange(16) / 16
        >>> x = jnp.stack([jnp.sin(2 * jnp.pi * 3 * s)])
        >>> y = band_limited_resize(x, (40,))
        >>> t = jnp.arange(40) / 40
        >>> bool(jnp.allclose(y[0], jnp.sin(2 * jnp.pi * 3 * t), atol=1e-5))
        True

        A non-square two-dimensional resize, with the shape of the result:

        >>> band_limited_resize(jnp.ones((2, 32, 24)), (16, 48)).shape
        (2, 16, 48)

        Composition with `vmap` over a batch of one-dimensional fields:

        >>> resize = lambda f: band_limited_resize(f, (16,))
        >>> jax.vmap(resize)(jnp.ones((4, 1, 32))).shape
        (4, 1, 16)
    """
    in_spatial = tuple(x.shape[1:])
    out_spatial = tuple(int(s) for s in out_spatial)
    if not in_spatial:
        raise ValueError(f"x must have shape (C, *spatial), got {x.shape}.")
    if len(out_spatial) != len(in_spatial):
        raise ValueError(
            f"out_spatial must have {len(in_spatial)} extents (one per spatial "
            f"axis of x), got {out_spatial}."
        )
    if any(s < 1 for s in out_spatial):
        raise ValueError(f"all out_spatial extents must be >= 1, got {out_spatial}.")
    if out_spatial == in_spatial:
        return x
    d = len(in_spatial)
    axes = tuple(range(1, d + 1))
    # --- Fourier coefficients ---
    # x̂ = rfftn(x) / ∏_a N_a
    x_ft = jnp.fft.rfftn(x, axes=axes, norm="forward")
    per_axis = [
        _band_slices(n, m, last=a == d - 1)
        for a, (n, m) in enumerate(zip(in_spatial, out_spatial, strict=True))
    ]
    # --- truncate or zero-pad the modes ---
    # ŷ = 0 on the half-spectrum of the new grid
    y_ft = jnp.zeros(
        (x.shape[0], *out_spatial[:-1], out_spatial[-1] // 2 + 1), dtype=x_ft.dtype
    )
    for combo in itertools.product(*per_axis):
        src = (slice(None), *(pair[0] for pair in combo))
        dst = (slice(None), *(pair[1] for pair in combo))
        # ŷ[out] ← x̂[in]
        y_ft = y_ft.at[dst].set(x_ft[src])
    # --- back to the grid ---
    # y_j = ∑_k ŷ_k e^(2πi k·j/M)
    return jnp.fft.irfftn(y_ft, s=out_spatial, axes=axes, norm="forward")


class AntiAliasedActivation(eqx.Module):
    """A pointwise nonlinearity between band-limited function spaces.

    The CNO activation operator (Raonić et al., NeurIPS 2023,
    arXiv:2302.01178, SM A.4), after the alias-free activation of Karras et al.
    (*Alias-Free Generative Adversarial Networks*, NeurIPS 2021,
    arXiv:2106.12423). With `U_r` the band-limited resize by an integer factor
    `r = up` along every spatial axis and `D_r = U_r⁻¹` its ideal low-pass
    downsample (`band_limited_resize`),

        Σ(x) = D_r σ(U_r x).

    Algorithm:
        1. Resize `x` band-limited onto the grid `r` times finer, `v = U_r x`.
        2. Apply the pointwise `σ` on that grid, which creates new harmonics.
        3. Low-pass and decimate `v` back onto the original grid, `y = D_r v`.

    A pointwise `σ` on the original grid folds every harmonic above the Nyquist
    frequency back into the retained band. On the `r`-times finer grid only
    harmonics above `(r − ½)N` fold into `|k| < N/2`, and those decay fast for a
    smooth `σ`, so the output approximates the band-limited projection of the
    continuous `σ(x)` far better (see `tests/test_antialias.py`). This *reduces*
    aliasing rather than eliminating it, and assumes a periodic domain. A network
    built from it is still effectively tied to its training resolution
    (interpolate to that grid, evaluate, interpolate back): the construction buys
    robustness to the grid, not free zero-shot super-resolution. CNO uses
    `up = 2` (SM A.4) and windowed-sinc filters; this layer uses the ideal
    Fourier filter.

    Args:
        activation: The pointwise nonlinearity `σ` (static).
        up: Integer upsampling factor `r` of the grid the nonlinearity is
            evaluated on (static).
        num_spatial_dims: Number of trailing spatial axes `d` (static).

    Examples:
        GELU with `up = 2` on a two-dimensional field, shape-preserving:

        >>> import jax, jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import AntiAliasedActivation
        >>> act = AntiAliasedActivation.init(2)
        >>> act(jr.normal(jr.PRNGKey(0), (4, 32, 32))).shape
        (4, 32, 32)

        ReLU with `up = 4` on a one-dimensional field:

        >>> act = AntiAliasedActivation.init(1, activation=jax.nn.relu, up=4)
        >>> act(jnp.ones((3, 64))).shape
        (3, 64)

        With `up = 1` the grid is not refined, so the layer is the plain
        pointwise activation:

        >>> plain = AntiAliasedActivation.init(1, up=1)
        >>> x = jr.normal(jr.PRNGKey(1), (2, 16))
        >>> bool(jnp.allclose(plain(x), jax.nn.gelu(x)))
        True

        Composition with `vmap` over a batch of 8 fields:

        >>> jax.vmap(act)(jnp.ones((8, 3, 64))).shape
        (8, 3, 64)
    """

    activation: Callable[[Array], Array] = eqx.field(static=True)
    up: int = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        num_spatial_dims: int,
        *,
        activation: Callable[[Array], Array] = jax.nn.gelu,
        up: int = 2,
    ) -> AntiAliasedActivation:
        """Construct an anti-aliased activation (no parameters, so no key).

        Args:
            num_spatial_dims: Number of trailing spatial axes `d` of the input.
            activation: Pointwise nonlinearity `σ`; GELU by default (CNO uses
                leaky ReLU, Raonić et al., NeurIPS 2023).
            up: Integer factor `r` of the finer grid the nonlinearity is
                evaluated on; `1` reduces to the plain pointwise `activation`.

        Returns:
            The activation module.

        Raises:
            ValueError: If `num_spatial_dims` or `up` is below 1.
        """
        if num_spatial_dims < 1:
            raise ValueError(f"num_spatial_dims must be >= 1, got {num_spatial_dims}.")
        if up < 1:
            raise ValueError(f"up must be an integer >= 1, got {up}.")
        return cls(
            activation=activation, up=int(up), num_spatial_dims=int(num_spatial_dims)
        )

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *spatial"]:
        """Apply `Σ(x) = D_r σ(U_r x)` to a channel-first field.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)`.

        Returns:
            The activated field `y` of the same shape as `x`.

        Raises:
            ValueError: If `x` does not have `num_spatial_dims` spatial axes.
        """
        if x.ndim != 1 + self.num_spatial_dims:
            raise ValueError(
                f"expected (C, *spatial) with {self.num_spatial_dims} spatial "
                f"axes, got shape {x.shape}."
            )
        spatial = tuple(x.shape[1:])
        # evaluate on the grid refined by the factor r along every axis
        fine = tuple(self.up * n for n in spatial)
        # v = σ(U_r x)
        v = self.activation(band_limited_resize(x, fine))
        # y = D_r v
        return band_limited_resize(v, spatial)


__all__ = ["AntiAliasedActivation", "band_limited_resize"]
