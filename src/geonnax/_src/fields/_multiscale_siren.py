"""Multi-scale sinusoidal networks: frequency-banded SIRENs summed at the readout.

A plain SIREN carries a single first-layer frequency `ω₀`, which fixes the band
the network is biased toward (Rahaman et al., 2019; Wang et al., 2021). The
`MultiScaleSIREN` runs `K` independent SIRENs at log-spaced first-layer
frequencies. The Bayesian variant, with priors per band, lives downstream in
pyrox; this module is the deterministic core.
"""

from __future__ import annotations

import equinox as eqx
import jax
from jaxtyping import Array, Float, PRNGKeyArray

from geonnax._src.fields._siren import SIREN


def log_spaced_omegas(
    omega_min: float,
    omega_max: float,
    num_scales: int,
) -> tuple[float, ...]:
    """Return `num_scales` log-spaced frequencies spanning the closed band.

    The `k`-th frequency is

        ω₀^(k) = ω_min (ω_max / ω_min)^((k−1) / (K−1)),    k = 1 … K,

    which matches the endpoints of `numpy.logspace`. A single scale degenerates
    to `(ω_min,)`.

    Args:
        omega_min: Lowest first-layer frequency `ω_min`; must be positive.
        omega_max: Highest first-layer frequency `ω_max`; must be at least
            `ω_min`.
        num_scales: Number of bands `K`; must be at least 1.

    Returns:
        A tuple of `K` Python floats, ascending.

    Raises:
        ValueError: If the frequencies are non-positive, out of order, or
            `num_scales < 1`.

    Examples:
        Five log-spaced bands from 1 to 100:

        >>> from geonnax.fields import log_spaced_omegas
        >>> [round(w, 3) for w in log_spaced_omegas(1.0, 100.0, 5)]
        [1.0, 3.162, 10.0, 31.623, 100.0]

        A single band sits at the lower edge:

        >>> log_spaced_omegas(30.0, 60.0, 1)
        (30.0,)

        A descending band is rejected:

        >>> log_spaced_omegas(60.0, 30.0, 3)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: omega_max must be >= omega_min, got 30.0 < 60.0.
    """
    if num_scales < 1:
        raise ValueError(f"num_scales must be >= 1, got {num_scales}.")
    if omega_min <= 0:
        raise ValueError(f"omega_min must be > 0, got {omega_min}.")
    if omega_max < omega_min:
        raise ValueError(
            f"omega_max must be >= omega_min, got {omega_max} < {omega_min}."
        )
    # one band has no spacing, so it sits at the lower edge
    if num_scales == 1:
        return (float(omega_min),)
    # ratio = ω_max / ω_min
    ratio = omega_max / omega_min
    # ω₀^(k) = ω_min · ratio^(k / (K−1)), for k = 0 … K−1 (zero-based)
    return tuple(
        float(omega_min * ratio ** (k / (num_scales - 1))) for k in range(num_scales)
    )


class MultiScaleSIREN(eqx.Module):
    """Parallel frequency-banded SIRENs summed at the readout.

    The topology (Pan et al., 2023, §3.2) is a sum of `K` SIRENs, each built at
    its own first-layer frequency:

        u(x) = ∑_{k=1}^{K} SIREN_k(x),
        ω₀^(k) = ω_min (ω_max / ω_min)^((k−1) / (K−1)).

    Each `SIREN_k` is a complete `SIREN` built at `first_omega = omega_0_values[k]`.
    The sub-networks share only the input `x` and the readout shape, with no
    weight sharing across bands. `hidden_omega` is shared by every band, because
    the first layer carries the frequency selectivity while the hidden layers
    carry the composition (Wang et al., 2021, §3.3). `depth` and
    `hidden_features` apply uniformly.

    The readout is a plain sum, not a learned mixture. Compose with an
    `equinox.nn.Linear` downstream if you want a learned per-band weighting.

    This differs from the multiplicative filter networks in `geonnax.fields`. An
    MFN is one deep network whose output is a product of filters, so a single
    path reaches exponentially many effective frequencies through depth. That
    suits signals that need many scales resolved at every coordinate. A
    `MultiScaleSIREN` is `K` parallel paths, each pinned to its own band, which
    suits signals that separate spectrally, such as PDE solutions with clean
    low and high frequency parts, multi-band audio, or spatiotemporal fields
    whose axes differ in frequency content.

    Args:
        sub_networks: The `K` per-band `SIREN` sub-networks.
        omega_0_values: First-layer frequency `ω₀^(k)` of each sub-network, in
            ascending order.
        in_features: Input dimension `d_in`.
        hidden_features: Hidden width `H` of every sub-network.
        out_features: Output dimension `d_out`.
        depth: Layer count `L` per sub-network, readout included.
        num_scales: Number of bands `K`.

    Examples:
        Five bands from one to sixty, each a depth-four SIREN:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.fields import MultiScaleSIREN
        >>> net = MultiScaleSIREN.init(
        ...     2, 32, 1, depth=4, num_scales=5, key=jr.PRNGKey(0)
        ... )
        >>> net(jnp.ones(2)).shape
        (1,)
        >>> [round(w, 2) for w in net.omega_0_values]
        [1.0, 2.78, 7.75, 21.56, 60.0]

        A single band reduces to one SIREN at the lower edge:

        >>> one = MultiScaleSIREN.init(
        ...     2, 16, 1, depth=3, num_scales=1, key=jr.PRNGKey(0)
        ... )
        >>> one.omega_0_values
        (1.0,)

        Composition with `vmap` over a batch of coordinates, with the same
        readout width `out_features` on every band:

        >>> import jax
        >>> multi = MultiScaleSIREN.init(
        ...     2, 16, 3, depth=3, num_scales=4, key=jr.PRNGKey(0)
        ... )
        >>> jax.vmap(multi)(jnp.ones((10, 2))).shape
        (10, 3)
    """

    sub_networks: tuple[SIREN, ...]
    omega_0_values: tuple[float, ...] = eqx.field(static=True)
    in_features: int = eqx.field(static=True)
    hidden_features: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    num_scales: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        depth: int,
        num_scales: int,
        key: PRNGKeyArray,
        omega_min: float = 1.0,
        omega_max: float = 60.0,
        omega_0_values: tuple[float, ...] | None = None,
        hidden_omega: float = 30.0,
        c: float = 6.0,
    ) -> MultiScaleSIREN:
        """Build `K` SIRENs at log-spaced, or explicit, frequencies.

        Args:
            in_features: Input dimension `d_in`.
            hidden_features: Hidden width `H`, shared by every band.
            out_features: Output dimension `d_out`.
            depth: Layers per sub-network including the readout, `L ≥ 2`.
            num_scales: Number of bands `K ≥ 1`.
            key: PRNG key, split once per sub-network.
            omega_min: Lowest first-layer frequency `ω_min`; ignored when
                `omega_0_values` is given.
            omega_max: Highest first-layer frequency `ω_max`; ignored when
                `omega_0_values` is given.
            omega_0_values: Explicit first-layer frequencies `ω₀^(k)`, one per
                band. The tuple must have length `K` and overrides the
                log-spaced default.
            hidden_omega: Hidden-layer frequency `ω`, shared across all bands.
            c: Constant `c` from Sitzmann et al. (2020), Theorem 1.

        Returns:
            The initialised `MultiScaleSIREN`.

        Raises:
            ValueError: If `num_scales < 1`, or `omega_0_values` is given with a
                length other than `num_scales`.

        Examples:
            Three explicit bands, one sub-network per frequency:

            >>> import jax.random as jr
            >>> from geonnax.fields import MultiScaleSIREN
            >>> net = MultiScaleSIREN.init(
            ...     1, 16, 1, depth=3, num_scales=3,
            ...     omega_0_values=(2.0, 10.0, 50.0), key=jr.PRNGKey(0),
            ... )
            >>> [sub.first_omega for sub in net.sub_networks]
            [2.0, 10.0, 50.0]

            A list of frequencies that does not match `num_scales` is rejected:

            >>> MultiScaleSIREN.init(  # doctest: +IGNORE_EXCEPTION_DETAIL
            ...     1, 16, 1, depth=3, num_scales=2,
            ...     omega_0_values=(2.0, 10.0, 50.0), key=jr.PRNGKey(0),
            ... )
            Traceback (most recent call last):
            ValueError: omega_0_values must have length num_scales=2, got 3.
        """
        if num_scales < 1:
            raise ValueError(f"num_scales must be >= 1, got {num_scales}.")
        if omega_0_values is None:
            omegas = log_spaced_omegas(omega_min, omega_max, num_scales)
        else:
            if len(omega_0_values) != num_scales:
                raise ValueError(
                    f"omega_0_values must have length num_scales={num_scales}, "
                    f"got {len(omega_0_values)}."
                )
            omegas = tuple(float(w) for w in omega_0_values)
        keys = jax.random.split(key, num_scales)
        # SIREN.init validates depth, the feature sizes, and every omega
        sub_networks = tuple(
            SIREN.init(
                in_features,
                hidden_features,
                out_features,
                depth=depth,
                key=k,
                first_omega=omega,
                hidden_omega=hidden_omega,
                c=c,
            )
            for omega, k in zip(omegas, keys, strict=True)
        )
        return cls(
            sub_networks=sub_networks,
            omega_0_values=omegas,
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            depth=depth,
            num_scales=num_scales,
        )

    def __call__(self, x: Float[Array, " D_in"]) -> Float[Array, " D_out"]:
        """Sum the per-band readouts, `u(x) = ∑_k SIREN_k(x)`.

        Args:
            x: Input vector `x ∈ ℝ^(d_in)`.

        Returns:
            The output vector `u(x) ∈ ℝ^(d_out)`.

        Examples:
            A single example and a batch, the batch by `jax.vmap`:

            >>> import jax, jax.numpy as jnp, jax.random as jr
            >>> from geonnax.fields import MultiScaleSIREN
            >>> net = MultiScaleSIREN.init(
            ...     2, 16, 3, depth=3, num_scales=4, key=jr.PRNGKey(0)
            ... )
            >>> net(jnp.ones(2)).shape
            (3,)
            >>> jax.vmap(net)(jnp.ones((10, 2))).shape
            (10, 3)
        """
        # u = ∑_k SIREN_k(x): each band is independent, the readout is unweighted
        out = self.sub_networks[0](x)
        for sub in self.sub_networks[1:]:
            out = out + sub(x)
        return out


__all__ = ["MultiScaleSIREN", "log_spaced_omegas"]
