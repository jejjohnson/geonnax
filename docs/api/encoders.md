# Encoders & Geometry

Feature maps that turn raw coordinates — degrees, lon/lat, points on the sphere — into
representations a downstream network can use, plus the geometric helpers behind them.

## Coordinate encoders

`equinox.Module` encoders: degree↔radian conversion, lon/lat rescaling, cartesian
projection, cyclic (sin/cos) features, and spherical-harmonic embeddings.

`GeoContextEncoder` composes these into a single **context vector** — longitude,
latitude, day of year, and arbitrary physical covariates (wind, retrieval
uncertainty, viewing geometry) concatenated into one array. That vector is what you
pass as the `condition` of a conditional normalizing flow, an anomaly scorer, or any
of the [conditioning layers](conditioning.md).

Feature layout is fixed: `[lon/lat block, time block, extra block]`, with covariates
in sorted key order. Inputs are in degrees, one observation per call — use
`jax.vmap` to encode a batch.

```python
import jax
import jax.numpy as jnp
from geonnax import GeoContextEncoder

encoder = GeoContextEncoder(latlon_encoding="spherical", time_encoding="cyclic")

context = jax.vmap(
    lambda lat, lon, doy, extra: encoder(
        lat=lat, lon=lon, day_of_year=doy, extra=extra
    )
)(lat, lon, day_of_year, {"wind_u": wind_u, "sigma": sigma})

context.shape[-1] == encoder.output_dim(extra_dim=2)
```

`GaussianFourierEncoder` is the one keyed encoder: a Gaussian random Fourier-feature
positional encoding $\gamma(x) = [\cos 2\pi Bx,\ \sin 2\pi Bx]$ with
$B \sim \mathcal{N}(0, \sigma^2)$ drawn once and frozen (Tancik et al., 2020). Put it
in front of a plain MLP to fit fine-scale structure; $\sigma$ sets the bandwidth, so
rescale inputs to unit range first and tune $\sigma$ on held-out points.

::: geonnax.encoders.Deg2Rad

::: geonnax.encoders.LonLatScale

::: geonnax.encoders.Cartesian3DEncoder

::: geonnax.encoders.CyclicEncoder

::: geonnax.encoders.SphericalHarmonicEncoder

::: geonnax.encoders.GeoContextEncoder

::: geonnax.encoders.GaussianFourierEncoder

## Slepian encoders

Slepian functions are optimally concentrated on a spherical cap — a localised
alternative to global spherical harmonics.

::: geonnax.encoders.HybridSphericalSlepianEncoder

::: geonnax.encoders.SlepianEncoder

## Geometry helpers

Pure functions for lon/lat math: degree conversion, rescaling, lon/lat → cartesian,
cyclic encoding, and spherical-harmonic evaluation; plus coordinate frames —
WGS84 ↔ ECEF (`lonlat_to_ecef` / `ecef_to_lonlat`), the local east/north/up
basis (`enu_basis`), east/north ↔ 3-D tangent vectors
(`tangent_to_cartesian` / `cartesian_to_tangent`), tangent-plane projections
(`local_tangent_plane`) and the rotation taking a centre to the pole
(`rotation_to_pole`).

::: geonnax.encoders.cyclic_encode

::: geonnax.encoders.lonlat_scale

::: geonnax.encoders.spherical_harmonic_encode

## Preprocessing

`interaction_features` multiplies selected pairs of input columns, and `standardize` / `unstandardize` apply an affine map with a precomputed mean and standard deviation.

::: geonnax.encoders.interaction_features

::: geonnax.encoders.standardize

::: geonnax.encoders.unstandardize

## The bases live in functax

The names did not change, only their module:

- `functax.basis.fourier`: the box eigenpairs `fourier_basis`, `fourier_basis_1d`, `fourier_eigenvalues` and `fourier_eigenvalues_1d`, with Dirichlet, Neumann or periodic boundaries.
- `functax.basis.vector`: the divergence-free and curl-free box bases `divfree_basis` and `curlfree_basis`.
- `functax.basis.sphere`: `real_spherical_harmonics`, `harmonic_degrees`, `vector_spherical_harmonics`, the needlets (`needlet_basis`, `needlet_window`) and `shell_basis`.
- `functax.basis.slepian`: the cap, polar-gap and region Slepian bases, `SlepianBasis`, `SlepianCapBasis`, `shannon_number` and `spherical_polygon_mask`.
- `functax.basis.local`: `rbf_basis`, `spherical_rbf_basis`, the Wendland kernels, the Gabor frames and the DWT matrices `wavelet_basis_1d` and `wavelet_basis_2d`.
- `functax.basis.eigen`: `eof_basis`, `graph_laplacian_eigpairs` and `cotangent_laplacian_eigpairs`.
- `functax.basis.polynomial`: `legendre_polynomials`, `associated_legendre` and `associated_legendre_indices`.
- `functax.basis.features`: `fourier_features`, `seasonal_features`, `seasonal_frequencies`, `gaussian_window_features`, and the random Fourier feature maps `rff_forward` and `rff_cosine_forward`.
- `functax.geometry`: the sphere grids (`fibonacci_sphere`, `gauss_legendre_grid`, `latlon_grid`, `healpix_grid`), `icosphere` and `mesh_vertex_areas`.
- `functax.quad`: `gauss_legendre`, which returns a `Rule` that unpacks to `(nodes, weights)`.

functax takes an explicit `unit=` with no default where geonnax's old copies had one, so a caller who relied on a default gets an error instead of wrong numbers.
