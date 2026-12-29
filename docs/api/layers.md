# Building Blocks

`geonnax.layers` collects the reusable convolutional and attention primitives that back
the [U-Net](backbones.md) and the [operators](operators.md). They are deliberately
standalone — compose them into your own models. Each acts on a single `(C, *spatial)`
example; `jax.vmap` over a batch.

## Convolutions & resampling

::: geonnax.layers.StandardizedConv

::: geonnax.layers.Downsample

::: geonnax.layers.Upsample

`LocalConv` is a locally connected layer: each output location owns its kernel, for fields whose statistics change with position on a fixed grid. Its weights grow with the grid, so it suits coarse grids or narrow channels.

::: geonnax.layers.LocalConv

`FFTConv` computes the same "same" convolution as `equinox.nn.Conv` through the FFT, with each axis zero-padded or periodic. Its cost hardly depends on the kernel size, so it pays off for wide kernels.

::: geonnax.layers.FFTConv

## Band-limited resampling & anti-aliased activation

`Downsample` / `Upsample` rearrange pixels into channels; these change the
sampling rate of the *same* periodic function instead. `band_limited_resize`
truncates or zero-pads the Fourier coefficients (an ideal low-pass), and
`AntiAliasedActivation` evaluates a pointwise nonlinearity on a finer grid and
low-passes it back (up → σ → down), the band-limit-preserving pieces of the
Convolutional Neural Operator (Raonić et al., NeurIPS 2023). They reduce
aliasing rather than eliminate it.

::: geonnax.layers.band_limited_resize

::: geonnax.layers.AntiAliasedActivation

## Residual & ConvNeXt blocks

::: geonnax.layers.Block

::: geonnax.layers.ResnetBlock

::: geonnax.layers.ConvNeXtBlock

::: geonnax.layers.SqueezeExcitation

## Recurrent cells

Convolutional LSTM and GRU cells evolve a hidden field `(C_h, *spatial)` with "same"-padded convolutions in place of the dense products, so the update is local and translation-equivariant. With a `1×1` kernel each grid point is an independent dense cell. `scan_cell` runs a cell over a leading time axis with `jax.lax.scan`.

::: geonnax.layers.ConvLSTMCell

::: geonnax.layers.ConvLSTMState

::: geonnax.layers.ConvGRUCell

::: geonnax.layers.scan_cell

## Normalisation

::: geonnax.layers.GlobalResponseNorm

## Arrays an optimiser must leave alone

Transform tables, random frequencies and power-iteration states are arrays of the model but not parameters. Their gradient is zero, yet weight decay shrinks them. `trainable_filter` marks what to train.

::: geonnax.layers.trainable_filter

## Attention

::: geonnax.layers.Attention

::: geonnax.layers.LinearAttention

## Non-uniform Fourier transforms

Weighted Fourier transforms between values at arbitrary points of the latent
torus $[0, 1)^d$ and the truncated rfft spectrum that
[`SpectralConv`](operators.md#geonnax.layers.SpectralConv) mixes (the
geometry-facing halves of Geo-FNO, with quadrature weights added). On a
uniform grid with weights $1/S$ they reproduce `rfftn / S` and `irfftn`.

The transforms are `functax.transform.nonuniform_rfft` and `functax.transform.nonuniform_irfft`; they moved there from `geonnax.layers` (jejjohnson/geonnax#153).

## Spectral convolution in a precomputed basis

The FNO / SFNO pattern for any basis $\Phi$ sampled at $N$ points with
quadrature weights $w$ — region Slepians, EOFs, graph- or mesh-Laplacian
eigenvectors. `BasisTransform` holds the frozen analysis
$\Phi^\top \operatorname{diag}(w)$ and synthesis $\Phi_{\text{out}}$ tables;
`BasisSpectralConv` mixes channels with one matrix per mode. Each acts on a
single `(C, N)` example of point values.

::: geonnax.layers.BasisTransform

::: geonnax.layers.BasisSpectralConv
