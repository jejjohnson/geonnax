# Changelog

## [0.2.1](https://github.com/jejjohnson/geonnax/compare/v0.2.0...v0.2.1) (2027-01-01)


### Bug Fixes

* **layers:** keep fixed tables out of weight decay, finite attention gradients ([#232](https://github.com/jejjohnson/geonnax/issues/232)) ([1a69dc4](https://github.com/jejjohnson/geonnax/commit/1a69dc43b9cccd1e4530cc7d8b56078546400e99))
* **layers:** scale standardised conv weights by their fan-in ([#235](https://github.com/jejjohnson/geonnax/issues/235)) ([558ab6e](https://github.com/jejjohnson/geonnax/commit/558ab6eb9bbc59b4ba399d1383840cdd7ad8c482))

## [0.2.0](https://github.com/jejjohnson/geonnax/compare/v0.1.0...v0.2.0) (2026-12-02)


### ⚠ BREAKING CHANGES

* **deps:** a ConditionedINR built with AffineModulation or ConcatConditioner now starts as its inner network for every context, and the one_plus_tanh scale is 2 sigmoid r in place of 1 + tanh r, so trained checkpoints and seeded results change. init=default on ConcatConditioner or a non-zero readout_scale on AffineModulation restores a context-dependent start.
* **conditioning:** the conditioners leave geonnax; there is no alias.
    - geonnax.AbstractConditioner, geonnax.conditioning.AbstractConditioner -> gauss_flows_maps.conditioning.AbstractConditioner
    - geonnax.ConcatConditioner, geonnax.conditioning.ConcatConditioner -> gauss_flows_maps.conditioning.ConcatConditioner
    - geonnax.AffineModulation, geonnax.conditioning.AffineModulation -> gauss_flows_maps.conditioning.AffineModulation
    - geonnax.FiLM, geonnax.conditioning.FiLM -> gauss_flows_maps.conditioning.AffineModulation (the FiLM alias is gone)
    - geonnax.HyperLinear, geonnax.conditioning.HyperLinear -> gauss_flows_maps.conditioning.HyperLinear
    - geonnax._src.conditioning._conditioners (_GAMMA_ACTIVATIONS, GammaActivation, ConditionedMode) -> gauss_flows_maps.conditioning (_GAMMA_ACTIVATIONS, GammaActivation); ConditionedMode moves to geonnax._src.conditioning._inr
    - ConditionedINR.__call__(x, z) -> ConditionedINR.__call__(x, c, /)
    - HyperSIREN(init_scale=0.1) default -> init_scale=1.0, with a different generator initialisation
    pyrox-nn imports AffineModulation, ConcatConditioner, HyperLinear, _GAMMA_ACTIVATIONS and GammaActivation from geonnax and follows in jejjohnson/pyrox#594.

### Features

* **layers:** add FFTConv, a full-kernel convolution through the FFT ([#208](https://github.com/jejjohnson/geonnax/issues/208)) ([dffd3fb](https://github.com/jejjohnson/geonnax/commit/dffd3fb2e34df9de930b0cd19917b52bffada02d)), closes [#204](https://github.com/jejjohnson/geonnax/issues/204)
* **layers:** add LocalConv, a locally connected convolution ([#207](https://github.com/jejjohnson/geonnax/issues/207)) ([91efd7c](https://github.com/jejjohnson/geonnax/commit/91efd7c1a411096ee08af4f8326ec4eec1fbff6d)), closes [#203](https://github.com/jejjohnson/geonnax/issues/203)


### Code Refactoring

* **conditioning:** conditioners come from gauss-flows-maps ([#210](https://github.com/jejjohnson/geonnax/issues/210)) ([455c7f6](https://github.com/jejjohnson/geonnax/commit/455c7f66145545215a17abcfbffbeb5d5412c044))


### Build System

* **deps:** geonnax moves onto gauss-flows-maps 0.3.0 ([#215](https://github.com/jejjohnson/geonnax/issues/215)) ([996d942](https://github.com/jejjohnson/geonnax/commit/996d942bca297a58fce4d25ea9942598a960e58d))

## [0.1.0](https://github.com/jejjohnson/geonnax/compare/v0.0.11...v0.1.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* geonnax.fno, sfno, wno, cno, lno, manifold_no, mswt, geofno, unet, ensemble, heteroscedastic, mixture, sngp, vssgp, ncp and crf no longer exist; import from geonnax.operators, geonnax.backbones or geonnax.uncertainty, or from the top level.
* geonnax.siren, multi_scale_siren, mfn, neural_field, separable, geo, basis, randfeat and slepian no longer exist; import from geonnax.fields or geonnax.encoders, or from the top level.
* geonnax.spectral_norm and the private geonnax.layers._* modules no longer exist; import SpectralNormalization from geonnax or geonnax.layers.
* the names that moved to functax no longer resolve from geonnax; import them from functax.

### Features

* **layers:** add ConvLSTMCell, ConvGRUCell and scan_cell ([#206](https://github.com/jejjohnson/geonnax/issues/206)) ([a96326e](https://github.com/jejjohnson/geonnax/commit/a96326ef5dee380c12df0badbaa8fe89b9e64120)), closes [#202](https://github.com/jejjohnson/geonnax/issues/202)


### Code Refactoring

* a private _src package with shared checks and initialisers, and the layers under it ([#184](https://github.com/jejjohnson/geonnax/issues/184)) ([0b7dc7b](https://github.com/jejjohnson/geonnax/commit/0b7dc7bcde7d7c082768372845cb7ec85cccdb76)), closes [#178](https://github.com/jejjohnson/geonnax/issues/178)
* fields, encoders and conditioning as public modules over _src ([#185](https://github.com/jejjohnson/geonnax/issues/185)) ([4a5f5ef](https://github.com/jejjohnson/geonnax/commit/4a5f5ef1b51121c03d4389d786bc21d4984ddbc5))
* operators, backbones and uncertainty as public modules over _src ([#186](https://github.com/jejjohnson/geonnax/issues/186)) ([6905981](https://github.com/jejjohnson/geonnax/commit/6905981f037f24af2f47d8d404aff758999c954a)), closes [#180](https://github.com/jejjohnson/geonnax/issues/180)


### Miscellaneous

* remove the forwarding paths to functax and the copied Earth constants ([#182](https://github.com/jejjohnson/geonnax/issues/182)) ([13c19fe](https://github.com/jejjohnson/geonnax/commit/13c19fe59c1786d5ac591111278279ac60ad37eb)), closes [#177](https://github.com/jejjohnson/geonnax/issues/177)

## [0.0.11](https://github.com/jejjohnson/geonnax/compare/v0.0.10...v0.0.11) (2026-10-23)


### Features

* **basis:** add healpix_grid, HEALPix pixel centres with equal-area weights ([#147](https://github.com/jejjohnson/geonnax/issues/147)) ([f9d109e](https://github.com/jejjohnson/geonnax/commit/f9d109e1770292098bd1f5f2b27869fa6146f91d))
* **heteroscedastic:** add GaussianRegressionHead, a mean plus log-scale regression core ([#150](https://github.com/jejjohnson/geonnax/issues/150)) ([ce7add2](https://github.com/jejjohnson/geonnax/commit/ce7add26a7f63aa78d6d103699b587a6a7faa0fe))
* **separable:** add SeparableINR, a rank-r separable neural field with on_grid ([#148](https://github.com/jejjohnson/geonnax/issues/148)) ([34bb898](https://github.com/jejjohnson/geonnax/commit/34bb898b8bf7f0ba6de7f001acee8288f1eb3038))


### Bug Fixes

* **basis:** fourier_features and seasonal_features follow the input dtype ([#146](https://github.com/jejjohnson/geonnax/issues/146)) ([7da0eeb](https://github.com/jejjohnson/geonnax/commit/7da0eeb3c4bf17e23b5f21ecdf2dfb8fdc4a22d9)), closes [#145](https://github.com/jejjohnson/geonnax/issues/145)

## [0.0.10](https://github.com/jejjohnson/geonnax/compare/v0.0.9...v0.0.10) (2026-10-23)


### Features

* **diffops:** coordinate derivatives of continuous fields, flat and on the sphere ([#142](https://github.com/jejjohnson/geonnax/issues/142)) ([f96dcee](https://github.com/jejjohnson/geonnax/commit/f96dceeb7a2792926f66f830571be8fa64cbe1c3))
* **encoders:** add GaussianFourierEncoder (Tancik Gaussian Fourier features) ([#144](https://github.com/jejjohnson/geonnax/issues/144)) ([d59e4a8](https://github.com/jejjohnson/geonnax/commit/d59e4a8768d83a5ea6e901ac5ec14a80222c6d66))
* **neural_field:** add NeuralFieldMLP, the BayesNF network as a deterministic core ([#143](https://github.com/jejjohnson/geonnax/issues/143)) ([64efc90](https://github.com/jejjohnson/geonnax/commit/64efc90c1f253c32900c7e77bf315a5c9bdc36ce))


### Bug Fixes

* **basis:** float32-safe associated_legendre via an exponent carry ([#126](https://github.com/jejjohnson/geonnax/issues/126)) ([21064aa](https://github.com/jejjohnson/geonnax/commit/21064aae416c783b8f67c281c19559a10f40a95a))
* **basis:** float32-safe real_spherical_harmonics beyond l_max ≈ 180 ([#127](https://github.com/jejjohnson/geonnax/issues/127)) ([711702c](https://github.com/jejjohnson/geonnax/commit/711702c2cc3848d0940c6733f1b506777be02149))
* **layers:** build SphericalHarmonicTransform tables in float64 ([#125](https://github.com/jejjohnson/geonnax/issues/125)) ([ed1960a](https://github.com/jejjohnson/geonnax/commit/ed1960a1cc4b867bc0946843709c468afb3cecdb))

## [0.0.9](https://github.com/jejjohnson/geonnax/compare/v0.0.8...v0.0.9) (2026-10-12)


### Features

* **basis:** add cotangent_laplacian_eigpairs and mesh_vertex_areas ([#96](https://github.com/jejjohnson/geonnax/issues/96)) ([09f40b9](https://github.com/jejjohnson/geonnax/commit/09f40b97ac8e3c04712d5864246ba87618aa0057))
* **cno:** add CNO, a convolutional neural operator ([#115](https://github.com/jejjohnson/geonnax/issues/115)) ([24c5404](https://github.com/jejjohnson/geonnax/commit/24c5404641244db8f008d3d7a70a5db6e05b16b3)), closes [#33](https://github.com/jejjohnson/geonnax/issues/33)
* **geofno:** add GeoFNO, a fourier neural operator on point clouds ([#106](https://github.com/jejjohnson/geonnax/issues/106)) ([03eca2b](https://github.com/jejjohnson/geonnax/commit/03eca2ba3c468f9c30eeebb488b183f62fd7a68d))
* **geofno:** add LearnedDeformation, a learned chart onto the latent torus ([#100](https://github.com/jejjohnson/geonnax/issues/100)) ([25733e5](https://github.com/jejjohnson/geonnax/commit/25733e594945c1415d9ae64999430d553c07608e))
* **layers:** add band-limited resampling and an anti-aliased activation ([#111](https://github.com/jejjohnson/geonnax/issues/111)) ([e12bf0b](https://github.com/jejjohnson/geonnax/commit/e12bf0b76dc8dbba9e6cbd598ab22387f50e4abf)), closes [#32](https://github.com/jejjohnson/geonnax/issues/32)
* **layers:** add BasisTransform and BasisSpectralConv ([#99](https://github.com/jejjohnson/geonnax/issues/99)) ([26d77b1](https://github.com/jejjohnson/geonnax/commit/26d77b15bacf1c02f7df5b1cefa090393f7387d1)), closes [#87](https://github.com/jejjohnson/geonnax/issues/87)
* **layers:** add nonuniform_rfft and nonuniform_irfft ([#97](https://github.com/jejjohnson/geonnax/issues/97)) ([e99be3c](https://github.com/jejjohnson/geonnax/commit/e99be3c6de231efa21fccf91724838916bb22904))
* **layers:** add SpectralConv.from_points and to_points ([#101](https://github.com/jejjohnson/geonnax/issues/101)) ([e7cc3cb](https://github.com/jejjohnson/geonnax/commit/e7cc3cb198bf1b29264668238cdbb7c0d997069b))
* **lno:** add LNO, a local neural operator time-marching harness ([#117](https://github.com/jejjohnson/geonnax/issues/117)) ([54fdda7](https://github.com/jejjohnson/geonnax/commit/54fdda78e530e0817227d121bd57bf5fd42dc2cf)), closes [#34](https://github.com/jejjohnson/geonnax/issues/34)
* **manifold_no:** add ManifoldNO, a neural operator in a domain's own basis ([#102](https://github.com/jejjohnson/geonnax/issues/102)) ([7724884](https://github.com/jejjohnson/geonnax/commit/77248847042a0931824b8edfe7ef6ba41079d630))


### Bug Fixes

* **layers:** use the plain region-weighted analysis in BasisTransform.from_slepian ([#109](https://github.com/jejjohnson/geonnax/issues/109)) ([560151a](https://github.com/jejjohnson/geonnax/commit/560151a2f3c8bf688567ecde251f6647cdfa4942))


### Performance Improvements

* **basis:** compile real_spherical_harmonics with an o(l) recurrence ([#113](https://github.com/jejjohnson/geonnax/issues/113)) ([84cb04c](https://github.com/jejjohnson/geonnax/commit/84cb04c71fd94334a203526fff3cec4455d678ac)), closes [#73](https://github.com/jejjohnson/geonnax/issues/73)

## [0.0.8](https://github.com/jejjohnson/geonnax/compare/v0.0.7...v0.0.8) (2026-10-10)


### Features

* **basis:** add icosphere triangle mesh (GN3) ([#58](https://github.com/jejjohnson/geonnax/issues/58)) ([3f382a4](https://github.com/jejjohnson/geonnax/commit/3f382a4e57afe6a090922960c7d379c92eae8eb4))
* **basis:** add Legendre and Gauss–Legendre primitives (GN1) ([#56](https://github.com/jejjohnson/geonnax/issues/56)) ([5225bbf](https://github.com/jejjohnson/geonnax/commit/5225bbf6f413879aa6c3ab6d171fbc54da3e7fd4))
* **basis:** add Neumann/periodic box bases and curlfree_basis (GN8) ([#64](https://github.com/jejjohnson/geonnax/issues/64)) ([4687645](https://github.com/jejjohnson/geonnax/commit/4687645930b863e920f732d9837cfc1765721b9b))
* **basis:** add Slepian bases for general regions and polar gaps (GN6) ([#62](https://github.com/jejjohnson/geonnax/issues/62)) ([32cc758](https://github.com/jejjohnson/geonnax/commit/32cc758fa990a22c6a95524cc999cdcd5f86c020))
* **basis:** add sphere point sets and quadrature grids (GN2) ([#57](https://github.com/jejjohnson/geonnax/issues/57)) ([348f590](https://github.com/jejjohnson/geonnax/commit/348f590c860c5aed76e3653d7dbf2b55885f6670))
* **basis:** add spherical needlets (GN7) ([#63](https://github.com/jejjohnson/geonnax/issues/63)) ([9e055c6](https://github.com/jejjohnson/geonnax/commit/9e055c6c481c78714da45516ea2ce90ef85f49c2))
* **basis:** add spherical-shell basis (GN9) ([#65](https://github.com/jejjohnson/geonnax/issues/65)) ([2b420c9](https://github.com/jejjohnson/geonnax/commit/2b420c95d53ae14c5f1e02f74b37d5c3023eaa66))
* **basis:** add vector spherical harmonics (GN5) ([#61](https://github.com/jejjohnson/geonnax/issues/61)) ([871face](https://github.com/jejjohnson/geonnax/commit/871facedfcfe5be63cc7c39a587f617d56d9ff81))
* **geo:** add coordinate frames — WGS84/ECEF, ENU, tangent vectors, tangent plane, rotation to pole (GN4) ([#60](https://github.com/jejjohnson/geonnax/issues/60)) ([2084677](https://github.com/jejjohnson/geonnax/commit/20846771693e6e8356ecad751c8b702b1ba7769f))

## [0.0.7](https://github.com/jejjohnson/geonnax/compare/v0.0.6...v0.0.7) (2026-08-21)


### Features

* deterministic NN building blocks for the pyrox stack ([#30](https://github.com/jejjohnson/geonnax/issues/30)) ([#40](https://github.com/jejjohnson/geonnax/issues/40)) ([de87394](https://github.com/jejjohnson/geonnax/commit/de87394a2fa60d4462818b470ac8d900ed359d15))

## [0.0.6](https://github.com/jejjohnson/geonnax/compare/v0.0.5...v0.0.6) (2026-08-20)


### Features

* **encoders:** add GeoContextEncoder for lat/lon/time/covariate context vectors ([#38](https://github.com/jejjohnson/geonnax/issues/38)) ([359be95](https://github.com/jejjohnson/geonnax/commit/359be957332b9841efa4e1335c7aff2727903e26))

## [0.0.5](https://github.com/jejjohnson/geonnax/compare/v0.0.4...v0.0.5) (2026-06-08)


### Features

* **basis:** public basis surface + EOF, divergence-free, geodesic-RBF & wavelet bases ([#25](https://github.com/jejjohnson/geonnax/issues/25)) ([9f160d3](https://github.com/jejjohnson/geonnax/commit/9f160d37e455530291e964421271d8079372fd5b))

## [0.0.4](https://github.com/jejjohnson/geonnax/compare/v0.0.3...v0.0.4) (2026-06-07)


### Features

* **basis:** localized RBF, overcomplete Gabor frame, and Gaussian time window ([#22](https://github.com/jejjohnson/geonnax/issues/22)) ([e3a0d57](https://github.com/jejjohnson/geonnax/commit/e3a0d57bf3a3116065970e8908d220259b2aa9c0))
* **mswt:** add wavelet-domain attention and the Multi-Scale Wavelet Transformer ([#21](https://github.com/jejjohnson/geonnax/issues/21)) ([1431af2](https://github.com/jejjohnson/geonnax/commit/1431af29ae700cf03ca67f13a9979a3209f59c4b))
* **spherical-wavelets:** scale-discretised wavelet transform on the sphere ([#16](https://github.com/jejjohnson/geonnax/issues/16)) ([da7616f](https://github.com/jejjohnson/geonnax/commit/da7616f2f79dc6967138e1f527fdee5bffac46d5))
* **unet:** thread optional dropout through U-Net blocks for MC-dropout ([#20](https://github.com/jejjohnson/geonnax/issues/20)) ([3675051](https://github.com/jejjohnson/geonnax/commit/3675051f6d34c02712978890e395e5a4a843856c))
* **wno:** discrete wavelet transform layers and Wavelet Neural Operator ([#15](https://github.com/jejjohnson/geonnax/issues/15)) ([0fca52e](https://github.com/jejjohnson/geonnax/commit/0fca52e0bb961c73ffa0a47a5b8efe2d291827f1))

## [0.0.3](https://github.com/jejjohnson/geonnax/compare/v0.0.2...v0.0.3) (2026-06-01)


### Features

* **fno:** add Fourier and Spherical Neural Operators ([#9](https://github.com/jejjohnson/geonnax/issues/9)) ([39f92bf](https://github.com/jejjohnson/geonnax/commit/39f92bf60969d7ec8114612bcdd32b80dcea188a))
* **unet:** add dimension-flexible U-Net and reusable conv layers ([#7](https://github.com/jejjohnson/geonnax/issues/7)) ([b3eeffb](https://github.com/jejjohnson/geonnax/commit/b3eeffbe27bf564b54f9b94dbe1630e30d85b151))

## [0.0.2](https://github.com/jejjohnson/geonnax/compare/v0.0.1...v0.0.2) (2026-06-01)


### Features

* full pure-Equinox neural-network zoo (geonnax v0.0.1) ([#4](https://github.com/jejjohnson/geonnax/issues/4)) ([696c122](https://github.com/jejjohnson/geonnax/commit/696c122e7045d7689895f319e024061e06f10046))

## 0.0.1 (2026-06-01)


### Features

* full pure-Equinox neural-network zoo (geonnax v0.0.1) ([#4](https://github.com/jejjohnson/geonnax/issues/4)) ([696c122](https://github.com/jejjohnson/geonnax/commit/696c122e7045d7689895f319e024061e06f10046))
