---
title: Functions in, functions out
subtitle: "Neural fields and neural operators, with geonnax: 50 notebooks in nine parts"
short_title: Functions in, functions out
description: "The contents of the geonnax tutorial series on neural fields and neural operators: 50 notebooks in 16 chapters and nine parts, from a network fitted to cloudy pixels to an eddy emulator that runs for a season, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

A satellite sees the sea surface in pixels, an altimeter in tracks and a model in grid cells, but the ocean has a temperature everywhere. This series is about two ways a network can work with that. A neural field is a network that is the field: you give it a place and a time and it gives you the value there, so it fills gaps, takes derivatives and needs no grid. A neural operator is a network that maps one field to another, such as today's vorticity to tomorrow's, and is meant to keep working when the grid changes. The series builds both from small parts (encoders, sine networks, conditioning, spectral convolutions), puts them on the sphere and round coastlines, steps them forward in time, and ends by testing them against the methods people use today. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 21 notebooks with a ★ are the core path, which goes from a network fitted to cloudy pixels to a map of sea level from altimeter tracks, and can be read alone and in order. If you only want neural operators, read [chapter 1](#nf-ch1) for the vocabulary, then start at [Part VI](#nf-part-6). If you only want neural fields, Parts I to V stand on their own.

**Where this series starts.** It assumes you can train a network in JAX and Equinox. Interpolation, bases, transforms and the derivatives of a field you can call are in the functax series [Between the samples](https://jejjohnson.github.io/functax/tutorials/), which this series uses as its baseline. Random features and the kernel a wide network starts from are in the [kernel tutorials](https://jejjohnson.github.io/kernellib/tutorials/) ([chapter 9](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch9)). Error bars on fields and operators are in [Know when you're guessing](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/), and this series does not repeat them.

**Who does what.** geonnax holds the encoders, the field networks, the conditioning wrappers, the operators, the U-Nets, the layers they are built from and the deterministic uncertainty heads. [functax](https://jejjohnson.github.io/functax/) holds the bases, the spherical transforms and the derivatives of a field (`functax.diffops`). pipekit-train runs the training loops, optax supplies the optimisers, and [sesmax](https://jejjohnson.github.io/sesmax/) simulates the ocean that the operators learn. Each chapter has an *Under the hood* paragraph that names what it uses.

**What the letters mean.** [One table](#nf-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Status.** *New* means the notebook has not been written. *Rework* means that a page in these docs already does part of it, and moves into the series. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#nf-build-list) says what is missing. *Where it breaks* names one way the chapter's method fails, which its notebooks will show. The numbers in chapters 6 and 7 were measured on a small made-up version of the system, and those in chapter 13 come from the notebook it reworks.

(nf-levels-roles)=
## Levels and roles

The whole series is one sentence: **let a network stand for a field, or for the map from one field to the next, and choose its features so that it can hold the scales you care about and no finer.** Every chapter opens one word of that sentence, and every notebook opens one word of its chapter. So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.** Level 1 runs all of it on one problem, which is what the capstones of chapter 16 do. Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [1](#nf-ch1) to [4](#nf-ch4), [6](#nf-ch6), [9](#nf-ch9), [10](#nf-ch10), [12](#nf-ch12), [13](#nf-ch13) | a field of sea surface temperature, its encoding, an operator on the globe |
| adjective | what is it like, and what does that allow? | [5](#nf-ch5), [8](#nf-ch8), [11](#nf-ch11) | separable, conditioned on the day, local |
| verb | what is done? | [7](#nf-ch7), [14](#nf-ch14) | differentiate, step forward |
| noun phrase | what holds the answer? | [15](#nf-ch15) | an emulator that says when it is guessing |
| sentence | what does the whole thing do? | [16](#nf-ch16) | sea level from satellite tracks |

Most chapters are nouns, because this library is a set of networks and you mostly choose which one stands for the field. The adjectives say when to choose it: ocean currents that are divergence-free ([7.5](#nf-ch7)), a gyre that isn't periodic ([10.2](#nf-ch10)), a front that is local ([11.1](#nf-ch11)). Training is written in the notebooks or runs through pipekit-train, so there are few adverbs here.

**What you call is the main object you import, and its rung on the same ladder.** The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used. [8.1](#nf-ch8) is an adjective (one network, conditioned on the day), but what you call is `ConditionedINR`, a model that wraps another. A name with a dot belongs to the library in front of it.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as an encoder or a layer | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the notebook needs new code (⚒), is a comparison, or writes the idea by hand. Where a notebook uses several objects, the column gives the one that carries its idea.

(nf-contents)=
## Contents

The name in brackets is the [system](#nf-systems) the notebook runs on.

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                Functions in, functions out (50)        ★ = core path, ⚒ = needs new code, ✎ = reworks a page these docs already have
                              ├── I · A network you can call anywhere (8): can a network be the field itself?
L2    noun                    │   ├── 1  A field as a network
L3  ○ noun         model      │   │   ├── ★ 1.1  Feed it coordinates, get a temperature back: a plain network fitted to cloudy pixels, and the blur it leaves  [sea surface temperature]
L3  ○ adjective               │   │   ├── ★ 1.2  Why the fronts go soft: spectral bias, measured as the spectrum the fit misses  [sea surface temperature]
L3  ○ noun                    │   │   └──   1.3  Grid, basis or network? The same gap filled three ways, with memory and error  [sea surface temperature]
L2    noun                    │   └── 2  Encode the coordinates
L3  ○ noun         structure  │       ├── ★ 2.1  Sines of the coordinates: Gaussian Fourier features and the one knob that sets the finest scale  [sea surface temperature]
L3  ○ adjective    structure  │       ├── ★ 2.2  Too sharp is noise: choosing the bandwidth on held-out pixels  [sea surface temperature]
L3  ○ adjective    structure  │       ├──   2.3  Seasons and days come round: cyclic time encoders and standardised coordinates  [air temperature at stations]
L3  ○ noun         model      │       ├──   2.4  Features that talk to each other: interaction features and the BayesNF core  [air quality stations]
L3  ○ noun         structure  │       └──   2.5  Fourier features are random features: the kernel a network starts from  [sea surface temperature]
                              ├── II · Networks built for fields (8): which architecture draws a sharp front?
L2    noun                    │   ├── 3  Sine networks
L3  ○ noun         model      │   │   ├── ★ 3.1  SIREN: sine activations, the initialisation that keeps them alive, and what ω₀ does  [sea surface height]
L3  ○ noun         model      │   │   ├── ★ 3.2  Fine and coarse in one network: MultiScaleSIREN and log-spaced frequencies  [sea surface height]
L3  ○ adjective    model      │   │   └──   3.3  When SIREN fits the noise: frequency too high, data too sparse  [sea surface height]
L2    noun                    │   ├── 4  Multiply, don't stack
L3  ○ noun         model      │   │   ├──   4.1  Multiplicative filter networks: FourierNet and GaborNet, and why they are sums of sines  [sea surface height]
L3  ○ adjective    model      │   │   └──   4.2  Local wiggles: Gabor filters for a field with a sharp, small feature  [methane plume]
L2    adjective               │   └── 5  Space and time at scale
L3  ○ adjective    model      │       ├── ★ 5.1  One network per axis: SeparableINR and a year of daily maps at the cost of one  [sea surface temperature]
L3  ○ adverb       strategy   │       ├──   5.2  Minibatches of points: fitting millions of observations with pipekit-train  [along-track sea level]
L3  ○ noun                    │       └──   5.3  Read the field anywhere: decode a coarse map at any resolution with a local implicit decoder  ⚒  [sea surface temperature]
                              ├── III · Fields on a round planet (5): what changes on the sphere?
L2    noun                    │   └── 6  Encoders for the sphere
L3  ○ noun         structure  │       ├── ★ 6.1  Longitude wraps, the pole is a point: why raw lon/lat fails, and 3D Cartesian features  [surface air temperature]
L3  ◐ noun         structure  │       ├── ★ 6.2  Spherical-harmonic features: a band limit as a resolution  [global methane]
L3  ○ noun         structure  │       ├──   6.3  A region on the globe: Slepian and hybrid encoders for a basin  [Mediterranean sea level]
L3  ○ noun                    │       ├──   6.4  Equal-area pixels as features: a HEALPix feature grid  ⚒  [global methane]
L3  ○ noun         structure  │       └──   6.5  Context as input: elevation, land fraction and a GeoContextEncoder  [surface air temperature]
                              ├── IV · Slopes and physics (5): can the field obey the equations?
L2    verb                    │   └── 7  Differentiate the network
L3  ○ verb         primitive  │       ├── ★ 7.1  The slope of the sea is the current: geostrophic velocities from a fitted SIREN  [sea surface height]
L3  ○ verb         primitive  │       ├── ★ 7.2  Gradients on the sphere: surface gradient and Laplace–Beltrami of a global field  [global methane]
L3  ○ noun         model      │       ├──   7.3  Fit the slope, not the value: supervising a field through its derivatives  [wind and pressure]
L3  ○ noun                    │       ├── ★ 7.4  Physics as a penalty: an advection–diffusion residual at collocation points, and where it fails  [tracer in a river]
L3  ○ adjective    primitive  │       └──   7.5  Water that cannot pile up: divergence-free fields by construction  [ocean currents]
                              ├── V · Many fields, one network (5): what if every day is a new field?
L2    adjective               │   └── 8  Conditioning
L3  ○ adjective    model      │       ├── ★ 8.1  A code per day: FiLM conditioning with ConditionedINR  [sea surface temperature]
L3  ○ adverb       setup      │       ├──   8.2  A network that writes networks: HyperSIREN and GeneratedSiren  [sea surface temperature]
L3  ○ adverb                  │       ├──   8.3  No encoder at all: an auto-decoder with a latent table and shift modulation  ⚒  [sea surface temperature]
L3  ○ verb                    │       ├──   8.4  Learn to fit fast: a meta-learned starting point for each new field  [sea surface temperature]
L3  ○ adjective               │       └──   8.5  Filters under a code: FourierNet and GaborNet inside ConditionedINR  ⚒  [sea surface height]
                              ├── VI · Learn the map between fields (12): can a network learn the physics, not one solution?
L2    noun                    │   ├── 9  From a field to an operator
L3  ○ noun         model      │   │   ├── ★ 9.1  Vorticity now, vorticity tomorrow: what an operator learns, and a U-Net baseline  [ocean eddies]
L3  ○ adjective    model      │   │   └── ★ 9.2  Train at one resolution, run at another: what discretisation-invariant means, tested  [ocean eddies]
L2    noun                    │   ├── 10 Fourier neural operators
L3  ○ noun         model      │   │   ├── ★ 10.1 A convolution done in Fourier space: SpectralConv, kept modes, and the FNO  [ocean eddies]
L3  ○ adjective    structure  │   │   ├──   10.2 Walls are not periodic: domain padding for a closed basin  [wind-driven gyre]
L3  ○ adjective    model      │   │   ├──   10.3 Fewer weights, same skill: CP, Tucker and tensor-train factorised kernels  [ocean eddies]
L3  ○ noun         model      │   │   └──   10.4 Aliasing in the activation: CNO, anti-aliased activations and band-limited resizing  [ocean eddies]
L2    adjective               │   ├── 11 Local and multiscale operators
L3  ○ adjective    model      │   │   ├──   11.1 Fronts are local: wavelet neural operators and the multiscale wavelet transformer  [sea surface temperature fronts]
L3  ○ adjective    model      │   │   └──   11.2 A stencil plus a spectrum: the local neural operator  [ocean eddies]
L2    noun                    │   ├── 12 Operators on the sphere
L3  ○ noun         model      │   │   ├── ★ 12.1 The globe has no corners: the spherical FNO on a rotating shallow-water planet  [global shallow water]
L3  ○ adjective    structure  │   │   └──   12.2 Local on the sphere: spherical wavelet convolutions  [global shallow water]
L2    noun                    │   └── 13 Coasts, islands and swaths
L3  ◐ adverb       model      │       ├── ★ 13.1 Three routes round a coast: a regridded FNO, a Slepian ManifoldNO and a GeoFNO  ✎  [Mediterranean sea level]
L3  ◐ noun         model      │       └──   13.2 A curved swath without regridding: an FNO on index space with coordinates as channels  ✎  [satellite swath]
                              ├── VII · Step forward in time (4): what happens when the output is the next input?
L2    verb                    │   └── 14 Rollouts
L3  ○ verb         model      │       ├── ★ 14.1 One step is easy, a hundred are not: autoregressive rollouts and how the error grows  [ocean eddies]
L3  ○ adverb       model      │       ├──   14.2 Train on the rollout: multi-step losses, unrolled through time  [ocean eddies]
L3  ○ noun         primitive  │       ├──   14.3 Memory in the network: ConvLSTM and ConvGRU cells scanned over a sequence  [rain radar nowcasting]
L3  ○ noun         structure  │       └──   14.4 Attention over the field: windowed, linear and wavelet attention in a U-Net  [rain radar nowcasting]
                              ├── VIII · Know when the field is a guess (1): where should you not trust it?
L2    noun phrase             │   └── 15 Uncertainty heads
L3  ○ noun phrase  model      │       └──   15.1 Distance-aware heads on an operator: spectral normalisation and a random-feature GP output  [ocean eddies]
                              └── IX · Put it to work (2): does it beat the method people use today?
L1    sentence                    └── 16 Capstones
L1  ○ sentence     model              ├── ★ 16.1 Sea level from tracks: a neural field against the operators and optimal interpolation  [along-track sea level]
L1  ○ sentence     model              └──   16.2 An eddy emulator for one season: operator, rollout and the energy it loses  [ocean eddies]
```

(nf-systems)=
## The systems

Every example is something people really map or forecast with a network. Each one is small enough to run in a notebook, on a toy version or a subsample.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Sea surface temperature | a satellite map with gaps from clouds, sharp fronts and eddies | gaps to fill, fronts a network blurs, and one map a day |
| Sea surface height | the sea surface measured along altimeter tracks | sparse lines of data, and currents from the slope |
| Global methane | the methane column over the whole globe from one day of tracks | a field on the sphere, with sources a few hundred kilometres wide |
| Methane plume | one plume on a smooth background | a small sharp feature that global features smear |
| Surface air temperature | temperature over the globe, with mountains and coasts | the date line, the poles, and context as input |
| Air temperature and air quality at stations | daily values at scattered stations | seasons, trends and space in one network |
| Wind and pressure | wind measured beside a pressure map | a field fitted through its slope |
| Tracer in a river | a pollutant carried and spread by the flow | an equation as a penalty |
| Ocean currents | surface currents from drifters | water that cannot pile up |
| Ocean eddies | vorticity in a quasi-geostrophic ocean | the map from today to tomorrow, and rollouts |
| Wind-driven gyre | the circulation of a closed basin under the wind | walls that are not periodic |
| Global shallow water | waves and jets on a rotating planet | an operator on the sphere |
| Mediterranean sea level | a basin with a coastline and islands | geometry that is not a rectangle |
| Satellite swath | a curved grid of pixels along a satellite's path | a grid you should not regrid |
| Rain radar | rain moving across a radar image | a sequence, and memory in the network |

(nf-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector and a bold capital is a matrix; $N$ counts observations and $P$ the weights of a network.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $\vect{s}$, $t$ | $(D_s,)$, a number | a position and a time: the coordinates a field is read at |
| $x(\vect{s}, t)$ | a number, or $(C_x,)$ | the true field at that place and time |
| $\{(\vect{s}_n, y_n)\}$, $N$ | a set, a number | the observations, and how many there are |
| $\gvect{\theta}$, $P$ | $(P,)$, a number | all the weights of a network, and how many there are |
| $f_{\gvect{\theta}}(\vect{s})$ | a number, or $(C_x,)$ | a neural field: the network's value at $\vect{s}$ |
| $\gvect{\gamma}(\vect{s})$ | $(D_\gamma,)$ | an encoding of the coordinates: the features the network reads |
| $\vect{z}$ | $(D_z,)$ | a code that picks one field out of many |
| $a$, $u$ | fields | the input and output fields of an operator |
| $\mathcal{G}_{\gvect{\theta}}$ | a map of fields | a neural operator: $u \approx \mathcal{G}_{\gvect{\theta}}(a)$ |
| $v_\ell$ | $(C, H, W)$ on a grid | the hidden field after layer $\ell$, with $C$ channels |
| $\hat{v}$, $K$ | $(C, K)$, a number | the Fourier or basis coefficients of a field, and how many modes are kept |
| $\ell$, $m$, $L$ | integers | the degree and order of a spherical harmonic $Y_\ell^m$, and the highest degree kept |

$\mathcal{F}$ is the Fourier transform, $\nabla$ the gradient, $\Delta$ the Laplacian, $\odot$ multiplies entry by entry, and $\Vert \cdot \Vert$ is the Euclidean norm. Relative errors are $\Vert \hat{u} - u \Vert / \Vert u \Vert$.

(nf-course)=
## The series

**What it is.** Part I fits a network to coordinates and finds out why it blurs. Part II builds networks made for fields: sine networks, multiplicative filters and separable networks. Part III moves them onto the sphere, Part IV takes their derivatives and adds physics, and Part V lets one network hold many fields. Part VI turns from fields to operators (Fourier, wavelet, local, spherical and irregular), Part VII steps them forward in time, Part VIII asks where to trust them, and Part IX tests both kinds against the methods in use today.

**The essence.** A field is a function and so is the map between two fields; a network can stand for either, as long as you choose features, architecture and training so that it can represent the scales you care about and no finer.

**Objectives.** By the end of the series you can:

- fit a field to scattered observations with a network, and choose its encoding and frequencies on held-out data;
- read a fitted field anywhere, at any resolution, and take its gradient and Laplacian, on the plane and on the sphere;
- train one network for many fields, conditioned on a code;
- train a neural operator, test whether it really transfers to another grid, and choose between Fourier, wavelet, local and spherical ones;
- handle coastlines, islands and curved grids without throwing data away;
- roll an operator forward in time and measure what it loses;
- say when a neural field or an operator beats interpolation, a GP or a numerical model, and when it does not.

(nf-part-1)=
## Part I · A network you can call anywhere

*Can a network be the field itself?*

**What it is.** The first chapter fits an ordinary network to the coordinates of cloud-free pixels and reads the sea surface temperature back anywhere, then shows why it blurs the fronts and compares it with a grid and a basis. The second chapter puts the coordinates through sines and cosines first, chooses how fine those features are, and adds time, seasons and the features that let space and time interact.

**The essence.** A network fed raw coordinates learns the smooth part of a field first and the sharp part hardly at all; an encoding of the coordinates decides how fine it can go.

**Objectives.** By the end of the part you can:

- fit a field to scattered pixels with a coordinate network and read it at any point;
- measure what scales a fit misses, from its spectrum;
- choose a Fourier-feature bandwidth on held-out data, and encode time and seasons.

(nf-ch1)=
### 1 · A field as a network

**Level 2 · noun.** The field, held as a network you can call anywhere.

**ELI5.** A satellite photographs the sea but clouds hide half of it. You could store the picture as a grid of numbers and guess the hidden squares from their neighbours. Or you could teach a small machine the rule "give me a place, I'll give you its temperature", and ask it about any place you like, even between the pixels. The machine is easy to teach, but it learns the broad warm and cold patches long before it learns where one water mass ends and the next begins.

**What it is.** The first notebook fits a multilayer perceptron from the two coordinates of each cloud-free pixel to its temperature, and reads the fit on a finer grid than the data. The second measures what the fit misses by comparing the spectrum of the fit with the spectrum of the truth, and shows that the missing part is the high wavenumbers: the fronts. The third fills the same gap with linear interpolation, with a fitted basis and with the network, and compares their errors and memory.

**The essence.** A coordinate network is a field you can call anywhere, but trained by gradient descent it learns low frequencies first, so a plain one blurs.

**Objectives.** By the end of the chapter you can:

- write a field as a network of the coordinates and fit it to scattered samples;
- read the fitted field on any grid and at any point;
- show spectral bias as the share of the true spectrum a fit recovers;
- say when a grid or a basis is the better store.

**Symbols.** $k$ is a wavenumber and $E(k)$ the energy of a field at wavenumber $k$. $\sigma(\cdot)$ is an activation and $\mat{W}_l$, $\vect{b}_l$ the weights and biases of layer $l$.

**Key equations**

- A neural field: $f_{\gvect{\theta}}(\vect{s}) = \mat{W}_L \sigma(\ldots \sigma(\mat{W}_1 \vect{s} + \vect{b}_1) \ldots) + \vect{b}_L$
- The fit: $\hat{\gvect{\theta}} = \arg\min_{\gvect{\theta}} \frac{1}{N} \sum_{n} (f_{\gvect{\theta}}(\vect{s}_n) - y_n)^2$
- What a fit recovers, scale by scale: $E_{\hat{f}}(k) / E_x(k)$, which falls well below 1 at large $k$ for a plain network

**Under the hood.** `eqx.nn.MLP` is the plain network; optax supplies Adam and pipekit-train runs the loop. functax gives the baselines: `functax.interp` for interpolation and `functax.basis` for a fitted basis.

**Read more.** functax: [Between the samples](https://jejjohnson.github.io/functax/tutorials/), [chapter 5](https://jejjohnson.github.io/functax/tutorials/#fx-ch5) for bases and [chapter 6](https://jejjohnson.github.io/functax/tutorials/#fx-ch6) for a fit as an operator. geonnax: [map methane around the globe](../guides/methane.md).

**Where it breaks.** A plain network fitted to cloud-free pixels gets the broad warm and cold patches right and smears every front over many pixels, even where the pixels on both sides were observed. The error gathers in a band along each front, and the spectrum of the fit falls away from the true one at short wavelengths; more training lowers the error slowly and does not sharpen the front.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | Feed it coordinates, get a temperature back | noun | `equinox.nn.MLP` (model) | sea surface temperature | a coordinate network, reading a fit anywhere | new |
| 1.2 ★ | Why the fronts go soft | adjective | — | sea surface temperature | spectral bias, the spectrum of a fit | new |
| 1.3 | Grid, basis or network? | noun | — | sea surface temperature | interpolation, a fitted basis, memory against error | new |

(nf-ch2)=
### 2 · Encode the coordinates

**Level 2 · noun.** The features the network is fed in place of raw coordinates.

**ELI5.** If you tell the machine only "east 3, north 5", it finds sharp changes hard to describe. If you also tell it the values of many waves at that spot, some long and some short, it can build a sharp front by adding them up. Give it waves that are too short, though, and it starts drawing every speck of noise.

**What it is.** The first notebook passes the coordinates through random Fourier features before the network, and shows that one number, the bandwidth of the random frequencies, sets the finest scale the fit can draw. The second chooses that bandwidth on held-out pixels. The third encodes time with cyclic features so that 31 December sits beside 1 January, and standardises the coordinates. The fourth builds the BayesNF network, which multiplies pairs of inputs so that space and time can interact. The fifth shows that random Fourier features are random features of a stationary kernel, so a wide network on them starts out as a kernel method.

**The essence.** An encoding hands the network sines at chosen frequencies; their bandwidth is a lengthscale, and it should be chosen like one, on held-out data.

**Objectives.** By the end of the chapter you can:

- encode coordinates with Gaussian Fourier features and choose their bandwidth;
- encode periodic inputs (day of year, hour of day) without a seam;
- build interaction features for a space-time field;
- read a Fourier-feature network as a kernel method at initialisation.

**Symbols.** $\mat{B}$, shape $(M, D_s)$, holds $M$ random frequencies, each row drawn from $\mathcal{N}(\vect{0}, \sigma_B^2 \mat{I})$. $T$ is a period, such as 365.25 days. $\kappa$ is a kernel.

**Key equations**

- Gaussian Fourier features: $\gvect{\gamma}(\vect{s}) = [\cos(2 \pi \mat{B} \vect{s}), \sin(2 \pi \mat{B} \vect{s})]$, with $D_\gamma = 2M$
- A cyclic encoding of time: $\gvect{\gamma}(t) = [\cos(2 \pi t / T), \sin(2 \pi t / T)]$
- The kernel they stand for: $\gvect{\gamma}(\vect{s})^\top \gvect{\gamma}(\vect{s}') / M \approx \kappa(\vect{s} - \vect{s}')$, a Gaussian kernel of lengthscale $1 / (2 \pi \sigma_B)$

**Under the hood.** [`GaussianFourierEncoder`](xref:api#geonnax.encoders.GaussianFourierEncoder) draws $\mat{B}$ once from `GaussianFourierEncoder.init(in_features, num_frequencies, sigma, key=...)`. [`CyclicEncoder`](xref:api#geonnax.encoders.CyclicEncoder) and [`cyclic_encode`](xref:api#geonnax.encoders.cyclic_encode) encode periodic inputs, [`standardize`](xref:api#geonnax.encoders.standardize) scales the coordinates, and [`interaction_features`](xref:api#geonnax.encoders.interaction_features) and [`NeuralFieldMLP`](xref:api#geonnax.fields.NeuralFieldMLP) build the BayesNF network. [`OrthogonalRandomFeatures`](xref:api#geonnax.encoders.OrthogonalRandomFeatures) draws orthogonal frequency blocks with less variance.

**Read more.** kernellib: [chapter 9](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch9) on random features and the networks they come from. The Bayesian version of the BayesNF network is in [chapter 10 of the uncertainty series](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/#bnn-ch10).

**Where it breaks.** The bandwidth of the Fourier features is a lengthscale chosen blind. Too small, and the fit is as blurred as a plain network; too large, and the training error falls towards zero while the error between the pixels grows, because the network draws the noise and puts ripples in the gaps. Set it on pixels held out from the fit, never on the training loss.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | Sines of the coordinates | noun | `GaussianFourierEncoder` (structure) | sea surface temperature | Gaussian Fourier features, the bandwidth | new |
| 2.2 ★ | Too sharp is noise | adjective | `GaussianFourierEncoder` (structure) | sea surface temperature | choosing the bandwidth on held-out pixels | new |
| 2.3 | Seasons and days come round | adjective | `CyclicEncoder` (structure) | air temperature at stations | cyclic encoders, standardised coordinates | new |
| 2.4 | Features that talk to each other | noun | `NeuralFieldMLP` (model) | air quality stations | interaction features, the BayesNF network | new |
| 2.5 | Fourier features are random features | noun | `OrthogonalRandomFeatures` (structure) | sea surface temperature | random features, the kernel at initialisation | new |

(nf-part-2)=
## Part II · Networks built for fields

*Which architecture draws a sharp front?*

**What it is.** Chapter 3 replaces the activation with a sine, so that every layer adds frequencies, and finds the initialisation and the frequency $\omega_0$ that make it work. Chapter 4 multiplies sine or Gabor filters instead of stacking them. Chapter 5 makes fields big: one small network per axis for a space-time cube, minibatches of millions of points, and a decoder that reads a coarse map at any resolution.

**The essence.** The architecture is a choice of which functions are easy to build; sines make fine scales easy, Gabor filters make local ones easy, and separable networks make long time series cheap.

**Objectives.** By the end of the part you can:

- train a SIREN, choose $\omega_0$, and keep its activations alive;
- choose between sine networks, multiplicative filter networks and separable networks for a field;
- fit a field to millions of points in minibatches.

(nf-ch3)=
### 3 · Sine networks

**Level 2 · noun.** Another network: sines all the way down.

**ELI5.** A network that bends straight lines finds waves hard to draw. A network built from waves finds them easy. But a wave network needs to start with waves of the right size: too long and it draws a blur, too short and it draws noise between the measurements, and if you start it carelessly it stops learning altogether.

**What it is.** The first notebook trains a SIREN on sea surface height, shows the initialisation that keeps each layer's output spread the same, and varies $\omega_0$. The second sums several SIRENs, each with its own $\omega_0$, so one band carries the gyre and another the eddies. The third shows the failure: a high $\omega_0$ on sparse data fits the noise and oscillates between the observations.

**The essence.** A sine activation turns depth into frequencies, and $\omega_0$ sets how high they start; it is a lengthscale in disguise.

**Objectives.** By the end of the chapter you can:

- write a SIREN and its initialisation;
- choose $\omega_0$ for the data you have, and spot when it is too high;
- split a field into frequency bands with a multiscale SIREN.

**Symbols.** $\omega_0$ multiplies the first layer, and $\omega$ the hidden layers. $d_l$ is the number of inputs to layer $l$, and $c$ a constant, 6 by default.

**Key equations**

- A SIREN layer: $\vect{h}_l = \sin(\omega (\mat{W}_l \vect{h}_{l-1} + \vect{b}_l))$, with $\omega = \omega_0$ for the first layer
- The initialisation: $W_{l, ij} \sim \mathcal{U}(-a, a)$ with $a = 1 / d_1$ for the first layer, $a = \sqrt{c / d_l} / \omega$ for the hidden layers and $a = \sqrt{c / d_L}$ for the linear readout
- A multiscale SIREN: $f(\vect{s}) = \sum_{j=1}^{J} f_{\gvect{\theta}_j}(\vect{s}; \omega_{0, j})$, with $\omega_{0, j}$ spaced evenly in $\log \omega$

**Under the hood.** [`SIREN`](xref:api#geonnax.fields.SIREN) is built by `SIREN.init(in_features, hidden_features, out_features, depth=..., first_omega=30.0, hidden_omega=30.0, key=...)` from [`SirenDense`](xref:api#geonnax.fields.SirenDense) layers, with [`siren_W_limit`](xref:api#geonnax.fields.siren_W_limit) for the bound $a$ and [`build_siren_specs`](xref:api#geonnax.fields.build_siren_specs) for the layer plan. [`MultiScaleSIREN`](xref:api#geonnax.fields.MultiScaleSIREN) sums `num_scales` SIRENs whose $\omega_0$ come from [`log_spaced_omegas`](xref:api#geonnax.fields.log_spaced_omegas).

**Read more.** geonnax: the [fields reference](https://jejjohnson.github.io/geonnax/reference/fields/).

**Where it breaks.** With sparse, noisy sea-surface-height points, a high $\omega_0$ lets the SIREN pass through every point and oscillate between them, so the training error looks excellent and the map between the tracks is full of ripples. Without the SIREN initialisation the activations of deep layers drift out of the range where the sine is useful and the network stops learning. Choose $\omega_0$ on held-out points, as a lengthscale.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | SIREN: sine activations, their initialisation, and $\omega_0$ | noun | `SIREN` (model) | sea surface height | sine layers, the SIREN initialisation | new |
| 3.2 ★ | Fine and coarse in one network | noun | `MultiScaleSIREN` (model) | sea surface height | frequency bands, log-spaced $\omega_0$ | new |
| 3.3 | When SIREN fits the noise | adjective | `SIREN` (model) | sea surface height | overfitting between samples, choosing $\omega_0$ | new |

(nf-ch4)=
### 4 · Multiply, don't stack

**Level 2 · noun.** Another network: filters that are multiplied, not stacked.

**ELI5.** Instead of passing waves through bends, you can multiply waves together: two waves multiplied make two new waves, and after a few layers you have many. If the waves fade away from a centre, like a ripple in a pond, the result can be sharp in one place and calm everywhere else.

**What it is.** The first notebook builds multiplicative filter networks, which multiply each layer by a filter of the coordinates, and shows that FourierNet is a sum of sines whose frequencies come from the filters. The second uses Gabor filters, sines under a Gaussian envelope, to draw one small plume on a smooth background without ringing everywhere else.

**The essence.** A multiplicative filter network is a linear combination of filters it never has to stack; global filters ring, local filters stay local.

**Objectives.** By the end of the chapter you can:

- write a FourierNet and a GaborNet and say what functions they can build;
- choose a local filter for a field with a small, sharp feature.

**Symbols.** $g_l(\vect{s})$ is the filter of layer $l$. $\gvect{\Omega}_l$ holds its frequencies and $\gvect{\phi}_l$ its phases. $\gvect{\mu}_l$ and $\gamma_l$ are the centres and widths of a Gabor envelope.

**Key equations**

- One layer: $\vect{z}_l = (\mat{W}_l \vect{z}_{l-1} + \vect{b}_l) \odot g_l(\vect{s})$, with $\vect{z}_1 = g_1(\vect{s})$
- A Fourier filter: $g_l(\vect{s}) = \sin(\gvect{\Omega}_l \vect{s} + \gvect{\phi}_l)$
- A Gabor filter: $g_l(\vect{s}) = \exp(-\frac{\gamma_l}{2} \Vert \vect{s} - \gvect{\mu}_l \Vert^2) \sin(\gvect{\Omega}_l \vect{s} + \gvect{\phi}_l)$

**Under the hood.** [`FourierNet`](xref:api#geonnax.fields.FourierNet) and [`GaborNet`](xref:api#geonnax.fields.GaborNet) are built with `init(in_features, hidden_features, out_features, depth=..., key=...)`; FourierNet takes `freq_scale` and GaborNet takes `domain` and the envelope parameters `gamma_alpha` and `gamma_beta`. [`FourierFilter`](xref:api#geonnax.fields.FourierFilter) and [`GaborFilter`](xref:api#geonnax.fields.GaborFilter) are the filters, and [`mfn_forward`](xref:api#geonnax.fields.mfn_forward) runs the recursion for filters you write yourself.

**Read more.** functax: [chapter 5](https://jejjohnson.github.io/functax/tutorials/#fx-ch5) for Gabor frames as a fixed basis.

**Where it breaks.** FourierNet builds everything from global sines, so a small plume on a smooth background leaves ripples across the whole domain, far from the plume. GaborNet's envelopes keep the error near the plume, but only if their widths can shrink to the plume's size; started too wide, they ring like FourierNet.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 | Multiplicative filter networks | noun | `FourierNet` (model) | sea surface height | FourierNet, GaborNet, sums of sines | new |
| 4.2 | Local wiggles | adjective | `GaborNet` (model) | methane plume | Gabor envelopes, ringing far from the feature | new |

(nf-ch5)=
### 5 · Space and time at scale

**Level 2 · adjective.** Separable, so that a long record stays cheap.

**ELI5.** A year of daily maps is a big cube of numbers. Instead of one network that reads every corner of the cube, you can train one small network for east–west, one for north–south and one for time, and multiply their answers. It is far cheaper, but it only works when the patterns in the cube line up with its edges.

**What it is.** The first notebook fits a year of daily sea surface temperature maps with a separable network: one small network per axis, combined by a sum of $r$ products. The second fits a field to millions of along-track points by minibatches in pipekit-train. The third, which needs new code, decodes a coarse map at any resolution with a local implicit decoder that reads the latent grid around each query point.

**The essence.** A separable field costs one network per axis instead of one per point, and pays for it in rank when features move across the axes.

**Objectives.** By the end of the chapter you can:

- fit a space-time field with a separable network, and choose its rank;
- train a field on more points than fit in memory;
- say what a local implicit decoder adds to a coarse map.

**Symbols.** $r$ is the rank of a separable field and $A$ the number of axes. $f_a^{(j)}$ is output $j$ of the network for axis $a$. $\vect{z}^\star$ is the latent vector at the grid point nearest to $\vect{s}$, and $\vect{s}^\star$ that point.

**Key equations**

- A separable field: $f(s_1, \ldots, s_A) = \sum_{j=1}^{r} \prod_{a=1}^{A} f_a^{(j)}(s_a)$
- Its cost on a grid of $n$ points per axis: $A n$ network calls instead of $n^A$
- A local implicit decoder: $f(\vect{s}) = g_{\gvect{\theta}}(\vect{z}^\star, \vect{s} - \vect{s}^\star)$

**Under the hood.** [`SeparableINR`](xref:api#geonnax.fields.SeparableINR) is built by `SeparableINR.init(num_axes, rank, hidden_features, depth, net="siren", key=...)`. pipekit-train's `TrainingLoop` with an `ArrayDataset` runs the minibatches. The local implicit decoder is [geonnax#139](https://github.com/jejjohnson/geonnax/issues/139).

**Read more.** geonnax: [map methane around the globe](../guides/methane.md), which trains with pipekit-train.

**Where it breaks.** A separable field is cheap only when the field is close to a sum of a few products of one-axis functions. A pattern that stays in place needs a low rank, but an eddy or a front that moves across the domain is not separable in space and time, and the rank needed to follow it grows with how far it travels. Check the error against the rank before trusting a separable fit of something that moves.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | One network per axis | adjective | `SeparableINR` (model) | sea surface temperature | separable fields, rank | new |
| 5.2 | Minibatches of points | adverb | `pipekit_train.TrainingLoop` (strategy) | along-track sea level | minibatch training, pipekit-train | new |
| 5.3 | Read the field anywhere | noun | — | sea surface temperature | local implicit decoders, a latent grid | new ⚒ |

(nf-part-3)=
## Part III · Fields on a round planet

*What changes on the sphere?*

**What it is.** One chapter on encoders for the sphere. It shows why longitude and latitude are poor inputs, lifts them to three dimensions, expands them in spherical harmonics, concentrates the features on one region with Slepian functions, and adds context such as elevation.

**The essence.** On the sphere the encoding has to know that longitude wraps and that the pole is one point; spherical harmonics do, and their band limit is the resolution of the field.

**Objectives.** By the end of the part you can:

- encode positions on the sphere without a seam or a pole artefact;
- choose a spherical-harmonic band limit as a resolution;
- spend the features on one region, and add context to the input.

(nf-ch6)=
### 6 · Encoders for the sphere

**Level 2 · noun.** The features of a round planet.

**ELI5.** On a flat map, the two edges at the date line are really the same place, and the whole top edge is one point, the North Pole. A network that only reads the numbers on the map doesn't know that, so it can draw a crack down the Pacific and a pinwheel at the pole. Tell it where the point is in 3D instead, or describe the point by the waves that fit on a ball, and the cracks go away.

**What it is.** The first notebook fits surface air temperature on raw longitude and latitude, finds the seam and the pole artefact, and removes them by lifting each point onto the unit sphere. The second encodes the point by its real spherical harmonics up to degree $L$ and fits the global methane field, reading $L$ as a resolution. The third uses Slepian functions, the band-limited functions most concentrated in one region, for a Mediterranean field, alone or beside low-degree harmonics. The fourth, which needs new code, uses a multiresolution feature grid on equal-area HEALPix pixels. The fifth adds elevation, land fraction and the date as context.

**The essence.** A good spherical encoding is continuous across the date line and single-valued at the poles; band-limited harmonics are, and a degree $L$ resolves features of about $180°/L$.

**Objectives.** By the end of the chapter you can:

- encode a point on the sphere in 3D, in spherical harmonics or in Slepian functions;
- choose $L$ from the scale you need to resolve;
- add context variables to a field's input.

**Symbols.** $\lambda$ is longitude and $\varphi$ latitude, in radians. $\vect{u}$ is the point on the unit sphere. $Y_\ell^m$ is a real spherical harmonic of degree $\ell$ and order $m$. $g_k$ is the $k$-th Slepian function of a region $R$ and $\lambda_k$ its concentration.

**Key equations**

- The point on the sphere: $\vect{u} = (\cos \varphi \cos \lambda, \cos \varphi \sin \lambda, \sin \varphi)$
- Harmonic features: $\gvect{\gamma}(\vect{u}) = [Y_\ell^m(\vect{u})]_{0 \le \ell \le L, |m| \le \ell}$, so $D_\gamma = (L + 1)^2$
- A Slepian function: the band-limited $g_k$ that maximises $\lambda_k = \int_R g_k^2 \mathrm{d}\Omega / \int_{S^2} g_k^2 \mathrm{d}\Omega$

**Under the hood.** [`Cartesian3DEncoder`](xref:api#geonnax.encoders.Cartesian3DEncoder) lifts a point onto the sphere and [`SphericalHarmonicEncoder`](xref:api#geonnax.encoders.SphericalHarmonicEncoder)`(l_max, input_mode="lonlat")` evaluates the harmonics with `functax.basis.sphere.real_spherical_harmonics`. [`SlepianEncoder`](xref:api#geonnax.encoders.SlepianEncoder) wraps a functax Slepian basis and [`HybridSphericalSlepianEncoder`](xref:api#geonnax.encoders.HybridSphericalSlepianEncoder) puts both side by side. [`GeoContextEncoder`](xref:api#geonnax.encoders.GeoContextEncoder) encodes position, date and extra variables in one vector. The HEALPix feature grid is [geonnax#141](https://github.com/jejjohnson/geonnax/issues/141); `functax.basis` already has the HEALPix pixel centres and areas.

**Read more.** functax: [chapter 7](https://jejjohnson.github.io/functax/tutorials/#fx-ch7) on spherical-harmonic transforms and [chapter 11](https://jejjohnson.github.io/functax/tutorials/#fx-ch11) on regions and Slepian bases. kernellib: [chapter 13](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch13) on kernels on the sphere.

**Where it breaks.** Fit the same small network (three hidden layers of 64) to 1,000 noisy readings of a global surface temperature, with a warm pool sitting on the dateline, once on raw longitude and latitude and once on 3D Cartesian features. On raw coordinates the map tears along the dateline, by 0.51 K on average and up to 1.27 K, and at 89.5° N its 72 predictions round the pole spread over 1.18 K where the truth varies by 0.05 K; on Cartesian3DEncoder features the tear is exactly zero and the spread round the pole is 0.06 K, and the test error drops from 0.24 K to 0.15 K (means over three seeds). A network cannot learn that −180° and 180° are the same place from data alone, so give it coordinates in which they already are.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | Longitude wraps, the pole is a point | noun | `Cartesian3DEncoder` (structure) | surface air temperature | the date-line seam, 3D coordinates | new |
| 6.2 ★ | Spherical-harmonic features | noun | `SphericalHarmonicEncoder` (structure) | global methane | real spherical harmonics, a band limit as a resolution | rework, [the methane guide](../guides/methane.md) |
| 6.3 | A region on the globe | noun | `SlepianEncoder` (structure) | Mediterranean sea level | Slepian functions, hybrid encoders | new |
| 6.4 | Equal-area pixels as features | noun | — | global methane | HEALPix, multiresolution feature grids | new ⚒ |
| 6.5 | Context as input | noun | `GeoContextEncoder` (structure) | surface air temperature | elevation, land fraction, the date | new |

(nf-part-4)=
## Part IV · Slopes and physics

*Can the field obey the equations?*

**What it is.** One chapter on derivatives. A field you can call has exact derivatives by automatic differentiation, so the chapter takes the slope of sea level to get currents, takes gradients on the sphere, fits a field through its slope, adds the residual of an equation to the loss, and builds fields that conserve mass by construction.

**The essence.** The derivatives of a neural field are exact derivatives of the network, not of the truth; they amplify whatever the fit got wrong, so physics in the loss or in the architecture is what keeps them honest.

**Objectives.** By the end of the part you can:

- take gradients, divergences and Laplacians of a neural field, on the plane and the sphere;
- add the residual of a PDE at collocation points, and say when it fails;
- build a divergence-free field.

(nf-ch7)=
### 7 · Differentiate the network

**Level 2 · verb.** Differentiate the field, and hold its slopes to the physics.

**ELI5.** If you know the height of the sea everywhere, you know which way it slopes, and the slope tells you where the water flows. A neural field gives you the slope for free. But if the height has small errors, the slope has bigger ones, just as a bumpy road looks much worse if you measure its steepness than its height. You can also tell the field the rules water follows, and make it pay when it breaks them.

**What it is.** The first notebook fits a SIREN to sea surface height and takes its gradient to get geostrophic currents. The second takes the surface gradient and the Laplace–Beltrami operator of a global field. The third fits a pressure field through its slope, by matching measured winds. The fourth adds the residual of an advection–diffusion equation for a tracer in a river at collocation points, and shows where that fails. The fifth builds a current from the curl of a stream function so its divergence is zero by construction.

**The essence.** Automatic differentiation makes derivatives of a fitted field exact for the network; whether they are right for the ocean depends on the fit, and noise grows with each derivative.

**Objectives.** By the end of the chapter you can:

- compute geostrophic currents from a fitted sea surface height;
- take gradients and the Laplace–Beltrami operator of a field on the sphere;
- add a PDE residual to a field's loss, and weigh it against the data;
- build a divergence-free field from a stream function.

**Symbols.** $\eta$ is sea surface height, $(u_g, v_g)$ the geostrophic velocity, $g$ gravity and $f_c$ the Coriolis parameter. $\psi$ is a stream function. $c$ is a tracer concentration, $\vect{w}$ the flow carrying it and $\kappa_d$ its diffusivity. $\{\vect{s}_c\}$ are collocation points and $\beta$ weighs the residual against the data.

**Key equations**

- Geostrophy: $u_g = -\frac{g}{f_c} \partial_{s_2} \eta$ and $v_g = \frac{g}{f_c} \partial_{s_1} \eta$, with $s_1$ east and $s_2$ north
- On the sphere: $\nabla_{S^2} f = \nabla f - (\vect{u} \cdot \nabla f) \vect{u}$, and $\Delta_{S^2} f = \nabla_{S^2} \cdot \nabla_{S^2} f$
- A physics penalty: $\mathcal{L}(\gvect{\theta}) = \frac{1}{N} \sum_n (f_{\gvect{\theta}}(\vect{s}_n) - y_n)^2 + \beta \frac{1}{N_c} \sum_c (\partial_t f + \vect{w} \cdot \nabla f - \kappa_d \Delta f)^2$, with the residual evaluated at each $\vect{s}_c$
- Divergence-free by construction: $\vect{w} = (-\partial_{s_2} \psi, \partial_{s_1} \psi)$, so $\nabla \cdot \vect{w} = 0$

**Under the hood.** [`SIREN`](xref:api#geonnax.fields.SIREN) is the field. `functax.diffops` takes the derivatives of a field of one point: `gradient`, `divergence`, `laplacian`, `curl2d` and `jacobian_field` on the plane, and `surface_grad`, `surface_grad_enu` and `laplace_beltrami` on the sphere; batch them with `jax.vmap`. The physics penalty is written in the notebook; vardax holds the residual costs for assimilation.

**Read more.** functax: [chapter 4](https://jejjohnson.github.io/functax/tutorials/#fx-ch4) on slopes. The same idea as a control in 4D-Var is in the data assimilation series, [chapter 10](https://jejjohnson.github.io/vardax/notebooks/tutorials/#da-ch10). The PDE itself is in the simulation series, [chapter 1](https://jejjohnson.github.io/sesmax/tutorials/#pib-ch1).

**Where it breaks.** Fit a SIREN (three hidden layers of 128) to 4,000 sea-surface-height points in a 1,000 km box of eddies, with 3 cm of noise on a signal of 9.4 cm, and take geostrophic currents from its gradient. With ω₀ = 5 the height is off by 10% of its spread and the currents by 30%; at the default ω₀ = 30 the height is off by 30% but the currents by 250%, and at ω₀ = 60 the network reaches 0.9 cm on the training points while its currents are off by 1,380%. A derivative magnifies whatever noise the fit has learned, more the higher the frequency, so pick ω₀ by the error of the quantity you will differentiate, not by the training loss.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | The slope of the sea is the current | verb | `functax.diffops.gradient` (primitive) | sea surface height | autodiff of a field, geostrophy | new |
| 7.2 ★ | Gradients on the sphere | verb | `functax.diffops.surface_grad` (primitive) | global methane | surface gradient, Laplace–Beltrami | new |
| 7.3 | Fit the slope, not the value | noun | `SIREN` (model) | wind and pressure | derivative supervision | new |
| 7.4 ★ | Physics as a penalty | noun | — | tracer in a river | PDE residuals, collocation points, loss weights | new |
| 7.5 | Water that cannot pile up | adjective | `functax.diffops.curl2d` (primitive) | ocean currents | stream functions, divergence-free fields | new |

(nf-part-5)=
## Part V · Many fields, one network

*What if every day is a new field?*

**What it is.** One chapter on conditioning. Instead of training a new network every day, one network takes a code that says which day it is drawing: through feature-wise modulation, through a network that writes the weights of another, through codes learned directly with no encoder, through a meta-learned starting point, and inside multiplicative filter networks.

**The essence.** A conditioned field shares what every day has in common in its weights and puts what changes in a small code; it works for days like the ones it saw and degrades on days that are not.

**Objectives.** By the end of the part you can:

- condition a field on a code with FiLM or a hypernetwork;
- fit a new day by optimising only its code;
- say when a shared network generalises to a new field and when it does not.

(nf-ch8)=
### 8 · Conditioning

**Level 2 · adjective.** Conditioned: one network for many days.

**ELI5.** Every day's sea temperature map is different, but they all look alike: warm in the south, a current along the coast, a few eddies. Rather than teach a new artist each day, you teach one artist the style once and hand them a short note for each day saying what is different. The notes are cheap. But if one day has something the artist never painted, a short note won't describe it.

**What it is.** The first notebook trains one SIREN for many days, with a FiLM code per day that scales and shifts each layer. The second uses a hypernetwork that turns the code into the weights of the SIREN. The third, which needs new code, learns a code per day directly with no encoder (an auto-decoder), modulating only the shifts. The fourth meta-learns a starting point from which a few steps fit any new day. The fifth, which needs new code, puts FourierNet and GaborNet inside the same conditioning wrapper.

**The essence.** Conditioning splits a family of fields into shared weights and a per-field code; the code can only move a field within the family the weights learned.

**Objectives.** By the end of the chapter you can:

- condition a field on a code with FiLM and with a hypernetwork;
- fit the code of a new field with the network frozen;
- say what an auto-decoder and a meta-learned start add.

**Symbols.** $\vect{z}_d$ is the code of day $d$. $\gvect{\alpha}_l(\vect{z})$ and $\gvect{\beta}_l(\vect{z})$ are the scale and shift applied to layer $l$. $h_{\gvect{\psi}}$ is a hypernetwork with weights $\gvect{\psi}$.

**Key equations**

- FiLM: $\vect{h}_l \leftarrow \gvect{\alpha}_l(\vect{z}) \odot \vect{h}_l + \gvect{\beta}_l(\vect{z})$
- A hypernetwork: $\gvect{\theta} = h_{\gvect{\psi}}(\vect{z})$, so $f(\vect{s}; \vect{z}) = f_{h_{\gvect{\psi}}(\vect{z})}(\vect{s})$
- An auto-decoder: $\min_{\gvect{\theta}, \{\vect{z}_d\}} \sum_d \sum_n (f_{\gvect{\theta}}(\vect{s}_{dn}; \vect{z}_d) - y_{dn})^2 + \lambda_z \Vert \vect{z}_d \Vert^2$

**Under the hood.** [`ConditionedINR`](xref:api#geonnax.conditioning.ConditionedINR) wraps a SIREN with one conditioner per layer, from `ConditionedINR.init(inner, conditioner_cls=AffineModulation, cond_dim=..., key=...)`, where the conditioners (`AffineModulation`, `ConcatConditioner`, `HyperLinear`) come from `gauss_flows_maps.conditioning`. [`HyperSIREN`](xref:api#geonnax.conditioning.HyperSIREN) builds a [`GeneratedSiren`](xref:api#geonnax.conditioning.GeneratedSiren) whose weights a parameter network writes. The latent table and shift modulation are [geonnax#138](https://github.com/jejjohnson/geonnax/issues/138) and FourierNet and GaborNet inside the wrapper are [geonnax#137](https://github.com/jejjohnson/geonnax/issues/137). The meta-learned start is written in the notebook, as functa does it: a few `jax.grad` steps on the code from zero inside, and an optax update of the shared weights outside.

**Read more.** The Bayesian conditioners are in [chapter 10 of the uncertainty series](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/#bnn-ch10).

**Where it breaks.** A conditioned field can only move within the family of fields it was trained on. Train it on days when an eddy sits in the western half, and a day with the eddy in the eastern half comes out with the eddy blurred or in the wrong place, however long you optimise that day's code. A short code describes differences the shared weights already know how to draw, not new ones.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 ★ | A code per day | adjective | `ConditionedINR` (model) | sea surface temperature | FiLM, a conditioned SIREN | new |
| 8.2 | A network that writes networks | adverb | `HyperSIREN` (setup) | sea surface temperature | hypernetworks, generated weights | new |
| 8.3 | No encoder at all | adverb | — | sea surface temperature | auto-decoders, shift modulation | new ⚒ |
| 8.4 | Learn to fit fast | verb | — | sea surface temperature | meta-learning, a learned initialisation | new |
| 8.5 | Filters under a code | adjective | — | sea surface height | conditioned FourierNet and GaborNet | new ⚒ |

(nf-part-6)=
## Part VI · Learn the map between fields

*Can a network learn the physics, not one solution?*

**What it is.** Chapter 9 says what an operator is and tests the claim that it does not care about the grid. Chapter 10 builds the Fourier neural operator and what goes with it: padding for walls, factorised weights and anti-aliasing. Chapter 11 swaps Fourier modes for wavelets and local stencils, chapter 12 moves to the sphere, and chapter 13 handles coasts, islands and curved swaths.

**The essence.** A neural operator learns a map between functions by putting its weights on modes or stencils rather than on grid points, so the same weights apply on another grid; how well that holds depends on what the modes can represent.

**Objectives.** By the end of the part you can:

- train an operator from one field to another, and compare it with a U-Net;
- test whether an operator transfers to another resolution;
- choose between Fourier, wavelet, local and spherical operators for a problem;
- train an operator on a basin with coasts and islands, or on a curved grid.

(nf-ch9)=
### 9 · From a field to an operator

**Level 2 · noun.** The map from one field to the next.

**ELI5.** A neural field remembers one picture. An operator learns a rule: show it today's swirls in the ocean and it draws tomorrow's. Because it learns the rule and not the picture, it should work on a finer or coarser picture of the same ocean. That is the promise; this chapter checks it.

**What it is.** The first notebook trains a model that maps the vorticity of a quasi-geostrophic ocean to its vorticity one day later, starting with a U-Net as the baseline every operator must beat. The second trains at one resolution and tests at another, and shows what discretisation invariance does and does not promise.

**The essence.** An operator is a map from fields to fields; a network is one if its weights do not depend on the grid, but a network trained on one grid only knows the scales that grid could show it.

**Objectives.** By the end of the chapter you can:

- set up an operator-learning problem from simulated pairs of fields;
- train a U-Net baseline and score it with a relative error;
- test an operator at a resolution it was not trained on, and read the result.

**Symbols.** $q$ is relative vorticity and $\Delta t$ the step between input and target. $n$ is the number of grid points per side. $J$ is the number of training pairs $(a_j, u_j)$.

**Key equations**

- The task: $u = \mathcal{G}(a)$ with $a = q(\cdot, t)$ and $u = q(\cdot, t + \Delta t)$
- The loss: $\mathcal{L}(\gvect{\theta}) = \frac{1}{J} \sum_j \Vert \mathcal{G}_{\gvect{\theta}}(a_j) - u_j \Vert^2 / \Vert u_j \Vert^2$
- Discretisation invariance: $\mathcal{G}_{\gvect{\theta}}$ restricted to an $n \times n$ grid converges as $n$ grows, for the same $\gvect{\theta}$

**Under the hood.** [`UNet`](xref:api#geonnax.backbones.UNet) is the baseline, built by `UNet.init(dim, channels=..., out_channels=..., key=...)`. [`FNO`](xref:api#geonnax.operators.FNO) is the operator. sesmax's quasi-geostrophic model makes the pairs, and pipekit-train trains both.

**Read more.** The model that makes the data is in the simulation series, [chapter 6](https://jejjohnson.github.io/sesmax/tutorials/#pib-ch6), and emulators inside a model in [chapter 14](https://jejjohnson.github.io/sesmax/tutorials/#pib-ch14).

**Where it breaks.** Discretisation invariance means the same weights run on another grid, not that the answer is right there. An operator trained at one resolution has never seen the scales that only a finer grid can show, so on a finer grid its error does not shrink and can grow, and the small eddies it should resolve are missing. A U-Net trained on one grid has no such promise at all: its convolutions are tied to the pixel size.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | Vorticity now, vorticity tomorrow | noun | `UNet` (model) | ocean eddies | operator learning, a U-Net baseline | new |
| 9.2 ★ | Train at one resolution, run at another | adjective | `FNO` (model) | ocean eddies | discretisation invariance, tested | new |

(nf-ch10)=
### 10 · Fourier neural operators

**Level 2 · noun.** An operator with its weights on Fourier modes.

**ELI5.** A blur, a shift or a sharpening is easier to describe as a recipe for each kind of wave than as a rule for each pixel. A Fourier neural operator learns a recipe for the longest few waves and a simple rule for each pixel, and repeats that a few times. It assumes the picture wraps round at its edges, so a basin with walls needs some padding, and its simple rule can make waves too short for the grid to show.

**What it is.** The first notebook builds a spectral convolution, keeps the lowest $K$ modes, and stacks it into an FNO on the eddy data. The second learns the circulation of a closed basin under the wind, where the walls are not periodic, with and without domain padding. The third factorises the spectral weights (CP, Tucker, tensor train) to cut the parameters. The fourth replaces the plain activation with an anti-aliased one and the plain resampling with band-limited resizing: the convolutional neural operator.

**The essence.** A Fourier layer is a convolution with a learned kernel, applied as a product in Fourier space on the lowest modes, plus a pointwise skip; its weights belong to modes, not to grid points.

**Objectives.** By the end of the chapter you can:

- write a Fourier layer and choose how many modes to keep;
- pad a non-periodic domain, and see what happens without it;
- factorise the spectral weights and compare skill per parameter;
- say where aliasing enters an operator and how the CNO removes it.

**Symbols.** $\mat{R}_k$, shape $(C, C)$, is the learned weight for mode $k$. $\mat{W}$ is the pointwise channel mix. $P$ and $Q$ are the lifting and projection. $p$ is the padding fraction.

**Key equations**

- A Fourier layer: $v_{\ell+1} = \sigma(\mat{W} v_\ell + \mathcal{F}^{-1}[\mat{R} \cdot \mathcal{F}[v_\ell]])$, with $\mat{R}_k = 0$ beyond the lowest $K$ modes
- An FNO: $\mathcal{G}_{\gvect{\theta}} = Q \circ \mathcal{L}_{L} \circ \ldots \circ \mathcal{L}_{1} \circ P$
- Padding: each axis of $n$ points grows to $n + \mathrm{round}(p n)$ before the FFT and is cropped back after
- Aliasing: a pointwise $\sigma$ of a field band-limited to $K$ makes frequencies above $K$, which the grid folds back unless the activation is applied on a finer grid

**Under the hood.** [`SpectralConv`](xref:api#geonnax.layers.SpectralConv) is the spectral convolution and [`FNO`](xref:api#geonnax.operators.FNO) stacks [`FNOBlock`](xref:api#geonnax.operators.FNOBlock)s between a lifting and a projection, from `FNO.init(in_channels, out_channels, n_modes, hidden_channels=..., n_layers=..., factorization=..., rank=..., key=...)`. [`DomainPadding`](xref:api#geonnax.operators.DomainPadding) pads and crops. [`CPTensor`](xref:api#geonnax.layers.CPTensor), [`TuckerTensor`](xref:api#geonnax.layers.TuckerTensor) and [`TTTensor`](xref:api#geonnax.layers.TTTensor) are the factorised weights. [`CNO`](xref:api#geonnax.operators.CNO) is built from [`AntiAliasedActivation`](xref:api#geonnax.layers.AntiAliasedActivation) and [`band_limited_resize`](xref:api#geonnax.layers.band_limited_resize).

**Read more.** geonnax: the [operators reference](https://jejjohnson.github.io/geonnax/reference/operators/). functax: [chapter 7](https://jejjohnson.github.io/functax/tutorials/#fx-ch7) on Fourier transforms.

**Where it breaks.** The FFT treats the domain as periodic, so in a closed basin the western boundary current and the eastern wall are coupled through the edge, and the error piles up along the walls. Padding moves the wrap-around away from the domain and reduces that error, but does not make the operator know there is a wall.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 ★ | A convolution done in Fourier space | noun | `FNO` (model) | ocean eddies | spectral convolution, kept modes, the FNO | new |
| 10.2 | Walls are not periodic | adjective | `DomainPadding` (structure) | wind-driven gyre | domain padding, boundary layers | new |
| 10.3 | Fewer weights, same skill | adjective | `FNO` (model) | ocean eddies | CP, Tucker and tensor-train weights | new |
| 10.4 | Aliasing in the activation | noun | `CNO` (model) | ocean eddies | anti-aliased activations, band-limited resizing, the CNO | new |

(nf-ch11)=
### 11 · Local and multiscale operators

**Level 2 · adjective.** Local, so that a front stays where it is.

**ELI5.** Long waves describe the whole basin well, but a sharp front between warm and cold water is local: it lives in one place and is thin. Wavelets are short waves that sit in one place, so they describe a front with a few numbers. A small stencil that looks only at neighbours is even more local, and it can be marched step by step.

**What it is.** The first notebook replaces the Fourier transform with a wavelet transform, in the wavelet neural operator, and adds attention in the wavelet domain, in the multiscale wavelet transformer, on sea surface temperature fronts. The second builds the local neural operator, a small convolutional core whose receptive field is chosen to match how far information travels in one step.

**The essence.** Global modes spread a sharp feature over the whole domain; wavelets and local stencils keep it where it is, at the cost of a reach that is no longer global.

**Objectives.** By the end of the chapter you can:

- build a wavelet neural operator and choose its wavelet and levels;
- build a local neural operator and match its receptive field to the physics;
- compare global, multiscale and local operators on sharp features.

**Symbols.** $\mathcal{W}$ is a discrete wavelet transform over $J_w$ levels. $r$ is the receptive radius of a local operator in grid points, and $c_{\max}$ the fastest signal speed.

**Key equations**

- A wavelet layer: $v_{\ell+1} = \sigma(\mat{W} v_\ell + \mathcal{W}^{-1}[\mat{R} \cdot \mathcal{W}[v_\ell]])$
- A local operator's reach: $r \ge c_{\max} \Delta t / \Delta x$, the distance information travels in one step

**Under the hood.** [`WNO`](xref:api#geonnax.operators.WNO) stacks [`WNOBlock`](xref:api#geonnax.operators.WNOBlock)s on [`WaveletConv`](xref:api#geonnax.layers.WaveletConv), with [`dwt`](xref:api#geonnax.layers.dwt) and [`idwt`](xref:api#geonnax.layers.idwt) underneath. [`MSWT`](xref:api#geonnax.operators.MSWT) attends with [`WaveletAttention`](xref:api#geonnax.layers.WaveletAttention) at each scale. [`LNO`](xref:api#geonnax.operators.LNO) marches a shallow CNO core, and [`cno_receptive_radius`](xref:api#geonnax.operators.cno_receptive_radius) gives its reach.

**Read more.** functax: [chapter 7](https://jejjohnson.github.io/functax/tutorials/#fx-ch7) on wavelets.

**Where it breaks.** Keeping only the lowest Fourier modes smooths a sharp front, and the error gathers along it. Wavelet and local operators keep the front where it is, but the price is reach: a local operator only sees as far as its receptive radius, so a signal that travels further in one step than that radius is missed.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 | Fronts are local | adjective | `WNO` (model) | sea surface temperature fronts | wavelet neural operators, wavelet attention | new |
| 11.2 | A stencil plus a spectrum | adjective | `LNO` (model) | ocean eddies | local neural operators, receptive radius | new |

(nf-ch12)=
### 12 · Operators on the sphere

**Level 2 · noun.** An operator on the globe.

**ELI5.** A flat map of the Earth stretches the poles into long lines. An operator that thinks the map is flat treats a storm near the pole as if it were enormous and wraps it wrongly. The waves that naturally fit on a ball, spherical harmonics, don't care where on the ball something is, so an operator built from them treats every place alike.

**What it is.** The first notebook trains a spherical Fourier neural operator on a rotating shallow-water planet, mixing channels degree by degree in spherical-harmonic space, and compares it with an FNO on the latitude–longitude array. The second uses needlets, wavelets on the sphere, for features that are local.

**The essence.** On the sphere the Fourier modes of a latitude–longitude grid are not the natural ones; spherical harmonics are, and an operator that mixes them degree by degree treats every rotation of the globe alike.

**Objectives.** By the end of the chapter you can:

- train an SFNO on a latitude–longitude grid and choose its band limit;
- say why an FNO on the same grid fails near the poles;
- use a spherical wavelet convolution for local features on the globe.

**Symbols.** $\hat{c}_{\ell m}$ are the spherical-harmonic coefficients of a field and $\mat{W}_\ell$, shape $(C, C)$, the weight of degree $\ell$. $n_{\mathrm{lat}}$ and $n_{\mathrm{lon}}$ are the grid sizes.

**Key equations**

- A spherical Fourier layer: $\hat{c} = \mathrm{SHT}(v)$, then $\hat{c}_{\ell m} \leftarrow \mat{W}_\ell \hat{c}_{\ell m}$, then $v \leftarrow \sigma(\mat{W} v + \mathrm{SHT}^{-1}(\hat{c}))$
- One weight per degree, shared over the orders $m$: the layer commutes with rotations of the sphere
- The grid must resolve the band limit: $n_{\mathrm{lat}} > L$ and $n_{\mathrm{lon}} > 2L$

**Under the hood.** [`SFNO`](xref:api#geonnax.operators.SFNO) is built by `SFNO.init(in_channels, out_channels, n_lat=..., n_lon=..., l_max=..., key=...)` from [`SphericalFNOBlock`](xref:api#geonnax.operators.SphericalFNOBlock)s and [`SphericalSpectralConv`](xref:api#geonnax.layers.SphericalSpectralConv), on `functax.transform.SphericalHarmonicTransform`. [`SphericalWaveletConv`](xref:api#geonnax.layers.SphericalWaveletConv) mixes channels per needlet scale. sesmax's shallow-water model makes the data.

**Read more.** The shallow-water model is in the simulation series, [chapter 5](https://jejjohnson.github.io/sesmax/tutorials/#pib-ch5). functax: [chapter 7](https://jejjohnson.github.io/functax/tutorials/#fx-ch7) on spherical-harmonic transforms.

**Where it breaks.** An FNO on a latitude–longitude array treats each row as the same length, so near the poles a small feature spans many columns and the operator sees it as large and stretched. Its error is highest at high latitudes and depends on where the feature sits; the SFNO, which mixes channels per spherical-harmonic degree, treats every position on the globe alike.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ | The globe has no corners | noun | `SFNO` (model) | global shallow water | the SFNO, one weight per degree | new |
| 12.2 | Local on the sphere | adjective | `SphericalWaveletConv` (structure) | global shallow water | needlets, spherical wavelet convolutions | new |

(nf-ch13)=
### 13 · Coasts, islands and swaths

**Level 2 · noun.** An operator on a domain with coasts, islands or a curved grid.

**ELI5.** The sea has coasts and islands, and a satellite's pixels follow its curved path, so neither fits in a neat rectangle. You can pour the data into a rectangle anyway and ignore the land, build waves that fit the basin's own shape, or learn to bend the basin into a rectangle. For a curved strip of pixels, you can just keep the strip and tell the network where each pixel really is.

**What it is.** The first notebook maps sea level in the western Mediterranean three ways: an FNO on a regridded box, a manifold operator in the basin's own Slepian basis, and a Geo-FNO that learns a map from the points to a periodic latent grid; it compares accuracy, parameters, cost and coastal error, with and without clouds. The second runs an FNO on a curved satellite swath in index space, with the physical coordinates as extra input channels, so nothing is regridded.

**The essence.** Irregular geometry has three routes (regrid, use the domain's own basis, or learn a chart), and a structured curved grid needs none of them: its index space is already a rectangle.

**Objectives.** By the end of the chapter you can:

- choose a route for a domain with coasts, islands or a changing point cloud;
- train a ManifoldNO in a fixed basis and a GeoFNO on point clouds;
- run an FNO on a curvilinear grid with coordinates as channels.

**Symbols.** $\vect{s}_i$ are the ocean points and $w_i$ their quadrature weights. $\phi_{\gvect{\theta}}$ is a learned map from the physical domain to the latent torus. $\gvect{\xi}$ is a position in index space and $\vect{s}(\gvect{\xi})$ its physical position.

**Key equations**

- A basis operator: $\hat{v} = \Phi^\top \mathrm{diag}(\vect{w}) v$, then $\hat{v}_k \leftarrow \mat{R}_k \hat{v}_k$, then $v \leftarrow \sigma(\mat{W} v + \Phi \hat{v})$
- Geo-FNO: $\mathcal{G}(a)(\vect{s}) = \mathcal{G}_{\mathrm{FNO}}(a \circ \phi_{\gvect{\theta}}^{-1})(\phi_{\gvect{\theta}}(\vect{s}))$
- Index space: $v_0(\gvect{\xi}) = P([a(\gvect{\xi}), \vect{s}(\gvect{\xi})])$, an ordinary FNO over $\gvect{\xi}$

**Under the hood.** [`ManifoldNO`](xref:api#geonnax.operators.ManifoldNO) runs on a frozen [`BasisTransform`](xref:api#geonnax.layers.BasisTransform) built once for the basin, here from functax's Slepian functions. [`GeoFNO`](xref:api#geonnax.operators.GeoFNO) learns its chart with [`LearnedDeformation`](xref:api#geonnax.operators.LearnedDeformation) and evaluates spectral convolutions at the points. [`FNO`](xref:api#geonnax.operators.FNO) handles the swath. The decision records are [irregular-geometry operators](../decisions/irregular-geometry-operators.md) and [the Geo-FNO latent measure](../decisions/geofno-latent-measure.md).

**Read more.** geonnax: [Mediterranean SSH, three ways](irregular_geometry.ipynb) and [FNO on curvilinear grids](../guides/irregular-geometry.md), which these two notebooks rework.

**Where it breaks.** The notebook this chapter reworks maps sea level one step ahead on the 1,657 ocean points of the western Mediterranean. In clear sky the regridded FNO reaches a relative error of 0.025 with 333,000 weights, the GeoFNO 0.032 with 387,000, and the Slepian ManifoldNO 0.053 with 16,000, against 0.091 for persistence. Within 0.3° of land the error per unit of signal is about twice its open-water value for all three routes, because water flows in from places none of them can see. The Slepian route is twenty times smaller but cannot go finer: a round trip through its 27 modes misses 29% of the input, and a basin that covers 0.12% of the sphere needs degree 150 to get even that many.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13.1 ★ | Three routes round a coast | adverb | `GeoFNO` (model) | Mediterranean sea level | regridding, ManifoldNO, GeoFNO | rework, [Mediterranean SSH, three ways](irregular_geometry.ipynb) |
| 13.2 | A curved swath without regridding | noun | `FNO` (model) | satellite swath | index space, coordinates as channels | rework, [FNO on curvilinear grids](../guides/irregular-geometry.md) |

(nf-part-7)=
## Part VII · Step forward in time

*What happens when the output is the next input?*

**What it is.** One chapter on rollouts. An operator trained to take one step is fed its own output, step after step; the chapter measures how the error grows and what it loses, trains on several steps at once, and adds memory with recurrent cells and attention.

**The essence.** One good step does not make a good rollout; small errors feed back, and an emulator that is trained only one step ahead usually loses its smallest scales first.

**Objectives.** By the end of the part you can:

- roll an operator forward and measure its error and its spectrum over time;
- train on several steps, through the unrolled model;
- build a recurrent or attention model for a sequence of fields.

(nf-ch14)=
### 14 · Rollouts

**Level 2 · verb.** Step it forward, a hundred times over.

**ELI5.** If you copy a drawing, then copy your copy, then copy that copy, the small details disappear first and mistakes pile up. An operator that forecasts one day at a time does the same when you feed it its own forecasts. You can train it on longer chains so it learns to correct itself, or give it a memory of the last few days.

**What it is.** The first notebook rolls a one-step FNO forward for many steps on the eddy data and measures the error and the energy at small scales at each step. The second trains on the error after several steps, backpropagating through the unrolled operator. The third scans a convolutional LSTM and a convolutional GRU over a sequence of rain radar images. The fourth puts windowed, linear and wavelet attention inside a U-Net for the same task.

**The essence.** A rollout compounds errors and smooths fields; training through several steps and checking the spectrum, not only the error, is how you catch it.

**Objectives.** By the end of the chapter you can:

- roll out an operator and plot its error and spectrum against lead time;
- train with a multi-step loss, and choose how many steps to unroll;
- run a recurrent cell over a sequence with `scan`;
- choose an attention layer for a field by its cost.

**Symbols.** $k$ is the lead time in steps and $K_r$ the number of steps unrolled in training. $\vect{h}_k$ and $\vect{c}_k$ are the hidden and cell fields of a recurrent cell.

**Key equations**

- A rollout: $\hat{u}_{k+1} = \mathcal{G}_{\gvect{\theta}}(\hat{u}_k)$, with $\hat{u}_0 = u_0$
- A multi-step loss: $\mathcal{L}(\gvect{\theta}) = \sum_{k=1}^{K_r} \Vert \hat{u}_k - u_k \Vert^2 / \Vert u_k \Vert^2$
- A convolutional LSTM: $\vect{c}_k = \vect{f}_k \odot \vect{c}_{k-1} + \vect{i}_k \odot \tanh(\mathcal{K} * [\vect{x}_k, \vect{h}_{k-1}])$, $\vect{h}_k = \vect{o}_k \odot \tanh(\vect{c}_k)$, with the gates $\vect{f}$, $\vect{i}$, $\vect{o}$ from convolutions too

**Under the hood.** [`FNO`](xref:api#geonnax.operators.FNO) is stepped with `jax.lax.scan`. [`ConvLSTMCell`](xref:api#geonnax.layers.ConvLSTMCell) and [`ConvGRUCell`](xref:api#geonnax.layers.ConvGRUCell) are run over time by [`scan_cell`](xref:api#geonnax.layers.scan_cell). [`WindowedAttention`](xref:api#geonnax.layers.WindowedAttention), [`LinearAttention`](xref:api#geonnax.layers.LinearAttention) and [`WaveletAttention`](xref:api#geonnax.layers.WaveletAttention) sit inside [`UNet`](xref:api#geonnax.backbones.UNet). integrix holds the checkpointing for gradients through long rollouts.

**Read more.** integrix: [chapter 14](https://jejjohnson.github.io/integrix/tutorials/#int-ch14) on gradients through time, which also puts a small network inside an ODE. The data assimilation series uses the recurrent cells in a learned solver, [chapter 22](https://jejjohnson.github.io/vardax/notebooks/tutorials/#da-ch22).

**Where it breaks.** An operator that is accurate one step ahead feeds its own small errors back in at every step, so the error grows with lead time, and because one-step training rewards smooth predictions, the smallest scales lose energy first. After a long rollout the eddies are too smooth and too weak, even while the first step looked excellent. Check the spectrum against lead time, not only the error after one step.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 14.1 ★ | One step is easy, a hundred are not | verb | `FNO` (model) | ocean eddies | rollouts, error growth, lost small scales | new |
| 14.2 | Train on the rollout | adverb | `FNO` (model) | ocean eddies | multi-step losses, unrolling | new |
| 14.3 | Memory in the network | noun | `scan_cell` (primitive) | rain radar nowcasting | ConvLSTM, ConvGRU, `scan_cell` | new |
| 14.4 | Attention over the field | noun | `WindowedAttention` (structure) | rain radar nowcasting | windowed, linear and wavelet attention | new |

(nf-part-8)=
## Part VIII · Know when the field is a guess

*Where should you not trust it?*

**What it is.** One chapter, which puts a distance-aware head on an operator. The rest of uncertainty for fields and operators, from Bayesian SIRENs to ensembles, is in [Know when you're guessing](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/).

**The essence.** An operator gives an answer for any input, including inputs unlike anything it was trained on; a head that measures distance in feature space can at least say so.

**Objectives.** By the end of the part you can:

- add spectral normalisation and a random-feature GP head to an operator;
- check whether its variance rises on inputs unlike the training data.

(nf-ch15)=
### 15 · Uncertainty heads

**Level 2 · noun phrase.** The answer with a sign of how far it is from the training data.

**ELI5.** An emulator trained on calm seas will still forecast a storm, with the same confidence. If you make sure that inputs that look different stay far apart inside the network, and put a last layer on top that grows unsure far from anything it saw, the emulator can at least raise its hand.

**What it is.** One notebook wraps the layers of an operator in spectral normalisation, so distances in the input survive into the features, and replaces its readout with a random-feature Gaussian process. It then feeds the operator fields from another regime and checks whether the predicted variance rises, and whether it tracks the error.

**The essence.** Distance awareness needs two parts: a body that keeps distances (spectral normalisation) and a head that turns distance into variance (a GP on random features).

**Objectives.** By the end of the chapter you can:

- build an SNGP head on an operator;
- test its variance on inputs from another regime, against the error.

**Symbols.** $\gvect{\phi}(a)$, shape $(D_\phi,)$, are the features of input $a$. $c$ bounds the Lipschitz constant of each layer. $\gmat{\Lambda}$ is the precision of the head's weights.

**Key equations**

- Spectral normalisation: $\mat{W} \leftarrow c \mat{W} / \max(c, \Vert \mat{W} \Vert_2)$
- The predictive variance of the head: $\mathrm{Var}[u \mid a] = \gvect{\phi}(a)^\top \gmat{\Lambda}^{-1} \gvect{\phi}(a)$

**Under the hood.** [`SpectralNormalization`](xref:api#geonnax.layers.SpectralNormalization) wraps a layer and returns the new module with each call. [`RandomFeatureGaussianProcess`](xref:api#geonnax.uncertainty.RandomFeatureGaussianProcess) is the head and [`LaplaceRandomFeatureCovariance`](xref:api#geonnax.uncertainty.LaplaceRandomFeatureCovariance) its precision.

**Read more.** The same head on a small network is in [chapter 8 of the uncertainty series](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/#bnn-ch8), and Bayesian fields in [chapter 10](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/#bnn-ch10).

**Where it breaks.** Distance awareness only works if the body keeps distances. Without spectral normalisation an operator can map an input from another regime close to the training features, and the GP head then reports a small variance exactly where the error is large. Even with it, a larger variance says the input is unusual, not how large the error is.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 15.1 | Distance-aware heads on an operator | noun phrase | `RandomFeatureGaussianProcess` (model) | ocean eddies | spectral normalisation, an SNGP head | new |

(nf-part-9)=
## Part IX · Put it to work

*Does it beat the method people use today?*

**What it is.** Two problems that use the whole series. The first maps sea level from altimeter tracks with a neural field and with the operators of chapter 13, against optimal interpolation, the method behind today's operational maps. The second builds an eddy emulator that runs for a season and measures the energy it loses.

**The essence.** A neural field or an operator earns its place by beating the method already in use on the same data, scored where it matters, and both still fail in ways the earlier chapters predict.

**Objectives.** By the end of the part you can:

- run a neural field and an operator against optimal interpolation on the same tracks;
- build and judge an emulator over a long rollout.

(nf-ch16)=
### 16 · Capstones

**Level 1 · sentence.** Sea level from tracks, and an emulator that lasts a season.

**ELI5.** You have learned many tools. Now try them on two real jobs: draw the height of the sea from the lines a satellite measured, and forecast the swirls of an ocean for a whole season. For each job, there is already a method people trust, and the new tools have to beat it.

**What it is.** The first notebook fits a SIREN with spherical-harmonic and cyclic time features directly to along-track sea level, scores it on held-out tracks against optimal interpolation and against the three routes of chapter 13, and shows where each one wins. The second trains an FNO on the quasi-geostrophic ocean with a multi-step loss, rolls it forward for a season, and compares its energy spectrum and its eddy statistics with the model.

**The essence.** Score a learned method against the incumbent, on held-out data, by distance to the observations and by scale, and report where it loses.

**Objectives.** By the end of the chapter you can:

- set up a fair comparison against optimal interpolation;
- score a map by held-out error, by distance to the tracks and by its spectrum;
- judge an emulator by its statistics over a long run, not by its first step.

**Symbols.** $d(\vect{s})$ is the distance from $\vect{s}$ to the nearest track. $\kappa$ is the covariance of optimal interpolation and $\sigma_\epsilon^2$ the noise variance.

**Key equations**

- Optimal interpolation: $\hat{x}(\vect{s}) = \kappa(\vect{s}, \mat{S})(\mat{K} + \sigma_\epsilon^2 \mat{I})^{-1} \vect{y}$, with $\mat{K} = \kappa(\mat{S}, \mat{S})$ over the $N$ observed points $\mat{S}$
- The score by distance: the RMSE in bins of $d(\vect{s})$
- An emulator's energy spectrum after $k$ steps, $E_{\hat{u}_k}(\kappa_w) / E_{u_k}(\kappa_w)$ at each wavenumber $\kappa_w$

**Under the hood.** [`SIREN`](xref:api#geonnax.fields.SIREN), [`SphericalHarmonicEncoder`](xref:api#geonnax.encoders.SphericalHarmonicEncoder) and [`CyclicEncoder`](xref:api#geonnax.encoders.CyclicEncoder) make the field and [`FNO`](xref:api#geonnax.operators.FNO) the emulator. kernellib or pyrox-gp provides optimal interpolation, and diagnostix the spectra and scores.

**Read more.** functax: [chapter 6](https://jejjohnson.github.io/functax/tutorials/#fx-ch6), the same tracks mapped with a basis and a roughness penalty. The emulator inside assimilation is in the data assimilation series, [chapter 20](https://jejjohnson.github.io/vardax/notebooks/tutorials/#da-ch20).

**Where it breaks.** Close to the tracks a neural field can match optimal interpolation, but in the gaps between tracks it has no covariance to fall back on: it extrapolates with whatever frequencies it learned, and its error there can exceed that of optimal interpolation. Score both by distance to the nearest track, not only by one held-out number.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 16.1 ★ | Sea level from tracks | sentence | `SIREN` (model) | along-track sea level | a neural field against operators and optimal interpolation | new, [geonnax#135](https://github.com/jejjohnson/geonnax/issues/135) |
| 16.2 | An eddy emulator for one season | sentence | `FNO` (model) | ocean eddies | long rollouts, energy spectra, eddy statistics | new |

## What this page leaves out

Some subjects are close to this one and are taught elsewhere, or not yet.

- Interpolation, bases, transforms, quadrature and the derivatives of a field are in [Between the samples](https://jejjohnson.github.io/functax/tutorials/).
- Error bars on fields and networks (Bayesian SIRENs, the Bayesian neural field, ensembles, Laplace) are in [Know when you're guessing](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/).
- A neural field as the control of 4D-Var, and learned solvers, are in the [data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/) ([chapter 10](https://jejjohnson.github.io/vardax/notebooks/tutorials/#da-ch10) and [chapter 22](https://jejjohnson.github.io/vardax/notebooks/tutorials/#da-ch22)).
- Neural ODEs and gradients through a solver are in [Add it up](https://jejjohnson.github.io/integrix/tutorials/) ([chapter 14](https://jejjohnson.github.io/integrix/tutorials/#int-ch14)).
- Plume detection and segmentation with a U-Net are in the [methane series](https://jejjohnson.github.io/plumax/tutorials/) ([chapter 16](https://jejjohnson.github.io/plumax/tutorials/#ftm-ch16) and [chapter 17](https://jejjohnson.github.io/plumax/tutorials/#ftm-ch17)); the detection and instance-segmentation heads they need are [geonnax#224](https://github.com/jejjohnson/geonnax/issues/224) and [geonnax#225](https://github.com/jejjohnson/geonnax/issues/225).
- NeRF, volume rendering and 3D scenes are not in this series: they are not about geoscience fields.
- Neural fields as a compression format are not in this series either; the stack's [review of neural fields](https://github.com/jejjohnson/geostack/blob/main/docs/reports/18_neural_fields.md) found that error-bounded compressors such as SZ3 still win there.

(nf-build-list)=
## What has to be built first

Four notebooks carry a ⚒, and none of them is on the core path. Each one already has an issue.

| For | What is missing | Issue |
| --- | --- | --- |
| 5.3 | a local implicit decoder that reads a latent grid at any point | [geonnax#139](https://github.com/jejjohnson/geonnax/issues/139) |
| 6.4 | a multiresolution feature grid on HEALPix pixels | [geonnax#141](https://github.com/jejjohnson/geonnax/issues/141) |
| 8.3 | a latent table for auto-decoding, and shift modulation | [geonnax#138](https://github.com/jejjohnson/geonnax/issues/138) |
| 8.5 | FourierNet and GaborNet inside `ConditionedINR` | [geonnax#137](https://github.com/jejjohnson/geonnax/issues/137) |

(nf-written)=
## Where the written pages go

The sidebar follows these contents: every notebook sits under the part and chapter it covers, with the number of its row, and a chapter without a notebook yet is only listed here. The guides stay under Guides.

The series takes over the pages below.

| Written page | Goes into |
| --- | --- |
| [Map methane around the globe](../guides/methane.md) | 6.2, 7.2 |
| [Mediterranean SSH, three ways](irregular_geometry.ipynb) | 13.1 |
| [FNO on curvilinear grids](../guides/irregular-geometry.md) | 13.2 |
