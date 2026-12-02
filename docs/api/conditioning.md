# Conditioning

Neural fields whose layers are changed by a context or latent code: `ConditionedINR` puts a conditioner after each layer of an inner network such as a SIREN, and `HyperSIREN` builds a `GeneratedSiren` whose layers a hypernetwork generates, each starting at its SIREN layer's initial variance.

The conditioners themselves (`AbstractConditioner`, `ConcatConditioner`, `AffineModulation` for FiLM, and `HyperLinear`) live in [`gauss_flows_maps.conditioning`](https://github.com/jejjohnson/gauss_flows/tree/main/packages/gauss-flows-maps), which geonnax depends on; pass one of their classes as `conditioner_cls` to `ConditionedINR.init`. `AffineModulation` and `ConcatConditioner` start as the identity for every context, so a `ConditionedINR` starts as its inner network; `ConditionedINR.init` forwards `readout_scale` or `init="default"` to them to start from a context-dependent field.

## Conditioned networks

::: geonnax.conditioning.ConditionedINR

::: geonnax.conditioning.GeneratedSiren

::: geonnax.conditioning.HyperSIREN
