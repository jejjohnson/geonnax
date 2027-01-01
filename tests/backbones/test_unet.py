"""Shape, batching, and gradient tests for the geonnax U-Net surface."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import geonnax
from geonnax.backbones import NestedResidualUNet, Stage, UNet, XUNet
from geonnax.layers import (
    Attention,
    Block,
    ConvNeXtBlock,
    Downsample,
    GlobalResponseNorm,
    LinearAttention,
    ResnetBlock,
    SqueezeExcitation,
    StandardizedConv,
    Upsample,
)


KEY = jr.PRNGKey(0)


# ---- reusable layers --------------------------------------------------------


def test_standardized_conv_shapes_and_toggle():
    plain = StandardizedConv.init(2, 3, 4, 3, key=KEY, padding=1, standardize=False)
    ws = StandardizedConv.init(2, 3, 4, 3, key=KEY, padding=1, standardize=True)
    x = jnp.ones((3, 8, 8))
    assert plain(x).shape == (4, 8, 8)
    assert ws(x).shape == (4, 8, 8)
    # Standardization changes the effective weights, hence the output.
    assert not jnp.allclose(plain(x), ws(x))


@pytest.mark.parametrize("groups", [1, 4])
def test_standardized_conv_filters_have_zero_mean_and_unit_norm(groups):
    # A filter of n weights with mean 0 and variance 1/n has Σ Ŵ² = 1, so it keeps
    # the scale of its input whatever its fan-in (without the 1/n, Σ Ŵ² = n).
    c_in, kernel = 64, 3
    conv = StandardizedConv.init(
        1, c_in, 8, kernel, key=KEY, groups=groups, use_bias=False, standardize=True
    )
    # Convolving every unit impulse reads the effective weights back out.
    impulses = jnp.eye(c_in * kernel).reshape(-1, c_in, kernel)
    w = jax.vmap(conv)(impulses)[..., 0]
    # ε = 1e-5 against a raw variance of 1/(3n) lowers the norm by 3nε < 1 %.
    assert jnp.allclose(jnp.sum(w**2, axis=0), 1.0, atol=1e-2)
    assert jnp.allclose(jnp.sum(w, axis=0), 0.0, atol=1e-5)


def test_downsample_upsample_roundtrip_shapes():
    down = Downsample.init(4, 8, 2, key=KEY)
    up = Upsample.init(8, 4, 2, key=KEY)
    x = jnp.ones((4, 16, 16))
    d = down(x)
    assert d.shape == (8, 8, 8)
    u = up(d)
    assert u.shape == (4, 16, 16)


@pytest.mark.parametrize("nd", [1, 2, 3])
def test_downsample_halves_each_dim(nd):
    down = Downsample.init(2, 2, nd, key=KEY)
    x = jnp.ones((2,) + (8,) * nd)
    assert down(x).shape == (2,) + (4,) * nd


def test_global_response_norm_identity_at_init():
    grn = GlobalResponseNorm.init(4, 2)
    x = jr.normal(KEY, (4, 6, 6))
    # gamma/beta init to zero -> GRN is the identity transform.
    assert jnp.allclose(grn(x), x)


def test_squeeze_excitation_gates_channels():
    se = SqueezeExcitation.init(8, 2, key=KEY)
    x = jr.normal(KEY, (8, 5, 5))
    out = se(x)
    assert out.shape == x.shape


@pytest.mark.slow
def test_block_and_resnet_block():
    blk = Block.init(3, 6, 2, key=KEY)
    assert blk(jnp.ones((3, 8, 8))).shape == (6, 8, 8)
    rb = ResnetBlock.init(3, 6, 2, key=KEY)
    assert rb(jnp.ones((3, 8, 8))).shape == (6, 8, 8)


def test_convnext_block():
    cb = ConvNeXtBlock.init(4, 8, 2, key=KEY)
    assert cb(jnp.ones((4, 8, 8))).shape == (8, 8, 8)


@pytest.mark.parametrize("attn_cls", [Attention, LinearAttention])
def test_attention_preserves_shape(attn_cls):
    attn = attn_cls.init(16, 2, key=KEY, heads=2, dim_head=8)
    x = jr.normal(KEY, (16, 8, 8))
    assert attn(x).shape == x.shape


# ---- nested residual u-net --------------------------------------------------


@pytest.mark.slow
def test_nested_residual_unet_preserves_shape():
    nru = NestedResidualUNet.init(8, 2, 2, key=KEY)
    x = jnp.ones((8, 16, 16))
    assert nru(x).shape == x.shape


def test_nested_residual_unet_rejects_zero_depth():
    with pytest.raises(ValueError, match="depth must be >= 1"):
        NestedResidualUNet.init(8, 0, 2, key=KEY)


# ---- full u-net -------------------------------------------------------------


@pytest.mark.slow
def test_unet_default_preserves_spatial_shape():
    model = UNet.init(16, key=KEY, channels=3, dim_mults=(1, 2, 4))
    x = jnp.ones((3, 32, 32))
    assert model(x).shape == (3, 32, 32)


@pytest.mark.slow
@pytest.mark.parametrize("block_type", ["resnet", "convnext"])
def test_unet_default_output_scale_at_init(block_type):
    # Unit-variance input must give an output of order one. Before the fan-in
    # scaling of `StandardizedConv`, this U-Net gave outputs above 1e4.
    model = UNet.init(
        8, key=KEY, num_spatial_dims=1, dim_mults=(1, 2), block_type=block_type
    )
    out = eqx.filter_jit(model)(jr.normal(jr.PRNGKey(1), (1, 64)))
    assert 0.1 < jnp.std(out) < 10.0


@pytest.mark.slow
def test_unet_separate_out_channels():
    model = UNet.init(8, key=KEY, channels=2, out_channels=5, dim_mults=(1, 2))
    assert model(jnp.ones((2, 16, 16))).shape == (5, 16, 16)


@pytest.mark.integration
def test_unet_vmaps_over_batch():
    model = UNet.init(8, key=KEY, channels=1, dim_mults=(1, 2))
    out = jax.vmap(model)(jnp.ones((4, 1, 16, 16)))
    assert out.shape == (4, 1, 16, 16)


@pytest.mark.slow
@pytest.mark.parametrize("block_type", ["resnet", "convnext"])
def test_unet_block_types(block_type):
    model = UNet.init(8, key=KEY, channels=2, dim_mults=(1, 2), block_type=block_type)
    assert model(jnp.ones((2, 16, 16))).shape == (2, 16, 16)


@pytest.mark.slow
def test_unet_nested_stages():
    model = UNet.init(
        8, key=KEY, channels=2, dim_mults=(1, 2), nested_unet_depths=(2, 1)
    )
    assert model(jnp.ones((2, 16, 16))).shape == (2, 16, 16)


@pytest.mark.slow
def test_unet_without_consolidation():
    model = UNet.init(
        8, key=KEY, channels=2, dim_mults=(1, 2), consolidate_upsample_fmaps=False
    )
    assert model(jnp.ones((2, 16, 16))).shape == (2, 16, 16)


@pytest.mark.slow
@pytest.mark.parametrize("nd", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
def test_unet_dimension_flexible(nd):
    model = UNet.init(8, key=KEY, channels=2, num_spatial_dims=nd, dim_mults=(1, 2))
    x = jnp.ones((2,) + (16,) * nd)
    assert model(x).shape == x.shape


@pytest.mark.slow
def test_unet_single_stage():
    # len(dim_mults) == 1 exercises the minimum key allocation.
    model = UNet.init(8, key=KEY, channels=2, dim_mults=(1,))
    assert model(jnp.ones((2, 16, 16))).shape == (2, 16, 16)


def test_unet_rejects_unknown_block_type():
    with pytest.raises(ValueError, match="block_type must be"):
        UNet.init(8, key=KEY, dim_mults=(1, 2), block_type="convnxt")


def test_unet_rejects_empty_dim_mults():
    with pytest.raises(ValueError, match="dim_mults must be non-empty"):
        UNet.init(8, key=KEY, dim_mults=())


def test_unet_rejects_mismatched_nested_depths():
    with pytest.raises(ValueError, match="nested_unet_depths must match"):
        UNet.init(8, key=KEY, dim_mults=(1, 2), nested_unet_depths=(1, 1, 1))


@pytest.mark.integration
def test_unet_is_jittable_and_differentiable():
    model = UNet.init(8, key=KEY, channels=2, dim_mults=(1, 2))
    x = jnp.ones((2, 16, 16))
    assert eqx.filter_jit(model)(x).shape == (2, 16, 16)

    def loss(m, x):
        return jnp.mean(m(x) ** 2)

    grads = eqx.filter_grad(loss)(model, x)
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    assert leaves
    assert all(jnp.isfinite(g).all() for g in leaves)


def test_xunet_alias_and_public_exports():
    assert XUNet is UNet
    assert geonnax.UNet is UNet
    assert isinstance(
        Stage.init(
            4,
            4,
            2,
            0,
            "resnet",
            key=KEY,
            groups=8,
            weight_standardize=False,
            squeeze_excite=True,
        ),
        Stage,
    )
    assert hasattr(geonnax, "layers")
    assert hasattr(geonnax, "backbones")
