"""`trainable_filter`: what an optimiser with weight decay may touch."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from functax.transform import SphericalHarmonicTransform, SphericalWaveletTransform

from geonnax.encoders import GaussianFourierEncoder
from geonnax.layers import BasisTransform, SpectralNormalization, trainable_filter
from geonnax.operators import SFNO, LearnedDeformation
from geonnax.uncertainty import RandomFeatureGaussianProcess


KEY = jr.key(0)


def _decay_step(params):
    """One step of decoupled weight decay with a zero gradient, ``θ ← 0.9 θ``."""
    return jax.tree.map(lambda p: 0.9 * p, params)


def _step(model):
    params, frozen = eqx.partition(model, trainable_filter(model))
    return eqx.combine(_decay_step(params), frozen)


def _sht():
    return SphericalHarmonicTransform.init(6, 12, 4)


@pytest.mark.parametrize(
    ("model", "fixed"),
    [
        (_sht(), ("synth", "analy")),
        (SphericalWaveletTransform.init(_sht()), ("filters", "sht.synth")),
        (
            BasisTransform.from_matrix(jnp.eye(5)[:, :3], jnp.ones(5)),
            ("analysis", "synthesis"),
        ),
        (GaussianFourierEncoder.init(2, 4, sigma=1.0, key=KEY), ("B",)),
        (
            SpectralNormalization.init(eqx.nn.Linear(4, 3, key=KEY), key=KEY),
            ("u", "v"),
        ),
        (
            RandomFeatureGaussianProcess.init(3, 8, 2, key=KEY),
            ("W", "bias", "covariance.precision"),
        ),
        (
            LearnedDeformation.init((0.0, 0.0), (1.0, 1.0), kind="mlp", key=KEY),
            ("lower", "scale", "frequencies"),
        ),
        (
            SFNO.init(1, 1, key=KEY, n_lat=6, n_lon=12, l_max=4, n_layers=1),
            ("sht.synth", "sht.analy"),
        ),
    ],
    ids=lambda case: type(case).__name__ if isinstance(case, eqx.Module) else "",
)
def test_weight_decay_leaves_the_tables_alone(model, fixed):
    stepped = _step(model)
    for name in fixed:
        before, after = model, stepped
        for part in name.split("."):
            before, after = getattr(before, part), getattr(after, part)
        assert before is not None
        assert jnp.array_equal(before, after), name


def test_parameters_are_trained_inside_containers():
    encoder = GaussianFourierEncoder.init(2, 4, sigma=1.0, key=KEY)
    head = eqx.nn.Linear(8, 1, key=KEY)
    model = {"encoder": [encoder], "head": head, "steps": jnp.array(3), "name": "f"}
    spec = trainable_filter(model)
    assert spec["head"].weight is True
    assert spec["encoder"][0].B is False
    assert spec["steps"] is False
    assert spec["name"] is False
    stepped = _step(model)
    assert jnp.allclose(stepped["head"].weight, 0.9 * head.weight)
