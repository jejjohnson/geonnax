"""Fixtures shared by the whole suite."""

import jax
import pytest


@pytest.fixture(autouse=True, scope="module")
def _release_compiled_code():
    """Free JAX's compiled code after each module.

    Compiled functions stay in memory for the life of the process, so without this
    each pytest-xdist worker grows to about 3.5 GB over the slow tests, and four of
    them fill a 16 GB CI runner.
    """
    yield
    jax.clear_caches()
