"""The three oracles agree with each other on random volumes (VERIFICATION.md section 2)."""

import numpy as np
import pytest

from openmincut import weights as package

from . import oracles
from .oracles import _HALF_NEIGHBOURHOOD, brute_force, networkx_oracle, pymaxflow_cost


def random_volume(seed: int, max_shape=(4, 3, 3)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shape = tuple(
        int(rng.integers(lo, hi + 1)) for lo, hi in zip((2, 1, 1), max_shape, strict=True)
    )
    return rng.random(shape) < rng.uniform(0.3, 0.95)


@pytest.mark.parametrize("seed", range(60))
def test_all_oracles_agree_on_tiny_volumes(seed):
    solid = random_volume(seed)
    cost, s_min, s_max = brute_force(solid)
    nx_cost, _, nx_min, nx_max = networkx_oracle(solid)
    assert cost == nx_cost == pymaxflow_cost(solid)
    np.testing.assert_array_equal(s_min, nx_min)
    np.testing.assert_array_equal(s_max, nx_max)


@pytest.mark.parametrize("seed", range(20))
def test_networkx_and_pymaxflow_agree_on_small_volumes(seed):
    solid = random_volume(1000 + seed, max_shape=(9, 8, 8))
    assert networkx_oracle(solid)[0] == pymaxflow_cost(solid)


def test_oracle_constants_equal_the_package_constants():
    """The oracles write out the weights and the 13 offsets (in the package's order)."""
    assert oracles.WEIGHT_BY_CLASS == package.WEIGHT_BY_CLASS
    np.testing.assert_array_equal(oracles.OFFSETS, package.OFFSETS)
    for offset, weight in zip(oracles.OFFSETS, package.WEIGHTS, strict=True):
        assert oracles.WEIGHT_BY_CLASS[int(np.count_nonzero(offset))] == weight


def test_package_offsets_match_the_oracle_neighbourhood():
    """The package's OFFSETS hold each pair ±d of 26-neighbours once, with the oracle's weight."""
    pairs = {}
    for offset, weight in zip(package.OFFSETS, package.WEIGHTS, strict=True):
        d = tuple(int(x) for x in offset)
        pairs[max(d, tuple(-x for x in d))] = int(weight)
    assert len(pairs) == len(package.OFFSETS)
    expected = {d: oracles.WEIGHT_BY_CLASS[int(np.count_nonzero(d))] for d in _HALF_NEIGHBOURHOOD}
    assert pairs == expected


def test_brute_force_refuses_large_inputs():
    with pytest.raises(ValueError):
        brute_force(np.ones((4, 4, 4), dtype=bool))
