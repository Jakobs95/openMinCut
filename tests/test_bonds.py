"""Unit tests for the bond analysis (docs/METHOD.md, section 4)."""

import itertools

import numpy as np
import pytest
from scipy import ndimage

from openmincut import synthetic as syn
from openmincut.bonds import find_bonds
from openmincut.certificate import verify
from openmincut.weights import OFFSETS

from .oracles import bond_costs, networkx_oracle


def cut_cost(solid, cut) -> int:
    zero = np.zeros((*solid.shape, len(OFFSETS)), dtype=np.int8)
    return verify(solid, zero, cut).cut_cost


def test_no_cut_no_bonds():
    solid = np.ones((4, 4, 4), dtype=bool)
    bonds = find_bonds(solid, np.zeros_like(solid))
    assert bonds.count == 0 and bonds.total == 0


def test_corner_contact_is_one_bond():
    case = syn.corner_contact(2, 1)
    cut = np.zeros_like(case.solid)
    cut[:2] = case.solid[:2]
    bonds = find_bonds(case.solid, cut)
    assert bonds.count == 1 and tuple(bonds.costs) == (syn.W_CORNER,)


def test_both_ends_of_a_cut_edge_belong_to_the_bond():
    """Two feet two voxels apart, joined only through one apex voxel above them: one bond.

    Only the edges (1, 1, 0) and (1, -1, 0) exist, 36 each. The feet are not 26-neighbours, so
    they belong to the same bond only if the apex, the other end of both cut edges, is counted.
    """
    solid = np.zeros((2, 3, 1), dtype=bool)
    solid[0, 0, 0] = solid[0, 2, 0] = solid[1, 1, 0] = True
    cut = np.zeros_like(solid)
    cut[0] = solid[0]
    bonds = find_bonds(solid, cut, return_labels=True)
    assert tuple(bonds.costs) == (2 * syn.W_EDGE,)
    assert np.all(bonds.labels[solid] == 1)


def test_separate_columns_are_separate_bonds_and_touching_ones_merge():
    separate = syn.columns(4, [(2, 2), (1, 1)])
    cut = np.zeros_like(separate.solid)
    cut[:2] = separate.solid[:2]
    assert find_bonds(separate.solid, cut).count == 2
    touching = separate.solid.copy()
    touching[:, 2, 3] = True  # diagonal neighbour of the 2 x 2 column at (2, 2)
    cut = np.zeros_like(touching)
    cut[:2] = touching[:2]
    assert find_bonds(touching, cut).count == 1


@pytest.mark.parametrize("seed", range(20))
def test_bond_costs_add_up_to_the_cut_cost(seed):
    rng = np.random.default_rng(seed)
    solid = rng.random((6, 7, 8)) < 0.6
    cut = solid & (rng.random(solid.shape) < 0.5)
    cut[0] = solid[0]
    cut[-1] = False
    assert find_bonds(solid, cut).total == cut_cost(solid, cut)


def test_cut_outside_the_solid_is_ignored():
    solid = np.zeros((4, 3, 3), dtype=bool)
    solid[:, 1, 1] = True
    cut = np.zeros_like(solid)
    cut[:2] = True  # includes void voxels
    assert tuple(find_bonds(solid, cut).costs) == (syn.W_FACE,)


@pytest.mark.parametrize("seed", range(5))
def test_bonds_are_invariant_under_flips_and_permutations(seed):
    rng = np.random.default_rng(100 + seed)
    solid = rng.random((5, 6, 7)) < 0.55
    cut = solid & (rng.random(solid.shape) < 0.5)
    reference = tuple(find_bonds(solid, cut).costs)
    for perm in itertools.permutations(range(3)):
        for flip in itertools.product((False, True), repeat=3):
            axes = [a for a, f in enumerate(flip) if f]
            t_solid = np.flip(solid, axes).transpose(perm)
            t_cut = np.flip(cut, axes).transpose(perm)
            assert tuple(find_bonds(t_solid, t_cut).costs) == reference


# --- the independent bond oracle (tests/oracles.py, O4) ----------------------------------------


def smoothed_volume(seed: int, shape=(7, 6, 6)) -> np.ndarray:
    """Alternately white noise and Gaussian-smoothed noise (blobs, necks) of 40 to 75 % solid."""
    rng = np.random.default_rng(seed)
    noise = rng.random(shape)
    if seed % 2:
        noise = ndimage.gaussian_filter(noise, sigma=rng.uniform(0.6, 1.4))
    return noise <= np.quantile(noise, rng.uniform(0.4, 0.75))


def assert_bonds_match_oracle(solid, cut):
    bonds = find_bonds(solid, cut)
    expected = bond_costs(solid, cut)
    assert bonds.count == len(expected)
    assert bonds.costs.tolist() == expected


@pytest.mark.parametrize("seed", range(24))
def test_bonds_of_canonical_cuts_match_the_oracle_on_all_axes(seed):
    volume = smoothed_volume(seed)
    for axis in range(3):
        solid = np.moveaxis(volume, axis, 0)
        _, _, s_min, s_max = networkx_oracle(solid)
        for cut in (s_min, s_max):
            assert_bonds_match_oracle(solid, cut)


@pytest.mark.parametrize("seed", range(30))
def test_bonds_of_arbitrary_cuts_match_the_oracle(seed):
    """Random cuts have many bonds, some of which touch or merge diagonally."""
    solid = smoothed_volume(500 + seed, shape=(7, 8, 9))
    cut = solid & (np.random.default_rng(seed).random(solid.shape) < 0.5)
    assert_bonds_match_oracle(solid, cut)
