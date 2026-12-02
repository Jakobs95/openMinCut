"""Catalogue self-consistency: the closed forms against independent oracles (VERIFICATION.md 1)."""

import numpy as np
import pytest
from scipy import ndimage

from openmincut import min_cut
from openmincut import synthetic as syn
from openmincut.bonds import find_bonds

from .oracles import brute_force, networkx_oracle, pymaxflow_cost

TINY = syn.catalogue("tiny")
SMALL = syn.catalogue("small")
LARGE = syn.catalogue("large")


def case_id(case: syn.Case) -> str:
    return f"{case.id}-{'x'.join(str(n) for n in case.solid.shape)}"


def free_voxels(case: syn.Case) -> int:
    return int(case.solid[1:-1].sum())


ALL_IDS = {f"T{i}" for i in range(1, 23)} - {"T12"}  # T12 = transformations (test_solver)


def test_prism_cost_examples():
    examples = {(1, 1): 63, (1, 2): 198, (2, 2): 652, (3, 3): 1879}
    assert {size: syn.prism_cost(*size) for size in examples} == examples


@pytest.mark.parametrize(("a", "b"), [(1, 1), (1, 5), (2, 3), (4, 4), (7, 2)])
def test_footprint_cost_of_a_rectangle_is_the_prism_cost(a, b):
    footprint = np.zeros((a + 3, b + 2), dtype=bool)
    footprint[1 : a + 1, 1 : b + 1] = True
    assert syn.footprint_cost(footprint) == syn.prism_cost(a, b)
    assert syn.footprint_bond_costs(footprint) == (syn.prism_cost(a, b),)


def test_footprint_bonds_split_by_8_connectivity():
    footprint = np.zeros((6, 6), dtype=bool)
    footprint[1, 1] = footprint[2, 2] = True  # diagonal neighbours: one component
    footprint[1, 4] = True  # separate
    # the diagonal pair: 2 face edges plus the corner edges (1, 1, 1) and (1, -1, -1)
    assert syn.footprint_bond_costs(footprint) == (2 * 63 + 2 * 28, 63)
    assert syn.footprint_cost(footprint) == 245


def test_catalogue_covers_all_exact_cases():
    assert {case.id for case in SMALL} == ALL_IDS


@pytest.mark.parametrize("case", TINY + SMALL, ids=case_id)
def test_case_matches_networkx(case):
    cost, _, s_min, s_max = networkx_oracle(case.solid)
    assert cost == case.cost
    assert tuple(find_bonds(case.solid, s_min).costs) == case.bond_costs
    assert tuple(find_bonds(case.solid, s_max).costs) == case.expected_max


BRUTE = TINY + [c for c in SMALL if free_voxels(c) <= 22]


@pytest.mark.parametrize("case", BRUTE, ids=case_id)
def test_case_matches_brute_force(case):
    cost, s_min, s_max = brute_force(case.solid)
    assert cost == case.cost
    assert tuple(find_bonds(case.solid, s_min).costs) == case.bond_costs
    assert tuple(find_bonds(case.solid, s_max).costs) == case.expected_max


def test_brute_force_covers_every_closed_form():
    # T11, T14 and T17 need more voxels than enumeration allows; networkx covers them.
    assert {c.id for c in BRUTE} == ALL_IDS - {"T11", "T14", "T17"}


@pytest.mark.parametrize("case", LARGE, ids=case_id)
def test_large_case_matches_pymaxflow(case):
    assert pymaxflow_cost(case.solid) == case.cost


@pytest.mark.parametrize("case", TINY + SMALL + LARGE, ids=case_id)
def test_lateral_costs(case):
    for axis, expected in zip((1, 2), case.lateral_costs, strict=True):
        if expected is not None:
            assert pymaxflow_cost(np.moveaxis(case.solid, axis, 0)) == expected


@pytest.mark.parametrize("case", TINY + SMALL, ids=case_id)
def test_lateral_bonds_match_networkx(case):
    for axis, expected in zip((1, 2), case.lateral_bonds, strict=True):
        if expected is None:
            continue
        solid = np.moveaxis(case.solid, axis, 0)
        _, _, s_min, s_max = networkx_oracle(solid)
        assert tuple(find_bonds(solid, s_min).costs) == expected
        assert tuple(find_bonds(solid, s_max).costs) == expected


@pytest.mark.parametrize("a", [2, 3, 5, 8])
def test_shifted_column_formula_at_several_sizes(a):
    case = syn.shifted_column(a)
    assert pymaxflow_cost(case.solid) == case.cost


@pytest.mark.parametrize("make", [syn.sintered_grains, syn.open_foam, syn.fibre_mat])
@pytest.mark.parametrize("shape", [24, (30, 24, 18)], ids=["cube", "box"])
def test_random_microstructures_are_one_reproducible_piece(make, shape):
    solid = make(shape, seed=1)
    assert solid.shape == ((24,) * 3 if shape == 24 else shape)
    np.testing.assert_array_equal(solid, make(shape, seed=1))
    assert ndimage.label(solid, structure=np.ones((3, 3, 3)))[1] == 1
    assert 0.02 < solid.mean() < 0.5  # the fibre mat is dense at this small size


@pytest.mark.parametrize("make", [syn.sintered_grains, syn.open_foam, syn.fibre_mat])
def test_a_cube_given_as_a_shape_is_the_same_cube(make):
    np.testing.assert_array_equal(make(20, seed=2), make((20, 20, 20), seed=2))


@pytest.mark.parametrize(
    ("make", "seed", "demo", "box"),
    [
        (syn.sintered_grains, 5, 155215, 4064),
        (syn.open_foam, 4, 44775, 1241),
        (syn.fibre_mat, 0, 111210, 5534),
    ],
)
def test_random_microstructures_do_not_change(make, seed, demo, box):
    """Regression pins: the demo samples (80³, the numbers in the README figure) and a 30 x 24 x 18
    box keep their solid voxel counts. The box is bonded across all three axes."""
    assert np.count_nonzero(make(80, seed=seed)) == demo
    solid = make((30, 24, 18), seed=1)
    assert np.count_nonzero(solid) == box
    assert all(r.cost > 0 for r in min_cut(solid).axes.values())


def test_scaffold_in_a_box_has_its_own_rod_count_per_axis():
    """Junctions at 2-3 and 7-8 along axes 0 and 1, at 2-3 along axis 2 (period 5, offset 2)."""
    case = syn.scaffold((12, 9, 7), rod=2, period=5, offset=2)
    p22 = syn.prism_cost(2, 2)
    # rods along axis a: (junctions along b) x (junctions along c) = 2 x 1, 2 x 1, 2 x 2
    assert case.bond_costs == (p22,) * 2 and case.lateral_bonds == ((p22,) * 2, (p22,) * 4)
    assert case.cost == 2 * p22 and case.lateral_costs == (2 * p22, 4 * p22)
    with pytest.raises(ValueError, match="consecutive"):
        syn.scaffold((12, 9, 4), rod=2, period=5, offset=1)  # axis 2: free slices 0 and 3 only
