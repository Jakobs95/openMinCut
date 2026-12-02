"""The fast solver against the catalogue, the oracles and invariances (VERIFICATION.md)."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from openmincut import min_cut
from openmincut import synthetic as syn
from openmincut.certificate import verify
from openmincut.cut import canonical_cuts
from openmincut.grid import flows_view, interior, pad
from openmincut.solver import STATS, maximum_flow
from openmincut.weights import OFFSETS, WEIGHTS

from .oracles import networkx_oracle, pymaxflow_cost
from .test_oracles import random_volume
from .test_synthetic import case_id

CASES = syn.catalogue("tiny") + syn.catalogue("small") + syn.catalogue("large")


def solve(solid):
    """Cost, flows view, S_min and S_max of the fast pipeline along axis 0."""
    mask = pad(solid)
    cost, flow = maximum_flow(mask)
    s_min, s_max = canonical_cuts(mask, flow)
    return cost, flows_view(flow, mask.shape), s_min, s_max


def axis0(solid):
    return min_cut(solid, axes=(0,)).axes[0]


# --- catalogue (VERIFICATION.md section 1) ---------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_catalogue(case):
    result = axis0(case.solid)
    assert result.cost == case.cost
    assert tuple(result.bond_costs) == case.bond_costs
    assert tuple(result.bond_costs_max) == case.expected_max
    assert result.certificate.ok


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_catalogue_lateral_axes(case):
    axes = [a for a, cost in zip((1, 2), case.lateral_costs, strict=True) if cost is not None]
    result = min_cut(case.solid, axes=axes)
    for axis in axes:
        assert result.axes[axis].cost == case.lateral_costs[axis - 1]
        bonds = case.lateral_bonds[axis - 1]
        if bonds is not None:
            assert tuple(result.axes[axis].bond_costs) == bonds
            assert tuple(result.axes[axis].bond_costs_max) == bonds


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_catalogue_along_every_axis(case):
    """The case volume rotated so that its cut axis becomes axis 1 or 2 (T12)."""
    for axis in (1, 2):
        rotated = np.moveaxis(case.solid, 0, axis).copy()
        result = min_cut(rotated, axes=(axis,)).axes[axis]
        assert result.cost == case.cost
        assert tuple(result.bond_costs) == case.bond_costs


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_catalogue_invariances(case):
    """T12: lateral flips, lateral transposition and lateral void padding change nothing;
    flipping the cut axis swaps the source- and sink-closest cuts."""
    variants = [
        np.flip(case.solid, 1),
        np.flip(case.solid, 2),
        case.solid.transpose(0, 2, 1),
        np.pad(case.solid, ((0, 0), (2, 1), (0, 3))),
    ]
    for solid in variants:
        result = axis0(np.ascontiguousarray(solid))
        assert result.cost == case.cost
        assert tuple(result.bond_costs) == case.bond_costs
        assert tuple(result.bond_costs_max) == case.expected_max
    flipped = axis0(np.ascontiguousarray(np.flip(case.solid, 0)))
    assert flipped.cost == case.cost
    assert tuple(flipped.bond_costs) == case.expected_max
    assert tuple(flipped.bond_costs_max) == case.bond_costs


# --- oracles (VERIFICATION.md section 2) -----------------------------------------------------


@pytest.mark.parametrize("seed", range(60))
def test_matches_networkx_on_random_volumes(seed):
    solid = random_volume(5000 + seed, max_shape=(10, 9, 9))
    cost, flows, s_min, s_max = solve(solid)
    nx_cost, _, nx_min, nx_max = networkx_oracle(solid)
    assert cost == nx_cost
    np.testing.assert_array_equal(s_min, nx_min)
    np.testing.assert_array_equal(s_max, nx_max)
    assert verify(solid, flows, s_min).ok


@pytest.mark.parametrize("seed", range(12))
def test_matches_pymaxflow_on_random_structures(seed):
    rng = np.random.default_rng(seed)
    shape = tuple(int(n) for n in rng.integers(16, 41, size=3))
    solid = syn.random_structure(
        shape, solid_fraction=float(rng.uniform(0.15, 0.45)), correlation=1.5, seed=seed
    )
    result = min_cut(solid)
    for axis, axis_result in result.axes.items():
        assert axis_result.cost == pymaxflow_cost(np.moveaxis(solid, axis, 0))
        assert axis_result.certificate.ok


@pytest.mark.parametrize("seed", range(20))
def test_plain_bk_and_capacity_scaling_agree(seed):
    solid = random_volume(6000 + seed, max_shape=(10, 9, 9))
    nx_cost, _, nx_min, nx_max = networkx_oracle(solid)
    mask = pad(solid)
    for scaling in (False, True):
        cost, flow = maximum_flow(mask, capacity_scaling=scaling)
        s_min, s_max = canonical_cuts(mask, flow)
        assert cost == nx_cost
        np.testing.assert_array_equal(s_min, nx_min)
        np.testing.assert_array_equal(s_max, nx_max)
        assert verify(solid, flows_view(flow, mask.shape), s_min).ok


@pytest.mark.parametrize("case", syn.catalogue("large"), ids=case_id)
def test_plain_bk_on_large_catalogue(case):
    cost, _ = maximum_flow(pad(case.solid), capacity_scaling=False)
    assert cost == case.cost


# --- timestamp overflow ----------------------------------------------------------------------


@pytest.mark.parametrize("max_time", [1, 7, 50, 500])
@pytest.mark.parametrize("seed", range(8))
def test_clock_restarts_change_nothing(seed, max_time):
    """The clock restarts after max_time growth steps (2^31 - 2 by default, reached by scans of
    about 1000^3 voxels); a tiny limit restarts it many times on every axis and must change
    neither the flow value nor the canonical cuts, and the solver must terminate."""
    rng = np.random.default_rng(seed)
    shape = tuple(int(n) for n in rng.integers(10, 21, size=3))
    fraction = float(rng.uniform(0.2, 0.5))
    if seed % 2:  # uncorrelated noise
        solid = rng.random(shape) < fraction + 0.2
    else:
        solid = syn.random_structure(shape, solid_fraction=fraction, seed=seed)
    for axis in range(3):
        moved = np.moveaxis(solid, axis, 0).copy()
        mask = pad(moved)
        cost, flow = maximum_flow(mask)
        cuts = canonical_cuts(mask, flow)
        for scaling in (False, True):
            stats = np.zeros(len(STATS), dtype=np.int64)
            restarted, flow = maximum_flow(mask, scaling, stats, max_time=max_time)
            s_min, s_max = canonical_cuts(mask, flow)
            assert restarted == cost
            np.testing.assert_array_equal(s_min, cuts[0])
            np.testing.assert_array_equal(s_max, cuts[1])
            assert verify(moved, flows_view(flow, mask.shape), s_min).ok
            assert stats[0] > max_time  # the clock did restart


# --- determinism and properties (VERIFICATION.md sections 3-4) -------------------------------


def test_deterministic():
    solid = syn.random_structure((30, 28, 26), solid_fraction=0.3, seed=7)
    mask = pad(solid)
    first = maximum_flow(mask)
    second = maximum_flow(mask.copy())
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    a, b = min_cut(solid), min_cut(solid.copy())
    c = min_cut(solid, axes=(2, 0, 1))  # another axis order
    for axis in (0, 1, 2):
        assert a.axes[axis].cost == b.axes[axis].cost == c.axes[axis].cost
        for other in (b, c):
            np.testing.assert_array_equal(a[axis].bond_costs, other[axis].bond_costs)
            np.testing.assert_array_equal(a[axis].bond_costs_max, other[axis].bond_costs_max)


def slice_cut_costs(solid):
    """Cost of every flat cut between consecutive slices along axis 0."""
    zero = np.zeros((*solid.shape, len(OFFSETS)), dtype=np.int8)
    costs = []
    for k in range(solid.shape[0] - 1):
        cut = np.zeros_like(solid)
        cut[: k + 1] = solid[: k + 1]
        costs.append(verify(solid, zero, cut).cut_cost)
    return costs


volumes = arrays(dtype=bool, shape=st.tuples(*(st.integers(2, 7),) * 3))


@settings(max_examples=150, deadline=None)
@given(volumes)
def test_cost_is_at_most_the_cheapest_slice(solid):
    assert axis0(solid).cost <= min(slice_cut_costs(solid))


@settings(max_examples=150, deadline=None)
@given(volumes, st.integers(0, 2**32 - 1))
def test_adding_solid_never_lowers_the_cost(solid, seed):
    more = solid | (np.random.default_rng(seed).random(solid.shape) < 0.2)
    assert axis0(more).cost >= axis0(solid).cost


@settings(max_examples=150, deadline=None)
@given(volumes)
def test_bond_costs_add_up_and_cuts_are_nested(solid):
    cost, _, s_min, s_max = solve(solid)
    result = axis0(solid)
    assert result.bond_costs.sum() == result.bond_costs_max.sum() == cost
    assert np.all(result.bond_costs > 0) and np.all(result.bond_costs_max > 0)
    assert not np.any(s_min & ~s_max)


# --- interface --------------------------------------------------------------------------------


def test_flows_are_within_capacity():
    solid = syn.random_structure((20, 20, 20), solid_fraction=0.4, seed=3)
    mask = pad(solid)
    _, flow = maximum_flow(mask)
    flows = flows_view(flow, mask.shape)
    assert np.all(np.abs(flows.astype(np.int16)) <= WEIGHTS)
    assert not np.any(interior(flow.reshape(*mask.shape, 13)) & ~solid[..., None])


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        min_cut(np.ones((4, 4), dtype=bool))
    with pytest.raises(ValueError):
        min_cut(np.ones((1, 4, 4), dtype=bool), axes=(0,))
    sheet = min_cut(np.ones((1, 4, 4), dtype=bool), axes=(1, 2))  # one slice is fine laterally
    assert sheet[1].cost == sheet[2].cost == syn.prism_cost(1, 4) == 468
    for axes in ((3,), (-1,)):
        with pytest.raises(ValueError, match="axis"):
            min_cut(np.ones((4, 4, 4), dtype=bool), axes=axes)


def test_uncertified_run():
    result = min_cut(syn.full_block(3, 3, 3).solid, axes=(0,), certify=False).axes[0]
    assert result.certificate is None and result.cost == syn.prism_cost(3, 3)
