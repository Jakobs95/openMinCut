"""The certificate accepts optimal solutions and rejects corrupted ones (VERIFICATION.md 4)."""

import numpy as np
import pytest

from openmincut import synthetic as syn
from openmincut.certificate import verify
from openmincut.grid import shifted_slices
from openmincut.weights import OFFSETS, WEIGHTS

from .oracles import networkx_oracle
from .test_oracles import random_volume


@pytest.mark.parametrize("case", syn.catalogue("small"), ids=lambda c: c.id)
def test_accepts_networkx_solutions_on_catalogue(case):
    cost, flows, s_min, s_max = networkx_oracle(case.solid)
    for cut in (s_min, s_max):
        certificate = verify(case.solid, flows, cut)
        assert certificate.ok
        assert certificate.flow_value == certificate.cut_cost == cost == case.cost


@pytest.mark.parametrize("seed", range(20))
def test_accepts_networkx_solutions_on_random_volumes(seed):
    solid = random_volume(2000 + seed, max_shape=(8, 7, 7))
    cost, flows, s_min, _ = networkx_oracle(solid)
    certificate = verify(solid, flows, s_min)
    assert certificate.ok and certificate.flow_value == cost


@pytest.fixture(scope="module")
def solution():
    case = syn.slabs_with_necks([(2, 2), (1, 3)])
    _, flows, s_min, _ = networkx_oracle(case.solid)
    assert verify(case.solid, flows, s_min).ok
    return case.solid, flows, s_min


def an_edge_with_flow(solid, flows):
    """(p, k) of an edge between two solid voxels carrying non-zero flow, away from the faces.

    Neither end of the edge lies on the source or the sink face."""
    n0 = solid.shape[0]
    for k, offset in enumerate(OFFSETS):
        src, dst = shifted_slices(solid.shape, offset)
        is_edge = np.zeros(solid.shape, dtype=bool)
        is_edge[src] = solid[src] & solid[dst]
        is_edge[0] = is_edge[-1] = False
        candidates = np.argwhere(is_edge & (flows[..., k] != 0))
        candidates = candidates[candidates[:, 0] + offset[0] < n0 - 1]  # the far end is inner too
        if len(candidates):
            return tuple(int(i) for i in candidates[0]), k
    raise AssertionError("no edge with flow")


def offset_index(*offset):
    return next(k for k, o in enumerate(OFFSETS) if tuple(o) == offset)


@pytest.mark.parametrize("sign", [1, -1])
def test_rejects_flow_above_capacity(solution, sign):
    """|f| <= W in both directions of an edge."""
    solid, flows, cut = solution
    flows = flows.copy()
    p, k = an_edge_with_flow(solid, flows)
    flows[(*p, k)] = sign * (WEIGHTS[k] + 1)
    certificate = verify(solid, flows, cut)
    assert not certificate.capacity_ok and not certificate.conservation_ok  # f changed by > 0
    assert certificate.flow_value_consistent and certificate.cut_valid


def test_rejects_unbalanced_flow(solution):
    solid, flows, cut = solution
    flows = flows.copy()
    p, k = an_edge_with_flow(solid, flows)
    flows[(*p, k)] -= np.sign(flows[(*p, k)])  # still within capacity
    certificate = verify(solid, flows, cut)
    # Both ends of the edge are inner voxels: the flow value is unchanged.
    assert certificate.capacity_ok and not certificate.conservation_ok
    assert certificate.flow_value_consistent and certificate.cut_valid and not certificate.ok


def test_rejects_flow_on_void(solution):
    solid, flows, cut = solution
    flows = flows.copy()
    void = tuple(int(i) for i in np.argwhere(~solid)[0])
    flows[(*void, 0)] = 1
    assert not verify(solid, flows, cut).capacity_ok


def corrupt_cut(solid, flows, cut, change):
    """The solution with one voxel of the cut changed: (flows, cut)."""
    cut = cut.copy()
    cut[change] = not cut[change]
    return flows, cut


def interior_void(solid):
    """A void voxel that is on neither the source nor the sink face."""
    return next(tuple(int(i) for i in v) for v in np.argwhere(~solid) if 0 < v[0] < len(solid) - 1)


def circulation(solid, flows, cut):
    """A flow around a triangle of solid voxels: conserved everywhere, but far above capacity."""
    a, b, ab = (offset_index(*o) for o in ((1, 0, 0), (0, 1, 0), (1, 1, 0)))
    triangles = solid[:-1, :-1] & solid[1:, :-1] & solid[1:, 1:]  # p, p + (1, 0, 0), p + (1, 1, 0)
    p = tuple(int(i) for i in np.argwhere(triangles)[0])
    q = (p[0] + 1, p[1], p[2])
    flows = flows.copy()
    flows[(*p, a)] += 200
    flows[(*q, b)] += 200
    flows[(*p, ab)] -= 200  # from p + (1, 1, 0) back to p
    return flows, cut


def leak_at_the_source_face(solid, flows, cut):
    """One unit of flow from a source-face voxel out of the volume (not an edge): the flow value
    no longer matches the sink face, while the inner voxels still conserve."""
    j = solid.shape[1] - 1
    p = (0, j, int(np.flatnonzero(solid[0, j])[0]))
    flows = flows.copy()
    flows[(*p, offset_index(0, 1, 0))] += 1  # towards y = n1: outside
    return flows, cut


FIELDS = ("capacity_ok", "conservation_ok", "flow_value_consistent", "cut_valid")


@pytest.mark.parametrize(
    ("corrupt", "failing"),
    [
        # cut_valid has three clauses: the cut holds the whole source face, no sink-face voxel,
        # and only solid.
        pytest.param(lambda s, f, c: corrupt_cut(s, f, c, (0, 0, 0)), {"cut_valid"}, id="source"),
        pytest.param(lambda s, f, c: corrupt_cut(s, f, c, (-1, 0, 0)), {"cut_valid"}, id="sink"),
        pytest.param(
            lambda s, f, c: corrupt_cut(s, f, c, interior_void(s)), {"cut_valid"}, id="void"
        ),
        pytest.param(circulation, {"capacity_ok"}, id="circulation"),
        pytest.param(leak_at_the_source_face, {"capacity_ok", "flow_value_consistent"}, id="leak"),
    ],
)
def test_each_check_fails_on_its_own(solution, corrupt, failing):
    """One corruption per clause of the certificate: exactly the named fields turn False.

    A flow that is conserved on the solid and within capacity always has the same value at both
    faces, so flow_value_consistent cannot fail without capacity_ok (the leak).
    """
    solid, flows, cut = solution
    certificate = verify(solid, *corrupt(solid, flows, cut))
    assert {name: getattr(certificate, name) for name in FIELDS} == {
        name: name not in failing for name in FIELDS
    }
    assert not certificate.ok


def test_rejects_suboptimal_cut(solution):
    solid, flows, _ = solution
    slab_only = np.zeros_like(solid)
    slab_only[:2] = solid[:2]  # cut directly above the lower slab: valid but not minimal
    certificate = verify(solid, flows, slab_only)
    assert certificate.cut_valid and certificate.capacity_ok and certificate.conservation_ok
    assert certificate.cut_cost > certificate.flow_value
    assert not certificate.ok


def test_zero_flow_gives_cut_cost_of_any_cut():
    case = syn.full_block(3, 4, 5)
    zero = np.zeros((*case.solid.shape, len(OFFSETS)), dtype=np.int8)
    cut = np.zeros_like(case.solid)
    cut[0] = True
    certificate = verify(case.solid, zero, cut)
    assert certificate.cut_cost == case.cost and certificate.flow_value == 0
    assert not certificate.ok
