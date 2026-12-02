"""Canonical cuts from a maximum flow, and the reference pipeline (docs/METHOD.md, section 3).

The reference pipeline is: networkx maximum flow (oracle O2), canonical_cuts, find_bonds, verify.
It must reproduce the catalogue, and canonical_cuts must agree with the oracles' S_min and S_max.
"""

import numpy as np
import pytest

from openmincut import synthetic as syn
from openmincut.bonds import find_bonds
from openmincut.certificate import verify
from openmincut.cut import canonical_cuts
from openmincut.grid import flows_view, pad

from .oracles import brute_force, networkx_oracle
from .test_oracles import random_volume
from .test_synthetic import case_id

CASES = syn.catalogue("tiny") + syn.catalogue("small")


def to_solver_layout(flows: np.ndarray) -> np.ndarray:
    """Embed flows (n0, n1, n2, 13) into the padded solver layout (N, 13), int8."""
    n0, n1, n2, m = flows.shape
    padded = np.zeros((n0 + 2, n1 + 2, n2 + 2, m), dtype=np.int8)
    padded[1:-1, 1:-1, 1:-1] = flows
    return padded.reshape(-1, m)


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_reference_pipeline_reproduces_catalogue(case):
    _, flows, s_min, s_max = networkx_oracle(case.solid)
    mask = pad(case.solid)
    flow = to_solver_layout(flows)
    np.testing.assert_array_equal(flows_view(flow, mask.shape), flows)
    got_min, got_max = canonical_cuts(mask, flow)
    np.testing.assert_array_equal(got_min, s_min)
    np.testing.assert_array_equal(got_max, s_max)
    certificate = verify(case.solid, flows_view(flow, mask.shape), got_min)
    assert certificate.ok and certificate.flow_value == case.cost
    assert tuple(find_bonds(case.solid, got_min).costs) == case.bond_costs
    assert tuple(find_bonds(case.solid, got_max).costs) == case.expected_max


@pytest.mark.parametrize("seed", range(40))
def test_canonical_cuts_match_oracles_on_random_volumes(seed):
    solid = random_volume(3000 + seed, max_shape=(8, 7, 7))
    _, flows, s_min, s_max = networkx_oracle(solid)
    got_min, got_max = canonical_cuts(pad(solid), to_solver_layout(flows))
    np.testing.assert_array_equal(got_min, s_min)
    np.testing.assert_array_equal(got_max, s_max)


@pytest.mark.parametrize("seed", range(30))
def test_canonical_cuts_match_brute_force(seed):
    solid = random_volume(4000 + seed)
    _, flows, _, _ = networkx_oracle(solid)
    _, bf_min, bf_max = brute_force(solid)
    got_min, got_max = canonical_cuts(pad(solid), to_solver_layout(flows))
    np.testing.assert_array_equal(got_min, bf_min)
    np.testing.assert_array_equal(got_max, bf_max)


def test_non_maximal_flow_is_detected():
    case = syn.full_block(3, 2, 2)
    zero = np.zeros((pad(case.solid).size, 13), dtype=np.int8)
    with pytest.raises(RuntimeError, match="not maximal"):
        canonical_cuts(pad(case.solid), zero)
