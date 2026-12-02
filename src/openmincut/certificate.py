"""Optimality certificate for a flow and a cut (docs/METHOD.md, section 6).

This module is deliberately small and independent of the solver. It uses only the problem
definition of METHOD.md sections 1-2: solid voxels, the 13 offsets and their integer weights. If
``verify`` reports ``ok``, weak duality proves that the cut is a minimum cut and that its cost
equals the maximum flow, however the flow was computed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import shifted_slices
from .weights import OFFSETS, WEIGHTS


@dataclass(frozen=True)
class Certificate:
    """Outcome of the five checks of METHOD.md section 6."""

    flow_value: int
    cut_cost: int
    capacity_ok: bool
    conservation_ok: bool
    flow_value_consistent: bool
    cut_valid: bool

    @property
    def ok(self) -> bool:
        return (
            self.capacity_ok
            and self.conservation_ok
            and self.flow_value_consistent
            and self.cut_valid
            and self.flow_value == self.cut_cost
        )


def verify(solid: np.ndarray, flows: np.ndarray, cut: np.ndarray) -> Certificate:
    """Check a flow and a cut between the first and the last slice along axis 0.

    solid: bool array (n0, n1, n2), True = solid.
    flows: integer array (n0, n1, n2, 13); flows[p][k] is the flow from p to p + OFFSETS[k].
    cut:   bool array (n0, n1, n2), the source side S of the cut.
    """
    solid = np.asarray(solid, dtype=bool)
    cut = np.asarray(cut, dtype=bool)
    shape = solid.shape
    if flows.shape != (*shape, len(OFFSETS)) or cut.shape != shape:
        raise ValueError("solid, flows and cut have inconsistent shapes")

    # 1. Capacity: |f| <= W on every edge {p, p + e} between solid voxels, f = 0 everywhere else.
    capacity_ok = True
    net = np.zeros(shape, dtype=np.int32)  # net outflow of every voxel
    for k, (offset, weight) in enumerate(zip(OFFSETS, WEIGHTS, strict=True)):
        f = flows[..., k]
        src, dst = shifted_slices(shape, offset)
        is_edge = np.zeros(shape, dtype=bool)
        is_edge[src] = solid[src] & solid[dst]
        on_edges = f[is_edge]
        capacity_ok &= bool(np.all((on_edges >= -weight) & (on_edges <= weight)))
        capacity_ok &= not np.any(f[~is_edge])
        net += f  # flow leaving p towards p + e ...
        net[dst] -= f[src]  # ... is flow entering p + e

    # 2. Conservation at every solid voxel that is not on one of the two terminal faces.
    inner = solid.copy()
    inner[0] = False
    inner[-1] = False
    conservation_ok = not np.any(net[inner])

    # 3. Flow value: net outflow of the source face = net inflow of the sink face.
    flow_value = int(net[0].sum(dtype=np.int64))
    flow_value_consistent = flow_value == -int(net[-1].sum(dtype=np.int64))

    # 4. Valid cut: contains exactly the solid of the source face, no sink-face voxel, only solid.
    cut_valid = (
        bool(np.array_equal(cut[0], solid[0])) and not np.any(cut[-1]) and not np.any(cut & ~solid)
    )

    # 5. Cost of the cut: the weights of all edges with exactly one endpoint in the cut.
    sink_side = solid & ~cut
    cut_cost = 0
    for offset, weight in zip(OFFSETS, WEIGHTS, strict=True):
        src, dst = shifted_slices(shape, offset)
        crossing = (cut[src] & sink_side[dst]) | (sink_side[src] & cut[dst])
        cut_cost += int(weight) * int(np.count_nonzero(crossing))

    return Certificate(
        flow_value=flow_value,
        cut_cost=cut_cost,
        capacity_ok=capacity_ok,
        conservation_ok=conservation_ok,
        flow_value_consistent=flow_value_consistent,
        cut_valid=cut_valid,
    )
