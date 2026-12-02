"""Canonical minimum cuts from a maximum flow (docs/METHOD.md, section 3).

S_min is the set of solid voxels reachable from the source face along arcs with residual capacity.
It is the same for every maximum flow (Picard & Queyranne, 1980) and is the minimum cut closest to
the source face. S_max contains every solid voxel from which the sink face cannot be reached; it is
the minimum cut closest to the sink face.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ._arcs import N_ARCS, neighbour, residual, residual_in
from .grid import interior, linear_offsets
from .weights import WEIGHTS


@njit(cache=True)
def _residual_search(mask, flow, weights, offsets, plane, start, target, forward, queue):
    """Breadth-first search from the solid of slice ``start`` (padded index).

    forward=True follows arcs p -> q with residual capacity (voxels reachable from the start slice).
    forward=False follows such arcs backwards (voxels that can reach the start slice).
    Returns the visited mask and whether slice ``target`` was reached.
    """
    visited = np.zeros(mask.size, dtype=np.uint8)
    head = 0
    tail = 0
    for p in range(start * plane, (start + 1) * plane):
        if mask[p]:
            visited[p] = 1
            queue[tail] = p
            tail += 1
    reached_target = False
    while head < tail:
        p = np.int64(queue[head])
        head += 1
        for c in range(N_ARCS):
            q = neighbour(offsets, p, c)
            if mask[q] == 0 or visited[q]:
                continue
            if forward:
                r = residual(flow, weights, offsets, p, c)
            else:
                r = residual_in(flow, weights, offsets, p, c)
            if r > 0:
                visited[q] = 1
                queue[tail] = q
                tail += 1
                if q // plane == target:
                    reached_target = True
    return visited, reached_target


def canonical_cuts(mask: np.ndarray, flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S_min and S_max (bool arrays of the unpadded shape) for a maximum flow along axis 0.

    mask: padded uint8 solid mask (grid.pad). flow: (mask.size, 13) integer flow in solver layout.
    Raises RuntimeError if the flow is not maximal.
    """
    n0p, n1p, n2p = mask.shape
    plane = n1p * n2p
    offsets = linear_offsets(mask.shape)
    flat = mask.reshape(-1)
    n_solid = int(np.count_nonzero(flat))
    queue = np.empty(max(n_solid, 1), dtype=np.int32 if flat.size < 2**31 else np.int64)
    sink = n0p - 2
    from_source, hit_sink = _residual_search(
        flat, flow, WEIGHTS, offsets, plane, 1, sink, True, queue
    )
    to_sink, hit_source = _residual_search(
        flat, flow, WEIGHTS, offsets, plane, sink, 1, False, queue
    )
    if hit_sink or hit_source:
        raise RuntimeError("the flow is not maximal: an augmenting path exists")
    s_min = interior(from_source.reshape(mask.shape)).astype(bool)
    s_max = interior((mask != 0) & (to_sink.reshape(mask.shape) == 0)).copy()
    return s_min, s_max
