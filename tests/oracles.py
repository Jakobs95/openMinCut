"""Independent oracles for the minimum cut along axis 0 (docs/VERIFICATION.md, section 2).

They share nothing with the package: the three class weights and the 13 offsets are written out
below (tests/test_oracles.py checks that they equal weights.py). The graph is built from voxel
coordinates alone, not with the package's grid helpers, so a wrong weight, offset table or
slicing helper in the package makes the oracles disagree instead of agreeing with it:

- O1 ``brute_force`` enumerates all cuts (no max-flow theory involved);
- O2 ``networkx_oracle`` uses networkx max-flow and an explicit residual search;
- O3 ``pymaxflow_cost`` uses PyMaxflow, Kolmogorov's BK code (GPL, tests only);
- O4 ``bond_costs`` finds the bonds of a cut (not a minimum cut oracle) with a union-find.

OFFSETS is used only to store the networkx flows in the package's (n0, n1, n2, 13) layout.
"""

from __future__ import annotations

import itertools
import math

import maxflow
import networkx as nx
import numpy as np
from numba import njit

WEIGHT_BY_CLASS = {1: 63, 2: 36, 3: 28}
"""Edge weight by the number of non-zero components of the offset: face, edge, corner."""
OFFSETS = np.array(
    [
        (1, 0, 0), (0, 1, 0), (0, 0, 1),  # face neighbours
        (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),  # edge neighbours
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),  # corner neighbours
    ],
    dtype=np.int64,
)  # fmt: skip
"""The 13 undirected offsets in the order of the package's flow layout (column k of the flows)."""

_SOURCE_FACE, _SINK_FACE, _VOID = -1, -2, -3
_HALF_NEIGHBOURHOOD = [d for d in itertools.product((-1, 0, 1), repeat=3) if d > (0, 0, 0)]
"""One offset of each of the 13 pairs ±d of 26-neighbours: the first non-zero component is 1."""
MAX_VOXEL_CAPACITY = 2 * sum(WEIGHT_BY_CLASS[int(np.count_nonzero(d))] for d in _HALF_NEIGHBOURHOOD)
"""Sum of the capacities of all 26 arcs of a voxel."""


def edge_list(solid: np.ndarray):
    """All edges {p, q} between 26-neighbouring solid voxels, from their coordinates.

    Returns flat index arrays (p, q, w, d): w is the weight of the edge, d the offset q - p as a
    tuple, one of ``_HALF_NEIGHBOURHOOD``.
    """
    solid = np.asarray(solid, dtype=bool)
    coords = np.argwhere(solid)
    ps, qs, ws, ds = [], [], [], []
    for d in _HALF_NEIGHBOURHOOD:
        nb = coords + np.array(d)
        inside = np.all((nb >= 0) & (nb < solid.shape), axis=1)
        p, q = coords[inside], nb[inside]
        keep = solid[tuple(q.T)]
        p, q = p[keep], q[keep]
        ps.append(np.ravel_multi_index(tuple(p.T), solid.shape))
        qs.append(np.ravel_multi_index(tuple(q.T), solid.shape))
        ws.append(np.full(len(p), WEIGHT_BY_CLASS[int(np.count_nonzero(d))], dtype=np.int64))
        ds += [d] * len(p)
    return np.concatenate(ps), np.concatenate(qs), np.concatenate(ws), ds


def _faces(solid: np.ndarray):
    plane = solid.shape[1] * solid.shape[2]
    flat = solid.reshape(-1)
    source = np.flatnonzero(flat[:plane])
    sink = np.flatnonzero(flat[-plane:]) + flat.size - plane
    return source, sink


# --- O1: exhaustive enumeration -------------------------------------------------------------


@njit(cache=True)
def _enumerate(n_free, indptr, neighbour, weight, base):
    """Gray-code walk over all 2^n_free assignments; bit i set = free voxel i on the source side."""
    state = np.int64(0)
    cost = base
    best = cost
    intersection = np.int64(0)  # the all-sink assignment is the first candidate
    union = np.int64(0)
    for t in range(1, 1 << n_free):
        g = 0
        while (t >> g) & 1 == 0:
            g += 1
        g_on_source = (state >> g) & 1
        delta = 0
        for e in range(indptr[g], indptr[g + 1]):
            j = neighbour[e]
            if j == _SOURCE_FACE:
                j_on_source = 1
            elif j == _SINK_FACE:
                j_on_source = 0
            else:
                j_on_source = (state >> j) & 1
            if g_on_source == j_on_source:
                delta += weight[e]  # the edge becomes cut
            else:
                delta -= weight[e]  # the edge stops being cut
        state ^= np.int64(1) << g
        cost += delta
        if cost < best:
            best = cost
            intersection = state
            union = state
        elif cost == best:
            intersection &= state
            union |= state
    return best, intersection, union


def brute_force(solid: np.ndarray, max_free: int = 22):
    """O1: minimum over all cuts. Returns (cost, s_min, s_max).

    s_min / s_max are the intersection / union of all minimum cuts, i.e. the source-closest and the
    sink-closest minimum cut.
    """
    solid = np.asarray(solid, dtype=bool)
    flat = solid.reshape(-1)
    source, sink = _faces(solid)
    role = np.full(flat.size, _VOID, dtype=np.int64)
    role[flat] = 0
    role[source] = _SOURCE_FACE
    role[sink] = _SINK_FACE
    free = np.flatnonzero(role == 0)
    if free.size > max_free:
        raise ValueError(f"{free.size} free voxels, enumeration limited to {max_free}")
    role[free] = np.arange(free.size)

    p, q, w, _ = edge_list(solid)
    rp, rq = role[p], role[q]
    # Start with every free voxel on the sink side: the edges at the source face are cut.
    base = int(w[(rp == _SOURCE_FACE) ^ (rq == _SOURCE_FACE)].sum())
    owner = np.concatenate([rp[rp >= 0], rq[rq >= 0]])
    other = np.concatenate([rq[rp >= 0], rp[rq >= 0]])
    weight = np.concatenate([w[rp >= 0], w[rq >= 0]])
    order = np.argsort(owner, kind="stable")
    indptr = np.zeros(free.size + 1, dtype=np.int64)
    np.cumsum(np.bincount(owner, minlength=free.size), out=indptr[1:])
    cost, intersection, union = _enumerate(
        free.size, indptr, other[order].astype(np.int64), weight[order].astype(np.int64), base
    )
    bits = np.arange(free.size)
    s_min = np.zeros(flat.size, dtype=bool)
    s_max = np.zeros(flat.size, dtype=bool)
    s_min[source] = s_max[source] = True
    s_min[free[(intersection >> bits) & 1 == 1]] = True
    s_max[free[(union >> bits) & 1 == 1]] = True
    return int(cost), s_min.reshape(solid.shape), s_max.reshape(solid.shape)


# --- O2: networkx -----------------------------------------------------------------------------


def networkx_oracle(solid: np.ndarray):
    """O2: networkx max-flow. Returns (cost, flows, s_min, s_max).

    flows has shape (n0, n1, n2, 13): flows[p][k] is the net flow from p to p + OFFSETS[k].
    s_min / s_max come from an explicit residual search. Note that ``networkx.minimum_cut`` returns
    S_max, not S_min (docs/VERIFICATION.md, section 2).
    """
    solid = np.asarray(solid, dtype=bool)
    p, q, w, d = edge_list(solid)
    graph = nx.DiGraph()
    graph.add_nodes_from(["s", "t"])
    for a, b, ww in zip(p.tolist(), q.tolist(), w.tolist(), strict=True):
        graph.add_edge(a, b, capacity=ww)
        graph.add_edge(b, a, capacity=ww)
    source, sink = _faces(solid)
    for v in source.tolist():
        graph.add_edge("s", v)  # no capacity attribute = infinite capacity
    for v in sink.tolist():
        graph.add_edge(v, "t")
    value, flow = nx.maximum_flow(graph, "s", "t")

    def residual(u, v):
        capacity = graph[u][v].get("capacity", math.inf)
        return capacity - flow[u][v] + flow.get(v, {}).get(u, 0)

    def search(start, forward):
        seen, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for v in graph.successors(u) if forward else graph.predecessors(u):
                if v not in seen and (residual(u, v) if forward else residual(v, u)) > 0:
                    seen.add(v)
                    stack.append(v)
        return seen

    reach_s = search("s", forward=True)
    reach_t = search("t", forward=False)
    assert "t" not in reach_s and "s" not in reach_t, "networkx flow is not maximal"
    column = {tuple(int(x) for x in offset): k for k, offset in enumerate(OFFSETS)}
    flows = np.zeros((solid.size, len(OFFSETS)), dtype=np.int64)
    for a, b, dd in zip(p.tolist(), q.tolist(), d, strict=True):
        if dd in column:
            flows[a, column[dd]] = flow[a][b] - flow[b][a]
        else:  # OFFSETS holds -dd: store the flow from b to a
            flows[b, column[tuple(-x for x in dd)]] = flow[b][a] - flow[a][b]
    s_min = np.zeros(solid.size, dtype=bool)
    s_min[[v for v in reach_s if v != "s"]] = True
    s_max = solid.reshape(-1).copy()
    s_max[[v for v in reach_t if v != "t"]] = False
    return (
        int(value),
        flows.reshape(*solid.shape, len(OFFSETS)),
        s_min.reshape(solid.shape),
        s_max.reshape(solid.shape),
    )


# --- O3: PyMaxflow ----------------------------------------------------------------------------


def pymaxflow_cost(solid: np.ndarray) -> int:
    """O3: minimum cut cost with PyMaxflow (integer capacities)."""
    solid = np.asarray(solid, dtype=bool)
    flat = solid.reshape(-1)
    node = np.cumsum(flat) - 1  # node id of every solid voxel
    p, q, w, _ = edge_list(solid)
    graph = maxflow.GraphInt()
    graph.add_nodes(int(flat.sum()))
    if p.size:
        graph.add_edges(node[p], node[q], w, w)
    source, sink = _faces(solid)
    # A terminal link larger than a voxel's total edge capacity can never be saturated.
    for v in source:
        graph.add_tedge(int(node[v]), MAX_VOXEL_CAPACITY + 1, 0)
    for v in sink:
        graph.add_tedge(int(node[v]), 0, MAX_VOXEL_CAPACITY + 1)
    return int(graph.maxflow())


# --- O4: bonds of a cut -----------------------------------------------------------------------

_NEIGHBOURS_26 = [d for d in itertools.product((-1, 0, 1), repeat=3) if d != (0, 0, 0)]


def bond_costs(solid: np.ndarray, source_side: np.ndarray) -> list[int]:
    """O4: the bond costs of a cut in descending order, from the definition (METHOD.md, section 4).

    The cut edges are the edges between 26-neighbouring solid voxels on different sides of the
    cut. A bond is a set of voxels at the ends of cut edges that are connected by steps between
    26-neighbours (union-find over those voxels); its cost is the sum of the weights of the cut
    edges at its voxels. Voxels of ``source_side`` outside the solid are ignored.
    """
    solid = np.asarray(solid, dtype=bool)
    n0, n1, n2 = solid.shape
    on_source = (np.asarray(source_side, dtype=bool) & solid).reshape(-1)
    p, q, w, _ = edge_list(solid)
    crossing = on_source[p] != on_source[q]
    p, q, w = p[crossing], q[crossing], w[crossing]
    parent = {v: v for v in np.concatenate([p, q]).tolist()}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for v in list(parent):
        x, rest = divmod(v, n1 * n2)
        y, z = divmod(rest, n2)
        for dx, dy, dz in _NEIGHBOURS_26:
            a, b, c = x + dx, y + dy, z + dz
            if 0 <= a < n0 and 0 <= b < n1 and 0 <= c < n2:
                u = (a * n1 + b) * n2 + c
                if u in parent:
                    parent[find(u)] = find(v)
    cost: dict[int, int] = {}
    for v, weight in zip(p.tolist(), w.tolist(), strict=True):
        cost[find(v)] = cost.get(find(v), 0) + weight
    return sorted(cost.values(), reverse=True)
