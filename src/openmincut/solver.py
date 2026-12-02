"""Boykov-Kolmogorov maximum flow on the implicit 26-connected grid, with capacity scaling.

This is the augmenting-path algorithm of Boykov & Kolmogorov (2004), with the structure of
Kolmogorov's reference implementation: search trees grown from both terminals, tree reuse, and
orphan adoption with timestamps. It runs on the compact layout of ``_arcs``: no graph is built,
arcs are implicit, and each voxel stores 13 flows plus 15 bytes of search state.

Capacity scaling (Juan & Boykov, 2007) runs the algorithm in phases. Phase delta only uses arcs
with residual capacity >= delta, so every augmentation pushes at least delta units. The search
trees remain valid when delta decreases, and the last phase (delta = 1) is plain BK, so the result
is an exact maximum flow.

The two terminal faces (the first and last slice along axis 0) are the permanent roots of the two
search trees. This is equivalent to linking them to the terminals with infinite capacity
(docs/METHOD.md, section 1). The result does not have to be trusted: ``certificate.verify``
checks its optimality independently.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ._arcs import N_ARCS, N_DIRECTIONS, neighbour, push, residual, residual_in, reverse
from .grid import linear_offsets
from .weights import WEIGHTS

FREE, SOURCE, SINK = 0, 1, 2
"""Tree membership of a voxel."""

TERMINAL, ORPHAN, NO_PARENT = 26, 27, 255
"""Parent codes besides the arc codes 0..25 (the arc from a voxel to its parent)."""

INFINITE_DISTANCE = 1 << 30
MAX_TIME = 2**31 - 2
"""Largest timestamp of the int32 clock; ``_restart_clock`` restarts it."""

STATS = ("growth_steps", "augmentations", "path_length", "orphans", "origin_steps", "freed")
"""Names of the counters that ``maximum_flow`` can report (diagnostics only)."""


# --- active queue: Kolmogorov's two FIFO lists, linked through ``nxt`` -------------------------
# queues = [first0, last0, first1, last1]; nxt[i] == -1: not listed; nxt[i] == i: last in its list


@njit(cache=True)
def _set_active(i, nxt, queues):
    if nxt[i] == -1:
        if queues[3] != -1:
            nxt[queues[3]] = i
        else:
            queues[2] = i
        queues[3] = i
        nxt[i] = i


@njit(cache=True)
def _next_active(nxt, queues, tree):
    while True:
        i = queues[0]
        if i == -1:
            queues[0] = queues[2]
            queues[1] = queues[3]
            queues[2] = -1
            queues[3] = -1
            i = queues[0]
            if i == -1:
                return -1
        if nxt[i] == i:
            queues[0] = -1
            queues[1] = -1
        else:
            queues[0] = nxt[i]
        nxt[i] = -1
        if tree[i] != FREE:  # a listed voxel is active only while it belongs to a tree
            return i


@njit(cache=True)
def _append(buffer, size, value):
    if size == buffer.size:
        bigger = np.empty(2 * buffer.size, dtype=buffer.dtype)
        bigger[:size] = buffer
        buffer = bigger
    buffer[size] = value
    return buffer, size + 1


# --- augmentation and adoption ---------------------------------------------------------------


@njit(cache=True)
def _augment(p, c, flow, weights, offsets, parent, delta, orphans, n_orphans, stats):
    """Push the bottleneck along source root -> ... -> p -> q -> ... -> sink root, q = arc c of p.

    Voxels whose parent arc drops below ``delta`` become orphans and are appended to ``orphans``.
    """
    stats[1] += 1
    q = neighbour(offsets, p, c)
    amount = residual(flow, weights, offsets, p, c)
    x = p
    while parent[x] != TERMINAL:  # source tree: flow runs from the parent to x
        a = np.int64(parent[x])
        amount = min(amount, residual_in(flow, weights, offsets, x, a))
        x = neighbour(offsets, x, a)
        stats[2] += 1
    x = q
    while parent[x] != TERMINAL:  # sink tree: flow runs from x to the parent
        a = np.int64(parent[x])
        amount = min(amount, residual(flow, weights, offsets, x, a))
        x = neighbour(offsets, x, a)
        stats[2] += 1

    push(flow, offsets, p, c, amount)
    x = p
    while parent[x] != TERMINAL:
        a = np.int64(parent[x])
        y = neighbour(offsets, x, a)
        push(flow, offsets, x, a, -amount)  # = amount along y -> x
        if residual_in(flow, weights, offsets, x, a) < delta:
            parent[x] = ORPHAN
            orphans, n_orphans = _append(orphans, n_orphans, x)
        x = y
    x = q
    while parent[x] != TERMINAL:
        a = np.int64(parent[x])
        y = neighbour(offsets, x, a)
        push(flow, offsets, x, a, amount)
        if residual(flow, weights, offsets, x, a) < delta:
            parent[x] = ORPHAN
            orphans, n_orphans = _append(orphans, n_orphans, x)
        x = y
    return amount, orphans, n_orphans


@njit(cache=True)
def _tree_arc_residual(flow, weights, offsets, i, c, side):
    """Residual of the arc that would link i to its neighbour j = arc c of i inside tree ``side``.

    Source tree: flow arrives from the parent, so the arc j -> i. Sink tree: the arc i -> j.
    """
    if side == SOURCE:
        return residual_in(flow, weights, offsets, i, c)
    return residual(flow, weights, offsets, i, c)


@njit(cache=True)
def _adopt(i, mask, flow, weights, offsets, tree, parent, ts, dist, time, delta, nxt, queues,
           fifo, tail, stats):  # fmt: skip
    """Find a new parent for orphan i, or free it and orphan its children.

    This is Kolmogorov's process_source_orphan / process_sink_orphan.
    """
    stats[3] += 1
    side = tree[i]
    best = -1
    best_dist = INFINITE_DISTANCE
    for c in range(N_ARCS):
        j = neighbour(offsets, i, c)
        if mask[j] == 0 or tree[j] != side:
            continue
        if _tree_arc_residual(flow, weights, offsets, i, c, side) < delta:
            continue
        # Does j still lead to the terminal? Walk up to a voxel verified at this time,
        # the terminal or an orphan.
        d = 0
        x = j
        while True:
            stats[4] += 1
            if ts[x] == time:
                d += dist[x]
                break
            px = parent[x]
            d += 1
            if px == TERMINAL:
                ts[x] = time
                dist[x] = 1
                break
            if px == ORPHAN:
                d = INFINITE_DISTANCE
                break
            x = neighbour(offsets, x, np.int64(px))
        if d < INFINITE_DISTANCE:
            if d < best_dist:
                best = c
                best_dist = d
            x = j  # mark the verified path with its distances
            while ts[x] != time:
                ts[x] = time
                dist[x] = d
                d -= 1
                x = neighbour(offsets, x, np.int64(parent[x]))
    if best >= 0:
        parent[i] = best
        ts[i] = time
        dist[i] = best_dist + 1
        return fifo, tail
    stats[5] += 1
    tree[i] = FREE
    parent[i] = NO_PARENT
    for c in range(N_ARCS):
        j = neighbour(offsets, i, c)
        if mask[j] == 0 or tree[j] != side:
            continue
        if _tree_arc_residual(flow, weights, offsets, i, c, side) >= delta:
            _set_active(j, nxt, queues)
        pj = parent[j]
        if pj != TERMINAL and pj != ORPHAN and neighbour(offsets, j, np.int64(pj)) == i:
            parent[j] = ORPHAN
            fifo, tail = _append(fifo, tail, j)
    return fifo, tail


@njit(cache=True)
def _restart_clock(offsets, tree, parent, ts, dist):
    """Restart the timestamps when the clock reaches its limit; returns the new time.

    Along every parent arc x -> y, ts[x] < ts[y], or ts[x] == ts[y] and dist[x] > dist[y]: this
    keeps the growth heuristic from closing a cycle. Adoption also needs every ts below the time.
    Zeroing ts alone would break the first condition (the stored distances are stale), so every
    tree voxel gets timestamp 1 and its exact distance, walking up its parent chain to the
    terminal or to a voxel done before. There are no orphans here: every chain is complete.
    """
    ts[:] = 0
    for p in range(tree.size):
        if tree[p] == FREE or ts[p] == 1:
            continue
        d = 0
        x = p
        while True:
            if ts[x] == 1:
                d += dist[x]
                break
            d += 1
            px = parent[x]
            if px == TERMINAL:
                ts[x] = 1
                dist[x] = 1
                break
            x = neighbour(offsets, x, np.int64(px))
        x = p
        while ts[x] != 1:
            ts[x] = 1
            dist[x] = d
            d -= 1
            x = neighbour(offsets, x, np.int64(parent[x]))
    return 2


# --- main loop -------------------------------------------------------------------------------


@njit(cache=True)
def _maxflow(mask, flow, weights, offsets, plane, n0p, deltas, tree, parent, nxt, ts, dist,
             stats, max_time):  # fmt: skip
    queues = np.full(4, -1, dtype=np.int64)
    orphans = np.empty(1024, dtype=np.int64)
    fifo = np.empty(1024, dtype=np.int64)
    n_orphans = 0
    for first in (plane, (n0p - 2) * plane):  # the terminal faces are the tree roots
        side = SOURCE if first == plane else SINK
        for p in range(first, first + plane):
            if mask[p]:
                tree[p] = side
                parent[p] = TERMINAL
                dist[p] = 1

    total = 0
    time = 0
    for delta in deltas:
        # Every tree voxel may now grow along arcs that have become eligible.
        for p in range(mask.size):
            if tree[p] != FREE:
                _set_active(p, nxt, queues)
        current = -1
        while True:
            i = -1
            if current != -1:
                i = current
                nxt[i] = -1
                if tree[i] == FREE:
                    i = -1
            if i == -1:
                i = _next_active(nxt, queues, tree)
                if i == -1:
                    break
            stats[0] += 1

            # growth: extend the tree of i by free neighbours; stop at the first contact
            mid_p = -1
            mid_c = -1
            if tree[i] == SOURCE:
                for c in range(N_ARCS):
                    j = neighbour(offsets, i, c)
                    if mask[j] == 0 or residual(flow, weights, offsets, i, c) < delta:
                        continue
                    if tree[j] == FREE:
                        tree[j] = SOURCE
                        parent[j] = reverse(c)
                        ts[j] = ts[i]
                        dist[j] = dist[i] + 1
                        _set_active(j, nxt, queues)
                    elif tree[j] == SINK:
                        mid_p = i
                        mid_c = c
                        break
                    elif ts[j] <= ts[i] and dist[j] > dist[i]:
                        parent[j] = reverse(c)  # heuristic: shorter path to the source
                        ts[j] = ts[i]
                        dist[j] = dist[i] + 1
            else:
                for c in range(N_ARCS):
                    j = neighbour(offsets, i, c)
                    if mask[j] == 0 or residual_in(flow, weights, offsets, i, c) < delta:
                        continue
                    if tree[j] == FREE:
                        tree[j] = SINK
                        parent[j] = reverse(c)
                        ts[j] = ts[i]
                        dist[j] = dist[i] + 1
                        _set_active(j, nxt, queues)
                    elif tree[j] == SOURCE:
                        mid_p = j
                        mid_c = reverse(c)
                        break
                    elif ts[j] <= ts[i] and dist[j] > dist[i]:
                        parent[j] = reverse(c)  # heuristic: shorter path to the sink
                        ts[j] = ts[i]
                        dist[j] = dist[i] + 1

            time += 1
            if time > max_time:  # after about 2e9 growth steps (~10 per solid voxel)
                time = _restart_clock(offsets, tree, parent, ts, dist)
            if mid_p == -1:
                current = -1
                continue

            nxt[i] = i  # keep growing from i after the augmentation
            current = i
            amount, orphans, n_orphans = _augment(
                mid_p, mid_c, flow, weights, offsets, parent, delta, orphans, n_orphans, stats
            )
            total += amount
            # Adoption: path orphans in reverse order of discovery (Kolmogorov's front insertion),
            # each followed by the cascade of orphans it creates.
            for k in range(n_orphans - 1, -1, -1):
                fifo[0] = orphans[k]
                head = 0
                tail = 1
                while head < tail:
                    o = fifo[head]
                    head += 1
                    fifo, tail = _adopt(o, mask, flow, weights, offsets, tree, parent, ts, dist,
                                        time, delta, nxt, queues, fifo, tail, stats)  # fmt: skip
            n_orphans = 0
    return total


def scaling_phases(capacity_scaling: bool = True) -> np.ndarray:
    """Thresholds delta of the phases: powers of two down to 1 (just [1] without scaling)."""
    if not capacity_scaling:
        return np.ones(1, dtype=np.int64)
    top = int(np.floor(np.log2(int(WEIGHTS.max()))))
    return 2 ** np.arange(top, -1, -1, dtype=np.int64)


def maximum_flow(
    mask: np.ndarray,
    capacity_scaling: bool = True,
    stats: np.ndarray | None = None,
    max_time: int = MAX_TIME,
) -> tuple[int, np.ndarray]:
    """Maximum flow between the first and the last slice (axis 0) of a padded solid mask.

    mask: C-contiguous uint8 array from ``grid.pad``. Returns the flow value in integer weight
    units and the flow array (mask.size, 13), int8: flow[p, k] runs from voxel p to p + D[k].
    stats: optional int64 array of len(STATS), filled with the solver's counters.
    max_time: growth steps after which the int32 timestamps restart (lowered only by tests).
    """
    if mask.ndim != 3 or mask.dtype != np.uint8 or not mask.flags.c_contiguous:
        raise ValueError("expected a C-contiguous 3D uint8 mask from grid.pad")
    if not 1 <= max_time <= MAX_TIME:
        raise ValueError(f"max_time must be between 1 and {MAX_TIME}")
    n0p, n1p, n2p = mask.shape
    if n0p < 4:
        raise ValueError("the volume needs at least 2 slices along the cut axis")
    if stats is None:
        stats = np.zeros(len(STATS), dtype=np.int64)
    n = mask.size
    index = np.int32 if n < 2**31 - 1 else np.int64
    flow = np.zeros((n, N_DIRECTIONS), dtype=np.int8 if WEIGHTS.max() <= 127 else np.int16)
    total = _maxflow(
        mask.reshape(-1),
        flow,
        WEIGHTS,
        linear_offsets(mask.shape),
        n1p * n2p,
        n0p,
        scaling_phases(capacity_scaling),
        np.zeros(n, dtype=np.uint8),
        np.full(n, NO_PARENT, dtype=np.uint8),
        np.full(n, -1, dtype=index),
        np.zeros(n, dtype=np.int32),
        np.zeros(n, dtype=np.int32),
        stats,
        max_time,
    )
    return int(total), flow
