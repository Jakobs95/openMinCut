"""Arc arithmetic on the implicit grid, shared by the solver and the cut search.

Layout: a padded, flattened uint8 solid mask and a flow array (N, 13).
flow[p, k] is the flow from voxel p to p + D[k], where D = grid.linear_offsets(...). Each voxel
has 26 arcs, identified by a code c: c < 13 is the arc p -> p + D[c], and c >= 13 is the arc
p -> p - D[c - 13]. An arc exists only if both voxels are solid; callers check the mask.
"""

from __future__ import annotations

from numba import njit

N_DIRECTIONS = 13
N_ARCS = 26


@njit(cache=True)
def neighbour(offsets, p, c):
    """The voxel at the head of arc c of voxel p."""
    if c < N_DIRECTIONS:
        return p + offsets[c]
    return p - offsets[c - N_DIRECTIONS]


@njit(cache=True)
def reverse(c):
    """Code of the opposite arc, seen from the head of arc c."""
    if c < N_DIRECTIONS:
        return c + N_DIRECTIONS
    return c - N_DIRECTIONS


@njit(cache=True)
def residual(flow, weights, offsets, p, c):
    """Residual capacity of the arc p -> neighbour(p, c)."""
    if c < N_DIRECTIONS:
        return weights[c] - flow[p, c]
    k = c - N_DIRECTIONS
    return weights[k] + flow[p - offsets[k], k]


@njit(cache=True)
def residual_in(flow, weights, offsets, p, c):
    """Residual capacity of the arc neighbour(p, c) -> p."""
    if c < N_DIRECTIONS:
        return weights[c] + flow[p, c]
    k = c - N_DIRECTIONS
    return weights[k] - flow[p - offsets[k], k]


@njit(cache=True)
def push(flow, offsets, p, c, amount):
    """Send ``amount`` units of flow along the arc p -> neighbour(p, c)."""
    if c < N_DIRECTIONS:
        flow[p, c] += amount
    else:
        k = c - N_DIRECTIONS
        flow[p - offsets[k], k] -= amount
