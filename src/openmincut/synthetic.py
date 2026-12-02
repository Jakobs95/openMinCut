"""Synthetic volumes with exactly known minimum cuts (docs/VERIFICATION.md, sections 1 and 6).

Every generator returns a :class:`Case`. It holds a boolean volume, the closed-form minimum cut
cost along axis 0, and the bond costs of the source-closest (S_min) and sink-closest (S_max)
minimum cuts, plus the cost and bonds along axes 1 and 2 where known. Costs are integer weight
units; multiply by ``validation.KAPPA_REFERENCE`` for px². The weights below are written out
here, not imported from ``weights.py``: the expected values must not follow a change of the code
they check (``openmincut validate`` and the tests compare them with the package constants).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .grid import shifted_slices

W_FACE, W_EDGE, W_CORNER = 63, 36, 28
"""Reference weights of the face, edge and corner neighbours (docs/METHOD.md, section 2)."""

Size = tuple[int, int]
Bonds = tuple[int, ...]

_LATERAL_SHIFTS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
_STEP_WEIGHT = {0: W_FACE, 1: W_EDGE, 2: W_CORNER}
"""Weight of the edge (1, dy, dx), by the number of non-zero lateral components."""


def prism_cost(a: int, b: int) -> int:
    """P(a, b): cost of a flat cut through an a x b rectangular prism.

    Diagonal edges are missing at the prism's lateral boundary, hence the (a - 1) and (b - 1).
    """
    return (
        W_FACE * a * b + 2 * W_EDGE * (a * (b - 1) + (a - 1) * b) + 4 * W_CORNER * (a - 1) * (b - 1)
    )


@dataclass(frozen=True, eq=False)
class Case:
    """A volume with a known minimum cut along axis 0."""

    id: str
    solid: np.ndarray
    cost: int
    bond_costs: tuple[int, ...]
    """Bond costs of the source-closest minimum cut S_min, in descending order."""
    bond_costs_max: tuple[int, ...] | None = None
    """Bond costs of the sink-closest minimum cut S_max, if they differ from ``bond_costs``."""
    lateral_costs: tuple[int | None, int | None] = (None, None)
    """Expected minimum cut cost along axes 1 and 2, where known."""
    lateral_bonds: tuple[Bonds | None, Bonds | None] = (None, None)
    """Expected bond costs along axes 1 and 2 (the same for S_min and S_max), where known."""

    @property
    def expected_max(self) -> tuple[int, ...]:
        """Bond costs of S_max."""
        return self.bond_costs if self.bond_costs_max is None else self.bond_costs_max


def _descending(costs) -> tuple[int, ...]:
    return tuple(sorted((int(c) for c in costs), reverse=True))


def footprint_cost(footprint: np.ndarray) -> int:
    """Cost of a flat cut through a 2D footprint F extruded along axis 0.

    Sum over the 9 offsets (1, dy, dx) between consecutive slices of W(dy, dx) times the number of
    pixels p with p and p + (dy, dx) in F. For an a x b rectangle this is ``prism_cost(a, b)``.
    """
    f = np.asarray(footprint, dtype=bool)
    total = 0
    for dy, dx in _LATERAL_SHIFTS:
        src, dst = shifted_slices(f.shape, (dy, dx))
        total += _STEP_WEIGHT[abs(dy) + abs(dx)] * int(np.count_nonzero(f[src] & f[dst]))
    return total


def footprint_bond_costs(footprint: np.ndarray) -> Bonds:
    """Bond costs of an extruded footprint: one bond per 8-connected component, descending."""
    f = np.asarray(footprint, dtype=bool)
    labels, count = ndimage.label(f, structure=np.ones((3, 3), dtype=bool))
    costs = np.zeros(count + 1, dtype=np.int64)
    for dy, dx in _LATERAL_SHIFTS:
        src, dst = shifted_slices(f.shape, (dy, dx))
        pairs = f[src] & f[dst]  # 8-neighbouring pixels always share a component
        weight = _STEP_WEIGHT[abs(dy) + abs(dx)]
        costs += weight * np.bincount(labels[src][pairs], minlength=count + 1)
    return _descending(costs[1:])


def _row(sizes: Sequence[Size], gap: int = 1, margin: int = 1):
    """Lay out rectangles a_i x b_i (along axes 1 and 2) in a row along axis 2.

    Returns the lateral shape and the (axis 1, axis 2) origin of each rectangle. At least one void
    voxel separates neighbouring rectangles, so no 26-neighbour edge joins them.
    """
    if gap < 1:
        raise ValueError("rectangles need a gap of at least one voxel")
    n1 = max(a for a, _ in sizes) + 2 * margin
    origins, x = [], margin
    for _, b in sizes:
        origins.append((margin, x))
        x += b + gap
    return (n1, x - gap + margin), origins


def _fill(solid: np.ndarray, z0: int, length: int, sizes: Sequence[Size], origins) -> None:
    for (a, b), (y, x) in zip(sizes, origins, strict=True):
        solid[z0 : z0 + length, y : y + a, x : x + b] = True


def empty(shape: tuple[int, int, int] = (4, 4, 4)) -> Case:
    """T1: no solid at all."""
    return Case(
        "T1", np.zeros(shape, dtype=bool), 0, (), lateral_costs=(0, 0), lateral_bonds=((), ())
    )


def full_block(n0: int, n1: int, n2: int) -> Case:
    """T2: a volume full of solid; every flat cut has the same cost."""
    p, p1, p2 = prism_cost(n1, n2), prism_cost(n0, n2), prism_cost(n0, n1)
    return Case(
        "T2",
        np.ones((n0, n1, n2), dtype=bool),
        p,
        (p,),
        lateral_costs=(p1, p2),
        lateral_bonds=((p1,), (p2,)),
    )


def columns(n0: int, sizes: Sequence[Size], gap: int = 1) -> Case:
    """T3 (one column) / T4 (several): separate prisms along axis 0, off the lateral faces."""
    (n1, n2), origins = _row(sizes, gap)
    solid = np.zeros((n0, n1, n2), dtype=bool)
    _fill(solid, 0, n0, sizes, origins)
    costs = _descending(prism_cost(a, b) for a, b in sizes)
    return Case(
        "T3" if len(sizes) == 1 else "T4",
        solid,
        sum(costs),
        costs,
        lateral_costs=(0, 0),
        lateral_bonds=((), ()),
    )


def slabs_with_necks(sizes: Sequence[Size], slab: int = 2, neck_len: int = 3, gap: int = 1) -> Case:
    """T5: two full slabs on the terminal faces, joined by separate prism necks."""
    if neck_len < 2:
        raise ValueError("necks need a length of at least 2 to contain a flat cut")
    (n1, n2), origins = _row(sizes, gap)
    solid = np.zeros((2 * slab + neck_len, n1, n2), dtype=bool)
    solid[:slab] = True
    solid[slab + neck_len :] = True
    _fill(solid, slab, neck_len, sizes, origins)
    costs = _descending(prism_cost(a, b) for a, b in sizes)
    return Case("T5", solid, sum(costs), costs)


def series_layers(
    sizes_a: Sequence[Size],
    sizes_b: Sequence[Size],
    slab: int = 2,
    neck_len: int = 3,
    gap: int = 1,
) -> Case:
    """T6 / T13: slab, neck layer A, slab, neck layer B, slab (A nearer the source face).

    The minimum cut runs through the cheaper layer (T6). If both layers cost the same (T13),
    S_min cuts layer A and S_max cuts layer B.
    """
    if neck_len < 2:
        raise ValueError("necks need a length of at least 2 to contain a flat cut")
    (n1a, n2a), origins_a = _row(sizes_a, gap)
    (n1b, n2b), origins_b = _row(sizes_b, gap)
    length = neck_len
    solid = np.zeros((3 * slab + 2 * length, max(n1a, n1b), max(n2a, n2b)), dtype=bool)
    solid[:slab] = True
    solid[slab + length : 2 * slab + length] = True
    solid[2 * slab + 2 * length :] = True
    _fill(solid, slab, length, sizes_a, origins_a)
    _fill(solid, 2 * slab + length, length, sizes_b, origins_b)
    costs_a = _descending(prism_cost(a, b) for a, b in sizes_a)
    costs_b = _descending(prism_cost(a, b) for a, b in sizes_b)
    if sum(costs_a) < sum(costs_b):
        return Case("T6", solid, sum(costs_a), costs_a)
    if sum(costs_b) < sum(costs_a):
        return Case("T6", solid, sum(costs_b), costs_b)
    return Case("T13", solid, sum(costs_a), costs_a, bond_costs_max=costs_b)


def corner_contact(h: int = 2, a: int = 1) -> Case:
    """T7: two h x a x a blocks that touch only at one corner (one corner edge)."""
    solid = np.zeros((2 * h, 2 * a, 2 * a), dtype=bool)
    solid[:h, :a, :a] = True
    solid[h:, a:, a:] = True
    return Case(
        "T7",
        solid,
        W_CORNER,
        (W_CORNER,),
        lateral_costs=(W_CORNER, W_CORNER),
        lateral_bonds=((W_CORNER,), (W_CORNER,)),
    )


def edge_contact(length: int, h: int = 2, a: int = 1) -> Case:
    """T8: two blocks that touch along an edge of the given length (along axis 1)."""
    solid = np.zeros((2 * h, length, 2 * a), dtype=bool)
    solid[:h, :, :a] = True
    solid[h:, :, a:] = True
    cost = W_EDGE * length + 2 * W_CORNER * (length - 1)
    return Case("T8", solid, cost, (cost,))


def shifted_junction_cost(a: int) -> int:
    """Cost of the junction between an a x a square and the same square shifted by one voxel."""
    return W_FACE * a * (a - 1) + W_EDGE * (4 * a * a - 6 * a + 2) + 4 * W_CORNER * (a - 1) ** 2


def shifted_column(a: int, h: int = 4) -> Case:
    """T9: an a x a column whose upper half is shifted by one voxel along axis 2 (a >= 2)."""
    if a < 2:
        raise ValueError("the closed form needs a >= 2")
    solid = np.zeros((2 * h, a + 2, a + 3), dtype=bool)
    solid[:h, 1 : a + 1, 1 : a + 1] = True
    solid[h:, 1 : a + 1, 2 : a + 2] = True
    cost = shifted_junction_cost(a)
    return Case("T9", solid, cost, (cost,), lateral_costs=(0, 0), lateral_bonds=((), ()))


def necked_columns(
    specs: Sequence[tuple[int, int, int]], n0: int, neck_len: int = 2, gap: int = 1
) -> Case:
    """T10: separate a x a columns, each with a centred c x c neck starting at height z.

    ``specs`` holds (a, c, z) per column. With necks at different heights the global minimum cut
    is not planar.
    """
    if neck_len < 2:
        raise ValueError("necks need a length of at least 2 to contain a flat cut")
    sizes = [(a, a) for a, _, _ in specs]
    (n1, n2), origins = _row(sizes, gap)
    solid = np.zeros((n0, n1, n2), dtype=bool)
    for (a, c, z), (y, x) in zip(specs, origins, strict=True):
        if not (0 < c < a and 1 <= z and z + neck_len <= n0 - 1):
            raise ValueError(f"invalid neck spec {(a, c, z)}")
        solid[:, y : y + a, x : x + a] = True
        solid[z : z + neck_len, y : y + a, x : x + a] = False
        o = (a - c) // 2
        solid[z : z + neck_len, y + o : y + o + c, x + o : x + o + c] = True
    costs = _descending(prism_cost(c, c) for _, c, _ in specs)
    return Case("T10", solid, sum(costs), costs, lateral_costs=(0, 0), lateral_bonds=((), ()))


def columns_with_debris(
    n0: int = 10, sizes: Sequence[Size] = ((2, 2), (1, 3)), seed: int = 0
) -> Case:
    """T11: T4 columns plus solid that cannot change the minimum cut.

    Added are floating blobs, stalagmites and stalactites on the terminal faces, and a dead-end spur
    on each column at mid-height (away from the source-closest cut).
    """
    if n0 < 8:
        raise ValueError("needs n0 >= 8 to keep the debris away from the faces")
    base = columns(n0, sizes)
    (n1, n2), origins = _row(sizes)
    band = 6
    solid = np.zeros((n0, n1 + band, n2), dtype=bool)
    solid[:, :n1] = base.solid
    z_mid = n0 // 2
    for y, x in origins:
        solid[z_mid, y - 1, x] = True  # spur in the margin row, touching only its column
    rng = np.random.default_rng(seed)
    for _ in range(5):  # floating blobs: rows n1..n1+2, never touching the axis-0 faces
        s = int(rng.integers(1, 3))
        z = int(rng.integers(2, n0 - 2 - s + 1))
        y = int(rng.integers(n1, n1 + 3 - s + 1))
        x = int(rng.integers(0, n2 - s + 1))
        solid[z : z + s, y : y + s, x : x + s] = True
    solid[:3, n1 + 4 :, : max(1, n2 // 2)] = True  # stalagmite on the source face
    solid[n0 - 3 :, n1 + 4 :, : max(1, n2 // 2)] = True  # stalactite on the sink face
    return Case("T11", solid, base.cost, base.bond_costs)


def necks_versus_corners() -> Case:
    """T14: two layers of equal cost but different bond numbers.

    Layer A (near the source face) has four 1 x 1 necks (4 * 63). Layer B has nine corner
    contacts between offset pillars (9 * 28). S_min cuts A (4 bonds), S_max cuts B (9 bonds).
    """
    solid = np.zeros((13, 12, 12), dtype=bool)
    solid[0:2] = True
    solid[5:7] = True
    solid[11:13] = True
    for y, x in ((2, 2), (2, 8), (8, 2), (8, 8)):
        solid[2:5, y, x] = True
    for y in (0, 4, 8):
        for x in (0, 4, 8):
            solid[7:9, y, x] = True
            solid[9:11, y + 1, x + 1] = True
    return Case("T14", solid, 4 * W_FACE, (W_FACE,) * 4, bond_costs_max=(W_CORNER,) * 9)


def checkerboard(n0: int, n1: int, n2: int) -> Case:
    """T15: 3D checkerboard (solid where i + j + k is even): voxels touch only along their edges.

    Only edge-class edges exist. Every voxel has the same edges to the slice above as to the slice
    below, so the straight flow saturates every flat cut: 36 * (2 n1 n2 - n1 - n2) (even sizes).
    """
    if n0 % 2 or n1 % 2 or n2 % 2:
        raise ValueError("the closed form needs even sizes")
    solid = np.indices((n0, n1, n2)).sum(axis=0) % 2 == 0

    def cost(a: int, b: int) -> int:
        return W_EDGE * (2 * a * b - a - b)

    c0, c1, c2 = cost(n1, n2), cost(n0, n2), cost(n0, n1)
    return Case("T15", solid, c0, (c0,), lateral_costs=(c1, c2), lateral_bonds=((c1,), (c2,)))


def layers(
    n0: int, n1: int, n2: int, thicknesses: Sequence[int], gap: int = 2, start: int = 1
) -> Case:
    """T16: full solid layers orthogonal to axis 0, separated by void (as many as fit).

    No bonds along axis 0. Along axes 1 and 2 every layer is an extruded t x n rectangle.
    """
    if gap < 1 or start < 1:
        raise ValueError("layers need void between them and below the first one")
    solid = np.zeros((n0, n1, n2), dtype=bool)
    z, placed = start, []
    for t in thicknesses:
        if z + t > n0:
            break
        solid[z : z + t] = True
        placed.append(t)
        z += t + gap
    b1 = _descending(prism_cost(t, n2) for t in placed)
    b2 = _descending(prism_cost(t, n1) for t in placed)
    return Case("T16", solid, 0, (), lateral_costs=(sum(b1), sum(b2)), lateral_bonds=(b1, b2))


def scaffold(
    shape: int | tuple[int, int, int], rod: int = 2, period: int = 8, offset: int = 3
) -> Case:
    """T17: a lattice of square rods along all three axes, i.e. a network (n³ or any box shape).

    Along every axis, junction layers (where the rods of the other two axes run) start at
    ``offset`` and repeat every ``period`` voxels. The rods along the cut axis carry independent
    prism flows, and a flat cut through two consecutive slices without a junction cuts only them:
    N_a * P(rod, rod) along axis a, with N_a the number of rods along that axis and one bond per
    rod.
    """
    shape = (shape,) * 3 if isinstance(shape, int) else tuple(shape)
    positions = [range(offset, n - rod + 1, period) for n in shape]
    if period - rod < 2 or not all(positions):
        raise ValueError("needs rods along every axis with two free slices between them")
    for n, along in zip(shape, positions, strict=True):
        free = np.ones(n, dtype=bool)
        for p in along:
            free[p : p + rod] = False
        if not np.any(free[:-1] & free[1:]):
            raise ValueError("every axis needs two consecutive slices without a junction")
    p0, p1, p2 = positions
    solid = np.zeros(shape, dtype=bool)
    for a in p1:
        for b in p2:
            solid[:, a : a + rod, b : b + rod] = True  # rods along axis 0
    for a in p0:
        for b in p2:
            solid[a : a + rod, :, b : b + rod] = True  # rods along axis 1
        for b in p1:
            solid[a : a + rod, b : b + rod, :] = True  # rods along axis 2
    rods = (len(p1) * len(p2), len(p0) * len(p2), len(p0) * len(p1))
    b0, b1, b2 = ((prism_cost(rod, rod),) * count for count in rods)
    return Case("T17", solid, sum(b0), b0, lateral_costs=(sum(b1), sum(b2)), lateral_bonds=(b1, b2))


def extruded(footprint: np.ndarray, n0: int) -> Case:
    """T18: a 2D footprint extruded along axis 0, e.g. columns or round grains.

    Every voxel has the same edges to the slice above as to the slice below, so the straight flow
    saturates every flat cut: the cost is ``footprint_cost``, one bond per 8-connected component.
    """
    f = np.asarray(footprint, dtype=bool)
    solid = np.repeat(f[np.newaxis], n0, axis=0)
    costs = footprint_bond_costs(f)
    if f[0].any() or f[-1].any() or f[:, 0].any() or f[:, -1].any():
        return Case("T18", solid, sum(costs), costs)
    return Case("T18", solid, sum(costs), costs, lateral_costs=(0, 0), lateral_bonds=((), ()))


def disks(shape: tuple[int, int], count: int, radius: tuple[float, float], seed: int = 0):
    """2D footprint: union of random disks that stay one pixel away from the border."""
    rng = np.random.default_rng(seed)
    y, x = np.indices(shape)
    footprint = np.zeros(shape, dtype=bool)
    for _ in range(count):
        r = rng.uniform(*radius)
        cy = rng.uniform(1 + r, shape[0] - 2 - r)
        cx = rng.uniform(1 + r, shape[1] - 2 - r)
        footprint |= (y - cy) ** 2 + (x - cx) ** 2 <= r * r
    return footprint


def chains(n: int) -> Case:
    """T19: three one-voxel chains, each crossing the sample through one type of edge.

    Axial chain (steps 1,0,0): face edges, 63. Face-diagonal chain (steps 1,1,0): edge edges, 36.
    Body-diagonal chain (steps 1,-1,1): corner edges, 28. Axis 0 cuts all three chains; axis 1
    only the two diagonal ones; axis 2 only the body-diagonal one.
    """
    if n < 8:
        raise ValueError("needs n >= 8 to keep the chains apart")
    i = np.arange(n)
    solid = np.zeros((n, n, n), dtype=bool)
    solid[i, n // 2, n - 2] = True
    solid[i, i, 1] = True
    solid[i, n - 1 - i, i] = True
    return Case(
        "T19",
        solid,
        W_FACE + W_EDGE + W_CORNER,
        (W_FACE, W_EDGE, W_CORNER),
        lateral_costs=(W_EDGE + W_CORNER, W_CORNER),
        lateral_bonds=((W_EDGE, W_CORNER), (W_CORNER,)),
    )


def _layer_stack(sections, shape2d) -> np.ndarray:
    """Stack (thickness, footprint or True for a full slab) sections along axis 0."""
    layers = [
        np.ones((t, *shape2d), dtype=bool) if f is True else np.repeat(f[np.newaxis], t, axis=0)
        for t, f in sections
    ]
    return np.concatenate(layers, axis=0)


def _contained_cut(solid: np.ndarray, footprint: np.ndarray, case_id: str) -> Case:
    """Case whose solid contains ``footprint`` extruded over the full height and equals it in some
    slab of at least two slices: C* = footprint_cost (VERIFICATION.md section 6)."""
    if not np.all(solid[:, footprint]):
        raise ValueError("the footprint must be solid in every slice")
    equal = np.all(solid == footprint, axis=(1, 2))
    if not np.any(equal[:-1] & equal[1:]):
        raise ValueError("two consecutive slices must equal the footprint")
    costs = footprint_bond_costs(footprint)
    return Case(case_id, solid, sum(costs), costs)


def weak_layer(n0: int, footprint: np.ndarray, thickness: int, lower: int | None = None) -> Case:
    """T20: two solid slabs joined by a thin layer that only holds ``footprint``.

    A weak interlayer, like a buried weak layer in snow. The cut runs through the layer, at
    mid-height unless ``lower`` (the thickness of the lower slab) says otherwise.
    """
    f = np.asarray(footprint, dtype=bool)
    lower = (n0 - thickness) // 2 if lower is None else lower
    if thickness < 2 or lower < 1 or lower + thickness > n0 - 1:
        raise ValueError("needs slabs above and below a layer of at least two slices")
    sections = [(lower, True), (thickness, f), (n0 - lower - thickness, True)]
    return _contained_cut(_layer_stack(sections, f.shape), f, "T20")


def hourglass(sizes, height: int, margin: int = 1) -> Case:
    """T21: a column of centred squares (side lengths ``sizes``, bottom to top, each ``height``
    slices tall). The cut runs through the narrowest section, wherever it is."""
    sizes = list(sizes)
    width = max(sizes) + 2 * margin
    if height < 2 or any((width - s) % 2 for s in sizes):
        raise ValueError("sections need >= 2 slices and sizes of the same parity")
    solid = np.zeros((height * len(sizes), width, width), dtype=bool)
    for k, s in enumerate(sizes):
        o = (width - s) // 2
        solid[k * height : (k + 1) * height, o : o + s, o : o + s] = True
    waist = np.zeros((width, width), dtype=bool)
    o = (width - min(sizes)) // 2
    waist[o : o + min(sizes), o : o + min(sizes)] = True
    case = _contained_cut(solid, waist, "T21")
    return Case(case.id, solid, case.cost, case.bond_costs, lateral_costs=(0, 0),
                lateral_bonds=((), ()))  # fmt: skip


def graded_layers(footprints, slab: int, layer: int) -> Case:
    """T22: solid slabs joined by layers whose footprints shrink upwards (each inside the one
    below). The last layer is the weakest, so the cut runs near the top."""
    footprints = [np.asarray(f, dtype=bool) for f in footprints]
    weakest = footprints[-1]
    if layer < 2 or any(np.any(weakest & ~f) for f in footprints):
        raise ValueError("layers need >= 2 slices and the last footprint inside all others")
    sections = [(slab, True)]
    for f in footprints:
        sections += [(layer, f), (slab, True)]
    return _contained_cut(_layer_stack(sections, weakest.shape), weakest, "T22")


def concentric_disks(shape, centres, radii, scale: float = 1.0) -> np.ndarray:
    """2D footprint of disks with the given centres and radii, all radii multiplied by ``scale``."""
    y, x = np.indices(shape)
    footprint = np.zeros(shape, dtype=bool)
    for (cy, cx), r in zip(centres, radii, strict=True):
        footprint |= (y - cy) ** 2 + (x - cx) ** 2 <= (r * scale) ** 2
    return footprint


def random_structure(
    shape: tuple[int, int, int],
    solid_fraction: float = 0.3,
    correlation: float | tuple[float, float, float] = 2.0,
    seed: int = 0,
) -> np.ndarray:
    """Random structure of rounded grains (no known minimum cut; for demos, tests, benchmarks).

    Gaussian-filtered white noise, thresholded so that ``solid_fraction`` of the voxels are solid.
    ``correlation`` is the filter width in voxels and sets the typical grain and pore size; one
    value per axis gives elongated grains.
    """
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    field = gaussian_filter(rng.standard_normal(shape), correlation, mode="wrap")
    return field > np.quantile(field, 1.0 - solid_fraction)


def _box(size: int | tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray, float]:
    """Shape, extent and length scale of a generated volume: n gives an n³ cube, a shape a box.

    The length scale is n for a cube and the cube root of the volume for a box.
    """
    cube = isinstance(size, int | np.integer)
    shape = (int(size),) * 3 if cube else tuple(int(n) for n in size)
    return shape, np.array(shape, dtype=float), round(math.prod(shape) ** (1 / 3), 6)


def sintered_grains(
    n: int | tuple[int, int, int], solid_fraction: float = 0.32, seed: int = 0
) -> np.ndarray:
    """Rounded grains joined by sintered necks, like snow (n³ or a box; no known minimum cut).

    ``n`` is the side of a cube or a box shape; below, n stands for the length scale of ``_box``.
    Spheres with radii of 5 to 8 % of n are added one by one. Most of them touch an earlier sphere
    and overlap it slightly; the others go anywhere. A slight smoothing turns the contacts into
    rounded necks. Only the largest connected piece is kept, so a little less than
    ``solid_fraction`` (up to about 0.4) remains.
    """
    shape, extent, n = _box(n)
    rng = np.random.default_rng(seed)
    solid = np.zeros(shape, dtype=bool)
    centres, radii = np.empty((0, 3)), np.empty(0)
    filled = 0
    while filled < 0.9 * solid_fraction * solid.size:  # the smoothing adds the rest
        r = rng.uniform(max(1.0, 0.05 * n), max(1.0, 0.08 * n))
        if radii.size == 0 or rng.random() < 0.3:
            c = rng.uniform(0, extent, 3)
        else:  # in contact with sphere j
            j = rng.integers(radii.size)
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            c = centres[j] + u * (radii[j] + r) * (1 - 0.2 * rng.uniform(0.3, 1.0))
            if np.any(c < 0) or np.any(c >= extent):
                continue
        if np.any(np.linalg.norm(centres - c, axis=1) < 0.8 * (radii + r)):
            continue  # too much overlap with another sphere
        centres, radii = np.vstack([centres, c]), np.append(radii, r)
        lo = np.maximum(np.floor(c - r).astype(int), 0)
        hi = np.minimum(np.ceil(c + r).astype(int) + 1, shape)
        box = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
        z, y, x = np.ix_(*(np.arange(a, b) + 0.5 for a, b in zip(lo, hi, strict=True)))
        before = np.count_nonzero(solid[box])
        solid[box] |= (z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 <= r * r
        filled += np.count_nonzero(solid[box]) - before
    smooth = ndimage.gaussian_filter(solid.astype(np.float32), 0.012 * n)
    return _largest_piece(smooth > np.quantile(smooth, 1 - solid_fraction))


def open_foam(n: int | tuple[int, int, int], cells: int = 20, seed: int = 0) -> np.ndarray:
    """Open-cell foam: struts along the edges of random cells (n³ or a box; no known minimum cut).

    The cells are the (periodic) Voronoi cells of ``cells`` random points at least 0.75 cell
    sizes apart. A voxel is solid where three cells nearly meet: where its distances to the
    nearest and the third-nearest point differ by less than 4 % of n. Only the largest connected
    piece is kept.
    """
    from scipy.spatial import cKDTree

    shape, extent, n = _box(n)
    rng = np.random.default_rng(seed)
    spacing = 0.75 * (math.prod(shape) / cells) ** (1 / 3)
    points = np.empty((0, 3))
    while len(points) < cells:
        p = rng.uniform(0, extent, 3)
        offset = (points - p + extent / 2) % extent - extent / 2  # shortest periodic distance
        if np.all(np.linalg.norm(offset, axis=1) >= spacing):
            points = np.vstack([points, p])
    voxels = np.indices(shape).reshape(3, -1).T + 0.5
    distance, _ = cKDTree(points, boxsize=extent).query(voxels, k=3)
    solid = (distance[:, 2] - distance[:, 0] < max(1.0, 0.04 * n)).reshape(shape)
    return _largest_piece(solid)


def fibre_mat(n: int | tuple[int, int, int], fibres: int = 120, seed: int = 0) -> np.ndarray:
    """Straight fibres lying roughly in the plane of axes 1 and 2, like felt or paper (n³ or a box).

    Each fibre is a cylinder of radius 2.5 % of n through a random point, at a random angle in
    that plane and tilted out of it by a few degrees. A slight smoothing adds material where the
    fibres touch, like a binder. Only the largest connected piece is kept. No known minimum cut.
    """
    shape, extent, n = _box(n)
    rng = np.random.default_rng(seed)
    radius = max(1.0, 0.025 * n)
    reach = 1.5 * max(shape[1:])  # how far a fibre runs in the plane
    voxels = np.indices(shape, dtype=np.float32).reshape(3, -1).T + 0.5
    solid = np.zeros(len(voxels), dtype=bool)
    for _ in range(fibres):
        p = rng.uniform(0, extent, 3).astype(np.float32)
        angle, tilt = rng.uniform(0, np.pi), rng.normal(0, 0.1)
        flat = np.cos(tilt)
        u = np.array([np.sin(tilt), flat * np.cos(angle), flat * np.sin(angle)], dtype=np.float32)
        near = np.flatnonzero(np.abs(voxels[:, 0] - p[0]) <= radius + reach * abs(np.tan(tilt)))
        v = voxels[near] - p
        solid[near[(v * v).sum(axis=1) - (v @ u) ** 2 <= radius**2]] = True
    smooth = ndimage.gaussian_filter(solid.reshape(shape).astype(np.float32), 0.012 * n)
    return _largest_piece(smooth > 0.36)


def _largest_piece(solid: np.ndarray) -> np.ndarray:
    """The largest 26-connected piece of solid (removes floating bits)."""
    labels, count = ndimage.label(solid, structure=np.ones((3, 3, 3), dtype=bool))
    if count <= 1:
        return solid
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def catalogue(size: str = "small") -> list[Case]:
    """Standard instances of the cases.

    "tiny" fits exhaustive enumeration (at most 22 free voxels), "small" fits the networkx oracle,
    and "large" is meant for the fast solver and PyMaxflow.
    """
    if size == "tiny":
        return [
            empty((3, 2, 2)),
            full_block(2, 3, 3),
            full_block(3, 2, 2),
            columns(4, [(1, 2)]),
            columns(4, [(1, 1), (2, 2), (3, 1)]),
            slabs_with_necks([(1, 1), (1, 2)], slab=1, neck_len=2),
            series_layers([(1, 1)], [(1, 2)], slab=1, neck_len=2),
            series_layers([(1, 1)], [(1, 1)], slab=1, neck_len=2),
            corner_contact(2, 1),
            edge_contact(1),
            edge_contact(3),
            shifted_column(2, h=2),
            shifted_column(3, h=2),
            necked_columns([(2, 1, 1), (2, 1, 2)], n0=5),
            checkerboard(4, 2, 2),
            layers(6, 2, 2, (1, 1), gap=1),
            extruded(np.array([[1, 1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 1]], dtype=bool), 4),
            chains(8),
            weak_layer(5, np.array([[1, 0, 0], [0, 0, 1]], dtype=bool), thickness=2),
            hourglass((3, 1, 3), height=2),
            graded_layers(
                [
                    np.array([[1, 1, 0], [0, 0, 0], [0, 0, 1]], dtype=bool),
                    np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=bool),
                ],
                slab=1,
                layer=2,
            ),
        ]
    if size == "small":
        return [
            empty(),
            full_block(2, 3, 3),
            full_block(3, 2, 2),
            full_block(5, 4, 3),
            columns(4, [(1, 2)]),
            columns(5, [(1, 1), (2, 2), (3, 1)]),
            slabs_with_necks([(1, 1), (1, 2)], slab=1, neck_len=2),
            slabs_with_necks([(2, 2), (1, 3)]),
            series_layers([(1, 1)], [(1, 2)], slab=1, neck_len=2),
            series_layers([(3, 3)], [(2, 2), (2, 2)]),
            series_layers([(2, 2), (2, 2)], [(3, 3)]),
            series_layers([(2, 2), (1, 1)], [(2, 2), (1, 1)]),
            corner_contact(2, 1),
            corner_contact(3, 3),
            edge_contact(1),
            edge_contact(4),
            shifted_column(2),
            shifted_column(3),
            necked_columns([(3, 1, 2), (4, 2, 4)], n0=8),
            columns_with_debris(),
            necks_versus_corners(),
            checkerboard(6, 4, 8),
            layers(12, 5, 7, (1, 2, 3)),
            scaffold(11, rod=2, period=5, offset=1),
            scaffold((12, 9, 7), rod=2, period=5, offset=2),
            extruded(disks((14, 14), 6, (1.0, 2.5), seed=1), 6),
            chains(10),
            weak_layer(16, disks((10, 12), 4, (0.8, 1.8), seed=4), thickness=4),
            hourglass((8, 6, 4, 2, 4, 6, 8), height=2),
            graded_layers(
                [
                    concentric_disks(
                        (12, 12), [(3.5, 3.5), (8, 7.5), (3.5, 8.5)], [2.5, 2.2, 1.6], s
                    )
                    for s in (1.0, 0.7, 0.45)
                ],
                slab=2,
                layer=3,
            ),
        ]
    if size == "large":
        return [
            full_block(40, 33, 27),
            columns(30, [(a, b) for a in (1, 3, 6) for b in (1, 2, 5)]),
            slabs_with_necks([(1, 1), (2, 3), (4, 4), (5, 2), (3, 7)], slab=3, neck_len=5),
            series_layers([(4, 4), (4, 4)], [(6, 6)]),
            series_layers([(5, 5)], [(5, 5)], slab=3, neck_len=4),
            corner_contact(10, 10),
            edge_contact(40, h=6, a=5),
            shifted_column(12, h=10),
            necked_columns([(8, 3, 5), (6, 2, 15), (10, 5, 25)], n0=40),
            columns_with_debris(n0=30, sizes=((4, 4), (2, 6), (1, 1)), seed=3),
            checkerboard(24, 20, 30),
            layers(40, 30, 20, (1, 2, 3, 4, 5, 6)),
            scaffold(40, rod=3, period=9, offset=2),
            scaffold((40, 33, 27), rod=3, period=9, offset=2),
            extruded(disks((48, 48), 25, (1.5, 5.0), seed=2), 30),
            chains(40),
            weak_layer(60, disks((40, 40), 12, (1.5, 4.0), seed=5), thickness=6),
            hourglass((20, 16, 12, 8, 4, 8, 12, 16, 20), height=5),
            graded_layers(
                [
                    concentric_disks(
                        (40, 40),
                        [(10, 10), (10, 30), (30, 10), (30, 30), (20, 20)],
                        [6, 5, 4, 3, 5],
                        s,
                    )
                    for s in (1.0, 0.75, 0.5)
                ],
                slab=6,
                layer=6,
            ),
        ]
    raise ValueError(f"unknown catalogue size {size!r}")
