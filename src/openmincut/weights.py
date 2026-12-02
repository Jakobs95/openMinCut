"""Cauchy-Crofton edge weights for the 26-neighbourhood (docs/METHOD.md, section 2).

The 26 neighbours of a voxel give 13 undirected edge directions. Every edge gets an integer
weight that depends only on its class (face, edge or corner neighbour). The cost of a cut is the
sum of the weights of the cut edges, and ``KAPPA * cost`` is its area in px² (the area of
one voxel face).

The integer weights approximate the real-valued Crofton weights w = dPhi / (pi |e|)
(Boykov & Kolmogorov, 2003) with the Voronoi partition of the unit sphere (Danek & Matula,
2010, 2011a, 2011b). Hagenmuller et al. (2014) cite Danek & Matula (2011b, DGCI) for their 13
directions; the normalisation and rounding they used are not published, so these are our reading.
The functions below rederive them, so that tests/test_weights.py can check the constants.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import SphericalVoronoi

FACE, EDGE, CORNER = 1, 2, 3
"""Offset classes, equal to the number of non-zero components of an offset."""

OFFSETS = np.array(
    [
        # face neighbours, |e| = 1
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        # edge neighbours, |e| = sqrt(2)
        (1, 1, 0),
        (1, -1, 0),
        (1, 0, 1),
        (1, 0, -1),
        (0, 1, 1),
        (0, 1, -1),
        # corner neighbours, |e| = sqrt(3)
        (1, 1, 1),
        (1, 1, -1),
        (1, -1, 1),
        (1, -1, -1),
    ],
    dtype=np.int64,
)
"""The 13 undirected neighbour offsets; with their negatives they form the 26-neighbourhood.

The order is fixed: the solver stores the flow of edge (p, p + OFFSETS[k]) in column k.
"""

OFFSET_CLASS = np.count_nonzero(OFFSETS, axis=1)
WEIGHT_BY_CLASS = {FACE: 63, EDGE: 36, CORNER: 28}
WEIGHTS = np.array([WEIGHT_BY_CLASS[int(c)] for c in OFFSET_CLASS], dtype=np.int64)
"""Integer capacity of each of the 13 undirected offsets."""


def kappa(weights: np.ndarray = WEIGHTS) -> float:
    """px² per weight unit, such that the orientation-averaged planar area is exact."""
    return 2.0 / float(np.sum(np.asarray(weights) * np.linalg.norm(OFFSETS, axis=1)))


KAPPA = kappa(WEIGHTS)
"""Area of one integer weight unit in px² (about 2.905e-3)."""


def all_offsets() -> np.ndarray:
    """The 26 neighbour offsets: ``OFFSETS`` followed by their negatives."""
    return np.concatenate([OFFSETS, -OFFSETS])


def voronoi_solid_angles(directions: np.ndarray) -> np.ndarray:
    """Solid angle (sr) of the spherical Voronoi cell of each direction."""
    u = np.asarray(directions, dtype=float)
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    sv = SphericalVoronoi(u, radius=1.0, center=np.zeros(3))
    return sv.calculate_areas()


def crofton_weights() -> np.ndarray:
    """Real-valued Crofton weights w = dPhi / (pi |e|) of the 13 offsets, in px²."""
    dphi = voronoi_solid_angles(all_offsets())[: len(OFFSETS)]
    return dphi / (np.pi * np.linalg.norm(OFFSETS, axis=1))


def best_integer_weights(max_weight: int = 127) -> tuple[int, int, int]:
    """(face, edge, corner) integers <= max_weight whose ratios best match ``crofton_weights``.

    "Best" means the smallest spread max(r) / min(r) - 1 of the ratios r = integer / real.
    """
    w = crofton_weights()
    real = np.array([w[OFFSET_CLASS == c][0] for c in (FACE, EDGE, CORNER)])
    best: tuple[int, int, int] = (0, 0, 0)
    best_spread = np.inf
    for corner in range(1, max_weight + 1):
        scale = corner / real[2]
        candidate = (round(scale * real[0]), round(scale * real[1]), corner)
        if candidate[0] > max_weight:
            break
        ratios = np.array(candidate) / real
        spread = ratios.max() / ratios.min() - 1.0
        if spread < best_spread:
            best, best_spread = candidate, spread
    return best


def metrication_factor(normals: np.ndarray, weights: np.ndarray = WEIGHTS) -> np.ndarray:
    """Measured / true area of a large plane with the given normal(s): kappa * sum W |n . e|."""
    n = np.atleast_2d(np.asarray(normals, dtype=float))
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    return kappa(weights) * (np.abs(n @ OFFSETS.T) @ np.asarray(weights, dtype=float))


def metrication_range(weights: np.ndarray = WEIGHTS) -> tuple[float, float]:
    """(min, max) of ``metrication_factor`` over all plane orientations.

    The minimum is attained by axis-aligned planes (checked numerically in the tests). The maximum
    is exact: max over unit n of sum_k W_k |n . e_k| equals max over sign vectors s of
    |sum_k s_k W_k e_k|.
    """
    weights = np.asarray(weights, dtype=float)
    n_min = float(metrication_factor(np.array([1.0, 0.0, 0.0]), weights)[0])
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(OFFSETS))))
    n_max = kappa(weights) * float(np.max(np.linalg.norm((signs * weights) @ OFFSETS, axis=1)))
    return n_min, n_max
