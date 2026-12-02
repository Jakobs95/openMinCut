"""Bonds of a cut (docs/METHOD.md, section 4).

A bond is a 26-connected component of the solid voxels incident to cut edges. Its cost is the sum of
the weights of its cut edges. The two endpoints of a cut edge are 26-neighbours, so every cut edge
belongs to exactly one bond, and the bond costs add up to the cost of the cut.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .grid import shifted_slices
from .weights import OFFSETS, WEIGHTS

_CONNECTIVITY_26 = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True, eq=False)
class Bonds:
    """Bonds of a cut."""

    costs: np.ndarray
    """Cost of each bond in integer weight units (int64), in descending order."""
    labels: np.ndarray | None = None
    """Optional int32 volume: label k (1, 2, ...) marks the voxels of bond k, whose cost is
    costs[k - 1]; 0 = not part of a bond."""

    @property
    def count(self) -> int:
        return int(self.costs.size)

    @property
    def total(self) -> int:
        return int(self.costs.sum())


def _crossing(source_side: np.ndarray, sink_side: np.ndarray, src, dst) -> np.ndarray:
    """Edges {p, p + e} with one endpoint on each side, as a mask over the p of ``src``."""
    return (source_side[src] & sink_side[dst]) | (sink_side[src] & source_side[dst])


def find_bonds(solid: np.ndarray, cut: np.ndarray, return_labels: bool = False) -> Bonds:
    """Bonds of a cut, given the solid mask and the source side ``cut`` (a subset of the solid).

    With ``return_labels`` the result also holds the label volume (largest bond = label 1).
    """
    solid = np.asarray(solid, dtype=bool)
    source_side = np.asarray(cut, dtype=bool) & solid
    sink_side = solid & ~source_side
    incident = np.zeros(solid.shape, dtype=bool)
    for offset in OFFSETS:
        src, dst = shifted_slices(solid.shape, offset)
        crossing = _crossing(source_side, sink_side, src, dst)
        incident[src] |= crossing
        incident[dst] |= crossing
    labels, count = ndimage.label(incident, structure=_CONNECTIVITY_26)
    costs = np.zeros(count + 1, dtype=np.int64)
    for offset, weight in zip(OFFSETS, WEIGHTS, strict=True):
        src, dst = shifted_slices(solid.shape, offset)
        crossing = _crossing(source_side, sink_side, src, dst)
        costs += int(weight) * np.bincount(labels[src][crossing], minlength=count + 1)
    order = np.argsort(-costs[1:], kind="stable")  # descending; ties keep raster order
    ordered = costs[1:][order].copy()
    if not return_labels:
        return Bonds(ordered)
    relabel = np.zeros(count + 1, dtype=np.int32)
    relabel[order + 1] = np.arange(1, count + 1, dtype=np.int32)
    return Bonds(ordered, relabel[labels])
