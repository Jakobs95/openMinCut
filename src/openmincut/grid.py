"""Grid helpers: shifted views, padding and linear neighbour offsets (docs/METHOD.md, section 1)."""

from __future__ import annotations

import numpy as np

from .weights import OFFSETS


def shifted_slices(shape: tuple[int, ...], offset) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    """Slices (src, dst) such that ``a[src]`` and ``a[dst]`` pair every voxel p with p + offset.

    Only pairs with both voxels inside the array are included.
    """
    src = tuple(slice(max(0, -d), n - max(0, d)) for n, d in zip(shape, offset, strict=True))
    dst = tuple(slice(max(0, d), n - max(0, -d)) for n, d in zip(shape, offset, strict=True))
    return src, dst


def pad(solid: np.ndarray) -> np.ndarray:
    """Copy a 3D solid mask into a C-contiguous uint8 array (1 = solid) with a void border."""
    solid = np.asarray(solid)
    if solid.ndim != 3:
        raise ValueError(f"expected a 3D volume, got shape {solid.shape}")
    padded = np.zeros(tuple(n + 2 for n in solid.shape), dtype=np.uint8)
    padded[1:-1, 1:-1, 1:-1] = solid != 0
    return padded


def interior(a: np.ndarray) -> np.ndarray:
    """View of the unpadded part of a padded 3D array (or of its first three axes)."""
    return a[1:-1, 1:-1, 1:-1]


def linear_offsets(padded_shape: tuple[int, int, int]) -> np.ndarray:
    """Linear index offsets of ``OFFSETS`` in a C-ordered array of the given shape."""
    _, n1, n2 = padded_shape
    return (OFFSETS[:, 0] * (n1 * n2) + OFFSETS[:, 1] * n2 + OFFSETS[:, 2]).astype(np.int64)


def flows_view(flow: np.ndarray, padded_shape: tuple[int, int, int]) -> np.ndarray:
    """View a solver flow array (N, 13) as (n0, n1, n2, 13) on the unpadded voxels."""
    return interior(flow.reshape(*padded_shape, flow.shape[1]))
