"""Reduce the resolution of a segmented volume before the cut (``downsample``).

The cut of a 1000³ volume needs tens of GB and hours; a volume reduced by a factor of 2 has an
eighth of the voxels. The result is no longer the cut of the original: its voxel size is ``factor``
times larger and thin structures are lost, so a reduced volume has to be reported as such.
``min_cut`` and ``openmincut analyse`` do this, via ``downsample_factor`` / ``--downsample``, and
record the setup in their results.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

import numpy as np

METHODS = ("majority", "decimate")
NONE = "none"
"""Recorded as the method of a volume that was not reduced (together with factor 1)."""
CHUNK_VOXELS = 2**26
"""Voxels of the original volume that ``downsample`` reduces at a time; bounds its temporary
arrays (a few bytes per voxel of the chunk, divided by factor³) at 1000³ voxels."""
METHOD_HELP = (
    "'majority' (a block of factor x factor x factor voxels is solid if at least half of it "
    "is solid) or "
    "'decimate' (the first voxel of each block, like volume[::factor, ::factor, ::factor])"
)


@dataclass(frozen=True)
class Downsampling:
    """How the analysed volume was made from the volume that was given (not reduced: factor 1)."""

    factor: int = 1
    method: str = NONE
    original_shape: tuple[int, int, int] | None = None
    """Shape of the volume that was given (None if it was not reduced: ``MinCutResult.shape``)."""
    cropped_voxels: int = 0
    """Voxels of the original volume left out because a side is not a multiple of the factor."""
    original_voxel_size: float | None = None
    """Edge length of the voxels of the original volume in metres, if known."""
    original_solid_fraction: float | None = None
    """Solid fraction of the original volume (None if it was not reduced)."""

    @property
    def used(self) -> bool:
        return self.factor > 1

    def to_dict(self) -> dict:
        """The setup for JSON: always the factor and method; the rest only if the volume was
        reduced."""
        data: dict = {"downsample_factor": self.factor, "downsample_method": self.method}
        if self.used:
            data |= {"original_shape": list(self.original_shape or ()),
                     "cropped_voxels": self.cropped_voxels,
                     "original_solid_fraction": self.original_solid_fraction}  # fmt: skip
            if self.original_voxel_size is not None:
                data["original_voxel_size_m"] = self.original_voxel_size
        return data


def check_downsampling(factor: int | None, method: str | None) -> tuple[int, str]:
    """The setup as recorded, ``(factor, method)`` or ``(1, "none")`` if nothing is reduced.

    ValueError for a factor that is not a whole number of at least 1, for an unknown method, for a
    factor above 1 without a method and for a method without a factor. Factor 1 reduces nothing.
    """
    if factor is not None:
        try:
            value = operator.index(factor)  # 2.5 or "2" are errors, not 2
        except TypeError:
            value = 0
        if isinstance(factor, bool) or value < 1:
            raise ValueError(
                f"the downsample factor must be a whole number of at least 1, got {factor!r}"
            )
        factor = value
    if method is not None and method not in METHODS:
        raise ValueError(f"unknown downsample method {method!r}; choose {METHOD_HELP}")
    if factor is None and method is not None:
        raise ValueError(f"the downsample method {method!r} needs a downsample factor")
    if factor is not None and factor > 1 and method is None:
        raise ValueError(f"downsampling by {factor} needs a downsample method: {METHOD_HELP}")
    if factor is None or factor == 1:
        return 1, NONE
    return factor, method  # type: ignore[return-value]


def downsampled_shape(shape: tuple[int, ...], factor: int) -> tuple[int, ...]:
    """The shape after ``downsample``: every side divided by the factor, rounded down."""
    for axis, n in enumerate(shape):
        if n < factor:
            raise ValueError(
                f"the downsample factor {factor} is larger than axis {axis} ({n} voxels)"
            )
    return tuple(n // factor for n in shape)


def cropped_voxels(shape: tuple[int, ...], factor: int) -> int:
    """The voxels ``downsample`` leaves out because a side is not a multiple of the factor."""
    return math.prod(shape) - math.prod(n // factor * factor for n in shape)


def crop_note(shape: tuple[int, ...], factor: int) -> str:
    """Which voxel layers ``downsample`` leaves out at the end of each axis ("" if none)."""
    layers = [f"{n % factor} {'layer' if n % factor == 1 else 'layers'} of axis {a}"
              for a, n in enumerate(shape) if n % factor]  # fmt: skip
    return f"the trailing voxels are cropped ({', '.join(layers)})" if layers else ""


def folder_tag(factor: int, method: str) -> str:
    """Added to the default names of the results of a reduced volume: "" or e.g. "_ds2_majority"."""
    return f"_ds{factor}_{method}" if factor > 1 else ""


def downsample(volume: np.ndarray, factor: int, method: str) -> np.ndarray:
    """The solid with ``factor`` times fewer voxels along every axis, as a bool array.

    volume:  3D array: 0 = void, every other value or True = solid (see ``api.as_solid``).
    factor:  whole number of at least 1; each block of factor x factor x factor voxels becomes one
             voxel. Factor 1 returns the volume itself.
    method:  required, there is no default. ``"majority"``: a block is solid if at least half of its
             voxels are solid, so ties (exactly half, which happens only for even factors) become
             solid. This tie rule raises the solid fraction slightly, and a majority vote does not
             preserve the solid fraction in general (structures thinner than about half a block
             vanish), so compare ``mean`` before and after. ``"decimate"``: the first voxel of each
             block, i.e. ``volume[::factor, ::factor, ::factor]``, as used for the data of Dick et
             al.; fast and without a bias of its own, but thin structures are kept or lost by
             chance.

    A side that is not a multiple of the factor loses its trailing voxels (the result has
    ``n // factor`` voxels there, for both methods; ``crop_note`` says which). ValueError for a
    factor larger than a side.
    """
    from .api import as_solid  # here, not at the top: api imports this module

    factor, _ = check_downsampling(factor, method)  # the method is checked even for factor 1
    if method is None:
        raise ValueError(f"a downsample method is required: {METHOD_HELP}")
    solid = as_solid(volume)
    if solid.ndim != 3:
        raise ValueError(f"expected a 3D volume, got shape {solid.shape}")
    shape = downsampled_shape(solid.shape, factor)
    if factor == 1:
        return solid
    m0, m1, m2 = shape
    if method == "decimate":
        return np.ascontiguousarray(solid[: m0 * factor : factor, : m1 * factor : factor,
                                          : m2 * factor : factor])  # fmt: skip
    needed = (factor**3 + 1) // 2  # solid voxels for a mean of at least 0.5: ties are solid
    counts = np.min_scalar_type(factor**3)
    result = np.empty(shape, dtype=bool)
    step = max(1, CHUNK_VOXELS // (m1 * m2 * factor**3))  # slices of the result at a time
    for i in range(0, m0, step):
        j = min(i + step, m0)
        blocks = solid[i * factor : j * factor, : m1 * factor, : m2 * factor]
        blocks = blocks.reshape(j - i, factor, m1, factor, m2, factor)
        result[i:j] = blocks.sum(axis=(1, 3, 5), dtype=counts) >= needed
    return result
