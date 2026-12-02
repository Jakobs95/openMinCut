"""The cut sides of every axis in one label volume (``openmincut analyse --labels``).

0 is void. A solid voxel holds one decimal digit per axis: the ones for axis 0, the tens for axis 1
and the hundreds for axis 2. A digit is

    1   on the slice-0 side of the cut along that axis
    2   the rest of the solid (beyond the cut, and solid that touches neither face)
    0   the axis was not cut

For example 121: before the cuts of axes 0 and 2, beyond the cut of axis 1. With only axis 0 cut,
the values are 0, 1 and 2. The cut is the reported one, the minimum cut closest to slice 0, on the
voxels of the analysed volume (after downsampling, if any). Every solid voxel is nonzero, so
openMinCut reads a label file back as the same solid.

    result = min_cut(solid, keep_labels=True)
    write_labels("scan_labels.mhd", solid, result)  # + scan_labels.zraw; needs SimpleITK
    labels = side_labels(solid, result)             # the same volume as an array
    cut_side(labels, 1)                             # the digit of axis 1: 1, 2 or 0 per voxel
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .api import MinCutResult, as_solid
from .volumes import _metaio_keys, _simpleitk

SIMPLEITK_PURPOSE = "writing the label file (--labels)"


def check_simpleitk() -> None:
    """ValueError with the install command if SimpleITK, which writes the label file, is missing."""
    _simpleitk(SIMPLEITK_PURPOSE)


def side_labels(solid: np.ndarray, result: MinCutResult) -> np.ndarray:
    """The label volume of ``result`` as a uint8 array (see above).

    result: computed with ``keep_labels=True``. solid: the volume that was cut; after downsampling,
    the reduced one (``downsample``).
    """
    solid = as_solid(solid)
    if solid.shape != tuple(result.shape):
        raise ValueError(
            f"the volume has the shape {solid.shape}, the result {tuple(result.shape)}: give the "
            "volume that was cut (after downsampling: downsample(solid, factor, method))"
        )
    labels = np.zeros(solid.shape, dtype=np.uint8)
    for axis, r in result.axes.items():
        if r.source_side is None:
            raise ValueError("compute the result with keep_labels=True to make its label volume")
        digit = np.uint8(10**axis)
        np.add(labels, digit, out=labels, where=solid)  # 1 on both sides of the cut ...
        beyond = ~r.source_side
        beyond &= solid
        np.add(labels, digit, out=labels, where=beyond)  # ... and 2 beyond it
    return labels


def cut_side(labels: np.ndarray, axis: int) -> np.ndarray:
    """The digit of one axis in a label volume: 1 on the slice-0 side of its cut, 2 the rest of the
    solid, 0 void (or the axis was not cut)."""
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis}")
    return np.asarray(labels) // 10**axis % 10


def write_labels(
    path: Path | str,
    solid: np.ndarray,
    result: MinCutResult,
    *,
    origin: Sequence[float] | None = None,
    direction: Sequence[float] | None = None,
) -> Path:
    """Write the label volume of ``result`` (``side_labels``) as a compressed MetaIO file: the
    header ``path`` (.mhd) and its voxel data (.zraw) beside it. Returns the header's path.

    The header gives the voxel size in mm (no ElementSpacing without one), the meaning of the
    values and the axes that were cut. origin, direction: the position of the volume, as MetaIO
    Offset (mm) and TransformMatrix (row-major 3 x 3), e.g. those of the scan; default 0 and the
    identity. Needs SimpleITK.
    """
    path = Path(path)
    if path.suffix.lower() != ".mhd":
        raise ValueError(f"a label file is a MetaIO header: give a name ending in .mhd, not {path}")
    sitk = _simpleitk(SIMPLEITK_PURPOSE)
    image = sitk.GetImageFromArray(side_labels(solid, result))  # (z, y, x), as volumes reads it
    if result.voxel_size is not None:  # MetaIO spacing is in mm; 0.01, not 0.0099999999999999985
        image.SetSpacing((float(f"{result.voxel_size * 1e3:.12g}"),) * 3)
    if origin is not None:
        image.SetOrigin([float(v) for v in origin])
    if direction is not None:
        image.SetDirection([float(v) for v in direction])
    for key, value in _header(result).items():
        image.SetMetaData(key, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    # written in a folder beside it first: a stopped run leaves no header without complete data
    with tempfile.TemporaryDirectory(prefix=".labels-", dir=path.parent) as folder:
        header = Path(folder) / path.name
        sitk.WriteImage(image, str(header), True)
        if result.voxel_size is None:  # SimpleITK writes 1 mm, which would pass for a voxel size
            _drop_spacing(header)
        data = header.parent / _metaio_keys(header)["ElementDataFile"]
        data.replace(path.parent / data.name)
        header.replace(path)
    return path


def _header(result: MinCutResult) -> dict[str, str]:
    """openMinCut's lines in the header (MetaIO readers skip keys they do not know)."""
    axes = " ".join(map(str, sorted(result.axes)))
    header = {
        "openMinCut_values": "0 void; solid: one digit per axis, ones axis 0, tens axis 1, "
        "hundreds axis 2",
        "openMinCut_digits": "1 slice-0 side of the cut, 2 rest of the solid, 0 axis not cut",
        "openMinCut_axes": f"{axes} (array axes of this file: 0 z, 1 y, 2 x)",
        "openMinCut_cut": "the minimum cut closest to slice 0",
        "openMinCut_version": version("openmincut"),
    }
    d = result.downsampling
    if d.used:
        header["openMinCut_downsampling"] = f"factor {d.factor}, {d.method}"
    return header


def _drop_spacing(header: Path) -> None:
    lines = header.read_bytes().splitlines(keepends=True)
    header.write_bytes(b"".join(line for line in lines if not line.startswith(b"ElementSpacing")))
