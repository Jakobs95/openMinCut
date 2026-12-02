"""Reading segmented volumes from files: numpy (.npy, .npz) and MetaIO (.mhd, .mha).

0 is void and every other value solid (see ``api.as_solid``), so masks and label volumes are read
alike.

``inspect_volume`` reads only the header (shape, voxel size), so that the memory of every cut can
be planned before any volume is loaded; ``read_volume`` loads the solid as a bool array.

MetaIO needs SimpleITK, an optional extra: ``uv sync --extra metaio``. Its arrays are returned in
the order SimpleITK gives them, (z, y, x), and its header spacing is taken as millimetres (the ITK
convention), so .mhd files give physical areas without ``--voxel-um``. A header without
ElementSpacing gives no voxel size, and non-cubic voxels are rejected unless the voxel size is
given.
"""

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .api import as_solid

NUMPY = (".npy", ".npz")
METAIO = (".mhd", ".mha")
SUFFIXES = NUMPY + METAIO
CUBIC_RTOL = 1e-4
"""Tolerance of the cubic-voxel check of a MetaIO header: its three spacings count as equal if they
differ from the first (x) spacing by at most this fraction (header rounding, e.g. 0.029099 against
0.0291 mm). The x spacing is then the voxel size, so a voxel face is off by at most 2e-4 in area."""

CONVERT = """openMinCut reads 3D numpy arrays (.npy, .npz) and MetaIO images (.mhd, .mha). Convert other
files once, e.g.:
  TIFF stack: uv run --with tifffile python -c "import numpy, tifffile; numpy.save('sample.npy', tifffile.imread('sample.tif'))"
  raw file:   uv run python -c "import numpy; numpy.save('sample.npy', numpy.fromfile('sample.raw', dtype=numpy.uint8).reshape(NZ, NY, NX))"
(see docs/GUIDE.md, section 3)"""  # noqa: E501


class VolumeError(ValueError):
    """A problem of a volume file that has a message of its own (not a damaged or foreign file)."""


@dataclass(frozen=True)
class VolumeInfo:
    path: Path
    shape: tuple[int, int, int]
    voxel_size: float | None
    """Edge length of the cubic voxels in metres, from a MetaIO header. None for numpy files, for a
    header without ElementSpacing and for a non-cubic header whose voxel size was given instead."""
    data_files: tuple[Path, ...]
    """The files holding the volume: the file itself, and for MetaIO also its voxel data file."""
    notes: tuple[str, ...] = ()
    """What the header says that the user should hear, e.g. a voxel size that was replaced."""

    @property
    def n_voxels(self) -> int:
        return math.prod(self.shape)


def inspect_volume(path: Path, voxel_size: float | None = None) -> VolumeInfo:
    """Shape and voxel size of a volume file, without loading its voxels. ValueError if the file
    is missing, of another format, or not 3D.

    voxel_size: the edge length of the cubic voxels in metres that the caller uses instead of the
    header's. It makes a non-cubic MetaIO header acceptable; a header that disagrees with it is
    reported in ``VolumeInfo.notes``.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    suffix = path.suffix.lower()
    if suffix not in SUFFIXES:
        raise ValueError(f"{path} is not a .npy, .npz, .mhd or .mha file.\n{CONVERT}")
    spacing, data_files = None, (path,)
    try:
        if suffix in NUMPY:
            shape, _ = _numpy_header(path)
        else:
            shape, spacing, data_files = _metaio_header(path)
            missing = [f.name for f in data_files if not f.exists()]
            if missing:
                raise VolumeError(
                    f"{path}: its data file {missing[0]} is missing; keep it beside the header"
                )
    except VolumeError:
        raise
    except (ValueError, OSError, zipfile.BadZipFile) as exc:  # e.g. a renamed file
        kind = "a numpy array file" if suffix in NUMPY else "a readable MetaIO file"
        raise ValueError(f"{path} is not {kind} ({exc}).\n{CONVERT}") from None
    if len(shape) != 3:
        raise ValueError(f"{path} holds a {len(shape)}D array; a 3D volume is needed")
    header_size, notes = None, ()
    if suffix in METAIO:
        header_size, notes = _header_voxel_size(path, spacing, voxel_size)
    return VolumeInfo(path, tuple(int(n) for n in shape), header_size, data_files, notes)


def read_volume(path: Path) -> np.ndarray:
    """The solid of a volume file as a 3D bool array (see ``api.as_solid``)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in NUMPY:
        _, name = _numpy_header(path)  # clear errors before anything is loaded
        if suffix == ".npy":
            array = np.load(path, mmap_mode="r", allow_pickle=False)  # read once by as_solid
        else:
            with np.load(path, allow_pickle=False) as data:
                array = data[name]
    else:
        sitk = _simpleitk()
        array = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    if array.ndim != 3:
        raise ValueError(f"{path} holds a {array.ndim}D array; a 3D volume is needed")
    return np.ascontiguousarray(as_solid(array))


def _numpy_header(path: Path) -> tuple[tuple[int, ...], str | None]:
    """Shape of the array in a .npy or .npz file and, for .npz, its name, from the headers only.

    VolumeError if the array is not numeric (e.g. objects or strings) or if a .npz holds several
    arrays."""
    if path.suffix.lower() == ".npy":
        with path.open("rb") as stream:
            _check_dtype(path, _read_header(stream)[1])
        return np.load(path, mmap_mode="r", allow_pickle=False).shape, None  # also checks the size
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if not names:
            raise ValueError("the archive is empty")
        if len(names) > 1:
            listed = ", ".join(n.removesuffix(".npy") for n in names)
            raise VolumeError(
                f"{path} holds several arrays ({listed}); save the volume alone, "
                "e.g. numpy.savez('sample.npz', volume=array)"
            )
        with archive.open(names[0]) as stream:
            shape, dtype = _read_header(stream)
    _check_dtype(path, dtype)
    return shape, names[0].removesuffix(".npy")


def _read_header(stream) -> tuple[tuple[int, ...], np.dtype]:
    if np.lib.format.read_magic(stream) == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    else:
        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
    return shape, dtype


def _check_dtype(path: Path, dtype: np.dtype) -> None:
    if dtype.kind not in "biuf":
        raise VolumeError(
            f"{path} holds {dtype} values, not numbers; a volume of numbers is needed "
            "(0 = void, any other value = solid)"
        )


def _metaio_header(path: Path):
    """Shape (z, y, x), spacing in mm (None if the header gives none) and data files."""
    sitk = _simpleitk()
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    if reader.GetNumberOfComponents() != 1:
        raise ValueError("expected a scalar image")
    keys = _metaio_keys(path)
    # without either key, ITK reports 1 mm, which would pass for a measured voxel size
    spacing = reader.GetSpacing() if {"ElementSpacing", "ElementSize"} & keys.keys() else None
    files = [path]
    if keys.get("ElementDataFile", "") not in ("LOCAL", ""):
        files.append(path.parent / keys["ElementDataFile"])
    return tuple(reversed(reader.GetSize())), spacing, tuple(files)


def _metaio_keys(path: Path) -> dict[str, str]:
    """The header lines ``key = value`` up to ElementDataFile, which MetaIO requires to be the last
    tag (an .mha continues with the voxel data there, which is not read)."""
    keys = {}
    with path.open("rb") as stream:
        for line in stream:
            key, _, value = line.decode("utf-8", errors="replace").partition("=")
            keys[key.strip()] = value.strip()
            if key.strip() == "ElementDataFile":
                break
    return keys


def _header_voxel_size(
    path: Path, spacing: tuple[float, ...] | None, given: float | None
) -> tuple[float | None, tuple[str, ...]]:
    """The voxel size in metres of a MetaIO header, and what to tell the user about it. ``given``
    is the voxel size in metres that the caller uses instead."""
    if spacing is None:
        note = "the header has no ElementSpacing, so it gives no voxel size (pass --voxel-um)"
        return None, (() if given is not None else (note,))
    if max(abs(s / spacing[0] - 1) for s in spacing) > CUBIC_RTOL:
        shown = " x ".join(f"{s:g}" for s in spacing)
        if given is None:
            raise VolumeError(
                f"{path}: voxels must be cubic, but the header gives {shown} mm. Resample to "
                "cubic voxels, or pass --voxel-um (voxel_um in Python) if the header is wrong"
            )
        return None, (f"the header gives voxels of {shown} mm; the given {given * 1e6:g} um "
                      "are used as cubes",)  # fmt: skip
    size = spacing[0] * 1e-3
    if given is not None and not math.isclose(size, given, rel_tol=CUBIC_RTOL):
        return size, (f"the header gives voxels of {size * 1e6:g} um; the given "
                      f"{given * 1e6:g} um are used instead",)  # fmt: skip
    return size, ()


def metaio_geometry(path: Path) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Origin, direction (row-major 3 x 3) and spacing in mm of a MetaIO image, from its header."""
    reader = _simpleitk().ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader.GetOrigin(), reader.GetDirection(), reader.GetSpacing()


def _simpleitk(purpose: str = "reading MetaIO files (.mhd, .mha)"):
    try:
        import SimpleITK
    except ImportError:
        raise ValueError(f"{purpose} needs SimpleITK: run `uv sync --extra metaio`") from None
    return SimpleITK
