"""The function to call: ``min_cut`` and its results (docs/GUIDE.md explains every number).

    from openmincut import min_cut
    result = min_cut(solid)                     # solid: 3D boolean array, True = solid
    print(result.summary())
    result[0].cut_fraction, result[0].area_px2, result[0].n_bonds

Areas are given in px² (the area of one voxel face) and as a fraction of the cross-section
orthogonal to the cut axis (for axis 0: axes 1 x 2). Two optional inputs add physical units:
the voxel size (cubic voxels) gives areas in mm², and the density of the solid gives the minimum
cut density in kg/m³. Without them, no physical value is reported.
"""

from __future__ import annotations

import math
import operator
import time
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .bonds import find_bonds
from .certificate import Certificate, verify
from .cut import canonical_cuts
from .downsampling import (
    Downsampling,
    check_downsampling,
    crop_note,
    cropped_voxels,
    downsample,
    downsampled_shape,
)
from .grid import flows_view, interior, pad
from .solver import maximum_flow
from .weights import KAPPA

SMALL_BOND_PX2 = 1.0
"""Bonds smaller than one voxel face are reported separately as small bonds. They are contacts
of single voxels (face 0.18, edge 0.10, corner 0.08 px²) and necks up to about 1 x 3 voxels,
which depend strongly on noise and segmentation."""


@dataclass(frozen=True, eq=False)
class AxisResult:
    """Minimum cut between the two faces orthogonal to one array axis."""

    axis: int
    cost: int
    """Minimum cut cost C* in integer weight units (exact); area_px2 = KAPPA * cost."""
    cross_section: tuple[int, int]
    """Size of a slice orthogonal to the axis in voxels: the other two axes, in array order."""
    bond_costs: np.ndarray
    """Bond costs of the minimum cut closest to slice 0 (S_min), descending, weight units."""
    bond_costs_max: np.ndarray
    """Bond costs of the minimum cut closest to the last slice (S_max), as a diagnostic."""
    certificate: Certificate | None
    """Optimality certificate (None if the run was not certified)."""
    seconds: float
    voxel_size: float | None = None
    """Edge length of the cubic voxels in metres, if given (needed for mm² values)."""
    solid_density: float | None = None
    """Density of the solid in kg/m³, if given (needed for the minimum cut density)."""
    source_side: np.ndarray | None = None
    """With keep_labels: True for solid on the slice-0 side of the cut (original array axes)."""
    bond_labels: np.ndarray | None = None
    """With keep_labels: bond k marks its voxels with k (largest bond = 1, 0 = no bond)."""

    @property
    def cross_section_px2(self) -> int:
        """Area of the cross-section in px², i.e. the number of voxels in one slice."""
        return self.cross_section[0] * self.cross_section[1]

    @property
    def cross_section_mm2(self) -> float:
        """Area of the cross-section in mm² (needs the voxel size)."""
        return self.cross_section_px2 * self._mm2_per_px2()

    @property
    def area_px2(self) -> float:
        """Minimum cut area in px²."""
        return KAPPA * self.cost

    @property
    def area_mm2(self) -> float:
        """Minimum cut area in mm² (needs the voxel size)."""
        return self.area_px2 * self._mm2_per_px2()

    @property
    def cut_fraction(self) -> float:
        """Minimum cut area as a fraction of the cross-section.

        The estimator reads a flat, axis-aligned plane as 319 KAPPA = 0.927 of its area, so a fully
        solid sample gives about 0.93, not 1, and a small sample less, because voxels at the
        lateral faces have fewer neighbours. Compare samples of the same size.
        """
        return self.area_px2 / self.cross_section_px2

    @property
    def connected(self) -> bool:
        """False if no solid connects the two faces: the cut area is 0 and there are no bonds."""
        return self.cost > 0

    @property
    def min_cut_density(self) -> float:
        """Minimum cut density in kg/m³: the density of the solid times the cut fraction, as
        defined by Hagenmuller et al. (2014) (needs the density of the solid)."""
        if self.solid_density is None:
            raise ValueError("this result was computed without the density of the solid")
        return self.solid_density * self.cut_fraction

    @property
    def n_bonds(self) -> int:
        """Number of bonds in the reported minimum cut."""
        return int(self.bond_costs.size)

    @property
    def n_bonds_max(self) -> int:
        """Number of bonds in the equally small cut closest to the last slice."""
        return int(self.bond_costs_max.size)

    @property
    def bond_count_ambiguous(self) -> bool:
        """True if equally small cuts exist with different bond numbers (see docs/GUIDE.md)."""
        return self.n_bonds != self.n_bonds_max

    @property
    def bond_areas_px2(self) -> np.ndarray:
        """Area of each bond in px², largest first."""
        return KAPPA * self.bond_costs

    @property
    def bond_areas_mm2(self) -> np.ndarray:
        """Area of each bond in mm², largest first (needs the voxel size)."""
        return self.bond_areas_px2 * self._mm2_per_px2()

    @property
    def bond_fractions(self) -> np.ndarray:
        """Area of each bond as a fraction of the cross-section, largest first."""
        return self.bond_areas_px2 / self.cross_section_px2

    @property
    def small_bonds(self) -> np.ndarray:
        """True for each bond smaller than one voxel face (``SMALL_BOND_PX2``), largest first."""
        return self.bond_areas_px2 < SMALL_BOND_PX2

    @property
    def n_small_bonds(self) -> int:
        """Number of small bonds; they are included in ``n_bonds``."""
        return int(np.count_nonzero(self.small_bonds))

    @property
    def small_bonds_area_px2(self) -> float:
        """Total area of the small bonds in px²."""
        return float(self.bond_areas_px2[self.small_bonds].sum())

    @property
    def bond_density_per_mm2(self) -> float:
        """Number of bonds per mm² of cross-section (needs the voxel size)."""
        return self.n_bonds / self.cross_section_mm2

    def bond_statistics(self, unit: str | None = None) -> dict[str, float]:
        """Count, total, mean, median, quantiles, min and max of the bond areas.

        unit: "mm2", "px2" or "fraction" (of the cross-section). Default: mm² if the voxel size
        is known, otherwise px².
        """
        unit = unit or ("px2" if self.voxel_size is None else "mm2")
        areas = {
            "mm2": lambda: self.bond_areas_mm2,
            "px2": lambda: self.bond_areas_px2,
            "fraction": lambda: self.bond_fractions,
        }[unit]()
        if areas.size == 0:
            return {"count": 0}
        p05, p25, p50, p75, p95 = np.percentile(areas, [5, 25, 50, 75, 95])
        return {
            "count": int(areas.size),
            "total": float(areas.sum()),
            "mean": float(areas.mean()),
            "median": float(p50),
            "p05": float(p05),
            "p25": float(p25),
            "p75": float(p75),
            "p95": float(p95),
            "min": float(areas.min()),
            "max": float(areas.max()),
        }

    def to_dict(self) -> dict:
        """All numbers of this axis as a JSON-serialisable dict.

        Values in mm² appear only with a voxel size, the minimum cut density only with the
        density of the solid.
        """
        data = {
            "axis": self.axis,
            "cross_section_shape": list(self.cross_section),
            "cross_section_px2": self.cross_section_px2,
            "cost_units": self.cost,
            "cut_fraction": self.cut_fraction,
            "area_px2": self.area_px2,
            "n_bonds": self.n_bonds,
            "n_bonds_sink_closest_cut": self.n_bonds_max,
            "bond_count_ambiguous": self.bond_count_ambiguous,
            "small_bond_limit_px2": SMALL_BOND_PX2,
            "n_small_bonds": self.n_small_bonds,
            "small_bonds_area_px2": self.small_bonds_area_px2,
            "bond_fractions": self.bond_fractions.tolist(),
            "bond_areas_px2": self.bond_areas_px2.tolist(),
            "bond_statistics_px2": self.bond_statistics("px2"),
        }
        if self.voxel_size is not None:
            data |= {
                "cross_section_mm2": self.cross_section_mm2,
                "area_mm2": self.area_mm2,
                "bond_areas_mm2": self.bond_areas_mm2.tolist(),
                "small_bonds_area_mm2": self.small_bonds_area_px2 * self._mm2_per_px2(),
                "bond_statistics_mm2": self.bond_statistics("mm2"),
                "bonds_per_mm2": self.bond_density_per_mm2,
            }
        if self.solid_density is not None:
            data["min_cut_density_kg_m3"] = self.min_cut_density
        data |= {
            "certified": None if self.certificate is None else self.certificate.ok,
            "seconds": self.seconds,
        }
        return data

    def _mm2_per_px2(self) -> float:
        if self.voxel_size is None:
            raise ValueError("this result was computed without a voxel size")
        return (self.voxel_size * 1e3) ** 2


@dataclass(frozen=True, eq=False)
class MinCutResult:
    """Minimum cuts of one volume along the requested axes; ``result[axis]`` gives one axis."""

    shape: tuple[int, int, int]
    """Shape of the analysed volume: after downsampling, if that was used."""
    voxel_size: float | None
    """Edge length of the cubic voxels of the analysed volume in metres, if given (after
    downsampling: the given voxel size times the factor)."""
    solid_fraction: float
    """Solid fraction of the analysed volume."""
    axes: dict[int, AxisResult] = field(default_factory=dict)
    solid_density: float | None = None
    """Density of the solid in kg/m³, if given."""
    downsampling: Downsampling = field(default_factory=Downsampling)
    """How the analysed volume was made from the given one (factor 1: it is the given one)."""

    def __getitem__(self, axis: int) -> AxisResult:
        return self.axes[axis]

    def to_dict(self) -> dict:
        """All numbers as a JSON-serialisable dict (physical values only where their input was
        given). With downsampling, shape, voxel size and solid fraction are those of the analysed
        volume, and the original ones are listed beside the factor and method."""
        data: dict = {"shape": list(self.shape), "solid_fraction": self.solid_fraction}
        data |= self.downsampling.to_dict()
        if self.voxel_size is not None:
            data["voxel_size_m"] = self.voxel_size
        if self.solid_density is not None:
            data["solid_density_kg_m3"] = self.solid_density
        data["axes"] = {str(axis): r.to_dict() for axis, r in self.axes.items()}
        return data

    def summary(self) -> str:
        """The results as a readable table."""
        mm = self.voxel_size is not None
        density = self.solid_density is not None
        unit = "mm2" if mm else "px2"
        header = f"Volume {' x '.join(map(str, self.shape))} voxels"
        if mm:
            header += f", voxel size {self.voxel_size * 1e6:g} um"
        header += f", solid fraction {100 * self.solid_fraction:.4g} %"
        if density:
            header += f", solid density {self.solid_density:g} kg/m3"
        columns = [  # name, unit, width, value of an AxisResult
            ("axis", "", 4, lambda r: str(r.axis)),
            ("cross-section", "[px]", 13, lambda r: " x ".join(map(str, r.cross_section))),
            ("cut area", "[%]", 9, lambda r: f"{100 * r.cut_fraction:.4g}"),
            ("cut area", f"[{unit}]", 11, lambda r: f"{r.area_mm2 if mm else r.area_px2:.5g}"),
        ]
        if density:
            columns.append(("min cut density", "[kg/m3]", 15, lambda r: f"{r.min_cut_density:.4g}"))
        columns += [
            ("bonds", "", 6, lambda r: str(r.n_bonds)),
            ("small bonds", "[<1 px2]", 11, lambda r: str(r.n_small_bonds)),
            ("mean bond", f"[{unit}]", 10, lambda r: _bond_stat(r, "mean")),
            ("largest bond", f"[{unit}]", 12, lambda r: _bond_stat(r, "max")),
            ("certified", "", 9, _certified),
            ("time", "", 7, lambda r: f"{r.seconds:.1f}s"),
        ]
        widths = [width for _, _, width, _ in columns]
        lines = [
            header,
            *self._downsampling_lines(),
            "",
            _row([name for name, _, _, _ in columns], widths),
            _row([unit for _, unit, _, _ in columns], widths),
        ]
        notes = []
        for axis, r in self.axes.items():
            lines.append(_row([value(r) for _, _, _, value in columns], widths))
            if not r.connected:
                notes.append(
                    f"Axis {axis}: no solid connects the two faces, so the cut area is 0 and "
                    "there are no bonds."
                )
            if r.bond_count_ambiguous:
                notes.append(
                    f"Axis {axis}: several cuts are equally small; the one closest to slice 0 has "
                    f"{r.n_bonds} bonds, the one closest to the last slice {r.n_bonds_max}."
                )
        lines += [
            "",
            "cut area [%]: share of the cross-section orthogonal to the axis.",
            "small bonds: bonds smaller than one voxel face, e.g. contacts of single voxels;",
            "             included in bonds, sensitive to noise and segmentation.",
        ]
        if not mm:
            lines.append("px2: the area of one voxel face. Give the voxel size for mm2.")
        return "\n".join(lines + (["", *notes] if notes else []))

    def _downsampling_lines(self) -> list[str]:
        d = self.downsampling
        if not d.used:
            return []
        shape = " x ".join(map(str, d.original_shape))
        line = f"Downsampled by {d.factor} ({d.method}) from {shape} voxels"
        if d.original_voxel_size is not None:
            line += f" of {d.original_voxel_size * 1e6:g} um"
        line += f", solid fraction {100 * d.original_solid_fraction:.4g} % before"
        if d.cropped_voxels:
            line += f"; {d.cropped_voxels} voxels at the ends of the axes cropped"
        return [line]


def _bond_stat(r: AxisResult, key: str) -> str:
    return f"{r.bond_statistics()[key]:.4g}" if r.n_bonds else "-"


def _certified(r: AxisResult) -> str:
    return "-" if r.certificate is None else ("yes" if r.certificate.ok else "NO")


def _row(cells: list[str], widths: list[int]) -> str:
    return "  ".join(
        f"{cell:>{width}s}" for cell, width in zip(cells, widths, strict=True)
    ).rstrip()


def as_solid(volume: np.ndarray) -> np.ndarray:
    """The solid of a volume as a bool array: 0 is void, every other value is solid.

    So masks (0/1, 0/255, True/False), label volumes (e.g. 0/1/2) and the label files of
    ``openmincut.labels`` all give their solid. NaN raises ValueError: it is neither 0 nor a value.
    A grey-value image is not rejected, but nearly all of it would be solid: segment it first.
    """
    volume = np.asarray(volume)
    if volume.dtype == bool:
        return volume  # no copy: at 1000³ that would be another GB
    if volume.dtype.kind not in "biuf":
        raise ValueError(f"expected a volume of numbers or booleans, got dtype {volume.dtype}")
    if volume.dtype.kind == "f" and volume.size and np.isnan(volume.min()):  # min() keeps a NaN
        raise ValueError("the volume contains NaN; expected 0 for void and other values for solid")
    return volume != 0


def _axes(axes: Iterable[int] | int | None, shape: tuple[int, ...]) -> tuple[int, ...]:
    """The axes to cut along, each once: those given, or every axis at least two voxels thick."""
    if axes is None:
        thick = tuple(axis for axis in range(3) if shape[axis] >= 2)
        if not thick:
            raise ValueError(f"every axis of the volume {shape} is only one voxel thick")
        return thick
    try:
        axes = tuple(axes)
    except TypeError:  # one axis, not several
        axes = (axes,)
    checked = []
    for axis in axes:
        try:
            axis = operator.index(axis)  # 0.5 or "1" are errors, not 0 or 1
        except TypeError:
            raise ValueError(f"axes must be the integers 0, 1 or 2, got {axis!r}") from None
        if axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1 or 2, got {axis}")
        checked.append(axis)
    return tuple(dict.fromkeys(checked))


def physical_inputs(
    voxel_size: float | None, solid_density: float | None, *, voxel_um: float | None = None
) -> tuple[float | None, float | None]:
    """Validate physical inputs and convert the optional micrometre input to metres."""
    if voxel_um is not None:
        if voxel_size is not None:
            raise ValueError("give either voxel_um (micrometres) or voxel_size (metres), not both")
        voxel_size = _positive(voxel_um, "voxel_um") * 1e-6
    voxel_size = _positive(voxel_size, "voxel_size")
    solid_density = _positive(solid_density, "solid_density")
    if voxel_size is not None and voxel_size >= 1e-2:
        warnings.warn(
            f"voxel_size is in metres: {voxel_size:g} m means voxels of {voxel_size * 1e2:g} cm. "
            "For micrometres, use voxel_um instead.",
            stacklevel=3,
        )
    if solid_density is not None and solid_density < 50:
        warnings.warn(
            f"solid_density is in kg/m³ (ice: 917); {solid_density:g} looks like g/cm³.",
            stacklevel=3,
        )
    return voxel_size, solid_density


def _positive(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive number, got {value:g}")
    return value


def solve_axis(
    solid: np.ndarray,
    axis: int,
    certify: bool = True,
    keep_labels: bool = False,
    voxel_size: float | None = None,
    solid_density: float | None = None,
) -> AxisResult:
    """Minimum cut between the two faces orthogonal to ``axis`` (see ``min_cut``).

    ``solid`` should already be checked with ``as_solid``; here any nonzero value is solid.
    """
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis}")
    voxel_size = _positive(voxel_size, "voxel_size")
    solid_density = _positive(solid_density, "solid_density")
    start = time.perf_counter()
    mask = pad(np.moveaxis(np.asarray(solid), axis, 0))
    if mask.shape[0] < 4:
        raise ValueError(f"axis {axis} needs at least 2 slices")
    cost, flow = maximum_flow(mask)
    s_min, s_max = canonical_cuts(mask, flow)
    inner = interior(mask).view(bool)
    certificate = None
    if certify:
        # The certificate reads the caller's volume, not the solver's padded copy, so it also
        # checks the conversion of the input. Both reported cuts must be minimal.
        original = np.asarray(solid)
        original = np.moveaxis(original if original.dtype == bool else original != 0, axis, 0)
        flows = flows_view(flow, mask.shape)
        certificate = verify(original, flows, s_min)
        certificate_max = verify(original, flows, s_max)
        for name, c in (("S_min", certificate), ("S_max", certificate_max)):
            if not c.ok or c.flow_value != cost:
                raise RuntimeError(
                    f"optimality certificate failed for {name} along axis {axis}: {c}"
                )
    del flow
    bonds_min = find_bonds(inner, s_min, return_labels=keep_labels)
    bonds_max = find_bonds(inner, s_max)
    if certify and not bonds_min.total == bonds_max.total == cost:
        raise RuntimeError(
            f"bond costs do not add up to the cut cost along axis {axis}: "
            f"{bonds_min.total} and {bonds_max.total} instead of {cost}"
        )
    return AxisResult(
        axis=axis,
        cost=cost,
        cross_section=(inner.shape[1], inner.shape[2]),
        bond_costs=bonds_min.costs,
        bond_costs_max=bonds_max.costs,
        certificate=certificate,
        seconds=time.perf_counter() - start,
        voxel_size=voxel_size,
        solid_density=solid_density,
        source_side=np.moveaxis(s_min, 0, axis) if keep_labels else None,
        bond_labels=np.moveaxis(bonds_min.labels, 0, axis) if keep_labels else None,
    )


def min_cut(
    solid: np.ndarray,
    voxel_size: float | None = None,
    solid_density: float | None = None,
    axes: Iterable[int] | int | None = None,
    certify: bool = True,
    keep_labels: bool = False,
    *,
    voxel_um: float | None = None,
    downsample_factor: int | None = None,
    downsample_method: str | None = None,
) -> MinCutResult:
    """Minimum cut area and bonds of a segmented volume along each requested array axis.

    solid:         3D array: 0 = void (e.g. air), every other value or True = solid (e.g. ice),
                   see ``as_solid``. Segment grey-value images first.
    voxel_um:      edge length of the cubic voxels in micrometres (optional; adds areas in mm²),
                   matching the terminal option --voxel-um.
    voxel_size:    alternative voxel edge length in metres, for existing scripts. Give only one
                   of voxel_um and voxel_size. Results store voxel_size in metres.
    solid_density: density of the solid in kg/m³, e.g. 917 for ice (optional; adds the minimum
                   cut density).
    axes:          array axes to cut along, e.g. (0, 2) or 1; no axis is assumed to be vertical.
                   Default: every axis at least two voxels thick (a thinner axis is skipped;
                   asking for it explicitly raises ValueError).
    certify:       check every result with the independent optimality certificate.
    keep_labels:   also return the cut side and bond label volumes, e.g. for plotting or for
                   ``openmincut.labels.write_labels``.
    downsample_factor, downsample_method: reduce the volume first, to save memory and time
                   (see ``downsample``). Both are needed: a factor above 1 without a method, and a
                   method without a factor, raise ValueError; factor 1 changes nothing. The cut is
                   that of the reduced volume, whose voxels are ``downsample_factor`` times larger:
                   the voxel size is multiplied by the factor, and ``shape``, ``solid_fraction``
                   and the areas refer to the reduced volume. ``result.downsampling`` records the
                   original shape, voxel size and solid fraction, and the cropped voxels.
    """
    solid = np.asarray(solid)
    if solid.ndim != 3:
        raise ValueError(f"expected a 3D volume, got shape {solid.shape}")
    factor, method = check_downsampling(downsample_factor, downsample_method)
    axes = _axes(axes, downsampled_shape(solid.shape, factor))
    solid = as_solid(solid)
    voxel_size, solid_density = physical_inputs(voxel_size, solid_density, voxel_um=voxel_um)
    reduction = Downsampling()
    if factor > 1:
        reduction = Downsampling(
            factor=factor,
            method=method,
            original_shape=tuple(int(n) for n in solid.shape),
            cropped_voxels=cropped_voxels(solid.shape, factor),
            original_voxel_size=voxel_size,
            original_solid_fraction=float(np.count_nonzero(solid)) / solid.size,
        )
        if reduction.cropped_voxels:
            note = crop_note(solid.shape, factor)
            warnings.warn(f"downsampling by {factor}: {note}", stacklevel=2)
        solid = downsample(solid, factor, method)
        voxel_size = None if voxel_size is None else voxel_size * factor
    results = {
        axis: solve_axis(solid, axis, certify, keep_labels, voxel_size, solid_density)
        for axis in axes
    }
    return MinCutResult(
        shape=tuple(int(n) for n in solid.shape),
        voxel_size=voxel_size,
        solid_fraction=float(np.count_nonzero(solid)) / solid.size,
        axes=results,
        solid_density=solid_density,
        downsampling=reduction,
    )
