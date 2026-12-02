"""Code validation: 16 synthetic volumes with exactly known minimum cuts (``openmincut validate``).

Most volumes are boxes with three different side lengths (64 x 48 x 40 by default), so that every
axis has its own length and cross-section.

``generate`` writes the volumes and manifest.json (the expected results). ``run`` analyses every
volume, compares exactly, and writes report.md plus one figure per case and an overview.

Every expected result follows from a closed form (docs/VERIFICATION.md, sections 6 and 7). The
test suite checks each of them against independent oracles. The volumes (.npy, optionally raw
uint8) and manifest.json are plain files, so they can also validate other implementations.

The expected values use their own reference weights and kappa (``REFERENCE_WEIGHTS``,
``KAPPA_REFERENCE``), not those of ``weights.py``; ``run`` reports a difference as a failure.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np

from . import synthetic as syn
from .api import AxisResult, min_cut
from .batch import cut_memory
from .parallel import Task, run_tasks
from .weights import CORNER, EDGE, FACE, KAPPA, WEIGHT_BY_CLASS, WEIGHTS

DEFAULT_SIZE = 64
MANIFEST_FORMAT = 4
"""Version of the case set and manifest layout; `openmincut validate` rewrites older manifests."""
COLUMN_SIZES = [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (4, 4), (1, 5), (6, 6)]

# The expected values use these reference constants, written out here and in synthetic.py. They
# are not taken from weights.py: a changed weight or kappa must fail the validation.
REFERENCE_WEIGHTS = {"face": syn.W_FACE, "edge": syn.W_EDGE, "corner": syn.W_CORNER}
"""Integer weights of the face (63), edge (36) and corner (28) neighbours."""
KAPPA_REFERENCE = 2 / (
    3 * syn.W_FACE + 6 * syn.W_EDGE * math.sqrt(2) + 4 * syn.W_CORNER * math.sqrt(3)
)
"""px² per weight unit (about 2.905e-3): 2 / sum(W |e|) over the 13 offsets (docs/METHOD.md)."""
REFERENCE_VOXEL_UM = 50.0
"""Voxel size (µm) of the area check in mm²: the area must be KAPPA_REFERENCE * cost * 0.05²."""


@dataclass(frozen=True)
class Expected:
    """Exact result along one axis, in integer weight units."""

    cost: int
    bond_costs: tuple[int, ...]
    """Bond costs of the source-closest minimum cut S_min, descending."""
    bond_costs_max: tuple[int, ...]
    """Bond costs of the sink-closest minimum cut S_max, descending."""


@dataclass(frozen=True, eq=False)
class ValidationCase:
    id: str
    name: str
    summary: str
    """What the volume represents and what it tests."""
    derivation: str
    """Why the expected values are exact."""
    solid: np.ndarray
    expected: dict[int, Expected]
    """Expected result per array axis (only axes with an exactly known result)."""


def _expected(case: syn.Case) -> dict[int, Expected]:
    expected = {0: Expected(case.cost, case.bond_costs, case.expected_max)}
    for axis in (1, 2):
        cost, bonds = case.lateral_costs[axis - 1], case.lateral_bonds[axis - 1]
        if cost is not None and bonds is not None:
            expected[axis] = Expected(cost, bonds, bonds)
    return expected


def box_shape(size: int) -> tuple[int, int, int]:
    """The shape of most validation volumes: three different, even side lengths.

    (size, 3/4 size, 5/8 size), rounded down to even numbers: 64 x 48 x 40 for size 64.
    """
    return size, 3 * size // 8 * 2, 5 * size // 16 * 2


def _rectangle_grid(shape: tuple[int, int], sizes, cell: int = 8, margin: int = 2) -> np.ndarray:
    """2D footprint with rectangles (sizes repeated) on a grid of cells, away from the border."""
    footprint = np.zeros(shape, dtype=bool)
    largest = max(max(size) for size in sizes)
    y_range, x_range = (range(margin, n - largest, cell) for n in shape)
    origins = [(y, x) for y in y_range for x in x_range]
    for k, (y, x) in enumerate(origins):
        a, b = sizes[k % len(sizes)]
        footprint[y : y + a, x : x + b] = True
    return footprint


def _hourglass(n: int) -> syn.Case:
    """Square sections narrowing from 7/8 to 1/8 of the narrower side and back; the waist at
    mid-height. The column is centred in the box and does not touch its sides."""
    n0, n1, n2 = box_shape(n)
    sizes = [2 * round(f * n2 / 2) for f in (0.875, 0.625, 0.375, 0.125)]
    sizes += sizes[::-1]
    case = syn.hourglass(sizes, height=n0 // 8, margin=1)
    pad = [(0, 0)] + [((m - w) // 2, m - w - (m - w) // 2)
                      for m, w in zip((n1, n2), case.solid.shape[1:], strict=True)]  # fmt: skip
    solid = np.pad(case.solid, pad)  # void around the column changes no cut (T12)
    return syn.Case(case.id, solid, case.cost, case.bond_costs, lateral_costs=(0, 0),
                    lateral_bonds=((), ()))  # fmt: skip


def _graded(n: int) -> syn.Case:
    """Four slabs joined by three layers of five round necks that shrink upwards."""
    _, n1, n2 = box_shape(n)
    centres = [(round(f * n1), round(g * n2)) for f, g in ((0.25, 0.25), (0.25, 0.75),
                                                           (0.75, 0.25), (0.75, 0.75),
                                                           (0.5, 0.5))]  # fmt: skip
    radii = [r * min(n1, n2) for r in (0.10, 0.08, 0.07, 0.05, 0.09)]
    footprints = [syn.concentric_disks((n1, n2), centres, radii, s) for s in (1.0, 0.7, 0.45)]
    slab = n // 8
    return syn.graded_layers(footprints, slab=slab, layer=(n - 4 * slab) // 3)


def _staircase(n: int) -> syn.Case:
    """Four columns, each with a neck at a different height (20, 40, 60 and 80 %)."""
    neck_len = max(2, n // 16)
    specs = [(n // 6, max(1, n // 16), round(f * n)) for f in (0.2, 0.4, 0.6, 0.8)]
    return syn.necked_columns(specs, n0=n, neck_len=neck_len)


def validation_cases(size: int = DEFAULT_SIZE) -> list[ValidationCase]:
    """The validation set. ``size`` (even, >= 16) sets the shape of most volumes: ``box_shape``,
    size x 3/4 size x 5/8 size."""
    n = size
    if n < 16 or n % 2:
        raise ValueError("size must be even and at least 16")
    a = n // 8
    box = box_shape(n)
    n0, n1, n2 = box
    grains = max(4, n1 * n2 // (2 * n))  # disks per footprint, as for a cube at n // 2

    def case(id_, name, summary, derivation, generated: syn.Case) -> ValidationCase:
        return ValidationCase(id_, name, summary, derivation, generated.solid, _expected(generated))

    return [
        case(
            "V01", "empty",
            "Only void: nothing percolates, no bonds.",
            "No solid, so every cut costs 0.",
            syn.empty(box),
        ),
        case(
            "V02", "solid",
            "All solid: the largest possible minimum cut. Shows the area measured for an axis-"
            "aligned plane (about -7 % from the Crofton weights, plus edge effects).",
            "Straight-flow argument: every flat cut is minimal, P(n, n) = 63 n^2 + 144 n(n-1) "
            "+ 112 (n-1)^2.",
            syn.full_block(*box),
        ),
        case(
            "V03", "checkerboard",
            "3D checkerboard, 50 % solid: voxels touch only along their edges, never by faces or "
            "corners. One bond spanning the whole cross-section, on every axis.",
            "Only edge-class edges exist and every voxel has the same edges up and down: "
            "36 (2 n^2 - 2 n).",
            syn.checkerboard(*box),
        ),
        case(
            "V04", "layers",
            "Horizontal solid layers of different thickness separated by void: no bonds along "
            "axis 0, one bond per layer along axes 1 and 2 (extreme anisotropy).",
            "Axis 0: the layers are disconnected. Axes 1, 2: each layer is an extruded "
            "t x n rectangle, P(t, n).",
            syn.layers(*box, (1, 2, 3, 4, 6, 8) * (1 + n // 24), gap=3, start=2),
        ),
        case(
            "V05", "columns",
            "Vertical columns of eight different cross-sections: bonds only along axis 0, with a "
            "known bond-area distribution (the converse of V04).",
            "Extruded footprint: one bond per column, P(a, b) each. The columns do not reach the "
            "side faces, so axes 1 and 2 give 0.",
            syn.extruded(_rectangle_grid((n1, n2), COLUMN_SIZES), n0),
        ),
        case(
            "V06", "scaffold",
            "Lattice of square rods along all three axes, every 8 voxels: a bond network. In a "
            "box, each axis has its own number of rods.",
            "The rods along the cut axis carry independent prism flows and a flat cut between "
            "junction layers cuts only them: N P(2, 2) with one bond per rod.",
            syn.scaffold(box, rod=2, period=8, offset=3),
        ),
        case(
            "V07", "grains",
            "Round grains of random size (partly merged) extruded along axis 0: irregular bond "
            "shapes and a broad bond-area distribution.",
            "Extruded footprint: one bond per 8-connected grain cluster, cost = sum over the 9 "
            "offsets (1, dy, dx) of W |F and F + (dy, dx)| (straight-flow argument).",
            syn.extruded(syn.disks((n1, n2), grains, (1.5, max(2.0, n / 12)), seed=7), n0),
        ),
        case(
            "V08", "necks",
            "Two solid slabs joined by necks of different size: the cut has to find the narrowest "
            "constrictions, i.e. the bonds.",
            "The necks are extruded rectangles between the slabs: sum of P(a, b) over the necks.",
            syn.slabs_with_necks(
                [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (2, 6), (1, 4)],
                slab=4,
                neck_len=n - 8,
            ),
        ),
        case(
            "V09", "series",
            "Two layers of necks in series; the one farther from the source face is slightly "
            "weaker (7488 < 7516). The global weakest layer must be found, not the first one.",
            "min(4 P(3, 3), 2 P(4, 4)) = 2 P(4, 4) = 7488.",
            syn.series_layers([(3, 3)] * 4, [(4, 4)] * 2, slab=3, neck_len=6),
        ),
        case(
            "V10", "chains",
            "Three one-voxel chains: axial (face contacts), face-diagonal (edge contacts) and "
            "body-diagonal (corner contacts). Shows the three edge weights; every axis differs. "
            "A cube, because the diagonal chains need equal sides.",
            "Each chain is a path, cut once: axis 0 63 + 36 + 28 = 127, axis 1 (diagonal chains) "
            "36 + 28 = 64, axis 2 (body diagonal only) 28.",
            syn.chains(n),
        ),
        case(
            "V11", "tie",
            "Two layers of exactly equal strength (4 necks vs. 9 corner contacts, both 252): the "
            "bond number depends on which minimum cut is reported, and the ambiguity is flagged.",
            "4 * 63 = 9 * 28 = 252. S_min (closest to index 0) cuts the 4 necks, S_max the 9 "
            "contacts.",
            syn.necks_versus_corners(),
        ),
        case(
            "V12", "offset",
            "A column whose upper half is shifted by one voxel: the misaligned junction is the "
            "weakest plane.",
            "Junction cost 63 a(a-1) + 36 (4 a^2 - 6 a + 2) + 112 (a-1)^2; the column does not "
            "reach the side faces.",
            syn.shifted_column(a, h=n // 2),
        ),
        case(
            "V13", "weak-layer",
            "Two thick solid slabs joined by a thin, sparse layer of round contacts at mid-height "
            "(a weak interlayer, like a buried weak layer in snow): the cut runs through it.",
            "The layer's footprint F is solid in every slice and fills two slices exactly: the "
            "footprint cost of F, one bond per contact cluster (contained footprint).",
            syn.weak_layer(n0, syn.disks((n1, n2), grains // 2, (1.0, max(1.5, n / 32)),
                                         seed=13), thickness=max(2, n // 16)),
        ),
        case(
            "V14", "hourglass",
            "A square column that narrows in steps to a waist at mid-height and widens again: the "
            "cut runs through the waist.",
            "The waist square lies inside every wider section: P(w, w) for waist width w "
            "(contained footprint); the column does not reach the side faces.",
            _hourglass(n),
        ),
        case(
            "V15", "graded",
            "Four slabs joined by three layers of round necks that get thinner upwards: the "
            "weakest layer is the top one, so the cut runs near the last slice.",
            "Each layer's necks lie inside those of the layer below, so the top layer is solid "
            "in every slice: its footprint cost, one bond per neck (contained footprint).",
            _graded(n),
        ),
        case(
            "V16", "staircase",
            "Four columns with necks at four different heights: the minimum cut is not flat but "
            "steps through the sample.",
            "Each neck lies inside its column: the sum of P(c, c) over the four necks "
            "(contained footprint, per column); the columns do not reach the side faces.",
            _staircase(n),
        ),
    ]  # fmt: skip


# --- data files and manifest -------------------------------------------------------------------


def check_constants() -> list[str]:
    """Differences between the weights and kappa of the package and the reference constants.

    Empty if they are equal. The expected values of every case come from the reference, so a
    changed constant in weights.py would otherwise be hard to tell from a solver bug."""
    package = {name: WEIGHT_BY_CLASS[cls] for name, cls in
               (("face", FACE), ("edge", EDGE), ("corner", CORNER))}  # fmt: skip
    found = []
    if package != REFERENCE_WEIGHTS:
        found.append(f"weights {package} != reference {REFERENCE_WEIGHTS}")
    w = REFERENCE_WEIGHTS
    per_offset = [w["face"]] * 3 + [w["edge"]] * 6 + [w["corner"]] * 4  # order of OFFSETS
    if WEIGHTS.tolist() != per_offset:
        found.append(f"weight of each offset {WEIGHTS.tolist()} != reference {per_offset}")
    if not math.isclose(KAPPA, KAPPA_REFERENCE, rel_tol=1e-12):
        found.append(f"kappa {KAPPA:.9e} != reference {KAPPA_REFERENCE:.9e}")
    return found


def _version() -> str:
    try:
        return metadata.version("openmincut")
    except metadata.PackageNotFoundError:
        return "unknown"


def _expected_entry(solid: np.ndarray, axis: int, e: Expected) -> dict:
    cross_section = int(np.prod([s for k, s in enumerate(solid.shape) if k != axis]))
    return {
        "cost": e.cost,
        "area_px2": KAPPA_REFERENCE * e.cost,
        "cut_fraction": KAPPA_REFERENCE * e.cost / cross_section,
        "cross_section_px2": cross_section,
        "n_bonds": len(e.bond_costs),
        "bond_costs": list(e.bond_costs),
        "n_bonds_max": len(e.bond_costs_max),
        "bond_costs_max": list(e.bond_costs_max),
    }


def generate(directory: Path, size: int = DEFAULT_SIZE, raw: bool = False) -> Path:
    """Write every validation volume and manifest.json (the expected results) to ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    for case in validation_cases(size):
        stem = f"{case.id}_{case.name}"
        np.save(directory / f"{stem}.npy", case.solid)
        files = {"npy": f"{stem}.npy"}
        if raw:
            raw_name = f"{stem}_{'x'.join(str(s) for s in case.solid.shape)}_uint8.raw"
            case.solid.astype(np.uint8).tofile(directory / raw_name)
            files["raw_uint8_c_order"] = raw_name
        entries.append(
            {
                "id": case.id,
                "name": case.name,
                "summary": case.summary,
                "derivation": case.derivation,
                "files": files,
                "shape": list(case.solid.shape),
                "solid_voxels": int(np.count_nonzero(case.solid)),
                "expected": {
                    str(axis): _expected_entry(case.solid, axis, e)
                    for axis, e in case.expected.items()
                },
            }
        )
    manifest = {
        "description": "openMinCut validation set: binary volumes (True = solid) with exactly "
        "known minimum cuts along the listed array axes.",
        "generator": f"openmincut {_version()} (openmincut.validation)",
        "format": MANIFEST_FORMAT,
        "size": size,
        "weights": REFERENCE_WEIGHTS,
        "kappa_px2_per_unit": KAPPA_REFERENCE,
        "conventions": "cost in integer weight units, area_px2 = kappa * cost (px2 = area of one "
        "voxel face), cut_fraction = area_px2 / cross-section orthogonal to the axis (px2); the "
        "source face is index 0 along the cut axis; "
        "S_min / S_max are the minimum cuts closest to the source / sink face.",
        "cases": entries,
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


# --- runner ------------------------------------------------------------------------------------


@dataclass
class Outcome:
    case: str
    name: str
    axis: int
    expected: dict
    computed: dict | None
    error: str | None
    seconds: float

    @property
    def problems(self) -> list[str]:
        if self.error is not None:
            return [self.error]
        assert self.computed is not None
        e, c, found = self.expected, self.computed, []
        if c["cost"] != e["cost"]:
            found.append(f"cost {c['cost']} != {e['cost']}")
        if c["cross_section_px2"] != e["cross_section_px2"]:
            found.append("cross-section differs")
        if not math.isclose(c["cut_fraction"], e["cut_fraction"], rel_tol=1e-9, abs_tol=1e-12):
            found.append("cut fraction differs")
        area_mm2 = e["area_px2"] * (REFERENCE_VOXEL_UM * 1e-3) ** 2
        for key, want, label in (("area_px2", e["area_px2"], "area"),
                                 ("area_mm2", area_mm2, "area in mm2")):  # fmt: skip
            if not math.isclose(c[key], want, rel_tol=1e-9, abs_tol=1e-12):
                found.append(f"{label} differs")
        for key, label in (("bond_costs", "S_min"), ("bond_costs_max", "S_max")):
            got, want = c[key], e[key]
            if got != want:
                found.append(
                    f"{label} bonds {len(got)} {_short(got)} != {len(want)} {_short(want)}"
                )
        if not c["certificate_ok"]:
            found.append("certificate failed")
        return found

    @property
    def passed(self) -> bool:
        return not self.problems


def _short(values: list[int], k: int = 4) -> str:
    return str(values) if len(values) <= k else f"[{', '.join(map(str, values[:k]))}, ...]"


def run(
    directory: Path,
    report: Path | None = None,
    out: Callable[[str], None] = print,
    figures: bool = True,
    jobs: int = 1,
    memory: int | None = None,
) -> bool:
    """Analyse every volume listed in ``directory/manifest.json`` and compare with the expected
    results. Writes report.md (and figures/ with ``figures``); True if every check passed.

    Each case and axis is one task; ``jobs`` and ``memory`` as in ``parallel.run_tasks``."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    figure_dir = directory / "figures"
    if figures:
        figure_dir.mkdir(exist_ok=True)
    out(f"openMinCut {_version()}: validating {len(manifest['cases'])} cases in {directory}")
    constants = check_constants()
    weights = "/".join(str(w) for w in REFERENCE_WEIGHTS.values())
    verdict = "PASS" if not constants else "FAIL: " + "; ".join(constants)
    out(f"package weights and kappa equal the reference ({weights}, {KAPPA_REFERENCE:.4e}): "
        f"{verdict}")  # fmt: skip
    out(f"{'case':16s} axis  {'cost (expected)':>21s}  {'bonds S_min/S_max':>17s}  "
        f"{'cut [%]':>8s}  {'time':>6s}  result")  # fmt: skip
    tasks = []
    for entry in manifest["cases"]:
        path = directory / entry["files"]["npy"]
        size = np.load(path, mmap_mode="r").size
        for axis_key in entry["expected"]:
            args = (path, int(axis_key), figures)
            tasks.append(
                Task((entry["id"], int(axis_key)), _check_axis, args, cut_memory(size, figures))
            )
    checked = {d.task.key: (*d.value,) if d.ok else (None, None, d.error, 0.0)
               for d in run_tasks(tasks, jobs, memory)}  # fmt: skip
    outcomes, tiles = [], []
    for entry in manifest["cases"]:
        solid = np.load(directory / entry["files"]["npy"])
        rows = []
        for axis_key, expected in entry["expected"].items():
            axis = int(axis_key)
            computed, result, error, seconds = checked[entry["id"], axis]
            outcome = Outcome(entry["id"], entry["name"], axis, expected, computed, error, seconds)
            outcomes.append(outcome)
            rows.append((axis, expected, result, outcome.passed))
            out(_line(outcome))
        if figures:
            tiles.append(_case_figure(entry, solid, rows, figure_dir))
    passed = sum(o.passed for o in outcomes)
    ok = passed == len(outcomes) and not constants
    note = " (weights or kappa differ from the reference)" if constants else ""
    out(f"\n{passed}/{len(outcomes)} checks passed" + ("" if ok else f" - FAILED{note}"))
    if figures:
        from . import plotting

        plotting.validation_overview(tiles).savefig(figure_dir / "overview.png", dpi=80)
        out(f"figures: {figure_dir}")
    report = directory / "report.md" if report is None else Path(report)
    report.write_text(_report(manifest, outcomes, figures, constants), encoding="utf-8")
    out(f"report: {report}")
    return ok


def _check_axis(path: Path, axis: int, figures: bool):
    """Cut one validation volume along one axis: (computed, result, error, seconds)."""
    solid = np.load(path)
    start = time.perf_counter()
    try:
        cuts = min_cut(solid, axes=(axis,), keep_labels=figures, voxel_um=REFERENCE_VOXEL_UM)
        result = cuts[axis]
    except Exception as exc:  # report every failure instead of stopping
        return None, None, f"{type(exc).__name__}: {exc}", time.perf_counter() - start
    computed = {
        "cost": result.cost,
        "cross_section_px2": result.cross_section_px2,
        "bond_costs": result.bond_costs.tolist(),
        "bond_costs_max": result.bond_costs_max.tolist(),
        "certificate_ok": result.certificate is not None and result.certificate.ok,
        "cut_fraction": result.cut_fraction,
        "area_px2": result.area_px2,
        "area_mm2": result.area_mm2,
    }
    return computed, result, None, time.perf_counter() - start


def _case_figure(entry: dict, solid: np.ndarray, rows, figure_dir: Path):
    """Save the figure of one case; return its overview tile (the axis with the most bonds)."""
    from . import plotting

    fig = plotting.validation_case_figure(entry["id"], entry["name"], solid, rows)
    fig.savefig(figure_dir / f"{entry['id']}_{entry['name']}.png", dpi=80)
    axis, expected, result, _ = max(rows, key=lambda row: (row[1]["n_bonds"], -row[0]))
    passed = all(row[3] for row in rows)
    if result is None:  # the analysis failed: keep a tile (the solid without a cut, FAIL)
        caption = f"axis {axis}: ERROR, no result (exp. cost {expected['cost']})"
        return entry["id"], entry["name"], solid, _uncut(solid, axis), passed, caption
    bonds = plotting.count(result.n_bonds, "bond")
    caption = f"axis {axis}: cost {result.cost} (exp. {expected['cost']}), {bonds}"
    return entry["id"], entry["name"], solid, result, passed, caption


def _uncut(solid: np.ndarray, axis: int) -> AxisResult:
    """Stand-in result without cut and bonds, to draw a case that has no result."""
    cross_section = tuple(n for k, n in enumerate(solid.shape) if k != axis)
    none = np.zeros(0, dtype=np.int64)
    return AxisResult(axis, 0, cross_section, none, none, None, 0.0,
                      source_side=np.ones(solid.shape, dtype=bool),
                      bond_labels=np.zeros(solid.shape, dtype=np.int32))  # fmt: skip


def _line(o: Outcome) -> str:
    e = o.expected
    if o.computed is None:
        return f"{o.case + ' ' + o.name:16s} {o.axis:4d}  ERROR {o.error}"
    c = o.computed
    cost = f"{c['cost']:>9d} ({e['cost']:>9d})"
    got = f"{len(c['bond_costs'])}/{len(c['bond_costs_max'])}"
    bonds = f"{got:>9s} ({e['n_bonds']}/{e['n_bonds_max']})"
    verdict = "PASS" if o.passed else "FAIL: " + "; ".join(o.problems)
    return (
        f"{o.case + ' ' + o.name:16s} {o.axis:4d}  {cost:>21s}  {bonds:>17s}  "
        f"{100 * c['cut_fraction']:8.3f}  {o.seconds:5.1f}s  {verdict}"
    )


def _report(manifest: dict, outcomes: list[Outcome], figures: bool, constants: list[str]) -> str:
    passed = sum(o.passed for o in outcomes)
    failed = passed < len(outcomes) or bool(constants)
    verdict = "PASS" if not constants else "**FAIL**: " + "; ".join(constants)
    lines = [
        "# openMinCut validation report",
        "",
        f"- openMinCut version: {_version()}; data: {manifest['generator']}, "
        f"size {manifest['size']}",
        f"- Result: **{passed}/{len(outcomes)} checks passed{' - FAILED' if failed else ''}**",
        f"- Package weights and kappa equal the reference constants of the validation: {verdict}",
        "- Costs are integer weight units: area = kappa * cost with kappa = "
        f"{manifest['kappa_px2_per_unit']:.6e} px^2 (the area of one voxel face); the cut is "
        "given in % of the cross-section orthogonal to the axis.",
        "",
    ]
    if figures:
        lines += ["![overview of all cases](figures/overview.png)", ""]
    lines += [
        "| Case | Axis | Expected cost | Computed | Bonds S_min (exp.) | Bonds S_max (exp.) "
        "| Cut [%] | Time (s) | Result |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for o in outcomes:
        e, c = o.expected, o.computed
        if c is None:
            computed, b_min, b_max, cut = "—", "—", "—", "—"
        else:
            computed = str(c["cost"])
            b_min = f"{len(c['bond_costs'])} ({e['n_bonds']})"
            b_max = f"{len(c['bond_costs_max'])} ({e['n_bonds_max']})"
            cut = f"{100 * c['cut_fraction']:.3f}"
        result = "PASS" if o.passed else "FAIL: " + "; ".join(o.problems)
        lines.append(
            f"| {o.case} {o.name} | {o.axis} | {e['cost']} | {computed} | {b_min} | {b_max} "
            f"| {cut} | {o.seconds:.1f} | {result} |"
        )
    lines += ["", "## Cases", ""]
    for entry in manifest["cases"]:
        figure = f" [figure](figures/{entry['id']}_{entry['name']}.png)" if figures else ""
        lines += [
            f"**{entry['id']} {entry['name']}** ({' x '.join(map(str, entry['shape']))}): "
            f"{entry['summary']} *Exact because:* {entry['derivation']}{figure}",
            "",
        ]
    return "\n".join(lines)
