"""Analyse volume files, many at once and in parallel (``openmincut analyse``).

Each cut (one file along one axis) is one task for ``parallel.run_tasks``. A first task per file
reads it once, so that unreadable content (e.g. NaN) fails once, before any cut. A worker reads the
file itself, solves the cut and saves it to ``<out>/parts/axis<k>.npz``, and its cut sides to
``labels<k>.npz`` if the figure or the label file needs them. When all axes of a file are done, a
last task writes ``summary.txt``, ``results.json``, ``bonds.csv``, ``figure.png`` and, if asked,
the label file ``<name>_labels.mhd`` (see ``labels``). With ``resume=True``, saved parts of the
same input, options and code are reused, so a stopped run continues where it stopped; the figure
and the label file are reused only if they show the same axes.
With a downsample factor, every task reduces the volume after reading it (see ``downsample``);
results of another downsampling setup are never reused, and an output folder that holds them is
refused instead of overwritten.

    from openmincut.batch import Input, analyse_files
    results = analyse_files([Path("a.npy"), Input(Path("b.mhd"), axes=(0,))], Path("results"))
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import itertools
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .api import AxisResult, MinCutResult, physical_inputs, solve_axis
from .certificate import Certificate
from .downsampling import (
    NONE,
    Downsampling,
    check_downsampling,
    crop_note,
    cropped_voxels,
    downsample,
    downsampled_shape,
    folder_tag,
)
from .labels import check_simpleitk, write_labels
from .parallel import Done, Task, default_jobs, default_memory, run_tasks
from .volumes import METAIO, VolumeInfo, inspect_volume, metaio_geometry, read_volume

FIGURE = ("figure.png",)
"""The figure in the folder of a sample (the label file: ``Sample.label_files``)."""

BYTES_PER_VOXEL = 29
"""Measured peak of the solver per voxel and axis."""
LARGE_VOLUME_BYTES = 4
"""Extra per voxel above 2^31 voxels (64-bit queue links)."""
INPUT_BYTES_PER_VOXEL = 3
"""Reading the file: its array, the bool solid and, with invert, its negation."""
LABEL_BYTES_PER_VOXEL = 5
"""Cut side and bond labels of one axis, kept for the figure or the label file."""
LABEL_FILE_BYTES_PER_VOXEL = 3
"""Writing the label file, beyond the volume and the cut sides: the label volume, a mask while it
is made, and the copy and compressed data of SimpleITK (measured: 3.0 on a 400³ snow scan)."""
SMALL_TASK = 50 * 2**20
"""Memory of writing the results without a figure."""
TASK_OVERHEAD = 300 * 10**6
"""Fixed memory of every cut and finish task: the worker process with numpy, numba and the compiled
solver. A review that measured the tasks found the cut tasks 0.15-0.4 GB above the per-voxel
estimate."""
FIGURE_BYTES_PER_VOXEL = 7
"""Drawing the figure, beyond the volume and the labels: with 3 axes, the measured 25 B per voxel
are INPUT_BYTES_PER_VOXEL + 3 x LABEL_BYTES_PER_VOXEL + this."""
FIGURE_OVERHEAD = 340 * 10**6
"""matplotlib and the rendered image; with TASK_OVERHEAD, the 0.64 GB fixed memory that the same
review measured for the figure task."""
DOWNSAMPLE_BYTES_PER_VOXEL = 3
"""Per voxel of the reduced volume: the result and the counts and comparison of the slices that
``downsample`` reduces at a time (at most 2 B per voxel of the result)."""


@dataclass(frozen=True)
class Input:
    path: Path
    axes: tuple[int, ...] | None = None
    """Axes to cut along; None: every axis at least two voxels thick."""
    out: Path | None = None
    """Output folder; None: <out>/<file name without suffix>."""


class Failure(str):
    """The error message of a file that failed (a ``str``, so ``isinstance(result, str)`` tells
    failed files from results). If other axes of the file did finish, ``finished`` holds them."""

    finished: MinCutResult | None = None


@dataclass(frozen=True, eq=False)
class Sample:
    """One input file with everything a worker needs to analyse it."""

    info: VolumeInfo
    out: Path
    axes: tuple[int, ...]
    voxel_size: float | None
    solid_density: float | None
    invert: bool
    figure: bool
    downsampling: Downsampling
    """Reduction of the volume before the cut; ``voxel_size`` is that of the reduced volume.
    ``original_solid_fraction`` is left out: the saved parts hold it."""
    stamp: dict
    """Identifies input, options and code; saved parts are reused only if it is unchanged (see
    ``_same_stamp``)."""
    labels: bool = False
    """Write the label file (the cut sides of every axis, see ``labels`` and ``label_files``)."""

    @property
    def name(self) -> str:
        return self.info.path.name

    @property
    def label_files(self) -> tuple[str, str]:
        """Header and data file of the label file in ``out``: the input's name, the downsampling
        setup and _labels, e.g. scan_labels.mhd or scan_ds2_majority_labels.mhd."""
        d = self.downsampling
        name = f"{self.info.path.stem}{folder_tag(d.factor, d.method)}_labels"
        return f"{name}.mhd", f"{name}.zraw"  # SimpleITK replaces the last suffix only

    @property
    def sides(self) -> bool:
        """The cut sides of every axis are needed: for the figure or the label file."""
        return self.figure or self.labels

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the volume that is cut: reduced, if the factor is above 1."""
        return downsampled_shape(self.info.shape, self.downsampling.factor)


def cut_memory(n_voxels: int, labels: bool, factor: int = 1) -> int:
    """Peak of one cut task. n_voxels: those of the file. With a downsample factor, the whole file
    is read and reduced first, then the cut runs on the reduced volume: the larger of the two."""
    n_cut = n_voxels // factor**3
    per_voxel = BYTES_PER_VOXEL + INPUT_BYTES_PER_VOXEL + (LABEL_BYTES_PER_VOXEL if labels else 0)
    if n_cut >= 2**31:
        per_voxel += LARGE_VOLUME_BYTES
    cut = per_voxel * n_cut + TASK_OVERHEAD
    return cut if factor == 1 else max(cut, _reading_memory(n_voxels, n_cut))


def finish_memory(
    n_voxels: int, n_axes: int, figure: bool, factor: int = 1, label_file: bool = False
) -> int:
    """Peak of the task that writes the results of one file; n_voxels and factor as for the cut.
    The figure and the label file are made one after the other from the same volume and sides;
    their extra memory is added, an upper bound."""
    if not (figure or label_file):
        return SMALL_TASK + TASK_OVERHEAD
    n_reduced = n_voxels // factor**3
    per_voxel = INPUT_BYTES_PER_VOXEL + LABEL_BYTES_PER_VOXEL * n_axes
    per_voxel += FIGURE_BYTES_PER_VOXEL if figure else 0
    per_voxel += LABEL_FILE_BYTES_PER_VOXEL if label_file else 0
    drawing = per_voxel * n_reduced + TASK_OVERHEAD + (FIGURE_OVERHEAD if figure else 0)
    if factor == 1:
        return drawing
    # the cut sides of every axis are loaded before the volume is read and reduced
    reading = _reading_memory(n_voxels, n_reduced) + LABEL_BYTES_PER_VOXEL * n_axes * n_reduced
    return max(drawing, reading)


def _reading_memory(n_voxels: int, n_reduced: int) -> int:
    """Reading a file of n_voxels and reducing it to n_reduced voxels."""
    return INPUT_BYTES_PER_VOXEL * n_voxels + DOWNSAMPLE_BYTES_PER_VOXEL * n_reduced + TASK_OVERHEAD


def analyse_files(
    inputs: Iterable[Path | Input],
    out: Path = Path("results"),
    *,
    voxel_size: float | None = None,
    voxel_um: float | None = None,
    solid_density: float | None = None,
    invert: bool = False,
    downsample_factor: int | None = None,
    downsample_method: str | None = None,
    figure: bool = True,
    labels: bool = False,
    jobs: int | None = None,
    memory: int | None = None,
    resume: bool = False,
    log: Callable[[str], None] = print,
    on_result: Callable[[Path, MinCutResult | str], None] | None = None,
) -> dict[Path, MinCutResult | str]:
    """Minimum cuts of every input file; returns the result, or the error message, per file.

    labels=True also writes a label file per input, e.g. ``scan_labels.mhd`` and ``.zraw`` for
    ``scan.mhd`` (``scan_ds2_majority_labels`` when downsampled): the cut sides of every axis in
    one volume (see ``labels``; needs SimpleITK).

    voxel_um (µm) overrides the voxel size of MetaIO headers (a differing header is logged);
    voxel_size (m) is an alternative for existing scripts. Give only one of these. jobs=None uses
    every CPU and memory=None 90 % of the memory available now (see ``parallel``).
    downsample_factor and downsample_method reduce every volume before its cut, as for ``min_cut``
    (both are needed; factor 1 changes nothing): the results of a file are those of the reduced
    volume, with the voxel size multiplied by the factor, and say so. The default folders get a
    suffix such as ``_ds2_majority``, so that results of another setup are not overwritten.
    ValueError for unusable inputs or options, before anything is computed, and for an output
    folder that holds results of another downsampling setup. A file whose content cannot be used
    (e.g. NaN) fails alone, before its cuts. Run time grows with the cut area, and a cut shows no
    progress of its own: with jobs > 1, a line says every 10 minutes without a finished cut what is
    still running.
    A failed file's message is a ``Failure``; if some of its axes finished, they are in
    ``Failure.finished``.
    """
    voxel_size, solid_density = physical_inputs(voxel_size, solid_density, voxel_um=voxel_um)
    factor, method = check_downsampling(downsample_factor, downsample_method)
    if labels:
        check_simpleitk()  # before anything is computed
    jobs = default_jobs() if jobs is None else jobs
    basis = ""
    if memory is None:
        memory, basis = default_memory()
    samples = _plan(inputs, out, voxel_size, solid_density, invert, factor, method, figure, log,
                    labels)  # fmt: skip
    tasks, todo = [], {}
    for sample in samples:
        todo[sample.info.path] = [a for a in sample.axes if not (resume and _part_ok(sample, a))]
        if todo[sample.info.path]:
            tasks.append(_check_task(sample))  # its cuts follow once it is known to be readable
        else:
            log(f"{sample.name}: every axis was saved before (--resume)")
            tasks.append(_finish_task(sample))
    remaining = {path: set(axes) for path, axes in todo.items()}
    failed_axes: dict[Path, set[int]] = {path: set() for path in todo}
    n_cuts = sum(len(r) for r in remaining.values())
    budget = "no memory limit" if memory is None else f"within {_bytes(memory)} of memory"
    budget += f" ({basis})" if basis else ""
    log(f"{len(samples)} file(s), {n_cuts} cut(s): smallest files first, "
        f"up to {jobs} at a time, {budget}")  # fmt: skip
    for sample in samples:
        need = cut_memory(sample.info.n_voxels, sample.sides, sample.downsampling.factor)
        if memory is not None and need > memory:
            log(f"  {sample.name}: one cut needs about {_bytes(need)}, more than the budget; "
                "its cuts run alone")  # fmt: skip

    by_path = {s.info.path: s for s in samples}
    results: dict[Path, MinCutResult | str] = {}
    progress = itertools.count(1)

    def done(d: Done) -> list[Task]:
        nonlocal n_cuts
        kind, path, axis = d.task.key
        sample = by_path[path]
        if kind == "check":
            if d.ok:
                return [_cut_task(sample, a) for a in todo[path]]
            n_cuts -= len(remaining[path])  # these cuts will not run
            remaining[path].clear()
            results[path] = d.error
            log(f"{sample.name}: FAILED: {d.error}")
            if on_result is not None:
                on_result(path, results[path])
            return []
        if kind == "finish":
            results[path] = d.value if d.ok else d.error
            log(f"{sample.name}: " + (_short(d.value) if d.ok else f"FAILED: {d.error}"))
            if on_result is not None:
                on_result(path, results[path])
            return []
        line = f"  [{next(progress)}/{n_cuts}] {sample.name} axis {axis}: "
        remaining[path].discard(axis)
        if d.ok:
            v = d.value
            log(line + f"{100 * v['cut_fraction']:.4g} %, {v['n_bonds']} bonds, "
                f"{v['seconds']:.1f} s")  # fmt: skip
        else:
            results.setdefault(path, Failure(f"axis {axis}: {d.error}"))
            failed_axes[path].add(axis)
            log(line + f"FAILED: {d.error}")
        if remaining[path]:  # wait for the other axes
            return []
        if path in results:  # an axis failed: no results files, but the finished axes are kept
            results[path].finished = _finished_axes(sample, failed_axes[path])
            if on_result is not None:
                on_result(path, results[path])
            return []
        return [_finish_task(sample)]

    def beat(running: list[tuple[Task, float]]) -> None:
        names = []
        for task, seconds in running:
            kind, path, axis = task.key
            what = f"axis {axis}" if kind == "cut" else "checking" if kind == "check" else "results"
            names.append(f"{by_path[path].name} {what} ({_duration(seconds)})")
        finished = n_cuts - sum(len(r) for r in remaining.values())
        log(f"  still running ({finished}/{n_cuts} cuts finished): " + ", ".join(names))

    run_tasks(tasks, jobs, memory, done, heartbeat=beat)
    return {s.info.path: results.get(s.info.path, "not finished") for s in samples}


def write_table(results: dict[Path, MinCutResult | str], path: Path) -> None:
    """One row per file and axis with the main numbers, for many files at once. A failed file has
    a row with its error, after the rows of its axes that did finish. The numbers of a downsampled
    file are those of the reduced volume, as the columns downsample_factor and downsample_method
    say; the columns solid_fraction_original and cropped_voxels then give what the file had."""
    rows = []
    for file, result in results.items():
        finished = getattr(result, "finished", None) if isinstance(result, str) else result
        for axis, r in (finished.axes if finished is not None else {}).items():
            d = finished.downsampling
            row = {"file": file.name, "axis": axis, "downsample_factor": d.factor,
                   "downsample_method": d.method,
                   "solid_fraction": finished.solid_fraction}  # fmt: skip
            if d.used:
                row |= {"solid_fraction_original": d.original_solid_fraction,
                        "cropped_voxels": d.cropped_voxels}  # fmt: skip
            row |= {"cut_fraction": r.cut_fraction, "area_px2": r.area_px2}
            if r.voxel_size is not None:
                row["area_mm2"] = r.area_mm2
            if r.solid_density is not None:
                row["min_cut_density_kg_m3"] = r.min_cut_density
            row |= {"n_bonds": r.n_bonds, "n_small_bonds": r.n_small_bonds, "cost_units": r.cost,
                    "certified": _certified(r), "seconds": r.seconds}  # fmt: skip
            rows.append(row)
        if isinstance(result, str):  # after the axes that did finish
            rows.append({"file": file.name, "error": result})
    fields = list(dict.fromkeys(key for row in rows for key in row))
    fields = [f for f in fields if f != "error"] + (["error"] if "error" in fields else [])
    path.parent.mkdir(parents=True, exist_ok=True)  # no cut may have created it, e.g. all failed
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# --- planning ----------------------------------------------------------------------------------


def _plan(inputs, out, voxel_size, solid_density, invert, factor, method, figure, log,
          labels=False):  # fmt: skip
    code = _code_stamp()
    samples, folders = [], {}
    for item in inputs:
        item = item if isinstance(item, Input) else Input(Path(item))
        info = inspect_volume(item.path, voxel_size)
        for note in info.notes:
            log(f"{info.path.name}: warning: {note}")
        try:
            shape = downsampled_shape(info.shape, factor)
        except ValueError as exc:
            raise ValueError(f"{info.path}: {exc}") from None
        after = f" after downsampling by {factor}" if factor > 1 else ""
        if item.axes is None:  # every axis that can be cut
            axes = tuple(a for a in range(3) if shape[a] >= 2)
            for axis in sorted(set(range(3)) - set(axes)):
                log(f"{info.path.name}: axis {axis} is skipped: it is only one voxel thick{after}")
            if not axes:
                raise ValueError(f"{info.path}: every axis is only one voxel thick{after}")
        else:
            axes = tuple(dict.fromkeys(item.axes))
            for axis in axes:
                if axis not in (0, 1, 2):
                    raise ValueError(f"axis must be 0, 1 or 2, got {axis}")
                if shape[axis] < 2:
                    raise ValueError(
                        f"{info.path}: axis {axis} has {shape[axis]} slice{after}; "
                        "at least 2 are needed"
                    )
        if info.path.resolve() in folders.values():
            raise ValueError(f"{info.path} is listed twice")
        folder = item.out or _folder(Path(out), info.path, folders, log, folder_tag(factor, method))
        if folder.resolve() in folders:
            raise ValueError(f"{info.path} and {folders[folder.resolve()]} would share {folder}")
        _check_setup(folder, factor, method)
        folders[folder.resolve()] = info.path.resolve()
        size = voxel_size if voxel_size is not None else info.voxel_size
        reduction = Downsampling()
        if factor > 1:
            reduction = Downsampling(
                factor=factor,
                method=method,
                original_shape=info.shape,
                cropped_voxels=cropped_voxels(info.shape, factor),
                original_voxel_size=size,
            )
            log(_downsampling_note(info, reduction, shape))
            size = None if size is None else size * factor
        stamp = {
            "file": info.path.name,
            "bytes": [p.stat().st_size for p in info.data_files],
            "modified_ns": [p.stat().st_mtime_ns for p in info.data_files],
            "invert": invert, "voxel_size_m": size, "solid_density_kg_m3": solid_density,
            "downsample_factor": factor, "downsample_method": method,
            "openmincut": version("openmincut"), "source_sha256": code,
        }  # fmt: skip
        sample = Sample(info, folder, axes, size, solid_density, invert, figure, reduction, stamp,
                        labels)  # fmt: skip
        samples.append(sample)
    if not samples:
        raise ValueError("no input files")
    return samples


def _downsampling_note(info: VolumeInfo, d: Downsampling, shape: tuple[int, ...]) -> str:
    """The line that tells what downsampling does to this file: shape, voxel size and cropping."""
    before, after = (" x ".join(map(str, s)) for s in (info.shape, shape))
    line = f"{info.path.name}: downsampling by {d.factor} ({d.method}): {before} -> {after} voxels"
    if d.original_voxel_size is not None:
        small, large = (d.original_voxel_size * m * 1e6 for m in (1, d.factor))
        line += f", voxel size {small:g} -> {large:g} um"
    note = crop_note(info.shape, d.factor)
    return line + (f"; {note}" if note else "")


def _folder(out: Path, path: Path, taken: dict[Path, Path], log, tag: str = "") -> Path:
    """``<out>/<file name without suffix>`` plus ``tag`` (the downsampling setup); with the suffix
    or a number added if another input has already taken that name (a.npy and a.mhd, or two
    folders that both hold a.npy)."""
    stem, suffix = path.stem, path.suffix.lstrip(".").lower()
    names = itertools.chain([stem, f"{stem}_{suffix}"], (f"{stem}_{n}" for n in itertools.count(2)))
    folder = next(f for f in (out / (name + tag) for name in names) if f.resolve() not in taken)
    if folder.name != stem + tag:
        log(f"{path.name}: results go to {folder}, because another input is also called {stem}")
    return folder


def _check_setup(folder: Path, factor: int, method: str) -> None:
    """ValueError if ``folder`` holds results of another downsampling setup: this run would
    overwrite them, and full-resolution results must not turn into downsampled ones or back."""
    stamps = []
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        stamps.append(json.loads((folder / "results.json").read_text(encoding="utf-8"))["input"])
    for part in sorted((folder / "parts").glob("axis*.npz")):
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError), np.load(part) as data:
            stamps.append(json.loads(str(data["meta"]))["stamp"])
    for stamp in stamps:
        if isinstance(stamp, dict) and (saved := _setup(stamp)) != (factor, method):
            raise ValueError(
                f"{folder} holds results of {_describe(*saved)}, but this run uses "
                f"{_describe(factor, method)}; they would be overwritten. Give another output "
                "folder (--out) or remove this one."
            )


def _setup(stamp: dict) -> tuple[int, str]:
    """The downsampling setup of a stamp; results of earlier versions were not downsampled."""
    return stamp.get("downsample_factor", 1), stamp.get("downsample_method", NONE)


def _describe(factor: int, method: str) -> str:
    return f"downsampling by {factor} ({method})" if factor > 1 else "full resolution"


def _size(sample: Sample) -> int:
    """Expected work of a file: its bytes on disk. A compressed file's size follows the amount of
    solid surface, which predicts the cut time better than the voxel count (Spearman rho 0.85
    against 0.74 for the solid voxels, on the 50 scans of Dick et al.); an uncompressed file's
    size is that of the volume."""
    return sum(sample.stamp["bytes"])


def _check_task(sample: Sample) -> Task:
    memory = INPUT_BYTES_PER_VOXEL * sample.info.n_voxels + SMALL_TASK
    return Task(("check", sample.info.path, None), _check, (sample,), memory, size=_size(sample))


def _cut_task(sample: Sample, axis: int) -> Task:
    memory = cut_memory(sample.info.n_voxels, sample.sides, sample.downsampling.factor)
    return Task(("cut", sample.info.path, axis), _cut, (sample, axis), memory, size=_size(sample))


def _finish_task(sample: Sample) -> Task:
    memory = finish_memory(sample.info.n_voxels, len(sample.axes), sample.figure,
                           sample.downsampling.factor, sample.labels)  # fmt: skip
    key = ("finish", sample.info.path, None)
    return Task(key, _finish, (sample,), memory, priority=1, size=_size(sample))


def _same_stamp(saved: dict, current: dict) -> bool:
    """Whether results saved under the stamp ``saved`` belong to ``current``: the same input,
    options and code. Results of any other version, including earlier versions that recorded the
    code under another name, are never reused, so one run never mixes results of two versions."""
    current = json.loads(json.dumps(current))
    return all(key in saved and saved[key] == value for key, value in current.items())


def _code_stamp() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


# --- tasks (run in worker processes) -----------------------------------------------------------


def _read(sample: Sample) -> np.ndarray:
    solid = read_volume(sample.info.path)
    return ~solid if sample.invert else solid


def _reduced(sample: Sample, solid: np.ndarray) -> np.ndarray:
    """The solid that is cut: reduced if the setup says so (the caller drops the full volume)."""
    d = sample.downsampling
    return downsample(solid, d.factor, d.method) if d.used else solid


def _check(sample: Sample) -> None:
    """Read the file once, to see whether its content can be used (ValueError if not, e.g. NaN)."""
    read_volume(sample.info.path)


def _cut(sample: Sample, axis: int) -> dict:
    solid = _read(sample)
    original_fraction = float(np.count_nonzero(solid)) / solid.size
    solid = _reduced(sample, solid)  # the full volume is freed here
    r = solve_axis(solid, axis, keep_labels=sample.sides, voxel_size=sample.voxel_size,
                   solid_density=sample.solid_density)  # fmt: skip
    meta = {
        "stamp": sample.stamp, "axis": axis, "cost": r.cost, "cross_section": r.cross_section,
        "certificate": None if r.certificate is None else asdict(r.certificate),
        "seconds": r.seconds, "solid_fraction": float(np.count_nonzero(solid)) / solid.size,
        "solid_fraction_original": original_fraction,
    }  # fmt: skip
    parts = sample.out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    if sample.sides:
        _save(parts / f"labels{axis}.npz", compressed=True,
              source_side=r.source_side, bond_labels=r.bond_labels)  # fmt: skip
    _save(parts / f"axis{axis}.npz", meta=np.array(json.dumps(meta)),
          bond_costs=r.bond_costs, bond_costs_max=r.bond_costs_max)  # fmt: skip
    return {"cut_fraction": r.cut_fraction, "n_bonds": r.n_bonds, "seconds": r.seconds}


def _finish(sample: Sample) -> MinCutResult:
    """Write the results of one file from its saved axes; returns them without label volumes.

    The figure and the label file are made from the saved cut sides, or kept if an earlier run
    made them for exactly these axes, input, options and code. Unwanted or stale ones are removed.
    """
    out = sample.out
    # before results.json is rewritten
    figure_todo = sample.figure and not _current(sample, FIGURE)
    labels_todo = sample.labels and not _current(sample, sample.label_files)
    for files, wanted, todo in ((FIGURE, sample.figure, figure_todo),
                                (sample.label_files, sample.labels, labels_todo)):  # fmt: skip
        if todo or not wanted:  # an earlier file would be stale
            for name in files:
                (out / name).unlink(missing_ok=True)
    axes = {}
    for axis in sample.axes:
        meta, r = _load_part(sample, axis)
        sides = out / "parts" / f"labels{axis}.npz"
        if sample.sides and sides.exists():
            with np.load(sides) as data:
                bonds = data["bond_labels"] if sample.figure else None  # only the figure needs them
                r = replace(r, source_side=data["source_side"], bond_labels=bonds)
        axes[axis] = r
    result = _result(sample, axes, meta)
    (out / "summary.txt").write_text(result.summary() + "\n", encoding="utf-8")
    data = result.to_dict() | {"input": sample.stamp}
    (out / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    _write_bonds(result, out / "bonds.csv")
    if sample.sides and all(r.source_side is not None for r in axes.values()):
        if labels_todo or figure_todo:
            _labels_and_figure(sample, result, labels_todo, figure_todo)
        for axis in axes:
            (out / "parts" / f"labels{axis}.npz").unlink()
    stripped = {a: replace(r, source_side=None, bond_labels=None) for a, r in axes.items()}
    return replace(result, axes=stripped)


def _labels_and_figure(sample: Sample, result: MinCutResult, labels: bool, figure: bool) -> None:
    """Write the label file and draw the figure, from the volume read once for both."""
    solid = _reduced(sample, _read(sample))
    if labels:
        write_labels(sample.out / sample.label_files[0], solid, result, **_geometry(sample))
    if figure:
        from .plotting import sample_figure

        d = sample.downsampling
        setup = f" (downsampled by {d.factor}, {d.method})" if d.used else ""
        drawn = sample_figure(solid, result, title=sample.name + setup)
        # A .npy volume is memory-mapped, and savefig can keep this frame alive in a reference
        # cycle until the next garbage collection: it must not hold the volume then, or Windows
        # cannot rewrite the file in the meantime.
        del solid
        drawn.savefig(sample.out / FIGURE[0], dpi=90)


def _geometry(sample: Sample) -> dict:
    """Origin and direction of a MetaIO input, for its label file. After downsampling, a voxel of
    the reduced grid stands for a block: for majority its centre, for decimate its first voxel."""
    if sample.info.path.suffix.lower() not in METAIO:
        return {}
    origin, direction, spacing = metaio_geometry(sample.info.path)
    d = sample.downsampling
    if d.used and d.method == "majority":  # ITK: point = origin + direction @ (spacing * index)
        centre = np.reshape(direction, (3, 3)) @ (np.asarray(spacing) * (d.factor - 1) / 2)
        origin = tuple(float(v) for v in np.add(origin, centre))
    return {"origin": origin, "direction": direction}


def _save(path: Path, compressed: bool = False, **arrays) -> None:
    """Write an .npz file under a temporary name first, so a stopped run leaves no broken file."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        (np.savez_compressed if compressed else np.savez)(stream, **arrays)
    temporary.replace(path)


def _load_part(sample: Sample, axis: int) -> tuple[dict, AxisResult]:
    with np.load(sample.out / "parts" / f"axis{axis}.npz") as data:
        meta = json.loads(str(data["meta"]))
        costs, costs_max = data["bond_costs"], data["bond_costs_max"]
    certificate = None if meta["certificate"] is None else Certificate(**meta["certificate"])
    r = AxisResult(
        axis=axis, cost=meta["cost"], cross_section=tuple(meta["cross_section"]),
        bond_costs=costs, bond_costs_max=costs_max, certificate=certificate,
        seconds=meta["seconds"], voxel_size=sample.voxel_size, solid_density=sample.solid_density,
    )  # fmt: skip
    return meta, r


def _finished_axes(sample: Sample, failed: set[int]) -> MinCutResult | None:
    """The results of the axes of a file that finished although others failed (None if none)."""
    axes = {}
    for axis in sample.axes:
        if axis in failed:
            continue
        try:
            meta, axes[axis] = _load_part(sample, axis)
        except (OSError, ValueError, KeyError):
            continue
    return _result(sample, axes, meta) if axes else None


def _result(sample: Sample, axes: dict[int, AxisResult], meta: dict) -> MinCutResult:
    """The result of a file from its axes; ``meta`` is that of any of them (the volume numbers
    are the same in all)."""
    d = sample.downsampling
    if d.used:
        d = replace(d, original_solid_fraction=meta["solid_fraction_original"])
    return MinCutResult(
        shape=sample.shape, voxel_size=sample.voxel_size, solid_fraction=meta["solid_fraction"],
        axes=axes, solid_density=sample.solid_density, downsampling=d,
    )  # fmt: skip


def _part_ok(sample: Sample, axis: int) -> bool:
    """A saved axis is reused if input, options and code are unchanged, and if its cut sides are
    still there when the figure or the label file is yet to be made."""
    parts = sample.out / "parts"
    try:
        meta, _ = _load_part(sample, axis)
    except (OSError, ValueError, KeyError):
        return False
    if not _same_stamp(meta["stamp"], sample.stamp):
        return False
    pending = (sample.figure and not _current(sample, FIGURE)) or (
        sample.labels and not _current(sample, sample.label_files))  # fmt: skip
    return not pending or (parts / f"labels{axis}.npz").exists()


def _current(sample: Sample, files: tuple[str, ...]) -> bool:
    """These files of an earlier run (the figure or the label file) exist and show exactly these
    axes of this input, options and code."""
    try:
        saved = json.loads((sample.out / "results.json").read_text(encoding="utf-8"))
        return (all((sample.out / name).exists() for name in files)
                and set(saved["axes"]) == {str(a) for a in sample.axes}
                and _same_stamp(saved["input"], sample.stamp))  # fmt: skip
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


# --- output ------------------------------------------------------------------------------------


def _write_bonds(result: MinCutResult, path: Path) -> None:
    """One row per bond and axis: rank (1 = largest), area as % of the cross-section and in px²
    (and mm² with a voxel size), and whether it is a small bond (smaller than one voxel face)."""
    mm = result.voxel_size is not None
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["axis", "bond", "percent_of_cross_section", "area_px2"]
        writer.writerow(header + (["area_mm2"] if mm else []) + ["small"])
        for axis, r in result.axes.items():
            columns = [100 * r.bond_fractions, r.bond_areas_px2]
            if mm:
                columns.append(r.bond_areas_mm2)
            for k, values in enumerate(zip(*columns, strict=True)):
                small = int(r.small_bonds[k])
                writer.writerow([axis, k + 1, *(f"{v:.6g}" for v in values), small])


def _short(result: MinCutResult) -> str:
    return ", ".join(
        f"axis {a} {100 * r.cut_fraction:.4g} % ({r.n_bonds} bonds)" for a, r in result.axes.items()
    )


def _certified(r: AxisResult) -> str:
    return "" if r.certificate is None else str(r.certificate.ok)


def _duration(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds < 7200 else f"{seconds / 3600:.1f} h"


def _bytes(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{max(1.0, n / 1e6):.0f} MB"
