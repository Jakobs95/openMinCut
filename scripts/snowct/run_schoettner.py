"""Analyse the snow CT scans of Schöttner et al. (2026) with openMinCut, along x, y and z.

Reads data/snowct_schoettner/*.mhd and adds one row per scan and axis to
results/snowct/results_schoettner.csv. Scan/axis pairs already in that file are skipped.
The cuts run smallest files first in parallel with openMinCut's batch analysis
(`openmincut analyse`), as many at a time as the CPUs and memory allow. Working files go to
results/snowct/<results file name>/ so a stopped run can continue where it stopped.

    uv run python scripts/snowct/run_schoettner.py
    uv run python scripts/snowct/run_schoettner.py --memory 100 --results results/check.csv

x, y and z are the index directions of the MetaIO header: openMinCut's array axes 2, 1 and 0.
Areas in mm² use the header spacing (in mm); the minimum cut density uses an ice density of
917 kg/m³. Every cut is certified optimal.
"""

from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
from pathlib import Path

from openmincut.batch import Input, analyse_files
from openmincut.parallel import default_jobs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "snowct_schoettner"
RESULTS = ROOT / "results" / "snowct" / "results_schoettner.csv"
AXES = {"x": 2, "y": 1, "z": 0}  # name -> array axis of the (z, y, x) array
ICE_DENSITY = 917.0  # kg/m³
FIELDS = [
    "sample", "axis", "nx", "ny", "nz", "voxel_size_mm", "solid_fraction",
    "cut_fraction", "area_px2", "area_mm2", "min_cut_density_kg_m3",
    "n_bonds", "n_small_bonds", "cost_units", "certified", "seconds", "openmincut_version",
]  # fmt: skip


def rows(path: Path, result) -> list[dict]:
    """The rows of one analysed scan."""
    nz, ny, nx = result.shape
    table = []
    for name, axis in AXES.items():
        if axis not in result.axes:
            continue
        r = result.axes[axis]
        table.append({
            "sample": path.stem, "axis": name, "nx": nx, "ny": ny, "nz": nz,
            "voxel_size_mm": round(result.voxel_size * 1e3, 12),
            "solid_fraction": result.solid_fraction, "cut_fraction": r.cut_fraction,
            "area_px2": r.area_px2, "area_mm2": r.area_mm2,
            "min_cut_density_kg_m3": r.min_cut_density, "n_bonds": r.n_bonds,
            "n_small_bonds": r.n_small_bonds, "cost_units": r.cost,
            "certified": r.certificate.ok, "seconds": round(r.seconds, 1),
            "openmincut_version": version("openmincut"),
        })  # fmt: skip
    return table


def read_rows(results: Path) -> list[dict]:
    if not results.exists():
        return []
    with results.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(results: Path, rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: (r["sample"], r["axis"]))
    results.parent.mkdir(parents=True, exist_ok=True)
    with results.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(data: Path, default_results: Path, description: str | None = None) -> int:
    cli = argparse.ArgumentParser(description=description or __doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    cli.add_argument("--jobs", type=int, default=default_jobs(),
                     help="cuts at the same time (default: the number of CPUs)")  # fmt: skip
    cli.add_argument("--memory", type=float, metavar="GB",
                     help="memory of all cuts (default: 90%% of the available memory)")  # fmt: skip
    cli.add_argument("--scan", action="append", help="only this scan (file stem); repeatable")
    cli.add_argument("--results", type=Path, default=default_results,
                     help=f"results CSV (default: {default_results})")  # fmt: skip
    args = cli.parse_args()

    table = read_rows(args.results)
    done = {(r["sample"], r["axis"]) for r in table}
    inputs = []
    for path in sorted(data.glob("*.mhd")):
        axes = tuple(AXES[name] for name in AXES if (path.stem, name) not in done)
        if axes and (not args.scan or path.stem in args.scan):
            inputs.append(Input(path, axes))
    if not inputs:
        print(f"Nothing to do: every scan/axis is in {args.results}")
        return 0

    def save(path: Path, result) -> None:  # after every scan, so nothing finished is lost
        if not isinstance(result, str):
            table.extend(rows(path, result))
            write_rows(args.results, table)

    results = analyse_files(
        inputs,
        ROOT / "results" / "snowct" / args.results.stem,
        solid_density=ICE_DENSITY,
        figure=False,
        jobs=args.jobs,
        memory=None if args.memory is None else int(args.memory * 1e9),
        resume=True,
        on_result=save,
    )
    failed = [path.name for path, result in results.items() if isinstance(result, str)]
    print(f"Done: {len(table)} rows in {args.results}" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(run(DATA, RESULTS))
