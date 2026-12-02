"""1:1 plots of openMinCut on the Schöttner et al. (2026) scans against the reference values.

Reads data/snowct_schoettner/openmincut_results.csv and the reference table
data/snowct_schoettner/reference_mincut.csv, computed with the original implementation of
Hagenmuller et al. (2014). Writes docs/images/snowct_schoettner.png and prints the agreement.

    uv run python scripts/snowct/plot_schoettner.py

How the reference is read:
- `mincut_i_bond_area_m2` is the mean area of one bond, so the total cut area is
  mean x `mincut_i_bond_number`; no bonds (area empty) is a cut of area 0.
- Index i is the axis of the [z, y, x] array from SimpleITK: mincut_0 is the cut along z.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from openmincut.plotting import highlight_name, titled_figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "snowct_schoettner"
RESULTS = DATA / "openmincut_results.csv"
REFERENCE = DATA / "reference_mincut.csv"
FIGURE = ROOT / "docs" / "images" / "snowct_schoettner.png"
REFERENCE_AXES = "zyx"  # cut axis of mincut_0, mincut_1, mincut_2
AXIS_STYLE = {  # colour and marker per cut axis; shapes repeat the colours for colour blindness
    "x": ("#6baed6", "o"),
    "y": ("#fdae6b", "s"),
    "z": ("#74c476", "^"),
}
EDGE = ("black", 0.5)
QUANTITIES = (("area_mm2", "Minimum cut area", "mm²"), ("n_bonds", "Number of bonds", "-"))
BAND = 0.05  # relative tolerance for the agreement count


def load_reference() -> dict[tuple[str, str], dict]:
    values = {}
    with REFERENCE.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            for i, axis in enumerate(REFERENCE_AXES):
                n_bonds = int(float(row[f"mincut_{i}_bond_number"]))
                mean_m2 = float(row[f"mincut_{i}_bond_area_m2"] or "nan")
                area_mm2 = n_bonds * mean_m2 * 1e6 if n_bonds else 0.0
                values[Path(row["file"]).stem, axis] = {"area_mm2": area_mm2, "n_bonds": n_bonds}
    return values


def load_results(results: Path = RESULTS) -> dict[tuple[str, str], dict]:
    with results.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {
        (r["sample"], r["axis"]): {"area_mm2": float(r["area_mm2"]), "n_bonds": int(r["n_bonds"])}
        for r in rows
    }


def ratio(reference: float, measured: float) -> float:
    """Zero against zero agrees; a positive value against zero is an infinite discrepancy."""
    return measured / reference if reference else (1.0 if measured == 0 else math.inf)


def notes(name: str, pairs: list[tuple[float, float]]) -> list[str]:
    """Agreement in the corner of a panel; relative errors need a positive reference."""
    within = sum(abs(ratio(a, b) - 1) <= BAND for a, b in pairs)
    if name == "n_bonds":
        lines = [
            f"mean |ΔN|  {statistics.fmean(abs(b - a) for a, b in pairs):.2f}",
            f"identical  {sum(a == b for a, b in pairs)} of {len(pairs)}",
        ]
    else:
        errors = [abs(b - a) / a for a, b in pairs if a > 0]
        lines = [
            f"median |error|  {100 * statistics.median(errors):.2f}%",
            f"95th pct. |error|  {100 * float(np.percentile(errors, 95)):.2f}%",
        ]
    return [*lines, f"within ±{BAND:.0%}  {within} of {len(pairs)}"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="openMinCut results CSV")
    parser.add_argument("--out", type=Path, default=FIGURE, help="output figure")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Δ and ± on the Windows console
    reference, ours = load_reference(), load_results(args.results)
    keys = sorted(reference.keys() & ours.keys())
    ink, muted, rule = "#262624", "#5f5e5a", "#e6e5e1"
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    fig = titled_figure(None, figsize=(6.6, 3.6))
    for ax, (name, heading, unit) in zip(fig.subplots(1, 2), QUANTITIES, strict=True):
        points = [(k[1], reference[k][name], ours[k][name]) for k in keys]
        shown = [(axis, a, b) for axis, a, b in points if a > 0 and b > 0]  # log axes
        values = [v for _, a, b in shown for v in (a, b)]
        pad = 1.15 * (max(values) / min(values)) ** 0.06  # equal limits with a small margin
        lo, hi = min(values) / pad, max(values) * pad
        ax.plot([lo, hi], [lo, hi], color=muted, linewidth=1, zorder=2)
        for axis, (color, marker) in AXIS_STYLE.items():
            xy = [(a, b) for k, a, b in shown if k == axis]
            ax.scatter([a for a, _ in xy], [b for _, b in xy], s=32, color=color, marker=marker,
                       edgecolors=EDGE[0], linewidths=EDGE[1], zorder=3)  # fmt: skip
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        subs = (1.0, 2.0, 5.0) if hi / lo < 200 else (1.0,)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, subs=subs))
            axis.set_major_formatter(plain)
            axis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", color=rule, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#b4b2a9")
        ax.tick_params(colors=muted, labelsize=9, which="both")
        ax.set_title(heading, loc="left", fontsize=11, color=ink, pad=8)
        ax.set_xlabel(f"Hagenmuller et al. (2014) [{unit}]", color=ink, fontsize=10)
        ax.set_ylabel(f"openMinCut [{unit}]", color=ink, fontsize=10)
        text = notes(name, [(a, b) for _, a, b in points])
        ax.text(0.04, 0.96, "\n".join(text), transform=ax.transAxes, va="top", ha="left",
                fontsize=8.5, color=muted, linespacing=1.5)  # fmt: skip
        print(f"{heading}: " + "; ".join(" ".join(t.split()) for t in text))
    handles = [
        Line2D([], [], linestyle="none", marker=m, color=c, markeredgecolor=EDGE[0],
               markeredgewidth=EDGE[1], markersize=6, label=f"cut along {a}")
        for a, (c, m) in AXIS_STYLE.items()
    ] + [Line2D([], [], color=muted, linewidth=1, label="1:1")]  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False,
               fontsize=9, labelcolor=ink, handletextpad=0.4, columnspacing=1.4)  # fmt: skip
    highlight_name(fig)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    print(f"{len(keys)} scan/axis pairs ({len({k[0] for k in keys})} scans). Wrote {args.out}")


if __name__ == "__main__":
    main()
