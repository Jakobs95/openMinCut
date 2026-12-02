"""1:1 plot of openMinCut on the Dick et al. (2026) scans against Monteiro et al. (2026).

Reads data/snowct_dick/openmincut_results.csv, the published table
data/snowct_dick/reference_mincut.csv and the row each scan was mapped to
(`positional_row_guess` in data/snowct_dick/manifest.json). Both values are the minimum over
x, y and z of the cut area as a fraction of the cross-section, Monteiro's `mincut_min`.
Writes docs/images/snowct_dick.png (`--out` changes it) and prints the agreement per series and
per snow family, the numbers quoted in the README: the ratio openMinCut / Monteiro et al.

    uv run python scripts/snowct/plot_dick.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from openmincut.plotting import highlight_name, titled_figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "snowct_dick"
RESULTS = DATA / "openmincut_results.csv"
FIGURE = ROOT / "docs" / "images" / "snowct_dick.png"
SERIES = {  # fixed categorical order; marker shape repeats the snow family
    "DF_light_iso_3": ("#2a78d6", "o"),
    "DF_light_iso_8": ("#eb6834", "o"),
    "RG_dense_grad_10_3": ("#1baf7a", "s"),
    "RG_dense_grad_40_3": ("#eda100", "s"),
    "RG_dense_grad_100_3": ("#e87ba4", "s"),
    "RG_light_grad_100_3": ("#008300", "^"),
    "RG_light_grad_100_8": ("#6250d6", "^"),
    "RG_light_grad_100_17": ("#e34948", "^"),
}
FAMILIES = {"DF_light": "DF", "RG_dense": "dense RG", "RG_light": "light RG"}  # series prefix
EDGE = ("black", 0.5)


def load_pairs(results: Path = RESULTS) -> list[tuple[float, float, str]]:
    """(Monteiro, openMinCut, series) per scan, in % of the cross-section."""
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    with (DATA / "reference_mincut.csv").open(newline="", encoding="utf-8-sig") as stream:
        reference = {int(r[""]): float(r["mincut_min"]) for r in csv.DictReader(stream)}
    cuts: dict[str, dict[str, float]] = {}
    with results.open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            cuts.setdefault(r["sample"], {})[r["axis"]] = float(r["cut_fraction"])
    return [
        (100 * reference[record["positional_row_guess"]], 100 * min(cuts[sample].values()),
         record["series"])
        for sample, record in manifest.items()
        if len(cuts.get(sample, {})) == 3  # only scans with all three axes done
    ]  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="openMinCut results CSV")
    parser.add_argument("--out", type=Path, default=FIGURE, help="output figure")
    args = parser.parse_args()
    pairs = load_pairs(args.results)
    ink, muted, rule = "#262624", "#5f5e5a", "#e6e5e1"
    fig = titled_figure(None, figsize=(4.6, 4.6))
    ax = fig.subplots()
    values = [v for a, b, _ in pairs for v in (a, b)]
    lo, hi = min(values) / 1.4, max(values) * 1.4
    ax.plot([lo, hi], [lo, hi], color=muted, linewidth=1, zorder=2)
    for factor in (0.5, 2):
        ax.plot([lo, hi], [lo * factor, hi * factor], color=muted, linewidth=0.8,
                linestyle=(0, (4, 3)), zorder=2)  # fmt: skip
    for series, (color, marker) in SERIES.items():
        xy = [(a, b) for a, b, s in pairs if s == series]
        ax.scatter([a for a, _ in xy], [b for _, b in xy], s=34, color=color, marker=marker,
                   edgecolors=EDGE[0], linewidths=EDGE[1], zorder=3)  # fmt: skip
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(plain)
        axis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color=rule, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b4b2a9")
    ax.tick_params(colors=muted, labelsize=9, which="both")
    ax.set_xlabel("Monteiro et al. (2026), mapped row [%]", color=ink, fontsize=10)
    ax.set_ylabel(
        "openMinCut on Dick et al. (2026)\ncropped & downscaled [%]", color=ink, fontsize=10
    )
    ax.set_title("Minimum cut, min over x/y/z", loc="left", fontsize=11, color=ink, pad=8)
    ratios = [b / a for a, b, _ in pairs]
    notes = [
        f"n = {len(ratios)}",
        f"median ratio  {statistics.median(ratios):.2f}",
        f"within factor 2  {sum(0.5 <= q <= 2 for q in ratios)} of {len(ratios)}",
    ]
    ax.text(0.04, 0.96, "\n".join(notes), transform=ax.transAxes, va="top", ha="left",
            fontsize=8.5, color=muted, linespacing=1.5)  # fmt: skip
    handles = [
        Line2D([], [], color=muted, linewidth=1, label="1:1"),
        Line2D([], [], color=muted, linewidth=0.8, linestyle=(0, (4, 3)), label="factor 2"),
    ] + [
        Line2D([], [], linestyle="none", marker=m, color=c, markeredgecolor=EDGE[0],
               markeredgewidth=EDGE[1], markersize=6, label=s)
        for s, (c, m) in SERIES.items()
    ]  # fmt: skip
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=7.5,
              labelcolor=ink, handletextpad=0.4)  # fmt: skip
    highlight_name(fig)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.08)

    print("openMinCut / Monteiro et al. (2026), minimum over x/y/z:")
    print(f"{'series':<22} {'scans':>5} {'median':>7} {'lowest':>7} {'highest':>7}")
    for series in SERIES:
        sub = [b / a for a, b, s in pairs if s == series]
        if sub:
            print(f"{series:<22} {len(sub):>5} {statistics.median(sub):>7.2f} "
                  f"{min(sub):>7.2f} {max(sub):>7.2f}")  # fmt: skip
    print("\nby snow family (ratio = openMinCut / Monteiro et al.):")
    print(f"{'family':<9} {'scans':>5} {'median':>7} {'lowest':>7} {'highest':>7} "
          f"{'max |dev|':>9} {'within x2':>9}")  # fmt: skip
    groups = {name: [] for name in FAMILIES.values()}
    for a, b, series in pairs:
        groups[FAMILIES["_".join(series.split("_")[:2])]].append(b / a)
    for name, sub in groups.items():
        if sub:
            print(f"{name:<9} {len(sub):>5} {statistics.median(sub):>7.2f} {min(sub):>7.2f} "
                  f"{max(sub):>7.2f} {100 * max(abs(q - 1) for q in sub):>8.0f}% "
                  f"{sum(0.5 <= q <= 2 for q in sub):>9}")  # fmt: skip
    print(
        f"all {len(ratios)} scans: median ratio {statistics.median(ratios):.2f}, "
        f"{sum(0.5 <= q <= 2 for q in ratios)} within factor 2"
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
