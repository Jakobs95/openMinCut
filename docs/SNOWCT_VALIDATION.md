# CT validation

The stored comparisons use published reference values computed with the implementation
of Hagenmuller et al. (2014).

| Dataset | Inputs and references | Stored openMinCut results |
|---|---|---|
| [Schöttner](../data/snowct_schoettner/README.md) | 25 weak-layer scans with per-scan, per-axis references | All 75 directions |
| [Dick / Monteiro](../data/snowct_dick/README.md) | 50 scans with inferred assignments to the Monteiro table | All 150 directions |

Scans, reference values, provenance, and `openmincut_results.csv` are stored in the respective
dataset folders. The Dick/Monteiro assignments and preprocessing assumptions prevent an
identical-input comparison.

## Reproduce the stored figures

Run from the repository root after `uv sync`:

```sh
uv run python scripts/snowct/plot_schoettner.py
uv run python scripts/snowct/plot_dick.py
```

These read the stored CSVs, print agreement statistics, and update the comparison figures
in `docs/images/`. Use `--out results/<name>.png` for a separate figure.

## Recompute

```sh
uv run python scripts/snowct/run_schoettner.py
uv run python scripts/snowct/run_dick.py
```

New CSVs go to `results/snowct/results_schoettner.csv` and `results/snowct/results_dick.csv`.
Each row contains a scan, axis, geometry, solid fraction, cut fraction, areas, bond counts,
certificate status, runtime, and package version. Areas in mm² use the header spacing;
minimum-cut density uses 917 kg/m³.

Options are `--scan <stem>` (repeatable), `--jobs`, `--memory <GB>`, and `--results <CSV>`.
Rerunning a command skips rows already in that CSV and resumes saved axes from
`results/snowct/<CSV stem>/`. Allow about 2.3 GB per 400³ cut and 11 GB for the largest
Schöttner cut (996 × 996 × 336); figures are disabled during analysis. By default the cuts share
90% of the memory available at the start; smaller files start first, and a cut larger than the
`--memory` budget runs alone.

Plot a recomputed table with:

```sh
uv run python scripts/snowct/plot_dick.py --results results/snowct/results_dick.csv --out results/snowct/dick.png
```

The Schöttner plot accepts completed scan/axis pairs; the Dick plot requires all three axes
of a scan. Compare `cut_fraction` and `n_bonds` with the stored values when checking a new run.

## Dick / Monteiro agreement

`uv run python scripts/snowct/plot_dick.py` prints the ratio openMinCut / Monteiro et al. (2026)
of the minimum cut area, taken as the minimum over x, y and z, per series and per snow family.
The README quotes the family table (stored results):

| Family | Scans | Median | Lowest | Highest | Largest deviation | Within factor 2 |
|---|---|---|---|---|---|---|
| DF | 16 | 0.83 | 0.43 | 2.30 | 130% | 12 |
| Dense RG | 24 | 0.98 | 0.86 | 1.14 | 14% | 24 |
| Light RG | 10 | 0.93 | 0.74 | 1.10 | 26% | 10 |
| All | 50 | 0.97 | | | | 46 |

The largest deviation of dense RG is 14.2%, which the README rounds up to "within 15%". The
four scans outside a factor of two are all DF, whose cut is below 0.1% of the cross-section.
Because the row assignments and preprocessing are assumed, these ratios are a plausibility
check, not a validation on identical inputs.

## Stored results

The stored Schöttner table contains complete fields for all 75 directions. The Dick table
contains complete fields for all 150 directions, as written by `run_dick.py`. All stored
directions are recorded as certified.

The labels x, y, and z refer to the MetaIO header directions, corresponding to NumPy
array axes 2, 1, and 0. Source-data details and licences are given in each dataset's README.
