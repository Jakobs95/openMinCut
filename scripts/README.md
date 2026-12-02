# Helper scripts

Run from the repository root after `uv sync`, which also installs the `dev` group with everything
the scripts need (matplotlib, psutil, SimpleITK).

| Script | Purpose |
|---|---|
| `benchmark.py` | Timing per stage and peak memory of the whole pipeline |
| `render_readme_figures.py` | Regenerate `demo.png`, `validation.png` and `sample.png` in `docs/images/` |
| `snowct/run_schoettner.py`, `snowct/run_dick.py` | Recompute CT comparisons into `results/snowct/` |
| `snowct/plot_schoettner.py`, `snowct/plot_dick.py` | Plot stored or recomputed CT results; `plot_dick.py` also prints the per-family statistics quoted in the README |

```sh
uv run python scripts/benchmark.py --sizes 128 256 --fractions 0.15 0.3 --json results/benchmark.json
uv run python scripts/render_readme_figures.py
uv run python scripts/snowct/plot_dick.py
```

The CT scripts `snowct/run_schoettner.py` and `snowct/run_dick.py` read MetaIO (`.mhd`) files and
need the `metaio` extra (`uv sync --extra metaio`); the default `uv sync` has it through the `dev`
group. The plot scripts and `render_readme_figures.py` need matplotlib (the `plots` extra) and
`benchmark.py` needs psutil, both also in the `dev` group.

The benchmark and CT helpers accept `--help`.
See [CT validation](../docs/SNOWCT_VALIDATION.md) for dataset-specific commands and
[the user guide](../docs/GUIDE.md) for the package's normal CLI.

Notes:

- The benchmark runs every configuration in a fresh process and first runs all stages (flow, cuts,
  certificate, bonds) on a tiny volume, so its times exclude loading or compiling the code. If a
  measuring process dies, for example when it runs out of memory, the benchmark prints its exit
  code, goes on with the next configuration and exits with status 1.
- `render_readme_figures.py` and `snowct/plot_dick.py` overwrite files in `docs/images/` unless
  given `--output DIR` and `--out FILE` respectively. `docs/images/title.svg` is made by hand and
  has no script.
