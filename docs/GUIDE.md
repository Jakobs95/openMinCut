# User guide

## 1. Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then open a terminal
in the project folder (the one containing `pyproject.toml`). Run:

```sh
uv sync
```

This installs Python and the required packages. Run all terminal commands below from this
folder, with the `uv run` prefix shown.

## 2. Try the demo

```sh
uv run openmincut demo
```

This analyses three synthetic samples. Open `results/demo/overview.png` to see the results.
The first run takes longer because it compiles the solver.

![Per-axis results for the fibre sample](images/sample.png)

*Each row shows one cut direction. Blue and orange are the two sides of the cut;
red marks the bonds that must be broken to separate them.*

## 3. Prepare your data

You need a **segmented 3D image with cubic voxels**: `0` means void and **every other value means
solid**, e.g. `1`, `255`, `True`, or labels such as `1` and `2`. Segment greyscale images first;
otherwise almost everything counts as solid.

| Your file | What to do |
|---|---|
| `.npy` or `.npz` | Use directly; an `.npz` must contain exactly one array |
| `.mhd` or `.mha` | Use directly; keep the `.mhd` voxel data file beside its header |
| A 3D TIFF stack | Convert to `.npy` with the terminal command below |

```sh
uv run --with tifffile python -c "import numpy as np, tifffile; np.save('sample.npy', tifffile.imread('stack.tif'))"
```

Replace `stack.tif` with your file's path. This converts the format; it does not segment the image.

## 4. Analyse your sample

Put `sample.npy` in the project folder, then run:

```sh
uv run openmincut analyse sample.npy
```

Replace `sample.npy` with your file's name or path (use quotes if it contains spaces).
Results go to `results/sample/`, named after the input file. If two inputs have the same name
(`a.npy` and `a.mhd`), the second one gets its suffix or a number added; the log says so.
All three array axes are analysed; none is assumed to be vertical.
MetaIO arrays use `(z, y, x)` order, so axis 0 is z.

To add physical units, supply the voxel edge length in µm and, optionally, the solid density
in kg/m³. For 10 µm voxels of ice:

```sh
uv run openmincut analyse sample.npy --voxel-um 10 --solid-density 917
```

MetaIO files supply voxel size from their header (spacing in mm); `--voxel-um` overrides it, with
a warning if it differs from the header. A header without spacing gives no voxel size, and a header
with non-cubic voxels is an error unless you give `--voxel-um`. Warnings are printed as
`warning: ...`.

## 5. Read the results

Open **`summary.txt` first**, then **`figure.png`** in the sample's result folder.
The `analyse` command creates this figure automatically: a 3D view, side view, bond map
and bond-area distribution for each axis. `--no-figure` skips it.

| Result | Meaning |
|---|---|
| Cut area | Smallest solid area separating the two opposite faces; px² means voxel-face area |
| Cut fraction | Cut area / sample cross-section; `0.01` means 1%. Zero means no solid path joins the faces, and `summary.txt` says so |
| Bonds | Separate patches of solid crossed by the cut; their areas add up to the cut area |
| Small bonds | Bonds below 1 px²; still included in all totals |
| Minimum-cut density | Cut fraction × supplied solid density |
| Certificate | Checks that the reported cut has the smallest possible weighted graph cost |

For further analysis, `bonds.csv` has one row per bond; `results.json` contains the full
numbers and statistics. Physical areas in mm² are added when voxel size is known.

**Label file (`--labels`).** `<name>_labels.mhd` (with its data file `<name>_labels.zraw`) stores
the cut sides of all axes in one volume, e.g. for a 3D viewer. `<name>` is that of the input file,
plus the setup if downsampled: `scan_labels.mhd` or `scan_ds2_majority_labels.mhd` for `scan.mhd`.
`0` is void. A solid voxel has one digit per axis: ones = axis 0, tens = axis 1, hundreds = axis 2.

| Digit | Meaning |
|---|---|
| `1` | Solid on the slice-0 side of the cut along this axis |
| `2` | The rest of the solid |
| `0` | This axis was not cut |

For example, `121` lies before the cuts of axes 0 and 2 and beyond the cut of axis 1; with
`--axes 0` only, the values are 0, 1 and 2. In Python: `side = labels // 10**axis % 10`. The file
has the voxels of the analysed volume (after downsampling, if used), and openMinCut reads it back
as the same solid.

![A slice of a label file in ParaView, one colour per value](images/labels_paraview.png)

*A slice orthogonal to z (axis 0) of a label file in ParaView. In the Color Map Editor, "Interpret
Values As Categories" gives each of the 8 combinations of cut sides its own colour; void is white.*

To show the cut of one axis only, give the values with the same digit for that axis the same
colour: two colours instead of eight.

| Cut along | Slice-0 side | Rest of the solid |
|---|---|---|
| Axis 0 (ones) | 111, 121, 211, 221 | 112, 122, 212, 222 |
| Axis 1 (tens) | 111, 112, 211, 212 | 121, 122, 221, 222 |
| Axis 2 (hundreds) | 111, 112, 121, 122 | 211, 212, 221, 222 |

Area is an estimate: large axis-aligned planes read about 7.3% low, and small bonds have
additional rim effects. The cut fraction and the minimum-cut density carry the same bias: a fully
solid sample reads about 0.93, not 1, and a small sample reads less, because the voxels at its
lateral faces have fewer neighbours. Compare samples at similar resolution. If several cuts are equally
minimal, the one closest to slice 0 is reported. Details: [Method](METHOD.md).

## 6. Optional: change the analysis

Add options after the input file:

| Option | Effect |
|---|---|
| `--axes 0 2` | Analyse only axes 0 and 2. It takes every number after it: give the file names first, or end the axes with `--` |
| `--invert` | Swap solid and void |
| `--out my_results` | Choose the output folder |
| `--no-figure` | Skip figures to save time and memory |
| `--labels` | Also write the [label file](#5-read-the-results) `<name>_labels.mhd`: the cut sides of every axis |
| `--jobs 1` | Compute one cut at a time to reduce memory use |
| `--memory 16` | Set the estimated combined memory budget to 16 GB (a positive number); not a hard limit. Default: 90 % of the memory available at the start |
| `--downsample 2 --downsample-method majority` | Reduce a very large volume before the cut; both options are needed, see [Downsampling](#7-optional-downsampling) |
| `--resume` | Reuse completed cuts when the input, settings and code still match |

To analyse all supported files in a folder:

```sh
uv run openmincut analyse scans/ --no-figure --resume
```

Each sample gets its own folder under `results/`; `results/summary.csv` combines the results.
A failed sample does not stop the others; its finished axes stay in `summary.csv`, followed by a
row with the error. Use `uv run openmincut analyse --help` for all options.

**Memory.** The cuts of all files share a memory budget. By default it is 90 % of the memory that
is available when the run starts; the log states it, for example `within 52.1 GB of memory
(90 % of 57.9 GB available)`. Windows counts the standby (prefetch) cache as available, because
it is released when programs need it. Programs started later are not counted: on a shared machine,
set `--memory` or lower `--jobs`. A cut is estimated at about 32 bytes per voxel plus 0.3 GB (37
bytes per voxel with figures or `--labels`), so a 400³-voxel cut needs about 2.3 GB without
figures. Drawing the figure of three axes needs about 25 bytes per voxel plus 0.64 GB; writing their
label file about 21 bytes per voxel plus 0.3 GB. A cut larger than the budget runs alone; the log
says so. These are estimates, not a hard limit.

## 7. Optional: downsampling

Downsampling reduces the volume before the cut: every block of N × N × N voxels becomes one
voxel. A factor of 2 leaves one eighth of the voxels, so a cut needs about one eighth of the
memory and less time. Use it only if a volume is too large for your computer or too slow: one cut
of a 1080³-voxel volume needs about 41 GB at full resolution and about 5 GB with a factor of 2. It
is preprocessing, not part of the minimum-cut method, and it changes the result: thin necks can
break or disappear, and the areas and bonds of the coarser volume are not those of the original.
If the volume fits, analyse it at full resolution.

```sh
uv run openmincut analyse sample.npy --downsample 2 --downsample-method majority --voxel-um 10
```

**You must choose the method.** There is no default, because the two methods give different
results. A factor above 1 without a method is an error, and so is a method without a factor;
factor 1 changes nothing. Downsample only after
segmentation: openMinCut takes the segmented image, so this is always the order.

| Method | A voxel of the reduced volume is | Use |
|---|---|---|
| `majority` | solid if at least half of its block is solid | Preferred, especially for bond analysis |
| `decimate` | the first voxel of its block, as in `volume[::N, ::N, ::N]` | To follow work that did this |

- **`decimate`** keeps 1 of N³ voxels (1 of 8 for N = 2) and ignores the others, without
  anti-aliasing. Whether a thin neck survives or breaks depends on where it falls on the sampling
  grid, and surfaces get staircase noise.
- **`majority`** lets all voxels of a block decide, so the result does not depend on which voxel
  of a block would have been sampled. A block that is exactly half solid (possible only for even N)
  counts as solid, which slightly favours solid.
- **In the literature.** Hagenmuller et al. (2014) reduced the resolution by a factor of 2 after
  segmentation without stating how. The Dick et al. scans in `data/snowct_dick` were decimated
  (`[::2, ::2, ::2]`, our assumption, see [data/NOTICE.md](../data/NOTICE.md)). Part of any
  difference to published values may come from this choice, so always report factor and method.

**What changes.**

- The voxel size is multiplied by the factor: `--voxel-um 10` with `--downsample 2` analyses
  20 µm voxels. Give the voxel size of the original volume (or let the MetaIO header supply it).
- A side that is not a multiple of the factor loses its last voxels (41 voxels with a factor of 2
  become 40). The log (in Python: a warning) says how many layers per axis; the number of voxels is in the results.
- Shape, voxel size, solid fraction and areas in px² describe the reduced volume. Original shape
  and solid fraction are kept beside them.

**Comparing across resolutions.** Areas in mm², the cut fraction and the minimum cut density
keep their meaning and can be compared with full-resolution results, approximately: a cut
through bonds many voxels wide changes little. Areas in px² cannot, since 1 px² of the reduced
volume is N² px² of the original. Bonds are affected most. Thin necks can merge or vanish, so
expect fewer, larger bonds. The small-bond threshold (1 px²) covers N² times more physical area.
And because the rim of a bond counts less than its inside (a 2 × 2 neck counts 0.47 of its area,
an 8 × 8 neck 0.80, see [METHOD.md](METHOD.md)), a bond spanning fewer voxels loses more of its
area. Compare bond counts and small-bond statistics only between runs of the same resolution,
or first analyse one sample both ways to see how much your material is affected.

**Where the setup is recorded.** The log prints it first (`x.npy: downsampling by 2 (majority):
1080 x 1080 x 1080 -> 540 x 540 x 540 voxels, voxel size 10 -> 20 um; ...`). It also stands in
`summary.txt` and in the figure title. `results.json` and the summary table always have
`downsample_factor` and `downsample_method` (1 and `none` at full resolution). For downsampled
runs they add the original shape, solid fraction and voxel size, and the cropped voxels
(`original_shape`, `original_solid_fraction`, `original_voxel_size_m`, `cropped_voxels`; in the
table `solid_fraction_original` and `cropped_voxels`).

**Folders.** A downsampled run never overwrites full-resolution results. Its folder carries the
setup: `results/sample_ds2_majority/`; for several files each folder gets the suffix and the
table is `results/summary_ds2_majority.csv`. With `--out` for a single file, the folder is used as
given, but a folder that holds results of another setup, full resolution included, stops the run
with an error: choose another `--out` or remove the folder. `--resume` follows the same rule and
reuses only axes of the same factor and method. Results of earlier versions count as full
resolution.

In Python, `min_cut` takes the same two options; `result.downsampling` holds the setup, and
`downsample()` returns the reduced volume itself:

```python
import numpy as np
from openmincut import downsample, min_cut

solid = np.load("sample.npy")
result = min_cut(solid, voxel_um=10, downsample_factor=2, downsample_method="majority")
print(result.shape, result.voxel_size)  # of the reduced volume; the voxel size is in metres
print(result.downsampling.original_shape, result.downsampling.cropped_voxels)

reduced = downsample(solid, 2, "majority")  # the reduced volume, if you need it
```

## 8. Optional: use Python

Save this as `analyse.py` in the project folder, then run `uv run python analyse.py`:

```python
import numpy as np
from openmincut import min_cut

solid = np.load("sample.npy")
result = min_cut(solid, voxel_um=10, solid_density=917)
print(result.summary())
print(result[0].area_mm2, result[0].n_bonds)  # axis 0
```

`axes` takes one axis or several, for example `axes=2` or `axes=(0, 2)`; by default it is every
axis at least two voxels thick.

Use **micrometres** in both: `voxel_um=10` in Python, `--voxel-um 10` in the terminal.
Omit both physical inputs to work in voxel units (`area_px2`).
`min_cut()` returns numbers; it does not save files or figures automatically. For the label file,
use `min_cut(solid, keep_labels=True)` and `write_labels("scan_labels.mhd", solid, result)` from
`openmincut.labels`. See [examples/quickstart.py](../examples/quickstart.py) for plotting and more
result fields.

## 9. Checks and troubleshooting

To check the installation on synthetic samples with known answers:

```sh
uv run openmincut validate
```

Read `results/validation/report.md`. `validate` also checks that the package's weights and area
conversion equal the reference values, and a failure of this check makes `validate` fail. See
[Verification](VERIFICATION.md) for details.

- **Solid fraction near 100 %:** only `0` counts as void, so an unsegmented greyscale image is
  almost all solid; segment it first.
- **Unexpected solid fraction:** check which value marks solid; use `--invert` if reversed.
- **Memory failure:** add `--jobs 1 --no-figure --resume`. One 400³-voxel cut needs roughly
  2.3 GB without figures (see Memory in section 6). If a single cut is still too large, consider
  [downsampling](#7-optional-downsampling).
- **Long run:** run time depends on the size and complexity of the cut, not only on the volume
  size, so dense samples take much longer than sparse ones of the same size. Files start smallest
  first by their size on disk: for compressed files (`.zraw`, compressed `.mha` or `.npz`) this
  follows the amount of solid surface and so the run time (Spearman ρ = 0.85–0.96 on our test
  scans), for uncompressed ones it is the volume size. A single cut shows no progress of its own.
  With `--jobs` above 1, a line `still running (k/N cuts finished): ...` lists the running cuts
  after every 10 minutes without a finished cut; with `--jobs 1` there is none.
- **Missing SimpleITK:** run `uv sync --extra metaio`.
- **Certificate failure:** keep the input and report the error with the command and package version.
