<h1><img src="docs/images/title.svg" alt="openMinCut" height="48"></h1>

<!-- Level 3: Interactive -->
[![AI Contribution](https://raw.githubusercontent.com/Essk/ai-contribution-level/main/badges/level-3.svg)](https://github.com/Essk/ai-contribution-level)

**Minimum-cut analysis of 3D microstructures.**

openMinCut measures how well the solid in a porous material is bonded together. Given a 3D binary
image, solid and void (for example ice and air in a micro-CT scan of snow), it finds the *minimum
cut*: the smallest area of solid that has to be broken to separate two opposite faces of the
sample. It then splits this cut into its separate **bonds** and measures each of them, along all
three axes. The analysis can also be run on the inverted structure to obtain pore-space-related metrics.

![The minimum cut through three synthetic microstructures](docs/images/demo.png)

*The minimum cut along axis 0 (pointing up) of three synthetic microstructures: rounded grains
like snow, an open-cell foam and a fibre mat like felt or paper. Blue: solid connected to the
bottom face. Orange: the rest of the solid, lifted to open the cut. Red: the bonds, where the
minimum cut passes through the solid. Above each sample: the cut area in % of the cross-section
and the number of bonds. Made with `uv run openmincut demo`.*

## Where it comes from

openMinCut is an open implementation of an established analysis, not a new method. It builds on
the work of many people:

- **The idea.** Relating the strength of a porous material to the solid area on a failure surface
  is old, and used for ceramics and powder compacts as well as for snow. For snow, Ballard &
  McGaw (1965) and Ballard & Feldt (1966) wrote the ice area on a failure surface as the sum of
  the bond cross-sections.
- **The mathematics.** The smallest such surface is a minimum cut, which equals the maximum flow
  through the solid (Ford & Fulkerson, 1956). Surface areas on a voxel grid are measured with
  Cauchy–Crofton edge weights (Boykov & Kolmogorov, 2003; Daněk & Matula, 2011b).
- **The application to snow.** Hagenmuller et al. (2014) brought these together on micro-CT
  images of snow and defined the minimum cut density: the ice density times the share of the
  cross-section taken by the minimum cut. openMinCut computes the same quantity. Please consider citing this paper if you use openMinCut.
- **Why it matters.** Schöttner et al. (2026)
  found the vertical minimum cut area to be the best single predictor of the stiffness and
  strength of weak snowpack layers, among 44 microstructural descriptors.
  Monteiro et al. (2026) used minimum-cut area as a
  proxy for weak-layer fracture energy, based on the smallest ice area that must be broken.

**How it was made.** openMinCut was developed from publicly available descriptions of the method,
with extensive help from AI coding assistants (Claude Opus 5.5 & ChatGPT 6.1 Sol). Particular care
went into the software structure, mathematical assumptions, and validation, so that users can
check the results independently.
Code from earlier snow-specific implementations was not used; no public source release could be
located. Some implementation choices are also undocumented—for example, which cut to report when several
have the same minimal area, or how the cut is split into bonds. These choices may affect
agreement with earlier results; the comparisons on real snow
[below](#3-real-snow-25-scans-of-schöttner-et-al-2026) explore those differences.
Independent optimality certificates, automated tests, and comparisons against published results
provide evidence users can inspect themselves (see [“Is it correct?”](#is-it-correct)). References
and design decisions are documented in [LITERATURE.md](docs/LITERATURE.md).

## Start here

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), a tool that installs
Python and all packages for this project. In a terminal, inside the project folder:

```powershell
uv sync                  # once: installs everything into the project folder (.venv)
uv run openmincut demo   # see what openMinCut does: figures in results/demo/
```

| You want to… | Run | Then look at |
|---|---|---|
| See what openMinCut does | `uv run openmincut demo` | `results/demo/overview.png` |
| Check that it computes correctly | `uv run openmincut validate` | `results/validation/figures/overview.png` |
| Analyse your own sample | `uv run openmincut analyse my_sample.npy` | `results/my_sample/` |
| Analyse many samples in parallel | `uv run openmincut analyse my_folder/` | `results/summary.csv` |
| Analyse a volume too large for your memory | `uv run openmincut analyse my_sample.npy --downsample 2 --downsample-method majority` | `results/my_sample_ds2_majority/` ([Downsampling](docs/GUIDE.md#7-optional-downsampling)) |
| Save the cut sides of all axes as one label volume | `uv run openmincut analyse my_sample.mhd --labels` | `results/my_sample/my_sample_labels.mhd` ([Label file](docs/GUIDE.md#5-read-the-results)) |
| Use it in your own Python code | `uv run python examples/quickstart.py` | [examples/quickstart.py](examples/quickstart.py) |
| See all options of a command | `uv run openmincut analyse --help` | |

**New to the project? The [user guide](docs/GUIDE.md) covers:**

- [Preparing your data](docs/GUIDE.md#3-prepare-your-data): formats and how to convert a TIFF stack
- [Analysing a sample](docs/GUIDE.md#4-analyse-your-sample) and
  [reading the results](docs/GUIDE.md#5-read-the-results): every output number
- [Options](docs/GUIDE.md#6-optional-change-the-analysis): axes, folders of samples, parallel jobs,
  memory budget, resuming
- [Downsampling](docs/GUIDE.md#7-optional-downsampling): for volumes too large for your memory
- [Using Python](docs/GUIDE.md#8-optional-use-python)
- [Checks and troubleshooting](docs/GUIDE.md#9-checks-and-troubleshooting): memory, long runs, errors

Run time depends on the size and complexity of the cut, not only on the size of the volume: dense
samples take much longer. With `--jobs` above 1, a line reports what is still running after every
10 minutes without a finished cut.

## What you get

For each array axis (0, 1 and 2; an axis only one voxel thick is skipped by default):

| Result | Meaning |
|---|---|
| Minimum cut area | The smallest solid area separating the first slice from the last, in px² (the area of one voxel face) and in % of the cross-section |
| Bonds | The separate patches of solid the cut passes through: their number, the area of each, and statistics |
| Small bonds | Bonds smaller than one voxel face (1 px²), i.e. below the resolution of the image |
| Certified | Proof that the reported area is the true minimum (see below) |

Nothing in openMinCut is specific to one material, and no physical constants are needed. Two
optional inputs add physical values:

| Optional input | Adds |
|---|---|
| `--voxel-um 10`: edge length of the (cubic) voxels | Areas in mm², bonds per mm² |
| `--solid-density 917`: density of the solid in kg/m³ (here ice) | The minimum cut density of Hagenmuller et al. (2014), in kg/m³ |

The volume can be any box (x ≠ y ≠ z) as long as the voxels are cubes. `0` is void and every
other value solid, so masks (0/1, 0/255) and label volumes (e.g. 0/1/2) can be used directly. No
axis is assumed to be vertical, and the same input always gives the same output.

With `--labels`, the cut sides of all axes are also saved as one label volume, named after the
input (`scan_labels.mhd` for `scan.mhd`): `0` is void, and a solid voxel has one digit per axis
(ones = axis 0, tens = axis 1, hundreds = axis 2), `1` on the slice-0 side of that axis's cut and
`2` beyond it, e.g. `121`. In a 3D viewer such as ParaView, colouring by these values as categories
shows all cuts at once, and extracting one digit (e.g. with a Calculator filter) shows a single
cut. See the [label file](docs/GUIDE.md#5-read-the-results).

A volume too large for your memory can be reduced before the cut with `--downsample N
--downsample-method majority` (or `decimate`; the method must be chosen). This is preprocessing,
not part of the method: it changes the result, the results state the setup, and they go to a
separate folder. See [Downsampling](docs/GUIDE.md#7-optional-downsampling).

## Is it correct?

Four independent lines of evidence; details in [docs/VERIFICATION.md](docs/VERIFICATION.md).

Lines 1 and 2 show that openMinCut solves its problem exactly: it finds the cut of smallest
cost, with every voxel contact weighted by the Cauchy–Crofton weights. How close that cost comes
to the true area of the surface is a property of the method, not of the code.

**Orientation bias.** The graph samples only 13 undirected neighbour directions. Its weights
are normalised to give the correct area *averaged
over all plane orientations*, so individual orientations still have a bias. For a plane
perpendicular to an array axis, each unit of area away from the rim cuts one face-neighbour,
four edge-neighbour and four corner-neighbour connections, with weights 63, 36 and 28:

> Estimated area / true area = κ (63 + 4 × 36 + 4 × 28) = 319κ = 0.926706…,
> where κ = 2 / (3 × 63 + 6 × 36 × √2 + 4 × 28 × √3).

This is about a 7.3 % underestimate that persists as the plane grows. It comes from the limited
set of graph directions; even the unrounded Crofton weights give almost the same factor
(0.926623). Other plane orientations can overestimate area by up to about 2.3 %.

Small bonds measure less still, because the contacts at their rim leave the solid:
a single face contact counts 0.18 px², and square necks of
2 × 2 and 8 × 8 voxels count 0.47 and 0.80 of their area
(see [docs/METHOD.md](docs/METHOD.md)). Lines 3 and 4 compare with the original implementation.
According to Hagenmuller et al. (2014), it uses the 13-direction Crofton scheme of Daněk & Matula
(2011b), whose normalisation and rounding are not published. The paper quotes a maximum deviation
from the true area of about 10 %, while the bias of the scheme used here is −7.3 % to +2.3 %, so
we cannot tell whether the weights are the same.

### 1. Every result comes with a proof

To find the minimum cut, openMinCut first pushes as much "flow" as possible through the solid from
one face to the other, where each voxel contact can carry at most its own area. All of this flow
has to cross *every* cut, so no cut can be smaller than the flow. If the reported cut is exactly
as large as the flow, no smaller cut exists: it is the minimum.

After every run, a short, separate piece of code ([certificate.py](src/openmincut/certificate.py),
under 100 lines of plain numpy, sharing only the problem definition with the solver) checks
exactly this on your input volume: the flow stays within every contact's limit, no flow is
created or lost inside the sample, the cut separates the two faces, and flow and cut have the
same value. It checks both reported cuts, the one closest to the first and the one closest to the
last slice, and openMinCut also checks that the bond areas add up to the cut area. If any check
fails, openMinCut stops with an error instead of returning a result. The check is on by default,
also for your own samples:

```python
>>> r = min_cut(solid)[0]          # a synthetic grain sample, axis 0
>>> r.certificate
Certificate(flow_value=24407, cut_cost=24407, capacity_ok=True, conservation_ok=True,
            flow_value_consistent=True, cut_valid=True)
>>> r.certificate.ok
True
```

The tests also feed it deliberately broken flows and cuts, which it must reject.

### 2. Synthetic samples with known answers

Sixteen synthetic samples have answers that are known exactly from geometry, from a solid block
and a 3D checkerboard to layers, columns, a rod scaffold and random grains, and samples whose
weakest section lies deep inside, such as a weak layer, an hourglass and a stepped cut. Most are
boxes with three different side lengths, so every axis is checked with its own cross-section.
`uv run openmincut validate` analyses all of them and compares the cut, every bond and the
certificate with the expected values. It also checks that the package's weights and area factor
equal the reference constants from which those values are computed:

![All 16 validation cases pass](docs/images/validation.png)

*All 16 cases pass. Each tile shows one sample cut along the axis with the most bonds, pointing
up. Blue: solid connected to the first slice; orange: the rest, lifted to open the cut; red: the
bonds. Below each sample: the computed cost (the cut area in integer weight units), the expected
cost in brackets, and the number of bonds. In uniform samples every flat cut is minimal, and
openMinCut reports the one nearest slice 0.*

### 3. Real snow: 25 scans of Schöttner et al. (2026)

25 snow micro-CT scans of weak snowpack layers from Schöttner et al. (2026), from 336³ to
996 × 996 × 336 voxels, are analysed along all three axes (75 directions) and compared with the
reference values of that paper, computed with the original implementation of Hagenmuller et al.
(2014). Each point is one scan cut along one axis:

![openMinCut against Hagenmuller et al. (2014) on snow micro-CT scans](docs/images/snowct_schoettner.png)

*Each point compares one scan and cut axis with Hagenmuller et al. (2014). Left: minimum cut area;
right: number of bonds. The diagonal marks exact agreement; both axes are logarithmic.*

The cut areas agree to 0.14 % in the median and to within 1 % in 95 % of the directions;
openMinCut's are smaller in 71 of 75. Differences of this size can come from rounding, for
example of the edge weights. One cut differs by more than 5 %: scan e0000541_J along z, 7.8 %
smaller; the cause is not known. Bond counts differ by a few bonds (at most 12, in a cut of about
1050 bonds), and openMinCut never reports more than the reference: when several cuts have the
same minimal area, the number of bonds depends on which of them is reported. Scans and reference
values:
[data/snowct_schoettner/](data/snowct_schoettner/README.md); analysis scripts:
[scripts/snowct/](scripts/snowct/); commands, results and figure:
[docs/SNOWCT_VALIDATION.md](docs/SNOWCT_VALIDATION.md).

### 4. Real snow: Dick et al. (2026) against Monteiro et al. (2026)

Monteiro et al. (2026) published minimum cuts for 271 snow CT images, among them images from the
time series of Dick et al. (2026), computed with the original implementation. The published table
has no image names, so we picked 50 public Dick et al. scans that plausibly match its rows and
analysed them with openMinCut:

![openMinCut on Dick et al. (2026) scans against the values of Monteiro et al. (2026)](docs/images/snowct_dick.png)

*Each point is one Dick et al. (2026) scan, compared with the row of Monteiro et al. (2026) it was
mapped to. Both values are the minimum over x, y and z of the cut area in % of the cross-section.
Colour: Dick et al. series; marker: snow family (circle DF, square dense RG, triangle light RG).
Solid line: 1:1; dashed: factor 2. Logarithmic axes.*

| Monteiro et al. rows | Dick et al. series | Snow, gradient, mean temperature | Scans |
|---|---|---|---|
| 126–133 | DF_light_iso_3 | light DF, 0 K/m, −3 °C | 8 |
| 134–141 | DF_light_iso_8 | light DF, 0 K/m, −8 °C | 8 |
| 148–155 | RG_dense_grad_100_3 | dense RG, 100 K/m, −3 °C | 8 |
| 156–163 | RG_dense_grad_10_3 | dense RG, 10 K/m, −3 °C | 8 |
| 164–171 | RG_dense_grad_40_3 | dense RG, 40 K/m, −3 °C | 8 |
| 196 | RG_light_grad_100_17 | light RG, 100 K/m, −17 °C | 1 |
| 204–211 | RG_light_grad_100_3 | light RG, 100 K/m, −3 °C | 8 |
| 212 | RG_light_grad_100_8 | light RG, 100 K/m, −8 °C | 1 |

Rows were assigned to series by initial density and specific surface area, and by how the grain
type evolves along the rows. Within a series, the k-th row was mapped to the k-th scan of eight
roughly daily ones (0, 24, …, 144 h and the last scan). These assignments are our inference, not
published identifiers.

To make the local MetaIO files from the published segmented Zarr archives, we assumed the
following: the central 800³ voxel region of each scan (`z[50:850], y[250:1050], x[250:1050]` of
900 × 1300 × 1300), downscaled by a factor of two by keeping every second voxel (no averaging,
smoothing or filtering), giving 400³ voxels of 16.9 µm. Monteiro et al. state a factor-two
downscaling but not how, or which region of interest was used.

Over all 50 scans the median ratio of openMinCut to the published value is 0.97, and 46 of 50
lie within a factor of two. For dense rounded grains (RG) all 24 scans agree within 15 %, for light
RG all 10 within 26 %. Very light decomposed snow (DF), whose cut is below 0.1 % of the
cross-section, scatters by up to a factor of 2.3. Discrepancies are likely due to differences in
the region of interest and the downscaling, which are not documented sufficiently to reproduce
them. Scans, provenance and how they were retrieved:
[data/snowct_dick/](data/snowct_dick/README.md); analysis scripts:
[scripts/snowct/](scripts/snowct/); commands, results and figure:
[docs/SNOWCT_VALIDATION.md](docs/SNOWCT_VALIDATION.md).

## What is where

| Path | What it is |
|---|---|
| `src/openmincut/api.py` | `min_cut()`, the function that runs the analysis, and its result objects |
| `src/openmincut/cli.py` | The `openmincut` command (`demo`, `analyse`, `validate`) |
| `src/openmincut/batch.py`, `parallel.py` | Many files at once: parallel processes within a memory budget, resumable runs |
| `src/openmincut/volumes.py` | Reading volume files: .npy, .npz, and MetaIO (.mhd) with the `metaio` extra |
| `src/openmincut/downsampling.py` | Optional reduction of the volume before the cut (`majority` or `decimate`) |
| `src/openmincut/labels.py` | The label file of `--labels`: the cut sides of every axis in one volume |
| `src/openmincut/plotting.py` | The figures |
| `src/openmincut/validation.py` | The 16 validation cases and the code that checks them |
| `src/openmincut/demo.py` | The three demo samples |
| `src/openmincut/synthetic.py` | Synthetic volumes: test cases with known answers, demo microstructures |
| `src/openmincut/solver.py` | The maximum-flow solver: the fast computational core |
| `src/openmincut/cut.py` | Turns the solver's flow into the minimum cut |
| `src/openmincut/bonds.py` | Splits the cut into bonds and measures them |
| `src/openmincut/certificate.py` | The independent check that the result is the true minimum |
| `src/openmincut/weights.py` | How areas are measured on the voxel grid |
| `src/openmincut/grid.py`, `_arcs.py` | Small internal helpers |
| `tests/` | Automatic checks, run with `uv run pytest` |
| `examples/` | Example scripts to copy from |
| `scripts/` | Developer tools: speed and memory benchmark, README figures, and the scripts for the snow CT comparison in `scripts/snowct/` ([README](scripts/README.md)) |
| `docs/` | Documentation, see below |
| `data/` | The snow CT scans of Schöttner et al. and Dick et al. with provenance, stored in git; see [data/README.md](data/README.md) |
| `results/` | Outputs of your runs (not stored in git) |

## Documentation

| Document | For | Content |
|---|---|---|
| [GUIDE.md](docs/GUIDE.md) | Everyone | Step by step: install, run, your data, what the numbers mean, downsampling, troubleshooting |
| [METHOD.md](docs/METHOD.md) | Readers who want the details | Exact definition of what is computed |
| [VERIFICATION.md](docs/VERIFICATION.md) | Reviewers | How correctness is ensured; the validation cases |
| [SNOWCT_VALIDATION.md](docs/SNOWCT_VALIDATION.md) | Reviewers | The snow CT comparisons: sources, commands, stored results |
| [LITERATURE.md](docs/LITERATURE.md) | Background | Related work, algorithms and design decisions |

## Contribute
openMinCut is shared under the [MIT licence](LICENSE). Contributions from colleagues—and their coding assistants—are welcome. Some directions worth exploring:
- Performance and scalability: alternative max-flow solvers, compact memory layouts, CPU parallelism within individual cuts, GPU support, and subvolume analysis, supported by runtime and memory benchmarks.
- Validation and scientific scope: additional reference cases, sensitivity to resolution and segmentation, the effects of non-unique minimum cuts on bond identification, and support for anisotropic voxels.
- Usability and interpretation: clearer documentation, practical examples, detailed performance reports, and interactive 3D visualization of structures, cuts, and individual bonds.

Open an issue to discuss an idea or submit a pull request with a proposed improvement.

## For developers

```powershell
uv run pytest            # automatic checks (about 2 min)
uv run pytest -m slow    # only the slow cross-checks, at full validation size
uv run ruff check        # code style
uv run ruff format       # format the code
```

Python 3.12 is pinned in `.python-version`; the package supports Python 3.11 and later. The
locked versions of all packages are in `uv.lock`. Runtime dependencies are numpy, scipy and numba;
matplotlib is only needed for figures. PyMaxflow (GPL) and networkx serve only as test oracles.
The snow CT scripts in `scripts/snowct/` read MetaIO files and need the `metaio` extra
(`uv sync --extra metaio`); the default `uv sync` includes it through the `dev` group.

## Licence and citation

The code is released under the [MIT licence](LICENSE). The snow CT scans in `data/` are not
covered by it: they are redistributed under the terms of their sources (both
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Attribution, licences and the changes
made to the data are in [data/NOTICE.md](data/NOTICE.md); see also [data/README.md](data/README.md).
To cite openMinCut, use [CITATION.cff](CITATION.cff) ("Cite this repository" on GitHub).
