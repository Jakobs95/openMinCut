# Verification

Verification covers the weighted graph solution, bond measurements, and comparisons with
published CT results. The graph and area definitions are in [Method](METHOD.md).

```sh
uv run pytest
uv run pytest -m slow
uv run openmincut validate
```

The default test suite excludes the tests marked `slow`.

## 1. Exact catalogue

The synthetic catalogue provides closed-form minimum-cut costs and bond areas.
Unless stated otherwise, the cut axis is 0. Separate objects have at least one void
voxel between them, so no 26-neighbour edge joins them.

For a rectangular prism of cross-section a × b,

> P(a,b) = 63ab + 72[a(b−1) + (a−1)b] + 112(a−1)(b−1).

| ID | Geometry | Expected cost C\* | Expected bonds (S_min) | What it tests |
|---|---|---|---|---|
| T1 | Empty volume | 0 | 0 | Trivial case, all axes |
| T2 | Full block n₀ × n₁ × n₂ | P(n₁, n₂); along axis 1: P(n₀, n₂); along axis 2: P(n₀, n₁) | 1 | Axis-aligned planes, lateral truncation |
| T3 | One a × b column along axis 0, not touching the lateral faces | P(a, b); 0 along axes 1 and 2 | 1; 0 | Percolation per direction |
| T4 | k columns a_i × b_i with gaps | Σ P(a_i, b_i) | k, with bond areas {P(a_i, b_i)} | Bond counting, bond-area distribution |
| T5 | Two full slabs joined by k prism necks (length ≥ 2, gaps) | Σ P(neck_i) | k | The cut goes through the necks |
| T6 | Slab – neck layer A – slab – neck layer B – slab, with C(A) < C(B); also in reverse order | C(A) | number of necks in A | Global minimum, not the first bottleneck |
| T7 | Two blocks touching at a single corner | 28 | 1 | Corner contact |
| T8 | Two blocks touching along an edge of length L | 36L + 56(L−1) | 1 | Edge contact |
| T9 | a × a column shifted by one voxel along axis 2 at one level | 63a(a−1) + 36(4a² − 6a + 2) + 112(a−1)² | 1 | Misaligned junction (cheaper than P(a, a)); a = 2 → 454, a = 3 → 1546 |
| T10 | k separate a_i × a_i columns, each with a narrower c_i × c_i neck (length ≥ 2) at a different height | Σ P(c_i, c_i) | k | Non-planar global cut |
| T11 | T4 plus floating solid blobs, solid attached to one face only (stalagmites and stalactites) and dead-end spurs at mid-height | As T4 | As T4 | Irrelevant solid is ignored |
| T12 | Any case flipped, with lateral axes permuted, translated or padded with void | Unchanged | Unchanged; flipping along the cut axis swaps the S_min and S_max counts | Invariances |
| T13 | Two identical neck layers in series | Cost of one layer | k for both S_min and S_max; S_min lies in the layer nearer the source face | Canonical cut |
| T14 | Layer A, nearer the source face: four 1 × 1 necks (4 · 63). Layer B: nine corner contacts (9 · 28) | 252 | 4 for S_min, 9 for S_max (flagged) | Bond-count ambiguity diagnostic |
| T15 | 3D checkerboard: solid where i + j + k is even (even sizes) | 36 (2 n₁n₂ − n₁ − n₂), similarly for the other axes | 1 | Voxels touching only along edges |
| T16 | Full solid layers orthogonal to axis 0, separated by void | 0; along axis 1: Σ P(t_i, n₂); along axis 2: Σ P(t_i, n₁) | 0; one per layer | Extreme anisotropy |
| T17 | Scaffold: square rods (a × a, period p ≥ a + 2) along all three axes, in a cube or a box | N_k · P(a, a) along axis k, with N_k rods along it | N_k | Network; in a box, a different rod count per axis |
| T18 | Any 2D footprint F extruded along axis 0, e.g. round grains | Σ_s W(s)·\|F ∩ (F − s)\| over the 9 offsets s = (1, dy, dx) | 8-connected components of F | Irregular bond shapes |
| T19 | Three one-voxel chains: axial, face-diagonal, body-diagonal | 63 + 36 + 28; axis 1: 36 + 28; axis 2: 28 | 3; 2; 1 | The three edge weights |
| T20 | Weak layer: two full slabs joined by a layer (≥ 2 slices) that holds only a footprint F | Σ_s W(s)·\|F ∩ (F − s)\|, as T18 | 8-connected components of F | Cut deep inside the sample |
| T21 | Hourglass: a column of centred squares that narrows to a waist of width w (≥ 2 slices) and widens again | P(w, w); 0 along axes 1 and 2 | 1 | Cut at the narrowest section, wherever it is |
| T22 | Slabs joined by layers whose footprints shrink upwards, each inside the one below | As T20, for the last (weakest) footprint | Its 8-connected components | Weakest layer far from the source face |

The generators are in [synthetic.py](../src/openmincut/synthetic.py). Tests compare the
predicted costs and both canonical cuts with independent solvers at sizes each oracle
can handle. Known lateral-axis results are checked as well.

## 2. Independent oracles

| ID | Oracle | Checks |
|---|---|---|
| O1 | Exhaustive enumeration, up to 22 non-face solid voxels | Every admissible cut, minimum cost, S_min and S_max |
| O2 | NetworkX maximum flow on an explicit graph | Cost, flow, and canonical cuts |
| O3 | PyMaxflow with integer capacities | Minimum cost on larger cases |
| O4 | Bond oracle: cut edges from raw coordinates, their end voxels joined over 26 neighbours | Bond count and sorted bond costs of S_min and S_max (24 volumes) and of 30 arbitrary random cuts |

The oracle graphs are built from voxel coordinates and class weights, independently of
the package's offset table and grid helpers; see [tests/oracles.py](../tests/oracles.py).
The oracles write out the weights (63, 36, 28) and the 13 offsets themselves; a test asserts
that they equal the package constants. PyMaxflow is a GPL-licensed test dependency.

NetworkX's `minimum_cut` source partition corresponds to S_max. The oracle computes S_min
with a separate residual search.

## 3. Property tests

Random binary and smoothed random volumes are checked for:

- A minimum cost no greater than the cost of any flat slice cut.
- Non-decreasing cost when solid is added.
- Invariance under translation, void padding, and lateral-axis permutations.
- Consistent axis flips, with source/sink cut roles exchanged.
- Positive bond costs that sum to the cut cost, and S_min ⊆ S_max.
- Agreement with the independent oracles.

## 4. Certificate and determinism

The certificate tests accept valid optimal solutions and reject flows that exceed
capacity, violate conservation, or cross into void, as well as invalid or suboptimal cuts.
One corruption per clause of the cut check (source face, sink face, void voxel), an
above-capacity circulation and a leak at the source face are applied, and the test asserts the
exact set of failing fields, so removing any one clause or check makes a test fail.

Repeated runs, axis-order changes, and parallel worker counts are checked for identical
costs, cut partitions, and bond results where applicable. Runtime measurements are excluded.
Batch tests also cover resuming completed axes and isolating failed inputs. Downsampling is
checked against a naive count per block (ties, trailing voxels, chunked reduction), and a run is
tested never to reuse or overwrite results of another downsampling setup. The solver's
growth clock, which on very large scans (about 10⁹ voxels) runs out and restarts, is forced to
restart early (`max_time`, for tests only); flow, both cuts and the certificate must stay
unchanged.

## 5. CT comparisons

Stored results cover all 75 directions of the 25 Schöttner et al. (2026) scans and all 150
directions of the 50 selected Dick et al. (2026) scans. Schöttner provides corresponding per-scan
reference values. The Dick/Monteiro comparison uses inferred row assignments and assumed
preprocessing, so it cannot establish agreement on identical input images.

Sources, stored-result completeness, and reproduction commands are in
[CT validation](SNOWCT_VALIDATION.md).

## 6. Closed-form arguments

A feasible flow of value F and a cut of cost F establish a minimum by weak duality.
The catalogue uses the following constructions:

- **Extruded footprints:** saturating the edges between consecutive slices conserves flow,
  since each interior voxel has matching weighted neighbours above and below.
  Every flat cut therefore attains the same value. A rectangular footprint gives P(a,b);
  the checkerboard retains only edge-class connections.
- **Independent necks and rods:** separated prisms carry independent straight flows.
  Their summed capacities equal a cut through the prisms.
- **Paths and contacts:** a voxel chain is limited by its cheapest edge. Contact-only
  junctions between blocks are limited by the connecting edges.
- **Disconnected directions:** no component touches both faces, giving zero flow and cost.
- **Contained footprints:** a footprint extruded through the whole sample supplies a lower
  bound. Two consecutive slices containing exactly that footprint supply an equal-cost cut.
  This covers weak layers, hourglasses, and graded structures.
- **Series and tied junctions:** candidate bottlenecks give the catalogue costs; independent
  enumeration and graph solvers cross-check the formulas, including the shifted-column case.

Bond expectations follow from the connected components incident to each canonical cut.

## 7. Validation set

`openmincut validate` generates 16 cases with 38 known case/axis results:

| Cases | Geometry |
|---|---|
| V01–V03 | Empty volume, solid block, checkerboard |
| V04–V07 | Layers, columns, rod scaffold, extruded grains |
| V08–V12 | Necks, series bottlenecks, directional chains, tied cuts, shifted column |
| V13–V16 | Weak layer, hourglass, graded layers, staircase |

Most default volumes have shape 64 × 48 × 40. The set includes non-planar cuts,
cuts inside the volume, and a tied-cost case whose two canonical cuts have different bond counts.

```sh
uv run openmincut validate --size 32
uv run openmincut validate --generate-only
```

Outputs in `results/validation/` are the volumes, a manifest of expected values and
derivations, a report, and figures. `--raw` also exports raw uint8 volumes.
`--size` must be even and at least 16; some geometries have fixed dimensions.

The runner compares integer cost, both bond-cost lists, cross-section, and certificate
status, plus cut fraction and the areas in px² and mm² with a relative tolerance of 10⁻⁹.
A mismatch produces a nonzero exit status. The expected values are computed from literal
reference constants (weights 63, 36, 28, the closed form of κ, a 50 µm voxel) that do not
come from the package, and the runner also checks that the package's weights and κ equal them
(one extra line in the output and the report). A changed weight, κ or mm² factor therefore
fails `validate`; this was checked on copies of the code. A case that fails to run keeps a tile,
marked FAIL, in the overview figure.

[tests/test_validation.py](../tests/test_validation.py) pins the default-size expectations and
solves every default-size case and axis except V02 axes 1 and 2 in the default suite, checking
cost, bonds and certificate. It compares all known axes with NetworkX at size 16, and checks
the default-size costs with PyMaxflow in the slow suite. It also checks that the intended
interior cuts lie inside the sample.
