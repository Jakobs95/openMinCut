# Method

## 1. Discrete problem

The input is a binary volume of shape (n₀, n₁, n₂), with solid voxels as graph nodes.
Voxels are cubic; sample dimensions may differ. A cut axis a must have n_a ≥ 2.

Solid voxels are joined to their 26 neighbours: 3 face, 6 edge, and 4 corner directions
when each undirected edge is counted once. Edge capacities depend on neighbour class (§2).
No edges cross the sample boundary; boundaries are not periodic.

The source face F⁻ contains solid voxels at index 0 along a; the sink face F⁺ is at index
n_a − 1. A cut S contains F⁻ and excludes F⁺. Its cost C(S) is the sum of capacities
of edges crossing from S to its complement. The minimum cost C* is zero exactly when
no solid path connects the two faces.

## 2. Edge weights and area

Cauchy–Crofton weights approximate surface area by weighted graph-edge intersections.
For neighbour offset e,

> w(e) = ΔΦ(e) / (π |e|) px²,

where ΔΦ is the spherical Voronoi-cell solid angle of the direction e/|e| among the
26 neighbour directions. Sources are listed in [References](LITERATURE.md).

| Class | Undirected directions | Length | ΔΦ (sr) | w (px²) | Integer capacity W |
|---|---|---|---|---|---|
| Face | 3 | 1 | 0.575262 | 0.183112 | 63 |
| Edge | 6 | √2 | 0.464712 | 0.104597 | 36 |
| Corner | 4 | √3 | 0.442281 | 0.081281 | 28 |

openMinCut uses integer capacities (63, 36, 28), whose ratios differ from the real-valued
weights by at most 0.13%. Cut cost is converted to area with

> S = κ C*, where κ = 2 / (3·63 + 6·36·√2 + 4·28·√3) ≈ 2.905035 × 10⁻³.

S is in voxel-face units (px²). With voxel edge length δ, physical area is Sδ².
The normalisation makes the area estimate exact when averaged over all planar orientations.
`openmincut validate` compares the package's weights and κ with these literal values, which it
keeps separate from `weights.py`; its expected costs and areas are computed from them.

For a large plane with unit normal n, estimated area / geometric area is

> N(n) = κ Σ_e W(e) |n·e| ∈ [0.926706, 1.022783].

Axis-aligned planes attain the lower bound. Finite cross-sections have an additional rim
effect because edges exist only between solid voxels. A flat cut through an a × b prism costs

> P(a,b) = 63ab + 72[a(b−1) + (a−1)b] + 112(a−1)(b−1).

For square prisms 1, 2, 8, and 64 voxels wide, estimated area / voxel-face count is about
0.18, 0.47, 0.80, and 0.91. Small-bond areas are therefore resolution-dependent.

## 3. Canonical minimum cut

When several cuts attain C*, openMinCut reports the source-closest cut:

- **S_min:** solid voxels reachable from F⁻ in the residual graph of a maximum flow.
- **S_max:** solid voxels from which F⁺ cannot be reached in that graph; the sink-closest cut.

These sets are independent of the particular maximum flow (Picard & Queyranne, 1980).
S_min is the primary result; S_max provides a bond-count diagnostic.
The source is always slice 0 along the selected array axis.

Hagenmuller et al. (2014) do not specify which of several equal-area minimum cuts is reported.
Cut area and minimum cut density do not depend on that choice and are directly comparable with
earlier results; bond count and mean bond area are comparable only up to it.

## 4. Bonds

Take all solid voxels incident to a cut edge, on both sides of the cut. Their 26-connected
components define the bonds. Every cut edge belongs to one component.

A bond's area is κ times the summed capacities of its cut edges. Bond areas sum to S.
Bonds are ranked by decreasing area, with raster order breaking equal-area ties.

Bonds below 1 px² are labelled small. Examples include isolated face, edge, and corner
contacts (0.18, 0.10, and 0.08 px²), and a 1 × 3 prism neck (0.97 px²).
They remain included in the total area and bond count.

The primary bond results describe S_min. The bond count of S_max is also reported;
a difference shows that equally optimal cuts can have different bond counts.

## 5. Derived quantities

For a cut along axis a, the cross-section A⊥ is the product of the other two array dimensions.

| Quantity | Definition |
|---|---|
| Cut fraction | S / A⊥ |
| Bond fractions | Each bond area / A⊥ |
| Solid fraction | Number of solid voxels / total voxel count |
| Bond-area statistics | Count, total, mean, median, 5/25/75/95% quantiles, minimum, maximum |
| Bond density, with δ | Number of bonds / physical cross-sectional area |
| Minimum-cut density, with solid density ρ_s | ρ_s S / A⊥, in kg/m³ |

Physical areas are reported in mm² when a voxel size is supplied. Minimum-cut density
follows Hagenmuller et al. (2014). Since S carries the bias of §2, a fully solid sample has a cut
fraction of about 0.93 (319κ for a large cross-section), and a small sample less.

## 6. Optimality certificate

An independent NumPy verifier checks the flow f and each reported cut against the input volume:

1. Edge capacities: |f(e)| ≤ W(e), with zero flow wherever either endpoint is void.
2. Flow conservation at every solid voxel outside the terminal faces.
3. Equal source outflow and sink inflow.
4. Source voxels inside the cut and sink voxels outside it.
5. Cut cost equal to the flow value.

A feasible flow and a cut of equal value establish optimality by maximum-flow/minimum-cut
duality. This certifies the discrete solution, including both S_min and S_max. Each run also
checks that the bond costs of both cuts add up to the minimum cost.

## 7. Conventions

Axes are array indices; no axis is assigned a physical orientation. Non-percolating
directions and empty volumes return zero area and zero bonds. A selected axis shorter
than two voxels is invalid; by default such an axis is skipped. Costs remain integers until conversion to areas and fractions.

Optional downsampling is preprocessing, not part of the method. It reduces the binary volume by a
whole factor (by majority vote per block, or by keeping one voxel per block) and multiplies the
voxel size by that factor. Everything above then applies to the reduced volume, so its areas and
bonds are those of a coarser image, not of the original. See the
[user guide](GUIDE.md#7-optional-downsampling) for the methods and their effect.
