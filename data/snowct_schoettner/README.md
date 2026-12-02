# Schöttner CT dataset

25 segmented weak-layer scans from Schöttner et al. (2026), *Acta Materialia* 302, 121657,
with reference values computed using the implementation of Hagenmuller et al. (2014). They are
the 26 smallest scans of the record without e0000541, whose ice does not connect two opposite
faces (cut area zero along y).

**Source and licence:** [EnviDat, doi:10.16904/envidat.648](https://doi.org/10.16904/envidat.648),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Schöttner, J., Zeller-Plumhoff, B., Hagenmuller, P., Weißgraeber, P., Rosendahl, P., Löwe, H.,
Schweizer, J., and van Herwijnen, A. (2025): *The influence of snow microstructure on the
compressive mechanical properties of weak snowpack layers*. The scans are the published
MetaIO files; `reference_mincut.csv` is condensed from `Dataset_v1.csv` in the same record.

| Files | Contents |
|---|---|
| `<scan>.mhd`, `<scan>.zraw` | Header and compressed binary voxels: 0 = air, 1 = ice |
| `reference_mincut.csv` | Published geometry and per-axis bond counts and mean bond areas |
| `openmincut_results.csv` | Stored openMinCut results for all 75 scan/axis pairs |

Dimensions range from 336³ to 996 × 996 × 336 voxels. Header spacing is 0.0291 mm for all
scans; the header of e0000749 rounds the z spacing to 0.029099. The five `_J` scans are flatter
crops of the measurement with the same number.

In the reference table, `mincut_i_bond_area_m2` is the **mean** area of one bond.
Total cut area is that value multiplied by `mincut_i_bond_number`; zero bonds give zero area.
Index i follows the `(z, y, x)` NumPy order returned by SimpleITK.

See [CT validation](../../docs/SNOWCT_VALIDATION.md) for commands and comparison status.
