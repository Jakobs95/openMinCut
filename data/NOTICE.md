# Notice: sources, licences and changes

The code of openMinCut is under the [MIT licence](../LICENSE). The data in this folder is not:
it is redistributed under the licences of its sources, listed here with the changes made. All
sources are licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
([legal code](https://creativecommons.org/licenses/by/4.0/legalcode)). The licensors do not
endorse openMinCut or this redistribution. The stored `openmincut_results.csv` files are results
of openMinCut, not source data.

## Schöttner et al.: `snowct_schoettner/`

**Source.** Schöttner, J., Zeller-Plumhoff, B., Hagenmuller, P., Weißgraeber, P., Rosendahl, P.,
Löwe, H., Schweizer, J., van Herwijnen, A. (2025): *The influence of snow microstructure on the
compressive mechanical properties of weak snowpack layers*. EnviDat.
[doi:10.16904/envidat.648](https://doi.org/10.16904/envidat.648).
Related article: Schöttner, J. et al. (2026), *Acta Materialia* 302, 121657,
[doi:10.1016/j.actamat.2025.121657](https://doi.org/10.1016/j.actamat.2025.121657).

**Licence.** CC BY 4.0, as stated in [snowct_schoettner/README.md](snowct_schoettner/README.md).

**Changes made.**

- Only 25 scans of the record are included: the 26 smallest by voxel count without e0000541,
  whose ice does not connect two opposite faces. The number of scans in the full record was not
  checked here.
- The `.mhd` and `.zraw` files are the published MetaIO files, according to the dataset README.
  The `.zraw` payloads were not checked against the source for this notice.
- `reference_mincut.csv` is condensed from `Dataset_v1.csv` of the same record: it holds the
  columns named in its header, for the 25 included scans. Which columns of the original were
  dropped or renamed was not checked here.

## Dick et al. and Monteiro et al.: `snowct_dick/`

**Sources.**

- Scans: Dick, O., Calonne, N., Laurent, B., Hagenmuller, P. (2026), *Monitoring dry snow
  metamorphism using 4D tomography across 20 experimental conditions*, *Earth System Science
  Data* 18, 2875. Data: PANGAEA, [doi:10.1594/PANGAEA.992556](https://doi.org/10.1594/PANGAEA.992556),
  segmented Zarr archives `<series>_seg.zarr.zip`. The title and year of the PANGAEA record itself
  were not checked here.
- Reference table: Monteiro, D., Viallon-Galinier, L., Fourteau, K., Dick, O., Hagenmuller, P.
  (2026), *Parameterization of the snow fracture energy to model the onset of crack propagation in
  snowpack models*, *The Cryosphere* 20(8), 4515–4536,
  [doi:10.5194/tc-20-4515-2026](https://doi.org/10.5194/tc-20-4515-2026). The table is
  `Tomograph_images_characteristics_Monteiro.csv` from
  [commit 6534a85](https://github.com/meteodmonteir/Article_Wf_param_2026/blob/6534a85095712df01594e4a726b7d0a8e77e9599/Analysis/Tomograph_images_characteristics_Monteiro.csv)
  of the repository `meteodmonteir/Article_Wf_param_2026`, identical in the Zenodo releases
  [v1](https://zenodo.org/records/18505942) and [v2](https://zenodo.org/records/21904421).

**Licence.** CC BY 4.0 for both, as stated in [snowct_dick/README.md](snowct_dick/README.md).
The licence of the reference table comes from its Zenodo releases.

**Changes made to the scans** (details and hashes in `snowct_dick/manifest.json`).

- Subset: 50 scans of 8 series, taken at time indices 0, 6, 12, 18, 24, 30, 36 and the final scan
  where available.
- Crop: the central 800³ voxels of each 900 × 1300 × 1300 scan, `z[50:850], y[250:1050],
  x[250:1050]`.
- Downsampling: factor 2 by keeping every second voxel (`crop[::2, ::2, ::2]`), without
  averaging, smoothing or filtering. The result has 400³ voxels of 0.01691032 mm.
- Conversion from Zarr to MetaIO (`.mhd` header and compressed `.zraw` payload, uint8, 0 = air,
  1 = ice). The header offset is relative to the grid of the source archive.

The crop and the downsampling are our assumptions; Monteiro et al. state a factor-two downscaling
but not how it was done or which region was used.

**Changes made to the table.** None to `reference_mincut.csv`, according to the dataset README.
The assignment of the 50 scans to rows of the table (`positional_row_guess` in the manifest) is
our inference from initial density, specific surface area and grain-type evolution. It is not
published by the sources and not confirmed.
