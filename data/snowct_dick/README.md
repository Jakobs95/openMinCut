# Dick / Monteiro CT dataset

50 scans derived from [Dick et al., PANGAEA 992556](https://doi.org/10.1594/PANGAEA.992556),
compared with inferred rows of the minimum-cut table of
[Monteiro et al. (2026)](https://doi.org/10.5194/tc-20-4515-2026).

The reference table does not identify its processed images, crops, or downsampling procedure.
The row assignments and preprocessing below are assumptions: none of 156 tested
downsampling variants reproduced any ice fraction (`phi`) of the table exactly. This dataset
supports a plausibility comparison, not validation on identical inputs.

| Files | Contents |
|---|---|
| `<scan>.mhd`, `<scan>.zraw` | 400³ uint8 voxels: 0 = air, 1 = ice; spacing 0.01691032 mm |
| `manifest.json` | Source URLs, scan names, times, crops, hashes, and inferred row assignments |
| `reference_mincut.csv` | Monteiro's unchanged published table |
| `openmincut_results.csv` | Stored openMinCut results for all 150 scan/axis pairs |

## Sources and licence

The scans are cropped and downsampled derivatives of Dick, O., Calonne, N., Laurent, B.,
and Hagenmuller, P. (2026), *Monitoring dry snow metamorphism using 4D tomography across
20 experimental conditions*, *Earth System Science Data* 18, 2875.

`reference_mincut.csv` is `Tomograph_images_characteristics_Monteiro.csv` from
[commit 6534a85](https://github.com/meteodmonteir/Article_Wf_param_2026/blob/6534a85095712df01594e4a726b7d0a8e77e9599/Analysis/Tomograph_images_characteristics_Monteiro.csv).
It is identical in the associated Zenodo releases
[v1](https://zenodo.org/records/18505942) and [v2](https://zenodo.org/records/21904421).

Both source datasets are redistributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); attribution is required.
The reference table's licence comes from its Zenodo releases.

## Preprocessing and row assignments

Each source scan has 900 × 1300 × 1300 voxels at 8.455 µm. The exported region is
`z[50:850], y[250:1050], x[250:1050]`, downsampled with `crop[::2, ::2, ::2]`.
No averaging, smoothing, or filtering is applied.

Rows were assigned using initial density, specific surface area, and grain-type evolution.
Within a series, the k-th selected scan was assigned to the k-th row.
Time indices are 0, 6, 12, 18, 24, 30, 36, and the final scan where available.
Assignments are recorded as `positional_row_guess` in the manifest.

| Series | Monteiro rows | Scans |
|---|---|---|
| DF_light_iso_3 | 126–133 | 8 |
| DF_light_iso_8 | 134–141 | 8 |
| RG_dense_grad_100_3 | 148–155 | 8 |
| RG_dense_grad_10_3 | 156–163 | 8 |
| RG_dense_grad_40_3 | 164–171 | 8 |
| RG_light_grad_100_3 | 204–211 | 8 |
| RG_light_grad_100_8 | 212 | 1 |
| RG_light_grad_100_17 | 196 | 1 |

The table contains 271 rows. `mincut_min` is the minimum cut fraction over the three axes.
Its `snowTypePrimary ` column has a trailing space.

Export checks covered binary values, full grid coverage, MetaIO read-back, and file and
voxel hashes. See [CT validation](../../docs/SNOWCT_VALIDATION.md) for commands and stored results.
