# CT reference data

| Dataset | Contents |
|---|---|
| [Schöttner et al.](snowct_schoettner/README.md) | 50 weak-layer scans and corresponding reference values |
| [Dick et al. / Monteiro et al.](snowct_dick/README.md) | 50 derived scans, provenance, and inferred reference assignments |

Each dataset contains `.mhd` headers with `.zraw` payloads, published values in
`reference_mincut.csv`, and stored results in `openmincut_results.csv`.
Keep each header and payload together.

See [CT validation](../docs/SNOWCT_VALIDATION.md) for comparison limits and reproduction
commands. Source citations, licences (CC BY 4.0) and the changes made to the data are in
[NOTICE.md](NOTICE.md); more details are in the dataset READMEs.
Generated analyses and synthetic validation volumes are saved under ignored `results/`.
