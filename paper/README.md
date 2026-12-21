# Scripts of the paper

These scripts produced the numbers, tables and figures of the manuscript. They are kept as they were run, so
they are terse and tied to the three cohorts; for your own data use the `abode` package (see the top-level
README). The only changes are path replacements: `work/` stands for a local scratch folder that holds
simulated data, model inputs and fits (it is never published), `data/` for the cell tables, and the R scripts
read their library from `R_LIBS_USER`.

Folder layout expected by the scripts (paths are relative to this folder):

```
paper/
  data/               cell tables: CRC_data_cleaned_corrected.csv, IPMN1_PDAC2_data_cleaned.csv,
                      HCC_CD4_CD8_reindexed.csv (columns pathology, patient, img, X, Y, type)
  revision_outputs/   pair tables and results (written by the scripts)
  analysis/           the scripts below
  diversity_decomp/   per-image pair tables and the earlier quadrat analysis
```

The pancreatic data are not public and are not included. The colorectal cancer data are from Schürch et al.
(2020, *Cell*) and the hepatocellular carcinoma data from Qiu et al. (2024, *Nature Cancer*).

## Order of the steps

| step | script | what it does |
|---|---|---|
| 1 | `analysis/run_revised_analyses.py` | per-image pair tables (`*_primary_pair_table.csv`): eligibility, cell counts |
| 1 | `analysis/hcc/hcc_prepare.py`, `hcc_support.py` | HCC cell table in the same format, patients re-indexed |
| 2 | `analysis/label_field/cohort_design_study.py`, `confirm_design_study.py`, `competitors.py`, `run_r_competitors.R` | design study on relabelled real tissue; the plug-in estimators, spicyR and SpaceANOVA comparisons |
| 3 | `analysis/bayes_mediation/simulate.py h`, `simulate.py sbc ...`, `simulate.py plas ...` | likelihood tables of simulated data: simulation-based calibration and the seven plasmode scenarios (regional separation) |
| 3 | `analysis/bayes_mediation/asymmetry_designs.py`, `asymmetry_labels.py` | the same for the signed asymmetry |
| 4 | `analysis/bayes_mediation/fit_simulated_v2.R`, `fit_asymmetry_sim.R` | ABODE fits of every simulated data set (R, brms, CmdStan) |
| 5 | `analysis/bayes_mediation/score_sbc.R`, `score_plas_field.R`, `score_asymmetry.R` | calibration and false-positive results; the real-data fits are locked until these exist |
| 6 | `analysis/bayes_mediation/real_inputs.py asym`, `asym_hcc`, `field <workers>` | inputs of the real-data fits |
| 7 | `analysis/bayes_mediation/fit_real_field.R`, `fit_real_field_hcc.R`, `fit_real_asymmetry.R`, `fit_real_asymmetry_hcc.R` | real-data fits |
| 8 | `analysis/bayes_mediation/checks_field.R`, `checks_panc_field.R`, `checks_field.py`, `checks_panc.py`, `survival_field_panc.py` | predictive checks, square-size sensitivity, abundance overlap, tipping point, survival |
| 9 | `analysis/bayes_mediation/make_tab_*.py`, `analysis/sdsi/*.py` | supplementary tables and the figures |

`analysis/bayes_mediation/FORMULATION.md` and `ASYMMETRY_EXTENSION.md` are the analysis plans, fixed before the
real-data results were seen, with dated notes for every later change. `model/test_equivalence.R` and
`model/test_tables.py` check the brms program and the likelihood tables against independent implementations.

The shared model code is `analysis/bayes_mediation/model/labelfield_brms.R` and `asymmetry_brms.R`, the same
files as `src/abode/R/` of the package.
