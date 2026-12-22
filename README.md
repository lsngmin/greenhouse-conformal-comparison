# greenhouse-conformal-comparison

Code accompanying **Conformal Prediction under Greenhouse Operational Changes: A Comparative Study of Interval Calibration**, by **SeungMin Lee and YiNa Jeong**.

This release follows the authors' final submission source (`rescp_latex_submission.zip`). The study compares **SWCP, ACI, time-decay CP, DtACI, ResCP, and SPCI** on fixed **LightGBM and GRU** point forecasts of next-hour maximum temperature and relative humidity. Residuals become available 60 minutes after issuance. Evaluation uses Korean and Dutch measured data and 72 paired control-change scenarios: 36 default-direction and 36 opposite-direction cases. Opposite-direction comparisons also include ACI-asym.

The main comparisons use the first 7 days and subsequent 21 days. The final manuscript also includes buffer-size sensitivity, cumulative early-window analysis, and predictor-stratified results in its appendices. It does not use recovery time as an outcome.

## Current release

This repository contains the final comparative study. It starts with a new history, separate from the earlier ResCP-focused repository.

| Location | Final-study contents |
|---|---|
| `experiments/base/` | Delayed calibration engine, forecasting/calibration worker, calendar adapter, paired simulation generator, bootstrap routines, and existing correctness checks |
| `experiments/phase2_mod3/` | SPCI on measured data and default-direction scenarios |
| `experiments/phase2_mod6/` | Symmetric/asymmetric variants and their parameter selection |
| `experiments/phase2_mod11/` | Buffer-size and target-coverage sensitivity source |
| `experiments/phase3_mod12/` | Opposite-direction simulation and evaluation |
| `experiments/extra/` | SPCI opposite-direction/bootstrap completion and ACI-asym buffer/early-window analyses |
| `experiments/forecasting/` | Original predictor-loading and training dependencies; the final paper uses `lgbm` and `gru` only |
| `experiments/figures/` | Reference plotting source; exact submitted figures are `figures/lee1.pdf` through `lee6.pdf` in the data package |
| `experiments/verify_release.py` | Checks packaged manuscript dependencies, reported table index, and published result aggregates |

The adaptation changes filesystem locations rather than calibration equations. Historical scripts may contain exploratory methods not reported in the final manuscript. Their presence does not expand the paper's evaluated method list.

## Data and archive identifiers

- [Code archive](https://doi.org/10.5281/zenodo.23754280)
- [Data and results archive](https://doi.org/10.5281/zenodo.23754795)

These are version-independent DOI links. The final-submission data package is named `greenhouse_conformal_data_v2.zip`; confirm that this file is listed in the archive before using it with this release. An older archive describes the earlier study and does not contain all of these experiments.

Extract the final data package beside the repository, then set:

```bash
export RESCP_DATA_ROOT=/absolute/path/to/data_archive
```

The data root contains `base/`, `additional/`, `spci_complete/`, `extra/`, `cp/`, `tables_data/`, `reported_tables/`, and `figures/`. The reported LaTeX tables are verbatim extracts of the submitted manuscript, not independently recomputed results. Source CSVs and code are supplied separately for checking them.

## Environment and execution

The existing `environment_rescp.yml` and `environment_glgym.yml` describe the original forecasting/calibration and simulation environments. Initialize the pinned dependencies:

```bash
git submodule update --init third_party/reservoir-conformal-prediction third_party/GreenLight-Gym
```

The final sources use paths relative to the repository and `RESCP_DATA_ROOT`. Read [`experiments/README.md`](experiments/README.md) before running a stage. The archive includes saved forecasts so that calibration can be reproduced without retraining predictors or regenerating trajectories. Full training and all simulation runs were not repeated as part of this release packaging.

## Source datasets

- Korean paprika greenhouse: Mendeley Data, [10.17632/mwg293k2r9.2](https://doi.org/10.17632/mwg293k2r9.2), measured columns; external temperature, relative humidity, and wind speed are aligned to KMA ASOS station 211.
- Dutch cucumber greenhouse: Autonomous Greenhouse Challenge Reference compartment, [10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a).
- Simulation: GreenLight-Gym, Amsterdam 2010 for training/selection and 2011–2012 for evaluation.

## License

Code: AGPL-3.0-or-later, following the existing repository license. Third-party software and datasets retain their own licenses. The accompanying manuscript is identified for citation; no publication or acceptance status is asserted here.
