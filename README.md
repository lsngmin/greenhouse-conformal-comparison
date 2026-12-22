# Greenhouse Conformal Comparison

**English** | [한국어](README.ko.md)

Companion code for **Conformal Prediction under Greenhouse Operational Changes: A Comparative Study of Interval Calibration**.

**SeungMin Lee · YiNa Jeong**

[Code archive](https://doi.org/10.5281/zenodo.23754280) · [Data archive](https://doi.org/10.5281/zenodo.23754795) · [Experiment guide](experiments/README.md) · [License](LICENSE)

## Overview

Heating and ventilation changes can shift the errors of greenhouse forecasting models. Prediction intervals must adapt to these changes, but new errors are only available once the forecast horizon has elapsed.

This study compares six conformal prediction methods on fixed LightGBM and GRU forecasts of **next-hour maximum temperature and relative humidity**. It examines how well each method covers the observed values and how wide its intervals become immediately after a control change and during the following weeks. Additional comparisons examine how method rankings change when symmetric and asymmetric interval constructions are used.

## Study design

| Component | Setting |
|---|---|
| Predictors | LightGBM and GRU, fixed during evaluation |
| Calibration methods | SWCP, ACI, time-decay CP, DtACI, ResCP, SPCI |
| Inputs | Nine variables over six observations at 10-minute intervals |
| Targets | Maximum temperature and maximum relative humidity over the next hour |
| Error availability | 60 minutes after forecast issuance |
| Measured data | Korean paprika greenhouse and Dutch cucumber greenhouse |
| Simulation | GreenLight-Gym; 2010 for training and selection, 2011–2012 for evaluation |
| Control changes | 72 scenarios: 36 default-direction and 36 opposite-direction changes, paired with maintained settings |
| Main evaluation periods | First 7 days and subsequent 21 days after a change |
| Main metrics | Empirical coverage, interval width, and interval score |

The interval-shape comparisons include SWCP-sym, ResCP-sym, time-decay CP-asym, and ACI-asym. Opposite-direction comparisons also include ACI-asym. Supplementary results cover buffer size, cumulative early evaluation windows, and separate results for each predictor. The exact release scope is recorded in [paper_scope.json](experiments/paper_scope.json); preprocessing inputs and training artifacts needed for these experiments are included.

## Getting started

### 1. Clone the repository

```bash
git clone --recurse-submodules https://github.com/lsngmin/greenhouse-conformal-comparison.git
cd greenhouse-conformal-comparison
```

The submodules pin the versions of ResCP and GreenLight-Gym used by the experiment sources.

### 2. Set up the environment

The environment files record the Linux Conda environments used for the experiments, with the unused xLSTM package removed. Forecasting and calibration use `rescp`; trajectory generation uses `glgym`.

```bash
conda env create -f environment_rescp.yml
conda activate rescp
```

For simulation runs:

```bash
conda env create -f environment_glgym.yml
conda activate glgym
```

### 3. Prepare the data

Use `greenhouse_conformal_data_v2.zip` from the [data archive](https://doi.org/10.5281/zenodo.23754795). This DOI covers all archive versions; if the named ZIP is not listed, the matching data release has not yet been published there.

Extract the ZIP and set the path to its `data_archive` directory:

```bash
export RESCP_DATA_ROOT=/absolute/path/to/data_archive
```

The package contains processed inputs, saved point forecasts, prediction intervals, simulation trajectories, result CSVs, and manuscript figures. Saved forecasts allow calibration experiments to run without retraining the predictors.

### 4. Check the packaged results

```bash
conda activate rescp
python experiments/verify_scope.py
python experiments/verify_release.py
```

The verification script checks **904 numerical entries in Tables 7–10 and 16–18** against the archived CSVs and checks the six figure files against their recorded hashes. It does not independently recompute every table in the manuscript.

See the [experiment guide](experiments/README.md) for calibration runs, simulation entry points, and correctness checks. Experiment scripts write results under `RESCP_DATA_ROOT`; use a working copy of the data to preserve the downloaded outputs.

## Repository structure

| Path | Contents |
|---|---|
| `preprocess/` | Measured-data preprocessing and target construction |
| `experiments/forecasting/` | Predictor training and loading |
| `experiments/base/` | Delayed calibration, paired simulation, evaluation, and correctness checks |
| `experiments/phase2_mod3/` | SPCI for measured data and default-direction changes |
| `experiments/phase2_mod6/` | Symmetric and asymmetric interval comparisons |
| `experiments/phase2_mod11/` | Sensitivity-analysis source |
| `experiments/phase3_mod12/` | Opposite-direction simulation and evaluation |
| `experiments/extra/` | Additional SPCI and ACI-asym analyses |
| `experiments/figures/` | Reference plotting source |
| `experiments/simulation/`, `simulation/configs/` | Simulation helpers and settings |
| `third_party/` | Pinned external dependencies |

Exact manuscript figures are included in the data package as `figures/lee1.pdf` through `lee6.pdf`. Details on figure generation and the scope of the archived outputs are in the [experiment guide](experiments/README.md).

## Source data

- **Korea:** paprika greenhouse measurements from [Mendeley Data](https://doi.org/10.17632/mwg293k2r9.2). External temperature, relative humidity, and wind speed are aligned with KMA ASOS station 211.
- **Netherlands:** cucumber greenhouse measurements from the Reference compartment of the [Autonomous Greenhouse Challenge](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a).
- **Simulation:** [GreenLight-Gym](https://github.com/BartvLaatum/GreenLight-Gym2), using Amsterdam weather data.

## Citation

If you use this repository, please cite the accompanying study and the specific code and data archive versions used. Author and software citation metadata are provided in [CITATION.cff](CITATION.cff). Please also acknowledge the original datasets and methods relevant to your work.

## License

Project code is distributed under **AGPL-3.0-or-later**. See [LICENSE](LICENSE). ResCP retains its MIT license, and GreenLight-Gym retains its AGPL-3.0-or-later license. Third-party software and datasets remain subject to their respective licenses.
