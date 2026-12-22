# Final-submission experiment sources

**English** | [한국어](README.ko.md) · [Repository overview](../README.md)

Set `RESCP_DATA_ROOT` to the unpacked `data_archive` directory. Use the forecasting/calibration environment for all commands below except simulation, which requires the GreenLight-Gym environment.

## Verify the package

```bash
python experiments/verify_scope.py
python experiments/verify_release.py
python experiments/base/test_engine.py
python experiments/base/test_production.py
```

The existing engine tests check delayed availability, invariance to unobserved outcomes, buffer eviction, and resumed-state consistency. They write diagnostics under the chosen data root.

## Reproduce selected stages

```bash
python experiments/phase2_mod3/mod3_spci_experiment.py
python experiments/phase2_mod6/mod6_sym_asym_experiment.py
python experiments/phase3_mod12/mod12_opposite_eval.py
python experiments/extra/run_spci_complete.py
python experiments/phase2_mod11/mod11_sensitivity_experiment.py
python experiments/extra/check_aci_asym_sensitivity.py
```

These commands can be computationally expensive and write outputs under the selected data root. Make a working copy of the archive if the frozen output files should remain unchanged. The measured-data dispatcher is restricted to `lgbm` and `gru` for the final study.

For the base five methods, `base/worker.py` accepts `tune`, `forecast`, and `evaluate` jobs with JSON arguments. SPCI is evaluated by its separate scripts. Each default-direction condition is recorded in `base/conditions.json`; opposite conditions are in `additional/phase3_mod12/conditions_opp.json`. `base/simulate.py` creates baseline trajectories before change branches. The archive retains the saved trajectories and forecasts used in the study.

## Figure provenance

The six PDFs in the data archive are copied byte-for-byte from the final submission ZIP. The plotting source includes all four Figure 5 methods, including ACI-asym. It recreates the scientific content; PDF layout and font rendering may differ from the submitted PDFs. Figures 1–3 are conceptual diagrams.

## Result provenance

`reported_tables/index.json` identifies the 18 submitted tables by their LaTeX labels. `tables_data/` contains earlier verified aggregates and SPCI additions. The paper-specific summaries and per-run results are retained in `base/analysis/`, `additional/`, `extra/`, and `spci_complete/`. A manifest accompanies the data package. Some supplementary ACI-asym sensitivity outputs were saved as aggregate CSVs rather than per-run records; their generating source is included.

`paper_scope.json` maps the retained experiments to the manuscript tables. The release excludes weight-ablation runs, recovery-time analyses, target-coverage sweeps, reservoir-seed sweeps, and predictors other than LightGBM and GRU. Buffer comparisons retain SWCP, ACI-asym and ResCP; early-window comparisons retain SWCP, ACI, ACI-asym and ResCP, as reported in the appendix. Full predictor retraining and all simulation runs were not repeated as part of release packaging.
