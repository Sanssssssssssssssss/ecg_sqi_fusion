# v116 Native-Budgeted Support-Aware Repair

This line treats clean-only as a negative control and optimizes the minimum BUT train-only native/residual support needed to preserve class-conditional distributions.

BUT test rows are excluded from donor pools, feature targets, selector objectives, thresholds, and model selection.

Native floor calibration: see `native_split_floor.csv`.

Native budget Pareto table: see `native_budget_pareto.csv`.

Candidate pools: BUT train native anchors, PTB+BUT residual transfer, and PTB clean-style generator.

Pareto snapshot:

```text
                                protocol native_quota_requested actual_native_fraction floor_pass                                   pca_density_overlap                                      rbf_mmd                                  
                                                                                       all_labels class_bad class_good class_medium          all_labels class_bad class_good class_medium all_labels class_bad class_good class_medium
v116_native_budget_g45_m30_b35_s20260865               0.366667               0.366667      False     False      False        False            0.700212  0.698774   0.519863     0.536248   0.025409  0.058470   0.096059     0.090517
v116_native_budget_g45_m35_b40_s20260865               0.400000               0.400000       True     False      False        False            0.693141  0.719873   0.548391     0.535233   0.019434  0.054380   0.089195     0.073047
v116_native_budget_g50_m30_b30_s20260865               0.366667               0.366667      False     False      False        False            0.681165  0.661094   0.558806     0.532598   0.024794  0.075339   0.082165     0.083877
```
