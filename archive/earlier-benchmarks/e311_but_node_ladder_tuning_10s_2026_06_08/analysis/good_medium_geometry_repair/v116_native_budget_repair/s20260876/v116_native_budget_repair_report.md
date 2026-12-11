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
v116_native_budget_g100_m35_b35_s20260876               0.566667               0.502406      False     False       True        False            0.686387  0.852658        1.0     0.733188   0.072123  0.059557   0.001341     0.069273
```
