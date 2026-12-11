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
v116_native_budget_g50_m35_b35_s20260627                    0.4               0.400926       True     False      False        False            0.732437  0.797471   0.566615     0.521758   0.017598  0.031775   0.074709     0.069302
```
