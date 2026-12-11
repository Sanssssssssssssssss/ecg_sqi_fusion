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
v116_native_budget_q00_s20260860                   0.00                   0.00      False     False      False        False            0.320112  0.596219   0.156462     0.165997   0.208841  0.103936   0.338436     0.175335
v116_native_budget_q55_s20260860                   0.55                   0.55      False     False      False        False            0.469171  0.706676   0.197346     0.277824   0.082804  0.034252   0.070192     0.043277
```
