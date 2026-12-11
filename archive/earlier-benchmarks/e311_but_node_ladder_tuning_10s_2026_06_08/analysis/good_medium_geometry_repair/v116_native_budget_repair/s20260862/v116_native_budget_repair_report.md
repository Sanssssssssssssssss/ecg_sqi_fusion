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
v116_native_budget_q35_s20260862                   0.35                   0.35       True     False      False        False            0.688059  0.840449   0.520991     0.492990   0.019907  0.035762   0.125165     0.078628
v116_native_budget_q40_s20260862                   0.40                   0.40       True     False      False        False            0.718548  0.854474   0.512359     0.494036   0.016972  0.031559   0.117331     0.063447
v116_native_budget_q45_s20260862                   0.45                   0.45       True     False      False        False            0.720399  0.859053   0.492798     0.522376   0.016383  0.026798   0.096780     0.052661
v116_native_budget_q55_s20260862                   0.55                   0.55       True      True      False        False            0.735302  0.853573   0.538190     0.529297   0.009845  0.018043   0.057691     0.038286
```
