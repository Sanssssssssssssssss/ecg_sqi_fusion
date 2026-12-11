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
v116_native_budget_q35_s20260863                   0.35                   0.35       True     False      False        False            0.707145  0.818089   0.521088     0.530873   0.021489  0.035600   0.139809     0.070612
v116_native_budget_q40_s20260863                   0.40                   0.40       True     False      False        False            0.724539  0.816124   0.539327     0.529250   0.016556  0.030180   0.117996     0.065562
v116_native_budget_q45_s20260863                   0.45                   0.45       True     False      False        False            0.712774  0.827102   0.564518     0.544728   0.013557  0.025514   0.093362     0.052243
```
