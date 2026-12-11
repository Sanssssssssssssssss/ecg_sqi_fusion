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
v116_native_budget_q35_s20260864                   0.35                   0.35      False     False      False        False            0.671658  0.682414   0.513707     0.515459   0.025443  0.065072   0.140222     0.073273
v116_native_budget_q40_s20260864                   0.40                   0.40       True     False      False        False            0.664604  0.710400   0.532429     0.542364   0.021077  0.057264   0.118410     0.064366
v116_native_budget_q45_s20260864                   0.45                   0.45       True     False      False        False            0.698261  0.746854   0.550577     0.552084   0.016772  0.033341   0.097565     0.053280
```
