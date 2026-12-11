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
v116_native_budget_g50_m35_b35_s20260870                    0.4               0.335739      False     False      False        False            0.624038  0.499197   0.795964     0.736331   0.097481  0.130811   0.077155     0.073054
        v116_native_budget_q40_s20260870                    0.4               0.319088      False     False      False        False            0.621412  0.497241   0.767892     0.743972   0.102195  0.143401   0.102125     0.060543
```
