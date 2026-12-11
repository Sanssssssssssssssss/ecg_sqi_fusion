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
v116_native_budget_g50_m35_b35_s20260866                    0.4                    0.4       True     False      False        False            0.697116  0.672862   0.523625     0.547714   0.019432  0.056215   0.077279     0.076280
v116_native_budget_g55_m30_b35_s20260866                    0.4                    0.4       True     False      False        False            0.685029  0.675175   0.587599     0.526566   0.018350  0.057953   0.064292     0.084903
v116_native_budget_g55_m35_b30_s20260866                    0.4                    0.4       True     False      False        False            0.685405  0.647472   0.587599     0.543697   0.017686  0.075110   0.065606     0.078165
```
