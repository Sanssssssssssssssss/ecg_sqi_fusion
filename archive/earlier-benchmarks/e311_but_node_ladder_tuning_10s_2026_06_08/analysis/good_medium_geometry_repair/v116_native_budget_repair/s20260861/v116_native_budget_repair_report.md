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
v116_native_budget_q00_s20260861                   0.00                   0.00      False     False      False        False            0.437249  0.666568   0.445396     0.454655   0.199956  0.093189   0.316475     0.174858
v116_native_budget_q25_s20260861                   0.25                   0.25      False     False      False        False            0.487996  0.819202   0.500712     0.489414   0.158150  0.045282   0.175975     0.095459
v116_native_budget_q35_s20260861                   0.35                   0.35      False     False      False        False            0.519169  0.850268   0.487822     0.511022   0.123042  0.035168   0.141885     0.076161
v116_native_budget_q40_s20260861                   0.40                   0.40      False     False      False        False            0.536514  0.860865   0.494359     0.549956   0.121169  0.035002   0.109378     0.064868
v116_native_budget_q45_s20260861                   0.45                   0.45      False     False      False        False            0.565741  0.880958   0.522809     0.565245   0.118921  0.027318   0.091368     0.054623
v116_native_budget_q55_s20260861                   0.55                   0.55      False      True      False        False            0.605077  0.855495   0.528202     0.574223   0.104704  0.018485   0.060077     0.037628
```
