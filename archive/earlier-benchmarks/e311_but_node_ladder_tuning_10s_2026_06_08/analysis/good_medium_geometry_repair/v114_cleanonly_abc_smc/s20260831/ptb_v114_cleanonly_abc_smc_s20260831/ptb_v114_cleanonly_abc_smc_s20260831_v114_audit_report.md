# ptb_v114_cleanonly_abc_smc_s20260831 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                  tag
       bad             7   1901    443          0.5519        0.5732                    14.9561               10.1239             1.0000                      0.0000                    0.0505 ptb_v114_cleanonly_abc_smc_s20260831
      good             5  12034    331          0.4341        0.4418                     0.8817                0.6656             1.0000                      0.1618                    0.1721 ptb_v114_cleanonly_abc_smc_s20260831
    medium             6   7370    439          0.3740        0.4083                     0.9026                0.8085             1.0000                      0.1382                    0.1374 ptb_v114_cleanonly_abc_smc_s20260831
```

## Global MMD Supplement
```
                                 tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
ptb_v114_cleanonly_abc_smc_s20260831   all_labels  21305         1213   0.2996              0.6514         0.6072      1.0000               0.2403
ptb_v114_cleanonly_abc_smc_s20260831   class_good  12034          331   0.4046              0.7777         0.6272      1.0000               0.3490
ptb_v114_cleanonly_abc_smc_s20260831 class_medium   7370          439   0.3190              0.6709         0.6397      1.0000               0.3604
ptb_v114_cleanonly_abc_smc_s20260831    class_bad   1901          443   0.7898              1.3026         0.9298      1.0000               0.0372
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.5891                     7.3220                      0.0024
      good          0.1245                     0.5450                      0.1919
    medium          0.2427                     0.7162                      0.1224
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.5781                    12.5230                      0.0000
      good          0.6388                     1.0955                      0.1811
    medium          0.4993                     1.0792                      0.1407
```

## Candidate Diversity Audit
```
                                 tag class_name                        subtype   n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
ptb_v114_cleanonly_abc_smc_s20260831        bad    bad_baseline_wander_lowfreq  20      1.0000                   0.0500                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831        bad     bad_contact_reset_flatline  59      1.0000                   0.0339                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831        bad         bad_dense_right_island 114      1.0000                   0.0088                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831        bad bad_detector_template_disagree 114      1.0000                   0.0175                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831        bad      bad_highfreq_detail_noise  17      1.0000                   0.0588                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831        bad         bad_low_qrs_visibility  12      1.0000                   0.0833                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831        bad             bad_other_boundary 107      1.0000                   0.0187                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831       good                good_clean_core  84      1.0000                   0.0119                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831       good      good_hard_baseline_lowqrs  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831       good       good_isolated_low_purity  39      1.0000                   0.0256                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831       good     good_mild_artifact_outlier  40      1.0000                   0.0250                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831       good          good_overlap_boundary  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831     medium              medium_clean_core  58      1.0000                   0.0345                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831     medium    medium_hard_baseline_lowqrs  53      1.0000                   0.0377                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831     medium         medium_isolated_lowqrs  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831     medium medium_outlier_or_bad_boundary  76      1.0000                   0.0263                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831     medium        medium_overlap_boundary  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260831     medium      medium_visible_qrs_detail  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
```

## Files
- `ptb_v114_cleanonly_abc_smc_s20260831_distribution_metrics.csv`
- `ptb_v114_cleanonly_abc_smc_s20260831_class_subtype_median_summary.csv`
- `ptb_v114_cleanonly_abc_smc_s20260831_global_distribution_metrics.csv`
- `ptb_v114_cleanonly_abc_smc_s20260831_quality_delta_mmd.csv`
- `ptb_v114_cleanonly_abc_smc_s20260831_style_mmd.csv`
- `ptb_v114_cleanonly_abc_smc_s20260831_subject_balanced_mmd.csv`
- `ptb_v114_cleanonly_abc_smc_s20260831_candidate_weight_audit.csv`
- `ptb_v114_cleanonly_abc_smc_s20260831_shared_pca.png`
- `ptb_v114_cleanonly_abc_smc_s20260831_key_feature_cdf_overlay.png`
- `ptb_v114_cleanonly_abc_smc_s20260831_quality_delta_cdf_overlay.png`
- `ptb_v114_cleanonly_abc_smc_s20260831_rbf_mmd_heatmap.png`