# ptb_v114_cleanonly_target_param_s20260820 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                       tag
       bad             7   1901   2800          1.2303        1.0978                    23.6165               17.8617             1.0000                      0.0000                    0.0370 ptb_v114_cleanonly_target_param_s20260820
      good             5  12034   2000          0.4048        0.4107                     0.8014                0.4725             1.0000                      0.4416                    0.4003 ptb_v114_cleanonly_target_param_s20260820
    medium             6   7370   2400          0.3164        0.3559                     0.7832                0.5264             1.0000                      0.4816                    0.4291 ptb_v114_cleanonly_target_param_s20260820
```

## Global MMD Supplement
```
                                      tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
ptb_v114_cleanonly_target_param_s20260820   all_labels  21305         7200   0.2807              0.5623         0.5604      1.0000               0.3268
ptb_v114_cleanonly_target_param_s20260820   class_good  12034         2000   0.3497              0.7137         0.5078      1.0000               0.5602
ptb_v114_cleanonly_target_param_s20260820 class_medium   7370         2400   0.2256              0.4870         0.4496      1.0000               0.5221
ptb_v114_cleanonly_target_param_s20260820    class_bad   1901         2800   0.8125              1.8031         1.2856      1.0000               0.0189
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          1.2885                    28.2289                      0.0000
      good          0.0698                     0.3477                      0.4367
    medium          0.0705                     0.3513                      0.4442
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          1.1631                    21.3864                      0.0000
      good          0.5931                     1.1296                      0.3986
    medium          0.4909                     0.9712                      0.4844
```

## Candidate Diversity Audit
```
                                      tag class_name                        subtype   n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
ptb_v114_cleanonly_target_param_s20260820        bad    bad_baseline_wander_lowfreq 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820        bad     bad_contact_reset_flatline 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820        bad         bad_dense_right_island 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820        bad bad_detector_template_disagree 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820        bad      bad_highfreq_detail_noise 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820        bad         bad_low_qrs_visibility 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820        bad             bad_other_boundary 400      1.0000                   0.0100                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820       good                good_clean_core 400      1.0000                   0.0100                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820       good      good_hard_baseline_lowqrs 400      1.0000                   0.0100                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820       good       good_isolated_low_purity 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820       good     good_mild_artifact_outlier 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820       good          good_overlap_boundary 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820     medium              medium_clean_core 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820     medium    medium_hard_baseline_lowqrs 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820     medium         medium_isolated_lowqrs 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820     medium medium_outlier_or_bad_boundary 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820     medium        medium_overlap_boundary 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_target_param_s20260820     medium      medium_visible_qrs_detail 400      1.0000                   0.0075                   1.0000    0.0000    0.0000
```

## Files
- `ptb_v114_cleanonly_target_param_s20260820_distribution_metrics.csv`
- `ptb_v114_cleanonly_target_param_s20260820_class_subtype_median_summary.csv`
- `ptb_v114_cleanonly_target_param_s20260820_global_distribution_metrics.csv`
- `ptb_v114_cleanonly_target_param_s20260820_quality_delta_mmd.csv`
- `ptb_v114_cleanonly_target_param_s20260820_style_mmd.csv`
- `ptb_v114_cleanonly_target_param_s20260820_subject_balanced_mmd.csv`
- `ptb_v114_cleanonly_target_param_s20260820_candidate_weight_audit.csv`
- `ptb_v114_cleanonly_target_param_s20260820_shared_pca.png`
- `ptb_v114_cleanonly_target_param_s20260820_key_feature_cdf_overlay.png`
- `ptb_v114_cleanonly_target_param_s20260820_quality_delta_cdf_overlay.png`
- `ptb_v114_cleanonly_target_param_s20260820_rbf_mmd_heatmap.png`