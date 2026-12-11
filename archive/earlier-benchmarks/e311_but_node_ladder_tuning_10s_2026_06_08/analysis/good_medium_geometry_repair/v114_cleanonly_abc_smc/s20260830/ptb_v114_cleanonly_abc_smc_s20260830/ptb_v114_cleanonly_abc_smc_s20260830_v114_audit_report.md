# ptb_v114_cleanonly_abc_smc_s20260830 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                  tag
       bad             7   1901    600          0.4927        0.7006                    20.1980               16.4136             1.0000                      0.0000                    0.0241 ptb_v114_cleanonly_abc_smc_s20260830
      good             5  12034    420          0.4543        0.4495                     0.8844                0.7193             1.0000                      0.2001                    0.1798 ptb_v114_cleanonly_abc_smc_s20260830
    medium             6   7370    504          0.3850        0.4137                     0.9560                0.8559             1.0000                      0.1358                    0.1448 ptb_v114_cleanonly_abc_smc_s20260830
```

## Global MMD Supplement
```
                                 tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
ptb_v114_cleanonly_abc_smc_s20260830   all_labels  21305         1524   0.2839              1.0094         0.8870      1.0000               0.2421
ptb_v114_cleanonly_abc_smc_s20260830   class_good  12034          420   0.4083              0.7592         0.6484      1.0000               0.3836
ptb_v114_cleanonly_abc_smc_s20260830 class_medium   7370          504   0.3275              0.6714         0.6855      1.0000               0.3386
ptb_v114_cleanonly_abc_smc_s20260830    class_bad   1901          600   0.6366              1.6428         1.2625      1.0000               0.0158
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.5191                    21.0925                      0.0031
      good          0.1189                     0.5852                      0.2247
    medium          0.2247                     0.6636                      0.1279
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.5128                    19.2273                      0.0000
      good          0.6606                     1.2148                      0.1860
    medium          0.5205                     1.0904                      0.1687
```

## Candidate Diversity Audit
```
                                 tag class_name                        subtype  n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
ptb_v114_cleanonly_abc_smc_s20260830        bad    bad_baseline_wander_lowfreq 86      1.0000                   0.0349                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830        bad     bad_contact_reset_flatline 86      1.0000                   0.0233                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830        bad         bad_dense_right_island 86      1.0000                   0.0233                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830        bad bad_detector_template_disagree 86      1.0000                   0.0233                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830        bad      bad_highfreq_detail_noise 86      1.0000                   0.0233                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830        bad         bad_low_qrs_visibility 85      1.0000                   0.0235                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830        bad             bad_other_boundary 85      1.0000                   0.0235                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830       good                good_clean_core 84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830       good      good_hard_baseline_lowqrs 84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830       good       good_isolated_low_purity 84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830       good     good_mild_artifact_outlier 84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830       good          good_overlap_boundary 84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830     medium              medium_clean_core 84      1.0000                   0.0119                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830     medium    medium_hard_baseline_lowqrs 84      1.0000                   0.0119                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830     medium         medium_isolated_lowqrs 84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830     medium medium_outlier_or_bad_boundary 84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830     medium        medium_overlap_boundary 84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260830     medium      medium_visible_qrs_detail 84      1.0000                   0.0119                   1.0000    0.0000    0.0000
```

## Files
- `ptb_v114_cleanonly_abc_smc_s20260830_distribution_metrics.csv`
- `ptb_v114_cleanonly_abc_smc_s20260830_class_subtype_median_summary.csv`
- `ptb_v114_cleanonly_abc_smc_s20260830_global_distribution_metrics.csv`
- `ptb_v114_cleanonly_abc_smc_s20260830_quality_delta_mmd.csv`
- `ptb_v114_cleanonly_abc_smc_s20260830_style_mmd.csv`
- `ptb_v114_cleanonly_abc_smc_s20260830_subject_balanced_mmd.csv`
- `ptb_v114_cleanonly_abc_smc_s20260830_candidate_weight_audit.csv`
- `ptb_v114_cleanonly_abc_smc_s20260830_shared_pca.png`
- `ptb_v114_cleanonly_abc_smc_s20260830_key_feature_cdf_overlay.png`
- `ptb_v114_cleanonly_abc_smc_s20260830_quality_delta_cdf_overlay.png`
- `ptb_v114_cleanonly_abc_smc_s20260830_rbf_mmd_heatmap.png`