# ptb_v114_cleanonly_abc_smc_s20260832 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                  tag
       bad             7   1901    600          0.5542        0.7937                    15.2242                9.9559             1.0000                      0.0000                    0.0703 ptb_v114_cleanonly_abc_smc_s20260832
      good             5  12034    420          0.4354        0.4479                     0.9209                0.6893             1.0000                      0.2188                    0.2011 ptb_v114_cleanonly_abc_smc_s20260832
    medium             6   7370    504          0.3700        0.4245                     0.9200                0.8714             1.0000                      0.1261                    0.1491 ptb_v114_cleanonly_abc_smc_s20260832
```

## Global MMD Supplement
```
                                 tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
ptb_v114_cleanonly_abc_smc_s20260832   all_labels  21305         1524   0.2899              0.6165         0.6074      1.0000               0.2614
ptb_v114_cleanonly_abc_smc_s20260832   class_good  12034          420   0.4111              0.8720         0.6447      1.0000               0.3740
ptb_v114_cleanonly_abc_smc_s20260832 class_medium   7370          504   0.3508              0.7098         0.6695      1.0000               0.3337
ptb_v114_cleanonly_abc_smc_s20260832    class_bad   1901          600   0.6424              1.1400         0.9338      1.0000               0.0346
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.5218                     6.9667                      0.0222
      good          0.1182                     0.4714                      0.2220
    medium          0.2943                     0.7399                      0.1206
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.5776                    13.6040                      0.0000
      good          0.6499                     1.0863                      0.1926
    medium          0.5143                     1.0530                      0.1527
```

## Candidate Diversity Audit
```
                                 tag class_name                        subtype   n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
ptb_v114_cleanonly_abc_smc_s20260832        bad    bad_baseline_wander_lowfreq 114      1.0000                   0.0175                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832        bad     bad_contact_reset_flatline 114      1.0000                   0.0175                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832        bad         bad_dense_right_island  34      1.0000                   0.0588                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832        bad bad_detector_template_disagree  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832        bad      bad_highfreq_detail_noise  35      1.0000                   0.0286                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832        bad         bad_low_qrs_visibility 114      1.0000                   0.0175                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832        bad             bad_other_boundary 105      1.0000                   0.0190                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832       good                good_clean_core  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832       good      good_hard_baseline_lowqrs  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832       good       good_isolated_low_purity  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832       good     good_mild_artifact_outlier  84      1.0000                   0.0357                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832       good          good_overlap_boundary  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832     medium              medium_clean_core  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832     medium    medium_hard_baseline_lowqrs  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832     medium         medium_isolated_lowqrs  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832     medium medium_outlier_or_bad_boundary  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832     medium        medium_overlap_boundary  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_abc_smc_s20260832     medium      medium_visible_qrs_detail  84      1.0000                   0.0238                   1.0000    0.0000    0.0000
```

## Files
- `ptb_v114_cleanonly_abc_smc_s20260832_distribution_metrics.csv`
- `ptb_v114_cleanonly_abc_smc_s20260832_class_subtype_median_summary.csv`
- `ptb_v114_cleanonly_abc_smc_s20260832_global_distribution_metrics.csv`
- `ptb_v114_cleanonly_abc_smc_s20260832_quality_delta_mmd.csv`
- `ptb_v114_cleanonly_abc_smc_s20260832_style_mmd.csv`
- `ptb_v114_cleanonly_abc_smc_s20260832_subject_balanced_mmd.csv`
- `ptb_v114_cleanonly_abc_smc_s20260832_candidate_weight_audit.csv`
- `ptb_v114_cleanonly_abc_smc_s20260832_shared_pca.png`
- `ptb_v114_cleanonly_abc_smc_s20260832_key_feature_cdf_overlay.png`
- `ptb_v114_cleanonly_abc_smc_s20260832_quality_delta_cdf_overlay.png`
- `ptb_v114_cleanonly_abc_smc_s20260832_rbf_mmd_heatmap.png`