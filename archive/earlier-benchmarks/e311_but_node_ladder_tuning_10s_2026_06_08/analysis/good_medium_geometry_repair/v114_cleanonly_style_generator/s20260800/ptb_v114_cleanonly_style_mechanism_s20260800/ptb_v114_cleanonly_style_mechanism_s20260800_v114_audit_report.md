# ptb_v114_cleanonly_style_mechanism_s20260800 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                          tag
       bad             7   1901   1750          1.0225        0.9062                    40.2588               26.7309             1.0000                      0.0000                    0.0387 ptb_v114_cleanonly_style_mechanism_s20260800
      good             5  12034   1250          0.4024        0.3972                     0.7812                0.4994             1.0000                      0.3991                    0.3645 ptb_v114_cleanonly_style_mechanism_s20260800
    medium             6   7370   1500          0.2813        0.3211                     0.6825                0.4945             1.0000                      0.4258                    0.3617 ptb_v114_cleanonly_style_mechanism_s20260800
```

## Global MMD Supplement
```
                                         tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
ptb_v114_cleanonly_style_mechanism_s20260800   all_labels  21305         4500   0.2963              0.5510         0.4726      1.0000               0.3616
ptb_v114_cleanonly_style_mechanism_s20260800   class_good  12034         1250   0.3408              0.7043         0.5070      1.0000               0.5530
ptb_v114_cleanonly_style_mechanism_s20260800 class_medium   7370         1500   0.2098              0.5070         0.4376      1.0000               0.4674
ptb_v114_cleanonly_style_mechanism_s20260800    class_bad   1901         1750   0.7127              1.5358         1.3750      1.0000               0.0253
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          1.0063                    35.1847                      0.0000
      good          0.0675                     0.3501                      0.4131
    medium          0.0711                     0.3510                      0.4084
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.9875                    34.5810                      0.0000
      good          0.5841                     1.0858                      0.3442
    medium          0.4690                     1.0770                      0.4601
```

## Candidate Diversity Audit
```
                                         tag class_name                        subtype   n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
ptb_v114_cleanonly_style_mechanism_s20260800        bad    bad_baseline_wander_lowfreq 250      1.0000                   0.0120                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800        bad     bad_contact_reset_flatline 250      1.0000                   0.0120                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800        bad         bad_dense_right_island 250      1.0000                   0.0080                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800        bad bad_detector_template_disagree 250      1.0000                   0.0120                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800        bad      bad_highfreq_detail_noise 250      1.0000                   0.0080                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800        bad         bad_low_qrs_visibility 250      1.0000                   0.0080                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800        bad             bad_other_boundary 250      1.0000                   0.0120                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800       good                good_clean_core 250      1.0000                   0.0120                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800       good      good_hard_baseline_lowqrs 250      1.0000                   0.0120                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800       good       good_isolated_low_purity 250      1.0000                   0.0080                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800       good     good_mild_artifact_outlier 250      1.0000                   0.0080                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800       good          good_overlap_boundary 250      1.0000                   0.0080                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800     medium              medium_clean_core 250      1.0000                   0.0080                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800     medium    medium_hard_baseline_lowqrs 250      1.0000                   0.0120                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800     medium         medium_isolated_lowqrs 250      1.0000                   0.0120                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800     medium medium_outlier_or_bad_boundary 250      1.0000                   0.0120                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800     medium        medium_overlap_boundary 250      1.0000                   0.0080                   1.0000    0.0000    0.0000
ptb_v114_cleanonly_style_mechanism_s20260800     medium      medium_visible_qrs_detail 250      1.0000                   0.0080                   1.0000    0.0000    0.0000
```

## Files
- `ptb_v114_cleanonly_style_mechanism_s20260800_distribution_metrics.csv`
- `ptb_v114_cleanonly_style_mechanism_s20260800_class_subtype_median_summary.csv`
- `ptb_v114_cleanonly_style_mechanism_s20260800_global_distribution_metrics.csv`
- `ptb_v114_cleanonly_style_mechanism_s20260800_quality_delta_mmd.csv`
- `ptb_v114_cleanonly_style_mechanism_s20260800_style_mmd.csv`
- `ptb_v114_cleanonly_style_mechanism_s20260800_subject_balanced_mmd.csv`
- `ptb_v114_cleanonly_style_mechanism_s20260800_candidate_weight_audit.csv`
- `ptb_v114_cleanonly_style_mechanism_s20260800_shared_pca.png`
- `ptb_v114_cleanonly_style_mechanism_s20260800_key_feature_cdf_overlay.png`
- `ptb_v114_cleanonly_style_mechanism_s20260800_quality_delta_cdf_overlay.png`
- `ptb_v114_cleanonly_style_mechanism_s20260800_rbf_mmd_heatmap.png`