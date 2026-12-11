# ptb_v114_d2_generated_nearestmatch_s20260792 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                          tag
       bad             7   1901   7000          0.4977        0.4422                     0.9327                0.4200             1.0000                      0.3843                    0.4074 ptb_v114_d2_generated_nearestmatch_s20260792
      good             5  12034   5000          0.3082        0.3850                     0.6829                0.2372             1.0000                      0.5969                    0.5715 ptb_v114_d2_generated_nearestmatch_s20260792
    medium             6   7370   6000          0.2168        0.2556                     0.5032                0.2181             1.0000                      0.6408                    0.6375 ptb_v114_d2_generated_nearestmatch_s20260792
```

## Global MMD Supplement
```
                                         tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
ptb_v114_d2_generated_nearestmatch_s20260792   all_labels  21305        18000   0.1986              0.7283         0.5535      1.0000               0.4936
ptb_v114_d2_generated_nearestmatch_s20260792   class_good  12034         5000   0.2953              0.5291         0.2453      1.0000               0.6532
ptb_v114_d2_generated_nearestmatch_s20260792 class_medium   7370         6000   0.1629              0.4321         0.1759      1.0000               0.5148
ptb_v114_d2_generated_nearestmatch_s20260792    class_bad   1901         7000   0.1456              0.5075         0.5251      1.0000               0.5529
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0018                     0.0968                      0.7329
      good          0.0010                     0.0400                      0.7932
    medium          0.0010                     0.0351                      0.8254
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.7434                     1.4668                      0.1347
      good          0.5408                     1.0318                      0.3856
    medium          0.4180                     0.8157                      0.5690
```

## Candidate Diversity Audit
```
                                         tag class_name                        subtype    n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
ptb_v114_d2_generated_nearestmatch_s20260792        bad    bad_baseline_wander_lowfreq 1000      1.0000                   0.0030                   0.9430    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792        bad     bad_contact_reset_flatline 1000      1.0000                   0.0030                   0.8540    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792        bad         bad_dense_right_island 1000      1.0000                   0.0030                   1.0000    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792        bad bad_detector_template_disagree 1000      1.0000                   0.0040                   1.0000    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792        bad      bad_highfreq_detail_noise 1000      1.0000                   0.0030                   1.0000    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792        bad         bad_low_qrs_visibility 1000      1.0000                   0.0030                   0.9700    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792        bad             bad_other_boundary 1000      1.0000                   0.0040                   1.0000    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792       good                good_clean_core 1000      1.0000                   0.0030                   0.6050    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792       good      good_hard_baseline_lowqrs 1000      1.0000                   0.0040                   0.6080    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792       good       good_isolated_low_purity 1000      1.0000                   0.0030                   0.6120    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792       good     good_mild_artifact_outlier 1000      1.0000                   0.0030                   0.4710    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792       good          good_overlap_boundary 1000      1.0000                   0.0050                   0.4210    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792     medium              medium_clean_core 1000      1.0000                   0.0030                   0.4570    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792     medium    medium_hard_baseline_lowqrs 1000      1.0000                   0.0030                   0.6190    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792     medium         medium_isolated_lowqrs 1000      1.0000                   0.0040                   0.8450    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792     medium medium_outlier_or_bad_boundary 1000      1.0000                   0.0040                   0.4520    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792     medium        medium_overlap_boundary 1000      1.0000                   0.0040                   0.3440    0.0000    1.0000
ptb_v114_d2_generated_nearestmatch_s20260792     medium      medium_visible_qrs_detail 1000      1.0000                   0.0040                   0.3900    0.0000    1.0000
```

## Files
- `ptb_v114_d2_generated_nearestmatch_s20260792_distribution_metrics.csv`
- `ptb_v114_d2_generated_nearestmatch_s20260792_class_subtype_median_summary.csv`
- `ptb_v114_d2_generated_nearestmatch_s20260792_global_distribution_metrics.csv`
- `ptb_v114_d2_generated_nearestmatch_s20260792_quality_delta_mmd.csv`
- `ptb_v114_d2_generated_nearestmatch_s20260792_style_mmd.csv`
- `ptb_v114_d2_generated_nearestmatch_s20260792_subject_balanced_mmd.csv`
- `ptb_v114_d2_generated_nearestmatch_s20260792_candidate_weight_audit.csv`
- `ptb_v114_d2_generated_nearestmatch_s20260792_shared_pca.png`
- `ptb_v114_d2_generated_nearestmatch_s20260792_key_feature_cdf_overlay.png`
- `ptb_v114_d2_generated_nearestmatch_s20260792_quality_delta_cdf_overlay.png`
- `ptb_v114_d2_generated_nearestmatch_s20260792_rbf_mmd_heatmap.png`