# hybrid_v114_constrained_mmd_ptbmin100_s20260812 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                             tag
       bad             7   1901   1901          0.5191        0.4600                     1.0256                0.5536             1.0000                      0.1554                    0.1877 hybrid_v114_constrained_mmd_ptbmin100_s20260812
      good             5  12034  12034          0.0980        0.1662                     0.5240                0.1742             0.7511                      0.8250                    0.7473 hybrid_v114_constrained_mmd_ptbmin100_s20260812
    medium             6   7370   7370          0.1568        0.1688                     0.4960                0.1929             0.9279                      0.7131                    0.6742 hybrid_v114_constrained_mmd_ptbmin100_s20260812
```

## Global MMD Supplement
```
                                            tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
hybrid_v114_constrained_mmd_ptbmin100_s20260812   all_labels  21305        21305   0.0594              0.2083         0.0543      0.8021               0.7885
hybrid_v114_constrained_mmd_ptbmin100_s20260812   class_good  12034        12034   0.0418              0.2518         0.0738      0.7183               0.8619
hybrid_v114_constrained_mmd_ptbmin100_s20260812 class_medium   7370         7370   0.0912              0.3004         0.0762      0.9132               0.6448
hybrid_v114_constrained_mmd_ptbmin100_s20260812    class_bad   1901         1901   0.0722              0.1613         0.1701      1.0000               0.8328
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0307                     0.1924                      0.3662
      good          0.0019                     0.0629                      0.9069
    medium          0.0013                     0.0473                      0.8440
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.7162                     1.6329                      0.0288
      good          0.1693                     0.7841                      0.6283
    medium          0.2916                     0.7257                      0.6173
```

## Candidate Diversity Audit
```
                                            tag class_name                        subtype    n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
hybrid_v114_constrained_mmd_ptbmin100_s20260812        bad    bad_baseline_wander_lowfreq   62      1.0000                   0.0161                   0.7258    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812        bad     bad_contact_reset_flatline  188      1.0000                   0.0106                   0.8989    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812        bad         bad_dense_right_island  782      1.0000                   0.0051                   1.0000    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812        bad bad_detector_template_disagree  436      1.0000                   0.0069                   1.0000    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812        bad      bad_highfreq_detail_noise   55      1.0000                   0.0364                   1.0000    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812        bad         bad_low_qrs_visibility   38      1.0000                   0.0263                   0.9211    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812        bad             bad_other_boundary  340      1.0000                   0.0059                   1.0000    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812       good                good_clean_core 2537      1.0000                   0.0016                   0.5436    0.0398    0.3942
hybrid_v114_constrained_mmd_ptbmin100_s20260812       good      good_hard_baseline_lowqrs 2830      1.0000                   0.0014                   0.6113    0.0792    0.3534
hybrid_v114_constrained_mmd_ptbmin100_s20260812       good       good_isolated_low_purity  791      1.0000                   0.0051                   0.5626    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812       good     good_mild_artifact_outlier  802      1.0000                   0.0037                   0.5037    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812       good          good_overlap_boundary 5074      1.0000                   0.0010                   0.4454    0.0540    0.1971
hybrid_v114_constrained_mmd_ptbmin100_s20260812     medium              medium_clean_core  708      1.0000                   0.0042                   0.4336    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812     medium    medium_hard_baseline_lowqrs  650      1.0000                   0.0046                   0.6569    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812     medium         medium_isolated_lowqrs 1417      1.0000                   0.0021                   0.8490    0.0805    0.7057
hybrid_v114_constrained_mmd_ptbmin100_s20260812     medium medium_outlier_or_bad_boundary  934      1.0000                   0.0043                   0.4026    0.0000    1.0000
hybrid_v114_constrained_mmd_ptbmin100_s20260812     medium        medium_overlap_boundary 1552      1.0000                   0.0026                   0.3595    0.0941    0.6443
hybrid_v114_constrained_mmd_ptbmin100_s20260812     medium      medium_visible_qrs_detail 2109      1.0000                   0.0014                   0.3599    0.0906    0.4742
```

## Files
- `hybrid_v114_constrained_mmd_ptbmin100_s20260812_distribution_metrics.csv`
- `hybrid_v114_constrained_mmd_ptbmin100_s20260812_class_subtype_median_summary.csv`
- `hybrid_v114_constrained_mmd_ptbmin100_s20260812_global_distribution_metrics.csv`
- `hybrid_v114_constrained_mmd_ptbmin100_s20260812_quality_delta_mmd.csv`
- `hybrid_v114_constrained_mmd_ptbmin100_s20260812_style_mmd.csv`
- `hybrid_v114_constrained_mmd_ptbmin100_s20260812_subject_balanced_mmd.csv`
- `hybrid_v114_constrained_mmd_ptbmin100_s20260812_candidate_weight_audit.csv`
- `hybrid_v114_constrained_mmd_ptbmin100_s20260812_shared_pca.png`
- `hybrid_v114_constrained_mmd_ptbmin100_s20260812_key_feature_cdf_overlay.png`
- `hybrid_v114_constrained_mmd_ptbmin100_s20260812_quality_delta_cdf_overlay.png`
- `hybrid_v114_constrained_mmd_ptbmin100_s20260812_rbf_mmd_heatmap.png`