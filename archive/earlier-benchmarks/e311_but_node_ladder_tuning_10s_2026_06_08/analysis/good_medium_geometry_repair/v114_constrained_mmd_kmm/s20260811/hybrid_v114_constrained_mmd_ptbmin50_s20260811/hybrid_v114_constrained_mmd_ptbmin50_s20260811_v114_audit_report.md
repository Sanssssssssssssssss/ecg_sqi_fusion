# hybrid_v114_constrained_mmd_ptbmin50_s20260811 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                            tag
       bad             7   1901   1901          0.1246        0.1079                     0.4948                0.2961             0.8081                      0.6135                    0.6033 hybrid_v114_constrained_mmd_ptbmin50_s20260811
      good             5  12034  12034          0.0549        0.0592                     0.2939                0.1063             0.7524                      0.8233                    0.8219 hybrid_v114_constrained_mmd_ptbmin50_s20260811
    medium             6   7370   7370          0.0528        0.0614                     0.2633                0.1214             0.8200                      0.7954                    0.7887 hybrid_v114_constrained_mmd_ptbmin50_s20260811
```

## Global MMD Supplement
```
                                           tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
hybrid_v114_constrained_mmd_ptbmin50_s20260811   all_labels  21305        21305   0.0298              0.1661         0.0359      0.7111               0.8484
hybrid_v114_constrained_mmd_ptbmin50_s20260811   class_good  12034        12034   0.0292              0.2144         0.0676      0.6598               0.8863
hybrid_v114_constrained_mmd_ptbmin50_s20260811 class_medium   7370         7370   0.0368              0.2075         0.0497      0.7974               0.7413
hybrid_v114_constrained_mmd_ptbmin50_s20260811    class_bad   1901         1901   0.0160              0.1101         0.0784      0.7638               0.9190
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0080                     0.1059                      0.6940
      good          0.0015                     0.0579                      0.9027
    medium          0.0010                     0.0367                      0.8797
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.1728                     0.7141                      0.5740
      good          0.0969                     0.4582                      0.7459
    medium          0.1127                     0.4152                      0.7508
```

## Candidate Diversity Audit
```
                                           tag class_name                        subtype    n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
hybrid_v114_constrained_mmd_ptbmin50_s20260811        bad    bad_baseline_wander_lowfreq   62      1.0000                   0.0161                   0.8065    0.4677    0.5000
hybrid_v114_constrained_mmd_ptbmin50_s20260811        bad     bad_contact_reset_flatline  188      1.0000                   0.0106                   0.8298    0.4362    0.5000
hybrid_v114_constrained_mmd_ptbmin50_s20260811        bad         bad_dense_right_island  782      1.0000                   0.0038                   1.0000    0.2084    0.5000
hybrid_v114_constrained_mmd_ptbmin50_s20260811        bad bad_detector_template_disagree  436      1.0000                   0.0046                   1.0000    0.3257    0.5000
hybrid_v114_constrained_mmd_ptbmin50_s20260811        bad      bad_highfreq_detail_noise   55      1.0000                   0.0182                   1.0000    0.4727    0.5091
hybrid_v114_constrained_mmd_ptbmin50_s20260811        bad         bad_low_qrs_visibility   38      1.0000                   0.0263                   0.9737    0.4737    0.5000
hybrid_v114_constrained_mmd_ptbmin50_s20260811        bad             bad_other_boundary  340      1.0000                   0.0059                   1.0000    0.3500    0.5000
hybrid_v114_constrained_mmd_ptbmin50_s20260811       good                good_clean_core 2537      1.0000                   0.0016                   0.5424    0.0382    0.3942
hybrid_v114_constrained_mmd_ptbmin50_s20260811       good      good_hard_baseline_lowqrs 2830      1.0000                   0.0014                   0.6134    0.0774    0.3534
hybrid_v114_constrained_mmd_ptbmin50_s20260811       good       good_isolated_low_purity  791      1.0000                   0.0038                   0.5714    0.1896    0.5006
hybrid_v114_constrained_mmd_ptbmin50_s20260811       good     good_mild_artifact_outlier  802      1.0000                   0.0037                   0.4489    0.1633    0.5000
hybrid_v114_constrained_mmd_ptbmin50_s20260811       good          good_overlap_boundary 5074      1.0000                   0.0010                   0.4450    0.0532    0.1971
hybrid_v114_constrained_mmd_ptbmin50_s20260811     medium              medium_clean_core  708      1.0000                   0.0042                   0.3941    0.2288    0.5000
hybrid_v114_constrained_mmd_ptbmin50_s20260811     medium    medium_hard_baseline_lowqrs  650      1.0000                   0.0031                   0.6000    0.2292    0.5000
hybrid_v114_constrained_mmd_ptbmin50_s20260811     medium         medium_isolated_lowqrs 1417      1.0000                   0.0021                   0.8462    0.1440    0.5004
hybrid_v114_constrained_mmd_ptbmin50_s20260811     medium medium_outlier_or_bad_boundary  934      1.0000                   0.0021                   0.3983    0.1820    0.5000
hybrid_v114_constrained_mmd_ptbmin50_s20260811     medium        medium_overlap_boundary 1552      1.0000                   0.0026                   0.3615    0.1302    0.5000
hybrid_v114_constrained_mmd_ptbmin50_s20260811     medium      medium_visible_qrs_detail 2109      1.0000                   0.0014                   0.3589    0.0948    0.4742
```

## Files
- `hybrid_v114_constrained_mmd_ptbmin50_s20260811_distribution_metrics.csv`
- `hybrid_v114_constrained_mmd_ptbmin50_s20260811_class_subtype_median_summary.csv`
- `hybrid_v114_constrained_mmd_ptbmin50_s20260811_global_distribution_metrics.csv`
- `hybrid_v114_constrained_mmd_ptbmin50_s20260811_quality_delta_mmd.csv`
- `hybrid_v114_constrained_mmd_ptbmin50_s20260811_style_mmd.csv`
- `hybrid_v114_constrained_mmd_ptbmin50_s20260811_subject_balanced_mmd.csv`
- `hybrid_v114_constrained_mmd_ptbmin50_s20260811_candidate_weight_audit.csv`
- `hybrid_v114_constrained_mmd_ptbmin50_s20260811_shared_pca.png`
- `hybrid_v114_constrained_mmd_ptbmin50_s20260811_key_feature_cdf_overlay.png`
- `hybrid_v114_constrained_mmd_ptbmin50_s20260811_quality_delta_cdf_overlay.png`
- `hybrid_v114_constrained_mmd_ptbmin50_s20260811_rbf_mmd_heatmap.png`