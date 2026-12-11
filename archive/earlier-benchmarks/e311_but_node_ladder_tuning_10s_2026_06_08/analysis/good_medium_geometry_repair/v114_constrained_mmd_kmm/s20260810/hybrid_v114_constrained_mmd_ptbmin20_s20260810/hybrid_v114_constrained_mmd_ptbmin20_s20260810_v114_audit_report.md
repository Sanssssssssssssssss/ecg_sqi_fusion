# hybrid_v114_constrained_mmd_ptbmin20_s20260810 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                            tag
       bad             7   1901   1901          0.0145        0.0147                     0.1894                0.1205             0.6000                      0.8431                    0.8473 hybrid_v114_constrained_mmd_ptbmin20_s20260810
      good             5  12034  12034          0.0116        0.0141                     0.1421                0.0610             0.6303                      0.8949                    0.8972 hybrid_v114_constrained_mmd_ptbmin20_s20260810
    medium             6   7370   7370          0.0085        0.0109                     0.1080                0.0619             0.6102                      0.8938                    0.8964 hybrid_v114_constrained_mmd_ptbmin20_s20260810
```

## Global MMD Supplement
```
                                           tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
hybrid_v114_constrained_mmd_ptbmin20_s20260810   all_labels  21305        21305   0.0082              0.1003         0.0228      0.6426               0.9116
hybrid_v114_constrained_mmd_ptbmin20_s20260810   class_good  12034        12034   0.0124              0.1337         0.0444      0.6181               0.9204
hybrid_v114_constrained_mmd_ptbmin20_s20260810 class_medium   7370         7370   0.0108              0.0964         0.0232      0.5935               0.8931
hybrid_v114_constrained_mmd_ptbmin20_s20260810    class_bad   1901         1901   0.0043              0.0766         0.0290      0.5853               0.9690
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0012                     0.0367                      0.9020
      good          0.0011                     0.0399                      0.9593
    medium          0.0006                     0.0361                      0.9351
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0199                     0.2930                      0.8286
      good          0.0217                     0.2144                      0.8560
    medium          0.0178                     0.1644                      0.8846
```

## Candidate Diversity Audit
```
                                           tag class_name                        subtype    n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
hybrid_v114_constrained_mmd_ptbmin20_s20260810        bad    bad_baseline_wander_lowfreq   62      1.0000                   0.0161                   0.9032    0.7419    0.2097
hybrid_v114_constrained_mmd_ptbmin20_s20260810        bad     bad_contact_reset_flatline  188      1.0000                   0.0053                   0.8298    0.6862    0.2021
hybrid_v114_constrained_mmd_ptbmin20_s20260810        bad         bad_dense_right_island  782      1.0000                   0.0026                   1.0000    0.3414    0.2008
hybrid_v114_constrained_mmd_ptbmin20_s20260810        bad bad_detector_template_disagree  436      1.0000                   0.0046                   1.0000    0.5138    0.2018
hybrid_v114_constrained_mmd_ptbmin20_s20260810        bad      bad_highfreq_detail_noise   55      1.0000                   0.0182                   1.0000    0.7818    0.2000
hybrid_v114_constrained_mmd_ptbmin20_s20260810        bad         bad_low_qrs_visibility   38      1.0000                   0.0263                   0.9737    0.7632    0.2105
hybrid_v114_constrained_mmd_ptbmin20_s20260810        bad             bad_other_boundary  340      1.0000                   0.0059                   1.0000    0.5529    0.2000
hybrid_v114_constrained_mmd_ptbmin20_s20260810       good                good_clean_core 2537      1.0000                   0.0012                   0.5991    0.0516    0.2002
hybrid_v114_constrained_mmd_ptbmin20_s20260810       good      good_hard_baseline_lowqrs 2830      1.0000                   0.0007                   0.6138    0.0954    0.2000
hybrid_v114_constrained_mmd_ptbmin20_s20260810       good       good_isolated_low_purity  791      1.0000                   0.0025                   0.6182    0.2718    0.2010
hybrid_v114_constrained_mmd_ptbmin20_s20260810       good     good_mild_artifact_outlier  802      1.0000                   0.0025                   0.4651    0.2631    0.2007
hybrid_v114_constrained_mmd_ptbmin20_s20260810       good          good_overlap_boundary 5074      1.0000                   0.0010                   0.4444    0.0538    0.1971
hybrid_v114_constrained_mmd_ptbmin20_s20260810     medium              medium_clean_core  708      1.0000                   0.0042                   0.4308    0.3658    0.2006
hybrid_v114_constrained_mmd_ptbmin20_s20260810     medium    medium_hard_baseline_lowqrs  650      1.0000                   0.0031                   0.5923    0.3646    0.2000
hybrid_v114_constrained_mmd_ptbmin20_s20260810     medium         medium_isolated_lowqrs 1417      1.0000                   0.0014                   0.8504    0.2244    0.2004
hybrid_v114_constrained_mmd_ptbmin20_s20260810     medium medium_outlier_or_bad_boundary  934      1.0000                   0.0021                   0.4293    0.2848    0.2002
hybrid_v114_constrained_mmd_ptbmin20_s20260810     medium        medium_overlap_boundary 1552      1.0000                   0.0013                   0.3640    0.2075    0.2004
hybrid_v114_constrained_mmd_ptbmin20_s20260810     medium      medium_visible_qrs_detail 2109      1.0000                   0.0009                   0.3727    0.1532    0.2001
```

## Files
- `hybrid_v114_constrained_mmd_ptbmin20_s20260810_distribution_metrics.csv`
- `hybrid_v114_constrained_mmd_ptbmin20_s20260810_class_subtype_median_summary.csv`
- `hybrid_v114_constrained_mmd_ptbmin20_s20260810_global_distribution_metrics.csv`
- `hybrid_v114_constrained_mmd_ptbmin20_s20260810_quality_delta_mmd.csv`
- `hybrid_v114_constrained_mmd_ptbmin20_s20260810_style_mmd.csv`
- `hybrid_v114_constrained_mmd_ptbmin20_s20260810_subject_balanced_mmd.csv`
- `hybrid_v114_constrained_mmd_ptbmin20_s20260810_candidate_weight_audit.csv`
- `hybrid_v114_constrained_mmd_ptbmin20_s20260810_shared_pca.png`
- `hybrid_v114_constrained_mmd_ptbmin20_s20260810_key_feature_cdf_overlay.png`
- `hybrid_v114_constrained_mmd_ptbmin20_s20260810_quality_delta_cdf_overlay.png`
- `hybrid_v114_constrained_mmd_ptbmin20_s20260810_rbf_mmd_heatmap.png`