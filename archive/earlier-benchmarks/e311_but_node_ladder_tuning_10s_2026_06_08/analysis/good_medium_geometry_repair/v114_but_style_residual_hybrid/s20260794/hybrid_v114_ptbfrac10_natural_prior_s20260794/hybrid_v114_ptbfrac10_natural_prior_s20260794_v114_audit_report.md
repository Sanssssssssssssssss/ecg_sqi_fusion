# hybrid_v114_ptbfrac10_natural_prior_s20260794 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                           tag
       bad             7   1901   1901          0.0053        0.0054                     0.1100                0.0844             0.6102                      0.9128                    0.9090 hybrid_v114_ptbfrac10_natural_prior_s20260794
      good             5  12034  12034          0.0052        0.0050                     0.0826                0.0438             0.5290                      0.9360                    0.9391 hybrid_v114_ptbfrac10_natural_prior_s20260794
    medium             6   7370   7370          0.0027        0.0033                     0.0655                0.0495             0.5253                      0.9282                    0.9257 hybrid_v114_ptbfrac10_natural_prior_s20260794
```

## Global MMD Supplement
```
                                          tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
hybrid_v114_ptbfrac10_natural_prior_s20260794   all_labels  21305        21305   0.0041              0.0762         0.0141      0.5507               0.9510
hybrid_v114_ptbfrac10_natural_prior_s20260794   class_good  12034        12034   0.0046              0.1007         0.0351      0.5333               0.9539
hybrid_v114_ptbfrac10_natural_prior_s20260794 class_medium   7370         7370   0.0037              0.0640         0.0215      0.5595               0.9458
hybrid_v114_ptbfrac10_natural_prior_s20260794    class_bad   1901         1901   0.0016              0.0497         0.0220      0.5497               0.9828
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0005                     0.0250                      0.9208
      good          0.0015                     0.0360                      0.9503
    medium          0.0006                     0.0250                      0.9397
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0077                     0.1553                      0.9059
      good          0.0063                     0.1131                      0.9259
    medium          0.0048                     0.0885                      0.9262
```

## Candidate Diversity Audit
```
                                          tag class_name                        subtype    n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
hybrid_v114_ptbfrac10_natural_prior_s20260794        bad    bad_baseline_wander_lowfreq   62      1.0000                   0.0161                   0.9516    0.8548    0.0968
hybrid_v114_ptbfrac10_natural_prior_s20260794        bad     bad_contact_reset_flatline  188      1.0000                   0.0053                   0.8404    0.7713    0.1011
hybrid_v114_ptbfrac10_natural_prior_s20260794        bad         bad_dense_right_island  782      1.0000                   0.0026                   1.0000    0.3913    0.0997
hybrid_v114_ptbfrac10_natural_prior_s20260794        bad bad_detector_template_disagree  436      1.0000                   0.0023                   1.0000    0.5734    0.1009
hybrid_v114_ptbfrac10_natural_prior_s20260794        bad      bad_highfreq_detail_noise   55      1.0000                   0.0182                   1.0000    0.8909    0.1091
hybrid_v114_ptbfrac10_natural_prior_s20260794        bad         bad_low_qrs_visibility   38      1.0000                   0.0263                   0.9737    0.8684    0.1053
hybrid_v114_ptbfrac10_natural_prior_s20260794        bad             bad_other_boundary  340      1.0000                   0.0029                   1.0000    0.6382    0.1000
hybrid_v114_ptbfrac10_natural_prior_s20260794       good                good_clean_core 2537      1.0000                   0.0008                   0.5976    0.0623    0.1001
hybrid_v114_ptbfrac10_natural_prior_s20260794       good      good_hard_baseline_lowqrs 2830      1.0000                   0.0007                   0.6145    0.1071    0.1000
hybrid_v114_ptbfrac10_natural_prior_s20260794       good       good_isolated_low_purity  791      1.0000                   0.0025                   0.6308    0.3135    0.0999
hybrid_v114_ptbfrac10_natural_prior_s20260794       good     good_mild_artifact_outlier  802      1.0000                   0.0025                   0.4688    0.2968    0.0998
hybrid_v114_ptbfrac10_natural_prior_s20260794       good          good_overlap_boundary 5074      1.0000                   0.0008                   0.4298    0.0587    0.0999
hybrid_v114_ptbfrac10_natural_prior_s20260794     medium              medium_clean_core  708      1.0000                   0.0028                   0.4280    0.3941    0.1003
hybrid_v114_ptbfrac10_natural_prior_s20260794     medium    medium_hard_baseline_lowqrs  650      1.0000                   0.0015                   0.6185    0.4015    0.1000
hybrid_v114_ptbfrac10_natural_prior_s20260794     medium         medium_isolated_lowqrs 1417      1.0000                   0.0014                   0.8511    0.2421    0.1002
hybrid_v114_ptbfrac10_natural_prior_s20260794     medium medium_outlier_or_bad_boundary  934      1.0000                   0.0021                   0.4400    0.3276    0.0996
hybrid_v114_ptbfrac10_natural_prior_s20260794     medium        medium_overlap_boundary 1552      1.0000                   0.0013                   0.3634    0.2281    0.0999
hybrid_v114_ptbfrac10_natural_prior_s20260794     medium      medium_visible_qrs_detail 2109      1.0000                   0.0009                   0.3751    0.1778    0.1000
```

## Files
- `hybrid_v114_ptbfrac10_natural_prior_s20260794_distribution_metrics.csv`
- `hybrid_v114_ptbfrac10_natural_prior_s20260794_class_subtype_median_summary.csv`
- `hybrid_v114_ptbfrac10_natural_prior_s20260794_global_distribution_metrics.csv`
- `hybrid_v114_ptbfrac10_natural_prior_s20260794_quality_delta_mmd.csv`
- `hybrid_v114_ptbfrac10_natural_prior_s20260794_style_mmd.csv`
- `hybrid_v114_ptbfrac10_natural_prior_s20260794_subject_balanced_mmd.csv`
- `hybrid_v114_ptbfrac10_natural_prior_s20260794_candidate_weight_audit.csv`
- `hybrid_v114_ptbfrac10_natural_prior_s20260794_shared_pca.png`
- `hybrid_v114_ptbfrac10_natural_prior_s20260794_key_feature_cdf_overlay.png`
- `hybrid_v114_ptbfrac10_natural_prior_s20260794_quality_delta_cdf_overlay.png`
- `hybrid_v114_ptbfrac10_natural_prior_s20260794_rbf_mmd_heatmap.png`