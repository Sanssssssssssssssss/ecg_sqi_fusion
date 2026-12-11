# hybrid_v114_ptbfrac35_natural_prior_s20260797 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                           tag
       bad             7   1901   1901          0.0606        0.0561                     0.3655                0.1903             0.5971                      0.7484                    0.7424 hybrid_v114_ptbfrac35_natural_prior_s20260797
      good             5  12034  11258          0.0381        0.0448                     0.2258                0.0825             0.6236                      0.8304                    0.8384 hybrid_v114_ptbfrac35_natural_prior_s20260797
    medium             6   7370   7370          0.0262        0.0313                     0.1919                0.0886             0.6511                      0.8309                    0.8258 hybrid_v114_ptbfrac35_natural_prior_s20260797
```

## Global MMD Supplement
```
                                          tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
hybrid_v114_ptbfrac35_natural_prior_s20260797   all_labels  21305        20529   0.0250              0.1406         0.0361      0.6525               0.8501
hybrid_v114_ptbfrac35_natural_prior_s20260797   class_good  12034        11258   0.0405              0.2222         0.0704      0.6493               0.8779
hybrid_v114_ptbfrac35_natural_prior_s20260797 class_medium   7370         7370   0.0177              0.1647         0.0443      0.6689               0.8247
hybrid_v114_ptbfrac35_natural_prior_s20260797    class_bad   1901         1901   0.0092              0.0641         0.0466      0.6963               0.9458
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0019                     0.0670                      0.7956
      good          0.0011                     0.0467                      0.9059
    medium          0.0009                     0.0302                      0.8719
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0906                     0.5424                      0.7143
      good          0.0683                     0.3373                      0.7710
    medium          0.0516                     0.3017                      0.8070
```

## Candidate Diversity Audit
```
                                          tag class_name                        subtype    n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
hybrid_v114_ptbfrac35_natural_prior_s20260797        bad    bad_baseline_wander_lowfreq   62      1.0000                   0.0161                   0.9839    0.6129    0.3548
hybrid_v114_ptbfrac35_natural_prior_s20260797        bad     bad_contact_reset_flatline  188      1.0000                   0.0106                   0.8457    0.5798    0.3511
hybrid_v114_ptbfrac35_natural_prior_s20260797        bad         bad_dense_right_island  782      1.0000                   0.0026                   1.0000    0.2685    0.3504
hybrid_v114_ptbfrac35_natural_prior_s20260797        bad bad_detector_template_disagree  436      1.0000                   0.0046                   1.0000    0.4220    0.3509
hybrid_v114_ptbfrac35_natural_prior_s20260797        bad      bad_highfreq_detail_noise   55      1.0000                   0.0182                   1.0000    0.6545    0.3455
hybrid_v114_ptbfrac35_natural_prior_s20260797        bad         bad_low_qrs_visibility   38      1.0000                   0.0263                   0.9474    0.6579    0.3421
hybrid_v114_ptbfrac35_natural_prior_s20260797        bad             bad_other_boundary  340      1.0000                   0.0059                   1.0000    0.4529    0.3500
hybrid_v114_ptbfrac35_natural_prior_s20260797       good                good_clean_core 2537      1.0000                   0.0016                   0.5972    0.0438    0.3500
hybrid_v114_ptbfrac35_natural_prior_s20260797       good      good_hard_baseline_lowqrs 2830      1.0000                   0.0014                   0.6113    0.0770    0.3498
hybrid_v114_ptbfrac35_natural_prior_s20260797       good       good_isolated_low_purity  791      1.0000                   0.0025                   0.6473    0.2314    0.3502
hybrid_v114_ptbfrac35_natural_prior_s20260797       good     good_mild_artifact_outlier  802      1.0000                   0.0025                   0.4751    0.2157    0.3504
hybrid_v114_ptbfrac35_natural_prior_s20260797       good          good_overlap_boundary 4298      1.0000                   0.0009                   0.4288    0.0503    0.2327
hybrid_v114_ptbfrac35_natural_prior_s20260797     medium              medium_clean_core  708      1.0000                   0.0028                   0.4237    0.2867    0.3503
hybrid_v114_ptbfrac35_natural_prior_s20260797     medium    medium_hard_baseline_lowqrs  650      1.0000                   0.0031                   0.6092    0.2769    0.3492
hybrid_v114_ptbfrac35_natural_prior_s20260797     medium         medium_isolated_lowqrs 1417      1.0000                   0.0014                   0.8589    0.1694    0.3500
hybrid_v114_ptbfrac35_natural_prior_s20260797     medium medium_outlier_or_bad_boundary  934      1.0000                   0.0032                   0.4133    0.2238    0.3501
hybrid_v114_ptbfrac35_natural_prior_s20260797     medium        medium_overlap_boundary 1552      1.0000                   0.0019                   0.3634    0.1695    0.3499
hybrid_v114_ptbfrac35_natural_prior_s20260797     medium      medium_visible_qrs_detail 2109      1.0000                   0.0014                   0.3826    0.1266    0.3499
```

## Files
- `hybrid_v114_ptbfrac35_natural_prior_s20260797_distribution_metrics.csv`
- `hybrid_v114_ptbfrac35_natural_prior_s20260797_class_subtype_median_summary.csv`
- `hybrid_v114_ptbfrac35_natural_prior_s20260797_global_distribution_metrics.csv`
- `hybrid_v114_ptbfrac35_natural_prior_s20260797_quality_delta_mmd.csv`
- `hybrid_v114_ptbfrac35_natural_prior_s20260797_style_mmd.csv`
- `hybrid_v114_ptbfrac35_natural_prior_s20260797_subject_balanced_mmd.csv`
- `hybrid_v114_ptbfrac35_natural_prior_s20260797_candidate_weight_audit.csv`
- `hybrid_v114_ptbfrac35_natural_prior_s20260797_shared_pca.png`
- `hybrid_v114_ptbfrac35_natural_prior_s20260797_key_feature_cdf_overlay.png`
- `hybrid_v114_ptbfrac35_natural_prior_s20260797_quality_delta_cdf_overlay.png`
- `hybrid_v114_ptbfrac35_natural_prior_s20260797_rbf_mmd_heatmap.png`