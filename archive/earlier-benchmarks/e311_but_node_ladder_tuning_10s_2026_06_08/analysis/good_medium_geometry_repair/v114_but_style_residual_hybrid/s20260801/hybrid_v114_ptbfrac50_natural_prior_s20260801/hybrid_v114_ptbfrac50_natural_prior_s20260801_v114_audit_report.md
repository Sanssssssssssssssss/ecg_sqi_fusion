# hybrid_v114_ptbfrac50_natural_prior_s20260801 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                           tag
       bad             7   1901   1901          0.1276        0.1167                     0.5078                0.2166             0.7091                      0.6702                    0.6505 hybrid_v114_ptbfrac50_natural_prior_s20260801
      good             5  12034   9814          0.0664        0.0722                     0.2629                0.1027             0.7130                      0.7771                    0.7996 hybrid_v114_ptbfrac50_natural_prior_s20260801
    medium             6   7370   7316          0.0555        0.0665                     0.2638                0.1104             0.7297                      0.7856                    0.7747 hybrid_v114_ptbfrac50_natural_prior_s20260801
```

## Global MMD Supplement
```
                                          tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
hybrid_v114_ptbfrac50_natural_prior_s20260801   all_labels  21305        19031   0.0333              0.2030         0.0638      0.7200               0.7923
hybrid_v114_ptbfrac50_natural_prior_s20260801   class_good  12034         9814   0.0437              0.2826         0.0730      0.6910               0.8474
hybrid_v114_ptbfrac50_natural_prior_s20260801 class_medium   7370         7316   0.0417              0.2145         0.0594      0.7361               0.7586
hybrid_v114_ptbfrac50_natural_prior_s20260801    class_bad   1901         1901   0.0181              0.1010         0.0592      0.7412               0.9248
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0037                     0.0639                      0.7949
      good          0.0015                     0.0451                      0.8757
    medium          0.0009                     0.0376                      0.8604
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.1907                     0.7412                      0.5774
      good          0.1120                     0.4737                      0.7225
    medium          0.1060                     0.4145                      0.7493
```

## Candidate Diversity Audit
```
                                          tag class_name                        subtype    n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
hybrid_v114_ptbfrac50_natural_prior_s20260801        bad    bad_baseline_wander_lowfreq   62      1.0000                   0.0161                   0.9516    0.4677    0.5000
hybrid_v114_ptbfrac50_natural_prior_s20260801        bad     bad_contact_reset_flatline  188      1.0000                   0.0106                   0.8351    0.4521    0.5000
hybrid_v114_ptbfrac50_natural_prior_s20260801        bad         bad_dense_right_island  782      1.0000                   0.0038                   1.0000    0.2097    0.5000
hybrid_v114_ptbfrac50_natural_prior_s20260801        bad bad_detector_template_disagree  436      1.0000                   0.0069                   1.0000    0.3119    0.5000
hybrid_v114_ptbfrac50_natural_prior_s20260801        bad      bad_highfreq_detail_noise   55      1.0000                   0.0182                   1.0000    0.4727    0.5091
hybrid_v114_ptbfrac50_natural_prior_s20260801        bad         bad_low_qrs_visibility   38      1.0000                   0.0263                   0.9737    0.5000    0.5000
hybrid_v114_ptbfrac50_natural_prior_s20260801        bad             bad_other_boundary  340      1.0000                   0.0059                   1.0000    0.3559    0.5000
hybrid_v114_ptbfrac50_natural_prior_s20260801       good                good_clean_core 2269      1.0000                   0.0018                   0.6033    0.0357    0.4407
hybrid_v114_ptbfrac50_natural_prior_s20260801       good      good_hard_baseline_lowqrs 2415      1.0000                   0.0017                   0.6062    0.0700    0.4141
hybrid_v114_ptbfrac50_natural_prior_s20260801       good       good_isolated_low_purity  791      1.0000                   0.0025                   0.6359    0.1808    0.5006
hybrid_v114_ptbfrac50_natural_prior_s20260801       good     good_mild_artifact_outlier  802      1.0000                   0.0025                   0.4825    0.1596    0.5000
hybrid_v114_ptbfrac50_natural_prior_s20260801       good          good_overlap_boundary 3537      1.0000                   0.0014                   0.4264    0.0486    0.2827
hybrid_v114_ptbfrac50_natural_prior_s20260801     medium              medium_clean_core  708      1.0000                   0.0028                   0.4393    0.2119    0.5000
hybrid_v114_ptbfrac50_natural_prior_s20260801     medium    medium_hard_baseline_lowqrs  650      1.0000                   0.0031                   0.5954    0.2323    0.5000
hybrid_v114_ptbfrac50_natural_prior_s20260801     medium         medium_isolated_lowqrs 1417      1.0000                   0.0014                   0.8553    0.1270    0.4996
hybrid_v114_ptbfrac50_natural_prior_s20260801     medium medium_outlier_or_bad_boundary  934      1.0000                   0.0021                   0.4336    0.1724    0.5000
hybrid_v114_ptbfrac50_natural_prior_s20260801     medium        medium_overlap_boundary 1552      1.0000                   0.0026                   0.3711    0.1308    0.5000
hybrid_v114_ptbfrac50_natural_prior_s20260801     medium      medium_visible_qrs_detail 2055      1.0000                   0.0015                   0.3869    0.0973    0.4866
```

## Files
- `hybrid_v114_ptbfrac50_natural_prior_s20260801_distribution_metrics.csv`
- `hybrid_v114_ptbfrac50_natural_prior_s20260801_class_subtype_median_summary.csv`
- `hybrid_v114_ptbfrac50_natural_prior_s20260801_global_distribution_metrics.csv`
- `hybrid_v114_ptbfrac50_natural_prior_s20260801_quality_delta_mmd.csv`
- `hybrid_v114_ptbfrac50_natural_prior_s20260801_style_mmd.csv`
- `hybrid_v114_ptbfrac50_natural_prior_s20260801_subject_balanced_mmd.csv`
- `hybrid_v114_ptbfrac50_natural_prior_s20260801_candidate_weight_audit.csv`
- `hybrid_v114_ptbfrac50_natural_prior_s20260801_shared_pca.png`
- `hybrid_v114_ptbfrac50_natural_prior_s20260801_key_feature_cdf_overlay.png`
- `hybrid_v114_ptbfrac50_natural_prior_s20260801_quality_delta_cdf_overlay.png`
- `hybrid_v114_ptbfrac50_natural_prior_s20260801_rbf_mmd_heatmap.png`