# hybrid_v114_ptbfrac20_natural_prior_s20260795 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                           tag
       bad             7   1901   1901          0.0202        0.0193                     0.2086                0.1309             0.5526                      0.8375                    0.8311 hybrid_v114_ptbfrac20_natural_prior_s20260795
      good             5  12034  12019          0.0155        0.0163                     0.1414                0.0771             0.5816                      0.8831                    0.8928 hybrid_v114_ptbfrac20_natural_prior_s20260795
    medium             6   7370   7370          0.0094        0.0107                     0.1127                0.0660             0.5419                      0.8798                    0.8777 hybrid_v114_ptbfrac20_natural_prior_s20260795
```

## Global MMD Supplement
```
                                          tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
hybrid_v114_ptbfrac20_natural_prior_s20260795   all_labels  21305        21290   0.0108              0.1380         0.0241      0.6123               0.9081
hybrid_v114_ptbfrac20_natural_prior_s20260795   class_good  12034        12019   0.0129              0.1479         0.0490      0.5765               0.9202
hybrid_v114_ptbfrac20_natural_prior_s20260795 class_medium   7370         7370   0.0076              0.0890         0.0295      0.5973               0.8942
hybrid_v114_ptbfrac20_natural_prior_s20260795    class_bad   1901         1901   0.0048              0.0628         0.0267      0.5470               0.9627
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0014                     0.0506                      0.8739
      good          0.0013                     0.0409                      0.9311
    medium          0.0008                     0.0269                      0.9097
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0294                     0.2789                      0.8190
      good          0.0270                     0.2097                      0.8604
    medium          0.0171                     0.1803                      0.8742
```

## Candidate Diversity Audit
```
                                          tag class_name                        subtype    n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
hybrid_v114_ptbfrac20_natural_prior_s20260795        bad    bad_baseline_wander_lowfreq   62      1.0000                   0.0161                   0.9355    0.7581    0.1935
hybrid_v114_ptbfrac20_natural_prior_s20260795        bad     bad_contact_reset_flatline  188      1.0000                   0.0053                   0.8245    0.6862    0.2021
hybrid_v114_ptbfrac20_natural_prior_s20260795        bad         bad_dense_right_island  782      1.0000                   0.0026                   1.0000    0.3465    0.1995
hybrid_v114_ptbfrac20_natural_prior_s20260795        bad bad_detector_template_disagree  436      1.0000                   0.0046                   1.0000    0.5161    0.1995
hybrid_v114_ptbfrac20_natural_prior_s20260795        bad      bad_highfreq_detail_noise   55      1.0000                   0.0364                   1.0000    0.7818    0.2000
hybrid_v114_ptbfrac20_natural_prior_s20260795        bad         bad_low_qrs_visibility   38      1.0000                   0.0263                   0.9737    0.7632    0.2105
hybrid_v114_ptbfrac20_natural_prior_s20260795        bad             bad_other_boundary  340      1.0000                   0.0059                   1.0000    0.5559    0.2000
hybrid_v114_ptbfrac20_natural_prior_s20260795       good                good_clean_core 2537      1.0000                   0.0008                   0.6047    0.0512    0.1998
hybrid_v114_ptbfrac20_natural_prior_s20260795       good      good_hard_baseline_lowqrs 2830      1.0000                   0.0007                   0.6032    0.0961    0.2000
hybrid_v114_ptbfrac20_natural_prior_s20260795       good       good_isolated_low_purity  791      1.0000                   0.0025                   0.6334    0.2845    0.1997
hybrid_v114_ptbfrac20_natural_prior_s20260795       good     good_mild_artifact_outlier  802      1.0000                   0.0025                   0.4539    0.2581    0.1995
hybrid_v114_ptbfrac20_natural_prior_s20260795       good          good_overlap_boundary 5059      1.0000                   0.0010                   0.4311    0.0534    0.1977
hybrid_v114_ptbfrac20_natural_prior_s20260795     medium              medium_clean_core  708      1.0000                   0.0028                   0.4379    0.3531    0.2006
hybrid_v114_ptbfrac20_natural_prior_s20260795     medium    medium_hard_baseline_lowqrs  650      1.0000                   0.0031                   0.6154    0.3569    0.2000
hybrid_v114_ptbfrac20_natural_prior_s20260795     medium         medium_isolated_lowqrs 1417      1.0000                   0.0014                   0.8433    0.2117    0.1997
hybrid_v114_ptbfrac20_natural_prior_s20260795     medium medium_outlier_or_bad_boundary  934      1.0000                   0.0021                   0.4111    0.2987    0.2002
hybrid_v114_ptbfrac20_natural_prior_s20260795     medium        medium_overlap_boundary 1552      1.0000                   0.0013                   0.3692    0.1991    0.1997
hybrid_v114_ptbfrac20_natural_prior_s20260795     medium      medium_visible_qrs_detail 2109      1.0000                   0.0009                   0.3907    0.1565    0.2001
```

## Files
- `hybrid_v114_ptbfrac20_natural_prior_s20260795_distribution_metrics.csv`
- `hybrid_v114_ptbfrac20_natural_prior_s20260795_class_subtype_median_summary.csv`
- `hybrid_v114_ptbfrac20_natural_prior_s20260795_global_distribution_metrics.csv`
- `hybrid_v114_ptbfrac20_natural_prior_s20260795_quality_delta_mmd.csv`
- `hybrid_v114_ptbfrac20_natural_prior_s20260795_style_mmd.csv`
- `hybrid_v114_ptbfrac20_natural_prior_s20260795_subject_balanced_mmd.csv`
- `hybrid_v114_ptbfrac20_natural_prior_s20260795_candidate_weight_audit.csv`
- `hybrid_v114_ptbfrac20_natural_prior_s20260795_shared_pca.png`
- `hybrid_v114_ptbfrac20_natural_prior_s20260795_key_feature_cdf_overlay.png`
- `hybrid_v114_ptbfrac20_natural_prior_s20260795_quality_delta_cdf_overlay.png`
- `hybrid_v114_ptbfrac20_natural_prior_s20260795_rbf_mmd_heatmap.png`