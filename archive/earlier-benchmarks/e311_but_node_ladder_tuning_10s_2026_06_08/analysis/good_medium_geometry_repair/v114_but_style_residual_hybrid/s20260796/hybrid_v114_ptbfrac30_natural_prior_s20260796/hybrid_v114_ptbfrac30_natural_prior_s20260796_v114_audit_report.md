# hybrid_v114_ptbfrac30_natural_prior_s20260796 BUT-Style Residual Hybrid Audit

v114 is a fresh generator line. It does not call the v113 selector/generator.
BUT train+val is used as acquisition/style/artifact teacher; BUT test is excluded from generation and selection.

## V110 Subtype-Median Summary
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                                           tag
       bad             7   1901   1901          0.0440        0.0396                     0.2965                0.1734             0.5682                      0.7765                    0.7712 hybrid_v114_ptbfrac30_natural_prior_s20260796
      good             5  12034  11512          0.0253        0.0298                     0.1980                0.0748             0.5991                      0.8439                    0.8585 hybrid_v114_ptbfrac30_natural_prior_s20260796
    medium             6   7370   7370          0.0197        0.0238                     0.1699                0.0925             0.6072                      0.8490                    0.8396 hybrid_v114_ptbfrac30_natural_prior_s20260796
```

## Global MMD Supplement
```
                                          tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
hybrid_v114_ptbfrac30_natural_prior_s20260796   all_labels  21305        20783   0.0167              0.1288         0.0315      0.6661               0.8684
hybrid_v114_ptbfrac30_natural_prior_s20260796   class_good  12034        11512   0.0190              0.1712         0.0666      0.6471               0.8909
hybrid_v114_ptbfrac30_natural_prior_s20260796 class_medium   7370         7370   0.0215              0.1413         0.0385      0.6519               0.8497
hybrid_v114_ptbfrac30_natural_prior_s20260796    class_bad   1901         1901   0.0078              0.0815         0.0367      0.6671               0.9485
```

## Quality-Delta View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0018                     0.0522                      0.8367
      good          0.0011                     0.0374                      0.9090
    medium          0.0007                     0.0345                      0.8829
```

## Style View
```
class_name  rbf_mmd_median  sliced_wasserstein_median  pca_density_overlap_median
       bad          0.0633                     0.4582                      0.7524
      good          0.0460                     0.3294                      0.7960
    medium          0.0377                     0.2631                      0.8275
```

## Candidate Diversity Audit
```
                                          tag class_name                        subtype    n  ess_over_n  top_base_waveform_share  top_donor_subject_share  d1_share  d2_share
hybrid_v114_ptbfrac30_natural_prior_s20260796        bad    bad_baseline_wander_lowfreq   62      1.0000                   0.0161                   0.9516    0.6613    0.3065
hybrid_v114_ptbfrac30_natural_prior_s20260796        bad     bad_contact_reset_flatline  188      1.0000                   0.0053                   0.8191    0.6064    0.2979
hybrid_v114_ptbfrac30_natural_prior_s20260796        bad         bad_dense_right_island  782      1.0000                   0.0038                   1.0000    0.2916    0.3005
hybrid_v114_ptbfrac30_natural_prior_s20260796        bad bad_detector_template_disagree  436      1.0000                   0.0046                   1.0000    0.4358    0.3005
hybrid_v114_ptbfrac30_natural_prior_s20260796        bad      bad_highfreq_detail_noise   55      1.0000                   0.0182                   1.0000    0.6909    0.2909
hybrid_v114_ptbfrac30_natural_prior_s20260796        bad         bad_low_qrs_visibility   38      1.0000                   0.0263                   0.9737    0.6842    0.2895
hybrid_v114_ptbfrac30_natural_prior_s20260796        bad             bad_other_boundary  340      1.0000                   0.0059                   1.0000    0.4971    0.3000
hybrid_v114_ptbfrac30_natural_prior_s20260796       good                good_clean_core 2537      1.0000                   0.0012                   0.5995    0.0426    0.3000
hybrid_v114_ptbfrac30_natural_prior_s20260796       good      good_hard_baseline_lowqrs 2830      1.0000                   0.0011                   0.6187    0.0823    0.3000
hybrid_v114_ptbfrac30_natural_prior_s20260796       good       good_isolated_low_purity  791      1.0000                   0.0025                   0.6220    0.2440    0.2996
hybrid_v114_ptbfrac30_natural_prior_s20260796       good     good_mild_artifact_outlier  802      1.0000                   0.0025                   0.4576    0.2232    0.3005
hybrid_v114_ptbfrac30_natural_prior_s20260796       good          good_overlap_boundary 4552      1.0000                   0.0011                   0.4306    0.0532    0.2197
hybrid_v114_ptbfrac30_natural_prior_s20260796     medium              medium_clean_core  708      1.0000                   0.0028                   0.4520    0.3051    0.2994
hybrid_v114_ptbfrac30_natural_prior_s20260796     medium    medium_hard_baseline_lowqrs  650      1.0000                   0.0046                   0.6046    0.3077    0.3000
hybrid_v114_ptbfrac30_natural_prior_s20260796     medium         medium_isolated_lowqrs 1417      1.0000                   0.0014                   0.8532    0.1927    0.2999
hybrid_v114_ptbfrac30_natural_prior_s20260796     medium medium_outlier_or_bad_boundary  934      1.0000                   0.0032                   0.4293    0.2655    0.2998
hybrid_v114_ptbfrac30_natural_prior_s20260796     medium        medium_overlap_boundary 1552      1.0000                   0.0019                   0.3692    0.1682    0.3003
hybrid_v114_ptbfrac30_natural_prior_s20260796     medium      medium_visible_qrs_detail 2109      1.0000                   0.0014                   0.3732    0.1366    0.3001
```

## Files
- `hybrid_v114_ptbfrac30_natural_prior_s20260796_distribution_metrics.csv`
- `hybrid_v114_ptbfrac30_natural_prior_s20260796_class_subtype_median_summary.csv`
- `hybrid_v114_ptbfrac30_natural_prior_s20260796_global_distribution_metrics.csv`
- `hybrid_v114_ptbfrac30_natural_prior_s20260796_quality_delta_mmd.csv`
- `hybrid_v114_ptbfrac30_natural_prior_s20260796_style_mmd.csv`
- `hybrid_v114_ptbfrac30_natural_prior_s20260796_subject_balanced_mmd.csv`
- `hybrid_v114_ptbfrac30_natural_prior_s20260796_candidate_weight_audit.csv`
- `hybrid_v114_ptbfrac30_natural_prior_s20260796_shared_pca.png`
- `hybrid_v114_ptbfrac30_natural_prior_s20260796_key_feature_cdf_overlay.png`
- `hybrid_v114_ptbfrac30_natural_prior_s20260796_quality_delta_cdf_overlay.png`
- `hybrid_v114_ptbfrac30_natural_prior_s20260796_rbf_mmd_heatmap.png`