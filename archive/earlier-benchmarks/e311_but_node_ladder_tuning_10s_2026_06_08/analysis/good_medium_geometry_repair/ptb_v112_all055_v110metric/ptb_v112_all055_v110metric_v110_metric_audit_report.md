# ptb_v112_all055_v110metric V110-Metric Distribution Audit

This report intentionally uses the same metric contract as v110:

- v81/v110 47-feature extractor and `MATCH_FEATURES`;
- BUT train+val robust median/IQR normalization per subtype/scope;
- RBF-MMD, sliced-Wasserstein, quantile CDF loss, domain AUC, PCA density overlap;
- subtype-level table as the primary comparison口径.

## Counts
```json
{
  "but_protocol": "E:\\GPTProject2\\ecg_keep_20260528_172844\\outputs_archive\\external_benchmarks\\e311_but_node_ladder_tuning_10s_2026_06_08\\analysis\\good_medium_geometry_repair\\clean_but_protocols\\margin_ge_5s_keep_outlier_drop_mediumlike_bad_seed20260623_v37subtype_fixed",
  "ptb_protocol": "E:\\GPTProject2\\ecg_keep_20260528_172844\\outputs_archive\\external_benchmarks\\e311_but_node_ladder_tuning_10s_2026_06_08\\analysis\\good_medium_geometry_repair\\clean_but_protocols\\ptb_v112_gm_buffered_large_hybrid_s20260741",
  "filter": "all055",
  "ptb_rows_before_filter": 12074,
  "ptb_rows_after_filter": 11644,
  "but_rows": 26645,
  "but_class_counts": {
    "good": 15042,
    "medium": 9212,
    "bad": 2391
  },
  "ptb_class_counts": {
    "bad": 6000,
    "medium": 3029,
    "good": 2615
  }
}
```

## Class Summary: Subtype-Median V110口径
```
class_name  subtype_rows  but_n  ptb_n  rbf_mmd_median  rbf_mmd_mean  sliced_wasserstein_median  quantile_loss_median  domain_auc_median  pca_density_overlap_median  pca_density_overlap_mean                        tag
       bad             7   1901   6000          1.3327        0.9866                     9.5150                6.2422             1.0000                      0.0000                    0.0690 ptb_v112_all055_v110metric
      good             5  12034   2615          0.3885        0.3950                     1.0558                0.9761             1.0000                      0.2686                    0.2571 ptb_v112_all055_v110metric
    medium             6   7370   3029          0.2455        0.2904                     0.6423                0.5407             1.0000                      0.3524                    0.3382 ptb_v112_all055_v110metric
```

## Whole/Class Global Metric
This is the new supplement requested by the user. It is not a replacement for the v110 subtype-median口径.
```
                       tag        scope  but_n  ptb_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  pca_density_overlap
ptb_v112_all055_v110metric   all_labels  21305  11644   0.2622              0.6917         0.6156      1.0000               0.3031
ptb_v112_all055_v110metric   class_good  12034   2615   0.3398              0.6454         0.6199      1.0000               0.3807
ptb_v112_all055_v110metric class_medium   7370   3029   0.2395              0.4639         0.4685      1.0000               0.4015
ptb_v112_all055_v110metric    class_bad   1901   6000   0.5186              0.7347         0.6112      1.0000               0.0382
```

## Files
- `ptb_v112_all055_v110metric_distribution_metrics.csv`
- `ptb_v112_all055_v110metric_class_subtype_median_summary.csv`
- `ptb_v112_all055_v110metric_global_distribution_metrics.csv`
- `ptb_v112_all055_v110metric_shared_pca.png`
- `ptb_v112_all055_v110metric_key_feature_cdf_overlay.png`
- `ptb_v112_all055_v110metric_rbf_mmd_heatmap.png`
- `ptb_v112_all055_v110metric_feature_median_gap.csv`