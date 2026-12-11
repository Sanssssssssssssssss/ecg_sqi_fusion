# v115 Set-Level SMC Report

Selection optimizes a class-level set objective instead of subtype quota or row-distance-only scoring.

See `set_level_objective_trace.csv`, `v110_distribution_metrics.csv`, and shared PCA output.

                                    tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  sym_domain_auc  pca_density_overlap
ptb_v115_cleanonly_regime_bad_s20260840   all_labels  21305           60   0.2956              0.6229         0.5702      1.0000          1.0000               0.1310
ptb_v115_cleanonly_regime_bad_s20260840   class_good  12034           20   0.3582              0.7929         0.6157      1.0000          1.0000               0.0665
ptb_v115_cleanonly_regime_bad_s20260840 class_medium   7370           20   0.3380              0.8626         0.6670      1.0000          1.0000               0.0889
ptb_v115_cleanonly_regime_bad_s20260840    class_bad   1901           20   0.5029              2.1175         1.0446      1.0000          1.0000               0.0005
