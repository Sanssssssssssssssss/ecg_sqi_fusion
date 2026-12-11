# v115 Set-Level SMC Report

Selection optimizes a class-level set objective instead of subtype quota or row-distance-only scoring.

See `set_level_objective_trace.csv`, `v110_distribution_metrics.csv`, and shared PCA output.

                                    tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  sym_domain_auc  pca_density_overlap
ptb_v115_cleanonly_regime_bad_s20260843   all_labels  21305          900   0.2681              0.5723         0.5523      1.0000          1.0000               0.2396
ptb_v115_cleanonly_regime_bad_s20260843   class_good  12034          300   0.3611              0.7016         0.5923      1.0000          1.0000               0.4213
ptb_v115_cleanonly_regime_bad_s20260843 class_medium   7370          300   0.2914              0.6637         0.6960      1.0000          1.0000               0.3895
ptb_v115_cleanonly_regime_bad_s20260843    class_bad   1901          300   0.6734              1.3775         1.0813      1.0000          1.0000               0.0071
