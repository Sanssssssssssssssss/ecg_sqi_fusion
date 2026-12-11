# v115 Set-Level SMC Report

Selection optimizes a class-level set objective instead of subtype quota or row-distance-only scoring.

See `set_level_objective_trace.csv`, `v110_distribution_metrics.csv`, and shared PCA output.

                                    tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  sym_domain_auc  pca_density_overlap
ptb_v115_cleanonly_regime_bad_s20260842   all_labels  21305          900   0.2724              0.5857         0.5503      1.0000          1.0000               0.2442
ptb_v115_cleanonly_regime_bad_s20260842   class_good  12034          300   0.3428              0.6519         0.5816      1.0000          1.0000               0.3832
ptb_v115_cleanonly_regime_bad_s20260842 class_medium   7370          300   0.2953              0.7077         0.6986      1.0000          1.0000               0.3343
ptb_v115_cleanonly_regime_bad_s20260842    class_bad   1901          300   0.6741              1.3298         1.0920      1.0000          1.0000               0.0077
