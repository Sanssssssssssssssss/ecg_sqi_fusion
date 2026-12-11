# v115 Set-Level SMC Report

Selection optimizes a class-level set objective instead of subtype quota or row-distance-only scoring.

See `set_level_objective_trace.csv`, `v110_distribution_metrics.csv`, and shared PCA output.

                                    tag        scope  but_n  synthetic_n  rbf_mmd  sliced_wasserstein  quantile_loss  domain_auc  sym_domain_auc  pca_density_overlap
ptb_v115_cleanonly_regime_bad_s20260841   all_labels  21305          900   0.2777              0.4911         0.5466      1.0000          1.0000               0.2529
ptb_v115_cleanonly_regime_bad_s20260841   class_good  12034          300   0.3574              0.6845         0.5791      1.0000          1.0000               0.4133
ptb_v115_cleanonly_regime_bad_s20260841 class_medium   7370          300   0.2941              0.6755         0.6927      1.0000          1.0000               0.3784
ptb_v115_cleanonly_regime_bad_s20260841    class_bad   1901          300   0.6927              1.2880         1.0881      1.0000          1.0000               0.0077
