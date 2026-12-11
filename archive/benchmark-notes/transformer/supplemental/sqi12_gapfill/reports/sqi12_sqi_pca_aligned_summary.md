# SQI12 Aligned SQI-PCA Summary

Figure: `E:\GPTProject2\ecg\outputs\transformer\supplemental\sqi12_gapfill\figures\sqi12_ours_vs_paper_em_ma_sqi_pca_aligned.png`

PCA variance: PC1=52.12%, PC2=12.76%

## Counts

| dataset | group | n |
| --- | --- | --- |
| ours | original_acceptable | 773 |
| ours | original_unacceptable | 225 |
| ours | synthesis | 383 |
| paper_full_rerun | original_acceptable | 773 |
| paper_full_rerun | original_unacceptable | 225 |
| paper_full_rerun | synthetic_em | 274 |
| paper_full_rerun | synthetic_ma | 274 |

## Candidate Types

| candidate_type | n |
| --- | --- |
| original_seta | 998 |
| ptb12_morph | 211 |
| seta_native_morph | 153 |
| noise_style | 19 |

## 84-SQI Fit Metrics

| comparison | n_a | n_b | mmd_rbf_biased | swd_256 | mean_ks_cdf_gap | domain_auc_5fold_logreg |
| --- | --- | --- | --- | --- | --- | --- |
| ours_unacceptable_original_vs_synthesis | 225 | 383 | 0.1599 | 0.9209 | 0.3657 | 0.9189 |
| paper_original_unacceptable_vs_em | 225 | 274 | 0.3763 | 1.3099 | 0.5895 | 0.9759 |
| paper_original_unacceptable_vs_ma | 225 | 274 | 0.3988 | 1.2618 | 0.6264 | 0.9924 |
| paper_original_unacceptable_vs_all_synthetic | 225 | 548 | 0.3245 | 1.1742 | 0.5583 | 0.9811 |

## Model Table

| setting | model | kind | acc | macro_f1 | auc | sensitivity | specificity | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict original test | ptb55_bw125_aux006_lr15_s0 | Conformer single | 0.9329 | 0.8982 | 0.9117 | 0.9741 | 0.7879 | 26.0000 | 7.0000 | 3.0000 | 113.0000 |
| strict original test | E31 seed ensemble | Conformer ensemble | 0.9463 | 0.9144 | 0.9117 | 1.0000 | 0.7576 | 25.0000 | 8.0000 | 0.0000 | 116.0000 |
| strict original test | SVM selected5 | SQI baseline | 0.9060 | nan | 0.9177 | 1.0000 | 0.5758 | nan | nan | nan | nan |
| strict original test | SVM all 84-SQI | SQI baseline | 0.9128 | nan | 0.9195 | nan | nan | nan | nan | nan | nan |
| strict original test | LM-MLP 84-SQI | SQI baseline | 0.8993 | nan | 0.8459 | 0.9655 | 0.6667 | 22.0000 | 11.0000 | 4.0000 | 112.0000 |
| paper-balanced full rerun | LM-MLP 84-SQI | SQI baseline | 0.9048 | nan | 0.9650 | 0.8879 | 0.9217 | 106.0000 | 9.0000 | 13.0000 | 103.0000 |
| paper-balanced full rerun | SVM selected5 | SQI baseline | 0.9394 | nan | 0.9615 | 0.9655 | 0.9130 | nan | nan | nan | nan |
| paper-balanced full rerun | SVM all 84-SQI | SQI baseline | 0.9394 | nan | 0.9809 | nan | nan | nan | nan | nan | nan |