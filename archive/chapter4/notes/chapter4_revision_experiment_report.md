# Chapter 4 Revision Experiments

## Technical summary

The model tables below replace all earlier Set-A and BUT QDB result tables. Model results are read only from the frozen revised-SMC artifacts.

BUT QDB is reported as a within-dataset window-level evaluation. Validation and test contain native windows only; generated descendants enter training only.

## Model Results

### Set-A

All Set-A models use the same primary operating point: the poor-positive threshold that maximizes balanced accuracy on validation only; ties use the smallest threshold. The secondary point maximizes poor recall subject to validation acceptable specificity >=0.95. ROC-AUC and PR-AUC are threshold-free. Exact-count matrices use rows=true [acceptable, poor] and columns=predicted [acceptable, poor].

| model | result_scope | accuracy | ROC-AUC | PR-AUC | balanced_accuracy | acceptable_recall | native_poor_recall | exact_counts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full E31 | 3-seed probability ensemble | 0.9128 | 0.8809 | 0.8577 | 0.8572 | 0.9569 | 0.7576 | [[111,5],[8,25]] |
| Plain CNN | 3-seed probability ensemble | 0.8725 | 0.8681 | 0.7470 | 0.8097 | 0.9224 | 0.6970 | [[107,9],[10,23]] |
| Matched 1D ResNet | 3-seed probability ensemble | 0.8658 | 0.8751 | 0.7549 | 0.7620 | 0.9483 | 0.5758 | [[110,6],[14,19]] |
| Selected-five RBF-SVM | deterministic | 0.8926 | 0.9237 | 0.8484 | 0.7901 | 0.9741 | 0.6061 | [[113,3],[13,20]] |
| 84-SQI LM-MLP | deterministic | 0.8591 | 0.9036 | 0.7884 | 0.8011 | 0.9052 | 0.6970 | [[105,11],[10,23]] |

All five rows use the same 149-record exact-30 test set and the same validation-only operating-point rule. CNN and ResNet are post-hoc exploratory system diagnostics; because Full E31 also uses auxiliary supervision, these rows do not isolate an attention-only causal effect.

Full E31 three-seed variability:

| seed | accuracy | ROC-AUC | PR-AUC | balanced_accuracy | acceptable_recall | native_poor_recall | exact_counts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20260876 | 0.9060 | 0.8882 | 0.8525 | 0.8312 | 0.9655 | 0.6970 | [[112,4],[10,23]] |
| 20260877 | 0.9262 | 0.8817 | 0.8666 | 0.8659 | 0.9741 | 0.7576 | [[113,3],[8,25]] |
| 20260878 | 0.9060 | 0.8890 | 0.8559 | 0.8638 | 0.9397 | 0.7879 | [[109,7],[7,26]] |

Full E31 seed mean +/- SD: accuracy=0.9128 +/- 0.0116; ROC-AUC=0.8863 +/- 0.0040; PR-AUC=0.8583 +/- 0.0073; balanced_accuracy=0.8536 +/- 0.0194; acceptable_recall=0.9598 +/- 0.0179; native-poor recall=0.7475 +/- 0.0463.

Secondary operating point (the 0.95 specificity constraint is imposed on validation, not on test):

| model | validation_threshold | test_native_poor_recall |
| --- | --- | --- |
| Full E31 ensemble | 0.7732 | 0.6061 |
| Selected-five RBF-SVM | 0.5592 | 0.6970 |
| 84-SQI LM-MLP | 0.7023 | 0.6970 |

Paired record bootstrap (2,000 repeats) and exact McNemar comparisons:

| comparison | metric | delta | ci_low | ci_high | left_only_correct | right_only_correct | mcnemar_exact_p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e31-minus-selected5_svm | accuracy | 0.0201 | -0.0268 | 0.0671 | 9 | 6 | 0.6072 |
| e31-minus-selected5_svm | balanced_accuracy | 0.0671 | -0.0077 | 0.1459 | 9 | 6 | 0.6072 |
| e31-minus-selected5_svm | acceptable_recall | -0.0172 | -0.0684 | 0.0281 | 9 | 6 | 0.6072 |
| e31-minus-selected5_svm | poor_recall | 0.1515 | 0.0000 | 0.3078 | 9 | 6 | 0.6072 |
| e31-minus-selected5_svm | poor_auc | -0.0428 | -0.1371 | 0.0471 | 9 | 6 | 0.6072 |
| e31-minus-selected5_svm | poor_auprc | 0.0093 | -0.0970 | 0.1219 | 9 | 6 | 0.6072 |
| e31-minus-lm_mlp | accuracy | 0.0537 | -0.0067 | 0.1208 | 15 | 7 | 0.1338 |
| e31-minus-lm_mlp | balanced_accuracy | 0.0562 | -0.0439 | 0.1550 | 15 | 7 | 0.1338 |
| e31-minus-lm_mlp | acceptable_recall | 0.0517 | -0.0083 | 0.1148 | 15 | 7 | 0.1338 |
| e31-minus-lm_mlp | poor_recall | 0.0606 | -0.1250 | 0.2502 | 15 | 7 | 0.1338 |
| e31-minus-lm_mlp | poor_auc | -0.0227 | -0.1226 | 0.0626 | 15 | 7 | 0.1338 |
| e31-minus-lm_mlp | poor_auprc | 0.0693 | -0.0548 | 0.2023 | 15 | 7 | 0.1338 |

The E31-minus-SVM and E31-minus-MLP accuracy and balanced-accuracy intervals include zero; their exact McNemar p-values are 0.6072 and 0.1338. The point estimates are therefore descriptive rather than evidence of a statistically resolved model difference.

Fixed selected-five SQI RBF-SVM across the four Set-A training constructions:

| construction | accuracy | ROC-AUC | PR-AUC | balanced_accuracy | acceptable_recall | native_poor_recall | primary_validation_threshold | sp95_validation_threshold | poor_recall_at_sp95 | exact_counts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 0.8993 | 0.9062 | 0.8586 | 0.8378 | 0.9483 | 0.7273 | 0.1411 | 0.2190 | 0.6667 | [[110,6],[9,24]] |
| fixed_synthetic | 0.8926 | 0.9378 | 0.8239 | 0.8335 | 0.9397 | 0.7273 | 0.2811 | 0.5871 | 0.6364 | [[109,7],[9,24]] |
| random_draw | 0.8926 | 0.9206 | 0.8272 | 0.8118 | 0.9569 | 0.6667 | 0.6898 | 0.6193 | 0.6970 | [[111,5],[11,22]] |
| revised_smc_exact30 | 0.8926 | 0.9237 | 0.8484 | 0.7901 | 0.9741 | 0.6061 | 0.7240 | 0.5592 | 0.6970 | [[113,3],[13,20]] |

Under this fixed downstream classifier, revised SMC did not outperform Native or Matched random. Its accuracy was 0.8926, balanced accuracy 0.7901, and native-poor recall 0.6061, versus 0.8993/0.8378/0.7273 for Native and 0.8926/0.8118/0.6667 for Matched random. This experiment does not demonstrate an additional functional gain from SMC selection.

#### Post-hoc weighted-ensemble gate

| candidate_count | selected_weights | validation_equal_balanced_accuracy | validation_weighted_balanced_accuracy | validation_equal_acceptable_recall | validation_weighted_acceptable_recall | validation_equal_poor_recall | validation_weighted_poor_recall | gate_passed | test_equal_ROC-AUC | test_weighted_ROC-AUC | test_equal_PR-AUC | test_weighted_PR-AUC | eligible_to_replace_equal_weight |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 36 | [0.3,0.35,0.35] | 0.885903 | 0.885903 | 0.948276 | 0.948276 | 0.823529 | 0.823529 | False | 0.880878 | 0.879833 | 0.857737 | 0.857435 | False |

The validation-only grid contained 36 candidates and selected weights [0.30, 0.35, 0.35]. Validation balanced accuracy, acceptable recall, and poor recall were identical to equal weighting, so the improvement gate failed; test metrics were not used and test fields were not accessed during selection. After selection freeze, the exploratory test confusion and poor recall were also identical, while ROC-AUC and PR-AUC were slightly lower. The formal equal-weight E31 ensemble is therefore unchanged.

### BUT QDB

All BUT rows use the same frozen split and native-only validation/test windows. Corrected Full E31 and paired ResNet share seeds, but their loss weighting and learning-rate schedules differ, so the comparison is descriptive rather than a pure architecture ablation.
Corrected Full E31 and its paired ResNet use seeds 20260882--20260884. Class-only and raw-only use an earlier frozen seed/training contract and are reported separately as descriptive ablations.

Seed mean +/- SD is shown for deep models; deterministic SQI baselines are shown once:

| model | result_scope | accuracy | macro_f1 | balanced_accuracy | good_recall | medium_recall | bad_recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Global 7-SQI RBF-SVM | deterministic | 0.8578 | 0.8715 | 0.8723 | 0.9164 | 0.7310 | 0.9695 |
| Global 7-SQI LM-MLP | deterministic | 0.8691 | 0.8844 | 0.8789 | 0.9231 | 0.7563 | 0.9573 |
| Local-window SQI | deterministic | 0.8886 | 0.9040 | 0.8979 | 0.9164 | 0.8259 | 0.9512 |
| Matched 1D ResNet (paired seeds) | 3-seed mean +/- SD | 0.9355 +/- 0.0079 | 0.9466 +/- 0.0082 | 0.9495 +/- 0.0069 | 0.9329 +/- 0.0138 | 0.9256 +/- 0.0174 | 0.9898 +/- 0.0035 |
| Corrected Full E31 | 3-seed mean +/- SD | 0.9284 +/- 0.0049 | 0.9398 +/- 0.0025 | 0.9428 +/- 0.0017 | 0.9250 +/- 0.0141 | 0.9198 +/- 0.0087 | 0.9837 +/- 0.0035 |

Probability ensembles are reported separately with exact confusion matrices (rows/columns: good, medium, bad):

| model | result_scope | accuracy | macro_f1 | balanced_accuracy | good_recall | medium_recall | bad_recall | confusion_matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Global 7-SQI RBF-SVM | deterministic | 0.8578 | 0.8715 | 0.8723 | 0.9164 | 0.7310 | 0.9695 | [[965,88,0],[158,462,12],[0,5,159]] |
| Global 7-SQI LM-MLP | deterministic | 0.8691 | 0.8844 | 0.8789 | 0.9231 | 0.7563 | 0.9573 | [[972,80,1],[149,478,5],[0,7,157]] |
| Local-window SQI | deterministic | 0.8886 | 0.9040 | 0.8979 | 0.9164 | 0.8259 | 0.9512 | [[965,88,0],[108,522,2],[0,8,156]] |
| Matched 1D ResNet (paired seeds) | 3-seed probability ensemble | 0.9400 | 0.9492 | 0.9506 | 0.9383 | 0.9320 | 0.9817 | [[988,65,0],[41,589,2],[0,3,161]] |
| Corrected Full E31 | 3-seed probability ensemble | 0.9335 | 0.9452 | 0.9479 | 0.9288 | 0.9272 | 0.9878 | [[978,75,0],[44,586,2],[0,2,162]] |

Paired prediction statistics (2,000 subject-cluster bootstrap repeats; exact window-level McNemar):

| comparison | accuracy_delta | accuracy_ci_low | accuracy_ci_high | balanced_accuracy_delta | balanced_accuracy_ci_low | balanced_accuracy_ci_high | good_recall_delta | medium_recall_delta | bad_recall_delta | a_correct_b_wrong | a_wrong_b_correct | mcnemar_exact_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| corrected_full_e31_vs_paired_seeded_resnet | -0.0065 | -0.0192 | 0.0100 | -0.0027 | -0.0149 | 0.0162 | -0.0095 | -0.0047 | 0.0061 | 27 | 39 | 0.1753 |
| corrected_full_e31_vs_legacy_class_only_e31 | 0.0016 | -0.0086 | 0.0069 | 0.0037 | -0.0093 | 0.0533 | 0.0038 | -0.0047 | 0.0122 | 33 | 30 | 0.8013 |
| corrected_full_e31_vs_legacy_raw_only_e31 | 0.0076 | -0.0014 | 0.0140 | 0.0110 | 0.0034 | 0.0391 | -0.0095 | 0.0364 | 0.0061 | 49 | 35 | 0.1557 |
| local_sqi_vs_global_7sqi_rbf_svm | 0.0308 | -0.0028 | 0.0580 | 0.0255 | -0.0458 | 0.0731 | 0.0000 | 0.0949 | -0.0183 | 145 | 88 | 0.0002 |

Corrected Full E31 versus paired ResNet had an accuracy delta of -0.0065 with subject-cluster 95% CI [-0.0192, 0.0100] and McNemar p=0.1753; the interval crosses zero. Local-window versus Global SQI had a significant window-level McNemar result (p=0.000228), but its subject-cluster accuracy interval [-0.0028, 0.0580] also crosses zero. Window discordance and subject-level uncertainty therefore support different levels of inference.

Corrected Full E31 and the paired-seed ResNet use seeds 20260882--20260884. Class-only and raw-only rows are retained as descriptive ablations because their optimization contracts differ; they do not establish a pure architecture effect.

#### Descriptive ablation appendix

Class-only and raw-only use the earlier frozen three-seed contract. They remain useful for representation diagnosis but are not mixed into the current Full E31/paired-ResNet main comparison.

| model | result_scope | accuracy | macro_f1 | balanced_accuracy | good_recall | medium_recall | bad_recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Descriptive ablation: Conformer class-only | 3-seed mean +/- SD | 0.9164 +/- 0.0038 | 0.9241 +/- 0.0121 | 0.9317 +/- 0.0050 | 0.9110 +/- 0.0040 | 0.9103 +/- 0.0165 | 0.9736 +/- 0.0186 |
| Descriptive ablation: Raw-only Conformer | 3-seed mean +/- SD | 0.9180 +/- 0.0092 | 0.9257 +/- 0.0126 | 0.9318 +/- 0.0039 | 0.9310 +/- 0.0143 | 0.8787 +/- 0.0138 | 0.9858 +/- 0.0127 |

| model | result_scope | accuracy | macro_f1 | balanced_accuracy | good_recall | medium_recall | bad_recall | confusion_matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Descriptive ablation: Conformer class-only | 3-seed probability ensemble | 0.9319 | 0.9423 | 0.9442 | 0.9250 | 0.9320 | 0.9756 | [[974,79,0],[41,589,2],[0,4,160]] |
| Descriptive ablation: Raw-only Conformer | 3-seed probability ensemble | 0.9259 | 0.9353 | 0.9369 | 0.9383 | 0.8908 | 0.9817 | [[988,65,0],[64,563,5],[0,3,161]] |

Paired accuracy contrast across their common seeds (percentage points; descriptive):

| contrast | paired_accuracy_delta_mean_pp | paired_accuracy_delta_sd_pp | direction |
| --- | --- | --- | --- |
| class_only - raw_only | -0.162 | 1.208 | right higher or equal |

Validation-only rescue record:

| model | seed | validation_only_rescue |
| --- | --- | --- |
| class_only | 20260876 | extended_10_to_15_epochs |

The Local-window SQI baseline computes pSQI, sSQI, kSQI, fSQI, and basSQI on four 2.5 s windows and aggregates each by min, median, max, and IQR. iSQI and bSQI are excluded because detector agreement is unstable at 2.5 s.

Corrected Full E31 and the paired-seed ResNet are included in the main table; detailed checkpoint and schedule evidence is reported below.
A plain Transformer is not included because this report does not make a convolution-plus-attention versus single-mechanism claim.

### Corrected BUT Full E31 schedule diagnostic

This section provides the audit detail behind the corrected Full E31 row already included in the BUT main table. Schedule selection used validation balanced accuracy on seed 20260882 only; test labels were accessed only after the candidate and three checkpoints were frozen.

Frozen candidate: warmup2_cosine_1p5e4 (learning rate 0.000150, 15 epochs); validation gate passed=True.

| role | candidate | learning_rate | epochs | lr_scheduler | seed | best_validation_balanced_accuracy | best_epoch | selected_for_formal | test_accessed | checkpoint_sha256 | train_log_sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | fixed_suite_constant_lr | 0.000100 | 10 | null | 20260882 | 0.935615 | 9 | False | False | 07c1f0d56956b0c8c5115174b872b92adb7ad1b7ad2d9fde066d4d177af21c3a | 7f809dea05a275a5ce08508ee9f0592aa72ef45065610983c57a4db682e43f38 |
| candidate | warmup1_cosine_1e4 | 0.000100 | 15 | {"min_lr": 1e-05, "name": "warmup_cosine", "start_lr": 1e-05, "warmup_epochs": 1} | 20260882 | 0.937189 | 11 | False | False | a96f8c21aaaf0708951d50da28134fb482fcf8c9969a790a2d582423e3f2e3be | 71cdaa8e9ee6db1eb42bb6211d97b66331d556ee253f972db3425afcaab6672c |
| candidate | warmup2_cosine_1p5e4 | 0.000150 | 15 | {"min_lr": 7.5e-06, "name": "warmup_cosine", "start_lr": 1.5e-05, "warmup_epochs": 2} | 20260882 | 0.939605 | 15 | True | False | f69f7f9748679a22eab91cc2208e4448de28d0fb47985c2410df2e029f7f18bd | 3c21eb05a4ad3cbcf8dbb09590f3f43e59de8ba8c1e60c5f437e83a28738d674 |

| result_scope | seed | accuracy | macro_f1 | balanced_accuracy | good_recall | medium_recall | bad_recall | confusion_matrix | best_epoch | optimizer_steps | checkpoint_sha256 | prediction_sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seed | 20260882 | 0.9340 | 0.9427 | 0.9442 | 0.9411 | 0.9098 | 0.9817 | [[991,62,0],[53,575,4],[0,3,161]] | 15 | 3900 | f69f7f9748679a22eab91cc2208e4448de28d0fb47985c2410df2e029f7f18bd | 502300d0d3999e2877d4e11782593f3b084284607a5d30f95b3dda2714ef41b0 |
| seed | 20260883 | 0.9248 | 0.9378 | 0.9409 | 0.9155 | 0.9256 | 0.9817 | [[964,89,0],[45,585,2],[0,3,161]] | 11 | 3900 | b970023359ca3cbd22a9ab21515152a20c44685b570716ac55f1fb18ee3fe547 | 44375676b93da550f33ca474230f22bc0a66835a2cb30c2d9cb5c86ebdabb326 |
| seed | 20260884 | 0.9264 | 0.9390 | 0.9434 | 0.9183 | 0.9241 | 0.9878 | [[967,86,0],[45,584,3],[0,2,162]] | 9 | 3900 | bd51086a28582957beba0dbc2c6fe0e6d825f6a76b7e54164b8de3cb18cea82c | f3338aca3162e4b041a815d8ef2b7f38bae7442f4d4bddc4ae2ee05e4e9d57d0 |
| 3-seed probability ensemble |  | 0.9335 | 0.9452 | 0.9479 | 0.9288 | 0.9272 | 0.9878 | [[978,75,0],[44,586,2],[0,2,162]] |  |  |  |  |

Three-seed mean +/- SD: accuracy=0.9284 +/- 0.0049; macro_f1=0.9398 +/- 0.0025; balanced_accuracy=0.9428 +/- 0.0017; good_recall=0.9250 +/- 0.0141; medium_recall=0.9198 +/- 0.0087; bad_recall=0.9837 +/- 0.0035.

Recovery audit: seed 20260883 encountered a repeatable native-process exit while resuming after epoch 1. The original resume artifacts were retained, the same frozen seed/configuration was restarted cleanly, and all 15 epochs then completed; test was not accessed during recovery.

#### Validation-only optimizer sensitivity

| candidate | optimizer_policy | baseline_validation_balanced_accuracy | candidate_validation_balanced_accuracy | validation_delta | minimum_required_validation_delta | passes_validation_gate | selection_data | test_evaluated | action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no_decay_norm_bias_query | no_decay_norm_bias_query | 0.939605 | 0.939288 | -0.000317 | 0.002000 | False | validation only | False | retain frozen warmup-cosine Full E31 |

The no-decay policy for normalization, bias, and query parameters reduced seed-20260882 validation balanced accuracy by 0.000317, below the predeclared +0.002 gate. Test was not evaluated. The gate failed, so the frozen warmup-cosine Full E31 remains unchanged.

#### Validation-only dropout sensitivity

| candidate | baseline_actual_dropout | candidate_actual_dropout | baseline_validation_balanced_accuracy | candidate_validation_balanced_accuracy | validation_delta | minimum_required_validation_delta | passes_validation_gate | selection_data | test_evaluated | action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dropout_0p12_wired | 0.0800000 | 0.1200000 | 0.9396047 | 0.9378842 | -0.0017205 | 0.0020000 | False | validation only | False | retain frozen actual-dropout-0.08 Full E31 |

The frozen baseline declared dropout=0.12 in configuration but actually trained with dropout=0.08. Wiring the candidate to actual dropout=0.12 reduced seed-20260882 validation balanced accuracy from 0.9396047 to 0.9378842 (delta -0.0017205), so the validation gate failed. Test was not evaluated. The current frozen actual-dropout-0.08 Full E31 remains unchanged.

### Set-A convolutional architecture diagnostic

This post-hoc exploratory diagnostic uses the frozen exact-30 Set-A construction and the same validation-only operating-point rules as Full E31. CNN and ResNet runs use the same lead-wise eight-view input, three seeds, and parameter-matching contract; the Full E31 row in M18 is a frozen reference, not a newly trained run.

| model | seed | accuracy | poor_auc | poor_auprc | balanced_accuracy | acceptable_recall | poor_recall | exact_counts | best_epoch | optimizer_steps | params | reference_params | checkpoint_sha256 | prediction_sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain_cnn | 20260876 | 0.8322 | 0.8506 | 0.6866 | 0.7188 | 0.9224 | 0.5152 | [[107,9],[16,17]] | 4 | 460 | 935118 | 920109 | 703d6162e580c8b5c22c10fd75fc28f374ba339996da42a5df9d086446a585d4 | d150c465508b6ef7e94df203da558170f0c6578133b51ebbd887de40d299a75d |
| plain_cnn | 20260877 | 0.8993 | 0.8548 | 0.7669 | 0.8595 | 0.9310 | 0.7879 | [[108,8],[7,26]] | 1 | 460 | 935118 | 920109 | c7a5dd46f694b4b9be0d97fc7fd2a012329d60a1113b3b8aea7af82f2357c74a | 2f909e3f67e083a6b0469f50575a6e70b86c31f052cfe2cf881051d6b19f1b25 |
| plain_cnn | 20260878 | 0.8658 | 0.8717 | 0.7585 | 0.7295 | 0.9741 | 0.4848 | [[113,3],[17,16]] | 2 | 460 | 935118 | 920109 | 69b1efbca0043d7e378fc646cfcf171d50c698491340625722cf09712b385526 | 065b5a37c2418ffbfb728a9931a5b181609abfa862ddb356ebc1e22adc60fd60 |
| resnet | 20260876 | 0.8725 | 0.8592 | 0.7502 | 0.7880 | 0.9397 | 0.6364 | [[109,7],[12,21]] | 9 | 460 | 920450 | 920109 | b0b53888848c2114119d6092314c71f97b3d71dcefa2175498731059e79f07c4 | 87dedf70dd468d2828d8d1f2611426a3825f119774ac40130e0acbd3509cf7fe |
| resnet | 20260877 | 0.8993 | 0.8670 | 0.7958 | 0.8269 | 0.9569 | 0.6970 | [[111,5],[10,23]] | 2 | 460 | 920450 | 920109 | b26265f22d99f51bd038f907be4f21e21b54b938c8ade9cb1cf27a9c4ac8926e | a302013f7f4f650d578706af8b307f6cf669fde3907546a06c6c9e7a529230a7 |
| resnet | 20260878 | 0.8322 | 0.7469 | 0.6415 | 0.7079 | 0.9310 | 0.4848 | [[108,8],[17,16]] | 2 | 460 | 920450 | 920109 | 48e6bf026565c4ecbe5edd793f4b2e97b160bc1532a9a46f455d8e1c027736e4 | 034d237fb69a113ad256b29a8c5feb36b4416b11c9bb074a9be990ba2dad1e63 |

| model | accuracy_mean | accuracy_sd | ensemble_accuracy | poor_auc_mean | poor_auc_sd | ensemble_poor_auc | poor_auprc_mean | poor_auprc_sd | ensemble_poor_auprc | balanced_accuracy_mean | balanced_accuracy_sd | ensemble_balanced_accuracy | acceptable_recall_mean | acceptable_recall_sd | ensemble_acceptable_recall | poor_recall_mean | poor_recall_sd | ensemble_poor_recall | ensemble_exact_counts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain_cnn | 0.8658 | 0.0336 | 0.8725 | 0.8590 | 0.0112 | 0.8681 | 0.7373 | 0.0441 | 0.7470 | 0.7692 | 0.0783 | 0.8097 | 0.9425 | 0.0277 | 0.9224 | 0.5960 | 0.1669 | 0.6970 | [[107,9],[10,23]] |
| resnet | 0.8680 | 0.0338 | 0.8658 | 0.8244 | 0.0672 | 0.8751 | 0.7292 | 0.0793 | 0.7549 | 0.7743 | 0.0607 | 0.7620 | 0.9425 | 0.0132 | 0.9483 | 0.6061 | 0.1093 | 0.5758 | [[110,6],[14,19]] |
| full_e31_reference | 0.9128 | 0.0116 | 0.9128 | 0.8863 | 0.0040 | 0.8809 | 0.8583 | 0.0073 | 0.8577 | 0.8536 | 0.0194 | 0.8572 | 0.9598 | 0.0179 | 0.9569 | 0.7475 | 0.0463 | 0.7576 | [[111,5],[8,25]] |

These results are a descriptive system diagnostic; they do not retroactively select an architecture or training protocol.

### Corrected local-noise counterfactual

Thirty native-good windows were selected metadata-only (two per each of 15 subjects). Counterfactuals were retained only while the seven global SQIs stayed inside the frozen distance gates and QRS detector counts remained unchanged.

| perturbation | severity | accepted_n | accepted_subjects | median_7sqi_distance | mean_delta_e31_gm_margin | sem_delta_e31_gm_margin |
| --- | --- | --- | --- | --- | --- | --- |
| emg_noise_floor | 1.6000 | 29 | 15 | 0.3317 | 0.7633 | 0.1603 |
| hf_burst | 1.6000 | 30 | 15 | 0.5495 | 0.7726 | 0.1735 |
| reset_spike | 1.6000 | 13 | 11 | 1.4220 | 0.3023 | 0.1906 |

At severity 1.6, HF burst retained 30/30 windows across 15 subjects and shifted the E31 log p(medium)-log p(good) margin by +0.7726; EMG noise retained 29/30 across 15 subjects with a +0.7633 shift. These accepted interventions support local waveform sensitivity beyond the evaluated global summaries; they do not establish clinical or architecture-level superiority.

The reset-spike result is weaker: only 13/30 windows across 11 subjects passed the same lock at severity 1.6. No general reset-spike mechanism claim is made.

![Corrected Full E31 local-noise counterfactual](../diagrams/fig_M19_but_corrected_local_noise_counterfactual.png)

## Decision heads

For BUT QDB, the query mean is passed to a direct three-class classifier: $\bar q=J^{-1}\sum_j q_j$, $z=f_{\mathrm{cls}}(\bar q)$, and $P(y=c)=\operatorname{softmax}(z)_c$. All deep comparators use direct class logits; no hierarchical decision head is used.

## Support-aware augmentation audit

### Set-A raw waveform

| construction | runs | c2st_auc_mean | c2st_auc_sd | rbf_mmd_mean | rbf_mmd_sd | swd_mean | swd_sd | delta_mmd_mean | delta_mmd_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_synthetic | 2 | 0.9970 | 0.0016 | 0.3009 | 0.0123 | 5.7191 | 1.9818 | 0.2871 | 0.0137 |
| native_imbalanced | 2 | 0.5800 | 0.0129 | 0.0223 | 0.0000 | 4.1668 | 0.8976 | 0.0076 | 0.0011 |
| random | 6 | 0.8286 | 0.0515 | 0.0491 | 0.0060 | 4.6193 | 1.0136 | 0.0349 | 0.0054 |
| smc | 6 | 0.8129 | 0.0385 | 0.0482 | 0.0082 | 4.6306 | 1.0102 | 0.0340 | 0.0077 |

### Set-A sqi84

| construction | runs | c2st_auc_mean | c2st_auc_sd | rbf_mmd_mean | rbf_mmd_sd | swd_mean | swd_sd | delta_mmd_mean | delta_mmd_sd | quality_transfer_auc_mean | quality_transfer_auc_sd | poor_recall_at_audit_sp95_mean | poor_recall_at_audit_sp95_sd | audit_acceptable_specificity_mean | audit_acceptable_specificity_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_synthetic | 2 | 0.9572 | 0.0052 | 0.4068 | 0.0668 | 1.9874 | 1.3729 | 0.3932 | 0.0691 | 0.8880 | 0.0041 | 0.0759 | 0.0179 | 0.9482 | 0.0001 |
| native_imbalanced | 2 | 0.5811 | 0.0782 | 0.0312 | 0.0054 | 0.7493 | 0.2269 | 0.0173 | 0.0033 | 0.9353 | 0.0208 | 0.7405 | 0.0090 | 0.9482 | 0.0001 |
| random | 6 | 0.8630 | 0.0369 | 0.1409 | 0.0691 | 1.2054 | 0.3541 | 0.1270 | 0.0674 | 0.9276 | 0.0120 | 0.7342 | 0.0751 | 0.9482 | 0.0001 |
| smc | 6 | 0.7973 | 0.0477 | 0.1396 | 0.0669 | 1.1933 | 0.3544 | 0.1259 | 0.0652 | 0.9294 | 0.0107 | 0.7321 | 0.0580 | 0.9482 | 0.0001 |

### BUT train anchor/audit

| class_name | representation | construction | c2st_auc_mean | c2st_auc_std | rbf_mmd_mean | rbf_mmd_std | swd_mean | swd_std | within_native_mmd_mean | within_native_mmd_std | delta_mmd_mean | delta_mmd_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bad | raw | matched_random | 0.5729 | 0.0650 | 0.0293 | 0.0017 | 14.3425 | 1.0756 | 0.0072 | 0.0000 | 0.0221 | 0.0017 |
| bad | raw | native_reference | 0.5337 | 0.0407 | 0.0145 | 0.0007 | 10.6599 | 2.4261 | 0.0071 | 0.0001 | 0.0074 | 0.0009 |
| bad | raw | smc_sqi_gate99 | 0.5384 | 0.0225 | 0.0303 | 0.0015 | 13.0216 | 1.5724 | 0.0071 | 0.0000 | 0.0232 | 0.0015 |
| bad | sqi7 | matched_random | 0.9807 | 0.0002 | 0.3270 | 0.0237 | 3.6494 | 0.4812 | 0.0066 | 0.0001 | 0.3203 | 0.0236 |
| bad | sqi7 | native_reference | 0.5754 | 0.0312 | 0.0145 | 0.0020 | 1.3938 | 0.3585 | 0.0066 | 0.0003 | 0.0078 | 0.0018 |
| bad | sqi7 | smc_sqi_gate99 | 0.9848 | 0.0072 | 0.3418 | 0.0414 | 3.8296 | 0.4750 | 0.0067 | 0.0002 | 0.3350 | 0.0413 |
| medium | raw | matched_random | 0.5567 | 0.0297 | 0.0117 | 0.0025 | 0.2149 | 0.0687 | 0.0064 | 0.0003 | 0.0053 | 0.0027 |
| medium | raw | native_reference | 0.5492 | 0.0303 | 0.0125 | 0.0053 | 0.2330 | 0.0865 | 0.0064 | 0.0003 | 0.0061 | 0.0055 |
| medium | raw | smc_native30 | 0.5505 | 0.0651 | 0.0121 | 0.0023 | 0.2195 | 0.0579 | 0.0064 | 0.0003 | 0.0057 | 0.0026 |
| medium | sqi7 | matched_random | 0.9380 | 0.0107 | 0.0323 | 0.0061 | 0.3070 | 0.0118 | 0.0063 | 0.0002 | 0.0260 | 0.0063 |
| medium | sqi7 | native_reference | 0.5468 | 0.0347 | 0.0126 | 0.0023 | 0.2108 | 0.0261 | 0.0063 | 0.0002 | 0.0063 | 0.0022 |
| medium | sqi7 | smc_native30 | 0.9207 | 0.0058 | 0.0315 | 0.0027 | 0.3283 | 0.0663 | 0.0063 | 0.0002 | 0.0251 | 0.0029 |

SMC is described as support-aware augmentation. C2ST, MMD, and SWD are diagnostics in frozen representations and do not by themselves establish downstream utility.

## Limitations

Set-A remains exploratory because its held-out records informed earlier development. BUT QDB window-level results do not establish generalisation to unseen subjects; subject composition is highly influential in this 15-subject dataset.
The former BUT LR, auxiliary-half, and plain-CNN M8-M14 artifacts are retained on disk only as a superseded implementation-bug audit and are not active evidence.
