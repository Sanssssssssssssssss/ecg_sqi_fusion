# BUT fixed subject-grouped holdout sampler and shift audit

## Decision

The corrected Full E31 result does not support a claim of accuracy above 0.93 or a large improvement over baselines. Ablation training is paused. The corrected test result is post-hoc exploratory because the first holdout result was inspected before the sampler correction.

## Frozen split

- Train/validation/test subjects: 9/3/3, with no subject overlap.
- Native train/validation/test windows: 7,712/5,735/5,188.
- Native bad windows: 1,359/105/192.
- All native train bad windows come from subject 105; test bad windows come from subjects 111 and 114.
- Subject 111 contributes 4,868 of 5,188 test windows.

## Sampler bug and correction

The excluded record-ID sampler treated generated record IDs as independent recordings. Its expected sampling mass was 80.58% generated and 19.42% native, with class mass 10.68% good, 48.54% medium, and 40.78% bad.

The corrected sampler is frozen from train data only:

1. select good/medium/bad uniformly;
2. select donor subject uniformly inside the selected class;
3. group generated rows with their donor subject;
4. preserve the empirical native/generated ratio inside each train class-by-subject cell;
5. use no extra class weighting.

This yields exactly one-third expected mass per class and an induced 71.33% native / 28.67% generated ratio.

## Full E31 gate

| Seed | Accuracy | Macro-F1 | Balanced accuracy | Good recall | Medium recall | Bad recall |
|---:|---:|---:|---:|---:|---:|---:|
| 20260876 | 0.7456 | 0.6416 | 0.6135 | 0.9495 | 0.6149 | 0.2760 |
| 20260877 | 0.8032 | 0.6760 | 0.6551 | 0.9387 | 0.7298 | 0.2969 |
| 20260878 | 0.8152 | 0.6931 | 0.6603 | 0.9775 | 0.7223 | 0.2812 |
| Three-seed probability ensemble | 0.7912 | 0.6751 | 0.6440 | 0.9554 | 0.6952 | 0.2812 |

The ensemble confusion matrix, in good/medium/bad order, is `[[2121, 99, 0], [838, 1930, 8], [59, 79, 54]]`.

For subject 111 alone, accuracy is 0.7962. Its confusion matrix is `[[1974, 10, 0], [837, 1901, 8], [59, 78, 1]]`, showing that the dominant failures are subject-specific medium-to-good errors and failure to transfer the bad boundary.

## Calibration isolation

Validation-only temperature and class-bias calibration increased validation accuracy from 0.8457 to 0.8553, but reduced test accuracy from 0.7912 to 0.7427. A test-oracle global class-bias grid, used only as a diagnostic upper bound, reached 0.8768. Therefore a global threshold or logit shift cannot explain or repair the gap to 0.93.

## Historical 0.9486 result

The historical window-level protocol placed all 15 subjects in train, validation, and test. Subject 111 alone contributed 3,909 train, 473 validation, and 486 test windows. The old 0.9486 accuracy is therefore not comparable to a subject-disjoint holdout and cannot be used as evidence of cross-subject generalization.

## Required next decision

Valid options are:

1. retain the fixed subject-disjoint protocol and report the negative exploratory result;
2. design a new cross-subject/domain-generalization model experiment, without guaranteeing 0.93;
3. report the historical 0.9486 result only as a window-level, subject-overlapping experiment, not as subject-level generalization.

