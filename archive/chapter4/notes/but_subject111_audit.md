# BUT subject 111 data and cross-subject failure audit

## Verdict

The low fixed-holdout result is a credible cross-subject failure, specifically a failure on subject 111 rather than evidence of a global label inversion or broken resampling pipeline. The conclusion should be reported with two caveats: the test set is overwhelmingly dominated by subject 111, and the preprocessing has a harmless but real one-sample annotation indexing offset.

No model was retrained or changed for this audit. The primary subject-level results below use the three-seed ensemble of Full E31 trained with the corrected class→subject→donor sampler. The four-model error-overlap analysis uses the preserved record-ID-sampler bug audit because corrected runs for the three ablation models were intentionally paused; it is diagnostic only and must not be used as the formal model ranking.

## 1. Label mapping, sampling rate, and annotation alignment

- The source mapping is internally consistent: consensus classes `1/2/3` map to `good/medium/bad` and then to model targets `0/1/2`.
- The ECG header for `111001` reports 1,000 Hz. Each model window contains 10,000 raw samples and is resampled by the exact rational ratio `1/8` to 1,250 samples at 125 Hz.
- All 8,018 subject-111 windows regenerated from the consensus annotation rows exactly match the stored metadata under the implemented extraction rule. All 4,868 retained native test windows match their source record, subject and class.
- Native replay is exact: the maximum signal difference between the final protocol and its processed native source is `0.0`. Rebuilding the 24 inspected windows from raw WFDB data gives a maximum absolute numerical difference of `2.38e-7` after normalization and resampling.
- The official BUT reader uses MATLAB 1-based inclusive annotation indices. The current Python pipeline passes those values directly to zero-based, half-open WFDB slicing, shifting each extracted window 1 original sample (1 ms) later. This is a real off-by-one implementation detail, but it changes none of the retained subject-111 labels: the smallest corrected distance from an annotation boundary is still 5.04 s.

Therefore the sampling/label path is valid for this frozen experiment, while the 1 ms offset should be fixed only in a future data-version rebuild and recorded as a version change.

## 2. Random visual audit of 24 windows

Sampling was frozen with seed `20260711`: 12 medium and 12 bad windows from subject 111. The plotted signals are the exact 125 Hz model inputs; no selective filtering or manual replacement was applied.

The original medium and bad waveform audit panels are in the offline
`outputs/transformer/supplemental/chapter4_evidence_frozen_final/figures/` copy.

Visual review found:

| Source label | Clearly consistent | Boundary toward good | Boundary toward bad | Gross contradiction |
|---|---:|---:|---:|---:|
| Medium | 8/12 | 2/12 | 2/12 | 0/12 |
| Bad | 12/12 | 0/12 | 0/12 | 0/12 |

The bad windows consistently show severe transients, contact/baseline disruption, or unreliable QRS morphology. Medium is visibly heterogeneous, as expected for a boundary class: QRS remains identifiable in most windows, but four examples lie near one of the adjacent classes. This does not support a label inversion. It does warn against interpreting every good↔medium disagreement as an unambiguous model error.

Panel abbreviations are `C` = CNN/ResNet, `F` = historical Full E31, `A` = class-only E31, `R` = raw-only E31, and `newF` = corrected-sampler Full E31.

## 3. Do the four models fail on the same windows?

Yes, substantially. On the common 5,188-window native test set, the preserved four-model audit contains:

- 1,703 windows missed by at least one model;
- 1,334 missed by at least two models;
- 1,038 missed by at least three models;
- 731 missed by all four models, of which 655 receive the same wrong class from all four;
- 718/731 all-four errors (98.2%) come from subject 111.

Pairwise error-set Jaccard similarity ranges from 0.573 to 0.677:

| Pair | Jaccard |
|---|---:|
| CNN–Full | 0.622 |
| CNN–Class-only | 0.573 |
| CNN–Raw-only | 0.648 |
| Full–Class-only | 0.677 |
| Full–Raw-only | 0.638 |
| Class-only–Raw-only | 0.654 |

The strongest shared failure is subject-conditional rather than architecture-specific. In the historical four-model audit, all four models have `0/138` bad recall on subject 111 and `53/54` bad recall on subject 114. All 12 randomly inspected subject-111 bad windows are also missed by all four historical models, even though their severe corruption is visually evident.

## 4. Latest Full E31 by test subject

Support-aware recall is reported as `NA` when a subject contains no example of that class.

| Test subject | Windows | Accuracy | Good recall | Medium recall | Bad recall |
|---|---:|---:|---:|---:|---:|
| 111 | 4,868 | 79.62% | 99.50% | 69.23% | 0.72% |
| 114 | 236 | 66.10% | 49.02% | 96.55% | 98.15% |
| 121 | 84 | 86.90% | 86.75% | 100.00% | NA |

This reversal is the central result: the same model nearly perfectly detects bad windows for subject 114 but almost never detects them for subject 111. It is incompatible with a single global class-ID swap and is consistent with a severe subject-specific domain shift.

Equal-subject-weighted Full E31 ensemble results are:

| Metric | Point estimate | Subject-cluster bootstrap 95% CI |
|---|---:|---:|
| Accuracy | 77.54% | 66.10–86.90% |
| Macro-F1 | 59.02% | 54.14–68.58% |
| Supported-class balanced accuracy | 77.03% | 56.48–93.37% |
| Good recall | 78.42% | 49.02–99.50% |
| Medium recall | 88.59% | 69.23–100.00% |
| Bad recall | 49.44% | 0.72–98.15% |

Across the three training seeds, the equal-subject-weighted mean ± SD is `78.88 ± 8.83%` accuracy, `60.57 ± 7.24%` macro-F1, and `77.64 ± 4.61%` supported-class balanced accuracy. With only three test subjects, the cluster intervals are necessarily coarse and should not be presented as population-level uncertainty.

## 5. Does subject 111 dominate medium and bad?

Yes.

| Class | Subject 111 | Entire test set | Subject-111 share |
|---|---:|---:|---:|
| Good | 1,984 | 2,220 | 89.37% |
| Medium | 2,746 | 2,776 | 98.92% |
| Bad | 138 | 192 | 71.88% |
| All | 4,868 | 5,188 | 93.83% |

Consequently, pooled window-level accuracy is effectively a subject-111-weighted statistic. The equal-subject table is the appropriate headline for the fixed holdout, and the result should be phrased as evidence of a subject-111 generalization failure rather than a stable estimate over the BUT population.

## Reproducible artifacts

- Machine audit: `revision/but/subject111_audit/subject111_audit_summary.json`
- Alignment audit: `revision/but/subject111_audit/annotation_sampling_alignment_audit.json`
- Per-subject metrics: `revision/but/subject111_audit/per_subject_metrics.csv`
- Error overlap: `revision/but/subject111_audit/four_model_error_jaccard.csv`
- Manual visual review: `revision/but/subject111_audit/visual_review.csv`
- Figure manifest and waveforms: `figures/source_data/fig_R4_subject111_window_audit_manifest.csv` and `fig_R4_subject111_window_audit_waveforms.csv`

Overall validation status: **ready to report with the stated dominance and 1 ms indexing caveats**.
