# GM Mechanism Repair Suite

- Policy: `v116_gapfill_dual_goodorig_nm40_ms10_smc_s20260876`
- Folds: `1`
- Epochs: `10`
- Seed: `20260876`
- Suite: `all`

## Clean Test Summary

| ('candidate', '') | ('acc', 'mean') | ('acc', 'std') | ('acc', 'max') | ('macro_f1', 'mean') | ('macro_f1', 'std') | ('macro_f1', 'max') | ('good_recall', 'mean') | ('good_recall', 'std') | ('good_recall', 'max') | ('medium_recall', 'mean') | ('medium_recall', 'std') | ('medium_recall', 'max') | ('bad_recall', 'mean') | ('bad_recall', 'std') | ('bad_recall', 'max') |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E31_wave_mechanism_conformer | 0.94159 | nan | 0.94159 | 0.952824 | nan | 0.952824 | 0.945869 | nan | 0.945869 | 0.920886 | nan | 0.920886 | 0.993902 | nan | 0.993902 |

## Factor Contract Variance

| feature | encoded_std | encoded_var |
| --- | --- | --- |
| amplitude_entropy | 0.0505463 | 0.00255493 |
| baseline_step | 1 | 1 |
| contact_loss_win_ratio | 0.00924825 | 8.553e-05 |
| detector_agreement | 0.336996 | 0.113566 |
| flatline_ratio | 0.115694 | 0.0133851 |
| non_qrs_diff_p95 | 1 | 1 |
| non_qrs_rms_ratio | 0.2151 | 0.0462682 |
| qrs_band_ratio | 0.18237 | 0.0332587 |
| qrs_visibility | 0.248178 | 0.0615923 |
| sqi_basSQI | 0.174621 | 0.0304925 |
| template_corr | 0.31693 | 0.100444 |

## Pairrank Audit

- candidate pair groups: `0`
- total groups: `22272`

## Local Event Diagnostics

| candidate | fold | seed_index | qrs_event_dice | peak_count_error |
| --- | --- | --- | --- | --- |
| E31_wave_mechanism_conformer | 0 | 0 | 0.444639 | 25.3396 |

## Expert Usage

No expert usage rows.

## Decoded Factor Recovery

| candidate | feature | corr_all | mae |
| --- | --- | --- | --- |
| E31_wave_mechanism_conformer | amplitude_entropy | 0.669802 | 0.0286658 |
| E31_wave_mechanism_conformer | baseline_step | 0.969758 | 0.0325238 |
| E31_wave_mechanism_conformer | contact_loss_win_ratio | 0.622303 | 0.00423875 |
| E31_wave_mechanism_conformer | detector_agreement | 0.238895 | 0.292185 |
| E31_wave_mechanism_conformer | flatline_ratio | 0.946397 | 0.0260037 |
| E31_wave_mechanism_conformer | non_qrs_diff_p95 | 0.896395 | 0.406036 |
| E31_wave_mechanism_conformer | non_qrs_rms_ratio | 0.9837 | 0.0267984 |
| E31_wave_mechanism_conformer | qrs_band_ratio | 0.968921 | 0.572733 |
| E31_wave_mechanism_conformer | qrs_visibility | 0.953883 | 0.0583714 |
| E31_wave_mechanism_conformer | sqi_basSQI | 0.977363 | 0.0358109 |
| E31_wave_mechanism_conformer | template_corr | 0.928416 | 0.0517379 |
