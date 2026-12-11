# v115 Regime-Conditioned Bad Generator Report

Bad regimes are signal-processing mechanisms, not white-noise/spike-only corruptions.

class_name            v115_regime   n
       bad     baseline_step_ramp  47
       bad contact_reset_flatline  40
       bad       midband_periodic  39
       bad              motion_am  35
       bad       pseudo_qrs_train  32
       bad         qrs_atten_gain  54
       bad  quantization_clipping  53
      good          abc_cleanonly 300
    medium          abc_cleanonly 300

Audit-only signal-processing feature expansion is reserved for the next iteration if these regimes still miss support.
