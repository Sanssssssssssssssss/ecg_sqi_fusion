# v115 Regime-Conditioned Bad Generator Report

Bad regimes are signal-processing mechanisms, not white-noise/spike-only corruptions.

class_name            v115_regime   n
       bad     baseline_step_ramp  40
       bad contact_reset_flatline  43
       bad       midband_periodic  39
       bad              motion_am  36
       bad       pseudo_qrs_train  45
       bad         qrs_atten_gain  47
       bad  quantization_clipping  50
      good          abc_cleanonly 300
    medium          abc_cleanonly 300

Audit-only signal-processing feature expansion is reserved for the next iteration if these regimes still miss support.
