# v116 Gap-Fill Good-Original Repair

Good is kept as original BUT only. Medium and bad keep all original BUT rows and fill only the class gaps.

Generated gap candidates are BUT native-morph, PTB morph, and clean-style capped by `gap_clean_cap`.

Dual-view generated-vs-original AUC is audited separately by `diagnose_dual_generated_auc.py`; SQI AUC is not a reporting gate for this branch.

Candidate counts:

```text
class_name v116_candidate_type  size
       bad    but_native_morph  3514
       bad         clean_style    89
       bad        original_but  1656
       bad           ptb_morph  5271
      good        original_but 10530
    medium    but_native_morph  1616
    medium         clean_style    41
    medium        original_but  6449
    medium           ptb_morph  2424
```
