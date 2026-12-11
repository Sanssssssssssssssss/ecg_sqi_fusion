| model | input | threshold | acc | macro_f1 | auc | sensitivity | specificity | tn | fp | fn | tp | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E31-style Conformer single | 12-lead waveform | 0.5 | 0.9329 | 0.8982 | 0.9117 | 0.9741 | 0.7879 | 26 | 7 | 3 | 113 | ptb55_bw125_aux006_lr15_s0 |
| E31-style Conformer ensemble | 12-lead waveform | 0.5 | 0.9463 | 0.9144 | 0.9117 | 1.0000 | 0.7576 | 25 | 8 | 0 | 116 | 5-run exploratory fixed-threshold ensemble |
| SVM All SQI | 84 scalar SQI | 0.417 | 0.9128 | 0.8508 | 0.9195 | 1.0000 | 0.6061 | 20 | 13 | 0 | 116 | retrained from precomputed SQI features |
| SVM selected5 | 60 scalar SQI | 0.336 | 0.9060 | 0.8369 | 0.9177 | 1.0000 | 0.5758 | 19 | 14 | 0 | 116 | retrained from precomputed SQI features |
| LM-MLP 84-3-1 | 84 scalar SQI | 0.3885 | 0.8993 | 0.8415 | 0.8459 | 0.9655 | 0.6667 | 22 | 11 | 4 | 112 | J selected on validation |
