# ECG SQI Fusion deck source notes

Workspace read-only source:

- `E:/GPTProject2/ecg/README.md`
- `E:/GPTProject2/ecg/src/transformer_pipeline/data/filter_lead_i.py`
- `E:/GPTProject2/ecg/src/transformer_pipeline/preprocess/make_segments_10s_125hz.py`
- `E:/GPTProject2/ecg/src/transformer_pipeline/data/make_clean_split.py`
- `E:/GPTProject2/ecg/src/transformer_pipeline/noise/synthesize_morph_damage_triplet.py`
- `E:/GPTProject2/ecg/src/transformer_pipeline/models/uformer1d.py`
- `E:/GPTProject2/ecg/src/transformer_pipeline/train_uformer_mainline.py`
- `E:/GPTProject2/ecg/reports/ptbxl_strict_clean_filter_audit.md`
- `E:/GPTProject2/ecg/reports/controls/e311f_ptb_sqi_three_class/summary.json`
- `E:/GPTProject2/ecg/reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json`
- `E:/GPTProject2/ecg/reports/experiment_archive/e311_lineage_2026_06_02/legacy_reports/e311_uformer_mechanism_audit_2026_06_02/ABLATION_RESULTS.md`

Claim spine:

1. PTB-XL is used as a clean ECG source pool, not as a native good/medium/bad SQI label set.
2. The PTB SQI dataset is a controlled counterfactual task: clean Lead I segments plus controlled noise placement and morphology damage create good/medium/bad labels.
3. The current model is denoise-first: Uformer learns noise localization/removal and then a detached full-token SQI head reads the mature representation.
4. Mainline result: test accuracy 0.98819 with strong denoising quality, while traditional seven-feature SQI baselines stay around 0.70-0.72 accuracy.
5. Ablations support the design: residual-summary shortcuts fail, CE backprop damages denoising, and removing skip/Transformer/Conv stem weakens the model.

