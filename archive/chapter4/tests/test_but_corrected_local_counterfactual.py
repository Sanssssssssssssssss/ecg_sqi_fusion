import numpy as np
import pandas as pd

from src.supplemental_transformer_experiments.chapter4_evidence.but_corrected_local_counterfactual import (
    _select_windows,
    _summarize,
)


def test_metadata_only_selection_is_balanced_and_reproducible() -> None:
    rows = []
    for subject in range(100, 115):
        for idx in range(4):
            rows.append(
                {
                    "record_id": f"{subject}001",
                    "idx": subject * 10 + idx,
                    "class_name": "good" if idx < 3 else "medium",
                }
            )
    frame = pd.DataFrame(rows)
    first, shortage = _select_windows(frame)
    second, _ = _select_windows(frame.sample(frac=1.0, random_state=1))
    assert shortage == {}
    assert len(first) == 30
    assert first["subject_id"].nunique() == 15
    assert first.groupby("subject_id").size().eq(2).all()
    assert np.array_equal(first["idx"], second["idx"])


def test_counterfactual_summary_matches_subject_level_estimand() -> None:
    raw = pd.DataFrame(
        {
            "perturbation": ["hf_burst"] * 3,
            "severity": [1.6] * 3,
            "subject_id": ["101", "101", "102"],
            "accepted": [1, 1, 1],
            "sqi_distance": [0.2, 0.4, 0.8],
            "delta_e31_gm_margin": [0.0, 0.0, 0.9],
            "delta_e31_bad_margin": [0.0, 0.0, 0.0],
            "delta_lm_mlp_gm_margin": [0.0, 0.0, 0.0],
        }
    )
    row = _summarize(raw).iloc[0]
    assert np.isclose(row["mean_delta_e31_gm_margin"], 0.3)
    assert np.isclose(row["subject_balanced_mean_delta_e31_gm_margin"], 0.45)
    assert np.isclose(row["subject_balanced_median_7sqi_distance"], 0.55)
