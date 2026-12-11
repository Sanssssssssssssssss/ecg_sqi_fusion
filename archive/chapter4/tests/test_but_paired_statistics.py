import numpy as np
import pandas as pd
import pytest

from src.supplemental_transformer_experiments.chapter4_evidence.but_paired_statistics import summarize_pair


def _frame(pred: list[int]) -> pd.DataFrame:
    y = np.array([0, 1, 2, 0, 1, 2])
    probs = np.eye(3)[pred]
    return pd.DataFrame({
        "idx": range(6),
        "record_id": ["100001"] * 3 + ["101001"] * 3,
        "subject_id": ["100"] * 3 + ["101"] * 3,
        "class_name": np.array(["good", "medium", "bad"])[y],
        "y": y,
        "p_good": probs[:, 0],
        "p_medium": probs[:, 1],
        "p_bad": probs[:, 2],
    })


def test_paired_counts_and_identity_guard() -> None:
    a = _frame([0, 1, 2, 0, 0, 2])
    b = _frame([0, 0, 2, 0, 1, 1])
    result = summarize_pair(a, b, a_name="a", b_name="b", comparison_status="test", repeats=20, seed=7)
    assert result["disagreements"] == {
        "both_correct": 3,
        "a_correct_b_wrong": 2,
        "a_wrong_b_correct": 1,
        "both_wrong": 0,
        "discordant_total": 3,
    }
    assert result["mcnemar_exact_p"] == 1.0
    assert result["metrics"]["accuracy"]["delta_a_minus_b"] == pytest.approx(1 / 6)
    broken = b.copy()
    broken.loc[0, "idx"] = 99
    with pytest.raises(ValueError, match="identities do not align"):
        summarize_pair(a, broken, a_name="a", b_name="b", comparison_status="test", repeats=0)
