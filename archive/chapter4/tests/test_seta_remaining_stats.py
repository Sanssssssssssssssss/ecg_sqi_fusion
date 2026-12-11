from pathlib import Path

from src.supplemental_transformer_experiments.chapter4_evidence.common import Paths
from src.supplemental_transformer_experiments.chapter4_evidence.seta_remaining_stats import (
    _construction_models,
    _three_models,
)


def test_seta_remaining_stats_replays_aligned_frozen_predictions() -> None:
    root = Path("outputs/transformer/supplemental/chapter4_evidence_frozen_final")
    exact = root / "revision_v2/seta/frozen_exact30_models"
    _, models, _, model_audit = _three_models(exact, repeats=20)
    _, constructions, _, construction_audit = _construction_models(Paths(root), exact, repeats=20)
    assert model_audit["rows"] == construction_audit["rows"] == 149
    assert model_audit["prediction_threshold_replay"] is True
    assert set(models["model"]) == {"e31", "selected5_svm", "lm_mlp"}
    assert set(constructions["construction"]) == {
        "native",
        "fixed_synthetic",
        "random_draw",
        "revised_smc_exact30",
    }
