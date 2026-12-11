import numpy as np

from src.supplemental_transformer_experiments.chapter4_evidence.seta_weighted_ensemble import (
    _grid_weights,
    _select,
)


def test_validation_only_weight_grid_and_gate() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.tile(np.array([0.1, 0.2, 0.8, 0.9]), (3, 1))
    result = _select(y, scores)
    assert len(_grid_weights()) == 36
    assert result["selected_grid_weight"]["weights"] == [0.3, 0.35, 0.35]
    assert result["gate_passed"] is False
