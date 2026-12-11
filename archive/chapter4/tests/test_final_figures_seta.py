from src.supplemental_transformer_experiments.chapter4_evidence.common import FROZEN_OUT
from src.supplemental_transformer_experiments.chapter4_evidence.final_figures_seta import validate


def test_final_seta_figure_bundle_passes_frozen_contract() -> None:
    result = validate(FROZEN_OUT)
    assert result["status"] == "passed"
    assert all(result["checks"].values())
