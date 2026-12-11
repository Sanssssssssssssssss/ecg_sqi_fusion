import json
from pathlib import Path

from src.supplemental_transformer_experiments.chapter4_evidence.common import Paths
from src.supplemental_transformer_experiments.chapter4_evidence.frozen_smc_model_report import build_results
from src.supplemental_transformer_experiments.chapter4_evidence.seta_frozen_exact30_models import (
    _run_summary,
    validate_materialized,
)


def test_frozen_exact30_materialization_is_hash_bound_and_native_only() -> None:
    root = Path("outputs/transformer/supplemental/chapter4_evidence_frozen_final")
    manifest = validate_materialized(Paths(root))
    assert manifest["status"] == "passed"
    assert manifest["rows"] == 1381
    assert manifest["generated_rows"] == 383
    assert manifest["validation_test_native_only"] is True


def test_stage_summary_preserves_completed_model_stage(tmp_path) -> None:
    path = tmp_path / "run_summary.json"
    path.write_text('{"baselines":{"rbf_svm":{"accuracy":0.8}}}', encoding="utf-8")
    merged = _run_summary(path, "e31", {"status": "passed"})
    assert merged["baselines"]["rbf_svm"]["accuracy"] == 0.8
    assert merged["stage"] == "e31"


def test_frozen_smc_model_results_pass_acceptance() -> None:
    root = Path("outputs/transformer/supplemental/chapter4_evidence_frozen_final")
    result = build_results(root)
    assert result["status"] == "passed"
    assert all(result["checks"].values())
    assert result["excluded_arms"] == [
        "native_imbalanced",
        "fixed_synthetic",
        "constraint_matched_random",
    ]


def test_seta_models_share_validation_balanced_operating_point() -> None:
    root = Path("outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/seta/frozen_exact30_models")
    summary = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
    contract = summary["baselines"]["operating_point_contract"]
    assert contract["primary"].startswith("poor-positive validation maximum balanced accuracy")
    assert summary["baselines"]["lm_mlp"]["confusion"] == [[105, 11], [10, 23]]
    assert summary["e31"]["probability_ensemble"]["confusion"] == [[111, 5], [8, 25]]
