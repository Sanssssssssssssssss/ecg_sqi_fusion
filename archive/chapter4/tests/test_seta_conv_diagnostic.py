import json

import pytest

from src.supplemental_transformer_experiments.chapter4_evidence import seta_conv_diagnostic as diagnostic


def test_seta_conv_smoke_and_frozen_training_contract() -> None:
    result = diagnostic.smoke()
    assert result["status"] == "passed"
    assert {row["model"] for row in result["models"]} == {"resnet", "plain_cnn"}
    cfg = diagnostic._config(20260876, "cpu")
    assert (cfg.epochs, cfg.batch_size, cfg.lr, cfg.weight_decay) == (10, 24, 1.5e-4, 1.0e-4)
    assert (cfg.factor_weight, cfg.local_weight, cfg.bad_class_weight) == (0.0, 0.0, 1.5)


def test_reuse_requires_matching_manifest_and_all_hashes(tmp_path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for filename in diagnostic.ARTIFACTS.values():
        (model_dir / filename).write_text(filename, encoding="utf-8")
    kwargs = {
        "kind": "resnet",
        "seed": 20260876,
        "workspace_hash": "workspace",
        "config": {"lr": 1.5e-4},
        "params": 920450,
        "reference_params": 920109,
    }
    manifest_path = tmp_path / "run_manifest.json"
    with pytest.raises(RuntimeError, match="no run_manifest"):
        diagnostic._validate_reuse(manifest_path, model_dir, **kwargs)
    manifest_path.write_text(
        json.dumps(
            {
                "status": "passed",
                "model_key": "resnet",
                "model": diagnostic.MODEL_LABELS["resnet"],
                **{key: value for key, value in kwargs.items() if key != "kind"},
                "artifacts_sha256": diagnostic._artifact_hashes(model_dir),
            }
        ),
        encoding="utf-8",
    )
    diagnostic._validate_reuse(manifest_path, model_dir, **kwargs)
    row_hashes = diagnostic._row_artifact_hashes(model_dir, manifest_path)
    assert set(row_hashes) == {
        "checkpoint_sha256",
        "predictions_sha256",
        "metrics_sha256",
        "history_sha256",
        "run_manifest_sha256",
    }
    (model_dir / "history.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="artifact hashes"):
        diagnostic._validate_reuse(manifest_path, model_dir, **kwargs)


def test_training_checkpoint_contract_is_complete() -> None:
    config = vars(diagnostic._config(20260876, "cpu"))
    optimizer_steps, contract = diagnostic._training_checkpoint_contract(
        config, {"n": {"train": 1082}, "best_epoch": 9}, 10
    )
    assert optimizer_steps == 460
    assert contract["budget"]["optimizer_steps"] == 460
    assert contract["loss"]["auxiliary_losses"] == "disabled"
    assert contract["checkpoint_selection"].startswith("validation fixed-0.5 macro-F1")
    assert "validation maximum balanced accuracy" in contract["primary_operating_point"]
