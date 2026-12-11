import pandas as pd

from src.supplemental_transformer_experiments.chapter4_evidence.final_training_curves import (
    BUT_ALL_MODELS,
    _but_best_epoch,
    _seta_best_epoch,
    _seta_checkpoint_metric_so_far,
)


def test_training_curve_checkpoint_rules() -> None:
    but = pd.DataFrame({"epoch": [1, 2, 3], "val_balanced_accuracy": [0.8, 0.9, 0.9]})
    assert _but_best_epoch(but) == 2

    seta = pd.DataFrame(
        {
            "epoch": [1, 2, 3],
            "val_acc": [0.74, 0.80, 0.82],
            "val_macro_f1": [0.99, 0.88, 0.88],
            "val_auc": [0.99, 0.91, 0.91],
        }
    )
    assert _seta_best_epoch(seta) == 3


def test_training_curve_model_coverage() -> None:
    assert [row[0] for row in BUT_ALL_MODELS] == [
        "svm",
        "mlp",
        "local",
        "resnet",
        "class_only",
        "full",
        "raw_only",
    ]
    assert sum(row[-1] == "deterministic" for row in BUT_ALL_MODELS) == 3


def test_seta_checkpoint_metric_so_far_is_monotonic() -> None:
    frame = pd.DataFrame(
        {
            "epoch": [1, 2, 3, 4],
            "val_acc": [0.80, 0.20, 0.85, 0.86],
            "val_macro_f1": [0.70, 0.99, 0.75, 0.75],
            "val_auc": [0.80, 0.99, 0.81, 0.82],
        }
    )
    values = _seta_checkpoint_metric_so_far(frame)
    assert values.tolist() == [0.70, 0.70, 0.75, 0.75]
