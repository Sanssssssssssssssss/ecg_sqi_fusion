from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .common import FROZEN_OUT
from .revision_seta import _binary_metrics, _sp95_threshold, _threshold


DEFAULT_ROOT = FROZEN_OUT / "revision_v2" / "seta" / "frozen_exact30_models"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _grid_weights() -> list[tuple[float, float, float]]:
    return [
        (a / 20.0, b / 20.0, (20 - a - b) / 20.0)
        for a in range(4, 11)
        for b in range(4, 11)
        if 4 <= 20 - a - b <= 10
    ]


def _validation_metrics(y: np.ndarray, scores: np.ndarray, weights: tuple[float, ...]) -> dict[str, Any]:
    score = np.tensordot(np.asarray(weights, dtype=float), scores, axes=(0, 0))
    threshold, _ = _threshold(y, score)
    sp95 = _sp95_threshold(y, score)
    result = _binary_metrics(y, score, threshold)
    result.update(
        {
            "weights": list(weights),
            "sp95_threshold": float(sp95),
            "poor_recall_at_sp95": _binary_metrics(y, score, sp95)["poor_recall"],
        }
    )
    return result


def _select(y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    if scores.shape[0] != 3 or scores.shape[1] != len(y):
        raise ValueError("expected three aligned validation score arrays")
    equal = _validation_metrics(y, scores, (1 / 3, 1 / 3, 1 / 3))
    candidates = [_validation_metrics(y, scores, weights) for weights in _grid_weights()]
    selected = min(
        candidates,
        key=lambda row: (
            -row["balanced_accuracy"],
            -row["poor_recall"],
            -row["acceptable_recall"],
            sum((weight - 1 / 3) ** 2 for weight in row["weights"]),
            tuple(row["weights"]),
        ),
    )
    gate = bool(
        selected["balanced_accuracy"] > equal["balanced_accuracy"]
        and selected["acceptable_recall"] >= equal["acceptable_recall"]
    )
    return {"equal_weight": equal, "selected_grid_weight": selected, "gate_passed": gate}


def select(source: Path, manifest_path: Path) -> dict[str, Any]:
    rows = json.loads(source.read_text(encoding="utf-8"))
    rows = sorted(rows, key=lambda row: int(row["seed"]))
    seeds = [int(row["seed"]) for row in rows]
    if len(rows) != 3 or len(set(seeds)) != 3:
        raise RuntimeError("Set-A ensemble calibration requires exactly three completed seeds")
    labels = [np.asarray(row["val_y"], dtype=int) for row in rows]
    if not all(np.array_equal(labels[0], value) for value in labels[1:]):
        raise RuntimeError("Set-A validation labels are not aligned across seeds")
    scores = np.asarray([row["val_poor_score"] for row in rows], dtype=float)
    selection = _select(labels[0], scores)
    manifest = {
        "status": "validation_selection_frozen",
        "analysis": "post_hoc exploratory calibration; does not replace the equal-weight primary result",
        "source": str(source.resolve()),
        "input_sha256": _sha256(source),
        "seeds": seeds,
        "search": {"step": 0.05, "minimum_weight": 0.20, "maximum_weight": 0.50, "sum": 1.0, "candidate_count": len(_grid_weights())},
        "selection_rule": "max validation balanced accuracy, max validation poor recall, max validation acceptable recall, closest to equal weight, lexicographic weights",
        "gate_rule": "strict validation balanced-accuracy improvement over equal weight and no validation acceptable-recall decline",
        "test_metrics_not_used": True,
        "test_fields_accessed": False,
        **selection,
    }
    _atomic_json(manifest_path, manifest)
    return manifest


def evaluate(source: Path, manifest_path: Path, result_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        raise RuntimeError("freeze validation selection before evaluating test")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "validation_selection_frozen" or manifest.get("test_metrics_not_used") is not True:
        raise RuntimeError("invalid validation-only selection manifest")
    if manifest.get("input_sha256") != _sha256(source):
        raise RuntimeError("ensemble source changed after validation selection was frozen")
    rows = sorted(json.loads(source.read_text(encoding="utf-8")), key=lambda row: int(row["seed"]))
    labels = [np.asarray(row["test_y"], dtype=int) for row in rows]
    if not all(np.array_equal(labels[0], value) for value in labels[1:]):
        raise RuntimeError("Set-A test labels are not aligned across seeds")
    scores = np.asarray([row["test_poor_score"] for row in rows], dtype=float)

    def test_metrics(selection: dict[str, Any]) -> dict[str, Any]:
        weights = np.asarray(selection["weights"], dtype=float)
        score = np.tensordot(weights, scores, axes=(0, 0))
        result = _binary_metrics(labels[0], score, float(selection["threshold"]))
        result["weights"] = weights.tolist()
        result["sp95_threshold"] = float(selection["sp95_threshold"])
        result["poor_recall_at_sp95"] = _binary_metrics(
            labels[0], score, float(selection["sp95_threshold"])
        )["poor_recall"]
        return result

    result = {
        "status": "evaluated_after_validation_selection_freeze",
        "analysis": manifest["analysis"],
        "gate_passed": bool(manifest["gate_passed"]),
        "eligible_to_replace_equal_weight": bool(manifest["gate_passed"]),
        "test_metrics_not_used_for_selection": True,
        "input_sha256": manifest["input_sha256"],
        "selection_manifest_sha256": _sha256(manifest_path),
        "equal_weight": test_metrics(manifest["equal_weight"]),
        "selected_grid_weight": test_metrics(manifest["selected_grid_weight"]),
    }
    _atomic_json(result_path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--stage", choices=("select", "evaluate"), required=True)
    args = parser.parse_args()
    source = args.root / "e31_runs.json"
    out = args.root / "posthoc_weighted_ensemble"
    if args.stage == "select":
        result = select(source, out / "selection_manifest.json")
    else:
        result = evaluate(source, out / "selection_manifest.json", out / "test_evaluation.json")
    print(json.dumps(result, indent=2))
