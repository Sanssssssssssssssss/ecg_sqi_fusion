from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score

from .common import ROOT, write_json


CLASS_NAMES = ("good", "medium", "bad")
PROB_COLS = [f"p_{name}" for name in CLASS_NAMES]
METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "good_recall", "medium_recall", "bad_recall")
EXPECTED_ROWS = 1849
BOOTSTRAP_SEED = 20260876
BOOTSTRAP_REPEATS = 2000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"record_id": str, "subject_id": str})
    required = {"idx", "record_id", "subject_id", "class_name", "y", *PROB_COLS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"{path}: expected {EXPECTED_ROWS} rows, found {len(frame)}")
    if frame.duplicated(["idx", "record_id"]).any():
        raise ValueError(f"{path}: duplicate (idx, record_id) keys")
    derived_subject = frame["record_id"].str[:3]
    if not derived_subject.equals(frame["subject_id"]):
        raise ValueError(f"{path}: subject_id != record_id[:3]")
    expected_y = frame["class_name"].map({name: i for i, name in enumerate(CLASS_NAMES)})
    if expected_y.isna().any() or not np.array_equal(expected_y.to_numpy(int), frame["y"].to_numpy(int)):
        raise ValueError(f"{path}: class_name/y mismatch")
    probs = frame[PROB_COLS].to_numpy(float)
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1.0, atol=2e-5):
        raise ValueError(f"{path}: invalid probability rows")
    return frame.sort_values(["idx", "record_id"], kind="stable").reset_index(drop=True)


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    recalls = np.diag(cm) / np.maximum(cm.sum(1), 1)
    return {
        "accuracy": float(np.mean(y == pred)),
        "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "balanced_accuracy": float(recalls.mean()),
        **{f"{name}_recall": float(recalls[i]) for i, name in enumerate(CLASS_NAMES)},
    }


def summarize_pair(
    a: pd.DataFrame,
    b: pd.DataFrame,
    *,
    a_name: str,
    b_name: str,
    comparison_status: str,
    repeats: int = BOOTSTRAP_REPEATS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    identity = ["idx", "record_id", "subject_id", "class_name", "y"]
    if not a[identity].equals(b[identity]):
        raise ValueError(f"{a_name} and {b_name}: test identities do not align")
    y = a["y"].to_numpy(int)
    pred_a = a[PROB_COLS].to_numpy(float).argmax(1)
    pred_b = b[PROB_COLS].to_numpy(float).argmax(1)
    correct_a, correct_b = pred_a == y, pred_b == y
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    point_a, point_b = _metrics(y, pred_a), _metrics(y, pred_b)
    subjects = a["record_id"].str[:3].to_numpy()
    unique_subjects = np.unique(subjects)
    subject_indices = {subject: np.flatnonzero(subjects == subject) for subject in unique_subjects}
    rng = np.random.default_rng(seed)
    boot = {name: [] for name in METRICS}
    for _ in range(repeats):
        draw = rng.choice(unique_subjects, size=len(unique_subjects), replace=True)
        indices = np.concatenate([subject_indices[subject] for subject in draw])
        metrics_a = _metrics(y[indices], pred_a[indices])
        metrics_b = _metrics(y[indices], pred_b[indices])
        for name in METRICS:
            boot[name].append(metrics_a[name] - metrics_b[name])
    metric_results = {
        name: {
            "a": point_a[name],
            "b": point_b[name],
            "delta_a_minus_b": point_a[name] - point_b[name],
            "paired_subject_cluster_bootstrap_ci95": np.percentile(boot[name], [2.5, 97.5]).tolist(),
        }
        for name in METRICS
    }
    both_correct = int(np.sum(correct_a & correct_b))
    both_wrong = int(np.sum(~correct_a & ~correct_b))
    return {
        "comparison": f"{a_name}_vs_{b_name}",
        "a_model": a_name,
        "b_model": b_name,
        "comparison_status": comparison_status,
        "n_windows": int(len(y)),
        "n_subject_clusters": int(len(unique_subjects)),
        "alignment": {
            "unique_idx_record_keys": True,
            "exact_idx_record_subject_class_y_match": True,
            "subject_derived_as_record_id_first_3": True,
        },
        "disagreements": {
            "both_correct": both_correct,
            "a_correct_b_wrong": a_only,
            "a_wrong_b_correct": b_only,
            "both_wrong": both_wrong,
            "discordant_total": a_only + b_only,
        },
        "mcnemar_exact_p": float(binomtest(a_only, a_only + b_only, 0.5).pvalue) if a_only + b_only else 1.0,
        "metrics": metric_results,
        "bootstrap": {
            "unit": "subject cluster derived as record_id[:3]",
            "repeats": repeats,
            "seed": seed,
            "resampling": "paired clusters with replacement; all windows in each drawn subject retained",
        },
    }


def _flatten(result: dict[str, Any]) -> dict[str, Any]:
    row = {
        key: result[key]
        for key in ("comparison", "a_model", "b_model", "comparison_status", "n_windows", "n_subject_clusters", "mcnemar_exact_p")
    }
    row.update(result["disagreements"])
    for name, values in result["metrics"].items():
        low, high = values["paired_subject_cluster_bootstrap_ci95"]
        row.update({
            f"a_{name}": values["a"],
            f"b_{name}": values["b"],
            f"delta_{name}": values["delta_a_minus_b"],
            f"delta_{name}_ci95_low": low,
            f"delta_{name}_ci95_high": high,
        })
    return row


def run(output_dir: Path | None = None) -> dict[str, Any]:
    base = ROOT / "outputs" / "transformer" / "supplemental" / "chapter4_evidence_frozen_final" / "revision_v2" / "but"
    sources = {
        "corrected_full_e31": base / "e31_suite_tune" / "validation_schedule" / "warmup2_cosine_1p5e4" / "full_ensemble_predictions.csv",
        "paired_seeded_resnet": base / "frozen_anchor_exact30_models" / "conformer_tuning_v1" / "paired_seeded_resnet" / "cnn_ensemble_predictions.csv",
        "legacy_class_only_e31": base / "frozen_anchor_exact30_models" / "models" / "deep" / "class_only_ensemble_predictions.csv",
        "legacy_raw_only_e31": base / "frozen_anchor_exact30_models" / "models" / "deep" / "raw_only_ensemble_predictions.csv",
        "local_sqi": base / "frozen_anchor_exact30_models" / "models" / "local_sqi" / "local_sqi_test_predictions.csv",
        "global_7sqi_rbf_svm": base / "frozen_anchor_exact30_models" / "models" / "baselines" / "global_7sqi_rbf_svm_test_predictions.csv",
    }
    frames = {name: _load(path) for name, path in sources.items()}
    specs = (
        ("corrected_full_e31", "paired_seeded_resnet", "descriptive: paired seeds but optimization schedules differ"),
        ("corrected_full_e31", "legacy_class_only_e31", "descriptive: seeds and optimization/training contracts differ"),
        ("corrected_full_e31", "legacy_raw_only_e31", "descriptive: seeds and optimization/training contracts differ"),
        ("local_sqi", "global_7sqi_rbf_svm", "aligned deterministic SVM contract; representation differs by design"),
    )
    comparisons = [
        summarize_pair(frames[a], frames[b], a_name=a, b_name=b, comparison_status=status)
        for a, b, status in specs
    ]
    summary = {
        "protocol": "within-BUT-QDB window-level evaluation; paired ensemble/deterministic predictions",
        "data_quality": {
            "expected_and_observed_rows_per_source": EXPECTED_ROWS,
            "all_sources_unique_on_idx_record_id": True,
            "all_pair_identities_aligned": True,
            "subject_definition": "record_id[:3]",
            "subject_clusters": int(frames["corrected_full_e31"]["record_id"].str[:3].nunique()),
        },
        "sources": {
            name: {"path": str(path), "sha256": _sha256(path)} for name, path in sources.items()
        },
        "comparisons": comparisons,
        "interpretation_guard": "Comparisons with different optimization/training contracts are descriptive, not pure architecture or auxiliary-loss effects.",
    }
    out = output_dir or base / "paired_statistics"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "but_paired_statistics.json", summary)
    pd.DataFrame([_flatten(result) for result in comparisons]).to_csv(out / "but_paired_statistics.csv", index=False)
    return summary


if __name__ == "__main__":
    completed = run()
    print(json.dumps({"status": "passed", "comparisons": len(completed["comparisons"])}))
