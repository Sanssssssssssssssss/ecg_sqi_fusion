from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .common import FROZEN_OUT, Paths, write_json
from .revision_seta import _binary_metrics, _feature_frame
from .seta_sqi import arm_dir


METRICS = (
    "accuracy",
    "balanced_accuracy",
    "acceptable_recall",
    "poor_recall",
    "poor_auc",
    "poor_auprc",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record_id(value: Any) -> str:
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") and text[:-2].isdigit() else text


def _test_identity(root: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = _feature_frame(root)
    test = frame.loc[frame["split"].eq("test") & frame["is_augmented"].astype(int).eq(0)].copy()
    column = "orig_record_id" if "orig_record_id" in test else "source_record_id"
    ids = test[column].map(_record_id).to_numpy(str)
    y = test["y"].astype(int).eq(-1).astype(int).to_numpy()
    if len(ids) != 149 or len(np.unique(ids)) != len(ids):
        raise RuntimeError(f"Set-A test identity contract failed for {root}")
    return ids, y


def _metrics_row(model: str, y: np.ndarray, score: np.ndarray, threshold: float, sp95: float) -> dict[str, Any]:
    primary = _binary_metrics(y, score, threshold)
    secondary = _binary_metrics(y, score, sp95)
    (tn, fp), (fn, tp) = primary["confusion"]
    return {
        "model": model,
        **primary,
        "sp95_threshold": float(sp95),
        "poor_recall_at_sp95": secondary["poor_recall"],
        "tn_acceptable_correct": int(tn),
        "fp_acceptable_as_poor": int(fp),
        "fn_poor_as_acceptable": int(fn),
        "tp_poor_correct": int(tp),
    }


def _paired(
    predictions: pd.DataFrame,
    left: str,
    right: str,
    thresholds: dict[str, float],
    *,
    repeats: int,
    seed: int,
) -> list[dict[str, Any]]:
    y = predictions["y_poor"].to_numpy(int)
    left_score = predictions[f"{left}_poor_score"].to_numpy(float)
    right_score = predictions[f"{right}_poor_score"].to_numpy(float)
    left_pred = left_score >= thresholds[left]
    right_pred = right_score >= thresholds[right]
    left_correct = left_pred == y
    right_correct = right_pred == y
    left_only = int(np.sum(left_correct & ~right_correct))
    right_only = int(np.sum(~left_correct & right_correct))
    rng = np.random.default_rng(seed)
    boot = {metric: [] for metric in METRICS}
    for _ in range(repeats):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        left_metrics = _binary_metrics(y[idx], left_score[idx], thresholds[left])
        right_metrics = _binary_metrics(y[idx], right_score[idx], thresholds[right])
        for metric in METRICS:
            boot[metric].append(left_metrics[metric] - right_metrics[metric])
    observed_left = _binary_metrics(y, left_score, thresholds[left])
    observed_right = _binary_metrics(y, right_score, thresholds[right])
    p = float(binomtest(left_only, left_only + right_only, 0.5).pvalue) if left_only + right_only else 1.0
    rows = []
    for metric, values in boot.items():
        low, high = np.percentile(values, [2.5, 97.5])
        rows.append(
            {
                "comparison": f"{left}-minus-{right}",
                "metric": metric,
                "delta": float(observed_left[metric] - observed_right[metric]),
                "bootstrap_mean_delta": float(np.mean(values)),
                "ci_low": float(low),
                "ci_high": float(high),
                "bootstrap_repeats": repeats,
                "left_only_correct": left_only,
                "right_only_correct": right_only,
                "both_correct": int(np.sum(left_correct & right_correct)),
                "both_wrong": int(np.sum(~left_correct & ~right_correct)),
                "mcnemar_exact_p": p,
            }
        )
    return rows


def _three_models(root: Path, repeats: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    baseline_path = root / "baseline_runs.json"
    e31_path = root / "e31_summary.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    e31 = json.loads(e31_path.read_text(encoding="utf-8"))["probability_ensemble"]
    split = pd.read_csv(root / "sqi/splits/split.csv")
    id_map = dict(zip(split["record_id"].astype(str), split["orig_record_id"].map(_record_id), strict=True))

    sources = {
        "e31": root / "e31_ensemble_test_predictions.csv",
        "selected5_svm": root / "rbf_svm_selected5/test_predictions.csv",
        "lm_mlp": root / "lm_mlp_84/unified_operating_point_test_predictions.csv",
    }
    frames = []
    for model, path in sources.items():
        frame = pd.read_csv(path)
        if model != "e31":
            frame["record_id"] = frame["record_id"].astype(str).map(id_map)
        frame["record_id"] = frame["record_id"].map(_record_id)
        frame = frame.rename(
            columns={"poor_score": f"{model}_poor_score", "prediction": f"{model}_prediction"}
        )
        frames.append(frame)
    predictions = frames[0]
    for frame in frames[1:]:
        predictions = predictions.merge(frame, on=["record_id", "y_poor"], how="inner", validate="one_to_one")
    if len(predictions) != 149 or predictions["record_id"].nunique() != 149:
        raise RuntimeError("Set-A three-model test rows do not align one-to-one")

    contracts = {
        "e31": e31,
        "selected5_svm": baseline["rbf_svm"],
        "lm_mlp": baseline["lm_mlp"],
    }
    thresholds = {model: float(contract["threshold"]) for model, contract in contracts.items()}
    rows = []
    for model, contract in contracts.items():
        score = predictions[f"{model}_poor_score"].to_numpy(float)
        replay = (score >= thresholds[model]).astype(int)
        if not np.array_equal(replay, predictions[f"{model}_prediction"].to_numpy(int)):
            raise RuntimeError(f"{model} frozen prediction does not replay its threshold")
        rows.append(
            _metrics_row(model, predictions["y_poor"].to_numpy(int), score, thresholds[model], float(contract["sp95_threshold"]))
        )
    metrics = pd.DataFrame(rows)
    paired = pd.DataFrame(
        _paired(predictions, "e31", "selected5_svm", thresholds, repeats=repeats, seed=20260876)
        + _paired(predictions, "e31", "lm_mlp", thresholds, repeats=repeats, seed=20260877)
    )
    audit = {
        "rows": len(predictions),
        "unique_original_record_ids": int(predictions["record_id"].nunique()),
        "labels_aligned": True,
        "prediction_threshold_replay": True,
        "operating_point_rule": baseline["operating_point_contract"],
        "source_sha256": {name: _sha256(path) for name, path in sources.items()},
        "contract_sha256": {"baselines": _sha256(baseline_path), "e31": _sha256(e31_path)},
    }
    return predictions, metrics, paired, audit


def _construction_models(paths: Paths, exact_root: Path, repeats: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    revision = paths.out / "revision_v2/seta"
    raw_path = revision / "model_runs.json"
    exact_path = exact_root / "baseline_runs.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    exact = json.loads(exact_path.read_text(encoding="utf-8"))["rbf_svm"]
    source_rows = {
        name: next(row for row in raw if row["construction"] == name and row["model"] == "selected5_svm")
        for name in ("native", "fixed_synthetic", "random_draw")
    }
    source_rows["revised_smc_exact30"] = exact
    roots = {
        "native": arm_dir(paths, "native_imbalanced"),
        "fixed_synthetic": revision / "arms/fixed_synthetic/sqi",
        "random_draw": revision / "arms/random_draw/sqi",
        "revised_smc_exact30": exact_root / "sqi",
    }
    wide: pd.DataFrame | None = None
    metric_rows = []
    thresholds: dict[str, float] = {}
    for name, row in source_rows.items():
        ids, y = _test_identity(roots[name])
        stored_y = np.asarray(row["test_y"], dtype=int)
        score = np.asarray(row["test_poor_score"], dtype=float)
        if not np.array_equal(y, stored_y):
            raise RuntimeError(f"{name} stored test labels do not match the frozen workspace")
        thresholds[name] = float(row["threshold"])
        frame = pd.DataFrame(
            {
                "record_id": ids,
                "y_poor": y,
                f"{name}_poor_score": score,
                f"{name}_prediction": (score >= thresholds[name]).astype(int),
            }
        )
        wide = frame if wide is None else wide.merge(frame, on=["record_id", "y_poor"], validate="one_to_one")
        metric_rows.append(
            {
                "construction": name,
                **{key: value for key, value in _metrics_row("selected5_svm", y, score, thresholds[name], float(row["sp95_threshold"])).items() if key != "model"},
            }
        )
    if wide is None or len(wide) != 149:
        raise RuntimeError("Set-A four-construction test rows do not align one-to-one")
    paired_rows = []
    for offset, comparator in enumerate(("native", "fixed_synthetic", "random_draw")):
        paired_rows.extend(
            _paired(wide, "revised_smc_exact30", comparator, thresholds, repeats=repeats, seed=20260880 + offset)
        )
    audit = {
        "rows": len(wide),
        "unique_original_record_ids": int(wide["record_id"].nunique()),
        "labels_aligned": True,
        "model": "fixed selected-five SQI RBF-SVM (C=1, gamma=0.14)",
        "source_sha256": {"legacy_three_constructions": _sha256(raw_path), "revised_smc_exact30": _sha256(exact_path)},
    }
    return wide, pd.DataFrame(metric_rows), pd.DataFrame(paired_rows), audit


def run(paths: Paths, *, repeats: int = 2000) -> dict[str, Any]:
    exact_root = paths.out / "revision_v2/seta/frozen_exact30_models"
    out = exact_root / "remaining_stats"
    out.mkdir(parents=True, exist_ok=True)
    three_predictions, three_metrics, three_paired, three_audit = _three_models(exact_root, repeats)
    construction_predictions, construction_metrics, construction_paired, construction_audit = _construction_models(paths, exact_root, repeats)

    outputs = {
        "three_model_predictions": out / "seta_three_model_predictions.csv",
        "three_model_metrics": out / "seta_three_model_metrics.csv",
        "three_model_paired": out / "seta_three_model_paired_bootstrap_mcnemar.csv",
        "construction_predictions": out / "seta_four_construction_predictions.csv",
        "construction_metrics": out / "seta_four_construction_svm_metrics.csv",
        "construction_paired": out / "seta_four_construction_paired_bootstrap_mcnemar.csv",
    }
    for frame, key in (
        (three_predictions, "three_model_predictions"),
        (three_metrics, "three_model_metrics"),
        (three_paired, "three_model_paired"),
        (construction_predictions, "construction_predictions"),
        (construction_metrics, "construction_metrics"),
        (construction_paired, "construction_paired"),
    ):
        frame.to_csv(outputs[key], index=False)
    result = {
        "status": "passed",
        "bootstrap_repeats": repeats,
        "test_scope": "149 native exploratory Set-A test records",
        "three_model_audit": three_audit,
        "three_model_metrics": three_metrics.to_dict(orient="records"),
        "three_model_paired": three_paired.to_dict(orient="records"),
        "construction_audit": construction_audit,
        "construction_metrics": construction_metrics.to_dict(orient="records"),
        "construction_paired": construction_paired.to_dict(orient="records"),
        "output_sha256": {key: _sha256(path) for key, path in outputs.items()},
    }
    write_json(out / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=FROZEN_OUT)
    parser.add_argument("--repeats", type=int, default=2000)
    args = parser.parse_args()
    print(json.dumps(run(Paths(args.out), repeats=args.repeats), indent=2))
