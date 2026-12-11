from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import FROZEN_OUT, Paths, write_json
from .revision import K, _largest_remainder, _sha256, validate_subset
from .revision_seta import (
    SEEDS,
    _binary_metrics,
    _ensemble,
    _feature_frame,
    _run_conformers,
    _run_svm,
    _selected_protocol,
    _sp95_threshold,
    _threshold,
    _waveform_data,
)
from .seta_models import _run_mlp
from .seta_native30_full import NATIVE_N, full_data_config
from .seta_sqi import _features_ready, _run_sqi, _seed_original_qrs, _write_workspace, arm_dir


ROOT_NAME = "frozen_exact30_models"


def _roots(paths: Paths) -> tuple[Path, Path, Path]:
    revision = paths.out / "revision_v2" / "seta"
    return revision / "smc_anchor_repair", revision / "smc_exact30_anchor_repair", revision / ROOT_NAME


def _run_summary(path: Path, stage: str, materialization: dict[str, Any]) -> dict[str, Any]:
    previous: dict[str, Any] = {}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
    result = {key: previous[key] for key in ("e31", "baselines") if key in previous}
    result.update({"stage": stage, "materialization": materialization})
    return result


def _source_paths(paths: Paths) -> dict[str, Path]:
    pool_root, selection_root, _ = _roots(paths)
    return {
        "candidate_pool": pool_root / "final_candidate_pool.csv",
        "candidate_signals": pool_root / "final_candidate_pool_signals.npz",
        "selection": selection_root / "final_smc_selection.csv",
        "selection_acceptance": selection_root / "acceptance.json",
        "selection_summary": selection_root / "summary.json",
        "pool_provenance": pool_root / "provenance_audit.json",
        "anchor_manifest": pool_root / "cross_audit_manifest.csv",
        "original_protocol": paths.seta / "data" / "protocol_gapfill.csv",
        "original_signals": paths.seta / "data" / "signals.npz",
    }


def _hashes(files: dict[str, Path]) -> dict[str, str]:
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("missing frozen Set-A input(s): " + ", ".join(missing))
    return {name: _sha256(path) for name, path in files.items()}


def _combined_hash(hashes: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(hashes.items()):
        digest.update(f"{name}:{value}\n".encode())
    return digest.hexdigest()


def _validate_inputs(paths: Paths) -> tuple[pd.DataFrame, np.ndarray, dict[str, str]]:
    pool_root, selection_root, _ = _roots(paths)
    files = _source_paths(paths)
    hashes = _hashes(files)
    acceptance = json.loads(files["selection_acceptance"].read_text(encoding="utf-8"))
    provenance = json.loads(files["pool_provenance"].read_text(encoding="utf-8"))
    summary = json.loads(files["selection_summary"].read_text(encoding="utf-8"))
    if acceptance.get("status") != "passed" or provenance.get("status") != "valid_strict_anchor_only":
        raise RuntimeError("exact30 selection or strict anchor-only pool has not passed acceptance")
    if summary.get("full_data", {}).get("hashes", {}).get("smc") != hashes["selection"]:
        raise RuntimeError("final exact30 selection hash differs from its frozen full-data run")

    pool = pd.read_csv(files["candidate_pool"])
    selected = pd.read_csv(files["selection"])["pool_index"].to_numpy(dtype=int)
    manifest = pd.read_csv(files["anchor_manifest"])
    target = manifest.loc[
        manifest["split"].eq("train")
        & manifest["generated"].astype(int).eq(0)
        & manifest["y"].astype(int).eq(0)
    ]
    validate_subset(selected, pool, _largest_remainder(target["lead_support_bin"], K), full_data_config())
    chosen = pool.iloc[selected]
    if len(selected) != K or len(np.unique(selected)) != K:
        raise RuntimeError(f"exact30 selection must contain {K} unique rows")
    if int(chosen["candidate_type"].astype(str).eq("seta_native_morph").sum()) != NATIVE_N:
        raise RuntimeError(f"exact30 selection must contain exactly {NATIVE_N} native-derived rows")

    protocol, signals = _selected_protocol(
        paths,
        "smc",
        pool_root=pool_root,
        selection_path=selection_root / "final_smc_selection.csv",
    )
    if len(protocol) != len(signals) or len(protocol) != 1381:
        raise RuntimeError("materialized exact30 protocol/signals row contract failed")
    if int(protocol["generated"].astype(int).sum()) != K:
        raise RuntimeError("materialized exact30 workspace must contain exactly 383 generated rows")
    if protocol.loc[protocol["split"].isin(["val", "test"]), "generated"].astype(int).any():
        raise RuntimeError("Set-A exact30 validation/test must remain native-only")
    return protocol, signals, hashes


def _workspace_files(out: Path) -> dict[str, Path]:
    return {
        "waveform_protocol": out / "waveform_base" / "data" / "protocol_gapfill.csv",
        "waveform_signals": out / "waveform_base" / "data" / "signals.npz",
        "waveform_features": out / "waveform_base" / "data" / "features.csv",
        "sqi_protocol": out / "sqi" / "protocol.csv",
        "sqi_signals": out / "sqi" / "signals.npz",
        "sqi_split": out / "sqi" / "splits" / "split.csv",
        "sqi84": out / "sqi" / "features" / "record84_norm.parquet",
    }


def validate_materialized(paths: Paths) -> dict[str, Any]:
    _, _, out = _roots(paths)
    manifest_path = out / "materialization_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["source_hashes"] != _hashes(_source_paths(paths)):
        raise RuntimeError("frozen exact30 source hash changed after materialization")
    workspace_hashes = _hashes(_workspace_files(out))
    if workspace_hashes != manifest["workspace_file_hashes"]:
        raise RuntimeError("frozen exact30 workspace hash validation failed")
    if _combined_hash(workspace_hashes) != manifest["workspace_hash"]:
        raise RuntimeError("frozen exact30 combined workspace hash validation failed")
    return manifest


def materialize(paths: Paths, *, force: bool = False) -> dict[str, Any]:
    _, _, out = _roots(paths)
    manifest_path = out / "materialization_manifest.json"
    if manifest_path.exists() and not force:
        return validate_materialized(paths)

    protocol, signals, source_hashes = _validate_inputs(paths)
    out.mkdir(parents=True, exist_ok=True)
    waveform_root = out / "waveform_base"
    _waveform_data(waveform_root, protocol, signals)
    sqi_root = out / "sqi"
    if force or not _features_ready(sqi_root):
        _write_workspace(sqi_root, protocol, signals)
        _seed_original_qrs(sqi_root, arm_dir(paths, "native_imbalanced"))
        _run_sqi(sqi_root, force=force)

    pool_root, selection_root, _ = _roots(paths)
    pool = pd.read_csv(pool_root / "final_candidate_pool.csv")
    selected = pd.read_csv(selection_root / "final_smc_selection.csv")["pool_index"].to_numpy(int)
    pool.iloc[selected].assign(pool_index=selected).to_csv(out / "selected_candidates.csv", index=False)
    workspace_hashes = _hashes(_workspace_files(out))
    manifest = {
        "status": "passed",
        "construction": "revised_smc_exact30",
        "source_root": str(selection_root),
        "candidate_pool_root": str(pool_root),
        "source_hashes": source_hashes,
        "workspace_file_hashes": workspace_hashes,
        "workspace_hash": _combined_hash(workspace_hashes),
        "selected_candidates_sha256": _sha256(out / "selected_candidates.csv"),
        "rows": int(len(protocol)),
        "generated_rows": int(protocol["generated"].astype(int).sum()),
        "split_counts": {str(k): int(v) for k, v in protocol.groupby("split").size().items()},
        "candidate_counts": {str(k): int(v) for k, v in protocol.loc[protocol["generated"].astype(int).eq(1), "candidate_type"].value_counts().items()},
        "validation_test_native_only": True,
    }
    write_json(manifest_path, manifest)
    return manifest


def _run_e31(paths: Paths, *, device: str, force: bool) -> dict[str, Any]:
    _, _, out = _roots(paths)
    manifest = validate_materialized(paths)
    protocol = pd.read_csv(out / "waveform_base" / "data" / "protocol_gapfill.csv")
    signals = np.load(out / "waveform_base" / "data" / "signals.npz")["X"].astype(np.float32)
    for seed in SEEDS:
        run_manifest = out / f"waveform_seed{seed}" / "run_manifest.json"
        predictions = out / f"waveform_seed{seed}" / "models" / "e31_leadwise_shared" / "predictions.csv"
        if predictions.exists() and run_manifest.exists() and not force:
            previous = json.loads(run_manifest.read_text(encoding="utf-8"))
            if previous.get("workspace_hash") != manifest["workspace_hash"] or previous.get("seed") != seed:
                raise RuntimeError(f"seed {seed} checkpoint belongs to a different frozen workspace")

    rows = _run_conformers(
        paths,
        "revised_smc_exact30",
        protocol,
        signals,
        device=device,
        force=force,
        output_root=out,
    )
    for row in rows:
        seed = int(row["seed"])
        model_dir = out / f"waveform_seed{seed}" / "models" / "e31_leadwise_shared"
        metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
        history = pd.read_csv(model_dir / "history.csv")
        cfg = metrics["config"]
        steps_per_epoch = math.ceil(math.ceil(metrics["n"]["train"] / cfg["batch_size"]) / cfg.get("grad_accum_steps", 1))
        run_manifest = {
            "construction": "revised_smc_exact30",
            "model": "E31 binary direct-softmax head",
            "seed": seed,
            "workspace_hash": manifest["workspace_hash"],
            "checkpoint_sha256": _sha256(model_dir / "best_model.pt"),
            "predictions_sha256": _sha256(model_dir / "predictions.csv"),
            "history_sha256": _sha256(model_dir / "history.csv"),
            "best_epoch": int(metrics["best_epoch"]),
            "optimizer_steps": int(len(history) * steps_per_epoch),
            "checkpoint_rule": "validation fixed-0.5 macro-F1, then accuracy and ROC-AUC; validation accuracy floor 0.75",
            "test_threshold_rule": "validation maximum balanced accuracy",
            "seed_policy": "three fixed seeds; report every seed; no test-accuracy gate",
        }
        write_json(out / f"waveform_seed{seed}" / "run_manifest.json", run_manifest)
    frame = pd.DataFrame(rows)
    frame.to_json(out / "e31_runs.json", orient="records", indent=2)
    ensemble_frame, arrays = _ensemble(frame)
    ensemble = ensemble_frame.iloc[0].to_dict()
    ensemble_values = arrays[("revised_smc_exact30", "conformer")]
    first_predictions = pd.read_csv(
        out / f"waveform_seed{SEEDS[0]}" / "models/e31_leadwise_shared/predictions.csv"
    )
    test_meta = first_predictions.loc[first_predictions["split"].eq("test"), ["record_id"]].reset_index(drop=True)
    if len(test_meta) != len(ensemble_values["y"]):
        raise RuntimeError("Set-A E31 ensemble test row count mismatch")
    test_meta["y_poor"] = ensemble_values["y"]
    test_meta["poor_score"] = ensemble_values["score"]
    test_meta["prediction"] = (ensemble_values["score"] >= ensemble_values["threshold"]).astype(int)
    ensemble_path = out / "e31_ensemble_test_predictions.csv"
    test_meta.to_csv(ensemble_path, index=False)
    metric_mean_sd = {
        key: {
            "mean": float(frame[key].mean()),
            "sd": float(frame[key].std(ddof=1)),
        }
        for key in (
            "accuracy",
            "poor_auc",
            "poor_auprc",
            "balanced_accuracy",
            "acceptable_recall",
            "poor_recall",
        )
    }
    summary = {
        "construction": "revised_smc_exact30",
        "model": "E31 binary direct-softmax head",
        "seeds": list(SEEDS),
        "seed_policy": "three fixed seeds; report every seed; no test-accuracy gate",
        "operating_point_rule": "poor-positive validation maximum balanced accuracy; ties use the smallest threshold",
        "secondary_operating_point_rule": "validation acceptable specificity >=0.95 with maximum poor recall",
        "all_seeds_reported": sorted(frame["seed"].astype(int).tolist()) == list(SEEDS),
        "accuracy_mean": float(frame["accuracy"].mean()),
        "accuracy_sd": float(frame["accuracy"].std(ddof=1)),
        "metric_mean_sd": metric_mean_sd,
        "probability_ensemble": ensemble,
        "ensemble_predictions_sha256": _sha256(ensemble_path),
        "runs": frame.to_dict(orient="records"),
    }
    write_json(out / "e31_summary.json", summary)
    return summary


def _run_lm_mlp_uniform_operating_point(sqi_root: Path, mlp_out: Path) -> dict[str, Any]:
    metrics = json.loads((mlp_out / "lm_mlp_test_metrics_seed0.json").read_text(encoding="utf-8"))
    model_path = mlp_out / f"models/model_84-{int(metrics['J'])}-1_seed0.pkl"
    with model_path.open("rb") as handle:
        saved = pickle.load(handle)
    frame = _feature_frame(sqi_root)
    x = frame[saved["feature_columns"]].to_numpy(dtype=float)
    model = saved["model"]

    def sigmoid(value: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(value, -700.0, 700.0)))

    acceptable_score = sigmoid(
        sigmoid(x @ model["W1"].T + model["b1"]) @ model["w2"] + model["b2"]
    ).reshape(-1)
    val = frame["split"].eq("val").to_numpy()
    test = frame["split"].eq("test").to_numpy()
    y_poor = frame["y"].astype(int).eq(-1).astype(int).to_numpy()
    poor_score = 1.0 - acceptable_score
    stored = np.load(mlp_out / "probs/lm_mlp_test_probs_seed0.npz")
    replay_error = float(np.max(np.abs(acceptable_score[test] - stored["p_test"].astype(float))))
    if replay_error > 1e-12:
        raise RuntimeError(f"LM-MLP frozen probability replay mismatch: {replay_error}")
    threshold, _ = _threshold(y_poor[val], poor_score[val])
    sp95 = _sp95_threshold(y_poor[val], poor_score[val])
    result = {
        "construction": "revised_smc_exact30",
        "run_id": "seta_revised_smc_exact30_lm_mlp_84",
        "model": f"SQI LM-MLP 84-{int(metrics['J'])}-1",
        "input": "real 84-SQI",
        **_binary_metrics(y_poor[test], poor_score[test], threshold),
        "sp95_threshold": sp95,
        "poor_recall_at_sp95": _binary_metrics(y_poor[test], poor_score[test], sp95)["poor_recall"],
        "operating_point_rule": "poor-positive validation maximum balanced accuracy; ties use the smallest threshold",
        "secondary_operating_point_rule": "validation acceptable specificity >=0.95 with maximum poor recall",
        "model_selection": "J=2..17 by validation accuracy; operating-point selection is separate",
        "probability_replay_max_abs_error": replay_error,
    }
    predictions = frame.loc[test, ["record_id"]].reset_index(drop=True)
    predictions["y_poor"] = y_poor[test]
    predictions["poor_score"] = poor_score[test]
    predictions["prediction"] = (poor_score[test] >= threshold).astype(int)
    prediction_path = mlp_out / "unified_operating_point_test_predictions.csv"
    predictions.to_csv(prediction_path, index=False)
    result["artifact_sha256"] = {
        "model": _sha256(model_path),
        "test_probabilities": _sha256(mlp_out / "probs/lm_mlp_test_probs_seed0.npz"),
        "unified_test_predictions": _sha256(prediction_path),
    }
    write_json(mlp_out / "unified_operating_point_metrics.json", result)
    return result


def _run_baselines(paths: Paths, *, device: str, force: bool) -> dict[str, Any]:
    _, _, out = _roots(paths)
    manifest = validate_materialized(paths)
    sqi_root = out / "sqi"
    svm_root = out / "rbf_svm_selected5"
    svm = _run_svm("revised_smc_exact30", sqi_root, artifact_root=svm_root)
    svm.update(
        {
            "input": "12 leads x selected five SQIs (60 features)",
            "contract": {"C": 1.0, "gamma": 0.14, "standard_scaler": False, "threshold": "validation maximum balanced accuracy"},
            "operating_point_rule": "poor-positive validation maximum balanced accuracy; ties use the smallest threshold",
            "secondary_operating_point_rule": "validation acceptable specificity >=0.95 with maximum poor recall",
            "workspace_hash": manifest["workspace_hash"],
            "artifact_sha256": {
                "model": _sha256(svm_root / "model.pkl"),
                "test_predictions": _sha256(svm_root / "test_predictions.csv"),
            },
        }
    )

    mlp_out = out / "lm_mlp_84"
    _run_mlp(sqi_root, mlp_out, force=force, device=device)
    mlp = _run_lm_mlp_uniform_operating_point(sqi_root, mlp_out)
    mlp.update(
        {
            "contract": {"J_search": "2..17", "optimizer": "Levenberg-Marquardt", "loss": "MSE", "selection": "validation accuracy"},
            "workspace_hash": manifest["workspace_hash"],
        }
    )
    result = {
        "construction": "revised_smc_exact30",
        "operating_point_contract": {
            "primary": "poor-positive validation maximum balanced accuracy; ties use the smallest threshold",
            "secondary": "validation acceptable specificity >=0.95 with maximum poor recall",
            "auc_metrics": "threshold-free",
            "confusion_order": "rows=true [acceptable, poor]; columns=predicted [acceptable, poor]",
        },
        "rbf_svm": svm,
        "lm_mlp": mlp,
    }
    write_json(out / "baseline_runs.json", result)
    return result


def run(paths: Paths, *, stage: str, device: str = "cuda", force: bool = False) -> dict[str, Any]:
    if stage not in {"materialize", "e31", "baselines", "all"}:
        raise ValueError(stage)
    _, _, out = _roots(paths)
    summary_path = out / "run_summary.json"
    result = _run_summary(summary_path, stage, materialize(paths, force=force))
    if stage in {"e31", "all"}:
        result["e31"] = _run_e31(paths, device=device, force=force)
    if stage in {"baselines", "all"}:
        result["baselines"] = _run_baselines(paths, device=device, force=force)
    result["completed_stages"] = [
        name for name, key in (("e31", "e31"), ("baselines", "baselines")) if key in result
    ]
    write_json(summary_path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=FROZEN_OUT)
    parser.add_argument("--stage", choices=["materialize", "e31", "baselines", "all"], default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(Paths(args.out), stage=args.stage, device=args.device, force=args.force), indent=2))
