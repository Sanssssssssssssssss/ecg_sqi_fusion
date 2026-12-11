from __future__ import annotations

import json
import os
import pickle
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, recall_score, roc_auc_score

from src.sqi_pipeline.models.svm_rbf import SVMConfig, SVMRBF
from src.supplemental_transformer_experiments.sqi12_gapfill import run as sqi12

from .common import Paths, write_json
from .seta_models import SELECTED5
from .seta_sqi import (
    _arm_protocol,
    _load_smc,
    _original_only,
    _run_sqi,
    _seed_original_qrs,
    _write_workspace,
    arm_dir,
    revision_fixed_generated,
)


SEEDS = (20260876, 20260877, 20260878)


def _out(paths: Paths) -> Path:
    return paths.out / "revision_v2" / "seta"


def _selected_protocol(
    paths: Paths,
    selection_name: str,
    *,
    pool_root: Path | None = None,
    selection_path: Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    base_protocol = pd.read_csv(paths.seta / "data" / "protocol_gapfill.csv")
    base_x = np.load(paths.seta / "data" / "signals.npz", allow_pickle=True)["X"].astype(np.float32)
    original_mask = base_protocol["generated"].astype(int).eq(0).to_numpy()
    original = base_protocol.loc[original_mask].copy().reset_index(drop=True)
    original_x = base_x[original_mask]
    root = pool_root or _out(paths) / "smc"
    pool = pd.read_csv(root / "final_candidate_pool.csv")
    pool_x = np.load(root / "final_candidate_pool_signals.npz")["X"].astype(np.float32)
    selected_idx = pd.read_csv(selection_path or root / f"final_{selection_name}_selection.csv")["pool_index"].to_numpy(dtype=int)
    selected = pool.iloc[selected_idx].reset_index(drop=True)
    rows = []
    for j, row in selected.iterrows():
        rows.append(
            {
                **{c: "" for c in original.columns},
                "row_idx": len(original) + j,
                "record_id": str(row.record_id),
                "source_record_id": str(row.source_record_id),
                "split": "train",
                "quality_record": "generated_unacceptable",
                "label": "unacceptable",
                "y": 0,
                "generated": 1,
                "candidate_type": str(row.candidate_type),
                "donor_split": "ptb" if str(row.candidate_type) == "ptb12_morph" else "train",
                "ptb_ecg_id": row.get("ptb_ecg_id", ""),
                "ptb_patient_id": row.get("ptb_patient_id", ""),
                "style_anchor_record_id": row.get("style_anchor_record_id", ""),
                "lead_support_bin": row.get("lead_support_bin", ""),
            }
        )
    protocol = pd.concat([original, pd.DataFrame(rows)], ignore_index=True)
    protocol["row_idx"] = np.arange(len(protocol), dtype=int)
    return protocol, np.concatenate([original_x, pool_x[selected_idx]], axis=0).astype(np.float32)


def _workspace(paths: Paths, arm: str, *, force: bool) -> Path:
    root = _out(paths) / "arms" / arm / "sqi"
    ready = root / "features" / "record84_norm.parquet"
    if ready.exists() and not force:
        return root
    if arm == "revised_smc":
        protocol, x = _selected_protocol(paths, "smc")
    elif arm == "random_draw":
        protocol, x = _selected_protocol(paths, "random")
    else:
        raise ValueError(arm)
    _write_workspace(root, protocol, x)
    _seed_original_qrs(root, arm_dir(paths, "native_imbalanced"))
    _run_sqi(root, force=False)
    return root


def _fixed_workspace(paths: Paths, *, force: bool) -> Path:
    root = _out(paths) / "arms" / "fixed_synthetic" / "sqi"
    ready = root / "features" / "record84_norm.parquet"
    manifest = root / "revision_fixed_manifest.json"
    if ready.exists() and manifest.exists() and not force:
        return root
    protocol, x = _load_smc(paths)
    original, original_x = _original_only(protocol, x)
    generated, generated_x = revision_fixed_generated(protocol, seed=20260876, n=383)
    donor_split = generated["source_record_id"].astype(str).map(
        original.set_index(original["record_id"].astype(str))["split"].astype(str)
    )
    if not donor_split.eq("train").all():
        raise RuntimeError("fixed baseline contains a validation/test donor")
    combined = pd.concat([original, generated], ignore_index=True, sort=False)
    combined["row_idx"] = np.arange(len(combined), dtype=int)
    _write_workspace(root, combined, np.concatenate([original_x, generated_x]).astype(np.float32))
    _seed_original_qrs(root, arm_dir(paths, "native_imbalanced"))
    _run_sqi(root, force=False)
    write_json(
        manifest,
        {
            "seed": 20260876,
            "generated_n": len(generated),
            "unique_train_acceptable_donors": int(generated["source_record_id"].nunique()),
            "validation_test_donor_overlap": int((~donor_split.eq("train")).sum()),
            "noise_counts": generated["noise_type"].value_counts().to_dict(),
            "contract": "current train acceptable donor + NSTDB EM/MA at -6 dB; 192 donors without replacement",
        },
    )
    return root


def _feature_frame(root: Path) -> pd.DataFrame:
    split = pd.read_csv(root / "splits" / "split.csv")
    feat = pd.read_parquet(root / "features" / "record84_norm.parquet").drop(columns=["y"], errors="ignore")
    split["record_id"] = split["record_id"].astype(str)
    feat["record_id"] = feat["record_id"].astype(str)
    return feat.merge(split, on="record_id", how="inner")


def _threshold(y: np.ndarray, poor_score: np.ndarray) -> tuple[float, float]:
    candidates = np.unique(np.concatenate([[0.0], poor_score, [1.0]]))
    best_t, best = 0.5, -1.0
    for t in candidates:
        value = balanced_accuracy_score(y, (poor_score >= t).astype(int))
        if value > best:
            best_t, best = float(t), float(value)
    return best_t, best


def _sp95_threshold(y: np.ndarray, poor_score: np.ndarray) -> float:
    candidates = np.sort(np.unique(np.concatenate([[0.0], poor_score, [1.0]])))
    for t in candidates:
        pred = poor_score >= t
        specificity = float(np.mean(~pred[y == 0]))
        if specificity >= 0.95:
            return float(t)
    return 1.0


def _binary_metrics(y_poor: np.ndarray, poor_score: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (poor_score >= threshold).astype(int)
    cm = confusion_matrix(y_poor, pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_poor, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_poor, pred)),
        "acceptable_recall": float(recall_score(y_poor, pred, pos_label=0)),
        "poor_recall": float(recall_score(y_poor, pred, pos_label=1)),
        "poor_auc": float(roc_auc_score(y_poor, poor_score)),
        "poor_auprc": float(average_precision_score(y_poor, poor_score)),
        "threshold": float(threshold),
        "confusion": cm.tolist(),
    }


def _run_svm(arm: str, root: Path, *, artifact_root: Path | None = None) -> dict[str, Any]:
    frame = _feature_frame(root)
    cols = [f"{lead}__{name}" for lead in ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6") for name in SELECTED5]
    train = frame["split"].eq("train").to_numpy()
    val = frame["split"].eq("val").to_numpy() & frame["is_augmented"].astype(int).eq(0).to_numpy()
    test = frame["split"].eq("test").to_numpy() & frame["is_augmented"].astype(int).eq(0).to_numpy()
    y_poor = frame["y"].astype(int).eq(-1).astype(int).to_numpy()
    model = SVMRBF(SVMConfig(seed=0, use_standard_scaler=False))
    model.fit_fixed(frame.loc[train, cols].to_numpy(float), 1 - y_poor[train], C=1.0, gamma=0.14)
    val_poor = 1.0 - model.predict_proba(frame.loc[val, cols].to_numpy(float))
    test_poor = 1.0 - model.predict_proba(frame.loc[test, cols].to_numpy(float))
    threshold, _ = _threshold(y_poor[val], val_poor)
    sp95 = _sp95_threshold(y_poor[val], val_poor)
    if artifact_root is not None:
        artifact_root.mkdir(parents=True, exist_ok=True)
        with (artifact_root / "model.pkl").open("wb") as handle:
            pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
        prediction_frame = frame.loc[test, ["record_id"]].reset_index(drop=True)
        prediction_frame["y_poor"] = y_poor[test]
        prediction_frame["poor_score"] = test_poor
        prediction_frame["prediction"] = (test_poor >= threshold).astype(int)
        prediction_frame.to_csv(artifact_root / "test_predictions.csv", index=False)
    return {
        "construction": arm,
        "model": "selected5_svm",
        **_binary_metrics(y_poor[test], test_poor, threshold),
        "sp95_threshold": sp95,
        "poor_recall_at_sp95": _binary_metrics(y_poor[test], test_poor, sp95)["poor_recall"],
        "test_y": y_poor[test].tolist(),
        "test_poor_score": test_poor.tolist(),
        "val_y": y_poor[val].tolist(),
        "val_poor_score": val_poor.tolist(),
    }


def _run_random_oversampling(root: Path) -> list[dict[str, Any]]:
    frame = _feature_frame(root)
    cols = [f"{lead}__{name}" for lead in ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6") for name in SELECTED5]
    train = frame["split"].eq("train").to_numpy()
    val = frame["split"].eq("val").to_numpy()
    test = frame["split"].eq("test").to_numpy()
    y_poor = frame["y"].astype(int).eq(-1).astype(int).to_numpy()
    train_idx = np.flatnonzero(train)
    poor_idx = train_idx[y_poor[train_idx] == 1]
    acceptable_n = int(np.sum(y_poor[train_idx] == 0))
    rows = []
    for seed in range(20260876, 20260886):
        rng = np.random.default_rng(seed)
        fit_idx = np.concatenate([train_idx, rng.choice(poor_idx, size=acceptable_n - len(poor_idx), replace=True)])
        model = SVMRBF(SVMConfig(seed=seed, use_standard_scaler=False))
        model.fit_fixed(frame.loc[fit_idx, cols].to_numpy(float), 1 - y_poor[fit_idx], C=1.0, gamma=0.14)
        val_poor = 1.0 - model.predict_proba(frame.loc[val, cols].to_numpy(float))
        test_poor = 1.0 - model.predict_proba(frame.loc[test, cols].to_numpy(float))
        threshold, _ = _threshold(y_poor[val], val_poor)
        row = {"construction": "random_oversampling", "model": "selected5_svm", "seed": seed, **_binary_metrics(y_poor[test], test_poor, threshold)}
        row.update({"val_y": y_poor[val].tolist(), "val_poor_score": val_poor.tolist(), "test_y": y_poor[test].tolist(), "test_poor_score": test_poor.tolist()})
        row["sp95_threshold"] = _sp95_threshold(y_poor[val], val_poor)
        row["poor_recall_at_sp95"] = _binary_metrics(y_poor[test], test_poor, row["sp95_threshold"])["poor_recall"]
        rows.append(row)
    return rows


def _waveform_data(root: Path, protocol: pd.DataFrame, x: np.ndarray) -> None:
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    protocol.to_csv(data / "protocol_gapfill.csv", index=False)
    np.savez_compressed(data / "signals.npz", X=x.astype(np.float32))
    features = pd.concat([protocol.reset_index(drop=True), sqi12.feature_frame(x).reset_index(drop=True)], axis=1)
    features.to_csv(data / "features.csv", index=False)


def _seed_root(source: Path, target: Path) -> None:
    target_data = target / "data"
    target_data.mkdir(parents=True, exist_ok=True)
    for name in ("protocol_gapfill.csv", "features.csv", "signals.npz"):
        src = source / "data" / name
        dst = target_data / name
        if dst.exists():
            continue
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def _run_conformers(
    paths: Paths,
    arm: str,
    protocol: pd.DataFrame,
    x: np.ndarray,
    *,
    device: str,
    force: bool,
    output_root: Path | None = None,
) -> list[dict[str, Any]]:
    arm_root = output_root or _out(paths) / "arms" / arm
    base = arm_root / "waveform_base"
    if not (base / "data" / "features.csv").exists() or force:
        _waveform_data(base, protocol, x)
    rows = []
    for seed in SEEDS:
        root = arm_root / f"waveform_seed{seed}"
        _seed_root(base, root)
        sp = sqi12.Paths(root)
        pred_path = sp.models / "predictions.csv"
        if force or not pred_path.exists():
            cfg = sqi12.TrainConfig(
                epochs=10,
                patience=10,
                batch_size=24,
                seed=seed,
                device=device,
                bad_class_weight=1.50,
                lr=1.5e-4,
                factor_weight=0.06,
                local_weight=0.03,
            )
            active_cfg = cfg
            try:
                sqi12.cmd_train(sp, run=True, cfg=cfg)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                active_cfg = sqi12.TrainConfig(**{**cfg.__dict__, "batch_size": 12, "grad_accum_steps": 2})
                sqi12.cmd_train(sp, run=True, cfg=active_cfg)
                write_json(root / "validation_only_rescue.json", {"reason": "oom_batch_24_to_12_grad_accum_2"})
            except FloatingPointError:
                torch.cuda.empty_cache()
                active_cfg = sqi12.TrainConfig(**{**cfg.__dict__, "lr": cfg.lr / 2.0})
                sqi12.cmd_train(sp, run=True, cfg=active_cfg)
                write_json(root / "validation_only_rescue.json", {"reason": "nonfinite_lr_1.5e-4_to_7.5e-5"})
            metrics = json.loads((sp.models / "metrics.json").read_text(encoding="utf-8"))
            history = pd.read_csv(sp.models / "history.csv")
            extend = (
                int(metrics.get("best_epoch", 0)) == 10
                and len(history) >= 3
                and "val_loss" in history
                and float(history.iloc[-1]["val_loss"]) < float(history.iloc[-3]["val_loss"])
            )
            if extend:
                original = root / "models_original_10_epochs"
                shutil.copytree(sp.models, original, dirs_exist_ok=True)
                rescue_cfg = sqi12.TrainConfig(**{**active_cfg.__dict__, "epochs": 15, "patience": 15})
                sqi12.cmd_train(sp, run=True, cfg=rescue_cfg)
                write_json(
                    root / "validation_only_rescue.json",
                    {"reason": "best_epoch_at_10_and_validation_loss_decreasing", "original_outputs": str(original)},
                )
        pred = pd.read_csv(pred_path)
        val = pred["split"].eq("val").to_numpy()
        test = pred["split"].eq("test").to_numpy()
        y = pred["y"].astype(int).eq(0).astype(int).to_numpy()
        poor_score = 1.0 - pred["prob_acceptable"].to_numpy(float)
        threshold, _ = _threshold(y[val], poor_score[val])
        row = {"construction": arm, "model": "conformer", "seed": seed, **_binary_metrics(y[test], poor_score[test], threshold)}
        row["sp95_threshold"] = _sp95_threshold(y[val], poor_score[val])
        row["poor_recall_at_sp95"] = _binary_metrics(y[test], poor_score[test], row["sp95_threshold"])["poor_recall"]
        row["val_y"] = y[val].tolist()
        row["val_poor_score"] = poor_score[val].tolist()
        row["test_y"] = y[test].tolist()
        row["test_poor_score"] = poor_score[test].tolist()
        rows.append(row)
    return rows


def _ensemble(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, Any]]]:
    rows = []
    arrays: dict[tuple[str, str], dict[str, Any]] = {}
    for (construction, model), group in raw.groupby(["construction", "model"]):
        val_y = np.asarray(group.iloc[0]["val_y"], dtype=int)
        test_y = np.asarray(group.iloc[0]["test_y"], dtype=int)
        val_score = np.mean([np.asarray(value, dtype=float) for value in group["val_poor_score"]], axis=0)
        test_score = np.mean([np.asarray(value, dtype=float) for value in group["test_poor_score"]], axis=0)
        threshold, _ = _threshold(val_y, val_score)
        sp95 = _sp95_threshold(val_y, val_score)
        metrics = _binary_metrics(test_y, test_score, threshold)
        metrics["poor_recall_at_sp95"] = _binary_metrics(test_y, test_score, sp95)["poor_recall"]
        rows.append({"construction": construction, "model": model, **metrics, "sp95_threshold": sp95, "seeds": len(group)})
        arrays[(construction, model)] = {"y": test_y, "score": test_score, "threshold": threshold}
    return pd.DataFrame(rows), arrays


def _paired_comparisons(arrays: dict[tuple[str, str], dict[str, Any]], repeats: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(20260876)
    rows = []
    for model in sorted({key[1] for key in arrays}):
        revised = arrays.get(("revised_smc", model))
        if revised is None:
            continue
        for comparator in ("native", "fixed_synthetic", "random_draw", "random_oversampling"):
            base = arrays.get((comparator, model))
            if base is None:
                continue
            if not np.array_equal(revised["y"], base["y"]):
                raise RuntimeError(f"Set-A paired comparison row mismatch: {model} revised_smc vs {comparator}")
            y = revised["y"]
            pred_r = revised["score"] >= revised["threshold"]
            pred_b = base["score"] >= base["threshold"]
            discord_r = int(np.sum((pred_r == y) & (pred_b != y)))
            discord_b = int(np.sum((pred_r != y) & (pred_b == y)))
            boot = {name: [] for name in ("accuracy", "balanced_accuracy", "poor_recall", "poor_auc")}
            for _ in range(repeats):
                idx = rng.integers(0, len(y), size=len(y))
                if len(np.unique(y[idx])) < 2:
                    continue
                rm = _binary_metrics(y[idx], revised["score"][idx], revised["threshold"])
                bm = _binary_metrics(y[idx], base["score"][idx], base["threshold"])
                for name in boot:
                    boot[name].append(rm[name] - bm[name])
            for name, values in boot.items():
                delta = float(np.mean(values))
                low, high = np.percentile(values, [2.5, 97.5])
                rows.append(
                    {
                        "model": model,
                        "comparison": f"revised_smc-minus-{comparator}",
                        "metric": name,
                        "delta": delta,
                        "ci_low": float(low),
                        "ci_high": float(high),
                        "mcnemar_discordant_revised_correct": discord_r,
                        "mcnemar_discordant_comparator_correct": discord_b,
                        "mcnemar_exact_p": float(binomtest(discord_r, discord_r + discord_b, 0.5).pvalue) if discord_r + discord_b else 1.0,
                    }
                )
    return pd.DataFrame(rows)


def run(paths: Paths, *, force: bool, device: str) -> dict[str, Any]:
    roots = {
        "native": arm_dir(paths, "native_imbalanced"),
        "fixed_synthetic": _fixed_workspace(paths, force=force),
        "random_draw": _workspace(paths, "random_draw", force=force),
        "revised_smc": _workspace(paths, "revised_smc", force=force),
    }
    svm_rows = [_run_svm(name, root) for name, root in roots.items()]
    svm_rows.extend(_run_random_oversampling(roots["native"]))
    conformer_rows = []
    for arm, selection in (("native", None), ("random_draw", "random"), ("revised_smc", "smc")):
        if selection is None:
            protocol, x = _arm_protocol(paths, "native_imbalanced", 0, 2400)
        else:
            protocol, x = _selected_protocol(paths, selection)
        conformer_rows.extend(_run_conformers(paths, arm, protocol, x, device=device, force=force))
    raw = pd.DataFrame(svm_rows + conformer_rows)
    raw.to_json(_out(paths) / "model_runs.json", orient="records", indent=2)
    summary, arrays = _ensemble(raw)
    tables = _out(paths) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables / "seta_revision_model_comparison.csv", index=False)
    paired = _paired_comparisons(arrays)
    paired.to_csv(tables / "seta_revision_paired_bootstrap_mcnemar.csv", index=False)
    result = {
        "model_comparison": summary.to_dict(orient="records"),
        "run_rows": len(raw),
        "paired_comparisons": paired.to_dict(orient="records"),
        "test_scope": "exploratory original-only Set-A test",
    }
    write_json(_out(paths) / "model_summary.json", result)
    return result
