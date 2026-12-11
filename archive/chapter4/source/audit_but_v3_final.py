from __future__ import annotations

import hashlib
import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from src.supplemental_transformer_experiments.chapter4_evidence.common import ROOT, write_json
from src.supplemental_transformer_experiments.chapter4_evidence.revision_but import (
    CLASS_NAMES,
    POLICY,
    _candidate_type,
    _fixed_subject_assignment,
    _model,
    _predict,
    _source,
    _train_deep_once,
)


BASE = ROOT / "outputs" / "transformer" / "supplemental" / "chapter4_evidence_frozen_final"
BUT = BASE / "revision" / "but"
V3 = BUT / "balanced_subject_holdout_v3"
FOLD = V3 / "fold0"
RUNS = V3 / "class_subject_donor_sampler" / "full"
SEED_DIRS = sorted(RUNS.glob("fold0_seed*"))
ACCEPTED_SEED = 20260878


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(y: np.ndarray, probs: np.ndarray) -> dict[str, object]:
    pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    support = cm.sum(1)
    recall = np.divide(np.diag(cm), support, out=np.full(3, np.nan), where=support > 0)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "good_recall": float(recall[0]),
        "medium_recall": float(recall[1]),
        "bad_recall": float(recall[2]),
        "confusion": cm.tolist(),
    }


def disjoint(sets: dict[str, set[object]]) -> bool:
    keys = list(sets)
    return all(not (sets[keys[i]] & sets[keys[j]]) for i in range(len(keys)) for j in range(i + 1, len(keys)))


def clean_reload(seed: int) -> dict[str, object]:
    from src.transformer_pipeline.data_v1_gapfill.support import run_event_factorized_sqi_conformer as evt
    from src.transformer_pipeline.data_v1_gapfill.support import run_gm_mechanism_repair_suite as gm

    run_dir = RUNS / f"fold0_seed{seed}"
    saved = np.load(run_dir / "test_predictions.npz", allow_pickle=True)
    audit = json.loads((run_dir / "train_data_audit.json").read_text(encoding="utf-8"))
    gm.install_patches()
    args = SimpleNamespace(
        policy=POLICY,
        batch_size=24,
        seed=seed,
        max_train_rows=int(audit["max_train_rows"]),
        max_val_rows=0,
        max_test_rows=0,
        record_balanced_sampler=False,
        num_workers=0,
    )
    _, _, test_loader, train_ds = evt.make_loaders(args, V3, 0)
    device = torch.device("cuda")
    model, _ = _model("full", int(train_ds.x.shape[1]), device)
    checkpoint = torch.load(run_dir / "ckpt_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    y, probs = _predict(model, test_loader, device)
    frame = test_loader.dataset.frame.reset_index(drop=True)
    return {
        "seed": seed,
        "rows": int(len(y)),
        "labels_exact": bool(np.array_equal(y, saved["y"])),
        "probabilities_bitwise_exact": bool(np.array_equal(probs, saved["probs"])),
        "probabilities_max_abs_difference": float(np.max(np.abs(probs - saved["probs"]))),
        "idx_exact": bool(np.array_equal(frame["idx"].to_numpy(int), saved["idx"])),
        "record_id_exact": bool(np.array_equal(frame["record_id"].astype(str).to_numpy(), saved["record_id"].astype(str))),
        "reloaded_metrics": metrics(y, probs),
    }


def run() -> None:
    atlas_path = FOLD / "original_region_atlas.csv"
    atlas = pd.read_csv(atlas_path, low_memory=False)
    assignment = json.loads((V3 / "subject_assignment.json").read_text(encoding="utf-8"))
    native_mask = _candidate_type(atlas).eq("original_but")
    native = atlas.loc[native_mask].copy()
    generated = atlas.loc[~native_mask].copy()
    native["subject_id"] = native["record_id"].astype(str).str[:3]

    manifest_rows = []
    for (split, subject, record), part in native.groupby(["split", "subject_id", "record_id"], sort=True):
        manifest_rows.append(
            {
                "split": split,
                "subject_id": str(subject),
                "record_id": str(record),
                "native_windows": int(len(part)),
                **{f"{name}_native": int(part["class_name"].eq(name).sum()) for name in CLASS_NAMES},
            }
        )
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(V3 / "final_audit_split_manifest.csv", index=False)

    active = ("train", "val", "test")
    subject_sets = {split: set(native.loc[native.split.eq(split), "subject_id"].astype(str)) for split in active}
    native_record_sets = {split: set(native.loc[native.split.eq(split), "record_id"].astype(str)) for split in active}
    active_record_sets = {split: set(atlas.loc[atlas.split.eq(split), "record_id"].astype(str)) for split in active}
    source_sets = {split: set(native.loc[native.split.eq(split), "source_idx"].astype(int)) for split in active}
    heldout_subjects = subject_sets["val"] | subject_sets["test"]
    train_generated = generated.loc[generated.split.eq("train")].copy()
    linked_train_donors = set(train_generated["linked_donor_subject_id"].dropna().astype(str))

    source_atlas = pd.read_csv(_source() / "original_region_atlas.csv", low_memory=False)
    source_native = source_atlas.loc[_candidate_type(source_atlas).eq("original_but")].copy()
    source_native["subject_id"] = source_native["record_id"].astype(str).str[:3]
    eligible_test = source_native.loc[source_native.subject_id.isin(assignment["test"])]
    manifest_test = native.loc[native.split.eq("test")]

    prediction_rows = []
    curve_rows = []
    checkpoint_rows = []
    for seed_dir in SEED_DIRS:
        pred_path = seed_dir / "test_predictions.npz"
        ckpt_path = seed_dir / "ckpt_best.pt"
        log_path = seed_dir / "train_log.csv"
        if not (pred_path.exists() and ckpt_path.exists() and log_path.exists()):
            continue
        seed = int(seed_dir.name.rsplit("seed", 1)[1])
        prediction = np.load(pred_path, allow_pickle=True)
        row = {"seed": seed, **metrics(prediction["y"].astype(int), prediction["probs"].astype(float))}
        prediction_rows.append(row)
        log = pd.read_csv(log_path)
        log.insert(0, "seed", seed)
        curve_rows.extend(log.to_dict(orient="records"))
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        expected_best = int(log.loc[log["val_balanced_accuracy"].idxmax(), "epoch"])
        batches = math.ceil(json.loads((seed_dir / "train_data_audit.json").read_text())["selected_train_rows"] / 24)
        steps_per_epoch = math.ceil(batches / 4)
        checkpoint_rows.append(
            {
                "seed": seed,
                "checkpoint_sha256": sha256(ckpt_path),
                "best_epoch": int(checkpoint["best_epoch"]),
                "expected_best_epoch": expected_best,
                "epochs": int(len(log)),
                "batches_per_epoch": batches,
                "optimizer_steps_per_epoch": steps_per_epoch,
                "optimizer_steps_total": steps_per_epoch * len(log),
            }
        )

    seed_metrics = pd.DataFrame(prediction_rows).sort_values("seed")
    seed_metrics.to_csv(V3 / "final_audit_seed_metrics.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(V3 / "final_audit_training_curves.csv", index=False)
    checkpoints = pd.DataFrame(checkpoint_rows).sort_values("seed")
    checkpoints.to_csv(V3 / "final_audit_checkpoints.csv", index=False)
    numeric = ["accuracy", "macro_f1", "balanced_accuracy", "good_recall", "medium_recall", "bad_recall"]
    mean_sd = {
        name: {"mean": float(seed_metrics[name].mean()), "sample_sd": float(seed_metrics[name].std(ddof=1))}
        for name in numeric
    }

    source = inspect.getsource(_fixed_subject_assignment)
    training_source = inspect.getsource(_train_deep_once)
    triage = json.loads((BUT / "balanced_split_triage_ledger.json").read_text(encoding="utf-8"))
    implementation_counts_only = all(term not in source for term in ("prediction", "accuracy", "test_loss", "probs"))
    protocol_selected_without_test_results = not any(
        any(token in key for key in attempt for token in ("accuracy", "loss", "result"))
        for attempt in triage["attempts"]
        if attempt["name"] != "historical_extreme_holdout"
    )
    test_prediction_after_best_load = training_source.index("model.load_state_dict(best_state)") < training_source.index("yt, pt = _predict(model, test_loader")

    previous_path = V3 / "final_audit.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
    reload_result = previous.get("clean_reload") or clean_reload(ACCEPTED_SEED)
    checks = {
        "subject_sets_disjoint": disjoint(subject_sets),
        "native_record_sets_disjoint": disjoint(native_record_sets),
        "all_active_record_sets_disjoint": disjoint(active_record_sets),
        "native_source_windows_disjoint": disjoint(source_sets),
        "train_generated_donors_are_train_subjects": linked_train_donors <= subject_sets["train"],
        "train_generated_donors_exclude_heldout_subjects": not (linked_train_donors & heldout_subjects),
        "validation_native_only": bool(native_mask[atlas.split.eq("val")].all()),
        "test_native_only": bool(native_mask[atlas.split.eq("test")].all()),
        "eligible_test_count_exact": int(len(eligible_test)) == int(len(manifest_test)) == 408,
        "eligible_test_idx_exact": set(eligible_test["idx"].astype(int)) == set(manifest_test["idx"].astype(int)),
        "saved_prediction_count_exact": bool((seed_metrics["n"] == 408).all()),
        "split_objective_implementation_uses_native_counts_only": implementation_counts_only,
        "protocol_selected_without_model_or_test_results": protocol_selected_without_test_results,
        "checkpoint_best_epoch_matches_validation_argmax": bool((checkpoints.best_epoch == checkpoints.expected_best_epoch).all()),
        "test_prediction_occurs_after_best_checkpoint_load": test_prediction_after_best_load,
        "accepted_seed_uses_raw_direct_softmax_without_calibration": not (RUNS / f"fold0_seed{ACCEPTED_SEED}" / "validation_only_calibration.json").exists(),
        "clean_reload_exact": all(
            reload_result[name]
            for name in ("labels_exact", "probabilities_bitwise_exact", "idx_exact", "record_id_exact")
        ),
        "all_completed_seeds_reported": set(seed_metrics.seed.astype(int))
        == {int(path.name.rsplit("seed", 1)[1]) for path in SEED_DIRS if (path / "test_predictions.npz").exists()},
    }
    blocking = [name for name, passed in checks.items() if not passed]
    result = {
        "status": "PASS" if not blocking else "FAIL",
        "freeze_and_start_remaining_models": not blocking,
        "blocking_checks": blocking,
        "split_manifest": {"path": str(atlas_path), "sha256": sha256(atlas_path)},
        "assignment": assignment,
        "checks": checks,
        "eligible_native_test_windows": int(len(eligible_test)),
        "test_subsampling": {"max_test_rows": 0, "occurred": False},
        "checkpoint_selection_rule": "strict maximum validation balanced accuracy; first epoch wins exact ties",
        "checkpoint_audit": checkpoints.to_dict(orient="records"),
        "seed_metrics": prediction_rows,
        "mean_sd_all_completed_seeds": mean_sd,
        "clean_reload": reload_result,
        "selection_history": triage,
        "historical_stress_test": json.loads((BUT / "full_gate_summary.json").read_text(encoding="utf-8")),
    }
    write_json(V3 / "final_audit.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run()
