from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from . import but_frozen_anchor_models as frozen
from . import revision_but as rb
from .common import Paths, ROOT, write_json


TUNING_SEED = 20260882
FORMAL_SEEDS = (20260882, 20260883, 20260884)
SAMPLES_PER_EPOCH = 24_930
WEIGHT_DECAY = 2e-4
LR_CANDIDATES = (
    ("lr_7p5e5", 7.5e-5),
    ("lr_1e4", 1.0e-4),
    ("lr_1p5e4", 1.5e-4),
)
AUXILIARY_HALF = {
    "factor_weight": 0.08,
    "local_weight": 0.07,
    "artifact_weight": 0.07,
    "subtype_weight": 0.01,
}
SCHEDULE_GATE_DELTA = 0.002
OPTIMIZER_GATE_DELTA = 0.002
DROPOUT_GATE_DELTA = 0.002
SCHEDULE_CANDIDATES = (
    (
        "warmup1_cosine_1e4",
        1.0e-4,
        {"name": "warmup_cosine", "warmup_epochs": 1, "start_lr": 1.0e-5, "min_lr": 1.0e-5},
    ),
    (
        "warmup2_cosine_1p5e4",
        1.5e-4,
        {"name": "warmup_cosine", "warmup_epochs": 2, "start_lr": 1.5e-5, "min_lr": 7.5e-6},
    ),
)


def _default_data_root() -> Path:
    return ROOT / "outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/but"


def _default_base_root() -> Path:
    return _default_data_root() / "frozen_anchor_exact30_models"


def _default_out() -> Path:
    return _default_base_root() / "conformer_tuning_v1"


def _run_dir(candidate_root: Path, seed: int, kind: str = "full") -> Path:
    return candidate_root / "class_subject_donor_sampler" / kind / f"fold0_seed{seed}"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def _validation_only_split(split_root: Path, out: Path) -> Path:
    target = out / "validation_only_split" / "fold0"
    atlas_out = target / "original_region_atlas.csv"
    source_out = target / "source_protocol.json"
    manifest_path = out / "validation_only_split_manifest.json"
    source_atlas = split_root / "fold0/original_region_atlas.csv"
    source_protocol = split_root / "fold0/source_protocol.json"
    source_hash = rb._sha256(source_atlas)
    if manifest_path.exists() and atlas_out.exists() and source_out.exists():
        manifest = _read_json(manifest_path)
        if (
            manifest.get("source_atlas_sha256") != source_hash
            or manifest.get("validation_atlas_sha256") != rb._sha256(atlas_out)
        ):
            raise RuntimeError("validation-only split hash mismatch")
        return target.parent
    frame = pd.read_csv(source_atlas, low_memory=False)
    frame = frame.loc[frame["split"].astype(str).isin(["train", "val"])].copy()
    if set(frame["split"].astype(str)) != {"train", "val"}:
        raise RuntimeError("validation-only atlas must contain train and validation rows")
    target.mkdir(parents=True, exist_ok=True)
    frame.to_csv(atlas_out, index=False, lineterminator="\n")
    write_json(source_out, _read_json(source_protocol))
    manifest = {
        "status": "frozen",
        "source_atlas_sha256": source_hash,
        "validation_atlas_sha256": rb._sha256(atlas_out),
        "rows": int(len(frame)),
        "split_counts": frame["split"].astype(str).value_counts().to_dict(),
        "test_rows_present": False,
        "test_labels_present": False,
    }
    _write_json_atomic(manifest_path, manifest)
    return target.parent


def _candidate_result(
    name: str,
    lr: float,
    candidate_root: Path,
    *,
    epochs: int = 10,
    scheduler_config: dict[str, Any] | None = None,
    optimizer_policy: str = "all_parameters",
    expected_dropout: float | None = None,
) -> dict[str, Any]:
    run_dir = _run_dir(candidate_root, TUNING_SEED)
    completion = run_dir / "validation_only_complete.json"
    checkpoint = run_dir / "ckpt_best.pt"
    log_path = run_dir / "train_log.csv"
    audit_path = run_dir / "train_data_audit.json"
    for path in (completion, checkpoint, log_path, audit_path):
        if not path.exists():
            raise FileNotFoundError(path)
    if (run_dir / "test_predictions.npz").exists():
        raise RuntimeError(f"validation candidate {name} accessed test predictions")
    audit = _read_json(audit_path)
    if audit.get("test_accessed") is not False:
        raise RuntimeError(f"validation candidate {name} is not test-blind")
    if int(audit.get("requested_epochs", 10)) != epochs or audit.get("lr_scheduler") != scheduler_config:
        raise RuntimeError(f"validation candidate {name} has the wrong schedule contract")
    if audit.get("optimizer_policy", "all_parameters") != optimizer_policy:
        raise RuntimeError(f"validation candidate {name} has the wrong optimizer policy")
    actual_dropout = audit.get("model_meta", {}).get("actual_dropout")
    if expected_dropout is not None and not np.isclose(
        float(actual_dropout), float(expected_dropout), atol=1e-12
    ):
        raise RuntimeError(f"validation candidate {name} did not use the requested dropout")
    log = pd.read_csv(log_path)
    score = float(log["val_balanced_accuracy"].max())
    best_epoch = int(log.loc[log["val_balanced_accuracy"].idxmax(), "epoch"])
    recorded = _read_json(completion)
    if not np.isclose(score, float(recorded["best_validation_balanced_accuracy"]), atol=1e-12):
        raise RuntimeError(f"validation score mismatch for {name}")
    return {
        "name": name,
        "requested_learning_rate": float(lr),
        "learning_rate": float(audit["learning_rate"]),
        "weight_decay": WEIGHT_DECAY,
        "epochs": int(epochs),
        "lr_scheduler": scheduler_config,
        "optimizer_policy": optimizer_policy,
        "actual_dropout": actual_dropout,
        "seed": TUNING_SEED,
        "best_validation_balanced_accuracy": score,
        "best_epoch": best_epoch,
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": rb._sha256(checkpoint),
        "train_log_path": str(log_path.resolve()),
        "train_log_sha256": rb._sha256(log_path),
        "test_accessed": False,
    }


def _select_candidate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    order = {name: index for index, (name, _) in enumerate(LR_CANDIDATES)}
    return max(rows, key=lambda row: (float(row["best_validation_balanced_accuracy"]), -order[str(row["name"])]))


def _select_schedule_candidate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    order = {name: index for index, (name, _, _) in enumerate(SCHEDULE_CANDIDATES)}
    return max(rows, key=lambda row: (float(row["best_validation_balanced_accuracy"]), -order[str(row["name"])]))


def schedule_validation(split_root: Path, out: Path, device: str) -> dict[str, Any]:
    sweep_root = out / "validation_schedule"
    baseline_root = sweep_root / "fixed_suite_constant_lr"
    rb._train_deep(
        "full",
        0,
        TUNING_SEED,
        split_root,
        baseline_root,
        device,
        sampler_mode="class_subject_donor",
        max_train_rows=rb.WINDOW_FULL_BUDGET,
        samples_per_epoch=SAMPLES_PER_EPOCH,
        lr=1.0e-4,
        weight_decay=WEIGHT_DECAY,
        config_overrides={"lr": 1.0e-4, "weight_decay": WEIGHT_DECAY},
        evaluate_test=False,
        epochs=10,
        allow_epoch_extension=False,
    )
    baseline = _candidate_result("fixed_suite_constant_lr", 1.0e-4, baseline_root, epochs=10)
    rows: list[dict[str, Any]] = []
    for name, lr, scheduler_config in SCHEDULE_CANDIDATES:
        candidate_root = sweep_root / name
        rb._train_deep(
            "full",
            0,
            TUNING_SEED,
            split_root,
            candidate_root,
            device,
            sampler_mode="class_subject_donor",
            max_train_rows=rb.WINDOW_FULL_BUDGET,
            samples_per_epoch=SAMPLES_PER_EPOCH,
            lr=lr,
            weight_decay=WEIGHT_DECAY,
            config_overrides={"lr": lr, "weight_decay": WEIGHT_DECAY},
            evaluate_test=False,
            epochs=15,
            scheduler_config=scheduler_config,
            allow_epoch_extension=False,
        )
        rows.append(
            _candidate_result(
                name,
                lr,
                candidate_root,
                epochs=15,
                scheduler_config=scheduler_config,
            )
        )
        _write_json_atomic(
            out / "validation_schedule_progress.json",
            {"status": "running", "baseline": baseline, "candidates": rows},
        )
    selected = _select_schedule_candidate(rows)
    delta = float(
        selected["best_validation_balanced_accuracy"]
        - baseline["best_validation_balanced_accuracy"]
    )
    passed = delta >= SCHEDULE_GATE_DELTA
    result = {
        "status": "passed" if passed else "gate_failed",
        "scope": "post-test exploratory validation-only convergence diagnostic",
        "selection_rule": "maximum validation balanced accuracy on seed 20260882; candidate-order tie break",
        "baseline": baseline,
        "minimum_required_validation_delta": SCHEDULE_GATE_DELTA,
        "validation_delta": delta,
        "passes_validation_gate": passed,
        "test_accessed_during_selection": False,
        "test_evaluated": False,
        "candidates": rows,
        "selected": selected,
    }
    _write_json_atomic(out / "validation_schedule.json", result)
    return result


def optimizer_validation(split_root: Path, out: Path, device: str) -> dict[str, Any]:
    schedule = _read_json(out / "validation_schedule.json")
    baseline = schedule["selected"]
    candidate_root = out / "optimizer_sensitivity" / "no_decay_norm_bias_query"
    lr = float(baseline["learning_rate"])
    scheduler_config = dict(baseline["lr_scheduler"])
    rb._train_deep(
        "full",
        0,
        TUNING_SEED,
        split_root,
        candidate_root,
        device,
        sampler_mode="class_subject_donor",
        max_train_rows=rb.WINDOW_FULL_BUDGET,
        samples_per_epoch=SAMPLES_PER_EPOCH,
        lr=lr,
        weight_decay=WEIGHT_DECAY,
        config_overrides={"lr": lr, "weight_decay": WEIGHT_DECAY},
        evaluate_test=False,
        epochs=int(baseline["epochs"]),
        scheduler_config=scheduler_config,
        allow_epoch_extension=False,
        optimizer_policy="no_decay_norm_bias_query",
    )
    candidate = _candidate_result(
        "no_decay_norm_bias_query",
        lr,
        candidate_root,
        epochs=int(baseline["epochs"]),
        scheduler_config=scheduler_config,
        optimizer_policy="no_decay_norm_bias_query",
    )
    delta = float(
        candidate["best_validation_balanced_accuracy"]
        - baseline["best_validation_balanced_accuracy"]
    )
    result = {
        "status": "passed" if delta >= OPTIMIZER_GATE_DELTA else "gate_failed",
        "scope": "post-test exploratory validation-only optimizer sensitivity",
        "baseline": baseline,
        "candidate": candidate,
        "validation_delta": delta,
        "minimum_required_validation_delta": OPTIMIZER_GATE_DELTA,
        "passes_validation_gate": delta >= OPTIMIZER_GATE_DELTA,
        "selection_data": "validation only",
        "test_evaluated": False,
    }
    _write_json_atomic(out / "optimizer_sensitivity.json", result)
    return result


def dropout_validation(split_root: Path, out: Path, device: str) -> dict[str, Any]:
    schedule = _read_json(out / "validation_schedule.json")
    baseline = schedule["selected"]
    candidate_root = out / "dropout_sensitivity" / "dropout_0p12_wired"
    lr = float(baseline["learning_rate"])
    scheduler_config = dict(baseline["lr_scheduler"])
    overrides = {"lr": lr, "weight_decay": WEIGHT_DECAY, "dropout": 0.12}
    rb._train_deep(
        "full",
        0,
        TUNING_SEED,
        split_root,
        candidate_root,
        device,
        sampler_mode="class_subject_donor",
        max_train_rows=rb.WINDOW_FULL_BUDGET,
        samples_per_epoch=SAMPLES_PER_EPOCH,
        lr=lr,
        weight_decay=WEIGHT_DECAY,
        config_overrides=overrides,
        evaluate_test=False,
        epochs=int(baseline["epochs"]),
        scheduler_config=scheduler_config,
        allow_epoch_extension=False,
    )
    candidate = _candidate_result(
        "dropout_0p12_wired",
        lr,
        candidate_root,
        epochs=int(baseline["epochs"]),
        scheduler_config=scheduler_config,
        expected_dropout=0.12,
    )
    delta = float(
        candidate["best_validation_balanced_accuracy"]
        - baseline["best_validation_balanced_accuracy"]
    )
    passed = delta >= DROPOUT_GATE_DELTA
    result = {
        "status": "passed" if passed else "gate_failed",
        "scope": "post-test exploratory validation-only dropout plumbing sensitivity",
        "implementation_audit": (
            "the frozen baseline configuration declared dropout=0.12, but the model "
            "constructor used its hard-coded/default dropout=0.08"
        ),
        "baseline": {**baseline, "actual_dropout": 0.08},
        "candidate": candidate,
        "validation_delta": delta,
        "minimum_required_validation_delta": DROPOUT_GATE_DELTA,
        "passes_validation_gate": passed,
        "selection_data": "validation only",
        "test_evaluated": False,
    }
    _write_json_atomic(out / "dropout_sensitivity.json", result)
    return result


def tune(split_root: Path, out: Path, device: str) -> dict[str, Any]:
    sweep_root = out / "validation_sweep"
    rows: list[dict[str, Any]] = []
    for name, lr in LR_CANDIDATES:
        candidate_root = sweep_root / name
        rb._train_deep(
            "full",
            0,
            TUNING_SEED,
            split_root,
            candidate_root,
            device,
            sampler_mode="class_subject_donor",
            max_train_rows=rb.WINDOW_FULL_BUDGET,
            samples_per_epoch=SAMPLES_PER_EPOCH,
            lr=lr,
            weight_decay=WEIGHT_DECAY,
            config_overrides={"lr": lr, "weight_decay": WEIGHT_DECAY},
            evaluate_test=False,
        )
        rows.append(_candidate_result(name, lr, candidate_root))
        _write_json_atomic(out / "validation_sweep_progress.json", {"status": "running", "candidates": rows})
    selected = _select_candidate(rows)
    result = {
        "status": "passed",
        "selection_scope": "post_hoc exploratory, validation-only",
        "selection_rule": "maximum validation balanced accuracy on seed 20260882; candidate-order tie break",
        "test_accessed_during_selection": False,
        "candidates": rows,
        "selected": selected,
    }
    _write_json_atomic(out / "validation_sweep.json", result)
    return result


def auxiliary_half_validation(split_root: Path, out: Path, device: str) -> dict[str, Any]:
    """Run the one pre-identified auxiliary-loss sensitivity without test evaluation."""
    sweep = _read_json(out / "validation_sweep.json")
    selected = sweep["selected"]
    lr = float(selected["learning_rate"])
    candidate_root = out / "auxiliary_half_validation"
    overrides = {"lr": lr, "weight_decay": WEIGHT_DECAY, **AUXILIARY_HALF}
    rb._train_deep(
        "full",
        0,
        TUNING_SEED,
        split_root,
        candidate_root,
        device,
        sampler_mode="class_subject_donor",
        max_train_rows=rb.WINDOW_FULL_BUDGET,
        samples_per_epoch=SAMPLES_PER_EPOCH,
        lr=lr,
        weight_decay=WEIGHT_DECAY,
        config_overrides=overrides,
        evaluate_test=False,
    )
    candidate = _candidate_result("lr_1e4_auxiliary_half", lr, candidate_root)
    baseline_score = float(selected["best_validation_balanced_accuracy"])
    result = {
        "status": "passed",
        "scope": "post-test exploratory sensitivity proposed by the pre-run loss audit",
        "selection_data": "validation only",
        "test_evaluated": False,
        "auxiliary_weights": AUXILIARY_HALF,
        "candidate": candidate,
        "frozen_lr_baseline_validation_balanced_accuracy": baseline_score,
        "validation_delta": float(candidate["best_validation_balanced_accuracy"] - baseline_score),
        "passes_validation_gate": bool(candidate["best_validation_balanced_accuracy"] > baseline_score),
        "gate_rule": "evaluate no test unless validation balanced accuracy exceeds the frozen LR-only candidate",
    }
    _write_json_atomic(out / "auxiliary_half_validation.json", result)
    return result


def freeze_auxiliary_half_checkpoints(
    split_root: Path, out: Path, device: str
) -> tuple[dict[str, Any], Path]:
    gate = _read_json(out / "auxiliary_half_validation.json")
    if gate.get("passes_validation_gate") is not True:
        raise RuntimeError("auxiliary-half candidate did not pass its frozen validation gate")
    manifest_path = out / "auxiliary_half_checkpoint_manifest.json"
    if manifest_path.exists():
        return _verify_manifest(manifest_path), manifest_path
    candidate_root = out / "auxiliary_half_validation"
    lr = float(gate["candidate"]["learning_rate"])
    overrides = {"lr": lr, "weight_decay": WEIGHT_DECAY, **AUXILIARY_HALF}
    for seed in FORMAL_SEEDS:
        rb._train_deep(
            "full",
            0,
            seed,
            split_root,
            candidate_root,
            device,
            sampler_mode="class_subject_donor",
            max_train_rows=rb.WINDOW_FULL_BUDGET,
            samples_per_epoch=SAMPLES_PER_EPOCH,
            lr=lr,
            weight_decay=WEIGHT_DECAY,
            config_overrides=overrides,
            evaluate_test=False,
        )
    checkpoints = []
    for seed in FORMAL_SEEDS:
        run_dir = _run_dir(candidate_root, seed)
        audit = _read_json(run_dir / "train_data_audit.json")
        if audit.get("test_accessed") is not False or (run_dir / "test_predictions.npz").exists():
            raise RuntimeError(f"auxiliary-half seed {seed} accessed test before checkpoint freeze")
        checkpoint = run_dir / "ckpt_best.pt"
        log_path = run_dir / "train_log.csv"
        complete = _read_json(run_dir / "validation_only_complete.json")
        checkpoints.append(
            {
                "seed": seed,
                "checkpoint_path": str(checkpoint.resolve()),
                "checkpoint_sha256": rb._sha256(checkpoint),
                "train_log_path": str(log_path.resolve()),
                "train_log_sha256": rb._sha256(log_path),
                "best_epoch": int(complete["best_epoch"]),
                "best_validation_balanced_accuracy": float(complete["best_validation_balanced_accuracy"]),
                "test_accessed_at_freeze": False,
            }
        )
    manifest = {
        "status": "frozen",
        "protocol": "post-test exploratory auxiliary-half validation gate",
        "training_split_atlas_path": str((split_root / "fold0/original_region_atlas.csv").resolve()),
        "split_atlas_sha256": rb._sha256(split_root / "fold0/original_region_atlas.csv"),
        "selected_candidate": gate["candidate"],
        "auxiliary_weights": AUXILIARY_HALF,
        "formal_seeds": list(FORMAL_SEEDS),
        "checkpoints": checkpoints,
        "test_labels_not_used_for_tuning_or_checkpoint_selection": True,
    }
    _write_json_atomic(manifest_path, manifest)
    return _verify_manifest(manifest_path), manifest_path


def evaluate_auxiliary_half(
    data_root: Path,
    training_split_root: Path,
    test_split_root: Path,
    out: Path,
    device: str,
) -> dict[str, Any]:
    manifest, manifest_path = freeze_auxiliary_half_checkpoints(training_split_root, out, device)
    candidate_root = out / "auxiliary_half_validation"
    for seed in FORMAL_SEEDS:
        rb._evaluate_deep_checkpoint(
            "full", 0, seed, test_split_root, candidate_root, device, frozen_manifest=manifest_path
        )
    balanced = frozen._balanced_indices(data_root, test_split_root)
    auxiliary, _ = rb._run_deep_matrix_v2(
        Paths(out),
        test_split_root,
        candidate_root,
        balanced,
        list(FORMAL_SEEDS),
        kinds=("full",),
        device=device,
        samples_per_epoch=SAMPLES_PER_EPOCH,
        train_kwargs={
            "lr": float(manifest["selected_candidate"]["learning_rate"]),
            "weight_decay": WEIGHT_DECAY,
            "config_overrides": {
                "lr": float(manifest["selected_candidate"]["learning_rate"]),
                "weight_decay": WEIGHT_DECAY,
                **AUXILIARY_HALF,
            },
        },
    )
    fixed = _read_json(out / "comparison_summary.json")["resnet_fixed_baseline"]
    aux_values = auxiliary["full"]
    aux_mean = float(aux_values["mean_sd"]["accuracy"]["mean"])
    resnet_mean = float(fixed["mean_sd"]["accuracy"]["mean"])
    result = {
        "status": "passed",
        "scope": "post-test exploratory; validation-gated auxiliary-loss sensitivity",
        "validation_gate": _read_json(out / "auxiliary_half_validation.json"),
        "auxiliary_half_conformer": aux_values,
        "resnet_fixed_baseline": fixed,
        "mean_accuracy_delta_conformer_minus_resnet": aux_mean - resnet_mean,
        "conformer_beats_resnet_on_mean_test_accuracy": aux_mean > resnet_mean,
        "all_completed_seeds_retained": True,
        "checkpoint_manifest_path": str(manifest_path.resolve()),
        "checkpoint_manifest_sha256": rb._sha256(manifest_path),
    }
    _write_json_atomic(out / "auxiliary_half_comparison.json", result)
    return result


def evaluate_plain_cnn(
    data_root: Path,
    split_root: Path,
    out: Path,
    device: str,
) -> dict[str, Any]:
    balanced = frozen._balanced_indices(data_root, split_root)
    plain_root = out / "plain_cnn"
    plain, _ = rb._run_deep_matrix_v2(
        Paths(out),
        split_root,
        plain_root,
        balanced,
        list(FORMAL_SEEDS),
        kinds=("plain_cnn",),
        device=device,
        samples_per_epoch=SAMPLES_PER_EPOCH,
        train_kwargs={"lr": 1.5e-4, "weight_decay": WEIGHT_DECAY},
    )
    comparison = _read_json(out / "comparison_summary.json")
    plain_values = plain["plain_cnn"]
    result = {
        "status": "passed",
        "scope": "post-test exploratory plain-CNN diagnostic",
        "architecture": "same convolutional stages as matched ResNet, with residual skips removed",
        "seeds": list(FORMAL_SEEDS),
        "plain_cnn": plain_values,
        "resnet_fixed_baseline": comparison["resnet_fixed_baseline"],
        "lr_only_conformer": comparison["conformer"],
        "all_completed_seeds_retained": True,
    }
    _write_json_atomic(out / "plain_cnn_comparison.json", result)
    return result


def _verify_manifest(manifest_path: Path) -> dict[str, Any]:
    manifest = _read_json(manifest_path)
    if manifest.get("status") != "frozen":
        raise RuntimeError("checkpoint manifest is not frozen")
    if {int(row["seed"]) for row in manifest.get("checkpoints", [])} != set(FORMAL_SEEDS):
        raise RuntimeError("frozen checkpoint manifest has the wrong formal seed set")
    for row in manifest.get("checkpoints", []):
        checkpoint = Path(row["checkpoint_path"])
        if not checkpoint.exists() or rb._sha256(checkpoint) != row["checkpoint_sha256"]:
            raise RuntimeError(f"frozen checkpoint hash mismatch for seed {row.get('seed')}")
        train_log = Path(row["train_log_path"])
        if not train_log.exists() or rb._sha256(train_log) != row["train_log_sha256"]:
            raise RuntimeError(f"frozen train-log hash mismatch for seed {row.get('seed')}")
    if len(manifest.get("checkpoints", [])) != len(FORMAL_SEEDS):
        raise RuntimeError("frozen checkpoint manifest does not contain all formal seeds")
    split_atlas = Path(manifest["training_split_atlas_path"])
    if not split_atlas.exists() or rb._sha256(split_atlas) != manifest["split_atlas_sha256"]:
        raise RuntimeError("frozen training split hash mismatch")
    return manifest


def _schedule_formal_candidate(schedule: dict[str, Any]) -> dict[str, Any]:
    return schedule["selected"] if schedule.get("passes_validation_gate") is True else schedule["baseline"]


def _verify_schedule_seed82(selected: dict[str, Any], candidate_root: Path) -> None:
    run_dir = _run_dir(candidate_root, TUNING_SEED)
    checkpoint = run_dir / "ckpt_best.pt"
    train_log = run_dir / "train_log.csv"
    completion = _read_json(run_dir / "validation_only_complete.json")
    checks = (
        (checkpoint, selected["checkpoint_path"], selected["checkpoint_sha256"]),
        (train_log, selected["train_log_path"], selected["train_log_sha256"]),
    )
    for actual, recorded_path, recorded_hash in checks:
        if actual.resolve() != Path(recorded_path).resolve() or rb._sha256(actual) != recorded_hash:
            raise RuntimeError(f"schedule winner seed {TUNING_SEED} artifact mismatch: {actual.name}")
    if (
        int(completion["best_epoch"]) != int(selected["best_epoch"])
        or not np.isclose(
            float(completion["best_validation_balanced_accuracy"]),
            float(selected["best_validation_balanced_accuracy"]),
            atol=1e-12,
        )
    ):
        raise RuntimeError(f"schedule winner seed {TUNING_SEED} completion metrics mismatch")


def _diagnostic_reference_artifacts(baseline_root: Path) -> dict[str, dict[str, str]]:
    artifacts = {}
    for name, filename, key in (
        ("matched_resnet", "comparison_summary.json", "resnet_fixed_baseline"),
        ("plain_cnn", "plain_cnn_comparison.json", "plain_cnn"),
    ):
        path = baseline_root / filename
        if path.exists():
            artifacts[name] = {
                "path": str(path.resolve()),
                "sha256": rb._sha256(path),
                "json_key": key,
            }
    return artifacts


def freeze_schedule_checkpoints(
    split_root: Path, out: Path, baseline_root: Path, device: str
) -> tuple[dict[str, Any], Path, Path]:
    schedule_path = out / "validation_schedule.json"
    schedule = _read_json(schedule_path)
    selected = _schedule_formal_candidate(schedule)
    candidate_root = out / "validation_schedule" / selected["name"]
    _verify_schedule_seed82(selected, candidate_root)
    reference_artifacts = _diagnostic_reference_artifacts(baseline_root)
    manifest_path = out / "schedule_formal_checkpoint_manifest.json"
    if manifest_path.exists():
        manifest = _verify_manifest(manifest_path)
        if (
            manifest.get("validation_schedule_sha256") != rb._sha256(schedule_path)
            or manifest.get("selected_candidate", {}).get("name") != selected["name"]
            or manifest.get("diagnostic_reference_artifacts", {}) != reference_artifacts
        ):
            raise RuntimeError("schedule-formal manifest does not match the frozen validation decision")
        return manifest, manifest_path, candidate_root

    lr = float(selected["learning_rate"])
    epochs = int(selected["epochs"])
    scheduler_config = selected.get("lr_scheduler")
    overrides = {"lr": lr, "weight_decay": WEIGHT_DECAY}
    for seed in FORMAL_SEEDS:
        rb._train_deep(
            "full",
            0,
            seed,
            split_root,
            candidate_root,
            device,
            sampler_mode="class_subject_donor",
            max_train_rows=rb.WINDOW_FULL_BUDGET,
            samples_per_epoch=SAMPLES_PER_EPOCH,
            lr=lr,
            weight_decay=WEIGHT_DECAY,
            config_overrides=overrides,
            evaluate_test=False,
            epochs=epochs,
            scheduler_config=scheduler_config,
            allow_epoch_extension=False,
        )
    _verify_schedule_seed82(selected, candidate_root)

    checkpoints = []
    for seed in FORMAL_SEEDS:
        run_dir = _run_dir(candidate_root, seed)
        audit_path = run_dir / "train_data_audit.json"
        checkpoint = run_dir / "ckpt_best.pt"
        train_log = run_dir / "train_log.csv"
        completion = _read_json(run_dir / "validation_only_complete.json")
        audit = _read_json(audit_path)
        if audit.get("test_accessed") is not False or (run_dir / "test_predictions.npz").exists():
            raise RuntimeError(f"schedule-formal seed {seed} accessed test before checkpoint freeze")
        checkpoints.append(
            {
                "seed": seed,
                "checkpoint_path": str(checkpoint.resolve()),
                "checkpoint_sha256": rb._sha256(checkpoint),
                "train_log_path": str(train_log.resolve()),
                "train_log_sha256": rb._sha256(train_log),
                "train_data_audit_path": str(audit_path.resolve()),
                "train_data_audit_sha256": rb._sha256(audit_path),
                "best_epoch": int(completion["best_epoch"]),
                "best_validation_balanced_accuracy": float(
                    completion["best_validation_balanced_accuracy"]
                ),
                "test_accessed_at_freeze": False,
            }
        )
    manifest = {
        "status": "frozen",
        "protocol": "post-test exploratory validation-only schedule diagnostic",
        "validation_schedule_path": str(schedule_path.resolve()),
        "validation_schedule_sha256": rb._sha256(schedule_path),
        "gate_passed": bool(schedule.get("passes_validation_gate")),
        "fallback_to_fixed_suite_constant_lr": not bool(schedule.get("passes_validation_gate")),
        "selected_candidate": selected,
        "diagnostic_reference_artifacts": reference_artifacts,
        "training_split_atlas_path": str((split_root / "fold0/original_region_atlas.csv").resolve()),
        "split_atlas_sha256": rb._sha256(split_root / "fold0/original_region_atlas.csv"),
        "formal_seeds": list(FORMAL_SEEDS),
        "checkpoints": checkpoints,
        "test_labels_not_used_for_tuning_or_checkpoint_selection": True,
    }
    _write_json_atomic(manifest_path, manifest)
    return _verify_manifest(manifest_path), manifest_path, candidate_root


def evaluate_schedule_formal(
    data_root: Path,
    training_split_root: Path,
    test_split_root: Path,
    out: Path,
    baseline_root: Path,
    device: str,
) -> dict[str, Any]:
    manifest, manifest_path, candidate_root = freeze_schedule_checkpoints(
        training_split_root, out, baseline_root, device
    )
    selected = manifest["selected_candidate"]
    manifest_sha256 = rb._sha256(manifest_path)
    audit_transitions = []
    for seed in FORMAL_SEEDS:
        entry = next(row for row in manifest["checkpoints"] if int(row["seed"]) == seed)
        audit_path = Path(entry["train_data_audit_path"])
        audit_before = _read_json(audit_path)
        if audit_before.get("test_accessed") is False:
            if rb._sha256(audit_path) != entry["train_data_audit_sha256"]:
                raise RuntimeError(f"schedule-formal seed {seed} pre-test audit hash mismatch")
        elif audit_before.get("test_accessed_after_frozen_manifest_sha256") != manifest_sha256:
            raise RuntimeError(f"schedule-formal seed {seed} test-access transition is not attributable")
        rb._evaluate_deep_checkpoint(
            "full", 0, seed, test_split_root, candidate_root, device, frozen_manifest=manifest_path
        )
        audit_transitions.append(
            {
                "seed": seed,
                "test_accessed_before": bool(audit_before.get("test_accessed")),
                "frozen_audit_sha256": entry["train_data_audit_sha256"],
                "post_test_audit_sha256": rb._sha256(audit_path),
            }
        )
    balanced = frozen._balanced_indices(data_root, test_split_root)
    deep, _ = rb._run_deep_matrix_v2(
        Paths(out),
        test_split_root,
        candidate_root,
        balanced,
        list(FORMAL_SEEDS),
        kinds=("full",),
        device=device,
        samples_per_epoch=SAMPLES_PER_EPOCH,
        train_kwargs={
            "lr": float(selected["learning_rate"]),
            "weight_decay": WEIGHT_DECAY,
            "config_overrides": {
                "lr": float(selected["learning_rate"]),
                "weight_decay": WEIGHT_DECAY,
            },
            "epochs": int(selected["epochs"]),
            "scheduler_config": selected.get("lr_scheduler"),
            "allow_epoch_extension": False,
        },
    )
    conformer = deep["full"]
    conformer_accuracy = float(conformer["mean_sd"]["accuracy"]["mean"])
    references: dict[str, Any] = {}
    for name, artifact in manifest.get("diagnostic_reference_artifacts", {}).items():
        path = Path(artifact["path"])
        if rb._sha256(path) != artifact["sha256"]:
            raise RuntimeError(f"diagnostic reference changed after schedule-formal freeze: {name}")
        reference = _read_json(path)[artifact["json_key"]]
        if reference:
            reference_accuracy = float(reference["mean_sd"]["accuracy"]["mean"])
            references[name] = {
                "scope": "diagnostic reference only; not used for schedule selection",
                "mean_accuracy": reference_accuracy,
                "mean_balanced_accuracy": float(
                    reference["mean_sd"]["balanced_accuracy"]["mean"]
                ),
                "schedule_formal_accuracy_delta": conformer_accuracy - reference_accuracy,
            }
    result = {
        "status": "passed",
        "scope": "post-test exploratory validation-gated schedule diagnostic",
        "selected_candidate": selected,
        "validation_gate_passed": bool(manifest["gate_passed"]),
        "fallback_to_fixed_suite_constant_lr": bool(
            manifest["fallback_to_fixed_suite_constant_lr"]
        ),
        "full_e31": conformer,
        "diagnostic_references": references,
        "test_audit_transitions": audit_transitions,
        "all_completed_seeds_retained": True,
        "checkpoint_manifest_path": str(manifest_path.resolve()),
        "checkpoint_manifest_sha256": rb._sha256(manifest_path),
    }
    _write_json_atomic(out / "schedule_formal_comparison.json", result)
    return result


def freeze_checkpoints(split_root: Path, out: Path, device: str) -> tuple[dict[str, Any], Path]:
    manifest_path = out / "frozen_checkpoint_manifest.json"
    if manifest_path.exists():
        return _verify_manifest(manifest_path), manifest_path
    sweep = _read_json(out / "validation_sweep.json")
    selected = sweep["selected"]
    selected_root = out / "validation_sweep" / selected["name"]
    lr = float(selected["learning_rate"])
    for seed in FORMAL_SEEDS:
        rb._train_deep(
            "full",
            0,
            seed,
            split_root,
            selected_root,
            device,
            sampler_mode="class_subject_donor",
            max_train_rows=rb.WINDOW_FULL_BUDGET,
            samples_per_epoch=SAMPLES_PER_EPOCH,
            lr=lr,
            weight_decay=WEIGHT_DECAY,
            config_overrides={"lr": lr, "weight_decay": WEIGHT_DECAY},
            evaluate_test=False,
        )
    checkpoints = []
    for seed in FORMAL_SEEDS:
        run_dir = _run_dir(selected_root, seed)
        audit = _read_json(run_dir / "train_data_audit.json")
        if audit.get("test_accessed") is not False or (run_dir / "test_predictions.npz").exists():
            raise RuntimeError(f"seed {seed} accessed test before checkpoint freeze")
        checkpoint = run_dir / "ckpt_best.pt"
        log_path = run_dir / "train_log.csv"
        complete = _read_json(run_dir / "validation_only_complete.json")
        checkpoints.append(
            {
                "seed": seed,
                "checkpoint_path": str(checkpoint.resolve()),
                "checkpoint_sha256": rb._sha256(checkpoint),
                "train_log_path": str(log_path.resolve()),
                "train_log_sha256": rb._sha256(log_path),
                "best_epoch": int(complete["best_epoch"]),
                "best_validation_balanced_accuracy": float(complete["best_validation_balanced_accuracy"]),
                "test_accessed_at_freeze": False,
            }
        )
    manifest = {
        "status": "frozen",
        "protocol": "post_hoc exploratory validation-only Conformer tuning",
        "training_split_atlas_path": str((split_root / "fold0/original_region_atlas.csv").resolve()),
        "split_atlas_sha256": rb._sha256(split_root / "fold0/original_region_atlas.csv"),
        "selected_candidate": selected,
        "formal_seeds": list(FORMAL_SEEDS),
        "checkpoints": checkpoints,
        "test_labels_not_used_for_tuning_or_checkpoint_selection": True,
    }
    _write_json_atomic(manifest_path, manifest)
    return _verify_manifest(manifest_path), manifest_path


def evaluate(
    data_root: Path,
    training_split_root: Path,
    test_split_root: Path,
    out: Path,
    device: str,
) -> dict[str, Any]:
    manifest, manifest_path = freeze_checkpoints(training_split_root, out, device)
    selected = manifest["selected_candidate"]
    selected_root = out / "validation_sweep" / selected["name"]
    for seed in FORMAL_SEEDS:
        rb._evaluate_deep_checkpoint(
            "full", 0, seed, test_split_root, selected_root, device, frozen_manifest=manifest_path
        )
    balanced = frozen._balanced_indices(data_root, test_split_root)
    full, _ = rb._run_deep_matrix_v2(
        Paths(out),
        test_split_root,
        selected_root,
        balanced,
        list(FORMAL_SEEDS),
        kinds=("full",),
        device=device,
        samples_per_epoch=SAMPLES_PER_EPOCH,
        train_kwargs={
            "lr": float(selected["learning_rate"]),
            "weight_decay": WEIGHT_DECAY,
            "config_overrides": {
                "lr": float(selected["learning_rate"]),
                "weight_decay": WEIGHT_DECAY,
            },
        },
    )
    resnet_root = out / "paired_seeded_resnet"
    resnet, _ = rb._run_deep_matrix_v2(
        Paths(out),
        test_split_root,
        resnet_root,
        balanced,
        list(FORMAL_SEEDS),
        kinds=("cnn",),
        device=device,
        samples_per_epoch=SAMPLES_PER_EPOCH,
        train_kwargs={"lr": 1.5e-4, "weight_decay": WEIGHT_DECAY},
    )
    full_mean = float(full["full"]["mean_sd"]["accuracy"]["mean"])
    resnet_mean = float(resnet["cnn"]["mean_sd"]["accuracy"]["mean"])
    result = {
        "status": "passed",
        "interpretation_scope": "post_hoc exploratory validation tuning; not a preregistered confirmatory comparison",
        "selected_learning_rate": float(selected["learning_rate"]),
        "conformer": full["full"],
        "resnet_fixed_baseline": resnet["cnn"],
        "mean_accuracy_delta_conformer_minus_resnet": full_mean - resnet_mean,
        "conformer_beats_resnet_on_mean_test_accuracy": full_mean > resnet_mean,
        "all_completed_seeds_retained": True,
        "checkpoint_manifest_path": str(manifest_path.resolve()),
        "checkpoint_manifest_sha256": rb._sha256(manifest_path),
    }
    _write_json_atomic(out / "comparison_summary.json", result)
    return result


def run(
    data_root: Path,
    base_root: Path,
    out: Path,
    stage: str,
    device: str,
    baseline_root: Path | None = None,
) -> dict[str, Any]:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Conformer tuning requires CUDA")
    materialized = frozen.materialize(data_root, base_root)
    test_split_root = Path(materialized["split_root"])
    out.mkdir(parents=True, exist_ok=True)
    baseline_root = (baseline_root or _default_out()).resolve()
    training_split_root = _validation_only_split(test_split_root, out)
    if stage == "schedule-formal":
        if not (out / "validation_schedule.json").exists():
            raise RuntimeError("run validation-only schedule stage before schedule-formal")
        result = evaluate_schedule_formal(
            data_root, training_split_root, test_split_root, out, baseline_root, device
        )
        _write_json_atomic(out / "progress.json", result)
        return result
    if stage == "schedule":
        result = schedule_validation(training_split_root, out, device)
        _write_json_atomic(out / "progress.json", result)
        return result
    if stage == "optimizer":
        if not (out / "validation_schedule.json").exists():
            raise RuntimeError("run validation-only schedule stage before optimizer sensitivity")
        result = optimizer_validation(training_split_root, out, device)
        _write_json_atomic(out / "progress.json", result)
        return result
    if stage == "dropout":
        if not (out / "validation_schedule.json").exists():
            raise RuntimeError("run validation-only schedule stage before dropout sensitivity")
        result = dropout_validation(training_split_root, out, device)
        _write_json_atomic(out / "progress.json", result)
        return result
    if stage == "plain-cnn":
        result = evaluate_plain_cnn(data_root, test_split_root, out, device)
        _write_json_atomic(out / "progress.json", result)
        return result
    if stage == "aux":
        if not (out / "validation_sweep.json").exists():
            raise RuntimeError("run validation-only learning-rate tuning before auxiliary sensitivity")
        result = auxiliary_half_validation(training_split_root, out, device)
        _write_json_atomic(out / "progress.json", result)
        return result
    if stage == "aux-formal":
        result = evaluate_auxiliary_half(data_root, training_split_root, test_split_root, out, device)
        _write_json_atomic(out / "progress.json", result)
        return result
    if stage == "tune" or (stage == "all" and not (out / "validation_sweep.json").exists()):
        tune(training_split_root, out, device)
    if stage in {"freeze", "evaluate", "all"}:
        if not (out / "validation_sweep.json").exists():
            raise RuntimeError("run validation-only tuning before freezing checkpoints")
        freeze_checkpoints(training_split_root, out, device)
    result: dict[str, Any] = {
        "status": "checkpoints_frozen",
        "validation_sweep": _read_json(out / "validation_sweep.json"),
    }
    if stage in {"evaluate", "all"}:
        result = evaluate(data_root, training_split_root, test_split_root, out, device)
    _write_json_atomic(out / "progress.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation-only exploratory tuning for BUT Full E31")
    parser.add_argument("--data-root", type=Path, default=_default_data_root())
    parser.add_argument("--base-root", type=Path, default=_default_base_root())
    parser.add_argument("--out", type=Path, default=_default_out())
    parser.add_argument(
        "--baseline-root",
        type=Path,
        default=_default_out(),
        help="read-only location of existing ResNet/plain-CNN diagnostic JSON files",
    )
    parser.add_argument(
        "--stage",
        choices=(
            "tune", "freeze", "evaluate", "aux", "aux-formal", "plain-cnn",
            "schedule", "schedule-formal", "optimizer", "dropout", "all",
        ),
        default="all",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    result = run(
        args.data_root.resolve(), args.base_root.resolve(), args.out.resolve(), args.stage, args.device,
        args.baseline_root.resolve(),
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
