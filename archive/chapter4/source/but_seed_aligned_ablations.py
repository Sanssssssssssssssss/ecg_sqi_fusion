from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import but_frozen_anchor_models as frozen
from . import revision_but as rb
from .common import ROOT, Paths, write_json


SEEDS = (20260882, 20260883, 20260884)
KINDS = ("class_only", "raw_full_aux")
SAMPLES_PER_EPOCH = 24_930
LR = 1.5e-4
WEIGHT_DECAY = 2e-4
RAW_FULL_DROPOUT = 0.12
REVISION_ROOT = ROOT / "outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/but"
FULL_SPLIT = REVISION_ROOT / "frozen_anchor_exact30_models/split"
TRAIN_SPLIT = REVISION_ROOT / "e31_suite_tune/validation_only_split"
OUT = REVISION_ROOT / "frozen_anchor_exact30_models/seed_aligned"
MODEL_ROOT = OUT / "models"
MANIFEST_PATH = OUT / "frozen_checkpoint_manifest.json"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def _run_dir(kind: str, seed: int) -> Path:
    return MODEL_ROOT / "class_subject_donor_sampler" / kind / f"fold0_seed{seed}"


def _verify_splits() -> dict[str, Any]:
    full_atlas = FULL_SPLIT / "fold0/original_region_atlas.csv"
    train_atlas = TRAIN_SPLIT / "fold0/original_region_atlas.csv"
    split_manifest = _read(REVISION_ROOT / "e31_suite_tune/validation_only_split_manifest.json")
    if split_manifest.get("source_atlas_sha256") != rb._sha256(full_atlas):
        raise RuntimeError("seed-aligned source split hash mismatch")
    if split_manifest.get("validation_atlas_sha256") != rb._sha256(train_atlas):
        raise RuntimeError("seed-aligned validation-only split hash mismatch")
    if split_manifest.get("test_rows_present") is not False or split_manifest.get("test_labels_present") is not False:
        raise RuntimeError("validation-only training split contains test rows or labels")
    return {
        "full_atlas_path": str(full_atlas.resolve()),
        "full_atlas_sha256": rb._sha256(full_atlas),
        "training_atlas_path": str(train_atlas.resolve()),
        "training_atlas_sha256": rb._sha256(train_atlas),
    }


def self_check(device_name: str = "cpu") -> dict[str, Any]:
    device = torch.device(device_name)
    model, meta = rb._model("raw_full_aux", 8, device, {"dropout": RAW_FULL_DROPOUT})
    model.eval()
    x = torch.randn(2, 8, 128, device=device)
    changed = x.clone()
    changed[:, 1:, :] += 100.0 * torch.randn_like(changed[:, 1:, :])
    with torch.inference_mode():
        logits = model(x)["logits"]
        changed_logits = model(changed)["logits"]
    cfg = meta["config"]
    auxiliary = {name: float(cfg[name]) for name in ("factor_weight", "local_weight", "artifact_weight", "subtype_weight")}
    if not isinstance(model, rb.RawChannelOnly) or not torch.equal(x[:, :1, :], changed[:, :1, :]):
        raise RuntimeError("raw-full-aux wrapper contract failed")
    if not torch.allclose(logits, changed_logits, atol=1e-6, rtol=1e-6):
        raise RuntimeError("raw-full-aux model consumed a non-raw channel")
    if not rb._uses_full_auxiliary_loss("raw_full_aux") or min(auxiliary.values()) <= 0.0:
        raise RuntimeError("raw-full-aux loss did not retain the Full E31 auxiliary tasks")
    if not np.isclose(float(meta["actual_dropout"]), RAW_FULL_DROPOUT):
        raise RuntimeError("raw-full-aux dropout does not match the frozen Full E31")
    if meta["model_input_channels"] != 1 or meta["auxiliary_target_channels"] != 8:
        raise RuntimeError("raw-full-aux input/target channel contract mismatch")
    return {
        "status": "passed",
        "device": str(device),
        "model_input_channels": 1,
        "auxiliary_target_channels": 8,
        "dropout": float(meta["actual_dropout"]),
        "auxiliary_weights": auxiliary,
        "nonraw_invariance_max_abs_error": float((logits - changed_logits).abs().max().item()),
    }


def train_validation_only(device: str) -> None:
    _verify_splits()
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("seed-aligned formal training requires CUDA")
    for kind in KINDS:
        for seed in SEEDS:
            print(f"[seed-aligned] validation-only {kind} seed={seed}", flush=True)
            rb._train_deep(
                kind,
                0,
                seed,
                TRAIN_SPLIT,
                MODEL_ROOT,
                device,
                sampler_mode="class_subject_donor",
                max_train_rows=rb.WINDOW_FULL_BUDGET,
                samples_per_epoch=SAMPLES_PER_EPOCH,
                lr=LR,
                weight_decay=WEIGHT_DECAY,
                config_overrides={"dropout": RAW_FULL_DROPOUT} if kind == "raw_full_aux" else None,
                evaluate_test=False,
                epochs=10,
                scheduler_config=None,
                allow_epoch_extension=True,
            )


def _checkpoint_entry(kind: str, seed: int) -> dict[str, Any]:
    run_dir = _run_dir(kind, seed)
    checkpoint_path = run_dir / "ckpt_best.pt"
    train_log_path = run_dir / "train_log.csv"
    audit_path = run_dir / "train_data_audit.json"
    completion_path = run_dir / "validation_only_complete.json"
    for path in (checkpoint_path, train_log_path, audit_path, completion_path):
        if not path.exists():
            raise FileNotFoundError(path)
    if (run_dir / "test_predictions.npz").exists():
        raise RuntimeError("test predictions exist before the six-checkpoint freeze barrier")
    audit = _read(audit_path)
    completion = _read(completion_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    meta = checkpoint.get("meta", {})
    cfg = meta.get("config", {})
    if audit.get("test_accessed") is not False or audit.get("loss_impl") != (
        "gm.model_loss_suite" if kind == "raw_full_aux" else "torch.nn.functional.cross_entropy"
    ):
        raise RuntimeError(f"invalid validation-only audit for {kind} seed {seed}")
    if kind == "raw_full_aux":
        if meta.get("model_input_channels") != 1 or meta.get("auxiliary_target_channels") != 8:
            raise RuntimeError("raw-full-aux checkpoint has the wrong channel contract")
        if not np.isclose(float(meta.get("actual_dropout", -1.0)), RAW_FULL_DROPOUT):
            raise RuntimeError("raw-full-aux checkpoint dropout differs from frozen Full E31")
        if min(float(cfg[name]) for name in ("factor_weight", "local_weight", "artifact_weight", "subtype_weight")) <= 0.0:
            raise RuntimeError("raw-full-aux checkpoint lost a Full E31 auxiliary loss")
    return {
        "kind": kind,
        "seed": seed,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": rb._sha256(checkpoint_path),
        "train_log_path": str(train_log_path.resolve()),
        "train_log_sha256": rb._sha256(train_log_path),
        "train_data_audit_path": str(audit_path.resolve()),
        "train_data_audit_sha256_at_freeze": rb._sha256(audit_path),
        "best_epoch": int(completion["best_epoch"]),
        "best_validation_balanced_accuracy": float(completion["best_validation_balanced_accuracy"]),
        "test_accessed_at_freeze": False,
    }


def freeze_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.exists():
        return verify_manifest()
    split = _verify_splits()
    checkpoints = [_checkpoint_entry(kind, seed) for kind in KINDS for seed in SEEDS]
    manifest = {
        "status": "frozen",
        "protocol": "seed-aligned descriptive ablations; validation maximum balanced accuracy before test access",
        "kinds": list(KINDS),
        "formal_seeds": list(SEEDS),
        "training_contract": {
            "sampler": "uniform class -> uniform donor subject; no extra class weighting",
            "samples_per_epoch": SAMPLES_PER_EPOCH,
            "optimizer": f"AdamW(lr={LR}, weight_decay={WEIGHT_DECAY})",
            "training_budget": "10 epochs; validation-only extension to 15 when the frozen rule fires",
            "checkpoint_selection": "maximum validation balanced accuracy",
            "raw_full_aux": f"model receives channel 0 only; Full E31 auxiliary losses, full 8-channel targets, and dropout={RAW_FULL_DROPOUT} retained",
        },
        **split,
        "checkpoints": checkpoints,
        "all_six_checkpoints_frozen_before_any_test_access": True,
        "test_labels_not_used_for_training_or_checkpoint_selection": True,
    }
    _write_atomic(MANIFEST_PATH, manifest)
    return verify_manifest()


def verify_manifest() -> dict[str, Any]:
    manifest = _read(MANIFEST_PATH)
    expected = {(kind, seed) for kind in KINDS for seed in SEEDS}
    actual = {(str(row["kind"]), int(row["seed"])) for row in manifest.get("checkpoints", [])}
    if manifest.get("status") != "frozen" or actual != expected:
        raise RuntimeError("seed-aligned checkpoint manifest is incomplete")
    if manifest.get("full_atlas_sha256") != rb._sha256(FULL_SPLIT / "fold0/original_region_atlas.csv"):
        raise RuntimeError("seed-aligned full split changed after freeze")
    if manifest.get("training_atlas_sha256") != rb._sha256(TRAIN_SPLIT / "fold0/original_region_atlas.csv"):
        raise RuntimeError("seed-aligned training split changed after freeze")
    manifest_sha = rb._sha256(MANIFEST_PATH)
    for row in manifest["checkpoints"]:
        checkpoint = Path(row["checkpoint_path"])
        train_log = Path(row["train_log_path"])
        audit_path = Path(row["train_data_audit_path"])
        if rb._sha256(checkpoint) != row["checkpoint_sha256"] or rb._sha256(train_log) != row["train_log_sha256"]:
            raise RuntimeError("seed-aligned checkpoint or train log changed after freeze")
        audit = _read(audit_path)
        if audit.get("test_accessed") is False:
            if rb._sha256(audit_path) != row["train_data_audit_sha256_at_freeze"]:
                raise RuntimeError("pre-test audit changed after freeze")
        elif audit.get("test_accessed_after_frozen_manifest_sha256") != manifest_sha:
            raise RuntimeError("test access is not attributable to the frozen manifest")
    return manifest


def evaluate(device: str) -> None:
    verify_manifest()
    for kind in KINDS:
        for seed in SEEDS:
            print(f"[seed-aligned] frozen test evaluation {kind} seed={seed}", flush=True)
            rb._evaluate_deep_checkpoint(
                kind,
                0,
                seed,
                FULL_SPLIT,
                MODEL_ROOT,
                device,
                frozen_manifest=MANIFEST_PATH,
            )


def summarize(device: str) -> dict[str, Any]:
    manifest = verify_manifest()
    balanced = frozen._balanced_indices(REVISION_ROOT, FULL_SPLIT)
    models: dict[str, Any] = {}
    for kind in KINDS:
        train_kwargs: dict[str, Any] = {"lr": LR, "weight_decay": WEIGHT_DECAY}
        if kind == "raw_full_aux":
            train_kwargs["config_overrides"] = {"dropout": RAW_FULL_DROPOUT}
        kind_models, _ = rb._run_deep_matrix_v2(
            Paths(OUT),
            FULL_SPLIT,
            MODEL_ROOT,
            balanced,
            list(SEEDS),
            kinds=(kind,),
            device=device,
            samples_per_epoch=SAMPLES_PER_EPOCH,
            train_kwargs=train_kwargs,
        )
        models.update(kind_models)
    result = {
        "status": "passed",
        "scope": "seed-aligned descriptive BUT ablations",
        "seeds": list(SEEDS),
        "checkpoint_manifest_path": str(MANIFEST_PATH.resolve()),
        "checkpoint_manifest_sha256": rb._sha256(MANIFEST_PATH),
        "training_contract": manifest["training_contract"],
        "models": models,
    }
    write_json(OUT / "summary.json", result)
    return result


def status() -> dict[str, Any]:
    runs = []
    for kind in KINDS:
        for seed in SEEDS:
            run_dir = _run_dir(kind, seed)
            log_path = run_dir / "train_log.csv"
            if not log_path.exists():
                log_path = run_dir / "train_log_partial.csv"
            last_epoch = 0
            if log_path.exists():
                with log_path.open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                last_epoch = int(float(rows[-1]["epoch"])) if rows else 0
            runs.append(
                {
                    "kind": kind,
                    "seed": seed,
                    "last_epoch": last_epoch,
                    "validation_complete": (run_dir / "validation_only_complete.json").exists(),
                    "checkpoint_frozen": MANIFEST_PATH.exists(),
                    "test_complete": (run_dir / "test_predictions.npz").exists(),
                }
            )
    return {"status": "running_or_complete", "output_root": str(OUT.resolve()), "runs": runs}


def run(stage: str, device: str) -> dict[str, Any]:
    if stage == "self-check":
        return self_check(device)
    if stage == "status":
        return status()
    if stage in {"train", "all"}:
        if stage == "all":
            self_check(device)
        train_validation_only(device)
        freeze_manifest()
    if stage in {"evaluate", "all"}:
        evaluate(device)
        return summarize(device)
    return {"status": "frozen", "manifest": str(MANIFEST_PATH.resolve())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed-aligned BUT class-only and raw-full-aux ablations")
    parser.add_argument("--stage", choices=("self-check", "train", "evaluate", "status", "all"), default="all")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(json.dumps(run(args.stage, args.device), indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
