from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.supplemental_transformer_experiments.sqi12_gapfill import run as sqi12

from .common import FROZEN_OUT, Paths, write_json
from .revision import _sha256
from .revision_but import PlainCNN1D, ResNet1D, _count
from .revision_seta import (
    SEEDS,
    _binary_metrics,
    _ensemble,
    _seed_root,
    _sp95_threshold,
    _threshold,
)
from .seta_frozen_exact30_models import _roots, validate_materialized


MODEL_SPECS = {"resnet": (ResNet1D, 51), "plain_cnn": (PlainCNN1D, 52)}
MODEL_LABELS = {"resnet": "Matched lead-wise 1D ResNet", "plain_cnn": "Matched lead-wise plain 1D CNN"}
ARTIFACTS = {
    "checkpoint": "best_model.pt",
    "predictions": "predictions.csv",
    "metrics": "metrics.json",
    "history": "history.csv",
}


class SetALeadwiseConv(nn.Module):
    """Same per-lead eight views and lead pooling as E31; convolutional temporal backbone only."""

    def __init__(self, kind: str) -> None:
        super().__init__()
        model_type, base = MODEL_SPECS[kind]
        self.features = model_type(8, base).features
        self.head = nn.Linear(base * 6, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, leads, length = x.shape
        views = sqi12.LeadWiseSharedConformer.lead_views(x).reshape(batch * leads, 8, length)
        encoded = F.adaptive_avg_pool1d(self.features(views), 1).squeeze(-1).reshape(batch, leads, -1)
        pooled = torch.cat([encoded.mean(dim=1), encoded.max(dim=1).values], dim=1)
        return {"logits": self.head(pooled)}


def _reference_params() -> int:
    return _count(sqi12.LeadWiseSharedConformer(width=96, layers=3, heads=4, factor_dim=7))


def _config(seed: int, device: str) -> sqi12.TrainConfig:
    return sqi12.TrainConfig(
        epochs=10,
        patience=10,
        batch_size=24,
        lr=1.5e-4,
        weight_decay=1.0e-4,
        factor_weight=0.0,
        local_weight=0.0,
        bad_class_weight=1.50,
        seed=seed,
        device=device,
    )


def smoke() -> dict[str, Any]:
    torch.manual_seed(0)
    reference = _reference_params()
    rows = []
    for kind in MODEL_SPECS:
        model = SetALeadwiseConv(kind)
        logits = model(torch.randn(2, 12, 256))["logits"]
        F.cross_entropy(logits, torch.tensor([0, 1])).backward()
        params = _count(model)
        if logits.shape != (2, 2) or abs(params - reference) / reference > 0.10:
            raise RuntimeError(f"{kind} smoke contract failed")
        rows.append({"model": kind, "params": params, "reference_params": reference})
    return {"status": "passed", "models": rows}


def _artifact_hashes(model_dir: Path) -> dict[str, str]:
    return {name: _sha256(model_dir / filename) for name, filename in ARTIFACTS.items()}


def _row_artifact_hashes(model_dir: Path, manifest_path: Path) -> dict[str, str]:
    return {
        **{f"{name}_sha256": value for name, value in _artifact_hashes(model_dir).items()},
        "run_manifest_sha256": _sha256(manifest_path),
    }


def _training_checkpoint_contract(
    config: dict[str, Any], metrics: dict[str, Any], history_epochs: int
) -> tuple[int, dict[str, Any]]:
    optimizer_steps = history_epochs * math.ceil(
        math.ceil(int(metrics["n"]["train"]) / int(config["batch_size"])) / int(config["grad_accum_steps"])
    )
    return optimizer_steps, {
        "input": "same train-normalized 12-lead waveform and per-lead eight views as E31",
        "normalization": "per-lead mean/std and factor statistics fitted on frozen training rows only",
        "train_sampling": "all 1082 frozen training rows once per epoch with seeded shuffle",
        "validation_test": "150 validation and 149 test native Set-A records; no generated rows",
        "loss": {
            "classification": "direct two-class weighted cross-entropy",
            "class_weights": {"unacceptable": 1.5, "acceptable": 1.0},
            "auxiliary_losses": "disabled",
            "class_weight_disclosure": "retained solely to match existing Full E31 despite the 541/541 balanced training arm; not claimed optimal",
        },
        "optimizer": {
            "name": "AdamW",
            "learning_rate": config["lr"],
            "weight_decay": config["weight_decay"],
            "gradient_clip_norm": 1.0,
        },
        "budget": {
            "epochs": history_epochs,
            "batch_size": config["batch_size"],
            "gradient_accumulation_steps": config["grad_accum_steps"],
            "optimizer_steps": optimizer_steps,
        },
        "checkpoint_selection": "validation fixed-0.5 macro-F1, then accuracy and ROC-AUC; validation accuracy floor 0.75",
        "best_epoch": int(metrics["best_epoch"]),
        "primary_operating_point": "poor-positive validation maximum balanced accuracy; ties use the smallest threshold",
        "secondary_operating_point": "validation acceptable specificity >=0.95 with maximum poor recall",
    }


def _validate_reuse(
    manifest_path: Path,
    model_dir: Path,
    *,
    kind: str,
    seed: int,
    workspace_hash: str,
    config: dict[str, Any],
    params: int,
    reference_params: int,
) -> None:
    if not manifest_path.exists():
        raise RuntimeError(f"complete {kind} seed {seed} artifacts have no run_manifest; rerun with --force")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "status": "passed",
        "model_key": kind,
        "model": MODEL_LABELS[kind],
        "seed": seed,
        "workspace_hash": workspace_hash,
        "config": config,
        "params": params,
        "reference_params": reference_params,
    }
    mismatched = [key for key, value in expected.items() if manifest.get(key) != value]
    if mismatched or manifest.get("artifacts_sha256") != _artifact_hashes(model_dir):
        fields = ", ".join(mismatched) if mismatched else "artifact hashes"
        raise RuntimeError(f"cannot reuse {kind} seed {seed}: manifest mismatch in {fields}")


def _run_one(
    kind: str,
    seed: int,
    base: Path,
    out: Path,
    workspace_hash: str,
    *,
    device: str,
    force: bool,
) -> dict[str, Any]:
    root = out / f"{kind}_seed{seed}"
    _seed_root(base, root)
    sp = sqi12.Paths(root, model_dir_name=kind)
    predictions_path = sp.models / "predictions.csv"
    ready = all((sp.models / name).exists() for name in ARTIFACTS.values())
    previous_manifest = root / "run_manifest.json"
    config = asdict(_config(seed, device))
    params = _count(SetALeadwiseConv(kind))
    reference = _reference_params()
    if ready and not force:
        _validate_reuse(
            previous_manifest,
            sp.models,
            kind=kind,
            seed=seed,
            workspace_hash=workspace_hash,
            config=config,
            params=params,
            reference_params=reference,
        )
    if force or not ready:
        sqi12.cmd_train(
            sp,
            run=True,
            cfg=_config(seed, device),
            model_factory=lambda _factor_dim: SetALeadwiseConv(kind),
            model_name=MODEL_LABELS[kind],
        )

    pred = pd.read_csv(predictions_path)
    val = pred["split"].eq("val").to_numpy()
    test = pred["split"].eq("test").to_numpy()
    y_poor = pred["y"].astype(int).eq(0).astype(int).to_numpy()
    poor_score = 1.0 - pred["prob_acceptable"].to_numpy(float)
    threshold, _ = _threshold(y_poor[val], poor_score[val])
    sp95 = _sp95_threshold(y_poor[val], poor_score[val])
    metrics = json.loads((sp.models / "metrics.json").read_text(encoding="utf-8"))
    history = pd.read_csv(sp.models / "history.csv")
    optimizer_steps, training_checkpoint_contract = _training_checkpoint_contract(config, metrics, len(history))
    row = {
        "construction": "revised_smc_exact30",
        "model": kind,
        "seed": seed,
        **_binary_metrics(y_poor[test], poor_score[test], threshold),
        "sp95_threshold": sp95,
        "poor_recall_at_sp95": _binary_metrics(y_poor[test], poor_score[test], sp95)["poor_recall"],
        "val_y": y_poor[val].tolist(),
        "val_poor_score": poor_score[val].tolist(),
        "test_y": y_poor[test].tolist(),
        "test_poor_score": poor_score[test].tolist(),
        "best_epoch": int(metrics["best_epoch"]),
        "optimizer_steps": optimizer_steps,
        "training_config": config,
        "training_checkpoint_contract": training_checkpoint_contract,
        "params": params,
        "reference_params": reference,
    }
    write_json(
        root / "run_manifest.json",
        {
            "status": "passed",
            "construction": "revised_smc_exact30",
            "model_key": kind,
            "model": MODEL_LABELS[kind],
            "seed": seed,
            "workspace_hash": workspace_hash,
            "config": config,
            "training_checkpoint_contract": training_checkpoint_contract,
            "class_weight": {
                "unacceptable": 1.5,
                "acceptable": 1.0,
                "disclosure": "retained solely to match the existing E31 contract despite the 541/541 balanced training arm; not claimed optimal",
            },
            "params": params,
            "reference_params": reference,
            "parameter_difference_fraction": abs(params - reference) / reference,
            "artifacts_sha256": _artifact_hashes(sp.models),
        },
    )
    row.update(_row_artifact_hashes(sp.models, root / "run_manifest.json"))
    return row


def run(paths: Paths, *, device: str = "cuda", force: bool = False) -> dict[str, Any]:
    manifest = validate_materialized(paths)
    _, _, frozen = _roots(paths)
    base = frozen / "waveform_base"
    out = frozen / "architecture_diagnostic"
    out.mkdir(parents=True, exist_ok=True)
    rows = [
        _run_one(kind, seed, base, out, manifest["workspace_hash"], device=device, force=force)
        for kind in MODEL_SPECS
        for seed in SEEDS
    ]
    frame = pd.DataFrame(rows)
    frame.to_json(out / "model_runs.json", orient="records", indent=2)
    ensemble, _ = _ensemble(frame)
    summary = {
        "status": "passed",
        "scope": "post-hoc exploratory Set-A architecture diagnostic",
        "comparison_type": "post-hoc system diagnostic; class-only conv vs Full E31",
        "workspace_hash": manifest["workspace_hash"],
        "seeds": list(SEEDS),
        "all_completed_seeds_retained": all(
            sorted(group["seed"].astype(int).tolist()) == list(SEEDS) for _, group in frame.groupby("model")
        ),
        "operating_point_rule": "poor-positive validation maximum balanced accuracy; ties use the smallest threshold",
        "secondary_operating_point_rule": "validation acceptable specificity >=0.95 with maximum poor recall",
        "runs": frame.to_dict(orient="records"),
        "mean_sd": {
            model: {
                metric: {"mean": float(group[metric].mean()), "sd": float(group[metric].std(ddof=1))}
                for metric in ("accuracy", "poor_auc", "poor_auprc", "balanced_accuracy", "acceptable_recall", "poor_recall")
            }
            for model, group in frame.groupby("model")
        },
        "probability_ensembles": ensemble.to_dict(orient="records"),
    }
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=FROZEN_OUT)
    parser.add_argument("--stage", choices=["smoke", "run"], default="smoke")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = smoke() if args.stage == "smoke" else run(Paths(args.out), device=args.device, force=args.force)
    print(json.dumps(result, indent=2))
