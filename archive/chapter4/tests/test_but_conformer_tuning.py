from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.supplemental_transformer_experiments.chapter4_evidence import but_conformer_tuning as tuning
from src.supplemental_transformer_experiments.chapter4_evidence import revision_but as rb
from src.transformer_pipeline.data_v1_gapfill.support import run_event_factorized_sqi_conformer as evt


def test_seed_everything_repeats_model_initialization() -> None:
    rb._seed_everything(123)
    first = torch.nn.Linear(5, 3).weight.detach().clone()
    rb._seed_everything(123)
    second = torch.nn.Linear(5, 3).weight.detach().clone()
    assert torch.equal(first, second)


def test_adamw_no_decay_policy_excludes_query_norm_and_bias() -> None:
    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.query = torch.nn.Parameter(torch.ones(2, 3))
            self.linear = torch.nn.Linear(3, 3)
            self.norm = torch.nn.LayerNorm(3)

    model = Tiny()
    optimizer, audit = rb._adamw(
        model,
        lr=1e-4,
        weight_decay=2e-4,
        policy="no_decay_norm_bias_query",
    )
    assert [group["weight_decay"] for group in optimizer.param_groups] == [2e-4, 0.0]
    assert audit["decay_parameters"] + audit["no_decay_parameters"] == rb._count(model)
    assert audit["no_decay_parameters"] == model.query.numel() + model.linear.bias.numel() + sum(
        parameter.numel() for parameter in model.norm.parameters()
    )


def test_candidate_selection_uses_validation_score_and_stable_tie_break() -> None:
    rows = [
        {"name": "lr_7p5e5", "best_validation_balanced_accuracy": 0.91},
        {"name": "lr_1e4", "best_validation_balanced_accuracy": 0.92},
        {"name": "lr_1p5e4", "best_validation_balanced_accuracy": 0.92},
    ]
    assert tuning._select_candidate(rows)["name"] == "lr_1e4"
    schedule_rows = [
        {"name": "warmup1_cosine_1e4", "best_validation_balanced_accuracy": 0.94},
        {"name": "warmup2_cosine_1p5e4", "best_validation_balanced_accuracy": 0.94},
    ]
    assert tuning._select_schedule_candidate(schedule_rows)["name"] == "warmup1_cosine_1e4"


def test_schedule_formal_uses_gate_winner_or_fixed_suite_fallback() -> None:
    schedule = {
        "passes_validation_gate": True,
        "selected": {"name": "warmup1_cosine_1e4"},
        "baseline": {"name": "fixed_suite_constant_lr"},
    }
    assert tuning._schedule_formal_candidate(schedule)["name"] == "warmup1_cosine_1e4"
    schedule["passes_validation_gate"] = False
    assert tuning._schedule_formal_candidate(schedule)["name"] == "fixed_suite_constant_lr"


def test_warmup_cosine_lr_and_resume_state() -> None:
    config = {"name": "warmup_cosine", "warmup_epochs": 1, "start_lr": 1e-5, "min_lr": 1e-5}
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([parameter], lr=1e-4)
    scheduler = rb._warmup_cosine_scheduler(optimizer, 1e-4, 15, config)
    assert scheduler is not None
    rates = []
    for _ in range(15):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert np.isclose(rates[0], 1e-5)
    assert np.isclose(rates[1], 1e-4)
    assert np.isclose(rates[-1], 1e-5)

    restored_parameter = torch.nn.Parameter(torch.tensor(1.0))
    restored_optimizer = torch.optim.AdamW([restored_parameter], lr=1e-4)
    restored_scheduler = rb._warmup_cosine_scheduler(restored_optimizer, 1e-4, 15, config)
    assert restored_scheduler is not None
    restored_optimizer.load_state_dict(optimizer.state_dict())
    restored_scheduler.load_state_dict(scheduler.state_dict())
    assert np.isclose(restored_optimizer.param_groups[0]["lr"], optimizer.param_groups[0]["lr"])
    assert restored_scheduler.last_epoch == scheduler.last_epoch


def test_resume_contract_fingerprint_and_legacy_audit_match() -> None:
    contract = {
        "random_seed": 7,
        "max_train_rows": 10,
        "selected_train_rows": 9,
        "samples_per_epoch": 12,
        "batch_size": 3,
        "gradient_accumulation": 2,
        "learning_rate": 1e-4,
        "weight_decay": 2e-4,
        "optimizer_policy": "all_parameters",
        "requested_epochs": 15,
        "lr_scheduler": {"name": "warmup_cosine"},
        "allow_epoch_extension": False,
        "config_overrides": {"lr": 1e-4},
        "sampler_mode": "class_subject_donor",
        "loss_impl": "gm.model_loss_suite",
        "loader_impl": "gm.make_loaders_suite",
        "factor_transform": "MechanismFactorTransform",
        "evaluate_test_after_training": False,
    }
    audit = {key: value for key, value in contract.items() if key != "sampler_mode"}
    audit["sampler"] = {"mode": contract["sampler_mode"]}
    reconstructed = rb._legacy_resume_contract(audit)
    assert reconstructed == contract
    first = rb._training_contract_fingerprint(reconstructed)
    assert first == rb._training_contract_fingerprint(dict(reversed(list(reconstructed.items()))))
    assert first != rb._training_contract_fingerprint({**reconstructed, "requested_epochs": 14})


def test_schedule_seed82_reuse_checks_hashes_and_completion(tmp_path: Path) -> None:
    candidate_root = tmp_path / "candidate"
    run_dir = tuning._run_dir(candidate_root, tuning.TUNING_SEED)
    run_dir.mkdir(parents=True)
    checkpoint = run_dir / "ckpt_best.pt"
    train_log = run_dir / "train_log.csv"
    checkpoint.write_bytes(b"checkpoint")
    train_log.write_bytes(b"log")
    tuning._write_json_atomic(
        run_dir / "validation_only_complete.json",
        {"best_epoch": 4, "best_validation_balanced_accuracy": 0.94},
    )
    selected = {
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": rb._sha256(checkpoint),
        "train_log_path": str(train_log),
        "train_log_sha256": rb._sha256(train_log),
        "best_epoch": 4,
        "best_validation_balanced_accuracy": 0.94,
    }
    tuning._verify_schedule_seed82(selected, candidate_root)
    train_log.write_bytes(b"changed")
    try:
        tuning._verify_schedule_seed82(selected, candidate_root)
    except RuntimeError as exc:
        assert "artifact mismatch" in str(exc)
    else:
        raise AssertionError("changed winner artifact was accepted")


def test_full_training_uses_gm_loader_and_loss_directly() -> None:
    source = inspect.getsource(rb._train_deep_once)
    assert "gm.make_loaders_suite" in source
    assert "gm.model_loss_suite" in source
    assert "evt.model_loss(" not in source


def test_full_model_wires_configured_dropout_into_conformer_and_direct3_head() -> None:
    default_model, default_meta = rb._model("full", 8, torch.device("cpu"))
    assert np.isclose(default_meta["actual_dropout"], 0.08)
    assert all(
        np.isclose(module.p, 0.08)
        for block in default_model.blocks
        for module in block.modules()
        if isinstance(module, torch.nn.Dropout)
    )
    model, meta = rb._model(
        "full", 8, torch.device("cpu"), config_overrides={"dropout": 0.12}
    )
    body_dropout = [
        module.p
        for block in model.blocks
        for module in block.modules()
        if isinstance(module, torch.nn.Dropout)
    ]
    query_dropout = [
        module.p
        for module in model.query_mean_class_head.modules()
        if isinstance(module, torch.nn.Dropout)
    ]
    assert body_dropout and all(np.isclose(value, 0.12) for value in body_dropout)
    assert query_dropout == [0.12]
    assert np.isclose(model.factor_head[3].p, 0.12)
    assert np.isclose(meta["actual_dropout"], 0.12)


def test_validation_only_split_physically_excludes_test_rows(tmp_path: Path) -> None:
    source = tmp_path / "source" / "fold0"
    source.mkdir(parents=True)
    pd.DataFrame(
        {
            "idx": [1, 2, 3],
            "split": ["train", "val", "test"],
            "class_name": ["good", "medium", "bad"],
        }
    ).to_csv(source / "original_region_atlas.csv", index=False)
    (source / "source_protocol.json").write_text('{"source_protocol":"x"}', encoding="utf-8")
    result = tuning._validation_only_split(source.parent, tmp_path / "out")
    frame = pd.read_csv(result / "fold0/original_region_atlas.csv")
    assert frame["split"].tolist() == ["train", "val"]
    manifest = tuning._read_json(tmp_path / "out/validation_only_split_manifest.json")
    assert manifest["test_rows_present"] is False
    assert manifest["test_labels_present"] is False


def test_make_loaders_does_not_construct_test_dataset(monkeypatch, tmp_path: Path) -> None:
    constructed: list[str] = []

    class FakeDataset(torch.utils.data.Dataset):
        def __init__(self, _source, split, **_kwargs):
            constructed.append(split)
            self.channel_stats = {}
            self.feature_norm = {}
            self.factor_transform = {}
            self.artifact_thresholds = {}

        def __len__(self):
            return 1

        def __getitem__(self, _index):
            return {"x": torch.zeros(1), "y": torch.tensor(0)}

    monkeypatch.setattr(evt, "load_recordheldout_frame", lambda *_args: (tmp_path, pd.DataFrame()))
    monkeypatch.setattr(evt, "CleanProtocolDataset", FakeDataset)
    args = SimpleNamespace(
        policy="x",
        batch_size=1,
        seed=1,
        max_train_rows=0,
        max_val_rows=0,
        max_test_rows=0,
        record_balanced_sampler=False,
        num_workers=0,
        skip_test=True,
    )
    _, _, test_loader, _ = evt.make_loaders(args, tmp_path, 0)
    assert constructed == ["train", "val"]
    assert test_loader is None


def test_frozen_manifest_rejects_changed_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    train_log = tmp_path / "train.csv"
    split = tmp_path / "atlas.csv"
    checkpoint.write_bytes(b"before")
    train_log.write_bytes(b"log")
    split.write_bytes(b"split")
    digest = hashlib.sha256(b"before").hexdigest()
    log_digest = hashlib.sha256(b"log").hexdigest()
    split_digest = hashlib.sha256(b"split").hexdigest()
    manifest = tmp_path / "manifest.json"
    tuning._write_json_atomic(
        manifest,
        {
            "status": "frozen",
            "training_split_atlas_path": str(split),
            "split_atlas_sha256": split_digest,
            "checkpoints": [
                {
                    "seed": seed,
                    "checkpoint_path": str(checkpoint),
                    "checkpoint_sha256": digest,
                    "train_log_path": str(train_log),
                    "train_log_sha256": log_digest,
                }
                for seed in tuning.FORMAL_SEEDS
            ],
        },
    )
    checkpoint.write_bytes(b"after")
    try:
        tuning._verify_manifest(manifest)
    except RuntimeError as exc:
        assert "hash mismatch" in str(exc)
    else:
        raise AssertionError("changed checkpoint was accepted")
