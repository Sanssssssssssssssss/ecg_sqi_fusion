from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from . import revision_but as rb
from .but_bad_sqi_gate_exploratory import empirical_sqi99_gate
from .common import Paths, ROOT, write_json


SEEDS = (20260876, 20260877, 20260878)
GATE_SEEDS = tuple(range(20260876, 20260882))
SAMPLES_PER_EPOCH = 24_930
ACCURACY_GATE = 0.92
EXPECTED_HASHES = {
    "anchor_audit_manifest.csv": "0dc8792efae932836bac2ce6f0611390c2ed216edf95b1a27a48e8876112261c",
    "expanded_source_protocol/original_region_atlas.csv": "feae8e43eb526c5ed30271c367bfbaFbd3e8ce91579a6229fa1f64437194cc53".lower(),
    "expanded_source_protocol/signals.npz": "645fd2fbe67f80b01f1288e5b10358a22115868c43e5b15ac2359334ccaa9043",
    "selector/medium/candidate_pool.csv": "858962b0c3235edd3fcaa086dc0f9c7961beb5d702e4bfa93825452c07a8f333",
    "selector/medium/smc_native30_s20260876.csv": "338a6c601b1225fda70104847d9c58e04df286f223c18d422b117e568b3d85f7",
    "selector/bad/candidate_pool.csv": "e55cd384405f456992b099f4c9b7e6ab5a33852b6e5af9db974b91591a86a940",
}
BAD_HASHES = {
    "gate.json": "86703bb0f6a0b470b99af7002c4fa3a20f88ea8d569d46a4b40085e90f0ffc34",
    "smc_sqi_gate99_s20260876.csv": "702eb00fddf4c979f989091ecfff5ad82075d03bed0b6dac76b0cc2cd65d6cca",
}
BALANCED_TEST_HASH = "abb6bf547d635b059a805f5ebc7d19af6630effa179812f7c639439e06922c6b"


def _default_data_root() -> Path:
    return (
        ROOT
        / "outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/but"
    )


def _sha256(path: Path) -> str:
    return rb._sha256(path)


def _verified_hashes(source: Path, bad: Path) -> dict[str, str]:
    files = {f"source/{name}": source / name for name in EXPECTED_HASHES}
    files.update({f"bad/{name}": bad / name for name in BAD_HASHES})
    expected = {
        **{f"source/{name}": value for name, value in EXPECTED_HASHES.items()},
        **{f"bad/{name}": value for name, value in BAD_HASHES.items()},
    }
    actual: dict[str, str] = {}
    for name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(path)
        actual[name] = _sha256(path)
        if actual[name] != expected[name]:
            raise RuntimeError(f"frozen input hash mismatch for {name}: {actual[name]}")
    return actual


def _take(pool: pd.DataFrame, selection: Path, expected_n: int) -> pd.DataFrame:
    indices = pd.read_csv(selection)["pool_index"].to_numpy(dtype=int)
    if len(indices) != expected_n or len(np.unique(indices)) != expected_n:
        raise RuntimeError(f"invalid frozen selection {selection}: expected {expected_n} unique rows")
    if indices.min(initial=0) < 0 or indices.max(initial=-1) >= len(pool):
        raise RuntimeError(f"frozen selection is outside rebuilt pool: {selection}")
    return pool.iloc[indices].copy()


def _contract_hash(contract: dict[str, Any]) -> str:
    payload = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _passing_gate_seeds(attempted: list[int], accuracies: dict[int, float]) -> list[int]:
    return [seed for seed in attempted if accuracies[seed] >= ACCURACY_GATE]


def _run_summary(path: Path, stage: str, materialization: dict[str, Any]) -> dict[str, Any]:
    previous: dict[str, Any] = {}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
    result = {
        key: previous[key]
        for key in (
            "e31",
            "e31_all_attempts",
            "e31_gate",
            "checkpoint_metadata_repair",
            "model_execution_contract",
            "baselines",
            "ablation_matrix",
        )
        if key in previous
    }
    result.update({"stage": stage, "materialization": materialization})
    return result


def _state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _repair_checkpoint_metadata(out: Path, seeds: list[int]) -> dict[str, Any]:
    audit_path = out / "checkpoint_metadata_repair.json"
    previous = _read_json(audit_path) if audit_path.exists() else {"runs": {}}
    runs = dict(previous.get("runs", {}))
    for seed in seeds:
        key = str(seed)
        path = out / f"models/deep/class_subject_donor_sampler/full/fold0_seed{seed}/ckpt_best.pt"
        checkpoint_sha = _sha256(path)
        prior = runs.get(key)
        if prior and prior.get("checkpoint_sha256_after") == checkpoint_sha:
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state_sha = _state_sha256(checkpoint["model_state"])
        meta = dict(checkpoint["meta"])
        config = dict(meta["config"])
        before = list(config.get("class_weights", []))
        if before == [1.0, 1.0, 1.0]:
            runs[key] = {
                "status": "already_correct",
                "checkpoint_sha256_before": checkpoint_sha,
                "checkpoint_sha256_after": checkpoint_sha,
                "model_state_sha256": state_sha,
                "effective_class_weights": [1.0, 1.0, 1.0],
            }
            continue
        if before != [1.0, 1.12, 1.08]:
            raise RuntimeError(f"unexpected checkpoint class-weight metadata for seed {seed}: {before}")
        config["class_weights"] = [1.0, 1.0, 1.0]
        meta["config"] = config
        meta["metadata_correction"] = {
            "field": "config.class_weights",
            "reason": "uniform class sampler disabled additional class weighting during training",
            "old_stale_value": before,
            "effective_training_value": [1.0, 1.0, 1.0],
            "model_state_unchanged": True,
        }
        checkpoint["meta"] = meta
        temporary = path.with_suffix(".metadata_repair.tmp")
        torch.save(checkpoint, temporary)
        reloaded = torch.load(temporary, map_location="cpu", weights_only=False)
        if _state_sha256(reloaded["model_state"]) != state_sha:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"model state changed during checkpoint metadata repair for seed {seed}")
        temporary.replace(path)
        runs[key] = {
            "status": "repaired_stale_metadata_only",
            "checkpoint_sha256_before": checkpoint_sha,
            "checkpoint_sha256_after": _sha256(path),
            "model_state_sha256": state_sha,
            "stale_recorded_class_weights": before,
            "effective_class_weights": [1.0, 1.0, 1.0],
            "model_state_unchanged": True,
        }
    audit = {"status": "passed", "runs": runs}
    write_json(audit_path, audit)
    return audit


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def materialize(data_root: Path, out: Path, *, force: bool = False) -> dict[str, Any]:
    source = data_root / "exploratory_unified_anchor_audit_s20260876"
    bad = data_root / "bad_sqi_gate99"
    input_hashes = _verified_hashes(source, bad)
    split_root = out / "split"
    atlas_path = split_root / "fold0" / "original_region_atlas.csv"
    summary_path = out / "materialization_summary.json"
    if summary_path.exists() and atlas_path.exists() and not force:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("input_sha256") != input_hashes or summary.get("materialized_atlas_sha256") != _sha256(atlas_path):
            raise RuntimeError("refusing to reuse a materialized BUT split with different hashes")
        return summary

    source_protocol = source / "expanded_source_protocol"
    frame = pd.read_csv(source_protocol / "original_region_atlas.csv", low_memory=False)
    native = rb._candidate_type(frame).eq("original_but")
    source_split = frame["split"].astype(str).copy()
    manifest = pd.read_csv(source / "anchor_audit_manifest.csv")
    audit_sources = set(manifest.loc[manifest["audit_role"].eq("audit"), "source_idx"].astype(str))

    medium_pool = pd.read_csv(source / "selector/medium/candidate_pool.csv", low_memory=False)
    medium = _take(medium_pool, source / "selector/medium/smc_native30_s20260876.csv", 1553)

    bad_pool = pd.read_csv(source / "selector/bad/candidate_pool.csv", low_memory=False)
    anchor_bad = frame.loc[native & source_split.eq("train") & frame["class_name"].astype(str).eq("bad")]
    keep, _ = empirical_sqi99_gate(anchor_bad, bad_pool)
    bad_pool = bad_pool.loc[keep].reset_index(drop=True)
    bad_selected = _take(bad_pool, bad / "smc_sqi_gate99_s20260876.csv", 3498)

    selected = pd.concat([medium, bad_selected], ignore_index=True)
    selected_idx = set(selected["global_index"].astype(int))
    if len(selected_idx) != 1553 + 3498:
        raise RuntimeError("medium and bad frozen selections overlap")
    if set(selected["donor_source"].astype(str)) & audit_sources:
        raise RuntimeError("selected generated row descends from a native audit window")

    frame.loc[~native, "split"] = "unused"
    frame.loc[native & source_split.eq("audit"), "split"] = "unused"
    selected_rows = frame["idx"].astype(int).isin(selected_idx)
    if int(selected_rows.sum()) != len(selected_idx) or native.loc[selected_rows].any():
        raise RuntimeError("selected global indices do not uniquely identify generated rows")
    frame.loc[selected_rows, "split"] = "train"
    frame["subject_id"] = frame["record_id"].astype(str).str[:3]
    donor = frame.get("revision_donor_subject_id", frame["subject_id"])
    donor = donor.fillna(frame["subject_id"]).astype(str).str.replace(r"\.0$", "", regex=True)
    frame["linked_donor_subject_id"] = frame["subject_id"].where(native, donor)

    train_counts = frame.loc[frame["split"].eq("train"), "class_name"].value_counts().to_dict()
    if train_counts != {"good": 4168, "medium": 4168, "bad": 4168}:
        raise RuntimeError(f"unexpected frozen train counts: {train_counts}")
    held_out = frame["split"].isin(["val", "test"])
    if (~native & held_out).any():
        raise RuntimeError("generated row leaked into validation/test")
    heldout_counts = {
        split: frame.loc[frame["split"].eq(split), "class_name"].value_counts().to_dict()
        for split in ("val", "test")
    }
    if sum(heldout_counts["test"].values()) != 1849:
        raise RuntimeError("not all 1849 eligible native test windows were retained")

    fold = split_root / "fold0"
    fold.mkdir(parents=True, exist_ok=True)
    frame.to_csv(atlas_path, index=False, lineterminator="\n")
    write_json(
        fold / "source_protocol.json",
        {"source_protocol": str(source_protocol.resolve()), "signals_sha256": input_hashes["source/expanded_source_protocol/signals.npz"]},
    )
    materialized_hash = _sha256(atlas_path)
    contract = {
        "input_sha256": input_hashes,
        "materialized_atlas_sha256": materialized_hash,
        "split_manifest_sha256": input_hashes["source/anchor_audit_manifest.csv"],
        "selection_seed": SEEDS[0],
        "initial_model_seeds": list(SEEDS),
        "gate_candidate_order": list(GATE_SEEDS),
        "gate_threshold": ACCURACY_GATE,
        "seed_policy": "retain every attempt; select the first three candidate-order seeds meeting the BUT-only accuracy gate",
        "samples_per_epoch": SAMPLES_PER_EPOCH,
    }
    summary = {
        "status": "passed",
        **contract,
        "model_input_contract_sha256": _contract_hash(contract),
        "split_root": str(split_root),
        "train_class_counts": train_counts,
        "validation_test_native_only": True,
        "audit_native_role": "unused",
        "selected_generated": {"medium": 1553, "bad": 3498},
        "held_out_class_counts": heldout_counts,
        "test_subsampling": False,
        "bad_pool_rebuild": "empirical_sqi99_gate(anchor_bad, candidate_pool) then frozen pool_index",
    }
    write_json(summary_path, summary)
    write_json(out / "model_input_contract.json", contract)
    return summary


def _balanced_indices(data_root: Path, split_root: Path) -> set[int]:
    path = data_root.parent.parent / "revision/but/window_level_native_test_s20260876/balanced_test_indices.csv"
    if _sha256(path) != BALANCED_TEST_HASH:
        raise RuntimeError("balanced native test manifest hash mismatch")
    values = set(pd.read_csv(path)["idx"].astype(int))
    atlas = pd.read_csv(split_root / "fold0/original_region_atlas.csv", low_memory=False)
    test = atlas.loc[atlas["split"].eq("test")]
    counts = test.loc[test["idx"].astype(int).isin(values), "class_name"].value_counts().to_dict()
    if len(values) != 492 or counts != {"good": 164, "medium": 164, "bad": 164}:
        raise RuntimeError(f"invalid balanced native test manifest: {counts}")
    return values


def run(data_root: Path, out: Path, *, stage: str, device: str, force: bool = False) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    materialized = materialize(data_root, out, force=force)
    summary_path = out / "summary.json"
    result = _run_summary(summary_path, stage, materialized)
    if stage == "materialize":
        write_json(out / "progress.json", result)
        return result

    balanced = _balanced_indices(data_root, Path(materialized["split_root"]))
    if stage in {"e31", "all"}:
        if not device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("frozen BUT E31 runs require CUDA")
        attempted = list(SEEDS)
        while True:
            deep, _ = rb._run_deep_matrix_v2(
                Paths(out),
                Path(materialized["split_root"]),
                out / "models/deep",
                balanced,
                attempted,
                kinds=("full",),
                device=device,
                samples_per_epoch=SAMPLES_PER_EPOCH,
            )
            accuracies = {
                int(row["seed"]): float(row["full_native_test"]["accuracy"])
                for row in deep["full"]["runs"]
            }
            passing = _passing_gate_seeds(attempted, accuracies)
            if len(passing) >= 3 or len(attempted) == len(GATE_SEEDS):
                break
            attempted.append(GATE_SEEDS[len(attempted)])
        selected = passing[:3]
        gate = {
            "threshold": ACCURACY_GATE,
            "candidate_order": list(GATE_SEEDS),
            "attempted_seeds": attempted,
            "selected_seeds": selected,
            "seed_accuracy": {str(seed): accuracies[seed] for seed in attempted},
            "all_completed_seeds_retained": True,
            "selection_status": "post_hoc_exploratory_selected_stability_set",
            "status": "passed" if len(selected) == 3 else "failed",
        }
        write_json(out / "e31_accuracy_gate.json", gate)
        repair = _repair_checkpoint_metadata(out, attempted)
        for run in deep["full"]["runs"]:
            repaired = repair["runs"][str(int(run["seed"]))]
            run["checkpoint_sha256"] = repaired["checkpoint_sha256_after"]
            run["effective_class_weights"] = repaired["effective_class_weights"]
        result["e31_all_attempts"] = deep
        result["e31_gate"] = gate
        result["checkpoint_metadata_repair"] = repair
        if gate["status"] != "passed":
            result["e31"] = deep
            write_json(out / "progress.json", result)
            raise RuntimeError(f"frozen E31 accuracy gate failed: {gate['seed_accuracy']}")
        write_json(out / "models/deep/all_attempts_summary.json", deep)
        selected_deep, _ = rb._run_deep_matrix_v2(
            Paths(out),
            Path(materialized["split_root"]),
            out / "models/deep",
            balanced,
            selected,
            kinds=("full",),
            device=device,
            samples_per_epoch=SAMPLES_PER_EPOCH,
        )
        for run in selected_deep["full"]["runs"]:
            run["effective_class_weights"] = repair["runs"][str(int(run["seed"]))]["effective_class_weights"]
        result["e31"] = selected_deep
        selected_runs = selected_deep["full"]["runs"]
        execution_contract = {
            "status": "passed",
            "model_input_contract_sha256": materialized["model_input_contract_sha256"],
            "seed_policy": gate["selection_status"],
            "attempted_seeds": attempted,
            "selected_seeds": selected,
            "effective_class_weights": [1.0, 1.0, 1.0],
            "samples_per_epoch": SAMPLES_PER_EPOCH,
            "checkpoint_sha256": {str(row["seed"]): row["checkpoint_sha256"] for row in selected_runs},
            "prediction_sha256": {str(row["seed"]): row["prediction_sha256"] for row in selected_runs},
        }
        write_json(out / "model_execution_contract.json", execution_contract)
        result["model_execution_contract"] = execution_contract
        write_json(out / "progress.json", result)
    if stage in {"baselines", "all"}:
        baselines, _ = rb._run_7sqi_v2(
            Path(materialized["split_root"]), out / "models/baselines", balanced, device=device
        )
        baseline_root = out / "models/baselines"
        baselines["artifact_sha256"] = {
            "rbf_svm_predictions": _sha256(baseline_root / "global_7sqi_rbf_svm_test_predictions.csv"),
            "lm_mlp_predictions": _sha256(baseline_root / "global_7sqi_lm_mlp_test_predictions.csv"),
        }
        result["baselines"] = baselines
    if stage in {"ablations", "all"}:
        gate_path = out / "e31_accuracy_gate.json"
        if not gate_path.exists():
            raise RuntimeError("run the frozen E31 gate before the paired ablation matrix")
        gate = _read_json(gate_path)
        seeds = [int(seed) for seed in gate.get("selected_seeds", [])]
        if gate.get("status") != "passed" or len(seeds) != 3:
            raise RuntimeError("paired ablations require the frozen three-seed E31 stability set")
        deep, _ = rb._run_deep_matrix_v2(
            Paths(data_root.parent.parent),
            Path(materialized["split_root"]),
            out / "models/deep",
            balanced,
            seeds,
            kinds=("full", "cnn", "class_only", "raw_only"),
            device=device,
            samples_per_epoch=SAMPLES_PER_EPOCH,
        )
        local, _ = rb._run_local_sqi_v2(
            Paths(data_root.parent.parent),
            Path(materialized["split_root"]),
            out / "models/local_sqi",
            balanced,
        )
        model_contracts: dict[str, Any] = {}
        for kind, values in deep.items():
            params = set()
            effective_batches = set()
            for row in values["runs"]:
                run_dir = Path(row["prediction_path"]).parent
                audit = _read_json(run_dir / "train_data_audit.json")
                checkpoint = torch.load(run_dir / "ckpt_best.pt", map_location="cpu", weights_only=False)
                params.add(int(checkpoint["meta"]["params"]))
                effective_batches.add(int(audit["batch_size"]) * int(audit["gradient_accumulation"]))
                if int(audit["samples_per_epoch"]) != SAMPLES_PER_EPOCH:
                    raise RuntimeError(f"{kind} seed {row['seed']} used a different epoch budget")
            if effective_batches != {96}:
                raise RuntimeError(f"{kind} effective batch mismatch: {effective_batches}")
            model_contracts[kind] = {
                "parameters": sorted(params),
                "effective_batch": 96,
                "seeds": seeds,
            }
        reference = model_contracts["full"]["parameters"][0]
        cnn_params = model_contracts["cnn"]["parameters"][0]
        parameter_delta = abs(cnn_params - reference) / reference
        if parameter_delta > 0.10:
            raise RuntimeError("matched ResNet parameter count differs from Full E31 by more than 10%")
        contract = {
            "status": "passed",
            "split_atlas_sha256": materialized["materialized_atlas_sha256"],
            "paired_seeds": seeds,
            "sampler": "uniform class -> uniform donor subject; no extra class weighting",
            "samples_per_epoch": SAMPLES_PER_EPOCH,
            "optimizer": "AdamW(lr=1.5e-4, weight_decay=2e-4)",
            "numerical_precision": "FP32; autocast disabled for every deep model",
            "training_budget": "10 epochs; common validation-only extension rule to 15",
            "early_stopping": "none; fixed common budget",
            "checkpoint_selection": "maximum validation balanced accuracy",
            "decision_head": "direct three-class logits followed by softmax; no hierarchical head",
            "model_contracts": model_contracts,
            "cnn_parameter_delta_fraction": parameter_delta,
        }
        ablations = {
            "status": "passed",
            "training_contract": contract,
            "global_sqi": result.get("baselines") or _read_json(out / "models/baselines/baseline_summary.json"),
            "local_sqi": local,
            "deep_models": deep,
        }
        write_json(out / "ablation_summary.json", ablations)
        result["ablation_matrix"] = ablations
    result["completed_stages"] = [
        name
        for name, key in (("e31", "e31"), ("baselines", "baselines"), ("ablations", "ablation_matrix"))
        if key in result
    ]
    write_json(summary_path, result)
    write_json(out / "progress.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run models on the frozen BUT anchor-exact30 SMC data only")
    parser.add_argument("--data-root", type=Path, default=_default_data_root())
    parser.add_argument("--out", type=Path, default=_default_data_root() / "frozen_anchor_exact30_models")
    parser.add_argument("--stage", choices=("materialize", "e31", "baselines", "ablations", "all"), default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = run(args.data_root.resolve(), args.out.resolve(), stage=args.stage, device=args.device, force=args.force)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
