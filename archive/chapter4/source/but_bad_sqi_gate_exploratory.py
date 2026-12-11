from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import revision_but as rb
from .but_unified_anchor_audit_exploratory import SEED, _audit_rows, _norm_id
from .but_unified_sqi_audit import SQI7, validate_protocol
from .common import write_json
from .revision import calibrate_energy, energy_numpy


def empirical_sqi99_gate(
    anchor: pd.DataFrame, pool: pd.DataFrame
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Keep non-native candidates inside anchor-only marginal 1--99% SQI support."""
    anchor_x = anchor.loc[:, SQI7].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    pool_x = pool.loc[:, SQI7].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    low, high = np.nanquantile(anchor_x, (0.01, 0.99), axis=0)
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("anchor SQI support contains a non-finite boundary")
    within = np.isfinite(pool_x).all(axis=1) & ((pool_x >= low) & (pool_x <= high)).all(axis=1)
    native = pool["candidate_type"].astype(str).eq("but_native_morph").to_numpy()
    limits = {
        column: {"p01": float(lo), "p99": float(hi)}
        for column, lo, hi in zip(SQI7, low, high)
    }
    return native | within, limits


def run(
    source: Path,
    out: Path,
    *,
    device: str,
    force: bool,
    seed: int = SEED,
    class_name: str = "bad",
    gate_sqi99: bool = True,
) -> dict[str, object]:
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    if summary_path.exists() and not force:
        return json.loads(summary_path.read_text(encoding="utf-8"))

    atlas_root = source / "expanded_source_protocol"
    atlas = pd.read_csv(atlas_root / "original_region_atlas.csv", low_memory=False)
    native = rb._candidate_type(atlas).eq("original_but")
    original = atlas.loc[native].copy()
    original["source_key"] = _norm_id(original["source_idx"])
    manifest = pd.read_csv(source / "anchor_audit_manifest.csv")
    manifest["source_idx"] = _norm_id(manifest["source_idx"])
    block = dict(zip(manifest["source_idx"], manifest["block_id"].astype(int)))
    record = dict(zip(manifest["source_idx"], manifest["record_id"].astype(str)))
    original["block_group"] = [
        f"{record.get(key, rec)}:b{block.get(key, -1)}"
        for key, rec in zip(original["source_key"], original["record_id"].astype(str))
    ]
    anchor = original.loc[
        original["split"].astype(str).eq("train") & original["class_name"].astype(str).eq(class_name)
    ].copy()
    audit = original.loc[
        original["split"].astype(str).eq("audit") & original["class_name"].astype(str).eq(class_name)
    ].copy()

    pool = pd.read_csv(source / "selector" / class_name / "candidate_pool.csv", low_memory=False)
    if gate_sqi99:
        keep, limits = empirical_sqi99_gate(anchor, pool)
    else:
        keep, limits = np.ones(len(pool), dtype=bool), {}
    before_counts = pool["candidate_type"].astype(str).value_counts().to_dict()
    pool = pool.loc[keep].reset_index(drop=True)
    after_counts = pool["candidate_type"].astype(str).value_counts().to_dict()

    source_json = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    source_summary = source_json["classes"][class_name]
    if len(anchor) != int(source_summary["anchor_n"]) or len(audit) != int(source_summary["audit_n"]):
        raise RuntimeError(f"unexpected {class_name} anchor/audit counts: {len(anchor)}/{len(audit)}")
    support = {name: int(value) for name, value in source_summary["support_quotas"].items()}
    native_support = {name: int(value) for name, value in source_summary["native_support_quotas"].items()}
    quotas = {
        **{f"{name}::native": native_support[name] for name in support},
        **{f"{name}::other": support[name] - native_support[name] for name in support},
    }
    capacity = pool["support_bin"].astype(str).value_counts().to_dict()
    capacity_rows = [
        {
            "support_bin": name,
            "quota": want,
            "capacity": int(capacity.get(name, 0)),
            "slack": int(capacity.get(name, 0)) - want,
        }
        for name, want in quotas.items()
    ]
    if any(row["slack"] < 0 for row in capacity_rows):
        raise RuntimeError("SQI eligibility gate makes a composite support quota infeasible")

    k = int(source_summary["k"])
    donor_cap = rb._minimal_but_donor_cap(pool, quotas, k=k, native_cap=math.floor(0.35 * k))
    offset = 1009 if class_name == "bad" else 0
    calibration_offset = 1017 if class_name == "bad" else 17
    random_idx = rb._but_random_particle_fast(
        pool,
        quotas,
        k=k,
        native_cap=math.floor(0.35 * k),
        donor_cap=donor_cap,
        rng=np.random.default_rng(seed + offset),
    )
    smc_idx, trace, _ = rb._but_smc_select(
        anchor,
        pool,
        k=k,
        seed=seed + offset,
        device=device,
        calibration_seed=seed + calibration_offset,
        quotas=quotas,
        donor_cap=donor_cap,
    )
    smc_name = "smc_sqi_gate99" if gate_sqi99 else "smc_native30"
    selected = {"matched_random": random_idx, smc_name: smc_idx}
    split_hash = source_json["split_manifest_sha256"]
    for name, indices in selected.items():
        chosen = pool.iloc[indices]
        validation = validate_protocol(
            original.loc[original["split"].astype(str).eq("train")],
            audit,
            pool,
            chosen,
            source_column="source_key",
            donor_column="donor_source",
            candidate_type_column="candidate_type",
            native_type="but_native_morph",
            expected_k=k,
            split_manifest=source / "anchor_audit_manifest.csv",
            expected_split_sha256=split_hash,
        )
        pd.DataFrame({"pool_index": indices}).to_csv(out / f"{name}_s{seed}.csv", index=False)
        write_json(out / f"{name}_validation.json", validation)

    signals = np.load(atlas_root / "signals.npz", allow_pickle=False)["X"].astype(np.float32)
    pool_signals = signals[pool["global_index"].astype(int).to_numpy()]
    raw_rows, sqi_rows = _audit_rows(
        anchor, audit, pool, pool_signals, signals, selected, seed=seed + offset
    )
    pd.DataFrame(raw_rows).to_csv(out / "raw_audit.csv", index=False)
    pd.DataFrame(sqi_rows).to_csv(out / "sqi7_audit.csv", index=False)
    anchor_z, pool_z, _ = rb._but_robust_arrays(anchor, pool)
    scale = calibrate_energy(anchor_z, seed=seed + calibration_offset, bootstraps=500)
    energies = {
        name: float(energy_numpy(pool_z[indices][None, ...], anchor_z, scale)[0])
        for name, indices in selected.items()
    }
    trace.to_csv(out / f"smc_trace_s{seed}.csv", index=False)
    pd.DataFrame(capacity_rows).to_csv(out / "support_capacity.csv", index=False)
    gate = {
        "rule": (
            f"native retained; non-native inside every anchor-{class_name} empirical SQI marginal [p01,p99]"
            if gate_sqi99
            else "no eligibility gate"
        ),
        "audit_accessed": False,
        "limits": limits,
        "pool_before": int(sum(before_counts.values())),
        "pool_after": int(sum(after_counts.values())),
        "source_counts_before": before_counts,
        "source_counts_after": after_counts,
        "support_capacity": capacity_rows,
    }
    write_json(out / "gate.json", gate)
    result: dict[str, object] = {
        "status": "exploratory_complete",
        "protocol": (
            f"BUT train-only four-minute-block anchor/audit; {class_name} exact30; "
            + ("anchor-only SQI p01-p99 eligibility gate" if gate_sqi99 else "no eligibility gate")
        ),
        "class_name": class_name,
        "seed": seed,
        "anchor_n": int(len(anchor)),
        "audit_n": int(len(audit)),
        "k": k,
        "native_target": round(0.30 * k),
        "donor_cap": int(donor_cap),
        "gate": gate,
        "energies": energies,
        "terminal_stop_reason": str(trace.iloc[-1].get("stop_reason", "objective_stable")),
        "smc_source_counts": pool.iloc[smc_idx]["candidate_type"].astype(str).value_counts().to_dict(),
        "raw_audit": raw_rows,
        "sqi7_audit": sqi_rows,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(summary_path, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="BUT bad anchor-only 7-SQI support-gate smoke")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/but/"
            "exploratory_unified_anchor_audit_s20260876"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/but/"
            "bad_sqi_gate99"
        ),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--class-name", choices=("medium", "bad"), default="bad")
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(
        args.source.resolve(),
        args.out.resolve(),
        device=args.device,
        force=args.force,
        seed=args.seed,
        class_name=args.class_name,
        gate_sqi99=not args.no_gate,
    )


if __name__ == "__main__":
    main()
