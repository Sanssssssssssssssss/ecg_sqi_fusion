from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.supplemental_transformer_experiments.sqi12_gapfill import run as sqi12

from .common import FROZEN_OUT, Paths, write_json
from .revision import (
    K,
    SELECTION_SEEDS,
    SMCConfig,
    _distance_terms,
    _feature_columns,
    _largest_remainder,
    _robust_arrays,
    _sha256,
    calibrate_energy,
    random_feasible_subset,
    smc_select,
    validate_subset,
)
from .revision_audit import (
    _groups,
    _impute,
    _metric_replicates,
    _native_84,
    _transfer_metrics,
    _workspace_84,
    raw_audit_representation,
)


FOLD = 0
SEED = SELECTION_SEEDS[0]
NATIVE_N = round(0.30 * K)


def _audit_raw(paths: Paths, root: Path, pool: pd.DataFrame, pool_x: np.ndarray, selections: dict[str, np.ndarray]) -> pd.DataFrame:
    manifest = pd.read_csv(root / "cross_audit_manifest.csv")
    signals = np.load(paths.seta / "data" / "signals.npz", allow_pickle=True)["X"].astype(np.float32)
    audit = manifest.loc[
        manifest["split"].eq("train")
        & manifest["generated"].astype(int).eq(0)
        & manifest["y"].astype(int).eq(0)
        & manifest["revision_fold"].eq(FOLD)
    ]
    audit_rep = raw_audit_representation(signals[audit.index.to_numpy(int)])
    pool_rep = raw_audit_representation(pool_x)
    rows = []
    for name, idx in selections.items():
        rows.append(
            {
                "fold": FOLD,
                "selection_seed": SEED,
                "construction": name,
                **_metric_replicates(
                    audit_rep,
                    pool_rep[idx],
                    audit["record_id"].astype(str).to_numpy(),
                    _groups(pool, idx),
                    seed=SEED,
                ),
            }
        )
    old = pd.read_csv(root / "audit" / "seta_revision_cross_audit_raw.csv")
    old = old.loc[
        old["fold"].eq(FOLD)
        & old["selection_seed"].eq(SEED)
        & old["construction"].isin(["native_imbalanced", "random", "revised_smc_anchor_repair"])
    ]
    return pd.concat([old, pd.DataFrame(rows)], ignore_index=True, sort=False)


def _audit_84(paths: Paths, root: Path, pool: pd.DataFrame, pool_x: np.ndarray, selections: dict[str, np.ndarray]) -> pd.DataFrame:
    final_pool = pd.read_csv(root / "final_candidate_pool.csv")
    final_x = np.load(root / "final_candidate_pool_signals.npz")["X"].astype(np.float32)
    master = _workspace_84(root / "sqi84_master", final_pool, final_x)
    feature_cols = [c for c in master.columns if "__" in c]
    selected_cols = [c for c in feature_cols if c.split("__", 1)[1] in {"bSQI", "basSQI", "kSQI", "sSQI", "fSQI"}]
    master_by_id = master.set_index("candidate_record_id")
    missing = ~pool["record_id"].astype(str).isin(master_by_id.index.astype(str))
    extra = (
        _workspace_84(root / "fold0" / "sqi84_anchor_only_v1", pool.loc[missing].reset_index(drop=True), pool_x[missing.to_numpy()])
        if missing.any()
        else pd.DataFrame()
    )
    all_features = pd.concat([master, extra], ignore_index=True).drop_duplicates("candidate_record_id").set_index("candidate_record_id")
    native = _native_84(paths).set_index("orig_record_id")
    manifest = pd.read_csv(root / "cross_audit_manifest.csv")
    base = manifest["split"].eq("train") & manifest["generated"].astype(int).eq(0)
    audit_poor = manifest.loc[base & manifest["y"].astype(int).eq(0) & manifest["revision_fold"].eq(FOLD)]
    anchor_poor = manifest.loc[base & manifest["y"].astype(int).eq(0) & manifest["revision_fold"].ne(FOLD)]
    audit_acceptable = manifest.loc[base & manifest["y"].astype(int).eq(1) & manifest["revision_fold"].eq(FOLD)]
    anchor_acceptable = manifest.loc[base & manifest["y"].astype(int).eq(1) & manifest["revision_fold"].ne(FOLD)]
    audit_x = native.loc[audit_poor["record_id"].astype(str), feature_cols].to_numpy(float)
    anchor_x = native.loc[anchor_poor["record_id"].astype(str), feature_cols].to_numpy(float)
    anchor_x, audit_x = _impute(anchor_x, anchor_x, audit_x)
    anchor_accept_selected = native.loc[anchor_acceptable["record_id"].astype(str), selected_cols].to_numpy(float)
    audit_accept_selected = native.loc[audit_acceptable["record_id"].astype(str), selected_cols].to_numpy(float)
    audit_poor_selected = native.loc[audit_poor["record_id"].astype(str), selected_cols].to_numpy(float)
    anchor_accept_selected, audit_accept_selected, audit_poor_selected = _impute(
        anchor_accept_selected, anchor_accept_selected, audit_accept_selected, audit_poor_selected
    )
    rows = []
    for name, idx in selections.items():
        selected = pool.iloc[idx]
        gen_x = all_features.loc[selected["record_id"].astype(str), feature_cols].to_numpy(float)
        _, gen_x = _impute(anchor_x, anchor_x, gen_x)
        gen_selected = all_features.loc[selected["record_id"].astype(str), selected_cols].to_numpy(float)
        _, gen_selected = _impute(anchor_accept_selected, anchor_accept_selected, gen_selected)
        metrics = _metric_replicates(
            audit_x,
            gen_x,
            audit_poor["record_id"].astype(str).to_numpy(),
            _groups(pool, idx),
            seed=SEED,
        )
        metrics.update(_transfer_metrics(anchor_accept_selected, gen_selected, audit_accept_selected, audit_poor_selected))
        rows.append({"fold": FOLD, "selection_seed": SEED, "construction": name, **metrics})
    old = pd.read_csv(root / "audit" / "seta_revision_cross_audit_84sqi.csv")
    old = old.loc[
        old["fold"].eq(FOLD)
        & old["selection_seed"].eq(SEED)
        & old["construction"].isin(["native_imbalanced", "random", "revised_smc_anchor_repair"])
    ]
    return pd.concat([old, pd.DataFrame(rows)], ignore_index=True, sort=False)


def run(device: str = "cuda") -> dict:
    started = time.perf_counter()
    paths = Paths(FROZEN_OUT)
    root = paths.out / "revision_v2" / "seta" / "smc_anchor_repair"
    out = paths.out / "revision_v2" / "seta" / "exploratory_native30_fold0_s20260876"
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(root / "cross_audit_manifest.csv")
    signals = np.load(paths.seta / "data" / "signals.npz", allow_pickle=True)["X"].astype(np.float32)
    base = manifest["split"].eq("train") & manifest["generated"].astype(int).eq(0)
    anchor_poor = manifest.index[base & manifest["y"].astype(int).eq(0) & manifest["revision_fold"].ne(FOLD)]
    anchor_acceptable = manifest.index[base & manifest["y"].astype(int).eq(1) & manifest["revision_fold"].ne(FOLD)]
    target = manifest.loc[anchor_poor].reset_index(drop=True)
    support_count, support_bin, _ = sqi12.lead_support(signals, signals[anchor_acceptable.to_numpy(int)])
    target["lead_support_count"] = support_count[anchor_poor.to_numpy(int)]
    target["lead_support_bin"] = support_bin[anchor_poor.to_numpy(int)]
    pool = pd.read_csv(root / "fold0" / "candidate_pool.csv")
    pool_x = np.load(root / "fold0" / "candidate_pool_signals.npz")["X"].astype(np.float32)
    quotas = _largest_remainder(target["lead_support_bin"], K)
    cfg = SMCConfig(native_min=NATIVE_N, native_cap=NATIVE_N, native_donor_min=1, native_donor_cap=2)
    random_idx = random_feasible_subset(pool, quotas, cfg, np.random.default_rng(SEED))
    selected, trace, meta = smc_select(
        target,
        pool,
        seed=SEED,
        device=device,
        cfg=cfg,
        calibration_seed=SEED + 17,
    )
    validate_subset(selected, pool, quotas, cfg)
    validate_subset(random_idx, pool, quotas, cfg)
    pd.DataFrame({"pool_index": selected}).to_csv(out / "smc_native30_selection.csv", index=False)
    pd.DataFrame({"pool_index": random_idx}).to_csv(out / "random_native30_selection.csv", index=False)
    trace.to_csv(out / "smc_native30_trace.csv", index=False)
    selections = {"matched_random_native30": random_idx, "revised_smc_native30": selected}
    target_z, pool_z = _robust_arrays(target, pool, _feature_columns(pool))
    scale = calibrate_energy(target_z, seed=SEED + 17)
    energy_rows = []
    for name, idx in selections.items():
        terms = _distance_terms(pool_z[idx][None, :, :], target_z[None, :, :])[0]
        scaled = terms / scale
        energy_rows.append(
            {
                "construction": name,
                "D_mu": float(terms[0]),
                "D_sigma": float(terms[1]),
                "D_Q": float(terms[2]),
                "D_mu_over_b_mu": float(scaled[0]),
                "D_sigma_over_b_sigma": float(scaled[1]),
                "D_Q_over_b_Q": float(scaled[2]),
                "energy": float(scaled.sum()),
            }
        )
    energy = pd.DataFrame(energy_rows)
    energy.to_csv(out / "construction_energy.csv", index=False)
    raw = _audit_raw(paths, root, pool, pool_x, selections)
    sqi84 = _audit_84(paths, root, pool, pool_x, selections)
    raw.to_csv(out / "raw_audit.csv", index=False)
    sqi84.to_csv(out / "sqi84_audit.csv", index=False)
    chosen = pool.iloc[selected]
    native = chosen["candidate_type"].astype(str).eq("seta_native_morph")
    native_counts = chosen.loc[native, "source_record_id"].astype(str).value_counts()
    ptb = chosen["candidate_type"].astype(str).eq("ptb12_morph")
    constraints = {
        "k_exact": len(selected) == K and len(np.unique(selected)) == K,
        "native_exact": int(native.sum()) == NATIVE_N,
        "native_fraction": float(native.mean()),
        "native_donor_cap": int(native_counts.max()),
        "native_donor_coverage": int(len(native_counts)),
        "all_anchor_poor_donors_covered": int(len(native_counts)) == len(anchor_poor),
        "ptb_patient_unique": not chosen.loc[ptb, "ptb_patient_id"].astype(str).duplicated().any(),
        "support_exact": chosen["lead_support_bin"].astype(str).value_counts().reindex(quotas, fill_value=0).astype(int).to_dict() == quotas,
        "anchor_only_provenance_inherited": json.loads((root / "provenance_audit.json").read_text(encoding="utf-8"))["status"] == "valid_strict_anchor_only",
    }
    result = {
        "status": "exploratory_complete" if all(constraints.values()) else "constraint_failure",
        "protocol": "fold0 only; seed 20260876; exact 30% native-derived; donor cap 2; all anchor-poor donors covered",
        "command": "python -m src.supplemental_transformer_experiments.chapter4_evidence.seta_native30_exploratory --device cuda",
        "elapsed_seconds": float(time.perf_counter() - started),
        "input_candidate_pool": str(root / "fold0" / "candidate_pool.csv"),
        "input_candidate_pool_sha256": _sha256(root / "fold0" / "candidate_pool.csv"),
        "constraints": constraints,
        "selector": meta,
        "construction_energy": energy.to_dict(orient="records"),
        "outputs": {
            "raw_audit": str(out / "raw_audit.csv"),
            "sqi84_audit": str(out / "sqi84_audit.csv"),
            "selection": str(out / "smc_native30_selection.csv"),
            "trace": str(out / "smc_native30_trace.csv"),
            "construction_energy": str(out / "construction_energy.csv"),
        },
    }
    write_json(out / "summary.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.device)
