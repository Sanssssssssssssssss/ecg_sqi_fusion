from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import FROZEN_OUT, Paths, write_json
from .revision import (
    K,
    SELECTION_SEEDS,
    SMC_SELECTOR_KERNEL_VERSION,
    SMCConfig,
    _distance_terms,
    _feature_columns,
    _jsonable,
    _largest_remainder,
    _robust_arrays,
    _sha256,
    audit_anchor_only_provenance,
    calibrate_energy,
    random_feasible_subset,
    smc_select,
    validate_subset,
)
from .revision_audit import run as run_audit


NATIVE_N = round(0.30 * K)
ROOT_NAME = "smc_exact30_anchor_repair"


def cross_audit_config() -> SMCConfig:
    return SMCConfig(native_min=NATIVE_N, native_cap=NATIVE_N, native_donor_min=1, native_donor_cap=2)


def full_data_config() -> SMCConfig:
    return SMCConfig(native_min=NATIVE_N, native_cap=NATIVE_N, native_donor_min=0, native_donor_cap=1)


def _energy_rows(
    target: pd.DataFrame,
    pool: pd.DataFrame,
    selections: dict[str, np.ndarray],
    *,
    calibration_seed: int,
) -> list[dict[str, Any]]:
    target_z, pool_z = _robust_arrays(target, pool, _feature_columns(pool))
    scale = calibrate_energy(target_z, seed=calibration_seed)
    rows = []
    for construction, idx in selections.items():
        terms = _distance_terms(pool_z[idx][None, :, :], target_z[None, :, :])[0]
        scaled = terms / scale
        rows.append(
            {
                "construction": construction,
                "D_mu": float(terms[0]),
                "D_sigma": float(terms[1]),
                "D_Q": float(terms[2]),
                "b_mu": float(scale[0]),
                "b_sigma": float(scale[1]),
                "b_Q": float(scale[2]),
                "energy": float(scaled.sum()),
            }
        )
    return rows


def _selection_valid(path: Path, pool: pd.DataFrame, target: pd.DataFrame, cfg: SMCConfig) -> bool:
    try:
        idx = pd.read_csv(path)["pool_index"].to_numpy(int)
        validate_subset(idx, pool, _largest_remainder(target["lead_support_bin"], K), cfg)
        return True
    except (OSError, KeyError, ValueError, pd.errors.ParserError):
        return False


def _run_selection(
    target: pd.DataFrame,
    pool: pd.DataFrame,
    out: Path,
    *,
    seed: int,
    effective_seed: int,
    calibration_seed: int,
    cfg: SMCConfig,
    device: str,
    force: bool,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    random_path = out / f"random_s{seed}.csv"
    smc_path = out / f"smc_s{seed}.csv"
    trace_path = out / f"smc_trace_s{seed}.csv"
    meta_path = out / f"smc_s{seed}.json"
    reusable = (
        not force
        and random_path.exists()
        and smc_path.exists()
        and trace_path.exists()
        and meta_path.exists()
        and _selection_valid(random_path, pool, target, cfg)
        and _selection_valid(smc_path, pool, target, cfg)
    )
    if reusable:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            reusable = meta.get("selector_kernel_version") == SMC_SELECTOR_KERNEL_VERSION and meta.get("config") == asdict(cfg)
        except (OSError, json.JSONDecodeError):
            reusable = False
    if reusable:
        random_idx = pd.read_csv(random_path)["pool_index"].to_numpy(int)
        selected = pd.read_csv(smc_path)["pool_index"].to_numpy(int)
    else:
        quotas = _largest_remainder(target["lead_support_bin"], K)
        random_idx = random_feasible_subset(pool, quotas, cfg, np.random.default_rng(effective_seed))
        selected, trace, selector_meta = smc_select(
            target,
            pool,
            seed=effective_seed,
            device=device,
            cfg=cfg,
            calibration_seed=calibration_seed,
        )
        validate_subset(random_idx, pool, quotas, cfg)
        validate_subset(selected, pool, quotas, cfg)
        pd.DataFrame({"pool_index": random_idx}).to_csv(random_path, index=False)
        pd.DataFrame({"pool_index": selected}).to_csv(smc_path, index=False)
        trace.to_csv(trace_path, index=False)
        meta = {
            **selector_meta,
            "selection_seed": int(seed),
            "effective_seed": int(effective_seed),
            "config": asdict(cfg),
            "random_energy_read": False,
        }
        write_json(meta_path, _jsonable(meta))
    energy = _energy_rows(
        target,
        pool,
        {"matched_random_exact30": random_idx, "revised_smc_exact30": selected},
        calibration_seed=calibration_seed,
    )
    pd.DataFrame(energy).to_csv(out / f"construction_energy_s{seed}.csv", index=False)
    write_json(
        out / f"random_s{seed}.json",
        {
            "selection_seed": int(seed),
            "effective_seed": int(effective_seed),
            "config": asdict(cfg),
            "energy_read": False,
            "selection_sha256": _sha256(random_path),
        },
    )
    chosen = pool.iloc[selected]
    native = chosen["candidate_type"].astype(str).eq("seta_native_morph")
    return {
        "selection_seed": int(seed),
        "effective_seed": int(effective_seed),
        "reused": bool(reusable),
        "native_n": int(native.sum()),
        "native_fraction": float(native.mean()),
        "native_donor_coverage": int(chosen.loc[native, "source_record_id"].astype(str).nunique()),
        "energy": energy,
        "selector": meta,
        "hashes": {
            "random": _sha256(random_path),
            "smc": _sha256(smc_path),
            "trace": _sha256(trace_path),
        },
    }


def run(device: str = "cuda", force: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    paths = Paths(FROZEN_OUT)
    base = paths.out / "revision_v2" / "seta" / "smc_anchor_repair"
    out = paths.out / "revision_v2" / "seta" / ROOT_NAME
    out.mkdir(parents=True, exist_ok=True)
    provenance_path = base / "provenance_audit.json"
    provenance = (
        json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance_path.exists()
        else audit_anchor_only_provenance(paths, base)
    )
    if provenance["status"] != "valid_strict_anchor_only":
        raise RuntimeError("base candidate pools failed strict anchor-only provenance")
    manifest = pd.read_csv(base / "cross_audit_manifest.csv")
    native_train = manifest["split"].eq("train") & manifest["generated"].astype(int).eq(0)
    fold_runs = []
    cfg = cross_audit_config()
    for fold in range(2):
        target = manifest.loc[
            native_train & manifest["y"].astype(int).eq(0) & manifest["revision_fold"].ne(fold)
        ].reset_index(drop=True)
        pool = pd.read_csv(base / f"fold{fold}" / "candidate_pool.csv")
        if target["record_id"].astype(str).nunique() != 79:
            raise RuntimeError(f"fold{fold} expected 79 anchor-poor donors")
        for seed in SELECTION_SEEDS:
            result = _run_selection(
                target,
                pool,
                out / f"fold{fold}",
                seed=seed,
                effective_seed=seed + fold * 10007,
                calibration_seed=SELECTION_SEEDS[0] + 17 + fold * 1000,
                cfg=cfg,
                device=device,
                force=force,
            )
            if result["native_donor_coverage"] != 79:
                raise RuntimeError(f"fold{fold} seed{seed} did not cover all 79 native donors")
            fold_runs.append({"fold": fold, **result})

    full_target = manifest.loc[native_train & manifest["y"].astype(int).eq(0)].reset_index(drop=True)
    full_pool = pd.read_csv(base / "final_candidate_pool.csv")
    full_seed = SELECTION_SEEDS[0]
    full = _run_selection(
        full_target,
        full_pool,
        out / "full",
        seed=full_seed,
        effective_seed=full_seed,
        calibration_seed=full_seed + 17 + 9000,
        cfg=full_data_config(),
        device=device,
        force=force,
    )
    for name in ("random", "smc"):
        source = out / "full" / f"{name}_s{full_seed}.csv"
        target = out / f"final_{name}_selection.csv"
        target.write_bytes(source.read_bytes())
    (out / "final_smc_trace.csv").write_bytes((out / "full" / f"smc_trace_s{full_seed}.csv").read_bytes())

    audit = run_audit(
        paths,
        force=force,
        root=base,
        selection_root=out,
        audit_out=out / "audit",
        smc_label="revised_smc_exact30",
    )
    raw = pd.read_csv(audit["raw_table"])
    sqi84 = pd.read_csv(audit["sqi84_table"])
    expected = {"native_imbalanced", "fixed_synthetic", "random", "revised_smc_exact30"}
    checks = {
        "six_cross_audit_runs": len(fold_runs) == 6,
        "all_cross_native_exact_115": all(run["native_n"] == NATIVE_N for run in fold_runs),
        "all_cross_cover_79_native_donors": all(run["native_donor_coverage"] == 79 for run in fold_runs),
        "all_cross_terminal_objective_stable": all(
            run["selector"].get("terminal_converged") is True
            and run["selector"].get("terminal_stop_reason") == "objective_stable"
            for run in fold_runs
        ),
        "smc_energy_below_matched_random_all_six": all(
            {row["construction"]: row["energy"] for row in run["energy"]}["revised_smc_exact30"]
            < {row["construction"]: row["energy"] for row in run["energy"]}["matched_random_exact30"]
            for run in fold_runs
        ),
        "matched_random_never_reads_energy": all(
            json.loads((out / f"fold{run['fold']}" / f"random_s{run['selection_seed']}.json").read_text(encoding="utf-8"))["energy_read"] is False
            for run in fold_runs
        ),
        "full_native_exact_115_unique_donors": full["native_n"] == NATIVE_N and full["native_donor_coverage"] == NATIVE_N,
        "full_terminal_objective_stable": full["selector"].get("terminal_converged") is True
        and full["selector"].get("terminal_stop_reason") == "objective_stable",
        "raw_audit_complete": len(raw) == 16 and set(raw["construction"]) == expected,
        "sqi84_audit_complete": len(sqi84) == 16 and set(sqi84["construction"]) == expected,
        "base_provenance_strict_anchor_only": provenance["status"] == "valid_strict_anchor_only",
    }
    acceptance = {"status": "passed" if all(checks.values()) else "failed", "checks": checks}
    write_json(out / "acceptance.json", acceptance)
    summary = {
        "status": "complete" if acceptance["status"] == "passed" else "acceptance_failure",
        "protocol": "2-fold x 3 seeds strict anchor-only exact 30% native; K=383; fold donor cap=2 with all 79 donors covered; full-data donor cap=1",
        "selector_kernel_version": SMC_SELECTOR_KERNEL_VERSION,
        "input_root": str(base),
        "output_root": str(out),
        "input_hashes": {
            "cross_audit_manifest": _sha256(base / "cross_audit_manifest.csv"),
            "final_candidate_pool": _sha256(base / "final_candidate_pool.csv"),
        },
        "cross_audit_config": asdict(cfg),
        "full_data_config": asdict(full_data_config()),
        "fold_runs": fold_runs,
        "full_data": full,
        "audit": audit,
        "acceptance": acceptance,
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    write_json(out / "summary.json", _jsonable(summary))
    print(json.dumps(_jsonable(summary), indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(args.device, args.force)
