from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import revision_but as rb
from . import revision_but_audit as but_audit
from .but_unified_sqi_audit import SQI7, audit_sqi7, validate_protocol
from .common import write_json
from .revision import calibrate_energy, energy_numpy
from .revision_audit import _metric_replicates, raw_audit_representation


SEED = 20260876
BLOCK_WINDOWS = 24  # 24 x 10 s = four-minute, non-overlapping donor blocks.
NATIVE_FRACTION = 0.30
CLASSES = ("medium", "bad")
EXPECTED_SPLIT_COUNTS = {
    "anchor": {"good": 4168, "medium": 2615, "bad": 670},
    "audit": {"good": 4142, "medium": 2584, "bad": 644},
}


def _norm_id(values: pd.Series) -> pd.Series:
    return values.fillna("").astype(str).str.replace(r"\.0$", "", regex=True)


def _split_manifest(frame: pd.DataFrame, out: Path) -> tuple[pd.DataFrame, str]:
    native = rb._candidate_type(frame).eq("original_but")
    train = frame.loc[native & frame["split"].astype(str).eq("train")].copy()
    if train["old_idx"].isna().any() or train["source_idx"].isna().any():
        raise ValueError("native BUT train rows require old_idx and source_idx")
    all_native = frame.loc[native].copy()
    record_min = all_native.groupby(all_native["record_id"].astype(str))["old_idx"].min().to_dict()
    train["block_id"] = [
        int(math.floor((float(old) - float(record_min[str(record)])) / BLOCK_WINDOWS))
        for record, old in zip(train["record_id"], train["old_idx"])
    ]
    train["audit_role"] = np.where(train["block_id"].astype(int).mod(2).eq(0), "anchor", "audit")
    manifest = train.assign(source_idx=_norm_id(train["source_idx"])).loc[
        :, ["source_idx", "record_id", "old_idx", "block_id", "audit_role"]
    ]
    manifest = manifest.sort_values(["record_id", "old_idx", "source_idx"], kind="stable").reset_index(drop=True)
    path = out / "anchor_audit_manifest.csv"
    manifest.to_csv(path, index=False, lineterminator="\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return manifest, digest


def _apply_split(frame: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    role = dict(zip(manifest["source_idx"].astype(str), manifest["audit_role"].astype(str)))
    native_train = rb._candidate_type(out).eq("original_but") & out["split"].astype(str).eq("train")
    keys = _norm_id(out.loc[native_train, "source_idx"])
    mapped = keys.map(role)
    if mapped.isna().any():
        raise ValueError("split manifest does not cover every native train source")
    out.loc[native_train & _norm_id(out["source_idx"]).map(role).eq("audit"), "split"] = "audit"
    return out


def _counts(original: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {
        role: {
            name: int(value)
            for name, value in original.loc[original["split"].astype(str).eq(split), "class_name"]
            .astype(str)
            .value_counts()
            .to_dict()
            .items()
        }
        for role, split in (("anchor", "train"), ("audit", "audit"))
    }


def _bounded_native_quotas(
    support_quotas: dict[str, int], pool: pd.DataFrame, native_target: int
) -> tuple[dict[str, int], dict[str, int]]:
    support = pool["support_bin"].astype(str)
    native = pool["candidate_type"].astype(str).eq("but_native_morph")
    native_capacity = pool.loc[native, "support_bin"].astype(str).value_counts().to_dict()
    other_capacity = pool.loc[~native, "support_bin"].astype(str).value_counts().to_dict()
    raw = {name: int(want) * native_target / sum(support_quotas.values()) for name, want in support_quotas.items()}
    lower = {
        name: max(0, int(want) - int(other_capacity.get(name, 0)))
        for name, want in support_quotas.items()
    }
    upper = {
        name: min(int(want), int(native_capacity.get(name, 0)))
        for name, want in support_quotas.items()
    }
    if sum(lower.values()) > native_target or sum(upper.values()) < native_target:
        raise RuntimeError(
            f"exact native quota infeasible: target={native_target}, lower={lower}, upper={upper}"
        )
    chosen = lower.copy()
    while sum(chosen.values()) < native_target:
        eligible = [name for name in support_quotas if chosen[name] < upper[name]]
        name = max(eligible, key=lambda item: (raw[item] - chosen[item], item))
        chosen[name] += 1
    return chosen, {name: int(support_quotas[name]) - chosen[name] for name in support_quotas}


def _composite_pool_and_quotas(
    pool: pd.DataFrame, support_quotas: dict[str, int], native_target: int
) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    native_quota, other_quota = _bounded_native_quotas(support_quotas, pool, native_target)
    out = pool.copy()
    native = out["candidate_type"].astype(str).eq("but_native_morph")
    out["support_bin"] = out["support_bin"].astype(str) + np.where(native, "::native", "::other")
    quotas: dict[str, int] = {}
    for name in support_quotas:
        quotas[f"{name}::native"] = int(native_quota[name])
        quotas[f"{name}::other"] = int(other_quota[name])
    capacity = out["support_bin"].value_counts().to_dict()
    short = {name: want - int(capacity.get(name, 0)) for name, want in quotas.items() if capacity.get(name, 0) < want}
    if short:
        raise RuntimeError(f"source-stratified support quotas infeasible: {short}")
    return out, quotas, native_quota


def _as_ntl(signals: np.ndarray) -> np.ndarray:
    x = np.asarray(signals, dtype=np.float32)
    if x.ndim == 2:
        return x[:, :, None]
    if x.ndim == 3 and x.shape[1] == 1:
        return np.transpose(x, (0, 2, 1))
    if x.ndim == 3 and x.shape[2] == 1:
        return x
    raise ValueError(f"expected BUT single-lead signals, got {x.shape}")


def _audit_rows(
    anchor: pd.DataFrame,
    audit: pd.DataFrame,
    pool: pd.DataFrame,
    pool_x: np.ndarray,
    source_x: np.ndarray,
    selections: dict[str, np.ndarray],
    *,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    anchor_raw = raw_audit_representation(_as_ntl(source_x[anchor["idx"].astype(int).to_numpy()]))
    audit_raw = raw_audit_representation(_as_ntl(source_x[audit["idx"].astype(int).to_numpy()]))
    anchor_groups = anchor["block_group"].astype(str).to_numpy()
    audit_groups = audit["block_group"].astype(str).to_numpy()
    raw_rows: list[dict[str, object]] = []
    sqi_rows: list[dict[str, object]] = []
    comparisons: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {
        "native_reference": (anchor, anchor_raw, anchor_groups),
    }
    for name, indices in selections.items():
        chosen = pool.iloc[indices].copy()
        generated_raw = raw_audit_representation(_as_ntl(pool_x[indices]))
        comparisons[name] = (chosen, generated_raw, chosen["donor_block"].astype(str).to_numpy())
    unique_sources = [
        len(frame) if name == "native_reference" else frame["donor_source"].astype(str).nunique()
        for name, (frame, _, _) in comparisons.items()
    ]
    n = min(192, len(audit), *unique_sources)
    rng = np.random.default_rng(seed)
    audit_take = but_audit._balanced_indices(audit_groups, n, rng, replace=False)
    audit_small = audit.iloc[audit_take].copy()
    audit_raw_small = audit_raw[audit_take]
    audit_groups_small = audit_groups[audit_take]
    for name, (frame, values, groups) in comparisons.items():
        keys = None if name == "native_reference" else frame["donor_source"].astype(str).to_numpy()
        take = but_audit._balanced_indices(groups, n, rng, keys=keys, replace=False)
        frame_small = frame.iloc[take].copy()
        values_small = values[take]
        groups_small = groups[take]
        metrics = _metric_replicates(
            audit_raw_small, values_small, audit_groups_small, groups_small, seed=seed, repeats=200
        )
        raw_rows.append(
            {
                "construction": name,
                "n_audit_available": int(len(audit)),
                "n_compared_available": int(len(frame)),
                "n_per_domain": int(n),
                **metrics,
            }
        )
        sqi = audit_sqi7(
            anchor.iloc[take].copy() if name == "native_reference" else anchor,
            audit_small,
            frame_small,
            anchor_group="block_group",
            audit_group="block_group",
            generated_group="block_group" if name == "native_reference" else "donor_block",
            seed=seed,
            repeats=200,
        )["generated" if name != "native_reference" else "native_reference"]
        sqi_rows.append({"construction": name, **sqi})
    return raw_rows, sqi_rows


def run(source_root: Path, out: Path, *, device: str, force: bool) -> dict[str, object]:
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    if summary_path.exists() and not force:
        return json.loads(summary_path.read_text(encoding="utf-8"))

    source_frame = pd.read_csv(source_root / "fold0" / "original_region_atlas.csv", low_memory=False)
    manifest, split_hash = _split_manifest(source_frame, out)
    split_frame = _apply_split(source_frame, manifest)
    expanded, expanded_root, expansion = rb._expand_but_v116_nonnative_pool(
        out, split_frame, seed=SEED + 31, native_morph_copies=2
    )
    expanded["support_bin"] = expanded["display_subtype"].fillna(expanded["transport_subtype"]).fillna("unknown").astype(str)
    expanded["source_key"] = _norm_id(expanded["source_idx"])
    native = rb._candidate_type(expanded).eq("original_but")
    original = expanded.loc[native].copy()
    role = dict(zip(manifest["source_idx"].astype(str), manifest["audit_role"].astype(str)))
    block = dict(zip(manifest["source_idx"].astype(str), manifest["block_id"].astype(int)))
    record = dict(zip(manifest["source_idx"].astype(str), manifest["record_id"].astype(str)))
    original["block_group"] = [f"{record.get(key, rec)}:b{block.get(key, -1)}" for key, rec in zip(original["source_key"], original["record_id"].astype(str))]
    counts = _counts(original)
    if counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f"unexpected anchor/audit counts: {counts}")

    signals = np.load(expanded_root / "signals.npz", allow_pickle=False)["X"].astype(np.float32)
    generated_mask = expanded.get("revision_anchor_only_candidate", pd.Series(0, index=expanded.index)).fillna(0).astype(int).eq(1)
    class_results: dict[str, object] = {}
    all_raw: list[dict[str, object]] = []
    all_sqi: list[dict[str, object]] = []
    for offset, class_name in enumerate(CLASSES):
        class_dir = out / "selector" / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        anchor = original.loc[original["split"].astype(str).eq("train") & original["class_name"].astype(str).eq(class_name)].copy()
        audit = original.loc[original["split"].astype(str).eq("audit") & original["class_name"].astype(str).eq(class_name)].copy()
        good_n = int(counts["anchor"]["good"])
        k = good_n - len(anchor)
        native_target = round(NATIVE_FRACTION * k)
        pool = expanded.loc[generated_mask & expanded["class_name"].astype(str).eq(class_name)].copy()
        pool["global_index"] = pool.index.to_numpy(dtype=int)
        pool["candidate_type"] = rb._candidate_type(pool).to_numpy()
        pool["donor_source"] = _norm_id(pool["revision_donor_source_idx"])
        if not set(pool["donor_source"]) <= set(manifest.loc[manifest["audit_role"].eq("anchor"), "source_idx"].astype(str)):
            raise RuntimeError(f"{class_name} candidate references a non-anchor source")
        pool["donor_group"] = pool["revision_donor_subject_id"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True)
        pool["donor_block"] = [f"{record[key]}:b{block[key]}" for key in pool["donor_source"]]
        pool_x = signals[pool["global_index"].astype(int).to_numpy()]
        pool = pool.reset_index(drop=True)
        support_quotas = rb._largest_remainder_labels(anchor["support_bin"], k)
        composite_pool, composite_quotas, native_support = _composite_pool_and_quotas(pool, support_quotas, native_target)
        donor_cap = rb._minimal_but_donor_cap(
            composite_pool,
            composite_quotas,
            k=k,
            native_cap=math.floor(0.35 * k),
        )
        random_path = class_dir / f"matched_random_s{SEED}.csv"
        smc_path = class_dir / f"smc_native30_s{SEED}.csv"
        trace_path = class_dir / f"smc_trace_s{SEED}.csv"
        if random_path.exists() and smc_path.exists() and trace_path.exists() and not force:
            random_idx = pd.read_csv(random_path)["pool_index"].to_numpy(dtype=int)
            smc_idx = pd.read_csv(smc_path)["pool_index"].to_numpy(dtype=int)
            trace = pd.read_csv(trace_path)
        else:
            random_idx = rb._but_random_particle_fast(
                composite_pool,
                composite_quotas,
                k=k,
                native_cap=math.floor(0.35 * k),
                donor_cap=donor_cap,
                rng=np.random.default_rng(SEED + offset * 1009),
            )
            smc_idx, trace, _ = rb._but_smc_select(
                anchor,
                composite_pool,
                k=k,
                seed=SEED + offset * 1009,
                device=device,
                calibration_seed=SEED + 17 + offset * 1000,
                quotas=composite_quotas,
                donor_cap=donor_cap,
            )
        selected = {"matched_random": random_idx, "smc_native30": smc_idx}
        for name, indices in selected.items():
            chosen = composite_pool.iloc[indices]
            validation = validate_protocol(
                original.loc[original["split"].astype(str).eq("train")],
                audit,
                composite_pool,
                chosen,
                source_column="source_key",
                donor_column="donor_source",
                candidate_type_column="candidate_type",
                native_type="but_native_morph",
                expected_k=k,
                split_manifest=out / "anchor_audit_manifest.csv",
                expected_split_sha256=split_hash,
            )
            pd.DataFrame({"pool_index": indices}).to_csv(class_dir / f"{name}_s{SEED}.csv", index=False)
            write_json(class_dir / f"{name}_validation.json", validation)
        trace.to_csv(trace_path, index=False)
        composite_pool.to_csv(class_dir / "candidate_pool.csv", index=False)
        anchor_z, pool_z, _ = rb._but_robust_arrays(anchor, composite_pool)
        scale = calibrate_energy(anchor_z, seed=SEED + 17 + offset * 1000, bootstraps=500)
        random_energy = float(energy_numpy(pool_z[random_idx][None, ...], anchor_z, scale)[0])
        smc_energy = float(energy_numpy(pool_z[smc_idx][None, ...], anchor_z, scale)[0])
        raw_rows, sqi_rows = _audit_rows(anchor, audit, composite_pool, pool_x, signals, selected, seed=SEED + offset * 1009)
        for row in raw_rows:
            row["class_name"] = class_name
        for row in sqi_rows:
            row["class_name"] = class_name
        all_raw.extend(raw_rows)
        all_sqi.extend(sqi_rows)
        class_results[class_name] = {
            "anchor_n": int(len(anchor)),
            "audit_n": int(len(audit)),
            "k": int(k),
            "native_target": int(native_target),
            "native_fraction": float(native_target / k),
            "support_quotas": support_quotas,
            "native_support_quotas": native_support,
            "candidate_pool_n": int(len(pool)),
            "donor_cap": int(donor_cap),
            "random_energy": random_energy,
            "smc_energy": smc_energy,
            "terminal_stop_reason": str(trace.iloc[-1].get("stop_reason", "objective_stable")),
            "source_counts": composite_pool.iloc[smc_idx]["candidate_type"].astype(str).value_counts().to_dict(),
        }
    raw_frame = pd.DataFrame(all_raw)
    sqi_frame = pd.DataFrame(all_sqi)
    raw_frame.to_csv(out / "raw_audit.csv", index=False)
    sqi_frame.to_csv(out / "sqi7_audit.csv", index=False)
    summary: dict[str, object] = {
        "status": "exploratory_complete",
        "protocol": "BUT train-only fixed four-minute-block anchor/audit; exact 30% native; Set-A metric definitions",
        "seed": SEED,
        "split_manifest_sha256": split_hash,
        "split_counts": counts,
        "candidate_generation": expansion,
        "classes": class_results,
        "raw_audit": raw_frame.to_dict("records"),
        "sqi7_audit": sqi_frame.to_dict("records"),
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified BUT anchor/audit SMC smoke")
    parser.add_argument("--source-root", type=Path, default=rb._window_split_source())
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/but/"
            "exploratory_unified_anchor_audit_s20260876"
        ),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(args.source_root.resolve(), args.out.resolve(), device=args.device, force=args.force)


if __name__ == "__main__":
    main()
