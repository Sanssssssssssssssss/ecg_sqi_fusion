from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import revision_but as rb
from . import revision_but_audit as audit
from .common import write_json


SEED = 20260876
K = 3111
NATIVE_N = 933
CLASS_NAME = "medium"


def _source_stratified_quotas(quotas: dict[str, int]) -> dict[str, int]:
    raw = {name: count * NATIVE_N / K for name, count in quotas.items()}
    native = {name: int(np.floor(value)) for name, value in raw.items()}
    order = sorted(raw, key=lambda name: (raw[name] - native[name], name), reverse=True)
    for name in order[: NATIVE_N - sum(native.values())]:
        native[name] += 1
    out: dict[str, int] = {}
    for name, count in quotas.items():
        out[f"{name}::native"] = native[name]
        out[f"{name}::other"] = int(count) - native[name]
    assert sum(out.values()) == K
    assert sum(value for name, value in out.items() if name.endswith("::native")) == NATIVE_N
    return out


def _selector(repaired: Path, out: Path, device: str, force: bool) -> tuple[np.ndarray, dict, pd.DataFrame]:
    selected_path = out / f"smc_s{SEED}.csv"
    meta_path = out / f"smc_s{SEED}.json"
    trace_path = out / f"smc_trace_s{SEED}.csv"
    atlas, pools, _, validation = audit._read_inputs(repaired, (SEED,))
    if validation["status"] != "valid":
        raise RuntimeError("repaired BUT lineage validation failed")
    pool = pools[CLASS_NAME].copy()
    anchor = atlas.loc[
        audit._candidate_type(atlas).eq("original_but")
        & atlas["split"].astype(str).eq("train")
        & atlas["class_name"].astype(str).eq(CLASS_NAME)
    ].copy()
    base_meta = json.loads((repaired / "selector" / CLASS_NAME / f"smc_s{SEED}.json").read_text(encoding="utf-8"))
    original_quotas = {str(name): int(value) for name, value in base_meta["support_quotas"].items()}
    quotas = _source_stratified_quotas(original_quotas)
    original_support = pool["support_bin"].astype(str)
    native = pool["candidate_type"].astype(str).eq("but_native_morph")
    pool["support_bin"] = original_support + np.where(native, "::native", "::other")
    capacity = pool["support_bin"].value_counts().to_dict()
    short = {name: count - int(capacity.get(name, 0)) for name, count in quotas.items() if capacity.get(name, 0) < count}
    if short:
        raise RuntimeError(f"30% source-stratified quotas infeasible: {short}")
    if selected_path.exists() and meta_path.exists() and trace_path.exists() and not force:
        selected = pd.read_csv(selected_path)["pool_index"].to_numpy(dtype=int)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        trace = pd.read_csv(trace_path)
    else:
        started = time.perf_counter()
        selected, trace, meta = rb._but_smc_select(
            anchor,
            pool,
            k=K,
            seed=SEED,
            device=device,
            calibration_seed=int(base_meta["calibration_seed"]),
            quotas=quotas,
            donor_cap=int(base_meta["donor_cap"]),
        )
        elapsed = time.perf_counter() - started
        chosen = pool.iloc[selected]
        meta.update(
            {
                "status": "exploratory_not_formal",
                "scope": "BUT-medium only; bad was not run because the repaired pool cannot supply 30% unique native-derived candidates",
                "single_changed_parameter": "native-derived fraction fixed at 0.30",
                "native_target": NATIVE_N,
                "native_fraction_target": NATIVE_N / K,
                "native_fraction_actual": float(chosen["candidate_type"].astype(str).eq("but_native_morph").mean()),
                "original_support_quotas": original_quotas,
                "source_stratified_support_quotas": quotas,
                "selector_elapsed_seconds": elapsed,
                "parent_manifest_sha256": rb._sha256(repaired / "selector" / CLASS_NAME / "candidate_pool.csv"),
                "selection_used_validation_or_test": False,
            }
        )
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"pool_index": selected, "global_index": pool.iloc[selected]["global_index"].to_numpy(dtype=int)}
        ).to_csv(selected_path, index=False)
        trace.to_csv(trace_path, index=False)
        write_json(meta_path, meta)
    chosen = pool.iloc[selected]
    got_native = int(chosen["candidate_type"].astype(str).eq("but_native_morph").sum())
    got_support = chosen["support_bin"].astype(str).str.rsplit("::", n=1).str[0].value_counts().to_dict()
    donor_max = int(chosen["donor_group"].astype(str).value_counts().max())
    if got_native != NATIVE_N or got_support != original_quotas or donor_max > int(base_meta["donor_cap"]):
        raise RuntimeError(f"invalid exploratory selection: native={got_native}, support={got_support}, donor_max={donor_max}")
    if not chosen["donor_split"].astype(str).eq("train").all():
        raise RuntimeError("exploratory selection contains a non-train descendant")
    return selected, meta, pools[CLASS_NAME]


def _audit(repaired: Path, out: Path, selected: np.ndarray, pool: pd.DataFrame, metric_repeats: int, c2st_repeats: int) -> dict:
    atlas, _, _, _ = audit._read_inputs(repaired, (SEED,))
    original = atlas.loc[audit._candidate_type(atlas).eq("original_but")].copy()
    chosen = pool.iloc[selected].copy()
    required = set(
        original.loc[original["class_name"].astype(str).eq(CLASS_NAME), "idx"].astype(int)
    )
    required.update(chosen["global_index"].astype(int))
    indices = np.asarray(sorted(required), dtype=int)
    signals = np.load(audit._signal_path(repaired), allow_pickle=False)["X"]
    raw = audit.independent_raw_representation(signals[indices])
    position = {int(index): pos for pos, index in enumerate(indices)}
    get_raw = lambda frame, column: raw[[position[int(value)] for value in frame[column].astype(int)]]
    anchor = original.loc[
        original["split"].astype(str).eq("train") & original["class_name"].astype(str).eq(CLASS_NAME)
    ]
    anchor_raw = get_raw(anchor, "idx")
    generated_raw = get_raw(chosen, "global_index")
    rows = []
    for split in ("val", "test"):
        heldout = original.loc[
            original["split"].astype(str).eq(split) & original["class_name"].astype(str).eq(CLASS_NAME)
        ]
        metrics = audit._distribution_metrics(
            anchor_raw,
            get_raw(heldout, "idx"),
            generated_raw,
            heldout["record_id"].astype(str).str[:3].to_numpy(),
            chosen["donor_subject"].astype(str).to_numpy(),
            chosen["carrier_key"].astype(str).to_numpy(),
            seed=SEED + (0 if split == "val" else 1009),
            metric_repeats=metric_repeats,
            c2st_repeats=c2st_repeats,
            max_rows=192,
        )
        rows.append(
            {
                "class_name": CLASS_NAME,
                "audit_split": split,
                "construction": "smc_native30_exploratory",
                "selection_seed": SEED,
                "representation": "single-lead relative 32-bin log-PSD + dense ACF; excluded from SMC objective",
                **metrics,
            }
        )
    transfer = audit._transfer(atlas, chosen, CLASS_NAME, SEED)
    new = pd.DataFrame(rows)
    formal = pd.read_csv(repaired / "audit" / "but_revised_smc_distribution_audit.csv")
    comparison = pd.concat(
        [
            formal.loc[
                formal["class_name"].eq(CLASS_NAME)
                & formal["selection_seed"].eq(SEED)
                & formal["construction"].isin(["native_reference", "random", "smc"])
            ],
            new,
        ],
        ignore_index=True,
    )
    comparison.to_csv(out / "independent_raw_comparison.csv", index=False)
    write_json(out / "transfer.json", transfer)
    return {
        "metric_repeats": metric_repeats,
        "c2st_repeats": c2st_repeats,
        "max_rows_per_domain": 192,
        "distribution_rows": new.to_dict("records"),
        "transfer": transfer,
        "comparison_csv": str(out / "independent_raw_comparison.csv"),
    }


def run(repaired: Path, out: Path, device: str, force: bool, metric_repeats: int, c2st_repeats: int) -> dict:
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    selected, selector_meta, pool = _selector(repaired, out, device, force)
    audit_result = _audit(repaired, out, selected, pool, metric_repeats, c2st_repeats)
    summary = {
        "status": "complete_exploratory",
        "scope": "BUT-medium only",
        "seed": SEED,
        "native_target": NATIVE_N,
        "native_fraction_actual": NATIVE_N / K,
        "bad_status": "not_run_pool_infeasible_for_30pct_unique_native_candidates",
        "selection_used_validation_or_test": False,
        "selector": selector_meta,
        "audit": audit_result,
        "total_elapsed_seconds": time.perf_counter() - started,
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploratory BUT-medium SMC with exactly 30% native-derived candidates")
    parser.add_argument(
        "--repaired-root",
        type=Path,
        default=Path("outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/but/revised_smc_anchor_repair"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/but/exploratory_native30_medium"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--metric-repeats", type=int, default=200)
    parser.add_argument("--c2st-repeats", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(args.repaired_root.resolve(), args.out.resolve(), args.device, args.force, args.metric_repeats, args.c2st_repeats)


if __name__ == "__main__":
    main()
