from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .common import write_json


SEEDS = (20260876, 20260877, 20260878)


def _summary_paths(root: Path) -> dict[tuple[str, int], Path]:
    return {
        ("medium", 20260876): root.parent / "exploratory_unified_anchor_audit_s20260876" / "summary.json",
        ("bad", 20260876): root.parent / "bad_sqi_gate99" / "summary.json",
        **{
            (class_name, seed): root / class_name / f"seed_{seed}" / "summary.json"
            for class_name in ("medium", "bad")
            for seed in SEEDS[1:]
        },
    }


def _rows(summary: dict[str, object], class_name: str, seed: int) -> tuple[list[dict[str, object]], dict[str, float]]:
    rows: list[dict[str, object]] = []
    for representation, key in (("raw", "raw_audit"), ("sqi7", "sqi7_audit")):
        for item in summary[key]:
            if item.get("class_name", class_name) != class_name:
                continue
            rows.append({"class_name": class_name, "seed": seed, "representation": representation, **item})
    if "energies" in summary:
        energies = summary["energies"]
    else:
        class_result = summary["classes"][class_name]
        energies = {"matched_random": class_result["random_energy"], "smc_native30": class_result["smc_energy"]}
    return rows, {name: float(value) for name, value in energies.items()}


def run(root: Path) -> dict[str, object]:
    summaries = _summary_paths(root)
    missing = [str(path) for path in summaries.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing seed summaries: {missing}")
    metric_rows: list[dict[str, object]] = []
    energy_rows: list[dict[str, object]] = []
    for (class_name, seed), path in summaries.items():
        summary = json.loads(path.read_text(encoding="utf-8"))
        rows, energies = _rows(summary, class_name, seed)
        metric_rows.extend(rows)
        for construction, energy in energies.items():
            energy_rows.append(
                {"class_name": class_name, "seed": seed, "construction": construction, "energy": energy}
            )
    metrics = pd.DataFrame(metric_rows)
    energy = pd.DataFrame(energy_rows)
    metric_columns = ["c2st_auc", "rbf_mmd", "swd", "within_native_mmd", "delta_mmd"]
    aggregate = (
        metrics.groupby(["class_name", "representation", "construction"])[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    aggregate.columns = [
        "_".join(str(part) for part in column if part).rstrip("_") if isinstance(column, tuple) else column
        for column in aggregate.columns
    ]
    energy_aggregate = energy.groupby(["class_name", "construction"])["energy"].agg(["mean", "std"]).reset_index()
    root.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(root / "seed_metrics.csv", index=False)
    aggregate.to_csv(root / "aggregate_metrics.csv", index=False)
    energy.to_csv(root / "seed_energies.csv", index=False)
    energy_aggregate.to_csv(root / "aggregate_energies.csv", index=False)
    result = {
        "status": "complete",
        "protocol": "unified BUT train anchor/audit, exact30; medium no gate; bad anchor-only SQI99 gate",
        "seeds": list(SEEDS),
        "seed_rows": int(len(metrics)),
        "aggregate_rows": int(len(aggregate)),
        "files": {
            "seed_metrics": "seed_metrics.csv",
            "aggregate_metrics": "aggregate_metrics.csv",
            "seed_energies": "seed_energies.csv",
            "aggregate_energies": "aggregate_energies.csv",
        },
    }
    write_json(root / "summary.json", result)
    return result


def acceptance(root: Path, *, write: bool = True) -> dict[str, object]:
    summaries = {
        key: json.loads(path.read_text(encoding="utf-8"))
        for key, path in _summary_paths(root).items()
    }
    metrics = pd.read_csv(root / "seed_metrics.csv")
    aggregate = pd.read_csv(root / "aggregate_metrics.csv")
    energies: list[dict[str, object]] = []
    runs: list[dict[str, object]] = []
    expected = {"medium": (1553, 466), "bad": (3498, 1049)}
    for (class_name, seed), summary in summaries.items():
        item = summary.get("classes", {}).get(class_name, summary)
        values = summary.get("energies") or {
            "matched_random": item["random_energy"],
            "smc": item["smc_energy"],
        }
        smc_key = next(name for name in values if str(name).startswith("smc"))
        energies.append(
            {
                "class_name": class_name,
                "seed": seed,
                "random": float(values["matched_random"]),
                "smc": float(values[smc_key]),
            }
        )
        runs.append(
            {
                "class_name": class_name,
                "seed": seed,
                "k": int(item["k"]),
                "native_target": int(item["native_target"]),
                "terminal_stop_reason": item["terminal_stop_reason"],
                "bad_gate_audit_accessed": item.get("gate", {}).get("audit_accessed") if class_name == "bad" else None,
            }
        )
    manifest = pd.read_csv(root.parent / "exploratory_unified_anchor_audit_s20260876" / "anchor_audit_manifest.csv")
    anchor = set(manifest.loc[manifest["audit_role"].eq("anchor"), "source_idx"].astype(str))
    audit = set(manifest.loc[manifest["audit_role"].eq("audit"), "source_idx"].astype(str))
    canonical_manifest = (
        manifest.sort_values(["record_id", "old_idx", "source_idx"])[
            ["source_idx", "record_id", "old_idx", "block_id", "audit_role"]
        ]
        .to_csv(index=False, lineterminator="\n")
        .encode()
    )
    split_manifest_sha256 = hashlib.sha256(canonical_manifest).hexdigest()
    base_summary = summaries[("medium", 20260876)]
    raw = metrics["representation"].eq("raw")
    sqi7 = metrics["representation"].eq("sqi7")
    checks = {
        "three_seeds": set(metrics["seed"].astype(int)) == set(SEEDS) and len(runs) == 6,
        "metric_rows_36": len(metrics) == 36,
        "aggregate_rows_12": len(aggregate) == 12,
        "frozen_k_and_native_targets": all(
            (run["k"], run["native_target"]) == expected[run["class_name"]] for run in runs
        ),
        "smc_energy_below_random_6_of_6": len(energies) == 6 and all(row["smc"] < row["random"] for row in energies),
        "objective_stable_6_of_6": len(runs) == 6 and all(run["terminal_stop_reason"] == "objective_stable" for run in runs),
        "audit_n_192_every_domain": bool(
            metrics.loc[raw, "n_per_domain"].eq(192).all()
            and metrics.loc[sqi7, "n_audit_sampled"].eq(192).all()
            and metrics.loc[sqi7, "n_compared_sampled"].eq(192).all()
        ),
        "anchor_audit_source_windows_disjoint": not (anchor & audit),
        "split_manifest_hash_matches_summary": (
            split_manifest_sha256 == base_summary.get("split_manifest_sha256")
        ),
        "bad_gate_audit_accessed_false": all(
            run["bad_gate_audit_accessed"] is False for run in runs if run["class_name"] == "bad"
        ),
    }
    result: dict[str, object] = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "runs": runs,
        "energies": energies,
        "anchor_source_windows": len(anchor),
        "audit_source_windows": len(audit),
        "split_manifest_sha256": split_manifest_sha256,
        "candidate_source_manifest_sha256": base_summary.get("candidate_generation", {}).get(
            "source_manifest_sha256"
        ),
        "candidate_source_signals_sha256": base_summary.get("candidate_generation", {}).get(
            "source_signals_sha256"
        ),
    }
    if write:
        write_json(root / "acceptance.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate frozen BUT data-side three-seed audit")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            "outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/but/"
            "data_side_three_seeds"
        ),
    )
    parser.add_argument("--accept-only", action="store_true", help="validate frozen outputs without rerunning experiments")
    args = parser.parse_args()
    result = acceptance(args.root.resolve()) if args.accept_only else run(args.root.resolve())
    print(json.dumps(result, indent=2))
    if result.get("status") == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
