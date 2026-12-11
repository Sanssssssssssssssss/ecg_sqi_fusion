from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
import torch

from .common import Paths, ensure_dirs, figure_export_path, git_commit, run_date, write_json


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "legend.frameon": False,
    }
)

INVALID_DESCENDANT_STATUS = "historical_invalid_descendant_leakage"


def _save_figure(fig: plt.Figure, base: Path) -> Path:
    paths = {fmt: figure_export_path(base, fmt) for fmt in ("png", "svg", "pdf")}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths["png"], dpi=600, bbox_inches="tight")
    fig.savefig(paths["svg"], bbox_inches="tight")
    fig.savefig(paths["pdf"], bbox_inches="tight")
    return paths["png"]


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def _markdown(frame: pd.DataFrame, *, floatfmt: str | None = None) -> str:
    """Render the small report tables without pandas' optional tabulate dependency."""
    def cell(value: Any) -> str:
        if isinstance(value, (list, tuple, dict, np.ndarray)):
            return json.dumps(value, ensure_ascii=False).replace("|", "\\|")
        if pd.isna(value):
            return ""
        if floatfmt and isinstance(value, (float, np.floating)):
            value = format(float(value), floatfmt)
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [cell(value) for value in frame.columns]
    rows = [[cell(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    return "\n".join(
        ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
        + ["| " + " | ".join(row) + " |" for row in rows]
    )


def _smc_space_diagnosis(paths: Paths, root: Path | None = None) -> pd.DataFrame:
    from .revision import _feature_columns, _robust_arrays, energy_numpy

    root = root or paths.out / "revision_v2" / "seta" / "smc_exact30_anchor_repair"
    summary = _read_json(root / "summary.json") or {}
    input_root = Path(summary.get("input_root", root))
    manifest_path = input_root / "cross_audit_manifest.csv"
    if not manifest_path.exists():
        return pd.DataFrame()
    manifest = _read_csv(manifest_path)
    if manifest.empty:
        return pd.DataFrame()
    train_poor = manifest.loc[
        manifest["split"].eq("train")
        & manifest["generated"].astype(int).eq(0)
        & manifest["y"].astype(int).eq(0)
    ]
    rows = []
    for fold in (0, 1):
        fold_root = root / f"fold{fold}"
        input_fold_root = input_root / f"fold{fold}"
        pool = _read_csv(input_fold_root / "candidate_pool.csv")
        if pool.empty:
            continue
        meta = _read_json(fold_root / "smc_s20260876.json") or {}
        expansion = _read_json(input_fold_root / "candidate_pool_expansion.json") or {}
        quota = int(meta.get("support_quotas", expansion.get("strict_quotas", {})).get("severe", 0))
        severe = pool.loc[pool["lead_support_bin"].astype(str).eq("severe")]
        capacity = (
            severe.loc[severe["candidate_type"].eq("seta_native_morph"), "source_record_id"].astype(str).nunique()
            + severe.loc[severe["candidate_type"].eq("ptb12_morph"), "ptb_patient_id"].nunique()
            + severe.loc[severe["candidate_type"].eq("noise_style"), "source_record_id"].astype(str).nunique()
        )
        overlaps, native, random_energy, smc_energy = [], [], [], []
        target = train_poor.loc[train_poor["revision_fold"].ne(fold)].reset_index(drop=True)
        columns = _feature_columns(pool)
        target_z, pool_z = _robust_arrays(target, pool, columns)
        for seed in (20260876, 20260877, 20260878):
            random_selection = _read_csv(fold_root / f"random_s{seed}.csv")
            smc_selection = _read_csv(fold_root / f"smc_s{seed}.csv")
            if random_selection.empty or smc_selection.empty:
                continue
            random_idx = set(random_selection["pool_index"].astype(int))
            smc_idx = set(smc_selection["pool_index"].astype(int))
            overlaps.append(len(random_idx & smc_idx))
            native.append(int(pool.iloc[list(smc_idx)]["candidate_type"].eq("seta_native_morph").sum()))
            seed_meta = _read_json(fold_root / f"smc_s{seed}.json") or meta
            scale_dict = seed_meta.get("energy_scale", {})
            scale = np.asarray(
                [scale_dict.get("mean", np.nan), scale_dict.get("std", np.nan), scale_dict.get("quantile", np.nan)],
                dtype=float,
            )
            if np.isfinite(scale).all():
                random_energy.append(float(energy_numpy(pool_z[sorted(random_idx)][None], target_z, scale)[0]))
                smc_energy.append(float(energy_numpy(pool_z[sorted(smc_idx)][None], target_z, scale)[0]))
        anchor_donors = int(train_poor.loc[train_poor["revision_fold"].ne(fold), "record_id"].nunique())
        trace = _read_csv(fold_root / "smc_trace_s20260876.csv")
        config = meta.get("config", {})
        rows.append(
            {
                "fold": fold,
                "anchor_native_poor_donors": anchor_donors,
                "implicit_native_ceiling_pct": 100.0 * anchor_donors / 383.0,
                "native_target_pct": 100.0 * float(config.get("native_min", np.mean(native) if native else 0)) / 383.0,
                "native_donor_cap": int(config.get("native_donor_cap", 0)),
                "smc_native_pct_mean": 100.0 * float(np.mean(native)) / 383.0 if native else np.nan,
                "severe_quota": quota,
                "severe_unique_capacity": int(capacity),
                "support_capacity_margin": int(expansion.get("support_capacity_margin", 0)),
                "expanded_severe_added": int(expansion.get("added_actual_support", {}).get("severe", 0)),
                "random_smc_overlap_pct_mean": 100.0 * float(np.mean(overlaps)) / 383.0 if overlaps else np.nan,
                "random_objective_energy_mean": float(np.mean(random_energy)) if random_energy else np.nan,
                "smc_objective_energy_mean": float(np.mean(smc_energy)) if smc_energy else np.nan,
                "smc_minus_random_objective_energy": float(np.mean(smc_energy) - np.mean(random_energy)) if random_energy else np.nan,
                "temperature_stages": int(len(trace)),
                "resampling_events": int(trace["resampled"].sum()) if "resampled" in trace else 0,
                "terminal_stop_reason": meta.get("terminal_stop_reason", "pending"),
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame.to_csv(paths.source_data / "table_R1_smc_search_space_diagnosis.csv", index=False)
    return frame


def _status(delta: float, ci_high: float | None = None) -> str:
    if delta >= 0:
        return "IMPROVED_OR_EQUAL"
    if delta <= -0.02 or (ci_high is not None and ci_high < 0):
        return "MATERIAL_REGRESSION"
    return "SMALL_OR_UNCERTAIN_REGRESSION"


def _status_label(delta: float, ci_high: float | None = None) -> str:
    return {
        "MATERIAL_REGRESSION": "MATERIAL REGRESSION",
        "SMALL_OR_UNCERTAIN_REGRESSION": "SMALL/UNCERTAIN REGRESSION",
    }.get(_status(delta, ci_high), _status(delta, ci_high))


def _audit_results(paths: Paths, audit_root: Path | None = None) -> dict[str, Any] | None:
    result: dict[str, Any] = {}
    audit_root = audit_root or paths.out / "revision_v2" / "seta" / "smc_exact30_anchor_repair" / "audit"
    for key, filename in (("raw_waveform", "seta_revision_cross_audit_raw.csv"), ("sqi84", "seta_revision_cross_audit_84sqi.csv")):
        path = audit_root / filename
        if not path.exists():
            continue
        frame = _read_csv(path)
        if frame.empty or "construction" not in frame:
            continue
        frame["construction"] = frame["construction"].replace(
            {"revised_smc_anchor_repair": "smc", "revised_smc_exact30": "smc"}
        )
        metrics = [c for c in ("c2st_auc", "rbf_mmd", "swd", "delta_mmd", "quality_transfer_auc", "poor_recall_at_audit_sp95", "audit_acceptable_specificity") if c in frame]
        rows = []
        for construction, group in frame.groupby("construction"):
            row: dict[str, Any] = {"construction": construction, "runs": int(len(group))}
            for metric in metrics:
                row[f"{metric}_mean"] = float(group[metric].mean())
                row[f"{metric}_sd"] = float(group[metric].std(ddof=1))
            rows.append(row)
        result[key] = rows
    return result or None


def _but_smc_audit(paths: Paths, audit_root: Path | None = None) -> dict[str, Any]:
    audit_root = audit_root or paths.out / "revision_v2" / "but" / "revised_smc_anchor_repair" / "audit"
    validation = _read_json(audit_root / "input_validation.json")
    summary = _read_json(audit_root / "summary.json")
    filenames = {
        "distribution": "but_revised_smc_distribution_audit.csv",
        "transfer": "but_revised_smc_transfer_audit.csv",
        "selector": "but_revised_smc_selector_ledger.csv",
        "trace": "but_revised_smc_trace_ledger.csv",
    }
    tables = {name: _read_csv(audit_root / filename) for name, filename in filenames.items()}
    missing = [filename for name, filename in filenames.items() if tables[name].empty]
    if validation and validation.get("status") == INVALID_DESCENDANT_STATUS:
        status = INVALID_DESCENDANT_STATUS
    elif validation and validation.get("status") == "valid" and summary and summary.get("status") == "complete" and not missing:
        status = "complete"
    else:
        status = "pending"
    return {
        "status": status,
        "root": str(audit_root),
        "summary": summary,
        "input_validation": validation,
        "missing_outputs": missing,
        "tables": {name: frame.to_dict(orient="records") for name, frame in tables.items() if not frame.empty},
    }


def _but_data_side_audit(paths: Paths) -> dict[str, Any]:
    root = paths.out / "revision_v2" / "but" / "data_side_three_seeds"
    summary = _read_json(root / "summary.json")
    acceptance = _read_json(root / "acceptance.json")
    filenames = {
        "aggregate_metrics": "aggregate_metrics.csv",
        "aggregate_energies": "aggregate_energies.csv",
        "seed_metrics": "seed_metrics.csv",
        "seed_energies": "seed_energies.csv",
    }
    tables = {name: _read_csv(root / filename) for name, filename in filenames.items()}
    missing = [filename for name, filename in filenames.items() if tables[name].empty]
    status = (
        "complete"
        if summary
        and summary.get("status") == "complete"
        and acceptance
        and acceptance.get("status") == "passed"
        and summary.get("seeds") == [20260876, 20260877, 20260878]
        and len(tables["aggregate_metrics"]) == 12
        and len(tables["seed_metrics"]) == 36
        and not missing
        else "pending"
    )
    return {
        "status": status,
        "root": str(root),
        "summary": summary,
        "acceptance": acceptance,
        "missing_outputs": missing,
        "tables": {name: frame.to_dict(orient="records") for name, frame in tables.items() if not frame.empty},
    }


def _regression_ledger(paths: Paths, but: dict[str, Any] | None, seta: dict[str, Any] | None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    old_but_path = paths.tables / "but_model_comparison.csv"
    if old_but_path.exists() and but and but.get("deep_models", {}).get("full"):
        old = pd.read_csv(old_but_path).loc[lambda d: d["run_id"].eq("but_e31_query_mean_fused_conformer")].iloc[0]
        new = but["deep_models"]["full"]
        for old_col, new_col in (("test_acc", "accuracy"), ("test_macro_f1", "macro_f1"), ("poor_recall", "bad_recall")):
            delta = float(new[new_col]) - float(old[old_col])
            rows.append(
                {
                    "dataset": "BUT QDB",
                    "model": "Full E31",
                    "metric": new_col,
                    "old": float(old[old_col]),
                    "new": float(new[new_col]),
                    "delta": delta,
                    "status": "HISTORICAL_NONCOMPARABLE",
                    "magnitude_flag": _status_label(delta),
                    "comparability": "historical_noncomparable",
                    "reason": "old result used a window-level split; new result is a fixed 9/3/3 subject-grouped holdout",
                }
            )
    old_seta_path = paths.tables / "seta_repaired_model_comparison_with_se_sp_auc.csv"
    if old_seta_path.exists() and seta and seta.get("model_comparison"):
        old_table = pd.read_csv(old_seta_path)
        comparisons = (
            ("seta_smc_gapfill_e31style_waveform", "conformer", "SMC waveform"),
            ("seta_smc_gapfill_sqi_svmrbf_selected5", "selected5_svm", "SMC selected-five SQI"),
        )
        for run_id, model, label in comparisons:
            old_rows = old_table.loc[old_table["run_id"].eq(run_id)]
            new = next((row for row in seta["model_comparison"] if row.get("construction") == "revised_smc" and row.get("model") == model), None)
            if old_rows.empty or new is None:
                continue
            old = old_rows.iloc[0]
            for old_col, new_col in (("acc", "accuracy"), ("balanced_acc", "balanced_accuracy"), ("original_unacceptable_recall", "poor_recall")):
                delta = float(new[new_col]) - float(old[old_col])
                rows.append(
                    {
                        "dataset": "Set-A",
                        "model": label,
                        "metric": new_col,
                        "old": float(old[old_col]),
                        "new": float(new[new_col]),
                        "delta": delta,
                        "status": _status_label(delta),
                        "comparability": "paired_same_split",
                        "reason": "same exploratory held-out records and unified validation threshold protocol",
                    }
                )
    return pd.DataFrame(rows)


def _smc_figure(paths: Paths, root: Path | None = None) -> Path | None:
    root = root or paths.out / "revision_v2" / "seta" / "smc_anchor_repair"
    if _read_json(root / "summary.json") is None:
        return None
    candidates = sorted(root.glob("fold*/smc_trace_s*.csv"))
    if not candidates:
        return None
    parts = []
    for path in candidates:
        trace = pd.read_csv(path)
        trace["fold"] = int(path.parent.name.replace("fold", ""))
        match = re.search(r"_s(\d+)$", path.stem)
        trace["selection_seed"] = int(match.group(1)) if match else -1
        parts.append(trace)
    trace = pd.concat(parts, ignore_index=True)
    source = paths.source_data / "fig_R1_smc_convergence.csv"
    trace.to_csv(source, index=False)
    final = trace.sort_values("stage").groupby(["fold", "selection_seed"], as_index=False).tail(1).reset_index(drop=True)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    x = np.arange(len(final))
    ax.scatter(x, final["energy_min"], s=16, color="#2463a7", label="minimum")
    ax.scatter(x, final["energy_mean"], s=16, facecolors="none", edgecolors="#2463a7", label="particle mean")
    ax.set_xlabel("fold x selection-seed run")
    ax.set_ylabel("calibrated energy")
    ax.grid(axis="y", color="#d9dee5", linewidth=0.7)
    ax.legend(loc="best")
    ax2.scatter(x, final["ess"], s=16, color="#b7791f")
    ax2.axhline(32, color="#4b5563", linestyle="--", linewidth=0.8, label="resampling threshold")
    ax2.set_xlabel("fold x selection-seed run")
    ax2.set_ylabel("final effective sample size")
    ax2.grid(axis="y", color="#d9dee5", linewidth=0.7)
    ax2.legend(loc="best")
    fig.suptitle("Anchor-only SMC diagnostics across cross-audit runs")
    out = _save_figure(fig, paths.figures / "fig_R1_smc_convergence")
    plt.close(fig)
    return out


def _but_figure(paths: Paths, but: dict[str, Any] | None) -> Path | None:
    if not but:
        return None
    rows = []
    for name in ("global_sqi", "local_sqi"):
        value = but.get(name)
        if value:
            rows.append({"model": name, **{metric: value[metric] for metric in ("accuracy", "macro_f1", "balanced_accuracy")}, **{f"{metric}_sd": 0.0 for metric in ("accuracy", "macro_f1", "balanced_accuracy")}})
    for name, value in but.get("deep_models", {}).items():
        stats = value.get("mean_sd", {})
        rows.append(
            {
                "model": name,
                **{metric: stats[metric]["mean"] for metric in ("accuracy", "macro_f1", "balanced_accuracy")},
                **{f"{metric}_sd": stats[metric]["sd"] for metric in ("accuracy", "macro_f1", "balanced_accuracy")},
            }
        )
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    frame["model"] = frame["model"].replace(
        {"global_sqi": "Global SQI", "local_sqi": "Local SQI", "cnn": "1D ResNet", "full": "Full E31", "class_only": "Class-only E31", "raw_only": "Raw-only E31"}
    )
    frame.to_csv(paths.source_data / "fig_R2_but_subject_grouped_models.csv", index=False)
    x = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    width = 0.25
    colors = ["#2463a7", "#b7791f", "#6b7280"]
    for j, metric in enumerate(("accuracy", "macro_f1", "balanced_accuracy")):
        ax.bar(
            x + (j - 1) * width,
            frame[metric],
            width,
            yerr=frame[f"{metric}_sd"],
            capsize=2,
            error_kw={"elinewidth": 0.8},
            label=metric.replace("_", " "),
            color=colors[j],
        )
    ax.set_xticks(x, frame["model"], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("fixed-holdout test metric")
    ax.grid(axis="y", color="#d9dee5", linewidth=0.7)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.set_title("BUT QDB fixed subject-grouped holdout")
    fig.tight_layout()
    out = _save_figure(fig, paths.figures / "fig_R2_but_subject_grouped_models")
    plt.close(fig)
    return out


def _audit_figure(paths: Paths, audit: dict[str, Any] | None) -> Path | None:
    if not audit:
        return None
    rows = [{"audit_space": space, **row} for space, values in audit.items() for row in values]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return None
    frame.to_csv(paths.source_data / "fig_R3_seta_independent_audit.csv", index=False)
    methods = [name for name in ("fixed_synthetic", "random", "smc") if name in set(frame["construction"])]
    spaces = [name for name in ("raw_waveform", "sqi84") if name in set(frame["audit_space"])]
    colors = {"fixed_synthetic": "#6b7280", "random": "#b7791f", "smc": "#2463a7"}
    labels = {"fixed_synthetic": "Fixed synthetic", "random": "Matched random", "smc": "SMC"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    x = np.arange(len(spaces))
    width = 0.24
    for ax, metric, ylabel in zip(axes, ("c2st_auc", "delta_mmd"), ("C2ST AUC (lower is better)", "calibrated delta MMD (lower is better)")):
        for j, method in enumerate(methods):
            values = frame.set_index(["audit_space", "construction"])
            mean = [values.loc[(space, method), f"{metric}_mean"] for space in spaces]
            sd = [values.loc[(space, method), f"{metric}_sd"] for space in spaces]
            ax.bar(
                x + (j - 1) * width,
                mean,
                width,
                yerr=sd,
                capsize=2,
                error_kw={"elinewidth": 0.8},
                color=colors[method],
                label=labels[method],
            )
        ax.set_xticks(x, ["raw waveform", "84-SQI"][: len(spaces)])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#d9dee5", linewidth=0.7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3)
    fig.suptitle("Independent Set-A construction audit", y=1.02)
    out = _save_figure(fig, paths.figures / "fig_R3_seta_independent_audit")
    plt.close(fig)
    return out


def _but_audit_figure(paths: Paths, audit: dict[str, Any] | None) -> Path | None:
    if not audit or audit.get("status") != "complete":
        return None
    frame = pd.DataFrame(audit.get("tables", {}).get("distribution", []))
    metrics = ("c2st_auc_mean", "rbf_mmd_mean", "swd_mean", "delta_mmd_mean")
    required = {"class_name", "audit_split", "construction", *metrics}
    if frame.empty or not required.issubset(frame.columns):
        return None
    grouped = (
        frame.groupby(["class_name", "audit_split", "construction"], as_index=False)
        .agg(
            selection_seed_n=("selection_seed", "nunique"),
            **{metric: (metric, "mean") for metric in metrics},
            **{f"{metric}_seed_sd": (metric, lambda values: float(values.std(ddof=1)) if len(values) > 1 else 0.0) for metric in metrics},
        )
    )
    grouped.to_csv(paths.source_data / "fig_R4_but_revised_smc_audit.csv", index=False)
    categories = [(class_name, split) for class_name in ("medium", "bad") for split in ("val", "test")]
    methods = [name for name in ("native_reference", "random", "smc") if name in set(grouped["construction"])]
    colors = {"native_reference": "#6b7280", "random": "#b7791f", "smc": "#2463a7"}
    hatches = {"native_reference": "", "random": "//", "smc": ".."}
    labels = {"native_reference": "Native reference", "random": "Matched random", "smc": "SMC"}
    titles = {
        "c2st_auc_mean": "C2ST AUC",
        "rbf_mmd_mean": "RBF-MMD",
        "swd_mean": "sliced Wasserstein distance",
        "delta_mmd_mean": "within-native calibrated delta MMD",
    }
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    x = np.arange(len(categories))
    width = 0.24
    indexed = grouped.set_index(["class_name", "audit_split", "construction"])
    for ax, metric in zip(axes.flat, metrics):
        for offset, method in enumerate(methods):
            means, errors = [], []
            for class_name, split in categories:
                key = (class_name, split, method)
                means.append(float(indexed.loc[key, metric]) if key in indexed.index else np.nan)
                errors.append(float(indexed.loc[key, f"{metric}_seed_sd"]) if key in indexed.index else 0.0)
            ax.bar(
                x + (offset - (len(methods) - 1) / 2) * width,
                means,
                width,
                yerr=errors,
                capsize=2,
                color=colors[method],
                edgecolor="#374151",
                linewidth=0.5,
                hatch=hatches[method],
                label=labels[method],
            )
        if metric == "c2st_auc_mean":
            ax.axhline(0.5, color="#374151", linestyle="--", linewidth=0.7)
        if metric == "delta_mmd_mean":
            ax.axhline(0.0, color="#374151", linewidth=0.7)
        ax.set_title(titles[metric])
        ax.set_xticks(x, [f"{class_name}\n{split}" for class_name, split in categories])
        ax.grid(axis="y", color="#d9dee5", linewidth=0.7)
    axes[0, 0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(1.05, 1.32))
    fig.suptitle("BUT SMC independent raw-waveform audit")
    out = _save_figure(fig, paths.figures / "fig_R4_but_revised_smc_audit")
    plt.close(fig)
    return out


def _but_data_side_figure(paths: Paths, audit: dict[str, Any] | None) -> Path | None:
    if not audit or audit.get("status") != "complete":
        return None
    frame = pd.DataFrame(audit.get("tables", {}).get("aggregate_metrics", []))
    required = {"class_name", "representation", "construction", "c2st_auc_mean", "rbf_mmd_mean", "swd_mean", "delta_mmd_mean"}
    if frame.empty or not required.issubset(frame.columns):
        return None
    frame["method"] = frame["construction"].where(
        ~frame["construction"].astype(str).str.startswith("smc_"), "smc"
    ).replace({"matched_random": "random"})
    frame.to_csv(paths.source_data / "fig_R4_but_revised_smc_audit.csv", index=False)
    categories = [(quality, representation) for quality in ("medium", "bad") for representation in ("raw", "sqi7")]
    methods = ("native_reference", "random", "smc")
    colors = {"native_reference": "#6b7280", "random": "#b7791f", "smc": "#2463a7"}
    labels = {"native_reference": "Native reference", "random": "Matched random", "smc": "SMC"}
    metrics = (
        ("c2st_auc_mean", "c2st_auc_std", "C2ST AUC"),
        ("rbf_mmd_mean", "rbf_mmd_std", "RBF-MMD"),
        ("swd_mean", "swd_std", "sliced Wasserstein distance"),
        ("delta_mmd_mean", "delta_mmd_std", "within-native calibrated delta MMD"),
    )
    indexed = frame.set_index(["class_name", "representation", "method"])
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    x = np.arange(len(categories))
    width = 0.24
    for ax, (metric, error, title) in zip(axes.flat, metrics):
        for offset, method in enumerate(methods):
            means = [float(indexed.loc[category + (method,), metric]) for category in categories]
            errors = [float(indexed.loc[category + (method,), error]) for category in categories]
            ax.bar(x + (offset - 1) * width, means, width, yerr=errors, capsize=2, color=colors[method], label=labels[method])
        if metric == "c2st_auc_mean":
            ax.axhline(0.5, color="#374151", linestyle="--", linewidth=0.7)
        ax.set_title(title)
        ax.set_xticks(x, [f"{quality}\n{representation}" for quality, representation in categories])
        ax.grid(axis="y", color="#d9dee5", linewidth=0.7)
    axes[0, 0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(1.05, 1.32))
    fig.suptitle("BUT train anchor/audit: three-seed augmentation diagnostics")
    out = _save_figure(fig, paths.figures / "fig_R4_but_revised_smc_audit")
    plt.close(fig)
    return out


def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _but_v2_rows(but: dict[str, Any] | None, line: str = "legacy_models") -> list[dict[str, Any]]:
    if not but or line not in but:
        return []
    value = but[line]
    rows: list[dict[str, Any]] = []
    for name in ("global_7sqi_rbf_svm", "global_7sqi_lm_mlp"):
        metric = value.get("baselines", {}).get(name, {}).get("full_native_test")
        if metric:
            rows.append({"model": name, "aggregation": "deterministic", **metric})
    if value.get("local_sqi"):
        rows.append({"model": "local_sqi", "aggregation": "deterministic", **value["local_sqi"]["full_native_test"]})
    for name, model in value.get("deep_models", {}).items():
        metric = model.get("ensemble", {}).get("full_native_test", {})
        mean_sd = model.get("mean_sd", {})
        rows.append(
            {
                "model": name,
                "aggregation": "three-seed probability ensemble",
                **metric,
                **{f"{key}_mean": stats["mean"] for key, stats in mean_sd.items()},
                **{f"{key}_sd": stats["sd"] for key, stats in mean_sd.items()},
                **{
                    f"{key}_seed_mean_sd": f"{mean_sd[key]['mean']:.4f} +/- {mean_sd[key]['sd']:.4f}"
                    for key in ("accuracy", "macro_f1", "balanced_accuracy")
                    if key in mean_sd
                },
            }
        )
    return rows


def _but_window_figure(paths: Paths, but: dict[str, Any] | None) -> Path | None:
    rows = _but_v2_rows(but, "legacy_models")
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    labels = {
        "global_7sqi_rbf_svm": "7-SQI RBF-SVM",
        "global_7sqi_lm_mlp": "7-SQI LM-MLP",
        "local_sqi": "Local SQI",
        "cnn": "Matched ResNet",
        "full": "Full Conformer",
        "class_only": "Class-only Conformer",
        "raw_only": "Raw-only Conformer",
    }
    frame["label"] = frame["model"].map(labels).fillna(frame["model"])
    source = paths.source_data / "fig_R2_but_window_models.csv"
    frame.to_csv(source, index=False)
    x = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    width = 0.25
    for offset, (metric, color) in enumerate(
        (("accuracy", "#2463a7"), ("macro_f1", "#b7791f"), ("balanced_accuracy", "#6b7280"))
    ):
        ax.bar(x + (offset - 1) * width, frame[metric], width, label=metric.replace("_", " "), color=color)
    ax.set_xticks(x, frame["label"], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("native test metric")
    ax.set_title("BUT QDB within-dataset window-level evaluation")
    ax.grid(axis="y", color="#d9dee5", linewidth=0.7)
    ax.legend(ncol=3, loc="upper center")
    fig.tight_layout()
    out = _save_figure(fig, paths.figures / "fig_R2_but_window_models")
    plt.close(fig)
    return out


def _run_v2_report(paths: Paths) -> dict[str, Any]:
    ensure_dirs(paths)
    seta_smc_root = paths.out / "revision_v2" / "seta" / "smc_exact30_anchor_repair"
    smc = _read_json(seta_smc_root / "summary.json")
    seta_candidate_root = Path(smc.get("input_root")) if smc and smc.get("input_root") else seta_smc_root
    seta_acceptance = _read_json(seta_smc_root / "acceptance.json")
    smc_diagnosis = _smc_space_diagnosis(paths, seta_smc_root) if smc else pd.DataFrame()
    audit = _audit_results(paths)
    historical_kernel_audit = _audit_results(
        paths,
        paths.out / "revision_v2" / "seta" / "smc" / "smc_kernel_repair" / "audit",
    )
    but = _read_json(paths.out / "revision_v2" / "but" / "summary.json")
    but_audit = _but_data_side_audit(paths)
    but_split_robustness = _but_smc_audit(paths)
    legacy_validation_candidates = (
        paths.out / "revision_v2" / "but" / "revised_smc" / "audit_lineage_validation" / "input_validation.json",
        paths.out / "revision_v2" / "but" / "revised_smc" / "audit" / "input_validation.json",
    )
    legacy_but_validation_path = next((path for path in legacy_validation_candidates if path.exists()), legacy_validation_candidates[0])
    legacy_but_validation = _read_json(legacy_but_validation_path)
    legacy_but_revised_status = (
        legacy_but_validation.get("status", "historical_unvalidated")
        if legacy_but_validation
        else "historical_unvalidated"
    )
    seta = _read_json(paths.out / "revision_v2" / "seta" / "model_summary.json")
    seta_artifacts = _read_json(paths.out / "revision_v2" / "seta" / "model_artifact_manifest.json")
    subject_appendix_path = paths.out / "revision" / "but" / "split_sensitivity_seed20260876" / "summary.json"
    subject_appendix = _read_json(subject_appendix_path)
    legacy_rows = _but_v2_rows(but, "legacy_models")
    revised_rows = _but_v2_rows(but, "revised_models")
    ledger_rows: list[dict[str, Any]] = []
    full = next((row for row in legacy_rows if row["model"] == "full"), None)
    if full:
        historical = {"accuracy": 0.9486208761, "macro_f1": 0.9576542244, "balanced_accuracy": 0.9625467321}
        paired = (but or {}).get("legacy_models", {}).get("historical_full_e31_regression") or {}
        for metric, old in historical.items():
            new = float(full.get(f"{metric}_mean", full.get(metric)))
            delta = new - old
            ledger_rows.append(
                {
                    "dataset": "BUT QDB",
                    "model": "Full E31",
                    "metric": metric,
                    "old": old,
                    "new": new,
                    "delta": delta,
                    "status": paired.get("status") if metric == "accuracy" and paired else _status_label(delta),
                    "comparability": "same frozen window-level native test; post-hoc seed set disclosed",
                    "paired_ci95": paired.get("subject_cluster_ci95") if metric == "accuracy" else None,
                }
            )
    if seta and seta.get("model_comparison"):
        old_table = paths.tables / "seta_repaired_model_comparison_with_se_sp_auc.csv"
        if old_table.exists():
            old = pd.read_csv(old_table)
            for run_id, model, label in (
                ("seta_smc_gapfill_e31style_waveform", "conformer", "SMC waveform"),
                ("seta_smc_gapfill_sqi_svmrbf_selected5", "selected5_svm", "SMC selected-five SQI"),
            ):
                before = old.loc[old["run_id"].eq(run_id)]
                after = next(
                    (row for row in seta["model_comparison"] if row.get("construction") == "revised_smc" and row.get("model") == model),
                    None,
                )
                if before.empty or after is None:
                    continue
                for old_key, new_key in (("acc", "accuracy"), ("balanced_acc", "balanced_accuracy"), ("original_unacceptable_recall", "poor_recall")):
                    delta = float(after[new_key]) - float(before.iloc[0][old_key])
                    ledger_rows.append(
                        {
                            "dataset": "Set-A", "model": label, "metric": new_key,
                            "old": float(before.iloc[0][old_key]), "new": float(after[new_key]), "delta": delta,
                            "status": _status_label(delta), "comparability": "paired exploratory Set-A records",
                        }
                    )
    ledger = pd.DataFrame(ledger_rows)
    ledger_path = paths.tables / "chapter4_revision_regression_ledger.csv"
    ledger.to_csv(ledger_path, index=False)
    for row in ledger.loc[ledger["delta"].lt(0)].to_dict(orient="records") if not ledger.empty else []:
        print(f"[{row['status']}] {row['dataset']} {row['model']} {row['metric']}: delta={row['delta']:.4f}", flush=True)
    figures = [
        path
        for path in (
            _smc_figure(paths, seta_smc_root),
            _but_window_figure(paths, but),
            _audit_figure(paths, audit if smc else None),
            _but_data_side_figure(paths, but_audit),
        )
        if path
    ]
    frozen = {
        "generated_on": run_date(),
        "git_commit": git_commit(),
        "smc": smc,
        "seta_independent_audit": audit,
        "seta_anchor_provenance_audit": _read_json(seta_candidate_root / "provenance_audit.json"),
        "seta_exact30_acceptance": seta_acceptance,
        "seta_selector_audit_status": "complete" if smc and audit and seta_acceptance and seta_acceptance.get("status") == "passed" else "pending",
        "seta_smc_search_space_diagnosis": smc_diagnosis.to_dict(orient="records"),
        "historical_seta_smc_kernel_repair_audit": historical_kernel_audit,
        "seta": seta,
        "seta_model_artifacts": seta_artifacts,
        "but": but,
        "but_revised_smc_independent_audit": but_audit,
        "but_data_side_acceptance": but_audit.get("acceptance"),
        "but_data_side_gate_protocol": {
            "medium": _read_json(
                paths.out / "revision_v2" / "but" / "data_side_three_seeds" / "medium" / "seed_20260877" / "gate.json"
            ),
            "bad": _read_json(
                paths.out / "revision_v2" / "but" / "data_side_three_seeds" / "bad" / "seed_20260877" / "gate.json"
            ),
        },
        "but_revised_smc_val_test_robustness_appendix": but_split_robustness,
        "but_revised_smc_selector_summary": _read_json(
            paths.out / "revision_v2" / "but" / "revised_smc_anchor_repair" / "selector_summary.json"
        ),
        "historical_but_revised_smc_status": legacy_but_revised_status,
        "historical_but_revised_smc_input_validation": legacy_but_validation,
        "but_subject_disjoint_robustness_appendix": subject_appendix,
        "regression_ledger": ledger_rows,
        "figures": [str(path.resolve()) for path in figures],
    }
    result_json = paths.reports / "chapter4_revision_results.json"
    write_json(result_json, frozen)
    seta_status_text = (
        "The strict anchor-only Set-A exact-30% selector and independent audit are complete; their frozen tables are the formal SMC evidence below."
        if smc and audit and seta_acceptance and seta_acceptance.get("status") == "passed"
        else "The strict anchor-only Set-A selector/audit is pending; no partial result is promoted into the formal comparison."
    )
    but_status_text = {
        "complete": "The BUT train-only anchor/audit data-side comparison is complete across three frozen selector seeds and is the formal SMC evidence below.",
        "pending": "The BUT revised-SMC independent audit is pending; missing tables are not replaced with estimates.",
    }[but_audit["status"]]
    legacy_status_text = (
        f"The earlier BUT revised-SMC model line is marked `{INVALID_DESCENDANT_STATUS}`, retained only as historical evidence, and excluded from formal comparison because its input validation found validation/test descendants in the generated candidate lineage."
        if legacy_but_revised_status == INVALID_DESCENDANT_STATUS
        else "The earlier BUT revised-SMC model line is retained as historical, unvalidated evidence and is not a formal comparison line."
    )
    seta_summary_text = ""
    if audit:
        raw_index = {row["construction"]: row for row in audit.get("raw_waveform", [])}
        sqi_index = {row["construction"]: row for row in audit.get("sqi84", [])}
        if {"random", "smc"} <= raw_index.keys() and {"random", "smc"} <= sqi_index.keys():
            seta_summary_text = (
                f"Set-A exact-30% SMC improved C2ST over matched Random in raw waveform "
                f"({raw_index['smc']['c2st_auc_mean']:.4f} vs {raw_index['random']['c2st_auc_mean']:.4f}) and 84-SQI "
                f"({sqi_index['smc']['c2st_auc_mean']:.4f} vs {sqi_index['random']['c2st_auc_mean']:.4f}); "
                "raw SWD and audit-poor recall showed small counter-directional differences, so the result is favorable but not uniform."
            )
    but_summary_text = ""
    if but_audit["status"] == "complete":
        summary_metrics = pd.DataFrame(but_audit["tables"]["aggregate_metrics"]).set_index(
            ["class_name", "representation", "construction"]
        )
        but_summary_text = (
            f"BUT medium exact-30% SMC reduced raw C2ST to {summary_metrics.loc[('medium', 'raw', 'smc_native30'), 'c2st_auc_mean']:.4f} "
            f"from {summary_metrics.loc[('medium', 'raw', 'matched_random'), 'c2st_auc_mean']:.4f}; "
            f"the bad gate-99 arm reduced raw C2ST to {summary_metrics.loc[('bad', 'raw', 'smc_sqi_gate99'), 'c2st_auc_mean']:.4f} "
            f"from {summary_metrics.loc[('bad', 'raw', 'matched_random'), 'c2st_auc_mean']:.4f}, while bad seven-SQI diagnostics remained unfavorable."
        )
    lines = [
        "# Chapter 4 Revision Experiment Report", "",
        "## Technical summary", "",
        seta_status_text, "",
        but_status_text, "",
        seta_summary_text, "" if seta_summary_text else "",
        but_summary_text, "" if but_summary_text else "",
        legacy_status_text, "",
        "## Protocol", "",
        "BUT QDB is evaluated as a within-dataset window-level discrimination task. The frozen native test contains 1,849 windows; a pre-frozen class-balanced 492-window subset is secondary. Windows from the same subjects or recordings may occur across partitions, so these results do not establish unseen-subject generalisation. Subject-disjoint results are retained only as an exploratory stress test.", "",
        "Generated BUT samples enter training only. Validation and test remain native-only. Training samples class uniformly, then donor subject uniformly, preserves the frozen train-derived native/generated ratio, and uses no additional class weighting.", "",
        f"The prior subject-disjoint sensitivity audit is retained as an exploratory robustness appendix at `{subject_appendix_path}`; no split is selected or omitted from that audit according to model performance.", "",
    ]
    gate = but.get("legacy_full_gate", {}) if but else {}
    if gate:
        gate_rows = pd.DataFrame(
            [
                {"seed": row["seed"], "accuracy": row["full_native_accuracy"], "passed >=0.92": row["passed_0p92"]}
                for row in gate.get("completed", [])
            ]
        )
        lines += [
            "## Full E31 seed gate", "",
            "Seeds were run in the frozen order 20260876--20260881, with a maximum of six attempts. The first three reaching test accuracy >=0.92 form a post-hoc exploratory stability set; every attempted seed is retained below.", "",
            _markdown(gate_rows, floatfmt=".4f") if not gate_rows.empty else "Pending.", "",
        ]
    if legacy_rows:
        table = pd.DataFrame(legacy_rows)
        keep = [column for column in ("model", "aggregation", "accuracy", "macro_f1", "balanced_accuracy", "accuracy_seed_mean_sd", "macro_f1_seed_mean_sd", "balanced_accuracy_seed_mean_sd", "good_recall", "medium_recall", "bad_recall", "confusion") if column in table]
        lines += ["## BUT legacy-v116 model matrix", "", _markdown(table[keep], floatfmt=".4f"), ""]
        indexed = {row["model"]: row for row in legacy_rows}
        conclusions = []
        if "full" in indexed and "cnn" in indexed:
            if float(indexed["full"]["accuracy"]) > float(indexed["cnn"]["accuracy"]):
                conclusions.append("Full E31 exceeded the parameter-matched ResNet on accuracy, so an architecture-specific incremental benefit may be discussed alongside the waveform-representation result.")
            else:
                conclusions.append("Full E31 did not exceed the parameter-matched ResNet on accuracy; the supported claim is limited to the value of waveform representation.")
        if "full" in indexed and "class_only" in indexed and abs(float(indexed["full"]["accuracy"]) - float(indexed["class_only"]["accuracy"])) < 0.01:
            conclusions.append("Full and Class-only E31 were within one percentage point, so no auxiliary-loss benefit is claimed.")
        if "full" in indexed and "local_sqi" in indexed and float(indexed["full"]["accuracy"]) - float(indexed["local_sqi"]["accuracy"]) < 0.02:
            conclusions.append("Local SQI was within two percentage points of Full E31; the conclusion is limited to the importance of localisation.")
        if conclusions:
            lines += conclusions + [""]
    if revised_rows:
        table = pd.DataFrame(revised_rows)
        table.insert(0, "evidence_status", legacy_but_revised_status)
        keep = [column for column in ("model", "aggregation", "accuracy", "macro_f1", "balanced_accuracy", "accuracy_seed_mean_sd", "macro_f1_seed_mean_sd", "balanced_accuracy_seed_mean_sd", "good_recall", "medium_recall", "bad_recall", "confusion") if column in table]
        keep.insert(0, "evidence_status")
        lines += [
            "## Historical BUT revised-SMC model line (excluded)", "",
            f"Status: `{legacy_but_revised_status}`. These model outputs are preserved for auditability but do not enter the formal model comparison, regression ledger, or claims.", "",
            _markdown(table[keep], floatfmt=".4f"), "",
        ]
    lines += [
        "## E31 decision head correction", "",
        r"For BUT QDB, the query mean is passed directly to a three-class classifier: $\bar q=J^{-1}\sum_j q_j$, $z=f_{\mathrm{cls}}(\bar q)$, and $P(y=c)=\mathrm{softmax}(z)_c$. The implemented head is not hierarchical.", "",
        "## SMC interpretation", "",
        r"The support-aware selection energy is $E=D_\mu/b_\mu+D_\sigma/b_\sigma+D_Q/b_Q$, with each scale estimated from 500 paired anchor-only native bootstraps. The 35% native-derived ceiling is a pre-frozen anti-collapse constraint, not an estimated optimum.", "",
        "The formal Set-A configuration retains exactly 115/383 native-derived candidates (30.03%). In each cross-audit anchor, all 79 native-poor donors are covered before second copies are admitted under donor cap 2; the full-data selection uses 115 distinct native donors under cap 1. The exact 30% retention is a frozen protocol choice within the broader 35% anti-collapse ceiling, not a fitted optimum.", "",
        "The earlier provisional cross-audit split native records into anchor and audit halves, but then filtered native/PTB candidates from a pool whose localized carriers and support reference had already been constructed from the complete training acceptable set. Filtering by poor-anchor ID could not remove that baked-in audit-acceptable information. The strict repair rebuilds native, noise-style, and PTB candidates inside each anchor and recomputes target and candidate support against that anchor's acceptable records only.", "",
        "Largest-remainder support quotas remain exact. Before selection, every support bin is expanded to at least its quota plus 32 unique eligible donor/patient groups. The 32-group margin is frozen search slack, not an audit-tuned optimum. No winsorization was added to the construction representation.", "",
        "After the inverse temperature reaches beta=1, mutation continues at the terminal target. `objective_stable` means the historical best calibrated energy failed to improve materially (relative tolerance 1e-4) for eight consecutive terminal sweeps while accepted non-self moves still occurred. It is a stopping rule for the frozen search budget, not proof of global optimality or posterior convergence.", "",
    ]
    if not smc_diagnosis.empty:
        diagnosis_display = smc_diagnosis.drop(columns=["implicit_native_ceiling_pct"], errors="ignore")
        lines += [
            "## Set-A selector search-space ledger", "",
            "This table reports the completed exact-30% anchor-only pool capacities, Random/SMC overlap, calibrated construction-objective energy, annealing stages, resampling, and terminal stop reason. Objective energy only verifies what the selector optimized; the raw-waveform C2ST/MMD/SWD audit below uses a separate representation and is not a self-identity check.", "",
            _markdown(diagnosis_display, floatfmt=".2f"), "",
        ]
    if historical_kernel_audit:
        kernel_rows = pd.DataFrame(
            [{"space": space, **row} for space, values in historical_kernel_audit.items() for row in values]
        )
        kernel_rows.to_csv(paths.source_data / "table_R2_smc_kernel_repair_audit.csv", index=False)
        lines += [
            "## Historical pre-anchor-repair selector audit", "",
            "These kernel-only results are preserved as superseded evidence. They used the pre-repair candidate pool and therefore do not enter the formal Set-A comparison or thesis claim.", "",
            _markdown(kernel_rows, floatfmt=".4f"), "",
        ]
    if smc and audit:
        rows = [{"space": space, **row} for space, values in audit.items() for row in values]
        audit_frame = pd.DataFrame(rows).set_index(["space", "construction"])
        comparisons: list[str] = []
        for space in ("raw_waveform", "sqi84"):
            if (space, "random") in audit_frame.index and (space, "smc") in audit_frame.index:
                random_row = audit_frame.loc[(space, "random")]
                smc_row = audit_frame.loc[(space, "smc")]
                comparisons.append(
                    f"{space.replace('_', ' ')}: C2ST {float(smc_row['c2st_auc_mean']):.4f} vs {float(random_row['c2st_auc_mean']):.4f}, "
                    f"delta-MMD {float(smc_row['delta_mmd_mean']):.4f} vs {float(random_row['delta_mmd_mean']):.4f} (SMC vs Random)"
                )
        audit_summary_sentence = "; ".join(comparisons) + "." if comparisons else ""
        lines += [
            "## Set-A strict anchor-only independent audit", "",
            "The formal Random and SMC arms both retain exactly 115/383 native-derived candidates and use identical support and donor constraints. The Fixed synthetic arm is regenerated inside each current anchor split from unique train-acceptable donors using the original baseline recipe: NSTDB electrode-motion and muscle-artifact noise at -6 dB. It does not reuse old paper-split artifacts or validation/test donors. The diagnostic 95%-specificity threshold is calibrated on the independent audit-acceptable subset; the table reports its realised audit specificity together with audit-poor recall.", "",
            "Every distance comparison uses donor-balanced equal-size subsampling. `native_imbalanced` in this audit is an anchor-native-poor versus audit-native-poor reference, not a larger comparison group; its generally lower discrepancy therefore cannot be attributed to unequal sample count.", "",
            "Figure R3 compares the independent raw-waveform and 84-SQI audit spaces; lower C2ST separability and calibrated delta MMD indicate closer agreement with held-out native poor records, subject to the grouped resampling definition.", "",
            audit_summary_sentence, "",
            "![Set-A strict anchor-only independent audit](../figures/fig_R3_seta_independent_audit.png)", "",
            _markdown(pd.DataFrame(rows), floatfmt=".4f"), "",
        ]
    else:
        lines += [
            "## Set-A strict anchor-only independent audit", "",
            "Pending. The report waits for the complete `smc_exact30_anchor_repair` summary and both raw-waveform and 84-SQI audit tables; partial folds or seeds are not summarized.", "",
        ]
    if but_audit["status"] == "complete":
        metrics = pd.DataFrame(but_audit["tables"]["aggregate_metrics"])
        energies = pd.DataFrame(but_audit["tables"]["aggregate_energies"])
        seed_metrics = pd.DataFrame(but_audit["tables"]["seed_metrics"])
        seed_energies = pd.DataFrame(but_audit["tables"]["seed_energies"])
        metrics.to_csv(paths.source_data / "table_R3_but_data_side_three_seed_metrics.csv", index=False)
        energies.to_csv(paths.source_data / "table_R4_but_data_side_three_seed_energies.csv", index=False)
        seed_metrics.to_csv(paths.source_data / "table_R5_but_data_side_seed_metrics.csv", index=False)
        seed_energies.to_csv(paths.source_data / "table_R6_but_data_side_seed_energies.csv", index=False)
        metric_keep = [
            column for column in (
                "class_name", "representation", "construction", "c2st_auc_mean", "c2st_auc_std",
                "rbf_mmd_mean", "rbf_mmd_std", "swd_mean", "swd_std", "within_native_mmd_mean",
                "delta_mmd_mean", "delta_mmd_std",
            ) if column in metrics
        ]
        energy_keep = [column for column in ("class_name", "construction", "mean", "std") if column in energies]
        medium = metrics.loc[metrics["class_name"].eq("medium")].set_index(["representation", "construction"])
        bad = metrics.loc[metrics["class_name"].eq("bad")].set_index(["representation", "construction"])
        medium_raw = (
            f"Medium raw C2ST was {medium.loc[('raw', 'smc_native30'), 'c2st_auc_mean']:.4f} for SMC versus "
            f"{medium.loc[('raw', 'matched_random'), 'c2st_auc_mean']:.4f} for matched Random; "
            f"seven-SQI C2ST was {medium.loc[('sqi7', 'smc_native30'), 'c2st_auc_mean']:.4f} versus "
            f"{medium.loc[('sqi7', 'matched_random'), 'c2st_auc_mean']:.4f}."
        )
        bad_raw = (
            f"Bad raw C2ST was {bad.loc[('raw', 'smc_sqi_gate99'), 'c2st_auc_mean']:.4f} versus "
            f"{bad.loc[('raw', 'matched_random'), 'c2st_auc_mean']:.4f}; however, bad seven-SQI C2ST was "
            f"{bad.loc[('sqi7', 'smc_sqi_gate99'), 'c2st_auc_mean']:.4f} versus "
            f"{bad.loc[('sqi7', 'matched_random'), 'c2st_auc_mean']:.4f}, so the independent evidence is not uniformly favorable."
        )
        energy_seed = seed_energies.copy()
        energy_seed["method"] = energy_seed["construction"].where(
            ~energy_seed["construction"].astype(str).str.startswith("smc_"), "smc"
        )
        energy_wide = energy_seed.pivot(index=["class_name", "seed"], columns="method", values="energy")
        objective_wins = int((energy_wide["smc"] < energy_wide["matched_random"]).sum())
        metric_pairs = metrics.copy()
        metric_pairs["method"] = metric_pairs["construction"].where(
            ~metric_pairs["construction"].astype(str).str.startswith("smc_"), "smc"
        )
        metric_wide = metric_pairs.loc[metric_pairs["method"].isin(["matched_random", "smc"])].pivot(
            index=["class_name", "representation"], columns="method",
            values=["c2st_auc_mean", "rbf_mmd_mean", "swd_mean", "delta_mmd_mean"],
        )
        independent_wins = {
            metric: int((metric_wide[(metric, "smc")] < metric_wide[(metric, "matched_random")]).sum())
            for metric in ("c2st_auc_mean", "rbf_mmd_mean", "swd_mean", "delta_mmd_mean")
        }
        evidence_summary = (
            f"SMC reduced calibrated construction energy in {objective_wins}/6 class-seed runs. Across the four class-by-representation cells it was lower than matched Random in "
            f"{independent_wins['c2st_auc_mean']}/4 C2ST, {independent_wins['rbf_mmd_mean']}/4 MMD, "
            f"{independent_wins['swd_mean']}/4 SWD, and {independent_wins['delta_mmd_mean']}/4 delta-MMD comparisons. "
            "Medium uses exact 30% native retention with no eligibility gate. Bad uses the same exact-30% retention after an anchor-only p01-p99 gate on the seven genuine SQIs; the gate never reads audit data. "
            "The gate is a support guardrail, not a promise that every independent SQI distance will improve."
        )
        lines += [
            "## BUT train-only anchor/audit SMC evidence", "",
            "The formal BUT data-side audit now uses the same design principle as Set-A: native training windows are divided into construction anchor and untouched audit blocks; candidate generation, exact-30% source retention, support rules, the bad-quality SQI gate, and SMC selection access only the anchor. Validation and test are not used to judge augmentation quality. Raw uses single-lead relative log-PSD and dense autocorrelation; SQI7 uses the seven genuine global SQIs. All C2ST, MMD, SWD, and delta-MMD diagnostics are lower-is-better.", "",
            "Each BUT comparison samples 192 windows per domain under the frozen grouped procedure. The native reference is anchor-native versus audit-native at the same sample count, so its lower values are not an artifact of using fewer observations than Random or SMC.", "",
            evidence_summary, "",
            medium_raw, "", bad_raw, "",
            "Figure R4 reports mean +/- SD across all three frozen selector seeds; no seed is selected or omitted.", "",
            "![BUT train anchor/audit three-seed SMC evidence](../figures/fig_R4_but_revised_smc_audit.png)", "",
            _markdown(metrics[metric_keep], floatfmt=".4f"), "",
            "### BUT selector objective", "",
            _markdown(energies[energy_keep], floatfmt=".4f"), "",
        ]
    else:
        missing = ", ".join(but_audit.get("missing_outputs", [])) or "audit completion manifest"
        lines += [
            "## BUT revised-SMC independent audit", "",
            f"Pending. Missing: {missing}. No partial table or inferred value is inserted.", "",
        ]
    if but_split_robustness["status"] == "complete":
        old_distribution = pd.DataFrame(but_split_robustness["tables"]["distribution"])
        old_transfer = pd.DataFrame(but_split_robustness["tables"]["transfer"])
        old_selector = pd.DataFrame(but_split_robustness["tables"]["selector"])
        old_trace = pd.DataFrame(but_split_robustness["tables"]["trace"])
        old_distribution.to_csv(paths.source_data / "table_R7_but_val_test_robustness_seed_rows.csv", index=False)
        old_transfer.to_csv(paths.source_data / "table_R8_but_val_test_transfer_robustness.csv", index=False)
        old_selector.to_csv(paths.source_data / "table_R9_but_val_test_selector_robustness.csv", index=False)
        old_trace.to_csv(paths.source_data / "table_R10_but_val_test_trace_robustness.csv", index=False)
        old_summary = old_distribution.groupby(
            ["class_name", "audit_split", "construction"], as_index=False
        )[["c2st_auc_mean", "rbf_mmd_mean", "swd_mean", "delta_mmd_mean"]].mean()
        lines += [
            "## Appendix: BUT validation/test robustness audit", "",
            "This earlier generated-vs-native validation/test comparison is retained only as a split-sensitivity check. It does not define the formal augmentation-quality claim because downstream validation/test composition differs from the train anchor/audit question. All seed-level distribution, transfer, selector, and trace rows remain in the frozen JSON and source-data files.", "",
            _markdown(old_summary, floatfmt=".4f"), "",
        ]
    if seta and seta.get("model_comparison"):
        table = pd.DataFrame(seta["model_comparison"])
        keep = [column for column in ("construction", "model", "seeds", "accuracy", "balanced_accuracy", "acceptable_recall", "poor_recall", "poor_auc", "poor_auprc", "confusion") if column in table]
        lines += ["## Set-A exploratory model results", "", _markdown(table[keep], floatfmt=".4f"), ""]
    if but and but.get("engineering_attempts"):
        lines += ["## Failure and rescue record", "", _markdown(pd.DataFrame(but["engineering_attempts"])), ""]
    lines += ["## Regression ledger", "", _markdown(ledger, floatfmt=".4f") if not ledger.empty else "Pending.", ""]
    if smc and audit:
        raw = {row["construction"]: row for row in audit.get("raw_waveform", [])}
        if "random" in raw and "smc" in raw and raw["smc"].get("c2st_auc_mean", 1) >= raw["random"].get("c2st_auc_mean", 1):
            lines += ["Revised SMC did not outperform the constraint-matched random draw on raw-waveform C2ST. The defensible contribution is therefore candidate construction plus donor/support constraints, not recovery of a matched distribution.", ""]
    lines += [
        "## Claim guardrails", "",
        "SMC is described as support-aware augmentation, not distribution matching or distribution recovery. Architectural value is claimed only if Full E31 exceeds the parameter-matched ResNet; auxiliary-loss value is not claimed when Full and Class-only overlap; if Local SQI approaches deep models, the conclusion is limited to the importance of localisation.", "",
        "All negative deltas and all validation-only rescue attempts are retained. Set-A remains exploratory, and the post-hoc BUT seed threshold is disclosed rather than presented as an unbiased three-seed estimate.", "",
        "## Limitations and robustness", "",
        "Set-A test records remain exploratory because earlier development exposed that held-out set. The independent selector audit repairs anchor leakage but cannot turn the downstream test into a new external cohort. BUT remains a within-dataset window-level task; its train-only anchor/audit evaluates generated-vs-native agreement, not unseen-subject generalisation.", "",
        "C2ST is a separability diagnostic rather than an accuracy target, and MMD/SWD depend on the frozen representation and grouped equal-size subsampling. BUT raw features are excluded from the selector objective; bad-quality SQI7 is gate-adjacent because the anchor-only p01-p99 eligibility gate uses the same seven SQIs. None of these metrics alone proves that augmentation improves a downstream classifier.", "",
        "## Recommended next steps", "",
        "Update thesis tables only from complete formal entries in the frozen JSON. Keep the old BUT revised-SMC model line excluded, preserve all completed selector seeds, and do not tune construction or stopping rules against audit C2ST.", "",
        "## Further questions", "",
        "The remaining empirical question is whether the frozen exact-30% constructions improve downstream model training and whether any advantage survives external-subject evaluation; neither conclusion is established by the data-side audit alone.", "",
    ]
    report_path = paths.reports / "chapter4_revision_experiment_report.md"
    report_text = "\n".join(lines)
    report_path.write_text(report_text, encoding="utf-8")
    chart_sources = {"fig_R2_but_window_models": paths.source_data / "fig_R2_but_window_models.csv"}
    if smc:
        chart_sources.update(
            {
                "fig_R1_smc_convergence": paths.source_data / "fig_R1_smc_convergence.csv",
                "table_R1_smc_search_space_diagnosis": paths.source_data / "table_R1_smc_search_space_diagnosis.csv",
            }
        )
    if smc and audit:
        chart_sources["fig_R3_seta_independent_audit"] = paths.source_data / "fig_R3_seta_independent_audit.csv"
    if historical_kernel_audit:
        chart_sources["table_R2_historical_smc_kernel_repair_audit"] = paths.source_data / "table_R2_smc_kernel_repair_audit.csv"
    if but_audit["status"] == "complete":
        chart_sources.update(
            {
                "fig_R4_but_revised_smc_audit": paths.source_data / "fig_R4_but_revised_smc_audit.csv",
                "table_R3_but_data_side_three_seed_metrics": paths.source_data / "table_R3_but_data_side_three_seed_metrics.csv",
                "table_R4_but_data_side_three_seed_energies": paths.source_data / "table_R4_but_data_side_three_seed_energies.csv",
                "table_R5_but_data_side_seed_metrics": paths.source_data / "table_R5_but_data_side_seed_metrics.csv",
                "table_R6_but_data_side_seed_energies": paths.source_data / "table_R6_but_data_side_seed_energies.csv",
            }
        )
    if but_split_robustness["status"] == "complete":
        chart_sources.update(
            {
                "table_R7_but_val_test_robustness_seed_rows": paths.source_data / "table_R7_but_val_test_robustness_seed_rows.csv",
                "table_R8_but_val_test_transfer_robustness": paths.source_data / "table_R8_but_val_test_transfer_robustness.csv",
                "table_R9_but_val_test_selector_robustness": paths.source_data / "table_R9_but_val_test_selector_robustness.csv",
                "table_R10_but_val_test_trace_robustness": paths.source_data / "table_R10_but_val_test_trace_robustness.csv",
            }
        )
    existing_chart_sources = {name: str(path) for name, path in chart_sources.items() if path.exists()}
    chart_map_path = paths.reports / "chapter4_revision_chart_map.json"
    write_json(chart_map_path, existing_chart_sources)

    but_acceptance = but_audit.get("acceptance") or {}
    seta_constructions = {
        space: {row.get("construction") for row in rows}
        for space, rows in (audit or {}).items()
    }
    acceptance_checks = {
        "report_has_no_pending": "Pending" not in report_text,
        "seta_status_complete": bool(smc and audit),
        "seta_exact30_acceptance_passed": bool(
            seta_acceptance and seta_acceptance.get("status") == "passed"
        ),
        "seta_four_constructions_in_both_spaces": (
            set(seta_constructions) == {"raw_waveform", "sqi84"}
            and all(
                constructions == {"native_imbalanced", "fixed_synthetic", "random", "smc"}
                for constructions in seta_constructions.values()
            )
        ),
        "seta_selection_hashes_present": bool(
            smc
            and smc.get("input_hashes")
            and smc.get("full_data", {}).get("hashes", {}).get("smc")
        ),
        "but_status_complete": but_audit.get("status") == "complete",
        "but_data_side_acceptance_passed": but_acceptance.get("status") == "passed",
        "but_audit_rows_complete": bool(
            (but_audit.get("summary") or {}).get("seed_rows") == 36
            and (but_audit.get("summary") or {}).get("aggregate_rows") == 12
        ),
        "but_objective_improves_all_six": bool(
            but_acceptance.get("checks", {}).get("smc_energy_below_random_6_of_6")
        ),
        "but_anchor_audit_disjoint": bool(
            but_acceptance.get("checks", {}).get("anchor_audit_source_windows_disjoint")
        ),
        "but_manifest_hash_verified": bool(
            but_acceptance.get("checks", {}).get("split_manifest_hash_matches_summary")
        ),
        "but_bad_gate_anchor_only": bool(
            but_acceptance.get("checks", {}).get("bad_gate_audit_accessed_false")
        ),
        "legacy_but_revised_line_excluded": legacy_but_revised_status == INVALID_DESCENDANT_STATUS,
        "figures_all_formats": all(
            all(path.with_suffix(suffix).exists() for suffix in (".png", ".svg", ".pdf"))
            for path in figures
        ),
        "figure_source_data_complete": bool(existing_chart_sources)
        and len(existing_chart_sources) == len(chart_sources),
    }
    acceptance_path = paths.reports / "chapter4_revision_acceptance.json"
    write_json(
        acceptance_path,
        {
            "status": "passed" if all(acceptance_checks.values()) else "failed",
            "checks": acceptance_checks,
            "hashes": {
                "seta_cross_audit_manifest": (smc or {}).get("input_hashes", {}).get(
                    "cross_audit_manifest"
                ),
                "seta_final_candidate_pool": (smc or {}).get("input_hashes", {}).get(
                    "final_candidate_pool"
                ),
                "but_anchor_audit_manifest": but_acceptance.get("split_manifest_sha256"),
                "but_candidate_source_manifest": but_acceptance.get(
                    "candidate_source_manifest_sha256"
                ),
                "but_candidate_source_signals": but_acceptance.get(
                    "candidate_source_signals_sha256"
                ),
            },
            "artifacts": {
                "report": str(report_path),
                "authoritative_json": str(result_json),
                "seta_acceptance": str(seta_smc_root / "acceptance.json"),
                "but_acceptance": str(
                    paths.out
                    / "revision_v2"
                    / "but"
                    / "data_side_three_seeds"
                    / "acceptance.json"
                ),
                "chart_map": str(chart_map_path),
            },
        },
    )
    return {
        "step": "revision-report", "report": str(report_path), "results": str(result_json),
        "ledger": str(ledger_path), "figures": [str(path) for path in figures],
    }


def _cm(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


def _mean_sd_text(values: dict[str, Any], metric: str) -> str:
    row = values[metric]
    return f"{float(row['mean']):.4f} +/- {float(row['sd']):.4f}"
    return f"{float(row['mean']):.4f} ± {float(row['sd']):.4f}"


def _run_clean_report(paths: Paths) -> dict[str, Any]:
    ensure_dirs(paths)
    models = _read_json(paths.out / "revision_v2/frozen_smc_model_results.json")
    if not models or models.get("status") != "passed":
        raise RuntimeError("frozen revised-SMC model results have not passed acceptance")
    ablation = _read_json(paths.out / "revision_v2/but/frozen_anchor_exact30_models/ablation_summary.json")
    tune_root = paths.out / "revision_v2/but/e31_suite_tune"
    schedule_path = tune_root / "validation_schedule.json"
    schedule_comparison_path = tune_root / "schedule_formal_comparison.json"
    schedule_manifest_path = tune_root / "schedule_formal_checkpoint_manifest.json"
    schedule = _read_json(schedule_path) or {}
    schedule_comparison = _read_json(schedule_comparison_path) or {}
    schedule_manifest = _read_json(schedule_manifest_path) or {}
    schedule_resume_audit = _read_json(tune_root / "resume_crash_audit.json") or {}
    optimizer_sensitivity = (
        _read_json(tune_root / "optimizer_sensitivity.json") or {}
    )
    optimizer_sensitivity_complete = optimizer_sensitivity.get("status") in {
        "passed",
        "gate_failed",
    }
    dropout_sensitivity = (
        _read_json(tune_root / "dropout_sensitivity.json") or {}
    )
    dropout_sensitivity_complete = dropout_sensitivity.get("status") in {
        "passed",
        "gate_failed",
    }
    schedule_started = any(
        path.exists()
        for path in (schedule_path, schedule_comparison_path, schedule_manifest_path)
    )
    schedule_complete = bool(
        schedule.get("status") in {"passed", "gate_failed"}
        and schedule_comparison.get("status") == "passed"
        and schedule_manifest.get("status") == "frozen"
    )
    paired_resnet: dict[str, Any] = {}
    paired_resnet_reference = schedule_manifest.get(
        "diagnostic_reference_artifacts", {}
    ).get("matched_resnet", {})
    if schedule_complete and paired_resnet_reference:
        reference_payload = _read_json(Path(paired_resnet_reference["path"])) or {}
        paired_resnet = reference_payload.get(
            paired_resnet_reference["json_key"], {}
        )
    seta_arch_root = (
        paths.out
        / "revision_v2/seta/frozen_exact30_models/architecture_diagnostic"
    )
    seta_arch_path = seta_arch_root / "summary.json"
    seta_arch = _read_json(seta_arch_path) or {}
    seta_arch_started = seta_arch_root.exists()
    seta_arch_complete = seta_arch.get("status") == "passed"
    seta_stats_root = (
        paths.out / "revision_v2/seta/frozen_exact30_models/remaining_stats"
    )
    seta_stats = _read_json(seta_stats_root / "summary.json") or {}
    seta_stats_complete = seta_stats.get("status") == "passed"
    seta_weighted_root = (
        paths.out
        / "revision_v2/seta/frozen_exact30_models/posthoc_weighted_ensemble"
    )
    seta_weighted_selection = (
        _read_json(seta_weighted_root / "selection_manifest.json") or {}
    )
    seta_weighted_test = (
        _read_json(seta_weighted_root / "test_evaluation.json") or {}
    )
    seta_weighted_complete = bool(
        seta_weighted_selection.get("status") == "validation_selection_frozen"
        and seta_weighted_test.get("status")
        == "evaluated_after_validation_selection_freeze"
    )
    but_paired_root = paths.out / "revision_v2/but/paired_statistics"
    but_paired_stats = (
        _read_json(but_paired_root / "but_paired_statistics.json") or {}
    )
    but_paired_complete = bool(
        but_paired_stats.get("comparisons")
        and but_paired_stats.get("data_quality", {}).get(
            "all_pair_identities_aligned"
        )
        is True
    )
    counterfactual_root = (
        paths.out / "revision_v2/but/corrected_local_noise_counterfactual"
    )
    counterfactual = (
        _read_json(counterfactual_root / "corrected_local_noise_counterfactual.json")
        or {}
    )
    counterfactual_manifest = (
        _read_json(counterfactual_root / "corrected_local_noise_hash_manifest.json")
        or {}
    )
    counterfactual_complete = bool(
        counterfactual.get("status") == "passed"
        and counterfactual_manifest.get("status") == "frozen"
    )
    # Superseded implementation-bug audit: retained on disk, never activated.
    tuning_root = paths.out / "revision_v2/but/frozen_anchor_exact30_models/conformer_tuning_v1"
    tuning_started = tuning_complete = False
    auxiliary_half_started = auxiliary_half_complete = False
    plain_cnn_started = plain_cnn_complete = False
    tuning_sweep = tuning_comparison = tuning_manifest = {}
    auxiliary_half_validation = auxiliary_half_manifest = auxiliary_half_comparison = {}
    plain_cnn_comparison = {}
    seta_audit = _audit_results(paths) or {}
    but_audit = _but_data_side_audit(paths)

    seta = models["seta"]
    e31 = seta["e31"]
    seta_model_rows: list[tuple[str, dict[str, Any], str]] = [
        ("Full E31", e31["probability_ensemble"], "3-seed probability ensemble")
    ]
    if seta_arch_complete:
        architecture_ensembles = {
            str(row["model"]): row for row in seta_arch["probability_ensembles"]
        }
        seta_model_rows.extend(
            [
                (
                    "Plain CNN",
                    architecture_ensembles["plain_cnn"],
                    "3-seed probability ensemble",
                ),
                (
                    "Matched 1D ResNet",
                    architecture_ensembles["resnet"],
                    "3-seed probability ensemble",
                ),
            ]
        )
    seta_model_rows.extend(
        [
            ("Selected-five RBF-SVM", seta["baselines"]["rbf_svm"], "deterministic"),
            ("84-SQI LM-MLP", seta["baselines"]["lm_mlp"], "deterministic"),
        ]
    )
    seta_rows = []
    for label, row, scope in seta_model_rows:
        seta_rows.append(
            {
                "model": label,
                "result_scope": scope,
                "accuracy": row["accuracy"],
                "ROC-AUC": row["poor_auc"],
                "PR-AUC": row["poor_auprc"],
                "balanced_accuracy": row["balanced_accuracy"],
                "acceptable_recall": row["acceptable_recall"],
                "native_poor_recall": row["poor_recall"],
                "exact_counts": _cm(row["confusion"]),
            }
        )
    seta_table = pd.DataFrame(seta_rows)
    seta_table.to_csv(paths.source_data / "table_M1_seta_models.csv", index=False)
    seta_seed_rows = [
        {
            "seed": int(row["seed"]),
            "accuracy": row["accuracy"],
            "ROC-AUC": row["poor_auc"],
            "PR-AUC": row["poor_auprc"],
            "balanced_accuracy": row["balanced_accuracy"],
            "acceptable_recall": row["acceptable_recall"],
            "native_poor_recall": row["poor_recall"],
            "exact_counts": _cm(row["confusion"]),
        }
        for row in e31["runs"]
    ]
    pd.DataFrame(seta_seed_rows).to_csv(paths.source_data / "table_M2_seta_e31_seeds.csv", index=False)
    secondary_rows = [
        {
            "model": label,
            "validation_threshold": row["sp95_threshold"],
            "test_native_poor_recall": row["poor_recall_at_sp95"],
        }
        for label, row in (
            ("Full E31 ensemble", e31["probability_ensemble"]),
            ("Selected-five RBF-SVM", seta["baselines"]["rbf_svm"]),
            ("84-SQI LM-MLP", seta["baselines"]["lm_mlp"]),
        )
    ]
    secondary_table = pd.DataFrame(secondary_rows)
    secondary_table.to_csv(paths.source_data / "table_M3_seta_secondary_operating_point.csv", index=False)

    seta_paired_table = pd.DataFrame(seta_stats.get("three_model_paired", []))
    seta_construction_table = pd.DataFrame(
        [
            {
                "construction": row["construction"],
                "accuracy": row["accuracy"],
                "ROC-AUC": row["poor_auc"],
                "PR-AUC": row["poor_auprc"],
                "balanced_accuracy": row["balanced_accuracy"],
                "acceptable_recall": row["acceptable_recall"],
                "native_poor_recall": row["poor_recall"],
                "primary_validation_threshold": row["threshold"],
                "sp95_validation_threshold": row["sp95_threshold"],
                "poor_recall_at_sp95": row["poor_recall_at_sp95"],
                "exact_counts": _cm(row["confusion"]),
            }
            for row in seta_stats.get("construction_metrics", [])
        ]
    )
    if seta_stats_complete:
        seta_paired_table.to_csv(
            paths.source_data / "table_M19_seta_paired_statistics.csv",
            index=False,
        )
        seta_construction_table.to_csv(
            paths.source_data / "table_M20_seta_four_construction_svm.csv",
            index=False,
        )

    but_paired_rows = []
    for comparison in but_paired_stats.get("comparisons", []):
        row = {
            "comparison": comparison["comparison"],
            "comparison_status": comparison["comparison_status"],
            "n_windows": comparison["n_windows"],
            "n_subject_clusters": comparison["n_subject_clusters"],
            "mcnemar_exact_p": comparison["mcnemar_exact_p"],
            "bootstrap_repeats": comparison["bootstrap"]["repeats"],
            **comparison["disagreements"],
        }
        for metric in (
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
            "good_recall",
            "medium_recall",
            "bad_recall",
        ):
            values = comparison["metrics"][metric]
            row[f"{metric}_delta"] = values["delta_a_minus_b"]
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = values[
                "paired_subject_cluster_bootstrap_ci95"
            ]
        but_paired_rows.append(row)
    but_paired_table = pd.DataFrame(but_paired_rows)
    if but_paired_complete:
        but_paired_table.to_csv(
            paths.source_data / "table_M21_but_paired_statistics.csv",
            index=False,
        )

    optimizer_sensitivity_table = pd.DataFrame()
    if optimizer_sensitivity_complete:
        optimizer_sensitivity_table = pd.DataFrame(
            [
                {
                    "candidate": optimizer_sensitivity["candidate"]["name"],
                    "optimizer_policy": optimizer_sensitivity["candidate"].get(
                        "optimizer_policy", ""
                    ),
                    "baseline_validation_balanced_accuracy": optimizer_sensitivity[
                        "baseline"
                    ]["best_validation_balanced_accuracy"],
                    "candidate_validation_balanced_accuracy": optimizer_sensitivity[
                        "candidate"
                    ]["best_validation_balanced_accuracy"],
                    "validation_delta": optimizer_sensitivity["validation_delta"],
                    "minimum_required_validation_delta": optimizer_sensitivity[
                        "minimum_required_validation_delta"
                    ],
                    "passes_validation_gate": optimizer_sensitivity[
                        "passes_validation_gate"
                    ],
                    "selection_data": optimizer_sensitivity["selection_data"],
                    "test_evaluated": optimizer_sensitivity["test_evaluated"],
                    "action": "retain frozen warmup-cosine Full E31",
                }
            ]
        )
        optimizer_sensitivity_table.to_csv(
            paths.source_data / "table_M22_but_optimizer_sensitivity.csv",
            index=False,
        )

    dropout_sensitivity_table = pd.DataFrame()
    if dropout_sensitivity_complete:
        dropout_sensitivity_table = pd.DataFrame(
            [
                {
                    "candidate": dropout_sensitivity["candidate"]["name"],
                    "baseline_actual_dropout": dropout_sensitivity["baseline"][
                        "actual_dropout"
                    ],
                    "candidate_actual_dropout": dropout_sensitivity["candidate"][
                        "actual_dropout"
                    ],
                    "baseline_validation_balanced_accuracy": dropout_sensitivity[
                        "baseline"
                    ]["best_validation_balanced_accuracy"],
                    "candidate_validation_balanced_accuracy": dropout_sensitivity[
                        "candidate"
                    ]["best_validation_balanced_accuracy"],
                    "validation_delta": dropout_sensitivity["validation_delta"],
                    "minimum_required_validation_delta": dropout_sensitivity[
                        "minimum_required_validation_delta"
                    ],
                    "passes_validation_gate": dropout_sensitivity[
                        "passes_validation_gate"
                    ],
                    "selection_data": dropout_sensitivity["selection_data"],
                    "test_evaluated": dropout_sensitivity["test_evaluated"],
                    "action": "retain frozen actual-dropout-0.08 Full E31",
                }
            ]
        )
        dropout_sensitivity_table.to_csv(
            paths.source_data / "table_M24_but_dropout_sensitivity.csv",
            index=False,
        )

    counterfactual_summary = pd.DataFrame()
    counterfactual_display = pd.DataFrame()
    if counterfactual_complete:
        counterfactual_summary = pd.read_csv(
            counterfactual["outputs"]["source_data_summary"]
        )
        counterfactual_display = counterfactual_summary.loc[
            np.isclose(counterfactual_summary["severity"], 1.6),
            [
                "perturbation",
                "severity",
                "accepted_n",
                "accepted_subjects",
                "median_7sqi_distance",
                "mean_delta_e31_gm_margin",
                "sem_delta_e31_gm_margin",
            ],
        ].reset_index(drop=True)

    seta_weighted_table = pd.DataFrame()
    if seta_weighted_complete:
        validation_equal = seta_weighted_selection["equal_weight"]
        validation_weighted = seta_weighted_selection["selected_grid_weight"]
        test_equal = seta_weighted_test["equal_weight"]
        test_weighted = seta_weighted_test["selected_grid_weight"]
        seta_weighted_table = pd.DataFrame(
            [
                {
                    "candidate_count": seta_weighted_selection["search"][
                        "candidate_count"
                    ],
                    "selected_weights": _cm(validation_weighted["weights"]),
                    "validation_equal_balanced_accuracy": validation_equal[
                        "balanced_accuracy"
                    ],
                    "validation_weighted_balanced_accuracy": validation_weighted[
                        "balanced_accuracy"
                    ],
                    "validation_equal_acceptable_recall": validation_equal[
                        "acceptable_recall"
                    ],
                    "validation_weighted_acceptable_recall": validation_weighted[
                        "acceptable_recall"
                    ],
                    "validation_equal_poor_recall": validation_equal["poor_recall"],
                    "validation_weighted_poor_recall": validation_weighted[
                        "poor_recall"
                    ],
                    "gate_passed": seta_weighted_selection["gate_passed"],
                    "test_equal_accuracy": test_equal["accuracy"],
                    "test_weighted_accuracy": test_weighted["accuracy"],
                    "test_equal_balanced_accuracy": test_equal["balanced_accuracy"],
                    "test_weighted_balanced_accuracy": test_weighted[
                        "balanced_accuracy"
                    ],
                    "test_equal_poor_recall": test_equal["poor_recall"],
                    "test_weighted_poor_recall": test_weighted["poor_recall"],
                    "test_equal_ROC-AUC": test_equal["poor_auc"],
                    "test_weighted_ROC-AUC": test_weighted["poor_auc"],
                    "test_equal_PR-AUC": test_equal["poor_auprc"],
                    "test_weighted_PR-AUC": test_weighted["poor_auprc"],
                    "test_equal_exact_counts": _cm(test_equal["confusion"]),
                    "test_weighted_exact_counts": _cm(test_weighted["confusion"]),
                    "eligible_to_replace_equal_weight": seta_weighted_test[
                        "eligible_to_replace_equal_weight"
                    ],
                }
            ]
        )
        seta_weighted_table.to_csv(
            paths.source_data / "table_M23_seta_weighted_ensemble_gate.csv",
            index=False,
        )

    but = models["but"]
    but_mean_rows: list[dict[str, Any]] = []
    but_exact_rows: list[dict[str, Any]] = []
    contrast_table = pd.DataFrame()
    rescue_table = pd.DataFrame()
    but_interpretation = "Ablation interpretation is pending."
    baseline_map = (
        ("Global 7-SQI RBF-SVM", but["baselines"]["global_7sqi_rbf_svm"]["full_native_test"]),
        ("Global 7-SQI LM-MLP", but["baselines"]["global_7sqi_lm_mlp"]["full_native_test"]),
    )
    for label, row in baseline_map:
        but_mean_rows.append(
            {
                "model": label,
                "result_scope": "deterministic",
                **{key: f"{float(row[key]):.4f}" for key in ("accuracy", "macro_f1", "balanced_accuracy", "good_recall", "medium_recall", "bad_recall")},
            }
        )
        but_exact_rows.append(
            {
                "model": label,
                "result_scope": "deterministic",
                **{key: row[key] for key in ("accuracy", "macro_f1", "balanced_accuracy", "good_recall", "medium_recall", "bad_recall")},
                "confusion_matrix": _cm(row["confusion"]),
            }
        )
    if ablation and ablation.get("status") == "passed":
        local = ablation["local_sqi"]["full_native_test"]
        but_mean_rows.append(
            {
                "model": "Local-window SQI",
                "result_scope": "deterministic",
                **{key: f"{float(local[key]):.4f}" for key in ("accuracy", "macro_f1", "balanced_accuracy", "good_recall", "medium_recall", "bad_recall")},
            }
        )
        but_exact_rows.append(
            {
                "model": "Local-window SQI",
                "result_scope": "deterministic",
                **{key: local[key] for key in ("accuracy", "macro_f1", "balanced_accuracy", "good_recall", "medium_recall", "bad_recall")},
                "confusion_matrix": _cm(local["confusion"]),
            }
        )
        if not schedule_complete or not paired_resnet:
            raise RuntimeError(
                "corrected Full E31 and paired ResNet are required for the BUT main table"
            )
        for label, value in (
            ("Matched 1D ResNet (paired seeds)", paired_resnet),
            ("Corrected Full E31", schedule_comparison["full_e31"]),
        ):
            but_mean_rows.append(
                {
                    "model": label,
                    "result_scope": "3-seed mean +/- SD",
                    **{
                        metric: _mean_sd_text(value["mean_sd"], metric)
                        for metric in (
                            "accuracy",
                            "macro_f1",
                            "balanced_accuracy",
                            "good_recall",
                            "medium_recall",
                            "bad_recall",
                        )
                    },
                }
            )
            exact = value["ensemble"]["full_native_test"]
            but_exact_rows.append(
                {
                    "model": label,
                    "result_scope": "3-seed probability ensemble",
                    **{
                        metric: exact[metric]
                        for metric in (
                            "accuracy",
                            "macro_f1",
                            "balanced_accuracy",
                            "good_recall",
                            "medium_recall",
                            "bad_recall",
                        )
                    },
                    "confusion_matrix": _cm(exact["confusion"]),
                }
            )
        labels = {
            "class_only": "Descriptive ablation: Conformer class-only",
            "raw_only": "Descriptive ablation: Raw-only Conformer",
        }
        for key in ("class_only", "raw_only"):
            value = ablation["deep_models"][key]
            but_mean_rows.append(
                {
                    "model": labels[key],
                    "result_scope": "3-seed mean ± SD",
                    **{metric: _mean_sd_text(value["mean_sd"], metric) for metric in ("accuracy", "macro_f1", "balanced_accuracy", "good_recall", "medium_recall", "bad_recall")},
                }
            )
            exact = value["ensemble"]["full_native_test"]
            but_exact_rows.append(
                {
                    "model": labels[key],
                    "result_scope": "3-seed probability ensemble",
                    **{metric: exact[metric] for metric in ("accuracy", "macro_f1", "balanced_accuracy", "good_recall", "medium_recall", "bad_recall")},
                    "confusion_matrix": _cm(exact["confusion"]),
                }
            )
        contrast_rows = []
        for label, left, right in (
            ("Conformer class-only − matched ResNet", "class_only", "cnn"),
            ("Full E31 − Conformer class-only", "full", "class_only"),
            ("Conformer class-only − raw-only", "class_only", "raw_only"),
        ):
            if "full" in {left, right}:
                continue
            if {left, right} != {"class_only", "raw_only"}:
                continue
            left_runs = {int(row["seed"]): row["full_native_test"]["accuracy"] for row in ablation["deep_models"][left]["runs"]}
            right_runs = {int(row["seed"]): row["full_native_test"]["accuracy"] for row in ablation["deep_models"][right]["runs"]}
            if set(left_runs) != set(right_runs):
                raise RuntimeError(f"paired ablation seed mismatch: {label}")
            delta = np.asarray([left_runs[seed] - right_runs[seed] for seed in sorted(left_runs)], dtype=float)
            contrast_rows.append(
                {
                    "contrast": f"{left} - {right}",
                    "paired_accuracy_delta_mean_pp": 100.0 * float(delta.mean()),
                    "paired_accuracy_delta_sd_pp": 100.0 * float(delta.std(ddof=1)),
                    "direction": "left higher" if delta.mean() > 0 else "right higher or equal",
                }
            )
        contrast_table = pd.DataFrame(contrast_rows)
        contrast_table.to_csv(paths.source_data / "table_M6_but_paired_ablation_contrasts.csv", index=False)
        rescue_rows = [
            {"model": kind, "seed": int(run["seed"]), "validation_only_rescue": reason}
            for kind, values in ablation["deep_models"].items()
            if kind != "full"
            for run in values["runs"]
            for reason in run.get("validation_only_rescues", [])
        ]
        rescue_table = pd.DataFrame(rescue_rows)
        rescue_table.to_csv(paths.source_data / "table_M7_but_validation_only_rescues.csv", index=False)
        but_interpretation = (
            "Corrected Full E31 and the paired-seed ResNet use seeds 20260882--20260884. "
            "Class-only and raw-only rows are retained as descriptive ablations because "
            "their optimization contracts differ; they do not establish a pure architecture effect."
        )
    but_mean_table = pd.DataFrame(but_mean_rows)
    but_exact_table = pd.DataFrame(but_exact_rows)
    but_mean_table["result_scope"] = but_mean_table["result_scope"].map(
        lambda value: "3-seed mean +/- SD"
        if str(value).startswith("3-seed mean")
        else value
    )
    but_mean_table.to_csv(paths.source_data / "table_M4_but_seed_mean_sd.csv", index=False)
    but_exact_table.to_csv(paths.source_data / "table_M5_but_ensemble_confusions.csv", index=False)
    descriptive_mask = but_mean_table["model"].astype(str).str.startswith(
        "Descriptive ablation:"
    )
    but_main_mean_table = but_mean_table.loc[~descriptive_mask].reset_index(drop=True)
    but_descriptive_mean_table = but_mean_table.loc[descriptive_mask].reset_index(
        drop=True
    )
    descriptive_exact_mask = but_exact_table["model"].astype(str).str.startswith(
        "Descriptive ablation:"
    )
    but_main_exact_table = but_exact_table.loc[~descriptive_exact_mask].reset_index(
        drop=True
    )
    but_descriptive_exact_table = but_exact_table.loc[
        descriptive_exact_mask
    ].reset_index(drop=True)

    tuning_sweep_table = pd.DataFrame()
    tuning_seed_table = pd.DataFrame()
    tuning_ensemble_table = pd.DataFrame()
    tuning_mean_table = pd.DataFrame()
    tuning_rescue_table = pd.DataFrame()
    tuning_expected_seeds = {20260882, 20260883, 20260884}
    tuning_conformer_seeds: set[int] = set()
    tuning_resnet_seeds: set[int] = set()
    tuning_selection_test_blind = False
    tuning_manifest_valid = False
    if tuning_complete:
        selected_name = str(tuning_sweep["selected"]["name"])
        selected_lr = float(tuning_sweep["selected"]["learning_rate"])
        tuning_sweep_rows = [
            {
                "candidate": row["name"],
                "learning_rate": float(row["learning_rate"]),
                "weight_decay": float(row["weight_decay"]),
                "tuning_seed": int(row["seed"]),
                "best_validation_balanced_accuracy": float(row["best_validation_balanced_accuracy"]),
                "best_epoch": int(row["best_epoch"]),
                "selected": str(row["name"]) == selected_name,
                "test_accessed_during_selection": bool(row.get("test_accessed", True)),
                "checkpoint_sha256": row["checkpoint_sha256"],
                "train_log_sha256": row["train_log_sha256"],
            }
            for row in tuning_sweep["candidates"]
        ]
        tuning_sweep_table = pd.DataFrame(tuning_sweep_rows)
        tuning_selection_test_blind = bool(
            tuning_sweep.get("test_accessed_during_selection") is False
            and not tuning_sweep_table["test_accessed_during_selection"].any()
        )

        model_values = (
            ("Tuned Full E31 Conformer", tuning_comparison["conformer"], selected_lr),
            ("Matched 1D ResNet (fixed)", tuning_comparison["resnet_fixed_baseline"], 1.5e-4),
        )
        seed_rows: list[dict[str, Any]] = []
        ensemble_rows: list[dict[str, Any]] = []
        tuning_rescue_rows: list[dict[str, Any]] = []
        metric_names = ("accuracy", "macro_f1", "balanced_accuracy", "good_recall", "medium_recall", "bad_recall")
        for label, values, learning_rate in model_values:
            for run in values["runs"]:
                metrics = run["full_native_test"]
                seed_rows.append(
                    {
                        "model": label,
                        "seed": int(run["seed"]),
                        "learning_rate": learning_rate,
                        **{metric: float(metrics[metric]) for metric in metric_names},
                        "confusion_matrix": _cm(metrics["confusion"]),
                        "checkpoint_sha256": run["checkpoint_sha256"],
                        "prediction_sha256": run["prediction_sha256"],
                        "best_epoch": int(run["best_epoch"]),
                    }
                )
                for reason in run.get("validation_only_rescues", []):
                    tuning_rescue_rows.append(
                        {
                            "model": label,
                            "seed": int(run["seed"]),
                            "validation_only_rescue": str(reason),
                            "best_epoch": int(run["best_epoch"]),
                            "optimizer_steps": int(run["optimizer_steps"]),
                        }
                    )
            ensemble = values["ensemble"]["full_native_test"]
            ensemble_rows.append(
                {
                    "model": label,
                    "result_scope": "3-seed probability ensemble",
                    "learning_rate": learning_rate,
                    **{metric: float(ensemble[metric]) for metric in metric_names},
                    "confusion_matrix": _cm(ensemble["confusion"]),
                }
            )
        tuning_seed_table = pd.DataFrame(seed_rows).sort_values(["model", "seed"]).reset_index(drop=True)
        tuning_ensemble_table = pd.DataFrame(ensemble_rows)
        tuning_rescue_table = pd.DataFrame(tuning_rescue_rows)
        tuning_conformer_seeds = set(
            tuning_seed_table.loc[tuning_seed_table["model"].eq("Tuned Full E31 Conformer"), "seed"].astype(int)
        )
        tuning_resnet_seeds = set(
            tuning_seed_table.loc[tuning_seed_table["model"].eq("Matched 1D ResNet (fixed)"), "seed"].astype(int)
        )
        manifest_seeds = {int(seed) for seed in tuning_manifest.get("formal_seeds", [])}
        manifest_checkpoint_seeds = {
            int(row["seed"]) for row in tuning_manifest.get("checkpoints", [])
        }
        tuning_manifest_valid = bool(
            manifest_seeds == tuning_expected_seeds
            and manifest_checkpoint_seeds == tuning_expected_seeds
            and tuning_manifest.get("test_labels_not_used_for_tuning_or_checkpoint_selection") is True
        )
        mean_rows = []
        for label, group in tuning_seed_table.groupby("model", sort=False):
            row: dict[str, Any] = {
                "model": label,
                "learning_rate": float(group["learning_rate"].iloc[0]),
            }
            for metric in metric_names:
                values = group[metric].to_numpy(float)
                row[metric] = f"{values.mean():.4f} ± {values.std(ddof=1):.4f}"
            mean_rows.append(row)
        tuning_mean_table = pd.DataFrame(mean_rows)
        tuning_sweep_table.to_csv(
            paths.source_data / "table_M8_but_conformer_validation_sweep.csv", index=False
        )
        tuning_seed_table.to_csv(
            paths.source_data / "table_M9_but_conformer_tuning_seed_metrics.csv", index=False
        )
        tuning_ensemble_table.to_csv(
            paths.source_data / "table_M10_but_conformer_tuning_ensembles.csv", index=False
        )
        tuning_rescue_table.to_csv(
            paths.source_data / "table_M13_but_conformer_tuning_rescues.csv", index=False
        )

    auxiliary_half_gate_table = pd.DataFrame()
    auxiliary_half_result_table = pd.DataFrame()
    auxiliary_half_mean_table = pd.DataFrame()
    auxiliary_half_seeds: set[int] = set()
    auxiliary_half_resnet_seeds: set[int] = set()
    auxiliary_half_selection_valid = False
    auxiliary_half_manifest_valid = False
    if auxiliary_half_complete:
        candidate = auxiliary_half_validation["candidate"]
        weights = auxiliary_half_validation["auxiliary_weights"]
        auxiliary_half_gate_table = pd.DataFrame(
            [
                {
                    "scope": auxiliary_half_validation["scope"],
                    "selection_data": auxiliary_half_validation["selection_data"],
                    "test_evaluated": bool(auxiliary_half_validation["test_evaluated"]),
                    "seed": int(candidate["seed"]),
                    "learning_rate": float(candidate["learning_rate"]),
                    "weight_decay": float(candidate["weight_decay"]),
                    "factor_weight": float(weights["factor_weight"]),
                    "local_weight": float(weights["local_weight"]),
                    "artifact_weight": float(weights["artifact_weight"]),
                    "subtype_weight": float(weights["subtype_weight"]),
                    "frozen_lr_baseline_validation_balanced_accuracy": float(
                        auxiliary_half_validation["frozen_lr_baseline_validation_balanced_accuracy"]
                    ),
                    "auxiliary_half_validation_balanced_accuracy": float(
                        candidate["best_validation_balanced_accuracy"]
                    ),
                    "validation_delta": float(auxiliary_half_validation["validation_delta"]),
                    "passes_validation_gate": bool(auxiliary_half_validation["passes_validation_gate"]),
                    "best_epoch": int(candidate["best_epoch"]),
                    "checkpoint_sha256": candidate["checkpoint_sha256"],
                    "train_log_sha256": candidate["train_log_sha256"],
                }
            ]
        )
        auxiliary_half_selection_valid = bool(
            auxiliary_half_validation.get("selection_data") == "validation only"
            and auxiliary_half_validation.get("test_evaluated") is False
            and candidate.get("test_accessed") is False
        )
        auxiliary_half = auxiliary_half_comparison["auxiliary_half_conformer"]
        auxiliary_rows: list[dict[str, Any]] = []
        for run in auxiliary_half["runs"]:
            metrics = run["full_native_test"]
            auxiliary_rows.append(
                {
                    "model": "Full E31 auxiliary-half",
                    "result_scope": "seed",
                    "seed": int(run["seed"]),
                    "learning_rate": float(candidate["learning_rate"]),
                    **{metric: float(metrics[metric]) for metric in metric_names},
                    "confusion_matrix": _cm(metrics["confusion"]),
                    "checkpoint_sha256": run["checkpoint_sha256"],
                    "prediction_sha256": run["prediction_sha256"],
                    "best_epoch": int(run["best_epoch"]),
                }
            )
        ensemble = auxiliary_half["ensemble"]["full_native_test"]
        auxiliary_rows.append(
            {
                "model": "Full E31 auxiliary-half",
                "result_scope": "3-seed probability ensemble",
                "seed": "",
                "learning_rate": float(candidate["learning_rate"]),
                **{metric: float(ensemble[metric]) for metric in metric_names},
                "confusion_matrix": _cm(ensemble["confusion"]),
                "checkpoint_sha256": "",
                "prediction_sha256": "",
                "best_epoch": "",
            }
        )
        auxiliary_half_result_table = pd.DataFrame(auxiliary_rows)
        auxiliary_half_seeds = {
            int(run["seed"]) for run in auxiliary_half["runs"]
        }
        auxiliary_half_resnet_seeds = {
            int(run["seed"])
            for run in auxiliary_half_comparison["resnet_fixed_baseline"]["runs"]
        }
        auxiliary_manifest_seeds = {
            int(seed) for seed in auxiliary_half_manifest.get("formal_seeds", [])
        }
        auxiliary_checkpoint_seeds = {
            int(row["seed"])
            for row in auxiliary_half_manifest.get("checkpoints", [])
        }
        auxiliary_half_manifest_valid = bool(
            auxiliary_manifest_seeds == tuning_expected_seeds
            and auxiliary_checkpoint_seeds == tuning_expected_seeds
            and auxiliary_half_manifest.get(
                "test_labels_not_used_for_tuning_or_checkpoint_selection"
            )
            is True
        )
        auxiliary_mean_row: dict[str, Any] = {
            "model": "Full E31 auxiliary-half",
            "learning_rate": float(candidate["learning_rate"]),
        }
        for metric in metric_names:
            values = np.asarray(
                [run["full_native_test"][metric] for run in auxiliary_half["runs"]],
                dtype=float,
            )
            auxiliary_mean_row[metric] = f"{values.mean():.4f} ± {values.std(ddof=1):.4f}"
        auxiliary_half_mean_table = pd.DataFrame([auxiliary_mean_row])
        auxiliary_half_gate_table.to_csv(
            paths.source_data / "table_M11_but_auxiliary_half_validation_gate.csv",
            index=False,
        )
        auxiliary_half_result_table.to_csv(
            paths.source_data / "table_M12_but_auxiliary_half_seed_ensemble.csv",
            index=False,
        )

    plain_cnn_table = pd.DataFrame()
    plain_cnn_seeds: set[int] = set()
    plain_cnn_resnet_seeds: set[int] = set()
    plain_cnn_parameter_counts: set[int] = set()
    plain_cnn_reference_counts: set[int] = set()
    plain_cnn_hashes_present = False
    if plain_cnn_complete:
        plain = plain_cnn_comparison["plain_cnn"]
        plain_rows: list[dict[str, Any]] = []
        for run in plain["runs"]:
            checkpoint_meta = torch.load(
                Path(run["checkpoint_path"]), map_location="cpu", weights_only=False
            )["meta"]
            parameter_count = int(checkpoint_meta["params"])
            reference_count = int(checkpoint_meta["reference_params"])
            plain_cnn_parameter_counts.add(parameter_count)
            plain_cnn_reference_counts.add(reference_count)
            metrics = run["full_native_test"]
            plain_rows.append(
                {
                    "model": "Plain CNN (no residual skips)",
                    "result_scope": "seed",
                    "seed": int(run["seed"]),
                    "parameter_count": parameter_count,
                    "reference_conformer_parameter_count": reference_count,
                    **{metric: float(metrics[metric]) for metric in metric_names},
                    "confusion_matrix": _cm(metrics["confusion"]),
                    "checkpoint_sha256": run["checkpoint_sha256"],
                    "prediction_sha256": run["prediction_sha256"],
                    "best_epoch": int(run["best_epoch"]),
                }
            )
        ensemble = plain["ensemble"]["full_native_test"]
        plain_rows.append(
            {
                "model": "Plain CNN (no residual skips)",
                "result_scope": "3-seed probability ensemble",
                "seed": "",
                "parameter_count": next(iter(plain_cnn_parameter_counts)),
                "reference_conformer_parameter_count": next(
                    iter(plain_cnn_reference_counts)
                ),
                **{metric: float(ensemble[metric]) for metric in metric_names},
                "confusion_matrix": _cm(ensemble["confusion"]),
                "checkpoint_sha256": "",
                "prediction_sha256": "",
                "best_epoch": "",
            }
        )
        plain_cnn_table = pd.DataFrame(plain_rows)
        plain_cnn_seeds = {int(run["seed"]) for run in plain["runs"]}
        plain_cnn_resnet_seeds = {
            int(run["seed"])
            for run in plain_cnn_comparison["resnet_fixed_baseline"]["runs"]
        }
        plain_cnn_hashes_present = all(
            bool(run.get("checkpoint_sha256"))
            and bool(run.get("prediction_sha256"))
            for run in plain["runs"]
        )
        plain_cnn_table.to_csv(
            paths.source_data / "table_M14_but_plain_cnn_diagnostic.csv",
            index=False,
        )

    metric_names = (
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
        "good_recall",
        "medium_recall",
        "bad_recall",
    )
    schedule_validation_table = pd.DataFrame()
    schedule_formal_table = pd.DataFrame()
    schedule_expected_seeds = {20260882, 20260883, 20260884}
    schedule_seed_contract = schedule_hash_contract = schedule_test_blind_contract = False

    def hash_matches(path_value: Any, expected: Any) -> bool:
        import hashlib

        path = Path(str(path_value))
        if not path.exists() or not expected:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == str(expected)

    if schedule_complete:
        selected_name = str(schedule_manifest["selected_candidate"]["name"])
        schedule_rows = []
        for role, row in [("baseline", schedule["baseline"])] + [
            ("candidate", row) for row in schedule["candidates"]
        ]:
            schedule_rows.append(
                {
                    "role": role,
                    "candidate": row["name"],
                    "learning_rate": float(row["learning_rate"]),
                    "epochs": int(row["epochs"]),
                    "lr_scheduler": json.dumps(row.get("lr_scheduler"), sort_keys=True),
                    "seed": int(row["seed"]),
                    "best_validation_balanced_accuracy": float(
                        row["best_validation_balanced_accuracy"]
                    ),
                    "best_epoch": int(row["best_epoch"]),
                    "selected_for_formal": row["name"] == selected_name,
                    "test_accessed": bool(row["test_accessed"]),
                    "checkpoint_sha256": row["checkpoint_sha256"],
                    "train_log_sha256": row["train_log_sha256"],
                }
            )
        schedule_validation_table = pd.DataFrame(schedule_rows)
        schedule_validation_table.to_csv(
            paths.source_data / "table_M15_but_e31_schedule_validation.csv",
            index=False,
        )
        formal = schedule_comparison["full_e31"]
        formal_rows = []
        for run in formal["runs"]:
            values = run["full_native_test"]
            formal_rows.append(
                {
                    "result_scope": "seed",
                    "seed": int(run["seed"]),
                    **{metric: float(values[metric]) for metric in metric_names},
                    "confusion_matrix": _cm(values["confusion"]),
                    "best_epoch": int(run["best_epoch"]),
                    "optimizer_steps": int(run["optimizer_steps"]),
                    "checkpoint_sha256": run["checkpoint_sha256"],
                    "prediction_sha256": run["prediction_sha256"],
                }
            )
        ensemble = formal["ensemble"]["full_native_test"]
        formal_rows.append(
            {
                "result_scope": "3-seed probability ensemble",
                "seed": "",
                **{metric: float(ensemble[metric]) for metric in metric_names},
                "confusion_matrix": _cm(ensemble["confusion"]),
                "best_epoch": "",
                "optimizer_steps": "",
                "checkpoint_sha256": "",
                "prediction_sha256": "",
            }
        )
        schedule_formal_table = pd.DataFrame(formal_rows)
        schedule_formal_table.to_csv(
            paths.source_data / "table_M16_but_e31_schedule_formal.csv",
            index=False,
        )

        manifest_seeds = {int(seed) for seed in schedule_manifest["formal_seeds"]}
        checkpoint_seeds = {
            int(row["seed"]) for row in schedule_manifest["checkpoints"]
        }
        result_seeds = {int(row["seed"]) for row in formal["runs"]}
        schedule_seed_contract = bool(
            manifest_seeds
            == checkpoint_seeds
            == result_seeds
            == schedule_expected_seeds
            and schedule_comparison.get("all_completed_seeds_retained") is True
        )
        schedule_test_blind_contract = bool(
            schedule.get("test_accessed_during_selection") is False
            and schedule.get("test_evaluated") is False
            and all(row.get("test_accessed") is False for row in [schedule["baseline"], *schedule["candidates"]])
            and schedule_manifest.get(
                "test_labels_not_used_for_tuning_or_checkpoint_selection"
            )
            is True
            and all(
                row.get("test_accessed_at_freeze") is False
                for row in schedule_manifest["checkpoints"]
            )
        )
        audit_transitions = {
            int(row["seed"]): row
            for row in schedule_comparison.get("test_audit_transitions", [])
        }
        schedule_hash_contract = bool(
            hash_matches(schedule_path, schedule_manifest["validation_schedule_sha256"])
            and hash_matches(
                schedule_manifest_path,
                schedule_comparison["checkpoint_manifest_sha256"],
            )
            and hash_matches(
                schedule_manifest["training_split_atlas_path"],
                schedule_manifest["split_atlas_sha256"],
            )
            and all(
                hash_matches(reference["path"], reference["sha256"])
                for reference in schedule_manifest.get(
                    "diagnostic_reference_artifacts", {}
                ).values()
            )
            and all(
                hash_matches(row["checkpoint_path"], row["checkpoint_sha256"])
                and hash_matches(row["train_log_path"], row["train_log_sha256"])
                and int(row["seed"]) in audit_transitions
                and audit_transitions[int(row["seed"])].get(
                    "frozen_audit_sha256"
                )
                == row["train_data_audit_sha256"]
                and audit_transitions[int(row["seed"])].get(
                    "test_accessed_before"
                )
                is False
                and hash_matches(
                    row["train_data_audit_path"],
                    audit_transitions[int(row["seed"])].get(
                        "post_test_audit_sha256"
                    ),
                )
                for row in schedule_manifest["checkpoints"]
            )
        )

    seta_arch_seed_table = pd.DataFrame()
    seta_arch_summary_table = pd.DataFrame()
    seta_arch_expected_seeds = {20260876, 20260877, 20260878}
    seta_arch_seed_contract = seta_arch_hash_contract = False
    seta_arch_test_blind_contract = seta_arch_parameter_contract = False
    if seta_arch_complete:
        architecture_metrics = (
            "accuracy",
            "poor_auc",
            "poor_auprc",
            "balanced_accuracy",
            "acceptable_recall",
            "poor_recall",
        )
        arch_rows = []
        for run in seta_arch["runs"]:
            arch_rows.append(
                {
                    "model": run["model"],
                    "seed": int(run["seed"]),
                    **{metric: float(run[metric]) for metric in architecture_metrics},
                    "exact_counts": _cm(run["confusion"]),
                    "best_epoch": int(run["best_epoch"]),
                    "optimizer_steps": int(run["optimizer_steps"]),
                    "params": int(run["params"]),
                    "reference_params": int(run["reference_params"]),
                    "checkpoint_sha256": run["checkpoint_sha256"],
                    "prediction_sha256": run["predictions_sha256"],
                }
            )
        seta_arch_seed_table = pd.DataFrame(arch_rows).sort_values(
            ["model", "seed"]
        )
        seta_arch_seed_table.to_csv(
            paths.source_data / "table_M17_seta_architecture_seeds.csv",
            index=False,
        )
        ensemble_by_model = {
            str(row["model"]): row for row in seta_arch["probability_ensembles"]
        }
        summary_rows = []
        for model, values in seta_arch["mean_sd"].items():
            ensemble = ensemble_by_model[str(model)]
            summary_row: dict[str, Any] = {"model": model}
            for metric in architecture_metrics:
                summary_row[f"{metric}_mean"] = float(values[metric]["mean"])
                summary_row[f"{metric}_sd"] = float(values[metric]["sd"])
                summary_row[f"ensemble_{metric}"] = float(ensemble[metric])
            summary_row["ensemble_exact_counts"] = _cm(ensemble["confusion"])
            summary_rows.append(summary_row)
        e31_reference: dict[str, Any] = {"model": "full_e31_reference"}
        for metric in architecture_metrics:
            e31_reference[f"{metric}_mean"] = float(
                e31["metric_mean_sd"][metric]["mean"]
            )
            e31_reference[f"{metric}_sd"] = float(
                e31["metric_mean_sd"][metric]["sd"]
            )
            e31_reference[f"ensemble_{metric}"] = float(
                e31["probability_ensemble"][metric]
            )
        e31_reference["ensemble_exact_counts"] = _cm(
            e31["probability_ensemble"]["confusion"]
        )
        summary_rows.append(e31_reference)
        seta_arch_summary_table = pd.DataFrame(summary_rows)
        seta_arch_summary_table.to_csv(
            paths.source_data / "table_M18_seta_architecture_summary.csv",
            index=False,
        )
        seta_arch_seed_contract = bool(
            {int(seed) for seed in seta_arch["seeds"]} == seta_arch_expected_seeds
            and seta_arch.get("all_completed_seeds_retained") is True
            and all(
                {int(run["seed"]) for run in seta_arch["runs"] if run["model"] == model}
                == seta_arch_expected_seeds
                for model in {str(run["model"]) for run in seta_arch["runs"]}
            )
        )
        seta_arch_test_blind_contract = all(
            str(run["training_checkpoint_contract"]["checkpoint_selection"]).startswith(
                "validation"
            )
            and str(
                run["training_checkpoint_contract"]["primary_operating_point"]
            ).startswith("poor-positive validation")
            for run in seta_arch["runs"]
        )
        seta_arch_parameter_contract = all(
            abs(int(run["params"]) - int(run["reference_params"]))
            / int(run["reference_params"])
            <= 0.10
            for run in seta_arch["runs"]
        )
        artifact_names = {
            "checkpoint": "best_model.pt",
            "predictions": "predictions.csv",
            "metrics": "metrics.json",
            "history": "history.csv",
        }
        seta_arch_hash_contract = all(
            all(
                hash_matches(
                    seta_arch_root
                    / f"{run['model']}_seed{int(run['seed'])}"
                    / "models"
                    / str(run["model"])
                    / filename,
                    run[f"{name}_sha256"],
                )
                for name, filename in artifact_names.items()
            )
            and hash_matches(
                seta_arch_root
                / f"{run['model']}_seed{int(run['seed'])}"
                / "run_manifest.json",
                run["run_manifest_sha256"],
            )
            for run in seta_arch["runs"]
        )

    seta_stats_files = {
        "three_model_predictions": "seta_three_model_predictions.csv",
        "three_model_metrics": "seta_three_model_metrics.csv",
        "three_model_paired": "seta_three_model_paired_bootstrap_mcnemar.csv",
        "construction_predictions": "seta_four_construction_predictions.csv",
        "construction_metrics": "seta_four_construction_svm_metrics.csv",
        "construction_paired": "seta_four_construction_paired_bootstrap_mcnemar.csv",
    }
    seta_stats_hash_contract = bool(
        seta_stats_complete
        and all(
            hash_matches(
                seta_stats_root / filename,
                seta_stats.get("output_sha256", {}).get(key),
            )
            for key, filename in seta_stats_files.items()
        )
    )
    seta_stats_row_contract = bool(
        seta_stats_complete
        and seta_stats.get("three_model_audit", {}).get("rows") == 149
        and seta_stats.get("three_model_audit", {}).get(
            "unique_original_record_ids"
        )
        == 149
        and seta_stats.get("three_model_audit", {}).get("labels_aligned") is True
        and seta_stats.get("three_model_audit", {}).get(
            "prediction_threshold_replay"
        )
        is True
        and seta_stats.get("construction_audit", {}).get("rows") == 149
        and seta_stats.get("construction_audit", {}).get(
            "unique_original_record_ids"
        )
        == 149
        and seta_stats.get("construction_audit", {}).get("labels_aligned") is True
        and len(seta_paired_table) == 12
        and len(seta_construction_table) == 4
    )
    seta_stats_bootstrap_contract = bool(
        seta_stats_complete
        and seta_stats.get("bootstrap_repeats") == 2000
        and all(
            row.get("bootstrap_repeats") == 2000
            for row in (
                seta_stats.get("three_model_paired", [])
                + seta_stats.get("construction_paired", [])
            )
        )
    )
    but_paired_hash_contract = bool(
        but_paired_complete
        and all(
            hash_matches(row.get("path"), row.get("sha256"))
            for row in but_paired_stats.get("sources", {}).values()
        )
    )
    but_paired_row_contract = bool(
        but_paired_complete
        and but_paired_stats.get("data_quality", {}).get(
            "expected_and_observed_rows_per_source"
        )
        == 1849
        and but_paired_stats.get("data_quality", {}).get(
            "all_sources_unique_on_idx_record_id"
        )
        is True
        and but_paired_stats.get("data_quality", {}).get(
            "all_pair_identities_aligned"
        )
        is True
        and len(but_paired_table) == 4
        and all(
            row.get("n_windows") == 1849
            and row.get("n_subject_clusters") == 15
            and all(row.get("alignment", {}).values())
            for row in but_paired_stats.get("comparisons", [])
        )
    )
    but_paired_bootstrap_contract = bool(
        but_paired_complete
        and all(
            row.get("bootstrap", {}).get("repeats") == 2000
            for row in but_paired_stats.get("comparisons", [])
        )
    )
    optimizer_sensitivity_hash_contract = bool(
        optimizer_sensitivity_complete
        and all(
            hash_matches(values.get(f"{kind}_path"), values.get(f"{kind}_sha256"))
            for values in (
                optimizer_sensitivity.get("baseline", {}),
                optimizer_sensitivity.get("candidate", {}),
            )
            for kind in ("checkpoint", "train_log")
        )
    )
    optimizer_sensitivity_gate_contract = bool(
        optimizer_sensitivity_complete
        and optimizer_sensitivity.get("status") == "gate_failed"
        and optimizer_sensitivity.get("passes_validation_gate") is False
        and optimizer_sensitivity.get("selection_data") == "validation only"
        and optimizer_sensitivity.get("test_evaluated") is False
        and float(optimizer_sensitivity.get("validation_delta", 1.0)) < 0.0
        and optimizer_sensitivity.get("baseline", {}).get("name")
        == schedule_manifest.get("selected_candidate", {}).get("name")
    )
    dropout_sensitivity_hash_contract = bool(
        dropout_sensitivity_complete
        and all(
            hash_matches(values.get(f"{kind}_path"), values.get(f"{kind}_sha256"))
            for values in (
                dropout_sensitivity.get("baseline", {}),
                dropout_sensitivity.get("candidate", {}),
            )
            for kind in ("checkpoint", "train_log")
        )
    )
    dropout_sensitivity_gate_contract = bool(
        dropout_sensitivity_complete
        and dropout_sensitivity.get("status") == "gate_failed"
        and dropout_sensitivity.get("passes_validation_gate") is False
        and dropout_sensitivity.get("selection_data") == "validation only"
        and dropout_sensitivity.get("test_evaluated") is False
        and dropout_sensitivity.get("baseline", {}).get("test_accessed") is False
        and dropout_sensitivity.get("candidate", {}).get("test_accessed") is False
        and np.isclose(
            dropout_sensitivity.get("baseline", {}).get("actual_dropout"), 0.08
        )
        and np.isclose(
            dropout_sensitivity.get("candidate", {}).get("actual_dropout"), 0.12
        )
        and np.isclose(
            dropout_sensitivity.get("baseline", {}).get(
                "best_validation_balanced_accuracy"
            ),
            0.9396046998619026,
        )
        and np.isclose(
            dropout_sensitivity.get("candidate", {}).get(
                "best_validation_balanced_accuracy"
            ),
            0.9378841719059652,
        )
        and np.isclose(
            dropout_sensitivity.get("validation_delta"),
            -0.0017205279559374675,
        )
    )
    counterfactual_hash_contract = bool(
        counterfactual_complete
        and all(
            hash_matches(path, expected)
            for group in ("inputs", "outputs")
            for path, expected in counterfactual_manifest.get(group, {}).items()
        )
    )
    reset_at_1p6 = counterfactual_display.loc[
        counterfactual_display.get("perturbation", pd.Series(dtype=str)).eq(
            "reset_spike"
        )
    ]
    hf_emg_at_1p6 = counterfactual_display.loc[
        counterfactual_display.get("perturbation", pd.Series(dtype=str)).isin(
            ["hf_burst", "emg_noise_floor"]
        )
    ]
    counterfactual_data_contract = bool(
        counterfactual_complete
        and counterfactual.get("selected_windows") == 30
        and counterfactual.get("selected_subjects") == 15
        and set(counterfactual.get("model_seeds", []))
        == {20260882, 20260883, 20260884}
        and float(counterfactual.get("raw_view_rebuild_max_abs_error", 1.0))
        == 0.0
        and len(hf_emg_at_1p6) == 2
        and hf_emg_at_1p6["mean_delta_e31_gm_margin"].gt(0).all()
        and len(reset_at_1p6) == 1
        and int(reset_at_1p6.iloc[0]["accepted_n"]) == 13
        and int(reset_at_1p6.iloc[0]["accepted_subjects"]) == 11
    )
    seta_weighted_hash_contract = bool(
        seta_weighted_complete
        and hash_matches(
            seta_weighted_selection.get("source"),
            seta_weighted_selection.get("input_sha256"),
        )
        and seta_weighted_test.get("input_sha256")
        == seta_weighted_selection.get("input_sha256")
        and hash_matches(
            seta_weighted_root / "selection_manifest.json",
            seta_weighted_test.get("selection_manifest_sha256"),
        )
    )
    weighted_validation_equal = seta_weighted_selection.get("equal_weight", {})
    weighted_validation_selected = seta_weighted_selection.get(
        "selected_grid_weight", {}
    )
    weighted_test_equal = seta_weighted_test.get("equal_weight", {})
    weighted_test_selected = seta_weighted_test.get("selected_grid_weight", {})
    seta_weighted_selection_contract = bool(
        seta_weighted_complete
        and seta_weighted_selection.get("search", {}).get("candidate_count") == 36
        and np.allclose(
            weighted_validation_selected.get("weights", []), [0.30, 0.35, 0.35]
        )
        and all(
            np.isclose(
                weighted_validation_equal.get(metric),
                weighted_validation_selected.get(metric),
            )
            for metric in (
                "balanced_accuracy",
                "acceptable_recall",
                "poor_recall",
            )
        )
        and seta_weighted_selection.get("gate_passed") is False
        and seta_weighted_selection.get("test_metrics_not_used") is True
        and seta_weighted_selection.get("test_fields_accessed") is False
    )
    seta_weighted_test_contract = bool(
        seta_weighted_complete
        and seta_weighted_test.get("gate_passed") is False
        and seta_weighted_test.get("eligible_to_replace_equal_weight") is False
        and seta_weighted_test.get("test_metrics_not_used_for_selection") is True
        and weighted_test_equal.get("confusion")
        == weighted_test_selected.get("confusion")
        and np.isclose(
            weighted_test_equal.get("poor_recall"),
            weighted_test_selected.get("poor_recall"),
        )
        and np.isclose(
            weighted_test_equal.get("accuracy"),
            weighted_test_selected.get("accuracy"),
        )
        and np.isclose(
            weighted_test_equal.get("balanced_accuracy"),
            weighted_test_selected.get("balanced_accuracy"),
        )
        and float(weighted_test_selected.get("poor_auc", 1.0))
        < float(weighted_test_equal.get("poor_auc", 0.0))
        and float(weighted_test_selected.get("poor_auprc", 1.0))
        < float(weighted_test_equal.get("poor_auprc", 0.0))
    )

    frozen = {
        "generated_on": run_date(),
        "git_commit": git_commit(),
        "model_results": models,
        "but_ablation": ablation,
        "but_corrected_e31_schedule": {
            "status": "passed" if schedule_complete else "pending",
            "root": str(tune_root),
            "validation_schedule": schedule,
            "comparison": schedule_comparison,
            "checkpoint_manifest": schedule_manifest,
            "resume_recovery_audit": schedule_resume_audit,
        },
        "seta_architecture_diagnostic": {
            "status": "passed" if seta_arch_complete else "pending",
            "root": str(seta_arch_root),
            "summary": seta_arch,
        },
        "seta_remaining_statistics": {
            "status": "passed" if seta_stats_complete else "pending",
            "root": str(seta_stats_root),
            "summary": seta_stats,
        },
        "but_paired_statistics": {
            "status": "passed" if but_paired_complete else "pending",
            "root": str(but_paired_root),
            "summary": but_paired_stats,
        },
        "but_optimizer_sensitivity": {
            "status": "gate_failed"
            if optimizer_sensitivity_complete
            else "pending",
            "root": str(tune_root),
            "summary": optimizer_sensitivity,
            "current_model_replaced": False,
        },
        "but_dropout_sensitivity": {
            "status": "gate_failed" if dropout_sensitivity_complete else "pending",
            "root": str(tune_root),
            "summary": dropout_sensitivity,
            "current_model_replaced": False,
        },
        "but_corrected_local_noise_counterfactual": {
            "status": "passed" if counterfactual_complete else "pending",
            "root": str(counterfactual_root),
            "summary": counterfactual,
            "hash_manifest": counterfactual_manifest,
        },
        "seta_posthoc_weighted_ensemble": {
            "status": "gate_failed" if seta_weighted_complete else "pending",
            "root": str(seta_weighted_root),
            "selection_manifest": seta_weighted_selection,
            "test_evaluation": seta_weighted_test,
            "equal_weight_primary_replaced": False,
        },
        "seta_independent_audit": seta_audit,
        "but_train_anchor_audit": but_audit,
    }
    result_json = paths.reports / "chapter4_revision_results.json"
    write_json(result_json, frozen)
    seta_metric_labels = {
        "poor_auc": "ROC-AUC",
        "poor_auprc": "PR-AUC",
        "poor_recall": "native-poor recall",
    }
    seta_paired_display = (
        seta_paired_table[
            [
                "comparison",
                "metric",
                "delta",
                "ci_low",
                "ci_high",
                "left_only_correct",
                "right_only_correct",
                "mcnemar_exact_p",
            ]
        ]
        if not seta_paired_table.empty
        else seta_paired_table
    )
    but_paired_display = (
        but_paired_table[
            [
                "comparison",
                "accuracy_delta",
                "accuracy_ci_low",
                "accuracy_ci_high",
                "balanced_accuracy_delta",
                "balanced_accuracy_ci_low",
                "balanced_accuracy_ci_high",
                "good_recall_delta",
                "medium_recall_delta",
                "bad_recall_delta",
                "a_correct_b_wrong",
                "a_wrong_b_correct",
                "mcnemar_exact_p",
            ]
        ]
        if not but_paired_table.empty
        else but_paired_table
    )
    seta_weighted_display = (
        seta_weighted_table[
            [
                "candidate_count",
                "selected_weights",
                "validation_equal_balanced_accuracy",
                "validation_weighted_balanced_accuracy",
                "validation_equal_acceptable_recall",
                "validation_weighted_acceptable_recall",
                "validation_equal_poor_recall",
                "validation_weighted_poor_recall",
                "gate_passed",
                "test_equal_ROC-AUC",
                "test_weighted_ROC-AUC",
                "test_equal_PR-AUC",
                "test_weighted_PR-AUC",
                "eligible_to_replace_equal_weight",
            ]
        ]
        if not seta_weighted_table.empty
        else seta_weighted_table
    )
    lines = [
        "# Chapter 4 Revision Experiments",
        "",
        "## Technical summary",
        "",
        "The model tables below replace all earlier Set-A and BUT QDB result tables. Model results are read only from the frozen revised-SMC artifacts.",
        "",
        "BUT QDB is reported as a within-dataset window-level evaluation. Validation and test contain native windows only; generated descendants enter training only.",
        "",
        "## Model Results",
        "",
        "### Set-A",
        "",
        "All Set-A models use the same primary operating point: the poor-positive threshold that maximizes balanced accuracy on validation only; ties use the smallest threshold. The secondary point maximizes poor recall subject to validation acceptable specificity ≥0.95. ROC-AUC and PR-AUC are threshold-free. Exact-count matrices use rows=true [acceptable, poor] and columns=predicted [acceptable, poor].",
        "",
        _markdown(seta_table, floatfmt=".4f"),
        "",
        "All five rows use the same 149-record exact-30 test set and the same validation-only operating-point rule. CNN and ResNet are post-hoc exploratory system diagnostics; because Full E31 also uses auxiliary supervision, these rows do not isolate an attention-only causal effect.",
        "",
        "Full E31 three-seed variability:",
        "",
        _markdown(pd.DataFrame(seta_seed_rows), floatfmt=".4f"),
        "",
        "Full E31 seed mean ± SD: "
        + "; ".join(
            f"{seta_metric_labels.get(name, name)}={values['mean']:.4f} ± {values['sd']:.4f}"
            for name, values in e31["metric_mean_sd"].items()
        )
        + ".",
        "",
        "Secondary operating point (the 0.95 specificity constraint is imposed on validation, not on test):",
        "",
        _markdown(secondary_table, floatfmt=".4f"),
        "",
        "Paired record bootstrap (2,000 repeats) and exact McNemar comparisons:",
        "",
        _markdown(seta_paired_display, floatfmt=".4f")
        if seta_stats_complete
        else "Pending Set-A paired statistics.",
        "",
        "The E31-minus-SVM and E31-minus-MLP accuracy and balanced-accuracy intervals include zero; their exact McNemar p-values are 0.6072 and 0.1338. The point estimates are therefore descriptive rather than evidence of a statistically resolved model difference.",
        "",
        "Fixed selected-five SQI RBF-SVM across the four Set-A training constructions:",
        "",
        _markdown(seta_construction_table, floatfmt=".4f")
        if seta_stats_complete
        else "Pending Set-A construction statistics.",
        "",
        "Under this fixed downstream classifier, revised SMC did not outperform Native or Matched random. Its accuracy was 0.8926, balanced accuracy 0.7901, and native-poor recall 0.6061, versus 0.8993/0.8378/0.7273 for Native and 0.8926/0.8118/0.6667 for Matched random. This experiment does not demonstrate an additional functional gain from SMC selection.",
        "",
        "#### Post-hoc weighted-ensemble gate",
        "",
        _markdown(seta_weighted_display, floatfmt=".6f")
        if seta_weighted_complete
        else "Pending Set-A weighted-ensemble gate.",
        "",
        "The validation-only grid contained 36 candidates and selected weights [0.30, 0.35, 0.35]. Validation balanced accuracy, acceptable recall, and poor recall were identical to equal weighting, so the improvement gate failed; test metrics were not used and test fields were not accessed during selection. After selection freeze, the exploratory test confusion and poor recall were also identical, while ROC-AUC and PR-AUC were slightly lower. The formal equal-weight E31 ensemble is therefore unchanged.",
        "",
        "### BUT QDB",
        "",
        "All deep models use the same frozen split, class→donor sampler, 24,930 samples per epoch, effective batch 96, AdamW settings, fixed training budget, and validation-only checkpoint selection. No model uses patience-based early stopping. The paired seeds are 20260876, 20260877, and 20260879. No additional class weighting is used.",
        "Corrected Full E31 and its paired ResNet use seeds 20260882--20260884. Class-only and raw-only use an earlier frozen seed/training contract and are reported separately as descriptive ablations.",
        "",
        "Seed mean ± SD is the primary deep-model comparison; deterministic SQI baselines are shown once:",
        "",
        _markdown(but_main_mean_table),
        "",
        "Probability ensembles are reported separately with exact confusion matrices (rows/columns: good, medium, bad):",
        "",
        _markdown(but_main_exact_table, floatfmt=".4f"),
        "",
        "Paired prediction statistics (2,000 subject-cluster bootstrap repeats; exact window-level McNemar):",
        "",
        _markdown(but_paired_display, floatfmt=".4f")
        if but_paired_complete
        else "Pending BUT paired statistics.",
        "",
        "Corrected Full E31 versus paired ResNet had an accuracy delta of -0.0065 with subject-cluster 95% CI [-0.0192, 0.0100] and McNemar p=0.1753; the interval crosses zero. Local-window versus Global SQI had a significant window-level McNemar result (p=0.000228), but its subject-cluster accuracy interval [-0.0028, 0.0580] also crosses zero. Window discordance and subject-level uncertainty therefore support different levels of inference.",
        "",
        but_interpretation,
        "",
        "#### Descriptive ablation appendix",
        "",
        "Class-only and raw-only use the earlier frozen three-seed contract. They remain useful for representation diagnosis but are not mixed into the current Full E31/paired-ResNet main comparison.",
        "",
        _markdown(but_descriptive_mean_table),
        "",
        _markdown(but_descriptive_exact_table, floatfmt=".4f"),
        "",
        "Paired accuracy contrast across their common seeds (percentage points; descriptive):",
        "",
        _markdown(contrast_table, floatfmt=".3f") if not contrast_table.empty else "Pending ablation completion.",
        "",
        "Validation-only rescue record:",
        "",
        _markdown(rescue_table) if not rescue_table.empty else "No rescue was triggered.",
        "",
        "The Local-window SQI baseline computes pSQI, sSQI, kSQI, fSQI, and basSQI on four 2.5 s windows and aggregates each by min, median, max, and IQR. iSQI and bSQI are excluded because detector agreement is unstable at 2.5 s.",
        "",
        "The matched 1D ResNet is fixed before evaluation and differs from Full E31 by 5.39% in trainable parameters. CNN versus class-only tests architecture; Full versus class-only tests auxiliary supervision; raw-only versus class-only tests the eight-view input.",
        "A plain Transformer is not included because this report does not make a convolution-plus-attention versus single-mechanism claim.",
        "",
    ]
    corrected_lines = {
        "All Set-A models use": "All Set-A models use the same primary operating point: the poor-positive threshold that maximizes balanced accuracy on validation only; ties use the smallest threshold. The secondary point maximizes poor recall subject to validation acceptable specificity >=0.95. ROC-AUC and PR-AUC are threshold-free. Exact-count matrices use rows=true [acceptable, poor] and columns=predicted [acceptable, poor].",
        "Full E31 seed mean": "Full E31 seed mean +/- SD: "
        + "; ".join(
            f"{seta_metric_labels.get(name, name)}={values['mean']:.4f} +/- {values['sd']:.4f}"
            for name, values in e31["metric_mean_sd"].items()
        )
        + ".",
        "All deep models use": "All BUT rows use the same frozen split and native-only validation/test windows. Corrected Full E31 and paired ResNet share seeds, but their loss weighting and learning-rate schedules differ, so the comparison is descriptive rather than a pure architecture ablation.",
        "Seed mean": "Seed mean +/- SD is shown for deep models; deterministic SQI baselines are shown once:",
        "The matched 1D ResNet": "Corrected Full E31 and the paired-seed ResNet are included in the main table; detailed checkpoint and schedule evidence is reported below.",
        "A plain Transformer": "A plain Transformer is not included because this report does not make a convolution-plus-attention versus single-mechanism claim.",
    }
    for index, line in enumerate(lines):
        for prefix, replacement in corrected_lines.items():
            if str(line).startswith(prefix):
                lines[index] = replacement
                break
    if tuning_complete:
        sweep_display = tuning_sweep_table[
            [
                "candidate",
                "learning_rate",
                "weight_decay",
                "tuning_seed",
                "best_validation_balanced_accuracy",
                "best_epoch",
                "selected",
                "test_accessed_during_selection",
            ]
        ]
        seed_display = tuning_seed_table[
            [
                "model",
                "seed",
                "learning_rate",
                "accuracy",
                "macro_f1",
                "balanced_accuracy",
                "good_recall",
                "medium_recall",
                "bad_recall",
                "confusion_matrix",
            ]
        ].copy()
        seed_display["learning_rate"] = seed_display["learning_rate"].map(lambda value: f"{float(value):.6f}")
        ensemble_display = tuning_ensemble_table.copy()
        ensemble_display["learning_rate"] = ensemble_display["learning_rate"].map(
            lambda value: f"{float(value):.6f}"
        )
        delta_pp = 100.0 * float(tuning_comparison["mean_accuracy_delta_conformer_minus_resnet"])
        if delta_pp > 0:
            tuning_interpretation = (
                f"The tuned Full E31 mean accuracy exceeded the fixed ResNet by {delta_pp:.2f} percentage points. "
                "This post-hoc exploratory result indicates optimization sensitivity; it does not replace the primary ablation or establish confirmatory architecture superiority."
            )
        else:
            tuning_interpretation = (
                f"The tuned Full E31 mean accuracy differed from the fixed ResNet by {delta_pp:+.2f} percentage points. "
                "This post-hoc exploratory result does not replace the primary ablation or establish confirmatory architecture superiority."
            )
        lines += [
            "### Post-hoc exploratory Conformer tuning",
            "",
            "This analysis is separate from the frozen primary model table above. Learning rate was selected by maximum validation balanced accuracy on seed 20260882 from three predeclared candidates, then frozen for seeds 20260882--20260884. The fixed ResNet was rerun with the same three newly seeded initializations and its original optimizer settings.",
            "",
            "Test labels were not used for learning-rate tuning or checkpoint selection. Test evaluation was run only after the selected learning rate and all three Full E31 checkpoints were frozen; this statement concerns use in selection, not whether test labels existed in the source dataset.",
            "",
            "Validation-only learning-rate sweep:",
            "",
            _markdown(sweep_display, floatfmt=".6f"),
            "",
            "All paired formal seeds (rows/columns of exact counts: good, medium, bad):",
            "",
            _markdown(seed_display, floatfmt=".4f"),
            "",
            "Three-seed mean ± SD:",
            "",
            _markdown(tuning_mean_table),
            "",
            "Probability ensembles are reported separately:",
            "",
            _markdown(ensemble_display, floatfmt=".4f"),
            "",
            "Validation-only rescue record:",
            "",
            _markdown(tuning_rescue_table) if not tuning_rescue_table.empty else "No tuning run required a rescue.",
            "",
            tuning_interpretation,
            "",
        ]
        if auxiliary_half_complete:
            validation_delta = float(auxiliary_half_validation["validation_delta"])
            lr_only = tuning_comparison["conformer"]
            auxiliary_half = auxiliary_half_comparison["auxiliary_half_conformer"]
            fixed_resnet = auxiliary_half_comparison["resnet_fixed_baseline"]
            mean_improvement_pp = 100.0 * (
                float(auxiliary_half["mean_sd"]["accuracy"]["mean"])
                - float(lr_only["mean_sd"]["accuracy"]["mean"])
            )
            ensemble_improvement_pp = 100.0 * (
                float(auxiliary_half["ensemble"]["full_native_test"]["accuracy"])
                - float(lr_only["ensemble"]["full_native_test"]["accuracy"])
            )
            mean_resnet_gap_pp = 100.0 * (
                float(auxiliary_half["mean_sd"]["accuracy"]["mean"])
                - float(fixed_resnet["mean_sd"]["accuracy"]["mean"])
            )
            ensemble_resnet_gap_pp = 100.0 * (
                float(auxiliary_half["ensemble"]["full_native_test"]["accuracy"])
                - float(fixed_resnet["ensemble"]["full_native_test"]["accuracy"])
            )
            medium_recall_delta_pp = 100.0 * (
                float(auxiliary_half["mean_sd"]["medium_recall"]["mean"])
                - float(lr_only["mean_sd"]["medium_recall"]["mean"])
            )
            gate_display = auxiliary_half_gate_table[
                [
                    "seed",
                    "learning_rate",
                    "factor_weight",
                    "local_weight",
                    "artifact_weight",
                    "subtype_weight",
                    "frozen_lr_baseline_validation_balanced_accuracy",
                    "auxiliary_half_validation_balanced_accuracy",
                    "validation_delta",
                    "passes_validation_gate",
                ]
            ]
            result_display = auxiliary_half_result_table[
                [
                    "result_scope",
                    "seed",
                    "accuracy",
                    "macro_f1",
                    "balanced_accuracy",
                    "good_recall",
                    "medium_recall",
                    "bad_recall",
                    "confusion_matrix",
                ]
            ]
            lines += [
                "#### Second-stage auxiliary-half sensitivity",
                "",
                "This second stage is explicitly post-test exploratory because it was proposed after the first-stage test comparison had been inspected. The candidate nevertheless had to pass a validation-only gate before its test predictions were produced; test labels were not used for the auxiliary-weight gate or checkpoint selection.",
                "",
                f"Halving the auxiliary weights to factor/local/artifact/subtype = 0.08/0.07/0.07/0.01 increased seed-20260882 validation balanced accuracy by {validation_delta:.4f} absolute over the frozen LR-only candidate (approximately {100.0 * validation_delta:.2f} percentage points).",
                "",
                "Validation gate:",
                "",
                _markdown(gate_display, floatfmt=".4f"),
                "",
                "Auxiliary-half seed and ensemble results:",
                "",
                _markdown(result_display, floatfmt=".4f"),
                "",
                "Auxiliary-half three-seed mean ± SD:",
                "",
                _markdown(auxiliary_half_mean_table),
                "",
                f"Relative to LR-only tuning, auxiliary-half improved mean accuracy by {mean_improvement_pp:.2f} percentage points and ensemble accuracy by {ensemble_improvement_pp:.2f} points, while mean medium recall changed by {medium_recall_delta_pp:+.2f} points. It still trailed the fixed ResNet by {abs(mean_resnet_gap_pp):.2f} points in mean accuracy and {abs(ensemble_resnet_gap_pp):.2f} points in ensemble accuracy. This sensitivity result therefore does not alter the frozen primary table or support a Conformer-over-ResNet architecture claim.",
                "",
            ]
        if plain_cnn_complete:
            plain = plain_cnn_comparison["plain_cnn"]
            fixed_resnet = plain_cnn_comparison["resnet_fixed_baseline"]
            plain_mean_accuracy = float(plain["mean_sd"]["accuracy"]["mean"])
            resnet_mean_accuracy = float(
                fixed_resnet["mean_sd"]["accuracy"]["mean"]
            )
            plain_ensemble_accuracy = float(
                plain["ensemble"]["full_native_test"]["accuracy"]
            )
            resnet_ensemble_accuracy = float(
                fixed_resnet["ensemble"]["full_native_test"]["accuracy"]
            )
            plain_mean_ba = float(
                plain["mean_sd"]["balanced_accuracy"]["mean"]
            )
            resnet_mean_ba = float(
                fixed_resnet["mean_sd"]["balanced_accuracy"]["mean"]
            )
            plain_display = plain_cnn_table[
                [
                    "result_scope",
                    "seed",
                    "parameter_count",
                    "reference_conformer_parameter_count",
                    "accuracy",
                    "macro_f1",
                    "balanced_accuracy",
                    "good_recall",
                    "medium_recall",
                    "bad_recall",
                    "confusion_matrix",
                ]
            ]
            lines += [
                "#### Plain-CNN diagnostic",
                "",
                "This post-test exploratory diagnostic removes the residual skips while retaining the same convolutional stages and paired seeds. It is not part of the frozen primary model table.",
                "",
                _markdown(plain_display, floatfmt=".4f"),
                "",
                f"Plain CNN seed-mean accuracy was {plain_mean_accuracy:.6f} versus {resnet_mean_accuracy:.6f} for ResNet, a difference of {100.0 * (plain_mean_accuracy - resnet_mean_accuracy):+.3f} percentage points and therefore effectively the same. Its ensemble accuracy was {plain_ensemble_accuracy:.6f} versus {resnet_ensemble_accuracy:.6f} ({100.0 * (plain_ensemble_accuracy - resnet_ensemble_accuracy):+.3f} points), while seed-mean balanced accuracy was {plain_mean_ba:.6f} versus {resnet_mean_ba:.6f}. The non-residual CNN therefore remained strong: the ResNet result is not an anomalously high residual-specific result, and residual connections are not the main cause of the CNN--Conformer ordering. This diagnostic does not support a Conformer-architecture claim.",
                "",
            ]
    lines += ["### Corrected BUT Full E31 schedule diagnostic", ""]
    if schedule_complete:
        selected = schedule_manifest["selected_candidate"]
        seed_values = schedule_formal_table.loc[
            schedule_formal_table["result_scope"].eq("seed")
        ]
        mean_summary = "; ".join(
            f"{metric}={seed_values[metric].mean():.4f} +/- {seed_values[metric].std(ddof=1):.4f}"
            for metric in metric_names
        )
        lines += [
            "This section provides the audit detail behind the corrected Full E31 row already included in the BUT main table. Schedule selection used validation balanced accuracy on seed 20260882 only; test labels were accessed only after the candidate and three checkpoints were frozen.",
            "",
            f"Frozen candidate: {selected['name']} (learning rate {float(selected['learning_rate']):.6f}, {int(selected['epochs'])} epochs); validation gate passed={bool(schedule_manifest['gate_passed'])}.",
            "",
            _markdown(schedule_validation_table, floatfmt=".6f"),
            "",
            _markdown(schedule_formal_table, floatfmt=".4f"),
            "",
            "Three-seed mean +/- SD: " + mean_summary + ".",
            "",
        ]
        if schedule_resume_audit.get("status") == "recovered":
            lines += [
                "Recovery audit: seed 20260883 encountered a repeatable native-process exit while resuming after epoch 1. The original resume artifacts were retained, the same frozen seed/configuration was restarted cleanly, and all 15 epochs then completed; test was not accessed during recovery.",
                "",
            ]
    else:
        lines += [
            "Pending: validation_schedule.json, schedule_formal_checkpoint_manifest.json, and schedule_formal_comparison.json must all pass before corrected Full E31 results become active.",
            "",
        ]
    lines += ["#### Validation-only optimizer sensitivity", ""]
    if optimizer_sensitivity_complete:
        lines += [
            _markdown(optimizer_sensitivity_table, floatfmt=".6f"),
            "",
            "The no-decay policy for normalization, bias, and query parameters reduced seed-20260882 validation balanced accuracy by 0.000317, below the predeclared +0.002 gate. Test was not evaluated. The gate failed, so the frozen warmup-cosine Full E31 remains unchanged.",
            "",
        ]
    else:
        lines += ["Pending optimizer-sensitivity record.", ""]
    lines += ["#### Validation-only dropout sensitivity", ""]
    if dropout_sensitivity_complete:
        lines += [
            _markdown(dropout_sensitivity_table, floatfmt=".7f"),
            "",
            "The frozen baseline declared dropout=0.12 in configuration but actually trained with dropout=0.08. Wiring the candidate to actual dropout=0.12 reduced seed-20260882 validation balanced accuracy from 0.9396047 to 0.9378842 (delta -0.0017205), so the validation gate failed. Test was not evaluated. The current frozen actual-dropout-0.08 Full E31 remains unchanged.",
            "",
        ]
    else:
        lines += ["Pending dropout-sensitivity record.", ""]
    lines += ["### Set-A convolutional architecture diagnostic", ""]
    if seta_arch_complete:
        lines += [
            "This post-hoc exploratory diagnostic uses the frozen exact-30 Set-A construction and the same validation-only operating-point rules as Full E31. CNN and ResNet runs use the same lead-wise eight-view input, three seeds, and parameter-matching contract; the Full E31 row in M18 is a frozen reference, not a newly trained run.",
            "",
            _markdown(seta_arch_seed_table, floatfmt=".4f"),
            "",
            _markdown(seta_arch_summary_table, floatfmt=".4f"),
            "",
            "These results are a descriptive system diagnostic; they do not retroactively select an architecture or training protocol.",
            "",
        ]
    else:
        lines += [
            "Pending: frozen_exact30_models/architecture_diagnostic/summary.json must pass before the Set-A CNN/ResNet diagnostic becomes active.",
            "",
        ]
    lines += ["### Corrected local-noise counterfactual", ""]
    if counterfactual_complete:
        hf_row = hf_emg_at_1p6.loc[
            hf_emg_at_1p6["perturbation"].eq("hf_burst")
        ].iloc[0]
        emg_row = hf_emg_at_1p6.loc[
            hf_emg_at_1p6["perturbation"].eq("emg_noise_floor")
        ].iloc[0]
        reset_row = reset_at_1p6.iloc[0]
        lines += [
            "Thirty native-good windows were selected metadata-only (two per each of 15 subjects). Counterfactuals were retained only while the seven global SQIs stayed inside the frozen distance gates and QRS detector counts remained unchanged.",
            "",
            _markdown(counterfactual_display, floatfmt=".4f"),
            "",
            f"At severity 1.6, HF burst retained {int(hf_row['accepted_n'])}/30 windows across {int(hf_row['accepted_subjects'])} subjects and shifted the E31 log p(medium)-log p(good) margin by {float(hf_row['mean_delta_e31_gm_margin']):+.4f}; EMG noise retained {int(emg_row['accepted_n'])}/30 across {int(emg_row['accepted_subjects'])} subjects with a {float(emg_row['mean_delta_e31_gm_margin']):+.4f} shift. These accepted interventions support local waveform sensitivity beyond the evaluated global summaries; they do not establish clinical or architecture-level superiority.",
            "",
            f"The reset-spike result is weaker: only {int(reset_row['accepted_n'])}/30 windows across {int(reset_row['accepted_subjects'])} subjects passed the same lock at severity 1.6. No general reset-spike mechanism claim is made.",
            "",
            f"![Corrected Full E31 local-noise counterfactual]({Path(counterfactual['figure']['png']).as_posix()})",
            "",
        ]
    else:
        lines += ["Pending corrected local-noise counterfactual.", ""]
    lines += [
        "## Decision heads",
        "",
        r"For BUT QDB, the query mean is passed to a direct three-class classifier: $\bar q=J^{-1}\sum_j q_j$, $z=f_{\mathrm{cls}}(\bar q)$, and $P(y=c)=\operatorname{softmax}(z)_c$. All deep comparators use direct class logits; no hierarchical decision head is used.",
        "",
        "## Support-aware augmentation audit",
        "",
    ]
    if seta_audit:
        for space, rows in seta_audit.items():
            lines += [f"### Set-A {space.replace('_', ' ')}", "", _markdown(pd.DataFrame(rows), floatfmt=".4f"), ""]
    if but_audit.get("status") == "complete":
        aggregate = pd.DataFrame(but_audit["tables"]["aggregate_metrics"])
        lines += ["### BUT train anchor/audit", "", _markdown(aggregate, floatfmt=".4f"), ""]
    lines += [
        "SMC is described as support-aware augmentation. C2ST, MMD, and SWD are diagnostics in frozen representations and do not by themselves establish downstream utility.",
        "",
        "## Limitations",
        "",
        "Set-A remains exploratory because its held-out records informed earlier development. BUT QDB window-level results do not establish generalisation to unseen subjects; subject composition is highly influential in this 15-subject dataset.",
        "The former BUT LR, auxiliary-half, and plain-CNN M8-M14 artifacts are retained on disk only as a superseded implementation-bug audit and are not active evidence.",
        "",
    ]
    report_path = paths.reports / "chapter4_revision_experiment_report.md"
    report_text = "\n".join(lines)
    if re.search(r"historical", report_text, flags=re.IGNORECASE):
        raise RuntimeError("obsolete result language leaked into the clean report")
    report_path.write_text(report_text, encoding="utf-8")
    active_sources = {
        "seta_main_models": str(paths.source_data / "table_M1_seta_models.csv"),
        "seta_e31_seeds": str(paths.source_data / "table_M2_seta_e31_seeds.csv"),
        "seta_secondary_operating_point": str(paths.source_data / "table_M3_seta_secondary_operating_point.csv"),
        "but_seed_mean_sd": str(paths.source_data / "table_M4_but_seed_mean_sd.csv"),
        "but_ensemble_confusions": str(paths.source_data / "table_M5_but_ensemble_confusions.csv"),
        "but_paired_contrasts": str(paths.source_data / "table_M6_but_paired_ablation_contrasts.csv"),
        "but_validation_only_rescues": str(paths.source_data / "table_M7_but_validation_only_rescues.csv"),
    }
    if tuning_complete:
        active_sources.update(
            {
                "but_conformer_validation_sweep": str(
                    paths.source_data / "table_M8_but_conformer_validation_sweep.csv"
                ),
                "but_conformer_tuning_seed_metrics": str(
                    paths.source_data / "table_M9_but_conformer_tuning_seed_metrics.csv"
                ),
                "but_conformer_tuning_ensembles": str(
                    paths.source_data / "table_M10_but_conformer_tuning_ensembles.csv"
                ),
                "but_conformer_tuning_rescues": str(
                    paths.source_data / "table_M13_but_conformer_tuning_rescues.csv"
                ),
            }
        )
    if auxiliary_half_complete:
        active_sources.update(
            {
                "but_auxiliary_half_validation_gate": str(
                    paths.source_data / "table_M11_but_auxiliary_half_validation_gate.csv"
                ),
                "but_auxiliary_half_seed_ensemble": str(
                    paths.source_data / "table_M12_but_auxiliary_half_seed_ensemble.csv"
                ),
            }
        )
    if plain_cnn_complete:
        active_sources["but_plain_cnn_diagnostic"] = str(
            paths.source_data / "table_M14_but_plain_cnn_diagnostic.csv"
        )
    if schedule_complete:
        active_sources.update(
            {
                "but_corrected_e31_schedule_validation": str(
                    paths.source_data / "table_M15_but_e31_schedule_validation.csv"
                ),
                "but_corrected_e31_schedule_formal": str(
                    paths.source_data / "table_M16_but_e31_schedule_formal.csv"
                ),
            }
        )
    if seta_arch_complete:
        active_sources.update(
            {
                "seta_architecture_seed_metrics": str(
                    paths.source_data / "table_M17_seta_architecture_seeds.csv"
                ),
                "seta_architecture_summary": str(
                    paths.source_data / "table_M18_seta_architecture_summary.csv"
                ),
            }
        )
    if seta_stats_complete:
        active_sources.update(
            {
                "seta_three_model_paired_statistics": str(
                    paths.source_data / "table_M19_seta_paired_statistics.csv"
                ),
                "seta_four_construction_svm": str(
                    paths.source_data / "table_M20_seta_four_construction_svm.csv"
                ),
            }
        )
    if but_paired_complete:
        active_sources["but_paired_statistics"] = str(
            paths.source_data / "table_M21_but_paired_statistics.csv"
        )
    if optimizer_sensitivity_complete:
        active_sources["but_optimizer_sensitivity"] = str(
            paths.source_data / "table_M22_but_optimizer_sensitivity.csv"
        )
    if seta_weighted_complete:
        active_sources["seta_posthoc_weighted_ensemble_gate"] = str(
            paths.source_data / "table_M23_seta_weighted_ensemble_gate.csv"
        )
    if dropout_sensitivity_complete:
        active_sources["but_dropout_sensitivity"] = str(
            paths.source_data / "table_M24_but_dropout_sensitivity.csv"
        )
    if counterfactual_complete:
        active_sources.update(
            {
                f"but_local_noise_{kind}": str(path)
                for kind, path in {
                    "raw": counterfactual["outputs"]["source_data_raw"],
                    "summary": counterfactual["outputs"]["source_data_summary"],
                    "selection": counterfactual["outputs"]["source_data_selection"],
                    "examples": counterfactual["outputs"]["source_data_examples"],
                }.items()
            }
        )
    active_figures = (
        [str(counterfactual["figure"]["png"])]
        if counterfactual_complete
        else []
    )
    chart_map = {
        "status": "current_model_tables_and_mechanism_figure",
        "active_model_sources": active_sources,
        "active_model_figures": active_figures,
        "note": "Only the corrected local-noise mechanism figure is active; superseded model figures remain unreferenced.",
    }
    write_json(paths.reports / "chapter4_revision_chart_map.json", chart_map)
    write_json(paths.source_data / "active_model_sources.json", chart_map)
    tuning_seed_sets_complete = bool(
        tuning_conformer_seeds == tuning_expected_seeds
        and tuning_resnet_seeds == tuning_expected_seeds
    )
    tuning_checks_apply = tuning_started
    auxiliary_half_seed_sets_complete = bool(
        auxiliary_half_seeds == tuning_expected_seeds
        and auxiliary_half_resnet_seeds == tuning_expected_seeds
        and auxiliary_half_comparison.get("all_completed_seeds_retained") is True
    )
    auxiliary_half_checks_apply = auxiliary_half_started
    plain_cnn_seed_sets_complete = bool(
        plain_cnn_seeds == tuning_expected_seeds
        and plain_cnn_resnet_seeds == tuning_expected_seeds
        and plain_cnn_comparison.get("all_completed_seeds_retained") is True
    )
    plain_cnn_checks_apply = plain_cnn_started
    acceptance_checks = {
        "obsolete_sections_absent": True,
        "seta_uniform_operating_point": seta["baselines"]["operating_point_contract"]["primary"].startswith("poor-positive validation maximum balanced accuracy"),
        "seta_required_metrics_present": not seta_table.isna().any().any(),
        "but_required_metrics_present": not but_exact_table.isna().any().any(),
        "but_ablation_complete": bool(ablation and ablation.get("status") == "passed"),
        "direct_three_class_head": bool(ablation and ablation.get("training_contract", {}).get("decision_head", "").startswith("direct three-class")),
        "but_conformer_tuning_complete": not tuning_checks_apply or tuning_complete,
        "but_tuning_selection_test_blind": not tuning_checks_apply or tuning_selection_test_blind,
        "but_tuning_checkpoint_manifest_frozen": not tuning_checks_apply or tuning_manifest_valid,
        "but_tuning_all_formal_seeds_reported": not tuning_checks_apply or tuning_seed_sets_complete,
        "but_tuning_paired_seeds_match": not tuning_checks_apply or (
            tuning_conformer_seeds == tuning_resnet_seeds == tuning_expected_seeds
        ),
        "post_hoc_scope_disclosed": not tuning_checks_apply or (
            "post-hoc exploratory conformer tuning" in report_text.lower()
        ),
        "but_tuning_rescues_disclosed": not tuning_checks_apply
        or tuning_rescue_table.empty
        or all(
            str(reason) in report_text
            for reason in tuning_rescue_table["validation_only_rescue"].astype(str)
        ),
        "but_auxiliary_half_complete": not auxiliary_half_checks_apply or auxiliary_half_complete,
        "but_auxiliary_half_validation_only_gate": not auxiliary_half_checks_apply
        or auxiliary_half_selection_valid,
        "but_auxiliary_half_checkpoint_manifest_frozen": not auxiliary_half_checks_apply
        or auxiliary_half_manifest_valid,
        "but_auxiliary_half_all_formal_seeds_reported": not auxiliary_half_checks_apply
        or auxiliary_half_seed_sets_complete,
        "but_auxiliary_half_post_test_scope_disclosed": not auxiliary_half_checks_apply
        or "post-test exploratory" in report_text.lower(),
        "but_plain_cnn_complete": not plain_cnn_checks_apply or plain_cnn_complete,
        "but_plain_cnn_all_formal_seeds_reported": not plain_cnn_checks_apply
        or plain_cnn_seed_sets_complete,
        "but_plain_cnn_parameters_and_hashes_present": not plain_cnn_checks_apply
        or (
            len(plain_cnn_parameter_counts) == 1
            and len(plain_cnn_reference_counts) == 1
            and plain_cnn_hashes_present
        ),
        "but_plain_cnn_post_test_scope_disclosed": not plain_cnn_checks_apply
        or (
            "plain-cnn diagnostic" in report_text.lower()
            and "post-test exploratory" in report_text.lower()
        ),
        "active_sources_are_current_tables": all(Path(path).exists() for path in active_sources.values()),
        "obsolete_model_figures_not_active": all(
            "fig_M19_but_corrected_local_noise_counterfactual" in path
            for path in chart_map["active_model_figures"]
        ),
    }
    acceptance_checks = {
        "obsolete_sections_absent": all(
            heading not in report_text
            for heading in (
                "Post-hoc exploratory Conformer tuning",
                "Second-stage auxiliary-half sensitivity",
                "Plain-CNN diagnostic",
            )
        ),
        "obsolete_m8_m14_not_active": not any(
            f"table_M{number}_" in path
            for path in active_sources.values()
            for number in range(8, 15)
        ),
        "corrected_full_e31_present_in_but_main_tables": bool(
            but_mean_table["model"].eq("Corrected Full E31").sum() == 1
            and but_exact_table["model"].eq("Corrected Full E31").sum() == 1
        ),
        "paired_resnet_present_in_but_main_tables": bool(
            but_mean_table["model"].eq("Matched 1D ResNet (paired seeds)").sum()
            == 1
            and but_exact_table["model"].eq(
                "Matched 1D ResNet (paired seeds)"
            ).sum()
            == 1
            and not any(
                but_mean_table["model"].astype(str).str.contains("Legacy")
            )
            and not any(
                but_exact_table["model"].astype(str).str.contains("Legacy")
            )
        ),
        "but_current_main_table_models": set(but_main_mean_table["model"])
        == set(but_main_exact_table["model"])
        == {
            "Global 7-SQI RBF-SVM",
            "Global 7-SQI LM-MLP",
            "Local-window SQI",
            "Matched 1D ResNet (paired seeds)",
            "Corrected Full E31",
        },
        "ascii_report_contract": report_text.isascii(),
        "seta_uniform_operating_point": seta["baselines"]["operating_point_contract"]["primary"].startswith(
            "poor-positive validation maximum balanced accuracy"
        ),
        "seta_five_model_main_table": set(seta_table["model"]) == {
            "Full E31",
            "Plain CNN",
            "Matched 1D ResNet",
            "Selected-five RBF-SVM",
            "84-SQI LM-MLP",
        },
        "seta_required_metrics_present": not seta_table.isna().any().any(),
        "but_required_metrics_present": not but_exact_table.isna().any().any(),
        "but_ablation_complete": bool(
            ablation and ablation.get("status") == "passed"
        ),
        "direct_three_class_head": bool(
            ablation
            and ablation.get("training_contract", {})
            .get("decision_head", "")
            .startswith("direct three-class")
        ),
        "but_corrected_e31_schedule_complete": schedule_complete,
        "but_corrected_e31_hash_contract": schedule_hash_contract,
        "but_corrected_e31_seed_contract": schedule_seed_contract,
        "but_corrected_e31_test_blind_contract": schedule_test_blind_contract,
        "seta_architecture_complete": seta_arch_complete,
        "seta_architecture_hash_contract": seta_arch_hash_contract,
        "seta_architecture_seed_contract": seta_arch_seed_contract,
        "seta_architecture_test_blind_contract": seta_arch_test_blind_contract,
        "seta_architecture_parameter_contract": seta_arch_parameter_contract,
        "seta_remaining_statistics_complete": seta_stats_complete,
        "seta_remaining_statistics_hash_contract": seta_stats_hash_contract,
        "seta_remaining_statistics_row_alignment": seta_stats_row_contract,
        "seta_remaining_statistics_bootstrap_2000": seta_stats_bootstrap_contract,
        "but_paired_statistics_complete": but_paired_complete,
        "but_paired_statistics_hash_contract": but_paired_hash_contract,
        "but_paired_statistics_row_alignment": but_paired_row_contract,
        "but_paired_statistics_bootstrap_2000": but_paired_bootstrap_contract,
        "but_optimizer_sensitivity_complete": optimizer_sensitivity_complete,
        "but_optimizer_sensitivity_hash_contract": optimizer_sensitivity_hash_contract,
        "but_optimizer_sensitivity_gate_failed": optimizer_sensitivity_gate_contract,
        "but_optimizer_sensitivity_current_model_unchanged": bool(
            "The gate failed, so the frozen warmup-cosine Full E31 remains unchanged."
            in report_text
        ),
        "but_dropout_sensitivity_complete": dropout_sensitivity_complete,
        "but_dropout_sensitivity_hash_contract": dropout_sensitivity_hash_contract,
        "but_dropout_sensitivity_gate_failed": dropout_sensitivity_gate_contract,
        "but_dropout_sensitivity_current_model_unchanged": bool(
            "The current frozen actual-dropout-0.08 Full E31 remains unchanged."
            in report_text
        ),
        "but_counterfactual_complete": counterfactual_complete,
        "but_counterfactual_hash_contract": counterfactual_hash_contract,
        "but_counterfactual_data_contract": counterfactual_data_contract,
        "but_counterfactual_claim_is_bounded": all(
            text in report_text
            for text in (
                "support local waveform sensitivity",
                "only 13/30 windows across 11 subjects",
                "No general reset-spike mechanism claim is made.",
            )
        ),
        "but_counterfactual_figure_active": active_figures
        == [str(counterfactual.get("figure", {}).get("png"))],
        "seta_weighted_ensemble_complete": seta_weighted_complete,
        "seta_weighted_ensemble_two_stage_hash_contract": seta_weighted_hash_contract,
        "seta_weighted_ensemble_validation_only_selection": seta_weighted_selection_contract,
        "seta_weighted_ensemble_test_ineligible": seta_weighted_test_contract,
        "seta_weighted_ensemble_equal_weight_unchanged": bool(
            "The formal equal-weight E31 ensemble is therefore unchanged."
            in report_text
        ),
        "active_sources_are_current_tables": all(
            Path(path).exists() for path in active_sources.values()
        ),
        "obsolete_model_figures_not_active": all(
            "fig_M19_but_corrected_local_noise_counterfactual" in path
            for path in chart_map["active_model_figures"]
        ),
    }
    if not ablation or ablation.get("status") != "passed":
        acceptance_status = "pending_ablation"
    elif not schedule_complete:
        acceptance_status = "pending_corrected_e31_schedule"
    elif not seta_arch_complete:
        acceptance_status = "pending_seta_architecture"
    elif not seta_stats_complete or not but_paired_complete:
        acceptance_status = "pending_paired_statistics"
    elif not optimizer_sensitivity_complete:
        acceptance_status = "pending_optimizer_sensitivity"
    elif not dropout_sensitivity_complete:
        acceptance_status = "pending_dropout_sensitivity"
    elif not counterfactual_complete:
        acceptance_status = "pending_counterfactual"
    elif not seta_weighted_complete:
        acceptance_status = "pending_seta_weighted_ensemble"
    else:
        acceptance_status = "passed" if all(acceptance_checks.values()) else "failed"
    acceptance = {
        "status": acceptance_status,
        "but_corrected_e31_schedule_status": "passed"
        if schedule_complete
        else "pending",
        "seta_architecture_status": "passed" if seta_arch_complete else "pending",
        "seta_remaining_statistics_status": "passed"
        if seta_stats_complete
        else "pending",
        "but_paired_statistics_status": "passed"
        if but_paired_complete
        else "pending",
        "but_optimizer_sensitivity_status": optimizer_sensitivity.get(
            "status", "pending"
        ),
        "but_dropout_sensitivity_status": dropout_sensitivity.get(
            "status", "pending"
        ),
        "but_counterfactual_status": "passed"
        if counterfactual_complete
        else "pending",
        "seta_weighted_ensemble_status": "gate_failed"
        if seta_weighted_complete
        else "pending",
        "checks": acceptance_checks,
    }
    write_json(paths.reports / "chapter4_revision_report_acceptance.json", acceptance)
    return {
        "step": "revision-report",
        "report": str(report_path),
        "results": str(result_json),
        "acceptance": acceptance,
    }


def run(paths: Paths) -> dict[str, Any]:
    return _run_clean_report(paths)
    ensure_dirs(paths)
    smc = _read_json(paths.out / "revision_v2" / "seta" / "smc" / "summary.json")
    audit = _audit_results(paths)
    but = _read_json(paths.out / "revision_v2" / "but" / "summary.json")
    seta = _read_json(paths.out / "revision_v2" / "seta" / "model_summary.json")
    ledger = _regression_ledger(paths, but, seta)
    ledger_path = paths.tables / "chapter4_revision_regression_ledger.csv"
    ledger.to_csv(ledger_path, index=False)
    for row in ledger.loc[ledger["delta"].lt(0)].to_dict(orient="records") if not ledger.empty else []:
        print(f"[{row['status']}] {row['dataset']} {row.get('model', '')} {row['metric']}: delta={row['delta']:.4f}", flush=True)
    figures = [p for p in (_smc_figure(paths), _but_figure(paths, but), _audit_figure(paths, audit)) if p]
    frozen = {
        "generated_on": run_date(),
        "git_commit": git_commit(),
        "smc": smc,
        "seta_independent_audit": audit,
        "seta": seta,
        "but": but,
        "regression_ledger": ledger.to_dict(orient="records"),
        "figures": [str(path.resolve()) for path in figures],
    }
    result_json = paths.reports / "chapter4_revision_results.json"
    write_json(result_json, frozen)
    write_json(
        paths.reports / "chapter4_revision_chart_map.json",
        {
            "fig_R1_smc_convergence": {
                "conclusion": "The adaptive particle system reaches its frozen target while exposing energy, ESS, and any resampling rather than treating computational settings as scientific hyperparameters.",
                "archetype": "quantitative validation chart",
                "review_risk": "A one-step schedule or no resampling must be reported as observed, not embellished.",
                "source_data": str(paths.source_data / "fig_R1_smc_convergence.csv"),
            },
            "fig_R2_but_subject_grouped_models": {
                "conclusion": "Fixed subject-grouped holdout performance distinguishes the value of local SQI and learned waveform models under leakage-safe evaluation.",
                "archetype": "quantitative comparison chart",
                "review_risk": "Only three test subjects are available and pooled windows are dominated by long records; use the subject-cluster intervals and per-subject table.",
                "source_data": str(paths.source_data / "fig_R2_but_subject_grouped_models.csv"),
            },
            "fig_R3_seta_independent_audit": {
                "conclusion": "Revised SMC does not improve independent raw-waveform or 84-SQI similarity relative to a constraint-matched random draw.",
                "archetype": "quantitative validation chart",
                "review_risk": "C2ST and delta MMD are lower-is-better; the fixed synthetic arm is included as a historical construction comparator, not an optimized baseline.",
                "source_data": str(paths.source_data / "fig_R3_seta_independent_audit.csv"),
            },
        },
    )
    lines = [
        "# Chapter 4 Revision Experiments",
        "",
        "## Technical summary",
        "",
    ]
    if smc:
        final = smc.get("final", {})
        lines += [
            f"The revised selector completed {smc.get('cross_audit_runs', 0)} anchor--audit selection runs. "
            f"Its frozen full-data selection used {_fmt(final.get('source_counts', {}).get('seta_native_morph', 0))} native-derived samples "
            f"out of 383, under the pre-specified 35% cap.",
            "",
        ]
    else:
        lines += ["The SMC queue has not yet produced its frozen summary.", ""]
    if audit:
        raw = {row["construction"]: row for row in audit.get("raw_waveform", [])}
        sqi = {row["construction"]: row for row in audit.get("sqi84", [])}
        if "random" in raw and "smc" in raw and "random" in sqi and "smc" in sqi:
            lines += [
                f"Independent audit did not show a clear advantage for revised SMC over the constraint-matched random draw. "
                f"Raw-waveform C2ST AUC was {_fmt(raw['smc'].get('c2st_auc_mean'))} for SMC versus {_fmt(raw['random'].get('c2st_auc_mean'))} for random; "
                f"84-SQI C2ST AUC was {_fmt(sqi['smc'].get('c2st_auc_mean'))} versus {_fmt(sqi['random'].get('c2st_auc_mean'))}. "
                "Because lower C2ST separability is preferable, both point estimates slightly favor random; this negative result is retained.",
                "",
            ]
    if but:
        g = but.get("global_sqi", {})
        local = but.get("local_sqi", {})
        lines += [
            f"Under the fixed subject-grouped holdout, global single-lead SQI achieved accuracy {_fmt(g.get('accuracy'))}, "
            f"macro-F1 {_fmt(g.get('macro_f1'))}, and bad recall {_fmt(g.get('bad_recall'))}. "
            f"The local-window SQI baseline achieved accuracy {_fmt(local.get('accuracy'))}, macro-F1 {_fmt(local.get('macro_f1'))}, "
            f"and bad recall {_fmt(local.get('bad_recall'))}. These values must not be compared as if they used the old window-level test protocol.",
            "",
            "The local baseline aggregates pSQI, sSQI, kSQI, fSQI, and basSQI over four 2.5 s windows using min/median/max/IQR. "
            "Detector-agreement iSQI/bSQI were excluded locally because their short-window QRS detections were undefined or unstable; the global baseline retains all seven SQIs.",
            "",
            "The original deep-model sampler was excluded from formal comparison because record-ID balancing assigned 80.6% expected mass to generated rows. "
            "The corrected sampler selects class uniformly, then donor subject uniformly within class, and preserves the train-derived native/generated ratio inside each class-subject cell; additional class weights are disabled. "
            "Because this correction was designed after inspecting the first holdout result, corrected BUT test results remain post-hoc exploratory.",
            "",
        ]
        seed_rows = []
        for model, result in but.get("deep_models", {}).items():
            stats = result.get("mean_sd", {})
            seed_rows.append(
                {
                    "model": {"cnn": "1D ResNet", "full": "Full E31", "class_only": "Class-only E31", "raw_only": "Raw-only E31"}.get(model, model),
                    "accuracy (mean +/- SD)": f"{_fmt(stats.get('accuracy', {}).get('mean'))} +/- {_fmt(stats.get('accuracy', {}).get('sd'))}",
                    "macro-F1 (mean +/- SD)": f"{_fmt(stats.get('macro_f1', {}).get('mean'))} +/- {_fmt(stats.get('macro_f1', {}).get('sd'))}",
                    "balanced accuracy (mean +/- SD)": f"{_fmt(stats.get('balanced_accuracy', {}).get('mean'))} +/- {_fmt(stats.get('balanced_accuracy', {}).get('sd'))}",
                }
            )
        if seed_rows:
            lines += ["Deep-model test metrics across the three frozen training seeds are:", "", pd.DataFrame(seed_rows).to_markdown(index=False), ""]
        main_rows = []
        all_but = {"Global SQI": g, "Local SQI": local}
        all_but.update({{"cnn": "1D ResNet", "full": "Full E31", "class_only": "Class-only E31", "raw_only": "Raw-only E31"}.get(name, name): value for name, value in but.get("deep_models", {}).items()})
        for name, value in all_but.items():
            main_rows.append(
                {
                    "model": name,
                    "accuracy": value.get("accuracy"),
                    "macro-F1": value.get("macro_f1"),
                    "balanced accuracy": value.get("balanced_accuracy"),
                    "good recall": value.get("good_recall"),
                    "medium recall": value.get("medium_recall"),
                    "bad recall": value.get("bad_recall"),
                    "confusion [good,medium,bad]": json.dumps(value.get("confusion")),
                }
            )
        lines += ["## BUT fixed subject-grouped holdout results", "", pd.DataFrame(main_rows).to_markdown(index=False, floatfmt=".4f"), ""]
    if seta and seta.get("model_comparison"):
        seta_rows = pd.DataFrame(seta["model_comparison"])
        keep = [c for c in ("construction", "model", "seeds", "accuracy", "balanced_accuracy", "acceptable_recall", "poor_recall", "poor_auc", "poor_auprc", "confusion") if c in seta_rows]
        lines += ["## Set-A exploratory test results", "", seta_rows[keep].to_markdown(index=False, floatfmt=".4f"), ""]
    if audit:
        audit_rows = []
        for space, values in audit.items():
            for value in values:
                audit_rows.append({"audit space": space, **value})
        lines += ["## Independent SMC audit", "", pd.DataFrame(audit_rows).to_markdown(index=False, floatfmt=".4f"), ""]
    lines += [
        "## Evidence and regression flags",
        "",
    ]
    if ledger.empty:
        lines += ["No directly comparable revised model result is available yet.", ""]
    else:
        lines += [ledger.to_markdown(index=False, floatfmt=".4f"), ""]
    lines += [
        "Every negative delta is retained. BUT comparisons against the historical v116 test are labelled "
        "`historical_noncomparable` because the old result did not hold subjects out.",
        "",
        "## Scope, data, and metric definitions",
        "",
        "Set-A uses the existing exploratory held-out records. Thresholds are selected on validation only. "
        "BUT uses one frozen 9/3/3 train/validation/test assignment of the 15 subject IDs derived from the first three record-id digits. "
        "All recordings and windows from a subject remain together; generated samples may only follow a training donor, while validation and test are native-only.",
        "",
        "## Revised SMC method",
        "",
        r"The selection energy is $E=D_\mu/b_\mu+D_\sigma/b_\sigma+D_Q/b_Q$, where each denominator is the median of 500 paired native-poor bootstrap distances. "
        "The 35% native-derived limit is a pre-specified anti-collapse constraint, not an estimated optimum.",
        "",
    ]
    if smc:
        deviations = []
        for item in smc.get("cross_audit", []):
            if item.get("desired_support_quotas") != item.get("support_quotas"):
                deviations.append((item.get("fold"), item.get("desired_support_quotas"), item.get("support_quotas")))
        if deviations:
            fold, desired, feasible = deviations[0]
            lines += [
                f"The exact support-bin target was infeasible under the donor/patient uniqueness and native cap. "
                f"For fold {fold}, the desired counts were `{desired}` and the nearest feasible counts were `{feasible}`. "
                "This deviation is reported rather than silently relaxing the source constraints.",
                "",
            ]
    lines += [
        "## E31 decision head correction",
        "",
        r"For BUT QDB, the final E31 implementation computes $\bar q=J^{-1}\sum_{j=1}^{J}q_j$, "
        r"then $z=f_{\mathrm{cls}}(\bar q)$ and $P(y=c)=\exp(z_c)/\sum_{k=1}^{3}\exp(z_k)$. "
        "It is a direct three-class softmax, not a hierarchical poor/non-poor head.",
        "",
        "## Failure and rescue records",
        "",
    ]
    attempts = but.get("engineering_attempts", []) if but else []
    rescue_rows = []
    for path in sorted((paths.out / "revision_v2" / "seta" / "arms").glob("*/waveform_seed*/validation_only_rescue.json")):
        rescue_rows.append({"run": str(path.parent.relative_to(paths.out / "revision_v2" / "seta")), **json.loads(path.read_text(encoding="utf-8"))})
    if attempts:
        lines += [pd.DataFrame(attempts).to_markdown(index=False), ""]
    lines += [
        "No BUT formal run required an OOM, non-finite-loss, or 10-to-15-epoch validation rescue."
        if not but or not but.get("validation_only_rescues")
        else pd.DataFrame(but["validation_only_rescues"]).to_markdown(index=False),
        "",
        pd.DataFrame(rescue_rows).to_markdown(index=False) if rescue_rows else "No Set-A validation-only rescue was triggered.",
        "",
        "## Limitations and robustness",
        "",
        "Set-A remains exploratory because the held-out records informed earlier development. BUT contains only three fixed test subjects and a few long recordings contribute most windows, so pooled metrics are accompanied by per-subject and subject-cluster summaries.",
        "",
        "## Recommended next steps",
        "",
        "Use only the frozen JSON behind this report when updating thesis tables and captions. Preserve any material regression instead of selecting a seed or threshold from test performance.",
        "",
        "## Further questions",
        "",
        "The main remaining question is how stable the model ordering would be in a larger external cohort; the present fixed test split contains only three subjects.",
        "",
    ]
    report_path = paths.reports / "chapter4_revision_experiment_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {"step": "revision-report", "report": str(report_path), "results": str(result_json), "ledger": str(ledger_path), "figures": [str(p) for p in figures]}
