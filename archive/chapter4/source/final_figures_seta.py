from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from .common import FROZEN_OUT, figure_export_path
from .figures import _plot_d3_distribution_axes


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["legend.frameon"] = False
plt.rcParams["xtick.major.width"] = 0.8
plt.rcParams["ytick.major.width"] = 0.8


SEEDS = (20260876, 20260877, 20260878)
MODEL_ORDER = ("SVM", "LM-MLP", "Plain CNN", "ResNet", "Full Conformer")
MODEL_DISPLAY = {
    "SVM": "Selected-five SVM",
    "LM-MLP": "84-SQI LM-MLP",
    "Plain CNN": "Plain CNN",
    "ResNet": "Matched ResNet",
    "Full Conformer": "Full Conformer",
}
COLORS = {
    "SVM": "#484878",
    "LM-MLP": "#7884B4",
    "Plain CNN": "#8F8F8F",
    "ResNet": "#42949E",
    "Full Conformer": "#B64342",
    "Native poor": "#484878",
    "SMC": "#42949E",
    "Fixed synthetic": "#D9A62E",
    "Matched random": "#7884B4",
    "Fixed EM/MA": "#D9A62E",
    "Native reference": "#767676",
}


def _paths(root: Path) -> dict[str, Path]:
    revision = root / "revision_v2" / "seta"
    exact = revision / "frozen_exact30_models"
    audit = revision / "smc_exact30_anchor_repair" / "audit"
    return {
        "root": root,
        "figures": root / "figures",
        "source": root / "figures" / "source_data",
        "results": root / "reports" / "chapter4_revision_results.json",
        "exact": exact,
        "exact_sqi": exact / "sqi",
        "fixed_sqi": revision / "arms" / "fixed_synthetic" / "sqi",
        "selector_summary": revision / "smc_exact30_anchor_repair" / "summary.json",
        "random_selection": revision / "smc_exact30_anchor_repair" / "final_random_selection.csv",
        "smc_selection": revision / "smc_exact30_anchor_repair" / "final_smc_selection.csv",
        "candidate_pool": revision / "smc_anchor_repair" / "final_candidate_pool.csv",
        "master_sqi": revision / "smc_anchor_repair" / "sqi84_master",
        "fixed_manifest": revision / "arms" / "fixed_synthetic" / "sqi" / "revision_fixed_manifest.json",
        "audit_raw": audit / "seta_revision_cross_audit_raw.csv",
        "audit_sqi": audit / "seta_revision_cross_audit_84sqi.csv",
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_hash(value: np.ndarray) -> str:
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(f"{value.dtype}:{value.shape}".encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _save_figure(fig: plt.Figure, base: Path, *, pad_inches: float = 0.03) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for fmt in ("png", "svg", "pdf", "tiff"):
        path = figure_export_path(base, fmt)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.stem}.tmp.{fmt}")
        options: dict[str, Any] = {
            "format": fmt,
            "bbox_inches": "tight",
            "pad_inches": pad_inches,
            "facecolor": "white",
        }
        if fmt == "png":
            options["dpi"] = 300
        elif fmt == "tiff":
            options["dpi"] = 600
        if fmt == "tiff":
            options["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(tmp, **options)
        os.replace(tmp, path)
        outputs.append(path)
    plt.close(fig)
    return outputs


def _panel(ax: plt.Axes, label: str) -> None:
    ax.text(-0.13, 1.04, label, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def _manifest(
    path: Path,
    *,
    figure: str,
    inputs: list[Path],
    source_data: list[Path],
    outputs: list[Path],
    contract: dict[str, Any],
    fit: dict[str, Any] | None = None,
) -> None:
    module = Path(__file__)
    _atomic_json(
        path,
        {
            "status": "passed",
            "figure": figure,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "generator": str(module.resolve()),
            "generator_sha256": _sha256(module),
            "contract": contract,
            "inputs": {str(value.resolve()): _sha256(value) for value in inputs},
            "source_data": {str(value.resolve()): _sha256(value) for value in source_data},
            "fit": fit,
            "outputs": {str(value.resolve()): _sha256(value) for value in outputs},
        },
    )


def _audit_table(paths: dict[str, Path]) -> pd.DataFrame:
    frames = []
    for space, path in (("Raw waveform", paths["audit_raw"]), ("84-SQI", paths["audit_sqi"])):
        raw = pd.read_csv(path)
        metrics = [
            metric
            for metric in (
                "c2st_auc",
                "rbf_mmd",
                "swd",
                "delta_mmd",
                "quality_transfer_auc",
                "poor_recall_at_audit_sp95",
                "audit_acceptable_specificity",
            )
            if metric in raw
        ]
        for construction, group in raw.groupby("construction", sort=False):
            row: dict[str, Any] = {"data_space": space, "construction": construction, "runs": len(group)}
            for metric in metrics:
                row[f"{metric}_mean"] = float(group[metric].mean())
                row[f"{metric}_sd"] = float(group[metric].std(ddof=1))
            frames.append(row)
    return pd.DataFrame(frames)


def _figure16(paths: dict[str, Path], workspace_hash: str) -> dict[str, Any]:
    original_source = (
        paths["root"].parent
        / "chapter4_evidence"
        / "figures"
        / "source_data"
        / "fig_D3_seta_ours_vs_paper_em_ma_pca.csv"
    )
    pca_source = pd.read_csv(original_source, dtype={"record_id": str})
    expected = {
        ("ours", "original acceptable"),
        ("ours", "original unacceptable"),
        ("ours", "synthesis"),
        ("paper", "original acceptable"),
        ("paper", "original unacceptable"),
        ("paper", "paper EM"),
        ("paper", "paper MA"),
    }
    if set(map(tuple, pca_source[["panel", "group"]].drop_duplicates().to_numpy())) != expected:
        raise RuntimeError("Figure 16 original a/b source contract changed")
    explained_variance_ratio = np.asarray([0.569, 0.108], dtype=float)
    pca_path = paths["source"] / "fig_D3_seta_ours_vs_paper_em_ma_pca.csv"
    count_path = paths["source"] / "fig_D3_seta_ours_vs_paper_em_ma_counts.csv"
    audit_path = paths["source"] / "fig_D3_seta_raw_sqi84_c2st.csv"
    shutil.copy2(original_source, pca_path)
    _write_csv(count_path, pca_source.groupby(["panel", "group"], sort=False).size().rename("n").reset_index())
    audit_table = _audit_table(paths)
    _write_csv(audit_path, audit_table)
    table8 = paths["source"] / "table_8_seta_construction_audit.csv"
    raw_audit = audit_table.loc[audit_table["data_space"].eq("Raw waveform")].set_index("construction")
    sqi_audit = audit_table.loc[audit_table["data_space"].eq("84-SQI")].set_index("construction")
    construction_order = ("native_imbalanced", "fixed_synthetic", "random", "revised_smc_exact30")

    table8_frame = pd.DataFrame(
        [
            {
                "construction": construction,
                "runs": int(raw_audit.loc[construction, "runs"]),
                "raw_c2st_mean": float(raw_audit.loc[construction, "c2st_auc_mean"]),
                "raw_c2st_sd": float(raw_audit.loc[construction, "c2st_auc_sd"]),
                "sqi84_c2st_mean": float(sqi_audit.loc[construction, "c2st_auc_mean"]),
                "sqi84_c2st_sd": float(sqi_audit.loc[construction, "c2st_auc_sd"]),
                "raw_delta_mmd_mean": float(raw_audit.loc[construction, "delta_mmd_mean"]),
                "raw_delta_mmd_sd": float(raw_audit.loc[construction, "delta_mmd_sd"]),
                "transfer_auc_mean": float(sqi_audit.loc[construction, "quality_transfer_auc_mean"]),
                "transfer_auc_sd": float(sqi_audit.loc[construction, "quality_transfer_auc_sd"]),
                "recall_sp95_mean": float(sqi_audit.loc[construction, "poor_recall_at_audit_sp95_mean"]),
                "recall_sp95_sd": float(sqi_audit.loc[construction, "poor_recall_at_audit_sp95_sd"]),
            }
            for construction in construction_order
        ]
    )
    _write_csv(table8, table8_frame)

    pca_colors = {
        "original acceptable": "#4c78a8",
        "original unacceptable": "#c44e52",
        "synthesis": "#66a61e",
        "paper EM": "#e6ab02",
        "paper MA": "#8da0cb",
    }
    fig = plt.figure(figsize=(7.2, 5.0), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=(1.0, 0.48), hspace=0.18)
    pca_grid = grid[0].subgridspec(1, 2, wspace=0.12)
    axes = [
        fig.add_subplot(pca_grid[0, 0]),
        fig.add_subplot(pca_grid[0, 1]),
        fig.add_subplot(grid[1, 0]),
    ]
    axes[1].sharex(axes[0])
    axes[1].sharey(axes[0])
    axes[1].tick_params(labelleft=False)
    _plot_d3_distribution_axes(
        axes[:2],
        pca_source,
        panels=("ours", "paper"),
        colors=pca_colors,
        labels={
            "original acceptable": "Native acceptable",
            "original unacceptable": "Native poor",
            "synthesis": "SMC",
            "paper EM": "Fixed EM",
            "paper MA": "Fixed MA",
        },
        explained_variance_ratio=explained_variance_ratio,
    )

    order = ("native_imbalanced", "fixed_synthetic", "revised_smc_exact30")
    display_labels = {
        "native_imbalanced": "Native reference",
        "fixed_synthetic": "Fixed synthetic",
        "random": "Matched random",
        "revised_smc_exact30": "SMC",
    }
    axis = axes[2]
    x = np.arange(len(order))
    for offset, space, marker, color in (
        (-0.10, "Raw waveform", "o", "#606060"),
        (0.10, "84-SQI", "D", "#42949E"),
    ):
        data = audit_table.loc[audit_table["data_space"].eq(space)].set_index("construction")
        means = data.loc[list(order), "c2st_auc_mean"].to_numpy(float)
        sds = data.loc[list(order), "c2st_auc_sd"].to_numpy(float)
        axis.errorbar(x + offset, means, yerr=sds, fmt=marker, ms=4.0, capsize=2.0, color=color, ecolor=color, lw=0.9, label=space)
    axis.axhline(0.5, color="#606060", ls="--", lw=0.8)
    axis.set_ylim(0.45, 1.025)
    axis.set_xticks(x, [display_labels[value] for value in order], rotation=22, ha="right")
    axis.set_ylabel("C2ST ROC-AUC (lower is closer)")
    axis.set_title("Independent audit", fontsize=8)
    axis.grid(axis="y", color="#E5E5E5", lw=0.5)
    axis.legend(fontsize=6, loc="upper right")
    _panel(axis, "c")
    base = paths["figures"] / "fig_D3_seta_ours_vs_paper_em_ma_distribution"
    outputs = _save_figure(fig, base, pad_inches=0.1)
    fit_contract = {
        "method": "unchanged pre-revision a/b coordinates: record84_norm, nan/inf to zero, StandardScaler/PCA fitted on all 998 native records",
        "feature_count": 84,
        "native_fit_n": 998,
        "explained_variance_ratio": explained_variance_ratio.tolist(),
        "original_pca_source": str(original_source.resolve()),
        "original_pca_source_sha256": _sha256(original_source),
    }
    manifest_path = paths["source"] / "fig_D3_seta_ours_vs_paper_em_ma_distribution_manifest.json"
    _manifest(
        manifest_path,
        figure="Figure 16 / fig_D3 Set-A final construction distribution",
        inputs=[
            Path(_plot_d3_distribution_axes.__code__.co_filename),
            original_source, paths["results"], paths["audit_raw"], paths["audit_sqi"],
        ],
        source_data=[pca_path, count_path, audit_path, table8],
        outputs=outputs,
        contract={"workspace_hash": workspace_hash, "display_sampling_seed": 0, "pca_renderer": "canonical renderer shared with figures.py::_fig_d3_seta_ours_vs_paper", "pca_panels": "a/b are byte-source-equivalent to the pre-revision PCA data and keep their original groups, coordinates, scaling and legends", "audit": "panel c uses 2-fold strict anchor-only raw/84-SQI C2ST; matched random remains tabular control only", "layout": "original full-width a/b PCA row retained; compact audit panel below"},
        fit=fit_contract,
    )
    return {"outputs": outputs, "manifest": manifest_path, "table8": table8}


def _model_bundle(paths: dict[str, Path], results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    seta = results["model_results"]["seta"]
    arch = results["seta_architecture_diagnostic"]["summary"]
    baseline = seta["baselines"]
    arch_runs = pd.DataFrame(arch["runs"])
    arch_ensembles = {row["model"]: row for row in arch["probability_ensembles"]}
    bundle: dict[str, dict[str, Any]] = {}
    for label, key in (("SVM", "rbf_svm"), ("LM-MLP", "lm_mlp")):
        row = baseline[key]
        bundle[label] = {"runs": [row], "ensemble": row, "deterministic": True, "threshold": row["threshold"], "sp95_threshold": row["sp95_threshold"]}
    e31_runs = seta["e31"]["runs"]
    bundle["Full Conformer"] = {"runs": e31_runs, "ensemble": seta["e31"]["probability_ensemble"], "deterministic": False, "threshold": seta["e31"]["probability_ensemble"]["threshold"], "sp95_threshold": seta["e31"]["probability_ensemble"]["sp95_threshold"]}
    for label, key in (("Plain CNN", "plain_cnn"), ("ResNet", "resnet")):
        bundle[label] = {"runs": arch_runs.loc[arch_runs["model"].eq(key)].to_dict(orient="records"), "ensemble": arch_ensembles[key], "deterministic": False, "threshold": arch_ensembles[key]["threshold"], "sp95_threshold": arch_ensembles[key]["sp95_threshold"]}
    return bundle


METRICS = {
    "Accuracy": "accuracy",
    "Balanced accuracy": "balanced_accuracy",
    "ROC-AUC": "poor_auc",
    "PR-AUC": "poor_auprc",
    "Acceptable recall": "acceptable_recall",
    "Poor recall": "poor_recall",
}


def _performance_tables(paths: dict[str, Path], results: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    bundle = _model_bundle(paths, results)
    long_rows, table_rows = [], []
    for model in MODEL_ORDER:
        value = bundle[model]
        runs = pd.DataFrame(value["runs"])
        ensemble = value["ensemble"]
        table: dict[str, Any] = {
            "model": model,
            "result_scope": "deterministic" if value["deterministic"] else "3-seed probability ensemble",
            "n_seeds": 1 if value["deterministic"] else 3,
            "primary_validation_threshold": value["threshold"],
            "sp95_validation_threshold": value["sp95_threshold"],
            "poor_recall_at_sp95": ensemble["poor_recall_at_sp95"],
            "exact_counts": json.dumps(ensemble["confusion"], separators=(",", ":")),
        }
        for display, key in METRICS.items():
            mean = float(runs[key].mean())
            sd = float(runs[key].std(ddof=1)) if len(runs) > 1 else np.nan
            reported = float(ensemble[key])
            long_rows.append({"model": model, "metric": display, "metric_key": key, "seed_mean": mean, "seed_sd": sd, "reported_value": reported, "result_scope": table["result_scope"], "n_seeds": table["n_seeds"], "deterministic": value["deterministic"]})
            table[key] = reported
            table[f"{key}_seed_mean"] = mean if not value["deterministic"] else np.nan
            table[f"{key}_seed_sd"] = sd
        table_rows.append(table)
    return pd.DataFrame(long_rows), pd.DataFrame(table_rows), bundle


def _figure18(paths: dict[str, Path], results: dict[str, Any], workspace_hash: str) -> dict[str, Any]:
    source, table10, bundle = _performance_tables(paths, results)
    perf_path = paths["source"] / "fig_M1_seta_model_performance.csv"
    recall_path = paths["source"] / "fig_M1_seta_model_recalls.csv"
    confusion_path = paths["source"] / "fig_M1_seta_model_confusions.csv"
    table10_path = paths["source"] / "table_10_seta_model_comparison.csv"
    _write_csv(perf_path, source)
    _write_csv(recall_path, source.loc[source["metric"].isin(["Acceptable recall", "Poor recall"])] )
    _write_csv(confusion_path, table10[["model", "result_scope", "exact_counts"]])
    _write_csv(table10_path, table10)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.35))
    panels = (
        (axes[0], ("Accuracy", "Balanced accuracy"), (0.68, 1.01), "Overall performance"),
        (axes[1], ("Acceptable recall", "Poor recall"), (0.40, 1.01), "Class recall"),
        (axes[2], ("ROC-AUC", "PR-AUC"), (0.64, 1.01), "Threshold-free ranking"),
    )
    offsets = np.linspace(-0.24, 0.24, len(MODEL_ORDER))
    for ax, metrics, ylim, title in panels:
        x = np.arange(len(metrics))
        for offset, model in zip(offsets, MODEL_ORDER):
            part = source.loc[source["model"].eq(model)].set_index("metric")
            means = part.loc[list(metrics), "seed_mean"].to_numpy(float)
            sds = part.loc[list(metrics), "seed_sd"].to_numpy(float)
            reported = part.loc[list(metrics), "reported_value"].to_numpy(float)
            deterministic = bool(part["deterministic"].iloc[0])
            if deterministic:
                ax.plot(
                    x + offset,
                    reported,
                    marker="s",
                    ms=4.2,
                    lw=0,
                    color=COLORS[model],
                    label=MODEL_DISPLAY[model],
                )
            else:
                ax.errorbar(
                    x + offset,
                    means,
                    yerr=sds,
                    fmt="o",
                    ms=4.0,
                    capsize=2.0,
                    elinewidth=0.9,
                    color=COLORS[model],
                    label=MODEL_DISPLAY[model],
                )
                ax.plot(x + offset, reported, marker="D", ms=3.2, mfc="white", mec=COLORS[model], mew=0.9, lw=0)
        ax.set_xticks(x, metrics, rotation=18, ha="right")
        ax.set_ylim(*ylim)
        ax.set_ylabel("Score")
        ax.set_title(title, fontsize=8)
        ax.grid(axis="y", color="#E5E5E5", lw=0.5)
    for ax, label in zip(axes, "abc"):
        _panel(ax, label)
    handles = [
        Line2D(
            [0],
            [0],
            marker="s" if model in {"SVM", "LM-MLP"} else "o",
            color=COLORS[model],
            lw=0,
            ms=4.5,
            label=MODEL_DISPLAY[model],
        )
        for model in MODEL_ORDER
    ]
    handles.extend([Line2D([0], [0], marker="D", mfc="white", mec="#333333", color="none", ms=3.5, label="Deep probability ensemble"), Line2D([0], [0], color="#333333", marker="o", lw=0.8, ms=3.5, label="Deep seed mean +/- SD")])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, fontsize=6.2)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.72, wspace=0.34)
    outputs = _save_figure(fig, paths["figures"] / "fig_M1_seta_model_performance")
    prediction_inputs = _prediction_files(paths)
    manifest_path = paths["source"] / "fig_M1_seta_model_performance_manifest.json"
    _manifest(
        manifest_path,
        figure="Figure 18 / fig_M1 Set-A five-model comparison",
        inputs=[paths["results"], *prediction_inputs],
        source_data=[perf_path, recall_path, confusion_path, table10_path],
        outputs=outputs,
        contract={"workspace_hash": workspace_hash, "test_n": 149, "deep_seeds": list(SEEDS), "error_bars": "sample SD across three seeds; deterministic baselines have no error bars", "diamonds": "three-seed probability ensemble"},
    )
    return {"outputs": outputs, "manifest": manifest_path, "table10": table10_path}


def _prediction_files(paths: dict[str, Path]) -> list[Path]:
    exact = paths["exact"]
    files = [
        exact / "rbf_svm_selected5" / "test_predictions.csv",
        exact / "lm_mlp_84" / "unified_operating_point_test_predictions.csv",
        exact / "e31_ensemble_test_predictions.csv",
    ]
    files.extend(exact / f"waveform_seed{seed}" / "models" / "e31_leadwise_shared" / "predictions.csv" for seed in SEEDS)
    for model in ("plain_cnn", "resnet"):
        files.extend(exact / "architecture_diagnostic" / f"{model}_seed{seed}" / "models" / model / "predictions.csv" for seed in SEEDS)
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError("missing final Set-A prediction(s): " + ", ".join(missing))
    return files


def _roc_inputs(paths: dict[str, Path], results: dict[str, Any]) -> tuple[np.ndarray, dict[str, dict[str, Any]]]:
    exact = paths["exact"]
    protocol = pd.read_csv(exact / "waveform_base" / "data" / "protocol_gapfill.csv", dtype={"record_id": str})
    test = protocol.loc[protocol["split"].eq("test")]
    canonical_ids = test["record_id"].astype(str).to_numpy()
    y = test["y"].astype(int).eq(0).astype(int).to_numpy()
    sqi_protocol = pd.read_csv(exact / "sqi" / "protocol.csv", dtype={"record_id": str, "orig_record_id": str})
    id_map = dict(zip(sqi_protocol["record_id"], sqi_protocol["orig_record_id"]))
    bundle = _model_bundle(paths, results)
    result: dict[str, dict[str, Any]] = {}

    def read_test(path: Path, *, map_ids: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        frame = pd.read_csv(path, dtype={"record_id": str})
        if "split" in frame:
            frame = frame.loc[frame["split"].eq("test")]
        ids = frame["record_id"].map(id_map).fillna(frame["record_id"]).astype(str).to_numpy() if map_ids else frame["record_id"].astype(str).to_numpy()
        labels = frame["y_poor"].astype(int).to_numpy() if "y_poor" in frame else frame["y"].astype(int).eq(0).astype(int).to_numpy()
        scores = frame["poor_score"].to_numpy(float) if "poor_score" in frame else 1.0 - frame["prob_acceptable"].to_numpy(float)
        if not np.array_equal(ids, canonical_ids) or not np.array_equal(labels, y):
            raise RuntimeError(f"Set-A prediction row mismatch: {path}")
        return ids, labels, scores

    for model, rel in (("SVM", "rbf_svm_selected5/test_predictions.csv"), ("LM-MLP", "lm_mlp_84/unified_operating_point_test_predictions.csv")):
        _, _, score = read_test(exact / rel, map_ids=True)
        result[model] = {"score": score, "seed_scores": {}, "threshold": bundle[model]["threshold"], "scope": "deterministic"}
    _, _, score = read_test(exact / "e31_ensemble_test_predictions.csv")
    e31_seeds = {}
    for seed in SEEDS:
        _, _, seed_score = read_test(exact / f"waveform_seed{seed}" / "models" / "e31_leadwise_shared" / "predictions.csv")
        e31_seeds[seed] = seed_score
    result["Full Conformer"] = {"score": score, "seed_scores": e31_seeds, "threshold": bundle["Full Conformer"]["threshold"], "scope": "3-seed probability ensemble"}
    for label, key in (("Plain CNN", "plain_cnn"), ("ResNet", "resnet")):
        seed_scores = {}
        for seed in SEEDS:
            _, _, seed_score = read_test(exact / "architecture_diagnostic" / f"{key}_seed{seed}" / "models" / key / "predictions.csv")
            seed_scores[seed] = seed_score
        result[label] = {"score": np.mean(list(seed_scores.values()), axis=0), "seed_scores": seed_scores, "threshold": bundle[label]["threshold"], "scope": "3-seed probability ensemble"}
    return y, result


def _curve_rows(y: np.ndarray, model: str, scope: str, score: np.ndarray, seed: int | None) -> list[dict[str, Any]]:
    rows = []
    fpr, tpr, thresholds = roc_curve(y, score)
    for x, value, threshold in zip(fpr, tpr, thresholds):
        rows.append({"model": model, "estimand": scope, "seed": seed, "curve": "ROC", "x": x, "y": value, "threshold": threshold if np.isfinite(threshold) else np.nan})
    precision, recall, thresholds = precision_recall_curve(y, score)
    thresholds = np.append(thresholds, np.nan)
    for x, value, threshold in zip(recall, precision, thresholds):
        rows.append({"model": model, "estimand": scope, "seed": seed, "curve": "PR", "x": x, "y": value, "threshold": threshold})
    return rows


def _figure_roc_pr(paths: dict[str, Path], results: dict[str, Any], workspace_hash: str) -> dict[str, Any]:
    y, inputs = _roc_inputs(paths, results)
    curve_rows, summary_rows, point_rows = [], [], []
    for model in MODEL_ORDER:
        value = inputs[model]
        for seed, score in value["seed_scores"].items():
            curve_rows.extend(_curve_rows(y, model, "seed", score, seed))
        score = value["score"]
        curve_rows.extend(_curve_rows(y, model, value["scope"], score, None))
        auc, auprc = roc_auc_score(y, score), average_precision_score(y, score)
        pred = score >= value["threshold"]
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        fpr, recall = fp / (fp + tn), tp / (tp + fn)
        precision = tp / (tp + fp) if tp + fp else 1.0
        point_rows.extend([
            {"model": model, "curve": "ROC", "validation_threshold": value["threshold"], "x": fpr, "y": recall, "tn": tn, "fp": fp, "fn": fn, "tp": tp},
            {"model": model, "curve": "PR", "validation_threshold": value["threshold"], "x": recall, "y": precision, "tn": tn, "fp": fp, "fn": fn, "tp": tp},
        ])
        seed_auc = [roc_auc_score(y, score) for score in value["seed_scores"].values()]
        seed_auprc = [average_precision_score(y, score) for score in value["seed_scores"].values()]
        summary_rows.append({"model": model, "result_scope": value["scope"], "n": len(y), "poor_n": int(y.sum()), "validation_threshold": value["threshold"], "ROC-AUC": auc, "PR-AUC": auprc, "seed_ROC-AUC_mean": np.mean(seed_auc) if seed_auc else np.nan, "seed_ROC-AUC_sd": np.std(seed_auc, ddof=1) if len(seed_auc) > 1 else np.nan, "seed_PR-AUC_mean": np.mean(seed_auprc) if seed_auprc else np.nan, "seed_PR-AUC_sd": np.std(seed_auprc, ddof=1) if len(seed_auprc) > 1 else np.nan})
    curves = pd.DataFrame(curve_rows)
    summary = pd.DataFrame(summary_rows)
    points = pd.DataFrame(point_rows)
    curve_path = paths["source"] / "fig_M20_seta_roc_pr_curves.csv"
    summary_path = paths["source"] / "fig_M20_seta_roc_pr_summary.csv"
    point_path = paths["source"] / "fig_M20_seta_roc_pr_operating_points.csv"
    _write_csv(curve_path, curves)
    _write_csv(summary_path, summary)
    _write_csv(point_path, points)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), constrained_layout=True)
    for ax, curve, xlabel, ylabel in ((axes[0], "ROC", "False-positive rate", "True-positive rate"), (axes[1], "PR", "Recall", "Precision")):
        for model in MODEL_ORDER:
            seed_data = curves.loc[curves["model"].eq(model) & curves["curve"].eq(curve) & curves["estimand"].eq("seed")]
            for _, part in seed_data.groupby("seed"):
                ax.plot(part["x"], part["y"], color=COLORS[model], lw=0.65, alpha=0.18)
            main = curves.loc[curves["model"].eq(model) & curves["curve"].eq(curve) & ~curves["estimand"].eq("seed")]
            metric = summary.set_index("model").loc[model, "ROC-AUC" if curve == "ROC" else "PR-AUC"]
            ax.plot(
                main["x"],
                main["y"],
                color=COLORS[model],
                lw=1.8,
                label=f"{MODEL_DISPLAY[model]} ({metric:.3f})",
            )
            point = points.loc[points["model"].eq(model) & points["curve"].eq(curve)].iloc[0]
            ax.plot(point["x"], point["y"], marker="o", ms=4.0, mfc="white", mec=COLORS[model], mew=1.0)
        if curve == "ROC":
            ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#A8A8A8")
        else:
            ax.axhline(float(y.mean()), ls="--", lw=0.8, color="#A8A8A8", label=f"Prevalence ({y.mean():.3f})")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(color="#ECECEC", lw=0.45)
        ax.legend(fontsize=6.0, loc="lower right" if curve == "ROC" else "lower left")
    _panel(axes[0], "a")
    _panel(axes[1], "b")
    axes[0].set_title("Poor-positive ROC", fontsize=8)
    axes[1].set_title("Poor-positive precision–recall", fontsize=8)
    outputs = _save_figure(fig, paths["figures"] / "fig_M20_seta_roc_pr_curves")
    manifest_path = paths["source"] / "fig_M20_seta_roc_pr_curves_manifest.json"
    _manifest(
        manifest_path,
        figure="fig_M20 Set-A five-model ROC and precision-recall curves",
        inputs=[paths["results"], *(_prediction_files(paths))],
        source_data=[curve_path, summary_path, point_path],
        outputs=outputs,
        contract={"workspace_hash": workspace_hash, "test_n": 149, "poor_positive_n": 33, "primary_curves": "deterministic SVM/MLP and three-seed probability ensembles", "faint_curves": "individual deep-model seeds", "markers": "validation maximum-balanced-accuracy thresholds"},
        fit={"labels_sha256": _array_hash(y), "score_sha256": {model: _array_hash(value["score"]) for model, value in inputs.items()}},
    )
    return {"outputs": outputs, "manifest": manifest_path}


def build(root: Path = FROZEN_OUT) -> dict[str, Any]:
    paths = _paths(root)
    paths["figures"].mkdir(parents=True, exist_ok=True)
    paths["source"].mkdir(parents=True, exist_ok=True)
    results = json.loads(paths["results"].read_text(encoding="utf-8"))
    workspace_hash = results["model_results"]["seta"]["materialization"]["workspace_hash"]
    if workspace_hash != results["seta_architecture_diagnostic"]["summary"]["workspace_hash"]:
        raise RuntimeError("final Set-A model and architecture workspaces differ")
    built = {
        "figure16": _figure16(paths, workspace_hash),
        "figure18": _figure18(paths, results, workspace_hash),
        "roc_pr": _figure_roc_pr(paths, results, workspace_hash),
    }
    check = validate(root)
    result = {"status": "passed", "workspace_hash": workspace_hash, "built": {key: {name: [str(p) for p in value] if isinstance(value, list) else str(value) for name, value in values.items()} for key, values in built.items()}, "check": check}
    _atomic_json(paths["source"] / "final_seta_figures_manifest.json", result)
    return result


def validate(root: Path = FROZEN_OUT) -> dict[str, Any]:
    paths = _paths(root)
    figure_bases = (
        "fig_D3_seta_ours_vs_paper_em_ma_distribution",
        "fig_M1_seta_model_performance",
        "fig_M20_seta_roc_pr_curves",
    )
    files = [figure_export_path(paths["figures"] / base, fmt) for base in figure_bases for fmt in ("png", "svg", "pdf", "tiff")]
    manifests = [
        paths["source"] / "fig_D3_seta_ours_vs_paper_em_ma_distribution_manifest.json",
        paths["source"] / "fig_M1_seta_model_performance_manifest.json",
        paths["source"] / "fig_M20_seta_roc_pr_curves_manifest.json",
    ]
    table8 = pd.read_csv(paths["source"] / "table_8_seta_construction_audit.csv")
    table10 = pd.read_csv(paths["source"] / "table_10_seta_model_comparison.csv")
    roc_summary = pd.read_csv(paths["source"] / "fig_M20_seta_roc_pr_summary.csv")
    checks = {
        "all_exports_present": all(path.exists() and path.stat().st_size > 1000 for path in files),
        "manifests_passed": all(json.loads(path.read_text(encoding="utf-8"))["status"] == "passed" for path in manifests),
        "table8_four_constructions": len(table8) == 4
        and table8["construction"].tolist()
        == ["native_imbalanced", "fixed_synthetic", "random", "revised_smc_exact30"]
        and {
            f"{metric}_{stat}"
            for metric in ("raw_c2st", "sqi84_c2st", "raw_delta_mmd", "transfer_auc", "recall_sp95")
            for stat in ("mean", "sd")
        }.issubset(table8.columns),
        "table10_five_models": table10["model"].tolist() == list(MODEL_ORDER),
        "roc_five_models_149_records": roc_summary["model"].tolist() == list(MODEL_ORDER) and roc_summary["n"].eq(149).all() and roc_summary["poor_n"].eq(33).all(),
        "no_fake_deterministic_sd": table10.loc[table10["model"].isin(["SVM", "LM-MLP"]), [column for column in table10 if column.endswith("_seed_sd")]].isna().all().all(),
    }
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        raise RuntimeError(f"final Set-A figure validation failed: {checks}")
    return {"status": "passed", "checks": checks, "export_count": len(files)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=FROZEN_OUT)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(validate(args.out) if args.check_only else build(args.out), indent=2))
