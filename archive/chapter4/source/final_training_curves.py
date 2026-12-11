from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .final_figures_but import FigurePaths, _panel, _save_figure, _style, _write_manifest


BUT_MODELS = {
    "resnet": ("Matched ResNet", "#D55E00"),
    "class_only": ("Class-only Conformer", "#009E73"),
    "full": ("Full Conformer", "#0072B2"),
    "raw_only": ("Raw-only Conformer", "#7A5195"),
}
BUT_ALL_MODELS = [
    ("svm", "Global 7-SQI SVM", "#666666", "deterministic"),
    ("mlp", "Global 7-SQI LM-MLP", "#8C6D31", "deterministic"),
    ("local", "Local SQI", "#E6AB02", "deterministic"),
    ("resnet", *BUT_MODELS["resnet"], "stochastic"),
    ("class_only", *BUT_MODELS["class_only"], "stochastic"),
    ("full", *BUT_MODELS["full"], "stochastic"),
    ("raw_only", *BUT_MODELS["raw_only"], "stochastic"),
]
SETA_MODELS = {
    "plain_cnn": ("Plain CNN", "#8F8F8F"),
    "resnet": ("Matched ResNet", "#42949E"),
    "full": ("Full Conformer", "#B64342"),
}
SEEDS_BUT = (20260882, 20260883, 20260884)
SEEDS_SETA = (20260876, 20260877, 20260878)


def _seed(path: Path) -> int:
    match = re.search(r"seed(\d+)", str(path))
    if not match:
        raise ValueError(f"seed not found in {path}")
    return int(match.group(1))


def _but_best_epoch(frame: pd.DataFrame) -> int:
    return int(
        frame.sort_values(["val_balanced_accuracy", "epoch"], ascending=[False, True]).iloc[0]["epoch"]
    )


def _seta_best_epoch(frame: pd.DataFrame) -> int:
    eligible = frame.loc[frame["val_acc"].ge(0.75)]
    if eligible.empty:
        eligible = frame
    return int(
        eligible.sort_values(
            ["val_macro_f1", "val_acc", "val_auc", "epoch"],
            ascending=[False, False, False, True],
        ).iloc[0]["epoch"]
    )


def _seta_checkpoint_metric_so_far(frame: pd.DataFrame) -> pd.Series:
    ordered = frame.sort_values("epoch")
    values = []
    for epoch in ordered["epoch"]:
        prefix = ordered.loc[ordered["epoch"].le(epoch)]
        best_epoch = _seta_best_epoch(prefix)
        values.append(float(prefix.loc[prefix["epoch"].eq(best_epoch), "val_macro_f1"].iloc[0]))
    return pd.Series(values, index=ordered.index).reindex(frame.index)


def _but_locations(paths: FigurePaths) -> dict[str, Callable[[int], Path]]:
    return {
        "resnet": lambda seed: paths.model
        / "conformer_tuning_v1"
        / "paired_seeded_resnet"
        / "class_subject_donor_sampler"
        / "cnn"
        / f"fold0_seed{seed}",
        "class_only": lambda seed: paths.model
        / "seed_aligned"
        / "models"
        / "class_subject_donor_sampler"
        / "class_only"
        / f"fold0_seed{seed}",
        "full": lambda seed: paths.but
        / "e31_suite_tune"
        / "validation_schedule"
        / "warmup2_cosine_1p5e4"
        / "class_subject_donor_sampler"
        / "full"
        / f"fold0_seed{seed}",
        "raw_only": lambda seed: paths.model
        / "seed_aligned"
        / "models"
        / "class_subject_donor_sampler"
        / "raw_full_aux"
        / f"fold0_seed{seed}",
    }


def _load_but(paths: FigurePaths) -> tuple[pd.DataFrame, list[Path]]:
    """Load validation logs/checkpoints directly; never touch test predictions."""
    rows: list[pd.DataFrame] = []
    inputs: list[Path] = []
    for key, (label, _) in BUT_MODELS.items():
        for seed in SEEDS_BUT:
            model_root = _but_locations(paths)[key](seed)
            log_path = model_root / "train_log.csv"
            checkpoint_path = model_root / "ckpt_best.pt"
            if not log_path.exists() or not checkpoint_path.exists():
                raise FileNotFoundError(log_path if not log_path.exists() else checkpoint_path)
            frame = pd.read_csv(log_path)
            required = {"epoch", "train_loss", "val_loss", "val_balanced_accuracy"}
            if not required.issubset(frame):
                raise ValueError(f"{log_path}: missing {sorted(required - set(frame))}")
            best_epoch = _but_best_epoch(frame)
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if int(checkpoint["best_epoch"]) != best_epoch:
                raise ValueError(f"{label} seed {seed}: checkpoint epoch mismatch")
            frame = frame.assign(
                dataset="BUT QDB",
                model=label,
                model_key=key,
                seed=seed,
                checkpoint_epoch=best_epoch,
                is_checkpoint=frame["epoch"].astype(int).eq(best_epoch),
            )
            rows.append(frame)
            inputs.extend([log_path, checkpoint_path])
    data = pd.concat(rows, ignore_index=True)
    if len(data) != 140:
        raise ValueError(f"BUT training-curve contract expected 140 epoch rows, got {len(data)}")
    data["active_seed_count"] = data.groupby(["model", "epoch"])["seed"].transform("nunique")
    return data, inputs


def _seta_locations(paths: FigurePaths) -> dict[str, Callable[[int], Path]]:
    root = paths.frozen / "revision_v2" / "seta" / "frozen_exact30_models"
    return {
        "plain_cnn": lambda seed: root
        / "architecture_diagnostic"
        / f"plain_cnn_seed{seed}"
        / "models"
        / "plain_cnn",
        "resnet": lambda seed: root
        / "architecture_diagnostic"
        / f"resnet_seed{seed}"
        / "models"
        / "resnet",
        "full": lambda seed: root / f"waveform_seed{seed}" / "models" / "e31_leadwise_shared",
    }


def _load_seta(paths: FigurePaths) -> tuple[pd.DataFrame, list[Path]]:
    """Load validation histories/run manifests only; metrics/test files are out of scope."""
    rows: list[pd.DataFrame] = []
    inputs: list[Path] = []
    for key, (label, _) in SETA_MODELS.items():
        for seed in SEEDS_SETA:
            model_root = _seta_locations(paths)[key](seed)
            log_path = model_root / "history.csv"
            manifest_path = model_root.parents[1] / "run_manifest.json"
            frame = pd.read_csv(log_path)
            required = {"epoch", "train_loss", "val_loss", "val_macro_f1", "val_acc", "val_auc"}
            if not required.issubset(frame):
                raise ValueError(f"{log_path}: missing {sorted(required - set(frame))}")
            best_epoch = _seta_best_epoch(frame)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            frozen_best = manifest.get("best_epoch")
            if frozen_best is None:
                frozen_best = manifest["training_checkpoint_contract"]["best_epoch"]
            if best_epoch != int(frozen_best):
                raise ValueError(f"{label} seed {seed}: checkpoint epoch mismatch")
            frame["train_loss_relative"] = frame["train_loss"] / float(frame.iloc[0]["train_loss"])
            frame["checkpoint_macro_f1_so_far"] = _seta_checkpoint_metric_so_far(frame)
            frame = frame.assign(
                dataset="Set-A",
                model=label,
                model_key=key,
                seed=seed,
                checkpoint_epoch=best_epoch,
                is_checkpoint=frame["epoch"].astype(int).eq(best_epoch),
            )
            rows.append(frame)
            inputs.extend([log_path, manifest_path])
    data = pd.concat(rows, ignore_index=True)
    if len(data) != 90:
        raise ValueError(f"Set-A training-curve contract expected 90 epoch rows, got {len(data)}")
    data["active_seed_count"] = data.groupby(["model", "epoch"])["seed"].transform("nunique")
    return data, inputs


def _but_validation_summary(
    paths: FigurePaths, deep: pd.DataFrame
) -> tuple[pd.DataFrame, list[Path]]:
    baseline_path = paths.model / "models" / "baselines" / "baseline_summary.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    rows = [
        {
            "dataset": "BUT QDB",
            "model_key": "svm",
            "model": "Global 7-SQI SVM",
            "replicate_type": "deterministic",
            "seed": pd.NA,
            "validation_metric": baseline["global_7sqi_rbf_svm"]["validation"]["balanced_accuracy"],
        },
        {
            "dataset": "BUT QDB",
            "model_key": "mlp",
            "model": "Global 7-SQI LM-MLP",
            "replicate_type": "deterministic",
            "seed": pd.NA,
            "validation_metric": baseline["global_7sqi_lm_mlp"]["validation"]["balanced_accuracy"],
        },
    ]

    atlas_path = paths.model / "split" / "fold0" / "original_region_atlas.csv"
    feature_path = paths.but / "cache" / "local_sqi_all_rows.parquet"
    atlas = pd.read_csv(atlas_path, low_memory=False)
    features = pd.read_parquet(feature_path)
    columns = [name for name in features if "__" in name]
    frame = atlas.merge(features, on=["idx", "record_id"], how="inner", suffixes=("", "_feature"))
    train = frame["split"].eq("train").to_numpy()
    validation = frame["split"].eq("val").to_numpy()
    y = frame["class_name"].map({"good": 0, "medium": 1, "bad": 2}).to_numpy(dtype=int)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SVC(C=1.0, gamma=0.14, kernel="rbf", probability=True, class_weight=None, random_state=0),
    )
    model.fit(frame.loc[train, columns].to_numpy(float), y[train])
    raw = model.predict_proba(frame.loc[validation, columns].to_numpy(float))
    probabilities = np.zeros((int(validation.sum()), 3), dtype=float)
    probabilities[:, model[-1].classes_.astype(int)] = raw
    rows.append(
        {
            "dataset": "BUT QDB",
            "model_key": "local",
            "model": "Local SQI",
            "replicate_type": "deterministic",
            "seed": pd.NA,
            "validation_metric": balanced_accuracy_score(y[validation], probabilities.argmax(axis=1)),
        }
    )

    for row in deep.loc[deep["is_checkpoint"]].itertuples(index=False):
        rows.append(
            {
                "dataset": "BUT QDB",
                "model_key": row.model_key,
                "model": row.model,
                "replicate_type": "stochastic",
                "seed": int(row.seed),
                "validation_metric": float(row.val_balanced_accuracy),
            }
        )
    result = pd.DataFrame(rows)
    result["metric_name"] = "validation balanced accuracy"
    result["scope"] = "validation only"
    result["seed"] = result["seed"].astype("Int64")
    return result, [baseline_path, atlas_path, feature_path]


def _mean_curve(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    return (
        frame.groupby("epoch")[value]
        .agg(mean="mean", sd=lambda values: values.std(ddof=1), n="count")
        .reset_index()
    )


def _curve_panel(
    axis: plt.Axes,
    data: pd.DataFrame,
    models: dict[str, tuple[str, str]],
    value: str,
    ylabel: str,
    *,
    log_scale: bool = False,
    show_checkpoints: bool = False,
) -> None:
    for key, (label, color) in models.items():
        part = data.loc[data["model_key"].eq(key)]
        for _, seed_frame in part.groupby("seed"):
            seed_frame = seed_frame.sort_values("epoch")
            axis.plot(
                seed_frame["epoch"], seed_frame[value], color=color, lw=0.7, alpha=0.28, zorder=1
            )
            if show_checkpoints:
                checkpoint = seed_frame.loc[seed_frame["is_checkpoint"]]
                axis.scatter(
                    checkpoint["epoch"],
                    checkpoint[value],
                    s=17,
                    facecolor="white",
                    edgecolor=color,
                    linewidth=0.9,
                    zorder=4,
                )
        curve = _mean_curve(part, value)
        common = curve.loc[curve["n"].eq(3)]
        axis.plot(common["epoch"], common["mean"], color=color, lw=1.65, label=label, zorder=3)
        axis.fill_between(
            common["epoch"].to_numpy(float),
            np.maximum((common["mean"] - common["sd"]).to_numpy(float), 1.0e-6),
            (common["mean"] + common["sd"]).to_numpy(float),
            color=color,
            alpha=0.075,
            linewidth=0,
            zorder=0,
        )
    axis.set_xlim(0.7, float(data["epoch"].max()) + 0.35)
    axis.set_ylabel(ylabel)
    axis.set_xlabel("Epoch")
    if log_scale:
        axis.set_yscale("log")
    else:
        values = data[value].to_numpy(float)
        pad = max(0.015, 0.08 * float(np.nanmax(values) - np.nanmin(values)))
        axis.set_ylim(max(0.0, float(np.nanmin(values)) - pad), min(1.005, float(np.nanmax(values)) + pad))
    axis.grid(axis="y", color="#E6E6E6", lw=0.45)
    axis.tick_params(direction="out", length=2.5)


def _summary_panel(
    axis: plt.Axes,
    summary: pd.DataFrame,
    models: list[tuple[str, str, str, str]],
    metric_label: str,
) -> None:
    positions = np.arange(len(models))[::-1]
    for position, (key, label, color, replicate_type) in zip(positions, models):
        part = summary.loc[summary["model_key"].eq(key)]
        values = part["validation_metric"].to_numpy(float)
        if replicate_type == "deterministic":
            axis.scatter(values[0], position, marker="s", s=27, color=color, edgecolor="white", linewidth=0.55, zorder=4)
        else:
            offsets = np.linspace(-0.09, 0.09, len(values))
            axis.scatter(values, position + offsets, s=14, color=color, alpha=0.55, edgecolor="white", linewidth=0.35, zorder=3)
            mean = float(values.mean())
            sd = float(values.std(ddof=1))
            axis.errorbar(
                mean,
                position,
                xerr=sd,
                fmt="D",
                ms=4.2,
                mfc=color,
                mec="white",
                mew=0.55,
                ecolor=color,
                elinewidth=1.1,
                capsize=2.2,
                zorder=5,
            )
    axis.set_yticks(positions, [label for _, label, _, _ in models])
    values = summary["validation_metric"].to_numpy(float)
    span = max(float(values.max() - values.min()), 0.04)
    axis.set_xlim(max(0.0, float(values.min()) - 0.12 * span), min(1.005, float(values.max()) + 0.12 * span))
    axis.set_xlabel(metric_label)
    axis.grid(axis="x", color="#E6E6E6", lw=0.45)
    axis.tick_params(direction="out", length=2.5)
    split_after = sum(1 for *_, kind in models if kind == "deterministic")
    if 0 < split_after < len(models):
        axis.axhline(len(models) - split_after - 0.5, color="#BDBDBD", lw=0.65, zorder=0)


def _render(
    paths: FigurePaths,
    data: pd.DataFrame,
    summary: pd.DataFrame,
    inputs: list[Path],
    models: dict[str, tuple[str, str]],
    all_models: list[tuple[str, str, str, str]],
    metric: str,
    metric_label: str,
    summary_metric_label: str,
    figure_id: str,
    dataset: str,
    checkpoint_rule: str,
) -> dict[str, Any]:
    data_path = paths.source_data / f"{figure_id}.csv"
    checkpoint_path = paths.source_data / f"{figure_id}_checkpoints.csv"
    summary_path = paths.source_data / f"{figure_id}_validation_summary.csv"
    data.to_csv(data_path, index=False)
    data.loc[data["is_checkpoint"], ["dataset", "model", "seed", "checkpoint_epoch", metric]].to_csv(
        checkpoint_path, index=False
    )
    summary.to_csv(summary_path, index=False)

    _style()
    fig = plt.figure(figsize=(7.2, 4.55))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.92], hspace=0.52, wspace=0.30)
    hero = fig.add_subplot(grid[0, 0])
    loss_axis = fig.add_subplot(grid[0, 1])
    comparison = fig.add_subplot(grid[1, :])
    _curve_panel(hero, data, models, metric, metric_label, show_checkpoints=True)
    _panel(hero, "a")
    _curve_panel(loss_axis, data, models, "val_loss", "Validation loss", log_scale=True)
    _panel(loss_axis, "b")
    _summary_panel(comparison, summary, all_models, summary_metric_label)
    _panel(comparison, "c")

    handles, labels = hero.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=len(models),
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        handlelength=1.8,
        columnspacing=0.9,
    )
    fig.text(0.105, 0.962, dataset, ha="left", va="top", fontsize=7.6, fontweight="bold")
    fig.text(
        0.105,
        0.015,
        "a,b: thin lines, individual seeds; thick line and band, mean ± sample SD (n=3); open circles, frozen checkpoints.  c: squares, deterministic references; circles, seeds; diamonds, mean ± SD.",
        ha="left",
        va="bottom",
        fontsize=5.8,
        color="#4D4D4D",
    )
    fig.subplots_adjust(left=0.20, right=0.985, top=0.86, bottom=0.12)
    outputs = _save_figure(fig, paths.figures / figure_id)
    manifest = _write_manifest(
        paths,
        figure_id,
        inputs,
        [data_path, checkpoint_path, summary_path],
        outputs,
        {
            "core_conclusion": f"{dataset} neural models have traceable validation dynamics, while every manuscript model is represented by genuine validation-only evidence.",
            "archetype": "quantitative grid with validation-summary hero",
            "metric": metric_label,
            "summary_metric": summary_metric_label,
            "spread": "individual seeds plus mean and sample SD across three frozen seeds; deterministic models are single references without fabricated intervals",
            "checkpoint_rule": checkpoint_rule,
            "loss_scope": "validation classification loss only",
            "test_values_consumed": "none: no test predictions, labels, losses, or metrics enter any panel",
        },
        generator="chapter4_evidence.final_training_curves",
    )
    return {
        "outputs": outputs,
        "sources": [data_path, checkpoint_path, summary_path],
        "manifest": manifest,
    }


def _render_seta(
    paths: FigurePaths,
    data: pd.DataFrame,
    inputs: list[Path],
) -> dict[str, Any]:
    figure_id = "fig_T2_seta_training_dynamics"
    data_path = paths.source_data / f"{figure_id}.csv"
    checkpoint_path = paths.source_data / f"{figure_id}_checkpoints.csv"
    data.to_csv(data_path, index=False)
    data.loc[
        data["is_checkpoint"],
        ["dataset", "model", "seed", "checkpoint_epoch", "val_macro_f1", "val_acc", "val_auc"],
    ].to_csv(checkpoint_path, index=False)

    _style()
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 4.05), sharex=True)
    row_order = ("plain_cnn", "resnet", "full")
    for row, key in enumerate(row_order):
        label, color = SETA_MODELS[key]
        part = data.loc[data["model_key"].eq(key)]
        left, right = axes[row]
        for _, seed_frame in part.groupby("seed"):
            seed_frame = seed_frame.sort_values("epoch")
            left.plot(
                seed_frame["epoch"],
                seed_frame["train_loss_relative"],
                color=color,
                lw=0.75,
                alpha=0.30,
            )
            right.plot(
                seed_frame["epoch"],
                seed_frame["checkpoint_macro_f1_so_far"],
                color=color,
                lw=0.75,
                alpha=0.30,
            )
            checkpoint = seed_frame.loc[seed_frame["is_checkpoint"]]
            right.scatter(
                checkpoint["epoch"],
                checkpoint["checkpoint_macro_f1_so_far"],
                s=17,
                facecolor="white",
                edgecolor=color,
                linewidth=0.9,
                zorder=4,
            )
        for axis, value in (
            (left, "train_loss_relative"),
            (right, "checkpoint_macro_f1_so_far"),
        ):
            mean = part.groupby("epoch")[value].mean()
            axis.plot(mean.index, mean.to_numpy(), color=color, lw=1.75, zorder=3)
            axis.grid(axis="y", color="#E6E6E6", lw=0.45)
            axis.tick_params(direction="out", length=2.5)
        left.axhline(1.0, color="#AFAFAF", lw=0.65, ls=(0, (2, 2)), zorder=0)
        left.set_ylim(0.64, 1.04)
        right.set_ylim(0.83, 0.915)
        left.text(
            0.01,
            0.08,
            label,
            transform=left.transAxes,
            ha="left",
            va="bottom",
            color=color,
            fontsize=6.5,
            fontweight="bold",
        )
    axes[0, 0].set_title("Training objective / epoch-1 value", pad=6)
    axes[0, 1].set_title("Best-so-far validation macro-F1", pad=6)
    _panel(axes[0, 0], "a")
    _panel(axes[0, 1], "b")
    axes[-1, 0].set_xlabel("Epoch")
    axes[-1, 1].set_xlabel("Epoch")
    fig.text(
        0.105,
        0.025,
        "Thin lines, individual seeds; thick lines, mean; circles, frozen checkpoints. Objectives are normalized within seed; the first point follows 46 optimizer updates.",
        ha="left",
        va="bottom",
        fontsize=5.8,
        color="#4D4D4D",
    )
    fig.subplots_adjust(left=0.105, right=0.985, top=0.90, bottom=0.15, hspace=0.18, wspace=0.23)
    outputs = _save_figure(fig, paths.figures / figure_id)
    manifest = _write_manifest(
        paths,
        figure_id,
        inputs,
        [data_path, checkpoint_path],
        outputs,
        {
            "core_conclusion": "All three Set-A neural models genuinely optimize; the Full Conformer has the largest relative objective reduction, while validation checkpoint quality improves early and then plateaus.",
            "archetype": "faceted quantitative grid",
            "training_objective": "each seed is divided by its own epoch-1 objective because the model objectives are not identical in composition",
            "first_observation": "epoch 1 follows 46 optimizer updates; epoch 0 was not logged and is not fabricated",
            "validation_curve": "at each epoch t, select the best eligible epoch among 1..t using the frozen checkpoint rule and plot that row's fixed-threshold validation macro-F1",
            "seed_display": "all three seed traces plus their arithmetic mean; no smoothing and no fabricated intervals",
            "checkpoint_rule": "validation accuracy >= 0.75, then fixed-threshold macro-F1, accuracy, and ROC-AUC; earliest epoch breaks ties",
            "test_values_consumed": "none",
        },
        generator="chapter4_evidence.final_training_curves",
    )
    return {"outputs": outputs, "sources": [data_path, checkpoint_path], "manifest": manifest}


def build(workspace: Path = Path.cwd()) -> dict[str, Any]:
    paths = FigurePaths.from_workspace(workspace)
    but, but_inputs = _load_but(paths)
    but_summary, but_summary_inputs = _but_validation_summary(paths, but)
    seta, seta_inputs = _load_seta(paths)
    return {
        "but": _render(
            paths,
            but,
            but_summary,
            but_inputs + but_summary_inputs,
            BUT_MODELS,
            BUT_ALL_MODELS,
            "val_balanced_accuracy",
            "Validation balanced accuracy",
            "Validation balanced accuracy",
            "fig_T1_but_training_dynamics",
            "BUT QDB",
            "maximum validation balanced accuracy; earliest epoch breaks ties",
        ),
        "seta": _render_seta(paths, seta, seta_inputs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render frozen Chapter 4 validation dynamics")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = build(args.workspace)
    print(json.dumps({key: str(value["manifest"]) for key, value in result.items()}, indent=2))


if __name__ == "__main__":
    main()
