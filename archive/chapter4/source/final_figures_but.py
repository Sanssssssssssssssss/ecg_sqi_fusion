from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from .common import figure_export_path
from .figures import _plot_d4_distribution_axes
from .revision_but_audit import (
    KINDS,
    SEEDS,
    SQI7,
    _candidate_type,
    _distribution_metrics,
    _read_inputs,
    _signal_path,
)


CLASS_NAMES = ("good", "medium", "bad")
CLASS_COLORS = {"good": "#4C78A8", "medium": "#E45756", "bad": "#7A5195"}
MODEL_COLORS = {
    "Global 7-SQI SVM": "#9E9E9E",
    "Global 7-SQI LM-MLP": "#66A61E",
    "Local SQI": "#E6AB02",
    "Matched 1D ResNet": "#E45756",
    "Class-only Conformer": "#72B7B2",
    "Full Conformer": "#4C78A8",
    "Raw-only Conformer": "#B279A2",
}
SHORT_MODEL = {
    "Global 7-SQI SVM": "Global\n7-SQI SVM",
    "Global 7-SQI LM-MLP": "Global\n7-SQI LM-MLP",
    "Local SQI": "Local\nSQI",
    "Matched 1D ResNet": "Matched\nResNet",
    "Class-only Conformer": "Class-only\nConformer",
    "Full Conformer": "Full\nConformer",
    "Raw-only Conformer": "Raw-only\nConformer",
}
TICK_MODEL = {model: label.replace("\n", " ") for model, label in SHORT_MODEL.items()}


@dataclass(frozen=True)
class FigurePaths:
    workspace: Path
    frozen: Path
    but: Path
    audit: Path
    model: Path
    figures: Path
    source_data: Path

    @classmethod
    def from_workspace(cls, workspace: Path) -> "FigurePaths":
        workspace = workspace.resolve()
        frozen = workspace / "outputs" / "transformer" / "supplemental" / "chapter4_evidence_frozen_final"
        but = frozen / "revision_v2" / "but"
        return cls(
            workspace=workspace,
            frozen=frozen,
            but=but,
            audit=but / "revised_smc_anchor_repair",
            model=but / "frozen_anchor_exact30_models",
            figures=frozen / "figures",
            source_data=frozen / "figures" / "source_data",
        )


@dataclass
class PredictionBundle:
    key: str
    label: str
    ensemble: pd.DataFrame
    seed_frames: list[pd.DataFrame]
    seed_paths: list[Path]
    ensemble_path: Path | None
    status: str

    @property
    def seeds(self) -> list[int]:
        values: list[int] = []
        for path in self.seed_paths:
            match = re.search(r"seed(\d+)", str(path))
            if match:
                values.append(int(match.group(1)))
        return values

    @property
    def input_paths(self) -> list[Path]:
        return ([self.ensemble_path] if self.ensemble_path is not None else []) + self.seed_paths


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "legend.fontsize": 6.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _panel(axis: plt.Axes, label: str) -> None:
    axis.text(-0.14, 1.06, label, transform=axis.transAxes, fontsize=9, fontweight="bold", va="top")


@lru_cache(maxsize=None)
def _sha256_cached(path_text: str) -> str:
    path = Path(path_text)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_cached(str(path.resolve()))


def _save_figure(fig: plt.Figure, base: Path) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix, dpi in ((".png", 300), (".svg", None), (".pdf", None), (".tiff", 600)):
        path = figure_export_path(base, suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.stem}.tmp{suffix}")
        kwargs: dict[str, Any] = {"format": suffix.lstrip("."), "bbox_inches": "tight", "facecolor": "white"}
        if dpi is not None:
            kwargs["dpi"] = dpi
        try:
            fig.savefig(tmp, **kwargs)
            for attempt in range(20):
                try:
                    tmp.replace(path)
                    break
                except PermissionError:
                    if attempt == 19:
                        raise
                    time.sleep(0.25)
        finally:
            tmp.unlink(missing_ok=True)
        outputs.append(path)
    plt.close(fig)
    return outputs


def _write_manifest(
    paths: FigurePaths,
    figure_id: str,
    inputs: Iterable[Path],
    sources: Iterable[Path],
    outputs: Iterable[Path],
    contract: dict[str, Any],
    *,
    generator: str = "chapter4_evidence.final_figures_but",
) -> Path:
    def item(path: Path, *, rows: int | None = None) -> dict[str, Any]:
        result: dict[str, Any] = {
            "path": str(path.resolve()),
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
        if rows is not None:
            result["rows"] = rows
        return result

    source_items = []
    for source in dict.fromkeys(Path(value) for value in sources):
        rows = None
        if source.suffix.lower() == ".csv":
            rows = max(sum(1 for _ in source.open("r", encoding="utf-8")) - 1, 0)
        source_items.append(item(source, rows=rows))
    payload = {
        "figure_id": figure_id,
        "generator": generator,
        "contract": contract,
        "inputs": [item(path) for path in dict.fromkeys(Path(value) for value in inputs)],
        "source_data": source_items,
        "outputs": [item(path) for path in outputs],
    }
    target = paths.source_data / f"{figure_id}_input_manifest.json"
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def _canonical_prediction(frame: pd.DataFrame, *, label: str) -> pd.DataFrame:
    required = {"idx", "record_id", "y", "p_good", "p_medium", "p_bad"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label}: missing prediction columns {sorted(missing)}")
    out = frame.copy()
    out["idx"] = pd.to_numeric(out["idx"], errors="raise").astype(int)
    out["record_id"] = out["record_id"].astype(str)
    out["y"] = pd.to_numeric(out["y"], errors="raise").astype(int)
    if out.duplicated(["idx", "record_id"]).any():
        raise ValueError(f"{label}: duplicate (idx, record_id) prediction keys")
    probability_columns = ["p_good", "p_medium", "p_bad"]
    probabilities = out[probability_columns].to_numpy(float)
    row_sum = probabilities.sum(axis=1, keepdims=True)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (row_sum <= 0).any():
        raise ValueError(f"{label}: invalid class scores")
    # The frozen LM implementation emits three independent OvR scores.  Their
    # row normalization preserves argmax decisions and pairwise log margins.
    probabilities = probabilities / row_sum
    out[probability_columns] = probabilities
    out["pred"] = probabilities.argmax(axis=1)
    out["class_name"] = np.asarray(CLASS_NAMES, dtype=object)[out["y"].to_numpy()]
    if "subject_id" not in out:
        out["subject_id"] = out["record_id"].str[:3]
    else:
        out["subject_id"] = out["subject_id"].astype(str)
    return out[["idx", "record_id", "subject_id", "class_name", "y", "p_good", "p_medium", "p_bad", "pred"]]


def _read_prediction_csv(path: Path, label: str) -> pd.DataFrame:
    return _canonical_prediction(pd.read_csv(path, dtype={"record_id": str, "subject_id": str}), label=label)


def _read_prediction_npz(path: Path, label: str) -> pd.DataFrame:
    payload = np.load(path, allow_pickle=True)
    frame = pd.DataFrame(
        {
            "idx": payload["idx"],
            "record_id": payload["record_id"].astype(str),
            "subject_id": payload["subject_id"].astype(str),
            "y": payload["y"],
            "p_good": payload["probs"][:, 0],
            "p_medium": payload["probs"][:, 1],
            "p_bad": payload["probs"][:, 2],
        }
    )
    return _canonical_prediction(frame, label=label)


def _average_seed_predictions(frames: list[pd.DataFrame], label: str) -> pd.DataFrame:
    if not frames:
        raise ValueError(f"{label}: no seed predictions")
    keys = ["idx", "record_id"]
    reference = frames[0].set_index(keys).sort_index()
    probabilities = []
    for seed_frame in frames:
        aligned = seed_frame.set_index(keys).sort_index()
        if not reference.index.equals(aligned.index) or not np.array_equal(reference["y"], aligned["y"]):
            raise ValueError(f"{label}: seed predictions are not aligned on (idx, record_id)")
        probabilities.append(aligned[["p_good", "p_medium", "p_bad"]].to_numpy(float))
    output = reference.reset_index()[["idx", "record_id", "subject_id", "class_name", "y"]]
    mean_probability = np.mean(probabilities, axis=0)
    output[["p_good", "p_medium", "p_bad"]] = mean_probability
    return _canonical_prediction(output, label=f"{label} ensemble")


def _aligned_seed_paths(paths: FigurePaths, token: str, required_seeds: tuple[int, ...]) -> list[Path]:
    matches: dict[int, Path] = {}
    for path in paths.but.rglob("test_predictions.npz"):
        text = str(path).lower()
        if "seed_aligned" not in text or token not in text:
            continue
        match = re.search(r"seed(\d+)", text)
        if match and int(match.group(1)) in required_seeds:
            matches[int(match.group(1))] = path
    return [matches[seed] for seed in required_seeds] if all(seed in matches for seed in required_seeds) else []


def _deep_bundle(
    paths: FigurePaths,
    *,
    key: str,
    label: str,
    ensemble_path: Path | None,
    seed_paths: list[Path],
    aligned_token: str | None = None,
    required_aligned_seeds: tuple[int, ...] = (20260882, 20260883, 20260884),
) -> PredictionBundle:
    status = "frozen_current"
    if aligned_token:
        aligned = _aligned_seed_paths(paths, aligned_token, required_aligned_seeds)
        if aligned:
            seed_paths = aligned
            ensemble_path = None
            status = "seed_aligned"
    seed_frames = [_read_prediction_npz(path, f"{label} seed") for path in seed_paths]
    calculated = _average_seed_predictions(seed_frames, label)
    if ensemble_path is not None and ensemble_path.exists():
        stored = _read_prediction_csv(ensemble_path, label)
        left = calculated.set_index(["idx", "record_id"]).sort_index()
        right = stored.set_index(["idx", "record_id"]).sort_index()
        if not left.index.equals(right.index) or not np.allclose(
            left[["p_good", "p_medium", "p_bad"]], right[["p_good", "p_medium", "p_bad"]], atol=2e-6
        ):
            raise ValueError(f"{label}: stored ensemble differs from the seed mean")
        ensemble = stored
        stored_path: Path | None = ensemble_path
    else:
        ensemble = calculated
        stored_path = None
    return PredictionBundle(key, label, ensemble, seed_frames, seed_paths, stored_path, status)


def _deterministic_bundle(path: Path, key: str, label: str) -> PredictionBundle:
    return PredictionBundle(key, label, _read_prediction_csv(path, label), [], [], path, "deterministic")


def _prediction_bundles(paths: FigurePaths) -> dict[str, PredictionBundle]:
    baseline = paths.model / "models" / "baselines"
    deep = paths.model / "models" / "deep"
    tune = paths.model / "conformer_tuning_v1"
    full_root = paths.but / "e31_suite_tune" / "validation_schedule" / "warmup2_cosine_1p5e4"

    def seeds(root: Path, model: str, values: Iterable[int]) -> list[Path]:
        return [root / "class_subject_donor_sampler" / model / f"fold0_seed{seed}" / "test_predictions.npz" for seed in values]

    bundles = {
        "svm": _deterministic_bundle(
            baseline / "global_7sqi_rbf_svm_test_predictions.csv", "svm", "Global 7-SQI SVM"
        ),
        "mlp": _deterministic_bundle(
            baseline / "global_7sqi_lm_mlp_test_predictions.csv", "mlp", "Global 7-SQI LM-MLP"
        ),
        "local": _deterministic_bundle(
            paths.model / "models" / "local_sqi" / "local_sqi_test_predictions.csv", "local", "Local SQI"
        ),
        "resnet": _deep_bundle(
            paths,
            key="resnet",
            label="Matched 1D ResNet",
            ensemble_path=tune / "paired_seeded_resnet" / "cnn_ensemble_predictions.csv",
            seed_paths=seeds(tune / "paired_seeded_resnet", "cnn", (20260882, 20260883, 20260884)),
        ),
        "class_only": _deep_bundle(
            paths,
            key="class_only",
            label="Class-only Conformer",
            ensemble_path=deep / "class_only_ensemble_predictions.csv",
            seed_paths=seeds(deep, "class_only", (20260876, 20260877, 20260879)),
            aligned_token="class_only",
        ),
        "full": _deep_bundle(
            paths,
            key="full",
            label="Full Conformer",
            ensemble_path=full_root / "full_ensemble_predictions.csv",
            seed_paths=seeds(full_root, "full", (20260882, 20260883, 20260884)),
        ),
        "raw_only": _deep_bundle(
            paths,
            key="raw_only",
            label="Raw-only Conformer",
            ensemble_path=deep / "raw_only_ensemble_predictions.csv",
            seed_paths=seeds(deep, "raw_only", (20260876, 20260877, 20260879)),
            aligned_token="raw_full_aux",
        ),
    }
    reference = bundles["full"].ensemble.set_index(["idx", "record_id"]).sort_index()
    for bundle in bundles.values():
        aligned = bundle.ensemble.set_index(["idx", "record_id"]).sort_index()
        if not reference.index.equals(aligned.index) or not np.array_equal(reference["y"], aligned["y"]):
            raise ValueError(f"{bundle.label}: predictions do not match the frozen 1,849-window test set")
    return bundles


def _metrics(frame: pd.DataFrame) -> dict[str, Any]:
    y = frame["y"].to_numpy(int)
    pred = frame["pred"].to_numpy(int)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    recalls = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "good_recall": float(recalls[0]),
        "medium_recall": float(recalls[1]),
        "bad_recall": float(recalls[2]),
        "confusion": cm,
    }


def _sqi_c2st_split(paths: FigurePaths) -> tuple[pd.DataFrame, list[Path]]:
    atlas, pools, selections, validation = _read_inputs(paths.audit, tuple(SEEDS))
    if validation["status"] != "valid":
        raise ValueError("final BUT anchor-repair audit inputs are not valid")
    original = atlas.loc[_candidate_type(atlas).eq("original_but")].copy()
    rows: list[dict[str, Any]] = []
    inputs: list[Path] = [paths.audit / "split" / "fold0" / "original_region_atlas.csv"]
    for class_name in ("medium", "bad"):
        anchor = original.loc[original["split"].eq("train") & original["class_name"].eq(class_name)]
        pool = pools[class_name]
        inputs.append(paths.audit / "selector" / class_name / "candidate_pool.csv")
        for seed in SEEDS:
            for kind in KINDS:
                manifest = paths.audit / "selector" / class_name / f"{kind}_s{seed}.csv"
                inputs.append(manifest)
                generated = pool.iloc[selections[(class_name, kind, seed)]]
                for split in ("val", "test"):
                    audit = original.loc[original["split"].eq(split) & original["class_name"].eq(class_name)]
                    result = _distribution_metrics(
                        anchor[list(SQI7)].to_numpy(float),
                        audit[list(SQI7)].to_numpy(float),
                        generated[list(SQI7)].to_numpy(float),
                        audit["record_id"].astype(str).str[:3].to_numpy(),
                        generated["donor_subject"].to_numpy(),
                        generated["carrier_key"].to_numpy(),
                        seed=int(seed) + (0 if split == "val" else 1009),
                        metric_repeats=1,
                        c2st_repeats=10,
                        max_rows=192,
                    )
                    rows.append(
                        {
                            "class_name": class_name,
                            "audit_split": split,
                            "construction": kind,
                            "selection_seed": int(seed),
                            "representation": "seven genuine global single-lead SQIs; anchor-train robust scaling",
                            "n_per_domain": result["n_per_domain"],
                            "c2st_auc_mean": result["c2st_auc_mean"],
                            "c2st_auc_within_seed_cv_sd": result["c2st_auc_sd"],
                        }
                    )
    return pd.DataFrame(rows), inputs


def aggregate_table9(raw_split: pd.DataFrame, sqi_split: pd.DataFrame) -> pd.DataFrame:
    """Average val/test inside a selector seed, then summarize the three frozen selector seeds."""

    def summarize(frame: pd.DataFrame, value: str, prefix: str) -> pd.DataFrame:
        filtered = frame.loc[frame["construction"].isin(KINDS)].copy()
        expected = {(class_name, kind, int(seed)) for class_name in ("medium", "bad") for kind in KINDS for seed in SEEDS}
        observed = set(map(tuple, filtered[["class_name", "construction", "selection_seed"]].drop_duplicates().to_numpy()))
        if observed != expected:
            raise ValueError(f"Table 9 {prefix}: incomplete class/construction/seed cells")
        per_seed = (
            filtered.groupby(["class_name", "construction", "selection_seed"], as_index=False)[value]
            .mean()
            .rename(columns={value: f"{prefix}_seed_val_test_mean"})
        )
        grouped = per_seed.groupby(["class_name", "construction"])[f"{prefix}_seed_val_test_mean"]
        output = grouped.agg([("mean", "mean"), ("sd", lambda values: values.std(ddof=1))]).reset_index()
        return output.rename(columns={"mean": f"{prefix}_mean", "sd": f"{prefix}_between_seed_sd"})

    table = summarize(raw_split, "c2st_auc_mean", "raw_c2st")
    for value, prefix in (("rbf_mmd_mean", "raw61_mmd"), ("swd_mean", "raw61_swd")):
        table = table.merge(summarize(raw_split, value, prefix), on=["class_name", "construction"], validate="one_to_one")
    table = table.merge(
        summarize(sqi_split, "c2st_auc_mean", "sqi7_c2st"),
        on=["class_name", "construction"],
        validate="one_to_one",
    )
    table["construction_label"] = table["construction"].map({"random": "Matched random", "smc": "SMC"})
    table["selection_seeds"] = "20260876,20260877,20260878"
    for prefix in ("raw_c2st", "sqi7_c2st", "raw61_mmd", "raw61_swd"):
        table[f"{prefix}_mean_sd"] = table.apply(
            lambda row: f"{row[f'{prefix}_mean']:.4f} +/- {row[f'{prefix}_between_seed_sd']:.4f}", axis=1
        )
    order = pd.Categorical(table["class_name"], ["medium", "bad"], ordered=True)
    construction_order = pd.Categorical(table["construction"], ["random", "smc"], ordered=True)
    return table.assign(_class=order, _construction=construction_order).sort_values(["_class", "_construction"]).drop(
        columns=["_class", "_construction"]
    ).reset_index(drop=True)


def _figure17(paths: FigurePaths) -> dict[str, Any]:
    _, _, _, validation = _read_inputs(paths.audit, tuple(SEEDS))
    if validation["status"] != "valid":
        raise ValueError("Figure 17 requires the valid final anchor-repair manifests")
    original_source = (
        paths.frozen.parent
        / "chapter4_evidence"
        / "figures"
        / "source_data"
        / "fig_D4_but_medium_bad_pca.csv"
    )
    pca_data = pd.read_csv(original_source, low_memory=False)
    if set(pca_data["domain"].astype(str)) != {"original BUT", "synthesis"}:
        raise ValueError("Figure 17 original domain contract changed")
    pca_path = paths.source_data / "fig_D4_but_medium_bad_pca.csv"
    pca_data.to_csv(pca_path, index=False)

    raw_audit_path = paths.audit / "audit" / "but_revised_smc_distribution_audit.csv"
    raw_split = pd.read_csv(raw_audit_path)
    raw_split_path = paths.source_data / "fig_D4_but_raw61_audit_split.csv"
    raw_split.to_csv(raw_split_path, index=False)
    sqi_split, sqi_inputs = _sqi_c2st_split(paths)
    sqi_split_path = paths.source_data / "fig_D4_but_sqi7_c2st_split.csv"
    sqi_split.to_csv(sqi_split_path, index=False)
    table9 = aggregate_table9(raw_split, sqi_split)
    table9_path = paths.source_data / "table_9_but_distribution_audit.csv"
    table9.to_csv(table9_path, index=False)

    base = paths.figures / "fig_D4_but_medium_bad_gapfill_distribution"
    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
        _plot_d4_distribution_axes(
            axes,
            pca_data,
            colors={"original BUT": "#2b2b2b", "synthesis": "#4c78a8"},
            labels={"original BUT": "Native BUT", "synthesis": "SMC"},
        )
        fig.tight_layout()
        output_paths = _save_figure(fig, base)

    input_paths = [
        original_source,
        Path(_plot_d4_distribution_axes.__code__.co_filename),
        raw_audit_path,
        paths.audit / "audit" / "input_validation.json",
        *sqi_inputs,
    ]
    manifest = _write_manifest(
        paths,
        "fig_D4_but_medium_bad_gapfill_distribution",
        input_paths,
        [pca_path, raw_split_path, sqi_split_path, table9_path],
        output_paths,
        {
            "panels": "unchanged pre-revision medium/bad geometry; Native BUT versus SMC",
            "representation": "unchanged original shared 44D construction representation",
            "pca_fit": "unchanged original robust scaler/PCA fit on all original native train windows",
            "display_sampling_seed": 0,
            "asset_policy": "canonical original renderer and coordinates retained; public legend labels updated only",
            "table_9": "within selector seed average val/test, then mean +/- between-seed SD across 20260876-78",
        },
    )
    return {"outputs": output_paths, "sources": [pca_path, raw_split_path, sqi_split_path, table9_path], "manifest": manifest}


def _table11_and_sources(
    paths: FigurePaths, bundles: dict[str, PredictionBundle]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Path]]:
    metric_rows: list[dict[str, Any]] = []
    recall_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    input_paths: list[Path] = []
    for bundle in bundles.values():
        input_paths.extend(bundle.input_paths)
        ensemble_metrics = _metrics(bundle.ensemble)
        seed_metrics = [_metrics(frame) for frame in bundle.seed_frames]
        row: dict[str, Any] = {
            "model": bundle.label,
            "source_status": bundle.status,
            "deterministic": not bool(bundle.seed_frames),
            "seeds": ",".join(map(str, bundle.seeds)),
            "n_test": len(bundle.ensemble),
        }
        for metric in ("accuracy", "macro_f1", "balanced_accuracy"):
            values = np.asarray([item[metric] for item in seed_metrics], dtype=float)
            mean = float(values.mean()) if len(values) else float(ensemble_metrics[metric])
            sd = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            metric_rows.append(
                {
                    "model": bundle.label,
                    "metric": metric,
                    "mean": mean,
                    "between_seed_sd": sd,
                    "ensemble_value": float(ensemble_metrics[metric]),
                    "deterministic": not bool(bundle.seed_frames),
                    "seeds": ",".join(map(str, bundle.seeds)),
                    "source_status": bundle.status,
                }
            )
            row[f"{metric}_mean"] = mean
            row[f"{metric}_between_seed_sd"] = sd
            row[f"{metric}_ensemble"] = float(ensemble_metrics[metric])
        for class_name in CLASS_NAMES:
            ensemble_value = float(ensemble_metrics[f"{class_name}_recall"])
            values = np.asarray([item[f"{class_name}_recall"] for item in seed_metrics], dtype=float)
            mean = float(values.mean()) if len(values) else ensemble_value
            sd = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            recall_rows.append(
                {
                    "model": bundle.label,
                    "class_name": class_name,
                    "mean": mean,
                    "between_seed_sd": sd,
                    "ensemble_recall": ensemble_value,
                    "deterministic": not bool(bundle.seed_frames),
                    "seeds": ",".join(map(str, bundle.seeds)),
                    "source_status": bundle.status,
                }
            )
            row[f"{class_name}_recall_mean"] = mean
            row[f"{class_name}_recall_between_seed_sd"] = sd
            row[f"{class_name}_recall_ensemble"] = ensemble_value
        cm = np.asarray(ensemble_metrics["confusion"], dtype=int)
        row["confusion_counts"] = json.dumps(cm.tolist(), separators=(",", ":"))
        row["confusion_row_normalized"] = json.dumps(
            (cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)).round(8).tolist(), separators=(",", ":")
        )
        for true_index, true_name in enumerate(CLASS_NAMES):
            for pred_index, pred_name in enumerate(CLASS_NAMES):
                confusion_rows.append(
                    {
                        "model": bundle.label,
                        "true_class": true_name,
                        "predicted_class": pred_name,
                        "count": int(cm[true_index, pred_index]),
                        "row_rate": float(cm[true_index, pred_index] / max(cm[true_index].sum(), 1)),
                    }
                )
        table_rows.append(row)
    return pd.DataFrame(table_rows), pd.DataFrame(metric_rows), pd.DataFrame(recall_rows), pd.DataFrame(confusion_rows), input_paths


def _plot_normalized_confusion(axis: plt.Axes, matrix: np.ndarray, title: str) -> None:
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            axis.text(
                j,
                i,
                f"{matrix[i, j]}\n{100 * normalized[i, j]:.0f}%",
                ha="center",
                va="center",
                color="white" if normalized[i, j] > 0.55 else "black",
                fontsize=6.6,
            )
    axis.set_xticks(range(3), ["G", "M", "B"])
    axis.set_yticks(range(3), ["G", "M", "B"])
    axis.set_title(title, fontsize=6.2, pad=2)
    axis.tick_params(length=0, pad=1)


def _figure19(paths: FigurePaths, bundles: dict[str, PredictionBundle]) -> dict[str, Any]:
    table11, metric_data, recall_data, confusion_data, input_paths = _table11_and_sources(paths, bundles)
    table11_path = paths.source_data / "table_11_but_model_comparison.csv"
    metric_path = paths.source_data / "fig_M2_but_model_metrics.csv"
    recall_path = paths.source_data / "fig_M2_but_class_recalls.csv"
    confusion_path = paths.source_data / "fig_M2_but_confusions.csv"
    table11.to_csv(table11_path, index=False)
    metric_data.to_csv(metric_path, index=False)
    recall_data.to_csv(recall_path, index=False)
    confusion_data.to_csv(confusion_path, index=False)

    labels = [bundle.label for bundle in bundles.values()]
    x = np.arange(len(labels))
    _style()
    fig = plt.figure(figsize=(7.4, 5.25))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], wspace=0.28, hspace=0.58)
    axis_a = fig.add_subplot(grid[0, 0])
    axis_b = fig.add_subplot(grid[0, 1])
    c_grid = grid[1, :].subgridspec(1, 4, wspace=0.30)
    axes_c = [fig.add_subplot(c_grid[0, index]) for index in range(4)]

    width = 0.24
    for offset, (metric, label, color) in zip(
        (-width, 0, width),
        (("accuracy", "Accuracy", "#4C78A8"), ("macro_f1", "Macro-F1", "#F2A541"), ("balanced_accuracy", "Balanced acc.", "#72B7B2")),
    ):
        subset = metric_data.loc[metric_data["metric"].eq(metric)].set_index("model").reindex(labels)
        means = subset["mean"].to_numpy(float)
        axis_a.bar(x + offset, means, width, label=label, color=color, linewidth=0)
        stochastic = ~subset["deterministic"].to_numpy(bool)
        axis_a.errorbar(
            (x + offset)[stochastic],
            means[stochastic],
            yerr=subset.loc[stochastic, "between_seed_sd"].to_numpy(float),
            fmt="none",
            ecolor="black",
            elinewidth=0.8,
            capsize=2,
        )
    axis_a.set_xticks(x, [TICK_MODEL[label] for label in labels])
    axis_a.tick_params(axis="x", labelsize=5.0, pad=2, rotation=32)
    plt.setp(axis_a.get_xticklabels(), ha="right", rotation_mode="anchor")
    axis_a.set_ylim(0.72, 1.005)
    axis_a.set_ylabel("Metric")
    axis_a.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    _panel(axis_a, "a")

    for offset, class_name in zip((-width, 0, width), CLASS_NAMES):
        subset = recall_data.loc[recall_data["class_name"].eq(class_name)].set_index("model").reindex(labels)
        means = subset["mean"].to_numpy(float)
        axis_b.bar(x + offset, means, width, label=class_name.capitalize(), color=CLASS_COLORS[class_name])
        stochastic = ~subset["deterministic"].to_numpy(bool)
        axis_b.errorbar(
            (x + offset)[stochastic],
            means[stochastic],
            yerr=subset.loc[stochastic, "between_seed_sd"].to_numpy(float),
            fmt="none",
            ecolor="black",
            elinewidth=0.8,
            capsize=2,
        )
    axis_b.set_xticks(x, [TICK_MODEL[label] for label in labels])
    axis_b.tick_params(axis="x", labelsize=5.0, pad=2, rotation=32)
    plt.setp(axis_b.get_xticklabels(), ha="right", rotation_mode="anchor")
    axis_b.set_ylim(0.65, 1.005)
    axis_b.set_ylabel("Recall (seed mean +/- SD)")
    axis_b.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    _panel(axis_b, "b")

    for axis, key in zip(axes_c, ("mlp", "local", "resnet", "full")):
        metrics = _metrics(bundles[key].ensemble)
        _plot_normalized_confusion(axis, np.asarray(metrics["confusion"]), SHORT_MODEL[bundles[key].label].replace("\n", " "))
    for axis in axes_c:
        axis.set_xlabel("Predicted")
    axes_c[0].set_ylabel("True")
    _panel(axes_c[0], "c")
    output_paths = _save_figure(fig, paths.figures / "fig_M2_but_model_comparison")
    manifest = _write_manifest(
        paths,
        "fig_M2_but_model_comparison",
        input_paths,
        [table11_path, metric_path, recall_path, confusion_path],
        output_paths,
        {
            "panel_a": "seven models; Accuracy, Macro-F1, Balanced accuracy as seed mean +/- SD; deterministic baselines have no error bar",
            "panel_b": "seven-model Good/Medium/Bad recall as seed mean +/- SD; deterministic baselines have no error bar",
            "panel_c": "row-normalized exact confusion matrices for Global LM-MLP, Local SQI, ResNet ensemble, Full Conformer ensemble",
            "seed_alignment": {key: bundle.status for key, bundle in bundles.items()},
            "prediction_join": "strict (idx, record_id)",
        },
    )
    return {"outputs": output_paths, "sources": [table11_path, metric_path, recall_path, confusion_path], "manifest": manifest}


def _margin_density(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    density, _ = np.histogram(values, bins=edges, density=True)
    return np.convolve(density, np.ones(3) / 3.0, mode="same")


def _figure20(paths: FigurePaths, bundles: dict[str, PredictionBundle]) -> dict[str, Any]:
    keys = ("mlp", "local", "resnet", "full")
    count_rows: list[dict[str, Any]] = []
    margin_rows: list[pd.DataFrame] = []
    input_paths: list[Path] = []
    for key in keys:
        bundle = bundles[key]
        input_paths.extend(bundle.input_paths)
        frame = bundle.ensemble.loc[bundle.ensemble["y"].isin([0, 1])].copy()
        for true_index, predicted_index, direction in ((0, 1, "good -> medium"), (1, 0, "medium -> good")):
            denominator = int(frame["y"].eq(true_index).sum())
            count = int((frame["y"].eq(true_index) & frame["pred"].eq(predicted_index)).sum())
            count_rows.append(
                {
                    "model": bundle.label,
                    "direction": direction,
                    "count": count,
                    "class_denominator": denominator,
                    "class_conditional_rate": count / denominator,
                }
            )
        frame["model"] = bundle.label
        frame["true_class"] = np.asarray(CLASS_NAMES, dtype=object)[frame["y"].to_numpy()]
        frame["log_pmedium_minus_log_pgood"] = np.log(np.maximum(frame["p_medium"], 1e-8)) - np.log(
            np.maximum(frame["p_good"], 1e-8)
        )
        margin_rows.append(frame[["idx", "record_id", "subject_id", "true_class", "model", "p_good", "p_medium", "pred", "log_pmedium_minus_log_pgood"]])
    counts = pd.DataFrame(count_rows)
    margins = pd.concat(margin_rows, ignore_index=True)
    count_path = paths.source_data / "fig_M3_but_boundary_counts_rates.csv"
    margin_path = paths.source_data / "fig_M3_but_margin_records.csv"
    counts.to_csv(count_path, index=False)
    margins.to_csv(margin_path, index=False)

    density_models = [bundles[key].label for key in ("mlp", "local", "full")]
    density_values = margins.loc[margins["model"].isin(density_models), "log_pmedium_minus_log_pgood"].to_numpy(float)
    lo, hi = np.quantile(density_values, [0.005, 0.995])
    lo, hi = max(float(lo), -12.0), min(float(hi), 12.0)
    edges = np.linspace(lo, hi, 55)
    centers = (edges[:-1] + edges[1:]) / 2.0
    density_rows: list[dict[str, Any]] = []
    for model in density_models:
        for class_name in ("good", "medium"):
            values = margins.loc[margins["model"].eq(model) & margins["true_class"].eq(class_name), "log_pmedium_minus_log_pgood"].clip(lo, hi).to_numpy(float)
            for center, density in zip(centers, _margin_density(values, edges)):
                density_rows.append({"model": model, "true_class": class_name, "margin_bin_center": center, "density": density})
    density_frame = pd.DataFrame(density_rows)
    density_path = paths.source_data / "fig_M3_but_margin_density.csv"
    density_frame.to_csv(density_path, index=False)

    _style()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.3))
    axes = np.asarray(axes).ravel()
    axis = axes[0]
    directions = ("good -> medium", "medium -> good")
    x = np.arange(2)
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(keys))
    for offset, key in zip(offsets, keys):
        label = bundles[key].label
        subset = counts.set_index(["model", "direction"]).loc[label].reindex(directions)
        bars = axis.bar(x + offset, subset["count"], width, color=MODEL_COLORS[label], label=SHORT_MODEL[label].replace("\n", " "))
        for bar, (_, row) in zip(bars, subset.iterrows()):
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{int(row['count'])}\n{100 * row['class_conditional_rate']:.1f}%", ha="center", va="bottom", fontsize=5.2)
    axis.set_xticks(x, directions)
    axis.set_ylabel("Error windows")
    axis.legend(frameon=False, fontsize=5.4, loc="upper center", bbox_to_anchor=(0.5, 1.20), ncol=2)
    _panel(axis, "a")

    for panel_axis, model, panel in zip(axes[1:], density_models, ("b", "c", "d")):
        for class_name in ("good", "medium"):
            subset = density_frame.loc[density_frame["model"].eq(model) & density_frame["true_class"].eq(class_name)]
            panel_axis.fill_between(subset["margin_bin_center"], subset["density"], color=CLASS_COLORS[class_name], alpha=0.22, linewidth=0)
            panel_axis.plot(subset["margin_bin_center"], subset["density"], color=CLASS_COLORS[class_name], lw=1.1, label=class_name)
        panel_axis.axvline(0, color="#333333", ls=":", lw=0.8)
        panel_axis.set_xlim(lo, hi)
        panel_axis.set_xlabel("log P(medium) - log P(good)")
        panel_axis.set_ylabel("Density")
        panel_axis.set_title(SHORT_MODEL[model].replace("\n", " "))
        panel_axis.legend(frameon=False)
        _panel(panel_axis, panel)
    fig.tight_layout()
    output_paths = _save_figure(fig, paths.figures / "fig_M3_but_good_medium_boundary_audit")
    manifest = _write_manifest(
        paths,
        "fig_M3_but_good_medium_boundary_audit",
        input_paths,
        [count_path, margin_path, density_path],
        output_paths,
        {
            "panel_a": "good -> medium and medium -> good exact counts plus class-conditional rates for Global LM-MLP, Local SQI, ResNet, Full Conformer",
            "panels_b_to_d": "class-conditional density of log(Pmedium)-log(Pgood), true good/medium only",
            "prediction_join": "strict (idx, record_id)",
        },
    )
    return {"outputs": output_paths, "sources": [count_path, margin_path, density_path], "manifest": manifest}


def _native_atlas(paths: FigurePaths) -> pd.DataFrame:
    atlas_path = paths.audit / "split" / "fold0" / "original_region_atlas.csv"
    atlas = pd.read_csv(atlas_path, low_memory=False, dtype={"record_id": str, "subject_id": str})
    atlas["idx"] = pd.to_numeric(atlas["idx"], errors="raise").astype(int)
    atlas["record_id"] = atlas["record_id"].astype(str)
    atlas = atlas.loc[_candidate_type(atlas).eq("original_but")].copy()
    if atlas.duplicated(["idx", "record_id"]).any():
        raise ValueError("native atlas is not unique on (idx, record_id)")
    return atlas


def _norm_wave(wave: np.ndarray) -> np.ndarray:
    wave = np.asarray(wave, dtype=float).reshape(-1)
    scale = max(float(np.nanpercentile(wave, 95) - np.nanpercentile(wave, 5)), 1e-6)
    return np.clip((wave - np.nanmedian(wave)) / scale * 2.0, -2.5, 2.5)


def _figure21(paths: FigurePaths, bundles: dict[str, PredictionBundle]) -> dict[str, Any]:
    # Exact rollback requested for the established six-panel gallery.
    figure_id = "fig_M4_but_mlp_error_conformer_correct_examples"
    legacy_root = paths.workspace / "outputs" / "transformer" / "supplemental" / "chapter4_evidence" / "figures"
    legacy_outputs = [legacy_root / f"{figure_id}{extension}" for extension in (".png", ".svg", ".pdf", ".tiff")]
    if any(not path.exists() for path in legacy_outputs):
        raise FileNotFoundError("legacy Figure M4 export bundle is incomplete")
    output_paths = []
    for source in legacy_outputs:
        target = figure_export_path(paths.figures / figure_id, source.suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        output_paths.append(target)
    source_paths = [
        legacy_root / "source_data" / "fig_M4_selection.csv",
        legacy_root / "source_data" / "fig_M4_mlp_error_conformer_correct_examples.csv",
    ]
    manifest = _write_manifest(
        paths,
        figure_id,
        legacy_outputs,
        source_paths,
        output_paths,
        {
            "rendering": "exact rollback to the established three-row by two-column gallery",
            "columns": "true-good SQI-nearest neighbour; true-medium MLP-good/Conformer-medium",
            "scaling": "restored legacy waveform normalization and axis limits",
        },
    )
    return {"outputs": output_paths, "sources": source_paths, "manifest": manifest}

    mlp = bundles["mlp"].ensemble.copy()
    full = bundles["full"].ensemble.copy()
    keys = ["idx", "record_id"]
    joined = mlp.merge(
        full[keys + ["y", "p_good", "p_medium", "p_bad", "pred"]],
        on=keys,
        how="inner",
        validate="one_to_one",
        suffixes=("_mlp", "_full"),
    )
    if len(joined) != len(mlp) or not np.array_equal(joined["y_mlp"], joined["y_full"]):
        raise ValueError("Figure 21 MLP/Full predictions are not exactly aligned on (idx, record_id)")
    joined["y"] = joined["y_mlp"]
    atlas = _native_atlas(paths)
    test = atlas.loc[atlas["split"].eq("test"), keys + ["subject_id", "class_name", *SQI7]].copy()
    joined = joined.merge(test, on=keys, how="inner", validate="one_to_one", suffixes=("_prediction", "_atlas"))
    if len(joined) != len(mlp):
        raise ValueError("Figure 21 prediction/atlas join lost frozen test windows")
    if not (
        joined["subject_id_prediction"].astype(str).to_numpy() == joined["subject_id_atlas"].astype(str).to_numpy()
    ).all():
        raise ValueError("Figure 21 prediction/atlas subjects disagree")
    joined["subject_id"] = joined["subject_id_atlas"].astype(str)
    joined["class_name"] = joined["class_name_atlas"].astype(str)
    train = atlas.loc[atlas["split"].eq("train"), list(SQI7)].copy()
    imputer = SimpleImputer(strategy="median").fit(train)
    scaler = StandardScaler().fit(imputer.transform(train))
    transformed = scaler.transform(imputer.transform(joined[list(SQI7)]))
    joined[[f"z_{column}" for column in SQI7]] = transformed

    good = joined.loc[joined["y"].eq(0)].copy()
    medium = joined.loc[joined["y"].eq(1) & joined["pred_mlp"].eq(0) & joined["pred_full"].eq(1)].copy()
    if good.empty or medium.empty:
        raise ValueError("Figure 21 has no true-medium MLP->good/Full->medium examples")
    z_columns = [f"z_{column}" for column in SQI7]
    good_z = good[z_columns].to_numpy(float)
    pair_rows: list[dict[str, Any]] = []
    for medium_row in medium.itertuples(index=False):
        allowed = good["subject_id"].astype(str).to_numpy() != str(medium_row.subject_id)
        distances = np.linalg.norm(good_z - np.asarray([getattr(medium_row, column) for column in z_columns]), axis=1)
        distances[~allowed] = np.inf
        good_position = int(np.argmin(distances))
        good_row = good.iloc[good_position]
        row: dict[str, Any] = {
            "medium_idx": int(medium_row.idx),
            "medium_record_id": str(medium_row.record_id),
            "medium_subject_id": str(medium_row.subject_id),
            "good_idx": int(good_row["idx"]),
            "good_record_id": str(good_row["record_id"]),
            "good_subject_id": str(good_row["subject_id"]),
            "sqi7_scaled_euclidean_distance": float(distances[good_position]),
            "medium_mlp_pgood": float(medium_row.p_good_mlp),
            "medium_mlp_pmedium": float(medium_row.p_medium_mlp),
            "medium_full_pgood": float(medium_row.p_good_full),
            "medium_full_pmedium": float(medium_row.p_medium_full),
            "good_mlp_pgood": float(good_row["p_good_mlp"]),
            "good_full_pgood": float(good_row["p_good_full"]),
            "selection_rule": "true medium; MLP->good; Full->medium; nearest true-good test window from a different subject in train-scaled genuine 7-SQI space",
        }
        for column in SQI7:
            row[f"medium_{column}"] = float(getattr(medium_row, column))
            row[f"good_{column}"] = float(good_row[column])
        pair_rows.append(row)
    candidates = pd.DataFrame(pair_rows).sort_values("sqi7_scaled_euclidean_distance")
    candidates = candidates.groupby("medium_subject_id", sort=False, as_index=False).head(1)
    chosen_rows: list[pd.Series] = []
    used_good: set[tuple[int, str]] = set()
    for _, row in candidates.iterrows():
        good_key = (int(row["good_idx"]), str(row["good_record_id"]))
        if good_key in used_good:
            continue
        chosen_rows.append(row)
        used_good.add(good_key)
        if len(chosen_rows) == 3:
            break
    if len(chosen_rows) < min(3, candidates["medium_subject_id"].nunique()):
        for _, row in candidates.iterrows():
            if any(int(row["medium_idx"]) == int(value["medium_idx"]) for value in chosen_rows):
                continue
            chosen_rows.append(row)
            if len(chosen_rows) == 3:
                break
    chosen = pd.DataFrame(chosen_rows).reset_index(drop=True)
    if chosen.empty or chosen["medium_subject_id"].duplicated().any() or (chosen["medium_subject_id"] == chosen["good_subject_id"]).any():
        raise ValueError("Figure 21 subject-diverse pairing contract failed")
    selection_path = paths.source_data / "fig_M4_but_mlp_error_conformer_correct_selection.csv"
    chosen.to_csv(selection_path, index=False)

    signal_path = _signal_path(paths.audit)
    signals = np.load(signal_path, allow_pickle=False)["X"]
    time = np.arange(signals.shape[1], dtype=float) / 125.0
    wave_rows: list[dict[str, Any]] = []
    _style()
    fig, axes = plt.subplots(len(chosen), 2, figsize=(7.4, max(2.2 * len(chosen), 3.0)), sharex=True, sharey=True)
    axes = np.asarray(axes).reshape(len(chosen), 2)
    for pair_index, row in chosen.iterrows():
        for column_index, kind in enumerate(("good", "medium")):
            idx = int(row[f"{kind}_idx"])
            wave = _norm_wave(signals[idx])
            axis = axes[pair_index, column_index]
            color = CLASS_COLORS[kind]
            axis.plot(time, wave, color=color, lw=0.75)
            axis.set_xlim(0, 10)
            axis.set_ylim(-2.55, 2.55)
            if pair_index == 0:
                axis.set_title(
                    "True-good nearest neighbour\n(different subject)"
                    if kind == "good"
                    else "True medium: LM-MLP->good, Full Conformer->medium",
                    fontsize=7.2,
                )
            if column_index == 0:
                axis.set_ylabel(f"Pair {pair_index + 1}\nAmplitude (a.u.)")
            if pair_index == len(chosen) - 1:
                axis.set_xlabel("Time (s)")
            probability_text = (
                f"MLP P(good)={row['good_mlp_pgood']:.2f}; Full Conformer P(good)={row['good_full_pgood']:.2f}"
                if kind == "good"
                else f"MLP P(good)={row['medium_mlp_pgood']:.2f}; Full Conformer P(medium)={row['medium_full_pmedium']:.2f}"
            )
            axis.text(
                0.01,
                0.97,
                f"idx={idx}, subject={row[f'{kind}_subject_id']}\n7-SQI distance={row['sqi7_scaled_euclidean_distance']:.2f}\n{probability_text}",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=5.8,
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 1.5},
            )
            wave_rows.extend(
                {
                    "pair": pair_index + 1,
                    "kind": kind,
                    "idx": idx,
                    "record_id": str(row[f"{kind}_record_id"]),
                    "subject_id": str(row[f"{kind}_subject_id"]),
                    "time_s": float(t),
                    "normalized_amplitude": float(value),
                    "sqi7_scaled_euclidean_distance": float(row["sqi7_scaled_euclidean_distance"]),
                }
                for t, value in zip(time, wave)
            )
    fig.tight_layout(h_pad=1.0)
    wave_path = paths.source_data / "fig_M4_but_mlp_error_conformer_correct_examples.csv"
    pd.DataFrame(wave_rows).to_csv(wave_path, index=False)
    output_paths = _save_figure(fig, paths.figures / "fig_M4_but_mlp_error_conformer_correct_examples")
    atlas_path = paths.audit / "split" / "fold0" / "original_region_atlas.csv"
    input_paths = [atlas_path, signal_path, *bundles["mlp"].input_paths, *bundles["full"].input_paths]
    manifest = _write_manifest(
        paths,
        "fig_M4_but_mlp_error_conformer_correct_examples",
        input_paths,
        [selection_path, wave_path],
        output_paths,
        {
            "eligibility": "true medium; Global LM-MLP predicts good; Full Conformer predicts medium",
            "matching": "nearest true-good test window from a different subject in genuine 7-SQI space",
            "preprocessing": "median imputation and StandardScaler fit only on native train windows",
            "diversity": "maximum one selected medium window per medium subject",
            "prediction_join": "strict (idx, record_id)",
        },
    )
    return {"outputs": output_paths, "sources": [selection_path, wave_path], "manifest": manifest}


def run(workspace: Path, figures: Iterable[int] = (17, 19, 20, 21)) -> dict[str, Any]:
    paths = FigurePaths.from_workspace(workspace)
    paths.figures.mkdir(parents=True, exist_ok=True)
    paths.source_data.mkdir(parents=True, exist_ok=True)
    requested = set(figures)
    unknown = requested - {17, 19, 20, 21}
    if unknown:
        raise ValueError(f"unknown BUT final figure numbers: {sorted(unknown)}")
    result: dict[str, Any] = {}
    if 17 in requested:
        result["figure17"] = _figure17(paths)
    bundles = _prediction_bundles(paths) if requested & {19, 20} else {}
    if 19 in requested:
        result["figure19"] = _figure19(paths, bundles)
    if 20 in requested:
        result["figure20"] = _figure20(paths, bundles)
    if 21 in requested:
        result["figure21"] = _figure21(paths, bundles)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Render final BUT Chapter 4 figures from frozen anchor-repair evidence")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--figures", nargs="+", type=int, default=[17, 19, 20, 21], choices=[17, 19, 20, 21])
    args = parser.parse_args()
    result = run(args.workspace, args.figures)
    print(json.dumps({name: str(value["manifest"]) for name, value in result.items()}, indent=2))


if __name__ == "__main__":
    main()
