from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.transformer_pipeline.data_v1_gapfill.support import (
    run_event_factorized_sqi_conformer as evt,
)
from src.transformer_pipeline.data_v1_gapfill.support import (
    run_gm_mechanism_repair_suite as gm,
)

from . import revision_but as rb
from .but_local_counterfactuals import (
    FS,
    KEY_THRESH,
    PERTURBATIONS,
    SEVERITIES,
    SQI_L2_MAX,
    MlpScorer,
    _accepted,
    _compute_sqi,
    _perturb,
)
from .common import FROZEN_OUT, figure_export_path, write_json
from .figures import _save


SELECTION_SEED = 20260712
WINDOWS_PER_SUBJECT = 2
FORMAL_SEEDS = (20260882, 20260883, 20260884)
FIGURE_NAME = "fig_M19_but_corrected_local_noise_counterfactual"
REVISION_ROOT = FROZEN_OUT / "revision_v2" / "but"
SPLIT_ROOT = REVISION_ROOT / "frozen_anchor_exact30_models" / "split"
TUNE_ROOT = REVISION_ROOT / "e31_suite_tune"
RUN_ROOT = REVISION_ROOT / "corrected_local_noise_counterfactual"
SQI_NAMES = ("iSQI", "bSQI", "pSQI", "sSQI", "kSQI", "fSQI", "basSQI")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _select_windows(test: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = test.copy()
    frame["subject_id"] = frame["record_id"].astype(str).str[:3]
    good = frame.loc[frame["class_name"].astype(str).eq("good")].copy()
    selected = []
    shortage: dict[str, int] = {}
    for subject, group in good.groupby("subject_id", sort=True):
        group = group.sort_values("idx").reset_index(drop=True)
        n = min(WINDOWS_PER_SUBJECT, len(group))
        if n < WINDOWS_PER_SUBJECT:
            shortage[str(subject)] = WINDOWS_PER_SUBJECT - n
        selected.append(
            group.sample(n=n, random_state=SELECTION_SEED + int(subject)).sort_values("idx")
        )
    out = pd.concat(selected, ignore_index=True).sort_values(["subject_id", "idx"]).reset_index(drop=True)
    return out, shortage


def _load_test_atlas() -> pd.DataFrame:
    path = SPLIT_ROOT / "fold0" / "original_region_atlas.csv"
    frame = pd.read_csv(path, low_memory=False)
    test = frame.loc[frame["split"].astype(str).eq("test")].copy()
    counts = test["class_name"].astype(str).value_counts().to_dict()
    generated = pd.to_numeric(test["v116_generated"], errors="raise").astype(int)
    candidate = test["v116_candidate_type"].astype(str)
    if len(test) != 1849 or counts != {"good": 1053, "medium": 632, "bad": 164}:
        raise RuntimeError(f"unexpected corrected BUT test scope: n={len(test)}, counts={counts}")
    if int(generated.sum()) != 0 or set(candidate) != {"original_but"}:
        raise RuntimeError("corrected BUT test must contain native windows only")
    return test.reset_index(drop=True)


def _fit_corrected_sqi_context(device: str) -> SimpleNamespace:
    atlas = pd.read_csv(SPLIT_ROOT / "fold0" / "original_region_atlas.csv", low_memory=False)
    cols = [f"sqi_{name}" for name in SQI_NAMES]
    if any(col not in atlas for col in cols):
        raise RuntimeError("corrected split does not contain all seven single-lead SQIs")
    masks = {name: atlas["split"].astype(str).eq(name).to_numpy() for name in ("train", "val", "test")}
    y = atlas["class_name"].map({"good": 0, "medium": 1, "bad": 2}).to_numpy(int)
    imputer = SimpleImputer(strategy="median").fit(atlas.loc[masks["train"], cols].to_numpy(float))
    imputed = imputer.transform(atlas[cols].to_numpy(float))
    scaler = StandardScaler().fit(imputed[masks["train"]])
    x = scaler.transform(imputed)
    mlp = MlpScorer(x[masks["train"]], y[masks["train"]], x[masks["val"]], y[masks["val"]], device=device)
    saved_path = (
        REVISION_ROOT
        / "frozen_anchor_exact30_models/models/baselines/global_7sqi_lm_mlp_test_predictions.csv"
    )
    saved = pd.read_csv(saved_path)
    test = atlas.loc[masks["test"]].reset_index(drop=True)
    if not np.array_equal(saved["idx"].to_numpy(int), test["idx"].to_numpy(int)):
        raise RuntimeError("frozen LM-MLP test indices do not align")
    got = mlp.predict(x[masks["test"]])
    error = float(
        np.max(np.abs(got - saved[["p_good", "p_medium", "p_bad"]].to_numpy(float)))
    )
    if error > 2.0e-4:
        raise RuntimeError(f"frozen LM-MLP reproduction failed: {error:.3g}")
    return SimpleNamespace(
        cols=cols,
        imputer=imputer,
        scaler=scaler,
        mlp=mlp,
        prediction_path=saved_path,
        prediction_sha256=_sha256(saved_path),
        clean_alignment_max_abs_error=error,
    )


def _transform_sqi(feature: dict[str, Any], context: SimpleNamespace) -> np.ndarray:
    values = np.asarray([[feature.get(f"I__{name}", np.nan) for name in SQI_NAMES]], dtype=float)
    return context.scaler.transform(context.imputer.transform(values))[0]


def _load_models(device_name: str) -> tuple[list[torch.nn.Module], Any, torch.device, dict[str, Any]]:
    manifest_path = TUNE_ROOT / "schedule_formal_checkpoint_manifest.json"
    comparison_path = TUNE_ROOT / "schedule_formal_comparison.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen" or comparison.get("status") != "passed":
        raise RuntimeError("corrected Full Conformer artifacts are not frozen")
    if tuple(int(v) for v in manifest.get("formal_seeds", [])) != FORMAL_SEEDS:
        raise RuntimeError("corrected Full Conformer seed contract changed")
    runs = {int(row["seed"]): row for row in comparison["full_e31"]["runs"]}
    entries = {int(row["seed"]): row for row in manifest["checkpoints"]}
    device = torch.device(device_name if device_name.startswith("cuda") and torch.cuda.is_available() else "cpu")

    gm.install_patches()
    first = entries[FORMAL_SEEDS[0]]
    audit = json.loads((Path(first["checkpoint_path"]).parent / "train_data_audit.json").read_text(encoding="utf-8"))
    args = SimpleNamespace(
        policy=rb.POLICY,
        batch_size=8,
        seed=FORMAL_SEEDS[0],
        max_train_rows=int(audit["max_train_rows"]),
        max_val_rows=0,
        max_test_rows=0,
        record_balanced_sampler=False,
        num_workers=0,
        skip_test=False,
    )
    _, _, test_loader, train_ds = gm.make_loaders_suite(args, SPLIT_ROOT, 0)
    test_ds = test_loader.dataset

    models: list[torch.nn.Module] = []
    configs = []
    alignment = {}
    x_head = torch.from_numpy(test_ds.x[:8]).to(device=device, dtype=torch.float32)
    for seed in FORMAL_SEEDS:
        entry = entries[seed]
        run = runs[seed]
        checkpoint_path = Path(entry["checkpoint_path"])
        prediction_path = Path(run["prediction_path"])
        if _sha256(checkpoint_path) != entry["checkpoint_sha256"]:
            raise RuntimeError(f"checkpoint hash mismatch for seed {seed}")
        if _sha256(prediction_path) != run["prediction_sha256"]:
            raise RuntimeError(f"prediction hash mismatch for seed {seed}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = dict(checkpoint["meta"]["config"])
        configs.append(config)
        model, _ = rb._model("full", int(train_ds.x.shape[1]), device, config)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.eval()
        saved = np.load(prediction_path, allow_pickle=True)
        if not np.array_equal(saved["y"].astype(int), test_ds.y.astype(int)):
            raise RuntimeError(f"test labels do not align for seed {seed}")
        if not np.array_equal(saved["idx"].astype(int), test_ds.frame["idx"].to_numpy(int)):
            raise RuntimeError(f"test indices do not align for seed {seed}")
        with torch.no_grad():
            got = model(x_head)["probs"].detach().cpu().numpy()
        error = float(np.max(np.abs(got - saved["probs"][: len(got)].astype(np.float32))))
        if error > 2.0e-4:
            raise RuntimeError(f"clean checkpoint alignment failed for seed {seed}: {error:.3g}")
        alignment[str(seed)] = error
        models.append(model)
    if any(config != configs[0] for config in configs[1:]):
        raise RuntimeError("ensemble members use different model configurations")
    gm.ACTIVE_CFG = dict(configs[0])
    return models, test_ds, device, {
        "checkpoint_manifest": str(manifest_path.resolve()),
        "checkpoint_manifest_sha256": _sha256(manifest_path),
        "comparison": str(comparison_path.resolve()),
        "comparison_sha256": _sha256(comparison_path),
        "clean_alignment_max_abs_error": alignment,
        "checkpoint_path": {str(seed): entries[seed]["checkpoint_path"] for seed in FORMAL_SEEDS},
        "checkpoint_sha256": {str(seed): entries[seed]["checkpoint_sha256"] for seed in FORMAL_SEEDS},
        "prediction_sha256": {str(seed): runs[seed]["prediction_sha256"] for seed in FORMAL_SEEDS},
    }


@torch.no_grad()
def _ensemble_scores(
    models: list[torch.nn.Module], waves: np.ndarray, channel_stats: Any, device: torch.device, batch_size: int = 128
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probabilities = []
    for start in range(0, len(waves), batch_size):
        x = evt.DUAL.make_dualview_channels(waves[start : start + batch_size], channel_stats).astype(np.float32)
        xt = torch.from_numpy(x).to(device=device, dtype=torch.float32)
        member = [model(xt)["probs"] for model in models]
        probabilities.append(torch.stack(member).mean(dim=0).detach().cpu().numpy())
    probs = np.concatenate(probabilities).astype(np.float64)
    eps = 1.0e-8
    gm_margin = np.log(probs[:, 1] + eps) - np.log(probs[:, 0] + eps)
    bad_margin = np.log(probs[:, 2] + eps) - np.log(probs[:, :2].sum(axis=1) + eps)
    return probs, gm_margin, bad_margin


def _subject_sem(frame: pd.DataFrame, value: str) -> float:
    means = frame.groupby("subject_id")[value].mean()
    return float(means.std(ddof=1) / np.sqrt(len(means))) if len(means) > 1 else 0.0


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (kind, severity), group in raw.groupby(["perturbation", "severity"], sort=True):
        accepted = group.loc[group["accepted"].eq(1)]
        row = {
            "perturbation": kind,
            "severity": float(severity),
            "n": int(len(group)),
            "n_subjects": int(group["subject_id"].nunique()),
            "accepted_n": int(len(accepted)),
            "accepted_subjects": int(accepted["subject_id"].nunique()),
            "accepted_rate": float(len(accepted) / len(group)),
            "median_7sqi_distance": float(accepted["sqi_distance"].median()) if len(accepted) else np.nan,
        }
        if len(accepted):
            subject_sqi = accepted.groupby("subject_id")["sqi_distance"].median()
            row["subject_balanced_median_7sqi_distance"] = float(subject_sqi.median())
        else:
            row["subject_balanced_median_7sqi_distance"] = np.nan
        for value in ["delta_e31_gm_margin", "delta_e31_bad_margin", "delta_lm_mlp_gm_margin"]:
            row[f"mean_{value}"] = float(accepted[value].mean()) if len(accepted) else np.nan
            row[f"sem_{value}"] = _subject_sem(accepted, value) if len(accepted) else np.nan
            subject_means = accepted.groupby("subject_id")[value].mean() if len(accepted) else pd.Series(dtype=float)
            row[f"subject_balanced_mean_{value}"] = (
                float(subject_means.mean()) if len(subject_means) else np.nan
            )
            row[f"subject_balanced_sem_{value}"] = (
                float(subject_means.std(ddof=1) / np.sqrt(len(subject_means)))
                if len(subject_means) > 1
                else (0.0 if len(subject_means) == 1 else np.nan)
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _run_counterfactual(
    selected: pd.DataFrame,
    models: list[torch.nn.Module],
    test_ds: Any,
    signals: np.ndarray,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ctx = _fit_corrected_sqi_context("cuda" if device.type == "cuda" else "cpu")
    index_to_pos = {int(idx): pos for pos, idx in enumerate(test_ds.frame["idx"].to_numpy(int))}
    waves = np.stack([signals[int(idx)] for idx in selected["idx"]]).astype(np.float32)
    positions = [index_to_pos[int(idx)] for idx in selected["idx"]]
    rebuilt = evt.DUAL.make_dualview_channels(waves, test_ds.channel_stats)
    rebuild_error = float(np.max(np.abs(rebuilt - test_ds.x[positions])))
    if rebuild_error > 1.0e-5:
        raise RuntimeError(f"corrected raw-view reconstruction failed: {rebuild_error:.3g}")

    clean_features, clean_qrs, clean_norm = [], [], []
    for i, wave in enumerate(waves):
        feat, qrs = _compute_sqi(f"corrected_cf_clean_{i}", wave, 0)
        clean_features.append(feat)
        clean_qrs.append(qrs)
        clean_norm.append(_transform_sqi(feat, ctx))
    clean_norm_array = np.stack(clean_norm)
    clean_probs, clean_gm, clean_bad = _ensemble_scores(models, waves, test_ds.channel_stats, device)
    clean_mlp = ctx.mlp.predict(clean_norm_array)

    candidates: list[np.ndarray] = []
    candidate_norm: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    example_rows: list[dict[str, Any]] = []
    example_i = 0
    for row_i, (meta, wave) in enumerate(zip(selected.itertuples(index=False), waves)):
        for kind in PERTURBATIONS:
            for severity in SEVERITIES:
                cand, (start, stop) = _perturb(wave, kind, row_i, severity)
                feat, qrs = _compute_sqi(f"corrected_cf_{row_i}_{kind}_{severity:.2f}", cand, 0)
                norm = _transform_sqi(feat, ctx)
                distance = float(np.linalg.norm(norm - clean_norm_array[row_i]))
                accepted, gate = _accepted(clean_features[row_i], clean_qrs[row_i], feat, qrs, distance)
                candidates.append(cand)
                candidate_norm.append(norm)
                rows.append(
                    {
                        "subject_id": str(meta.subject_id),
                        "record_id": str(meta.record_id),
                        "idx": int(meta.idx),
                        "source_idx": int(meta.source_idx),
                        "perturbation": kind,
                        "severity": float(severity),
                        "window_start_s": float(start / FS),
                        "window_stop_s": float(stop / FS),
                        "accepted": int(accepted),
                        "sqi_distance": gate["sqi_distance"],
                        "delta_iSQI": gate["iSQI"],
                        "delta_bSQI": gate["bSQI"],
                        "delta_pSQI": gate["pSQI"],
                        "delta_basSQI": gate["basSQI"],
                        "qrs_same": int(gate["qrs_same"]),
                        "clean_row": row_i,
                    }
                )
                if row_i == example_i and severity in {0.8, 1.6}:
                    for j, value in enumerate(cand):
                        example_rows.append(
                            {
                                "perturbation": kind,
                                "severity": float(severity),
                                "time_s": float(j / FS),
                                "value": float(value),
                                "window_start_s": float(start / FS),
                                "window_stop_s": float(stop / FS),
                            }
                        )
            if row_i == example_i:
                for j, value in enumerate(wave):
                    example_rows.append(
                        {
                            "perturbation": kind,
                            "severity": 0.0,
                            "time_s": float(j / FS),
                            "value": float(value),
                            "window_start_s": np.nan,
                            "window_stop_s": np.nan,
                        }
                    )

    raw = pd.DataFrame(rows)
    cand_probs, cand_gm, cand_bad = _ensemble_scores(
        models, np.stack(candidates).astype(np.float32), test_ds.channel_stats, device
    )
    cand_mlp = ctx.mlp.predict(np.stack(candidate_norm))
    clean_row = raw["clean_row"].to_numpy(int)
    eps = 1.0e-8
    clean_mlp_gm = np.log(clean_mlp[:, 1] + eps) - np.log(clean_mlp[:, 0] + eps)
    cand_mlp_gm = np.log(cand_mlp[:, 1] + eps) - np.log(cand_mlp[:, 0] + eps)
    raw["delta_e31_gm_margin"] = cand_gm - clean_gm[clean_row]
    raw["delta_e31_bad_margin"] = cand_bad - clean_bad[clean_row]
    raw["delta_lm_mlp_gm_margin"] = cand_mlp_gm - clean_mlp_gm[clean_row]
    raw["clean_e31_pred"] = np.asarray(["good", "medium", "bad"])[clean_probs.argmax(1)[clean_row]]
    raw["candidate_e31_pred"] = np.asarray(["good", "medium", "bad"])[cand_probs.argmax(1)]
    raw = raw.drop(columns="clean_row")
    raw.attrs["view_rebuild_max_abs_error"] = rebuild_error
    raw.attrs["lm_mlp_prediction_path"] = str(ctx.prediction_path.resolve())
    raw.attrs["lm_mlp_prediction_sha256"] = ctx.prediction_sha256
    raw.attrs["lm_mlp_clean_alignment_max_abs_error"] = ctx.clean_alignment_max_abs_error
    return raw, _summarize(raw), pd.DataFrame(example_rows)


def _figure(summary: pd.DataFrame, examples: pd.DataFrame, output: Path) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    colors = {"hf_burst": "#0072B2", "emg_noise_floor": "#009E73", "reset_spike": "#D55E00"}
    labels = {"hf_burst": "HF burst", "emg_noise_floor": "EMG noise", "reset_spike": "reset spike"}
    fig = plt.figure(figsize=(7.4, 4.25))
    grid = fig.add_gridspec(
        2,
        6,
        height_ratios=[0.92, 1.28],
        left=0.08,
        right=0.985,
        top=0.95,
        bottom=0.12,
        hspace=0.56,
        wspace=0.75,
    )
    wave_axes = [fig.add_subplot(grid[0, 2 * i : 2 * i + 2]) for i in range(3)]
    coverage_axis = fig.add_subplot(grid[1, :2])
    response_axis = fig.add_subplot(grid[1, 2:])
    for axis, kind in zip(wave_axes, PERTURBATIONS):
        sub = examples.loc[examples["perturbation"].eq(kind)]
        clean_part = sub.loc[np.isclose(sub["severity"], 0.0)].sort_values("time_s")
        perturbed_part = sub.loc[np.isclose(sub["severity"], 1.6)].sort_values("time_s")
        clean = clean_part["value"].to_numpy(float)
        perturbed = perturbed_part["value"].to_numpy(float)
        time = clean_part["time_s"].to_numpy(float)
        center = float(np.median(clean))
        scale = max(float(np.percentile(np.abs(clean - center), 98)) / 3.2, 1.0e-6)
        window = sub.loc[np.isclose(sub["severity"], 0.8)].iloc[0]
        start = float(window["window_start_s"])
        stop = float(window["window_stop_s"])
        pad = max(0.25, 0.28 * (stop - start))
        crop = (time >= start - pad) & (time <= stop + pad)
        clean_scaled = np.clip((clean - center) / scale, -3.0, 3.0)
        perturbed_scaled = np.clip((perturbed - center) / scale, -3.0, 3.0)
        difference = np.clip((perturbed - clean) / scale, -1.35, 1.35)
        axis.axvspan(start, stop, color="#F0E442", alpha=0.18, lw=0)
        axis.plot(
            time[crop], clean_scaled[crop], color="#555555", lw=0.9, ls="--", label="Clean", zorder=4
        )
        axis.plot(
            time[crop], perturbed_scaled[crop], color=colors[kind], lw=1.25, label="Severity 1.6", zorder=3
        )
        difference_baseline = -3.75
        axis.axhline(difference_baseline, color="#bdbdbd", lw=0.5)
        axis.plot(time[crop], difference[crop] + difference_baseline, color=colors[kind], lw=0.9)
        axis.text(
            time[crop][0],
            difference_baseline + 0.12,
            "difference",
            fontsize=5.5,
            va="bottom",
            color="#555555",
        )
        axis.set_title(labels[kind], fontsize=7, pad=2)
        axis.set_xlim(float(time[crop][0]), float(time[crop][-1]))
        axis.set_ylim(-5.15, 3.35)
        axis.set_yticks([])
        axis.set_xlabel("Time (s)")
    wave_axes[0].set_ylabel("Normalized amplitude")
    wave_axes[0].legend(fontsize=5.5, loc="upper left", ncol=2, handlelength=1.4, columnspacing=0.8)
    wave_axes[0].text(-0.22, 1.13, "a", transform=wave_axes[0].transAxes, fontweight="bold", fontsize=9)

    shown = summary.loc[summary["severity"].le(1.6)]
    coverage = (
        summary.loc[np.isclose(summary["severity"], 1.6)]
        .set_index("perturbation")
        .loc[list(PERTURBATIONS)]
    )
    window_pct = 100.0 * coverage["accepted_n"].to_numpy(float) / coverage["n"].to_numpy(float)
    subject_pct = 100.0 * coverage["accepted_subjects"].to_numpy(float) / coverage["n_subjects"].to_numpy(float)
    ypos = np.arange(len(PERTURBATIONS), dtype=float)
    coverage_axis.hlines(ypos, window_pct, subject_pct, color="#c7c7c7", lw=1.1, zorder=1)
    coverage_axis.scatter(
        window_pct, ypos - 0.08, s=25, marker="o", color="#4C78A8", label="Windows", zorder=3
    )
    coverage_axis.scatter(
        subject_pct, ypos + 0.08, s=25, marker="s", color="#7F7F7F", label="Subjects", zorder=3
    )
    for y, row, wpct, spct in zip(ypos, coverage.itertuples(), window_pct, subject_pct):
        coverage_axis.text(min(wpct + 2.2, 103), y - 0.08, f"{row.accepted_n}/{row.n}", va="center", fontsize=5.5)
        coverage_axis.text(
            min(spct + 2.2, 103),
            y + 0.08,
            f"{row.accepted_subjects}/{row.n_subjects}",
            va="center",
            fontsize=5.5,
            color="#555555",
        )
    coverage_axis.set_yticks(ypos, [labels[kind] for kind in PERTURBATIONS])
    coverage_axis.invert_yaxis()
    coverage_axis.set_xlim(0, 116)
    coverage_axis.set_xlabel("Accepted by 7-SQI gate at severity 1.6 (%)")
    coverage_axis.grid(axis="x", color="#e5e5e5", lw=0.6)
    coverage_axis.legend(fontsize=5.5, loc="lower right", handletextpad=0.35)
    coverage_axis.text(-0.22, 1.08, "b", transform=coverage_axis.transAxes, fontweight="bold", fontsize=9)

    x_column = (
        "subject_balanced_median_7sqi_distance"
        if "subject_balanced_median_7sqi_distance" in shown
        else "median_7sqi_distance"
    )
    y_column = (
        "subject_balanced_mean_delta_e31_gm_margin"
        if "subject_balanced_mean_delta_e31_gm_margin" in shown
        else "mean_delta_e31_gm_margin"
    )
    e_column = (
        "subject_balanced_sem_delta_e31_gm_margin"
        if "subject_balanced_sem_delta_e31_gm_margin" in shown
        else "sem_delta_e31_gm_margin"
    )
    for kind in PERTURBATIONS:
        part = shown.loc[shown["perturbation"].eq(kind)].sort_values("severity")
        x = np.r_[0.0, 100.0 * part[x_column].to_numpy(float) / SQI_L2_MAX]
        y = np.r_[0.0, part[y_column].to_numpy(float)]
        e = np.r_[0.0, part[e_column].to_numpy(float)]
        response_axis.plot(x, y, "o-", ms=3.1, lw=1.35, color=colors[kind], zorder=3)
        response_axis.errorbar(
            x[1:], y[1:], yerr=e[1:], fmt="none", ecolor=colors[kind], alpha=0.28, lw=0.7, capsize=1.2
        )
        end = part.iloc[-1]
        dx, dy, align = {
            "hf_burst": (7, 7, "left"),
            "emg_noise_floor": (-7, -14, "right"),
            "reset_spike": (-7, 7, "right"),
        }[kind]
        response_axis.annotate(
            f"{labels[kind]}  {int(end.accepted_n)}/{int(end.n)}",
            (x[-1], y[-1]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=align,
            va="center",
            color=colors[kind],
            fontsize=6,
            fontweight="bold",
        )
    response_axis.axhline(0, color="black", lw=0.7)
    response_axis.set_xlim(-1.5, 65)
    response_axis.set_ylim(-0.06, 1.08)
    response_axis.set_xlabel("Median global 7-SQI displacement (% of gate)")
    response_axis.set_ylabel(r"Mean change in $\log(P_{medium}/P_{good})$")
    response_axis.text(
        0.03,
        0.95,
        "HF/EMG: large margin shift\nwith small global-SQI change",
        transform=response_axis.transAxes,
        va="top",
        fontsize=6,
        color="#333333",
    )
    response_axis.text(
        0.97,
        0.08,
        "reset: larger SQI change,\nsmaller margin shift",
        transform=response_axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
        color="#555555",
    )
    response_axis.text(
        0.98,
        0.96,
        "severity 0 → 1.6; vertical bars: subject-level SEM",
        transform=response_axis.transAxes,
        ha="right",
        va="top",
        fontsize=5.5,
        color="#666666",
    )
    response_axis.grid(color="#e8e8e8", lw=0.55)
    response_axis.text(-0.10, 1.08, "c", transform=response_axis.transAxes, fontweight="bold", fontsize=9)
    _save(fig, output)


def _signals() -> tuple[np.ndarray, Path, str]:
    source_json = SPLIT_ROOT / "fold0" / "source_protocol.json"
    info = json.loads(source_json.read_text(encoding="utf-8"))
    source = Path(info["source_protocol"]) / "signals.npz"
    actual = _sha256(source)
    if actual != info["signals_sha256"]:
        raise RuntimeError("corrected source signal hash mismatch")
    return np.load(source, allow_pickle=True)["X"].astype(np.float32), source, actual


def smoke(device_name: str = "cpu") -> dict[str, Any]:
    test = _load_test_atlas()
    selected, shortage = _select_windows(test)
    models, test_ds, device, model_manifest = _load_models(device_name)
    signals, signal_path, signal_hash = _signals()
    wave = signals[int(selected.iloc[0]["idx"])]
    candidate, _ = _perturb(wave, PERTURBATIONS[0], 0, SEVERITIES[0])
    feat, qrs = _compute_sqi("corrected_cf_smoke", candidate, 0)
    sqi_context = _fit_corrected_sqi_context("cuda" if device.type == "cuda" else "cpu")
    sqi_context.mlp.predict(_transform_sqi(feat, sqi_context)[None, :])
    probs, _, _ = _ensemble_scores(models, np.stack([wave, candidate]), test_ds.channel_stats, device)
    result = {
        "status": "passed",
        "device": str(device),
        "selected_windows": int(len(selected)),
        "subjects": int(selected["subject_id"].nunique()),
        "shortage": shortage,
        "signal_path": str(signal_path.resolve()),
        "signal_sha256": signal_hash,
        "feature_count": len([key for key in feat if "__" in key]),
        "qrs_counts": [int(qrs["n_xqrs"]), int(qrs["n_gqrs"])],
        "lm_mlp_clean_alignment_max_abs_error": sqi_context.clean_alignment_max_abs_error,
        "probability_row_sums": probs.sum(axis=1).tolist(),
        **model_manifest,
    }
    print(json.dumps(result, indent=2))
    return result


def run(device_name: str = "cuda", force: bool = False) -> dict[str, Any]:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    output_json = RUN_ROOT / "corrected_local_noise_counterfactual.json"
    hash_manifest_path = RUN_ROOT / "corrected_local_noise_hash_manifest.json"
    if output_json.exists() and not force:
        result = json.loads(output_json.read_text(encoding="utf-8"))
        frozen_hashes = json.loads(hash_manifest_path.read_text(encoding="utf-8"))["outputs"]
        for path, digest in frozen_hashes.items():
            if not Path(path).exists() or _sha256(Path(path)) != digest:
                raise RuntimeError(f"frozen counterfactual output changed: {path}")
        print(json.dumps(result, indent=2))
        return result

    test = _load_test_atlas()
    selected, shortage = _select_windows(test)
    models, test_ds, device, model_manifest = _load_models(device_name)
    signals, signal_path, signal_hash = _signals()
    raw, summary, examples = _run_counterfactual(selected, models, test_ds, signals, device)

    outputs = {
        "raw": RUN_ROOT / "corrected_local_noise_raw.csv",
        "summary": RUN_ROOT / "corrected_local_noise_summary.csv",
        "selection": RUN_ROOT / "corrected_local_noise_selection.csv",
        "examples": RUN_ROOT / "corrected_local_noise_wave_examples.csv",
    }
    raw.to_csv(outputs["raw"], index=False)
    summary.to_csv(outputs["summary"], index=False)
    selected.to_csv(outputs["selection"], index=False)
    examples.to_csv(outputs["examples"], index=False)
    for key, source in list(outputs.items()):
        target = FROZEN_OUT / "figures" / "source_data" / f"fig_M19_{source.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        outputs[f"source_data_{key}"] = target

    figure_base = FROZEN_OUT / "figures" / FIGURE_NAME
    _figure(summary, examples, figure_base)
    figure_files = [figure_export_path(figure_base, ext) for ext in [".png", ".svg", ".pdf", ".tiff"]]
    all_outputs = [*outputs.values(), *figure_files]
    result = {
        "status": "passed",
        "scope": "post-hoc corrected Full Conformer local-noise mechanism diagnostic",
        "protocol": "30 metadata-only native good windows: two per each of 15 subjects; three-seed corrected Full Conformer probability ensemble",
        "figure_contract": {
            "core_conclusion": "HF and EMG perturbations produce a strong Full Conformer good-medium margin response despite small global seven-SQI displacement; reset spikes show the contrasting response pattern.",
            "evidence_chain": "local waveform intervention -> seven-SQI gate coverage -> joint SQI-versus-model response trajectory",
            "archetype": "asymmetric mixed-modality mechanism figure",
            "n_definition": "30 native good test windows, two metadata-only selections per each of 15 subjects",
            "spread": "mean and SEM across subject-level mean responses",
        },
        "selection_seed": SELECTION_SEED,
        "windows_per_subject": WINDOWS_PER_SUBJECT,
        "selected_windows": int(len(selected)),
        "selected_subjects": int(selected["subject_id"].nunique()),
        "subject_shortage": shortage,
        "perturbations": list(PERTURBATIONS),
        "severities": list(SEVERITIES),
        "global_sqi_contract": "seven real single-lead SQIs; QRS detector counts unchanged; normalized L2 <= 2.5 and per-SQI gates",
        "key_sqi_thresholds": KEY_THRESH,
        "raw_view_rebuild_max_abs_error": float(raw.attrs["view_rebuild_max_abs_error"]),
        "clean_e31_prediction_counts": raw.drop_duplicates("idx")["clean_e31_pred"].value_counts().to_dict(),
        "lm_mlp_prediction_path": raw.attrs["lm_mlp_prediction_path"],
        "lm_mlp_prediction_sha256": raw.attrs["lm_mlp_prediction_sha256"],
        "lm_mlp_clean_alignment_max_abs_error": float(
            raw.attrs["lm_mlp_clean_alignment_max_abs_error"]
        ),
        "test_atlas": str((SPLIT_ROOT / "fold0/original_region_atlas.csv").resolve()),
        "test_atlas_sha256": _sha256(SPLIT_ROOT / "fold0/original_region_atlas.csv"),
        "signal_path": str(signal_path.resolve()),
        "signal_sha256": signal_hash,
        "model_seeds": list(FORMAL_SEEDS),
        **model_manifest,
        "outputs": {key: str(path.resolve()) for key, path in outputs.items()},
        "figure": {path.suffix.lstrip("."): str(path.resolve()) for path in figure_files},
        "output_sha256": {str(path.resolve()): _sha256(path) for path in all_outputs},
        "hash_manifest": str(hash_manifest_path.resolve()),
    }
    write_json(output_json, result)
    write_json(
        hash_manifest_path,
        {
            "status": "frozen",
            "inputs": {
                result["test_atlas"]: result["test_atlas_sha256"],
                result["signal_path"]: result["signal_sha256"],
                result["checkpoint_manifest"]: result["checkpoint_manifest_sha256"],
                result["comparison"]: result["comparison_sha256"],
                result["lm_mlp_prediction_path"]: result["lm_mlp_prediction_sha256"],
                **{
                    str(Path(model_manifest["checkpoint_path"][seed]).resolve()): digest
                    for seed, digest in model_manifest["checkpoint_sha256"].items()
                },
            },
            "outputs": {
                **result["output_sha256"],
                str(output_json.resolve()): _sha256(output_json),
            },
        },
    )
    print(json.dumps(result, indent=2))
    return result


def redraw() -> dict[str, Any]:
    """Redraw the frozen mechanism figure without rerunning the experiment."""
    output_json = RUN_ROOT / "corrected_local_noise_counterfactual.json"
    hash_manifest_path = RUN_ROOT / "corrected_local_noise_hash_manifest.json"
    source = FROZEN_OUT / "figures/source_data"
    figure_base = FROZEN_OUT / "figures" / FIGURE_NAME
    summary = _summarize(pd.read_csv(source / "fig_M19_corrected_local_noise_raw.csv"))
    summary_paths = [
        RUN_ROOT / "corrected_local_noise_summary.csv",
        source / "fig_M19_corrected_local_noise_summary.csv",
    ]
    for path in summary_paths:
        summary.to_csv(path, index=False)
    _figure(summary, pd.read_csv(source / "fig_M19_corrected_local_noise_wave_examples.csv"), figure_base)
    result = json.loads(output_json.read_text(encoding="utf-8"))
    figures = [figure_export_path(figure_base, ext) for ext in (".png", ".svg", ".pdf", ".tiff")]
    result["scope"] = "post-hoc corrected Full Conformer local-noise mechanism diagnostic"
    result["protocol"] = "30 metadata-only native good windows: two per each of 15 subjects; three-seed corrected Full Conformer probability ensemble"
    result["figure_contract"]["core_conclusion"] = (
        "HF and EMG perturbations produce a strong Full Conformer good-medium margin response "
        "despite small global seven-SQI displacement; reset spikes show the contrasting response pattern."
    )
    result["figure_contract"]["evidence_chain"] = (
        "local waveform intervention -> seven-SQI gate coverage -> joint SQI-versus-model response trajectory"
    )
    result["figure_contract"]["spread"] = "mean and SEM across subject-level mean responses"
    result["figure"] = {path.suffix.lstrip("."): str(path.resolve()) for path in figures}
    changed = [*summary_paths, *figures]
    result["output_sha256"].update({str(path.resolve()): _sha256(path) for path in changed})
    write_json(output_json, result)
    manifest = json.loads(hash_manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"].update({str(path.resolve()): _sha256(path) for path in changed})
    manifest["outputs"][str(output_json.resolve())] = _sha256(output_json)
    write_json(hash_manifest_path, manifest)
    return {"status": "redrawn", "figure": result["figure"], "hash_manifest": str(hash_manifest_path.resolve())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Corrected Full Conformer local-noise counterfactual")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--redraw", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke(args.device)
    elif args.redraw:
        print(json.dumps(redraw(), indent=2), flush=True)
    else:
        run(args.device, args.force)


if __name__ == "__main__":
    main()
