from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pywt
from scipy.spatial.distance import cdist, pdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .common import Paths, write_json
from .revision import SELECTION_SEEDS
from .seta_sqi import _run_sqi, _write_workspace, arm_dir, revision_fixed_generated


def raw_audit_representation(signals: np.ndarray, fs: float = 125.0) -> np.ndarray:
    x = np.asarray(signals, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"expected [records,time,leads], got {x.shape}")
    x = x - np.median(x, axis=1, keepdims=True)
    scale = np.median(np.abs(x), axis=1, keepdims=True) * 1.4826
    x = x / np.maximum(scale, 1e-4)
    # Bound near-flat leads with isolated spikes after robust scaling. Without
    # this fixed winsorization, SWD is numerically dominated by a vanishing MAD.
    x = np.clip(x, -20.0, 20.0)
    freq = np.fft.rfftfreq(x.shape[1], 1.0 / fs)
    power = np.abs(np.fft.rfft(x, axis=1)) ** 2
    bins = np.linspace(0.5, 40.0, 33)
    features: list[np.ndarray] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (freq >= lo) & (freq < hi)
        features.append(np.log1p(power[:, mask, :].mean(axis=1)))
    total = np.maximum(power[:, (freq >= 0.5) & (freq < 40.0), :].sum(axis=1), 1e-8)
    for lo, hi in ((0.5, 1), (1, 5), (5, 15), (15, 30), (30, 40)):
        features.append(power[:, (freq >= lo) & (freq < hi), :].sum(axis=1) / total)
    wavelet = pywt.wavedec(x, "db4", level=5, axis=1)
    wavelet_energy = [np.mean(coeff * coeff, axis=1) for coeff in wavelet]
    wavelet_total = np.maximum(np.sum(wavelet_energy, axis=0), 1e-8)
    features.extend([energy / wavelet_total for energy in wavelet_energy])
    for lag in (25, 50, 75, 100):
        features.append(np.mean(x[:, :-lag, :] * x[:, lag:, :], axis=1))
    template_lags = np.arange(30, min(151, x.shape[1] - 1), 5, dtype=int)
    template_corr = np.stack([np.mean(x[:, :-lag, :] * x[:, lag:, :], axis=1) for lag in template_lags], axis=1)
    best_lag_pos = np.argmax(template_corr, axis=1)
    features.append(np.max(template_corr, axis=1))
    features.append(template_lags[best_lag_pos] / fs)
    features.extend(
        [
            np.sqrt(np.mean(x * x, axis=1)),
            np.percentile(x, 99, axis=1) - np.percentile(x, 1, axis=1),
            np.percentile(np.abs(np.diff(x, axis=1)), 95, axis=1),
        ]
    )
    per_lead = np.stack(features, axis=1)
    return np.concatenate([np.median(per_lead, axis=2), np.subtract(*np.percentile(per_lead, [75, 25], axis=2))], axis=1).astype(np.float32)


def _mmd(x: np.ndarray, y: np.ndarray) -> float:
    pooled = np.concatenate([x, y], axis=0)
    dist = pdist(pooled, metric="sqeuclidean")
    positive = dist[dist > 0]
    gamma = 1.0 / max(float(np.median(positive)) if len(positive) else 1.0, 1e-8)
    kxx = np.exp(-gamma * cdist(x, x, "sqeuclidean"))
    kyy = np.exp(-gamma * cdist(y, y, "sqeuclidean"))
    kxy = np.exp(-gamma * cdist(x, y, "sqeuclidean"))
    return float(kxx.mean() + kyy.mean() - 2.0 * kxy.mean())


def _swd(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, projections: int = 128) -> float:
    directions = rng.normal(size=(x.shape[1], projections))
    directions /= np.maximum(np.linalg.norm(directions, axis=0, keepdims=True), 1e-12)
    px = np.sort(x @ directions, axis=0)
    py = np.sort(y @ directions, axis=0)
    return float(np.mean(np.abs(px - py)))


def _c2st(x: np.ndarray, y: np.ndarray, gx: np.ndarray, gy: np.ndarray, seed: int) -> float:
    data = np.concatenate([x, y], axis=0)
    label = np.concatenate([np.zeros(len(x), dtype=int), np.ones(len(y), dtype=int)])
    groups = np.concatenate([np.asarray(gx).astype(str), np.char.add("gen:", np.asarray(gy).astype(str))])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = np.zeros(len(label), dtype=float)
    for train, test in cv.split(data, label, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed))
        model.fit(data[train], label[train])
        scores[test] = model.predict_proba(data[test])[:, 1]
    auc = float(roc_auc_score(label, scores))
    return max(auc, 1.0 - auc)


def _groups(pool: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    chosen = pool.iloc[idx]
    out = []
    for _, row in chosen.iterrows():
        if str(row.candidate_type) == "ptb12_morph":
            out.append(f"ptb:{row.ptb_patient_id}")
        else:
            out.append(f"donor:{row.source_record_id}")
    return np.asarray(out, dtype=object)


def _metric_replicates(
    audit: np.ndarray,
    generated: np.ndarray,
    audit_groups: np.ndarray,
    generated_groups: np.ndarray,
    *,
    seed: int,
    repeats: int = 200,
) -> dict[str, float]:
    def group_balanced_indices(groups: np.ndarray, n_rows: int) -> np.ndarray:
        labels = np.asarray(groups).astype(str)
        unique = np.unique(labels)
        chosen_groups = rng.choice(unique, size=n_rows, replace=True)
        return np.asarray([rng.choice(np.flatnonzero(labels == group)) for group in chosen_groups], dtype=int)

    rng = np.random.default_rng(seed)
    center = np.nanmedian(audit, axis=0)
    q25, q75 = np.nanpercentile(audit, [25, 75], axis=0)
    scale = (q75 - q25) / 1.349
    fallback = np.nanstd(audit, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    audit = np.nan_to_num((audit - center) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    generated = np.nan_to_num((generated - center) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    n = min(len(audit), len(generated))
    rows = []
    for rep in range(repeats):
        ia = group_balanced_indices(audit_groups, n)
        ig = group_balanced_indices(generated_groups, n)
        x, y = audit[ia], generated[ig]
        baseline_a = audit[group_balanced_indices(audit_groups, n)]
        baseline_b = audit[group_balanced_indices(audit_groups, n)]
        rows.append((_mmd(x, y), _swd(x, y, rng), _mmd(baseline_a, baseline_b)))
    values = np.asarray(rows)
    # C2ST is run once on an equal-size, donor-balanced sample because its own grouped CV supplies resampling.
    ia = group_balanced_indices(audit_groups, n)
    ig = group_balanced_indices(generated_groups, n)
    return {
        "c2st_auc": _c2st(audit[ia], generated[ig], audit_groups[ia], generated_groups[ig], seed),
        "rbf_mmd": float(values[:, 0].mean()),
        "swd": float(values[:, 1].mean()),
        "within_native_mmd": float(values[:, 2].mean()),
        "delta_mmd": float((values[:, 0] - values[:, 2]).mean()),
    }


def _fixed_for_fold(paths: Paths, root: Path, anchor_acceptable: set[str], seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    cache = root / f"fixed_current_s{seed}"
    frame_path = cache / "generated.csv"
    signal_path = cache / "signals.npz"
    if frame_path.exists() and signal_path.exists():
        return pd.read_csv(frame_path), np.load(signal_path)["X"].astype(np.float32)
    protocol = pd.read_csv(paths.seta / "data" / "protocol_gapfill.csv")
    frame, signals = revision_fixed_generated(
        protocol,
        seed=seed,
        eligible_record_ids=anchor_acceptable,
        n=383,
    )
    cache.mkdir(parents=True, exist_ok=True)
    frame.to_csv(frame_path, index=False)
    np.savez_compressed(signal_path, X=signals)
    write_json(
        cache / "manifest.json",
        {
            "seed": seed,
            "generated_n": len(frame),
            "unique_train_acceptable_donors": int(frame["source_record_id"].nunique()),
            "noise_counts": frame["noise_type"].value_counts().to_dict(),
            "official_validation_test_donor_overlap": 0,
            "contract": "current anchor train acceptable donor + NSTDB EM/MA at -6 dB; no replacement of donors",
        },
    )
    return frame, signals


def _workspace_84(root: Path, frame: pd.DataFrame, signals: np.ndarray) -> pd.DataFrame:
    feature_path = root / "features" / "record84.parquet"
    if not feature_path.exists():
        protocol = pd.DataFrame(
            {
                "record_id": frame["record_id"].astype(str),
                "source_record_id": frame["source_record_id"].astype(str),
                "split": "train",
                "quality_record": "generated_unacceptable",
                "y": 0,
                "generated": 1,
                "candidate_type": frame["candidate_type"].astype(str),
            }
        )
        _write_workspace(root, protocol, signals)
        _run_sqi(root, force=False)
    protocol = pd.read_csv(root / "protocol.csv", usecols=["record_id", "orig_record_id"])
    features = pd.read_parquet(feature_path).drop(columns=["y"], errors="ignore")
    features["record_id"] = features["record_id"].astype(str)
    protocol["record_id"] = protocol["record_id"].astype(str)
    return features.merge(protocol, on="record_id", how="inner").rename(columns={"orig_record_id": "candidate_record_id"})


def _native_84(paths: Paths) -> pd.DataFrame:
    root = arm_dir(paths, "native_imbalanced")
    protocol = pd.read_csv(root / "protocol.csv", usecols=["record_id", "orig_record_id", "split", "y"])
    features = pd.read_parquet(root / "features" / "record84.parquet").drop(columns=["y"], errors="ignore")
    features["record_id"] = features["record_id"].astype(str)
    protocol["record_id"] = protocol["record_id"].astype(str)
    protocol["orig_record_id"] = protocol["orig_record_id"].astype(str)
    return features.merge(protocol, on="record_id", how="inner")


def _impute(reference: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    med = np.nanmedian(reference, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return tuple(np.where(np.isfinite(value), value, med[None, :]) for value in arrays)


def _transfer_metrics(anchor_acceptable: np.ndarray, generated_poor: np.ndarray, audit_acceptable: np.ndarray, audit_poor: np.ndarray) -> dict[str, float]:
    model = make_pipeline(StandardScaler(), SVC(C=1.0, gamma=0.14, kernel="rbf", probability=True, random_state=0))
    train_x = np.concatenate([anchor_acceptable, generated_poor])
    train_y = np.concatenate([np.zeros(len(anchor_acceptable), dtype=int), np.ones(len(generated_poor), dtype=int)])
    model.fit(train_x, train_y)
    test_x = np.concatenate([audit_acceptable, audit_poor])
    test_y = np.concatenate([np.zeros(len(audit_acceptable), dtype=int), np.ones(len(audit_poor), dtype=int)])
    score = model.predict_proba(test_x)[:, list(model[-1].classes_).index(1)]
    acceptable_score = score[test_y == 0]
    threshold = float(np.quantile(acceptable_score, 0.95, method="higher"))
    poor_mask = test_y == 1
    return {
        "quality_transfer_auc": float(roc_auc_score(test_y, score)),
        "poor_recall_at_audit_sp95": float(np.mean(score[poor_mask] >= threshold)),
        "audit_acceptable_specificity": float(np.mean(acceptable_score < threshold)),
        "audit_sp95_threshold": threshold,
    }


def _sqi84_audit(
    paths: Paths,
    root: Path,
    *,
    selection_root: Path | None = None,
    smc_label: str = "smc",
) -> pd.DataFrame:
    selection_root = selection_root or root
    final_pool = pd.read_csv(root / "final_candidate_pool.csv")
    final_x = np.load(root / "final_candidate_pool_signals.npz")["X"].astype(np.float32)
    master = _workspace_84(root / "sqi84_master", final_pool, final_x)
    feature_cols = [c for c in master.columns if "__" in c]
    selected_cols = [c for c in feature_cols if c.split("__", 1)[1] in {"bSQI", "basSQI", "kSQI", "sSQI", "fSQI"}]
    master_by_id = master.set_index("candidate_record_id")
    native = _native_84(paths)
    native_by_id = native.set_index("orig_record_id")
    manifest = pd.read_csv(root / "cross_audit_manifest.csv")
    rows: list[dict[str, Any]] = []
    for fold in range(2):
        pool = pd.read_csv(root / f"fold{fold}" / "candidate_pool.csv")
        pool_x = np.load(root / f"fold{fold}" / "candidate_pool_signals.npz")["X"].astype(np.float32)
        missing = ~pool["record_id"].astype(str).isin(master_by_id.index.astype(str))
        extra = _workspace_84(root / f"fold{fold}" / "sqi84_anchor_only_v1", pool.loc[missing].reset_index(drop=True), pool_x[missing.to_numpy()]) if missing.any() else pd.DataFrame()
        all_features = pd.concat([master, extra], ignore_index=True).drop_duplicates("candidate_record_id").set_index("candidate_record_id")
        audit_poor = manifest.loc[
            manifest["split"].eq("train") & manifest["generated"].astype(int).eq(0) & manifest["y"].astype(int).eq(0) & manifest["revision_fold"].eq(fold)
        ]
        anchor_poor = manifest.loc[
            manifest["split"].eq("train") & manifest["generated"].astype(int).eq(0) & manifest["y"].astype(int).eq(0) & manifest["revision_fold"].ne(fold)
        ]
        audit_acceptable = manifest.loc[
            manifest["split"].eq("train") & manifest["generated"].astype(int).eq(0) & manifest["y"].astype(int).eq(1) & manifest["revision_fold"].eq(fold)
        ]
        anchor_acceptable = manifest.loc[
            manifest["split"].eq("train") & manifest["generated"].astype(int).eq(0) & manifest["y"].astype(int).eq(1) & manifest["revision_fold"].ne(fold)
        ]
        audit_x = native_by_id.loc[audit_poor["record_id"].astype(str), feature_cols].to_numpy(float)
        anchor_x = native_by_id.loc[anchor_poor["record_id"].astype(str), feature_cols].to_numpy(float)
        fixed_frame, fixed_signals = _fixed_for_fold(
            paths,
            root,
            set(manifest.loc[manifest["split"].eq("train") & manifest["y"].astype(int).eq(1) & manifest["revision_fold"].ne(fold), "record_id"].astype(str)),
            20260876 + fold,
        )
        fixed_features = _workspace_84(root / f"fold{fold}" / "sqi84_fixed_current", fixed_frame, fixed_signals).set_index("candidate_record_id")
        fixed_x = fixed_features.loc[fixed_frame["record_id"].astype(str), feature_cols].to_numpy(float)
        anchor_x, audit_x, fixed_x = _impute(anchor_x, anchor_x, audit_x, fixed_x)
        anchor_accept_selected = native_by_id.loc[anchor_acceptable["record_id"].astype(str), selected_cols].to_numpy(float)
        audit_accept_selected = native_by_id.loc[audit_acceptable["record_id"].astype(str), selected_cols].to_numpy(float)
        audit_poor_selected = native_by_id.loc[audit_poor["record_id"].astype(str), selected_cols].to_numpy(float)
        anchor_poor_selected = native_by_id.loc[anchor_poor["record_id"].astype(str), selected_cols].to_numpy(float)
        fixed_selected = fixed_features.loc[fixed_frame["record_id"].astype(str), selected_cols].to_numpy(float)
        anchor_accept_selected, audit_accept_selected, audit_poor_selected, anchor_poor_selected, fixed_selected = _impute(
            anchor_accept_selected, anchor_accept_selected, audit_accept_selected, audit_poor_selected, anchor_poor_selected, fixed_selected
        )
        native_metrics = _metric_replicates(
            audit_x,
            anchor_x,
            audit_poor["record_id"].astype(str).to_numpy(),
            anchor_poor["record_id"].astype(str).to_numpy(),
            seed=20260876 + fold,
        )
        native_metrics.update(
            _transfer_metrics(anchor_accept_selected, anchor_poor_selected, audit_accept_selected, audit_poor_selected)
        )
        rows.append({"fold": fold, "selection_seed": 20260876, "construction": "native_imbalanced", **native_metrics})
        fixed_metrics = _metric_replicates(
            audit_x,
            fixed_x,
            audit_poor["record_id"].astype(str).to_numpy(),
            fixed_frame["source_record_id"].astype(str).to_numpy(),
            seed=20260876 + fold,
        )
        fixed_metrics.update(_transfer_metrics(anchor_accept_selected, fixed_selected, audit_accept_selected, audit_poor_selected))
        rows.append({"fold": fold, "selection_seed": 20260876, "construction": "fixed_synthetic", "candidate_pool_n": len(fixed_frame), "unique_source_n": int(fixed_frame["source_record_id"].astype(str).nunique()), **fixed_metrics})
        for selection_seed in SELECTION_SEEDS:
            for construction in ("random", "smc"):
                idx = pd.read_csv(selection_root / f"fold{fold}" / f"{construction}_s{selection_seed}.csv")["pool_index"].to_numpy(int)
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
                    seed=selection_seed + fold * 1009,
                )
                metrics.update(_transfer_metrics(anchor_accept_selected, gen_selected, audit_accept_selected, audit_poor_selected))
                rows.append({"fold": fold, "selection_seed": selection_seed, "construction": smc_label if construction == "smc" else construction, **metrics})
    return pd.DataFrame(rows)


def run(
    paths: Paths,
    *,
    force: bool = False,
    root: Path | None = None,
    selection_root: Path | None = None,
    audit_out: Path | None = None,
    smc_label: str = "smc",
) -> dict[str, Any]:
    root = root or paths.out / "revision_v2" / "seta" / "smc_anchor_repair"
    selection_root = selection_root or root
    audit_out = audit_out or root / "audit"
    audit_out.mkdir(parents=True, exist_ok=True)
    out_path = audit_out / "seta_revision_cross_audit_raw.csv"
    sqi84_path = audit_out / "seta_revision_cross_audit_84sqi.csv"
    if out_path.exists() and sqi84_path.exists() and not force:
        return {"rows": len(pd.read_csv(out_path)), "raw_table": str(out_path), "sqi84_table": str(sqi84_path)}
    manifest = pd.read_csv(root / "cross_audit_manifest.csv")
    base_signals = np.load(paths.seta / "data" / "signals.npz", allow_pickle=True)["X"].astype(np.float32)
    rows: list[dict[str, Any]] = []
    for fold in range(2):
        audit_rows = manifest.loc[
            manifest["split"].eq("train")
            & manifest["generated"].astype(int).eq(0)
            & manifest["y"].astype(int).eq(0)
            & manifest["revision_fold"].eq(fold)
        ]
        anchor_acceptable = set(
            manifest.loc[
                manifest["split"].eq("train")
                & manifest["generated"].astype(int).eq(0)
                & manifest["y"].astype(int).eq(1)
                & manifest["revision_fold"].ne(fold),
                "record_id",
            ].astype(str)
        )
        audit_idx = audit_rows.index.to_numpy(dtype=int)
        audit_rep = raw_audit_representation(base_signals[audit_idx])
        audit_groups = audit_rows["record_id"].astype(str).to_numpy()
        anchor_rows = manifest.loc[
            manifest["split"].eq("train")
            & manifest["generated"].astype(int).eq(0)
            & manifest["y"].astype(int).eq(0)
            & manifest["revision_fold"].ne(fold)
        ]
        anchor_idx = anchor_rows.index.to_numpy(dtype=int)
        anchor_rep = raw_audit_representation(base_signals[anchor_idx])
        rows.append(
            {
                "fold": fold,
                "selection_seed": 20260876,
                "construction": "native_imbalanced",
                **_metric_replicates(
                    audit_rep,
                    anchor_rep,
                    audit_groups,
                    anchor_rows["record_id"].astype(str).to_numpy(),
                    seed=20260876 + fold,
                ),
            }
        )
        pool = pd.read_csv(root / f"fold{fold}" / "candidate_pool.csv")
        pool_x = np.load(root / f"fold{fold}" / "candidate_pool_signals.npz")["X"].astype(np.float32)
        pool_rep = raw_audit_representation(pool_x)
        fixed_frame, fixed_x = _fixed_for_fold(paths, root, anchor_acceptable, 20260876 + fold)
        fixed_rep = raw_audit_representation(fixed_x)
        fixed_metrics = _metric_replicates(
            audit_rep,
            fixed_rep,
            audit_groups,
            fixed_frame["source_record_id"].astype(str).to_numpy(),
            seed=20260876 + fold,
        )
        rows.append({"fold": fold, "selection_seed": 20260876, "construction": "fixed_synthetic", "candidate_pool_n": len(fixed_frame), "unique_source_n": int(fixed_frame["source_record_id"].astype(str).nunique()), **fixed_metrics})
        for selection_seed in SELECTION_SEEDS:
            for construction in ("random", "smc"):
                idx = pd.read_csv(selection_root / f"fold{fold}" / f"{construction}_s{selection_seed}.csv")["pool_index"].to_numpy(dtype=int)
                metrics = _metric_replicates(
                    audit_rep,
                    pool_rep[idx],
                    audit_groups,
                    _groups(pool, idx),
                    seed=selection_seed + fold * 1009,
                )
                rows.append({"fold": fold, "selection_seed": selection_seed, "construction": smc_label if construction == "smc" else construction, **metrics})
    frame = pd.DataFrame(rows)
    frame.to_csv(out_path, index=False)
    summary = frame.groupby("construction")[["c2st_auc", "rbf_mmd", "swd", "delta_mmd"]].agg(["mean", "min", "max"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary_path = audit_out / "seta_revision_cross_audit_raw_summary.csv"
    summary.to_csv(summary_path)
    sqi84 = _sqi84_audit(paths, root, selection_root=selection_root, smc_label=smc_label)
    sqi84.to_csv(sqi84_path, index=False)
    sqi84_summary = sqi84.groupby("construction")[["c2st_auc", "rbf_mmd", "swd", "delta_mmd", "quality_transfer_auc", "poor_recall_at_audit_sp95", "audit_acceptable_specificity"]].agg(["mean", "min", "max"])
    sqi84_summary.columns = [f"{metric}_{stat}" for metric, stat in sqi84_summary.columns]
    sqi84_summary_path = audit_out / "seta_revision_cross_audit_84sqi_summary.csv"
    sqi84_summary.to_csv(sqi84_summary_path)
    result = {
        "rows": len(frame),
        "raw_table": str(out_path),
        "raw_summary": str(summary_path),
        "sqi84_table": str(sqi84_path),
        "sqi84_summary": str(sqi84_summary_path),
        "selection_root": str(selection_root),
        "raw_representation": "fixed 0.5-40 Hz log-PSD, db4 wavelet-band energy, autocorrelation/template-period, and morphology summaries after per-lead median/MAD scaling and +/-20 winsorization; lead median/IQR aggregation",
    }
    write_json(audit_out / "summary.json", result)
    print(json.dumps(result, indent=2))
    return result
