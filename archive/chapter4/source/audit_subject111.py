from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb
from sklearn.metrics import confusion_matrix, f1_score

from src.supplemental_transformer_experiments.chapter4_evidence.common import ROOT, write_json
from src.transformer_pipeline.data.but_source import robust_normalize_window, resample_to_target


CLASSES = ("good", "medium", "bad")
SEEDS = (20260876, 20260877, 20260878)
AUDIT_SEED = 20260711
N_PER_CLASS = 12
BOOTSTRAPS = 2_000

BASE = ROOT / "outputs" / "transformer" / "supplemental" / "chapter4_evidence_frozen_final"
BUT = BASE / "revision" / "but"
SPLIT = BUT / "fixed_subject_holdout" / "fold0" / "original_region_atlas.csv"
PROCESSED = ROOT / "outputs" / "transformer" / "v116_e31" / "source" / "processed_butqdb"
RAW = ROOT / "data" / "external" / "butqdb_1_0_0"
AUDIT = BUT / "subject111_audit"
FIGURES = BASE / "figures"
SOURCE_DATA = FIGURES / "source_data"


def _metric_row(y: np.ndarray, pred: np.ndarray) -> dict[str, float | int]:
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    support = cm.sum(1)
    recall = np.divide(np.diag(cm), support, out=np.full(3, np.nan), where=support > 0)
    return {
        "n": int(len(y)),
        "accuracy": float(np.mean(y == pred)),
        "macro_f1": float(f1_score(y, pred, labels=np.flatnonzero(support), average="macro", zero_division=0)),
        "balanced_accuracy_supported": float(np.nanmean(recall)),
        "good_recall": float(recall[0]),
        "medium_recall": float(recall[1]),
        "bad_recall": float(recall[2]),
        "good_support": int(support[0]),
        "medium_support": int(support[1]),
        "bad_support": int(support[2]),
        "confusion": json.dumps(cm.tolist()),
    }


def _subject_metrics(frame: pd.DataFrame, model: str, source: str) -> pd.DataFrame:
    rows = []
    for subject, part in frame.groupby("subject_id", sort=True):
        rows.append({"source": source, "model": model, "subject_id": str(subject), **_metric_row(part.y.to_numpy(int), part.pred.to_numpy(int))})
    return pd.DataFrame(rows)


def _equal_subject(subject_rows: pd.DataFrame, model: str, source: str) -> dict[str, float | str]:
    metric_cols = ["accuracy", "macro_f1", "balanced_accuracy_supported", "good_recall", "medium_recall", "bad_recall"]
    return {"source": source, "model": model, **{name: float(subject_rows[name].mean(skipna=True)) for name in metric_cols}}


def _load_latest_full() -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    probs = []
    seed_frames = []
    base = None
    for seed in SEEDS:
        path = BUT / "class_subject_donor_sampler" / "full" / f"fold0_seed{seed}" / "test_predictions.npz"
        z = np.load(path, allow_pickle=True)
        if base is None:
            base = pd.DataFrame({"idx": z["idx"], "record_id": z["record_id"].astype(str), "subject_id": z["subject_id"].astype(str), "y": z["y"]})
        probs.append(z["probs"].astype(float))
        seed_frames.append(base.assign(pred=z["probs"].argmax(1), seed=seed))
    assert base is not None
    return base.assign(pred=np.mean(probs, axis=0).argmax(1)), seed_frames


def annotation_and_signal_audit(atlas: pd.DataFrame, sampled: pd.DataFrame) -> dict[str, object]:
    meta = pd.read_csv(PROCESSED / "metadata.csv")
    native111 = atlas[(atlas["subject_id"].astype(str) == "111") & atlas["v116_candidate_type"].eq("original_but")].copy()
    source_idx = native111["source_idx"].astype(int).to_numpy()
    linked = meta.iloc[source_idx].reset_index(drop=True)

    ann_path = RAW / "111001" / "111001_ANN.csv"
    ann = pd.read_csv(ann_path, header=None).iloc[:, -3:].copy()
    ann.columns = ["start_sample_1based", "end_sample_1based", "quality_raw"]
    ann = ann.dropna().astype(int)
    ann = ann[ann.quality_raw.isin([1, 2, 3])].reset_index(drop=True)
    header = wfdb.rdheader(str(RAW / "111001" / "111001_ECG"))
    fs = int(round(float(header.fs)))
    win = 10 * fs

    expected = []
    for segment_idx, row in ann.iterrows():
        start, end, quality = int(row.iloc[0]), int(row.iloc[1]), int(row.iloc[2])
        for k in range((end - start) // win):
            s0 = start + k * win
            expected.append((s0, s0 + win, quality, segment_idx))
    expected_set = {(a, b, q) for a, b, q, _ in expected}
    observed = {
        (int(round(row.start_sec * fs)), int(round(row.end_sec * fs)), int(row.label_raw))
        for row in meta[meta.subject_id.astype(str).eq("111")].itertuples(index=False)
    }

    margins = []
    label_impact = 0
    for row in linked.itertuples(index=False):
        s0, s1, q = int(round(row.start_sec * fs)), int(round(row.end_sec * fs)), int(row.label_raw)
        match = ann[(ann.quality_raw == q) & (ann.start_sample_1based <= s0) & (ann.end_sample_1based >= s1)]
        if match.empty:
            label_impact += 1
            continue
        seg = match.iloc[0]
        # Official ann_reader.m uses 1-based inclusive indices. In 0-based half-open
        # coordinates the annotated interval is [start-1, end).
        margins.append(min(s0 - (int(seg.start_sample_1based) - 1), int(seg.end_sample_1based) - s1) / fs)

    processed_x = np.load(PROCESSED / "signals.npz")["X"]
    source_info = json.loads((SPLIT.parent / "source_protocol.json").read_text(encoding="utf-8"))
    protocol_x = np.load(source_info["signals"])["X"]
    replay_max_abs = float(np.max(np.abs(protocol_x[native111.idx.astype(int).to_numpy()] - processed_x[source_idx, 0])))

    resample_diffs = []
    for row in sampled.itertuples(index=False):
        s0 = int(round(float(row.start_sec) * fs))
        rec = wfdb.rdrecord(str(RAW / "111001" / "111001_ECG"), sampfrom=s0, sampto=s0 + win, physical=True, channels=[0])
        rebuilt, _ = robust_normalize_window(resample_to_target(np.asarray(rec.p_signal[:, 0]), fs))
        resample_diffs.append(float(np.max(np.abs(rebuilt - processed_x[int(row.source_idx), 0]))))

    return {
        "record_id": "111001",
        "header_fs_hz": fs,
        "target_fs_hz": 125,
        "resample_ratio": "1/8",
        "window_raw_samples": win,
        "window_target_samples": 1250,
        "annotation_segments": int(len(ann)),
        "processed_windows": int(meta.subject_id.astype(str).eq("111").sum()),
        "pipeline_expected_windows": int(len(expected)),
        "expected_vs_processed_exact": expected_set == observed,
        "atlas_record_match": bool(np.all(linked.record_id.astype(str).to_numpy() == native111.record_id.astype(str).to_numpy())),
        "atlas_subject_match": bool(np.all(linked.subject_id.astype(str).to_numpy() == native111.subject_id.astype(str).to_numpy())),
        "atlas_class_match": bool(np.all(linked.y_class.astype(str).to_numpy() == native111.class_name.astype(str).to_numpy())),
        "raw_to_class_mapping": {"1": "good", "2": "medium", "3": "bad"},
        "official_index_convention": "1-based inclusive (official ann_reader.m)",
        "pipeline_index_convention": "annotation values passed directly as 0-based WFDB sampfrom and half-open sampto",
        "systematic_offset_raw_samples": 1,
        "systematic_offset_ms": 1.0,
        "selected_window_label_changes_from_offset": int(label_impact),
        "minimum_corrected_annotation_margin_sec": float(min(margins)),
        "native_replay_max_abs_signal_difference": replay_max_abs,
        "sampled_raw_resample_max_abs_difference": float(max(resample_diffs)),
    }


def make_contact_sheets(sampled: pd.DataFrame, waveforms: np.ndarray) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    palette = {"medium": "#D08A24", "bad": "#C4514A"}
    t = np.arange(waveforms.shape[-1]) / 125.0
    for cls in ("medium", "bad"):
        part = sampled[sampled.class_name.eq(cls)].reset_index(drop=True)
        fig, axes = plt.subplots(4, 3, figsize=(7.2, 8.2), sharex=True)
        for ax, row in zip(axes.flat, part.itertuples(index=False)):
            x = waveforms[int(row.atlas_idx)]
            ax.plot(t, x, color=palette[cls], lw=0.55)
            preds = f"C:{row.cnn_pred[0]} F:{row.full_pred[0]} A:{row.class_only_pred[0]} R:{row.raw_only_pred[0]}"
            ax.set_title(
                f"idx {row.idx} | t={row.start_sec:.1f} s\ntrue {cls} | {preds} | newF:{row.latest_full_pred[0]}",
                fontsize=5.2,
                loc="center",
            )
            ax.set_xlim(0, 10)
            ax.tick_params(labelsize=5, length=2)
            ax.grid(axis="x", color="#E5E5E5", lw=0.35)
        fig.supxlabel("Time in 10-s model-input window (s)", fontsize=7)
        fig.supylabel("Robust-normalized ECG amplitude", fontsize=7)
        fig.suptitle(f"Subject 111: fixed random audit sample of 12 {cls} windows", fontsize=9, fontweight="bold")
        fig.tight_layout(rect=(0.02, 0.02, 1, 0.97))
        stem = FIGURES / f"fig_R4_subject111_{cls}_window_audit"
        fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight")
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
        plt.close(fig)


def run() -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    atlas = pd.read_csv(SPLIT, low_memory=False)
    native = atlas[atlas.v116_candidate_type.eq("original_but")].copy()
    native["subject_id"] = native.subject_id.astype(str)
    test = native[native.split.eq("test")].copy()

    counts = test.groupby(["subject_id", "class_name"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    counts["total"] = counts.sum(axis=1)
    class_totals = counts[list(CLASSES)].sum(axis=0)
    for cls in CLASSES:
        counts[f"{cls}_share_of_test"] = counts[cls] / class_totals[cls]
    counts.reset_index().to_csv(AUDIT / "test_subject_class_contribution.csv", index=False)

    old = pd.read_csv(BUT / "record_id_sampler_audit_ensemble_predictions.csv")
    old["subject_id"] = old.subject_id.astype(str)
    old["pred"] = old[["p_good", "p_medium", "p_bad"]].to_numpy().argmax(1)
    model_names = ["cnn", "full", "class_only", "raw_only"]
    wide = old.pivot(index="idx", columns="model", values="pred").reindex(columns=model_names)
    truth = old.drop_duplicates("idx").set_index("idx")[["y", "subject_id"]].reindex(wide.index)
    errors = wide.ne(truth.y, axis=0)
    overlap = []
    for a in model_names:
        for b in model_names:
            union = int((errors[a] | errors[b]).sum())
            overlap.append({"model_a": a, "model_b": b, "both_wrong": int((errors[a] & errors[b]).sum()), "either_wrong": union, "jaccard": float((errors[a] & errors[b]).sum() / union)})
    pd.DataFrame(overlap).to_csv(AUDIT / "four_model_error_jaccard.csv", index=False)
    pattern = errors.astype(int).copy()
    pattern["wrong_models"] = errors.sum(axis=1)
    pattern["all_four_wrong"] = errors.all(axis=1)
    pattern["subject_id"] = truth.subject_id
    pattern.reset_index().to_csv(AUDIT / "four_model_error_patterns.csv", index=False)

    latest, seed_frames = _load_latest_full()
    per_subject = []
    for model in model_names:
        per_subject.append(_subject_metrics(old[old.model.eq(model)], model, "record_id_sampler_bug_audit"))
    latest_subject = _subject_metrics(latest, "full", "corrected_sampler_ensemble")
    per_subject.append(latest_subject)
    per_subject_df = pd.concat(per_subject, ignore_index=True)
    per_subject_df.to_csv(AUDIT / "per_subject_metrics.csv", index=False)

    equal_rows = []
    for (source, model), part in per_subject_df.groupby(["source", "model"], sort=False):
        equal_rows.append(_equal_subject(part, model, source))
    equal_df = pd.DataFrame(equal_rows)
    equal_df.to_csv(AUDIT / "equal_subject_metrics.csv", index=False)

    seed_equal = []
    for frame, seed in zip(seed_frames, SEEDS):
        sm = _subject_metrics(frame, "full", f"corrected_sampler_seed_{seed}")
        seed_equal.append({"seed": seed, **_equal_subject(sm, "full", "corrected_sampler")})
    seed_equal_df = pd.DataFrame(seed_equal)
    seed_equal_df.to_csv(AUDIT / "latest_full_seed_equal_subject_metrics.csv", index=False)

    rng = np.random.default_rng(AUDIT_SEED)
    subject_ids = latest_subject.subject_id.to_numpy(str)
    metric_cols = ["accuracy", "macro_f1", "balanced_accuracy_supported", "good_recall", "medium_recall", "bad_recall"]
    boot = {name: [] for name in metric_cols}
    for _ in range(BOOTSTRAPS):
        draw = latest_subject.set_index("subject_id").loc[rng.choice(subject_ids, len(subject_ids), replace=True)]
        for name in metric_cols:
            boot[name].append(float(draw[name].mean(skipna=True)))
    bootstrap = {name: {"point": float(latest_subject[name].mean(skipna=True)), "ci95": np.nanquantile(values, [0.025, 0.975]).tolist()} for name, values in boot.items()}
    write_json(AUDIT / "equal_subject_cluster_bootstrap.json", bootstrap)

    subject111 = test[(test.subject_id.eq("111")) & test.class_name.isin(["medium", "bad"])].copy()
    chosen = []
    rng = np.random.default_rng(AUDIT_SEED)
    for cls in ("medium", "bad"):
        chosen.extend(rng.choice(subject111[subject111.class_name.eq(cls)].index.to_numpy(), N_PER_CLASS, replace=False).tolist())
    sampled = atlas.loc[chosen].copy()
    sampled["atlas_idx"] = sampled.index.astype(int)
    meta = pd.read_csv(PROCESSED / "metadata.csv")
    sampled_meta = meta.iloc[sampled.source_idx.astype(int)].reset_index(drop=True)
    sampled = sampled.reset_index(drop=True)
    for col in ["start_sec", "end_sec", "label_raw", "window_id", "fs_original"]:
        sampled[col] = sampled_meta[col].to_numpy()
    for model in model_names:
        pred_map = wide[model]
        sampled[f"{model}_pred"] = sampled.idx.map(pred_map).map(dict(enumerate(CLASSES)))
    latest_map = latest.set_index("idx").pred.map(dict(enumerate(CLASSES)))
    sampled["latest_full_pred"] = sampled.idx.map(latest_map)
    sampled["four_wrong_count"] = sampled.idx.map(errors.sum(axis=1))
    sampled["all_four_wrong"] = sampled.idx.map(errors.all(axis=1))

    audit_summary = annotation_and_signal_audit(atlas, sampled)
    write_json(AUDIT / "annotation_sampling_alignment_audit.json", audit_summary)

    source_info = json.loads((SPLIT.parent / "source_protocol.json").read_text(encoding="utf-8"))
    protocol_x = np.load(source_info["signals"])["X"]
    sampled.to_csv(SOURCE_DATA / "fig_R4_subject111_window_audit_manifest.csv", index=False)
    waveform_rows = []
    for row in sampled.itertuples(index=False):
        for sample_i, amplitude in enumerate(protocol_x[int(row.atlas_idx)]):
            waveform_rows.append({"idx": int(row.idx), "class_name": row.class_name, "time_sec": sample_i / 125.0, "amplitude": float(amplitude)})
    pd.DataFrame(waveform_rows).to_csv(SOURCE_DATA / "fig_R4_subject111_window_audit_waveforms.csv", index=False)
    make_contact_sheets(sampled, protocol_x)

    summary = {
        "audit_seed": AUDIT_SEED,
        "sampled_windows": int(len(sampled)),
        "subject111_test_counts": counts.loc["111", list(CLASSES)].astype(int).to_dict(),
        "subject111_test_shares": {cls: float(counts.loc["111", f"{cls}_share_of_test"]) for cls in CLASSES},
        "four_model_error_counts": {model: int(errors[model].sum()) for model in model_names},
        "all_four_wrong": int(errors.all(axis=1).sum()),
        "all_four_wrong_same_prediction": int((errors.all(axis=1) & wide.nunique(axis=1).eq(1)).sum()),
        "at_least_three_wrong": int((errors.sum(axis=1) >= 3).sum()),
        "subject111_all_four_wrong": int(errors[truth.subject_id.eq("111")].all(axis=1).sum()),
        "annotation_sampling_alignment": audit_summary,
        "latest_full_equal_subject": _equal_subject(latest_subject, "full", "corrected_sampler_ensemble"),
        "latest_full_seed_mean": {name: float(seed_equal_df[name].mean()) for name in metric_cols},
        "latest_full_seed_sd": {name: float(seed_equal_df[name].std(ddof=1)) for name in metric_cols},
    }
    write_json(AUDIT / "subject111_audit_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run()
