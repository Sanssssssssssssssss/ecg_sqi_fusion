from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .common import write_json
from .revision import _distance_terms, energy_numpy
from .revision_audit import _mmd, _swd
from .revision_but import BUT_CONSTRUCTION_FEATURES, _but_robust_arrays
from .revision_seta import _sp95_threshold


CLASSES = ("medium", "bad")
KINDS = ("random", "smc")
SEEDS = (20260876, 20260877, 20260878)
SQI7 = tuple(f"sqi_{name}" for name in ("iSQI", "bSQI", "pSQI", "sSQI", "kSQI", "fSQI", "basSQI"))
INVALID_STATUS = "historical_invalid_descendant_leakage"


class DescendantLeakageError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _id(value: Any) -> str | None:
    if pd.isna(value) or str(value).strip().lower() in {"", "nan", "none"}:
        return None
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value).strip()


def _candidate_type(frame: pd.DataFrame) -> pd.Series:
    return frame.get("v116_candidate_type", pd.Series("original_but", index=frame.index)).fillna("original_but").astype(str)


def _source_window(row: pd.Series) -> str | None:
    explicit = _id(row.get("source_window_id"))
    if explicit is not None:
        return explicit
    column = {
        "but_native_morph": "v116_native_donor_id",
        "ptb_morph": "v114_donor_source_idx",
        "clean_style": "v115_style_source_idx",
    }.get(str(row.get("candidate_type")))
    return _id(row.get(column)) if column else None


def _carrier(row: pd.Series) -> str:
    if str(row.get("candidate_type")) == "but_native_morph":
        return f"native:{row['source_window_key']}"
    value = _id(row.get("ptb_patient_id")) or _id(row.get("v116_ptb_carrier_id"))
    if value is None:
        raise ValueError(f"candidate {row.get('record_id')} has no PTB carrier identifier")
    return f"ptb:{value}"


def _read_inputs(root: Path, seeds: tuple[int, ...]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[tuple[str, str, int], np.ndarray], dict[str, Any]]:
    atlas_path = root / "split" / "fold0" / "original_region_atlas.csv"
    if not atlas_path.exists():
        raise FileNotFoundError(atlas_path)
    atlas = pd.read_csv(atlas_path, low_memory=False)
    heldout = atlas["split"].astype(str).isin(["val", "test"])
    heldout_native_only = bool(_candidate_type(atlas.loc[heldout]).eq("original_but").all())
    if not heldout_native_only:
        raise ValueError("BUT revised-SMC validation/test must contain native windows only")
    original = atlas.loc[_candidate_type(atlas).eq("original_but")].copy()
    if original.empty or original["source_idx"].map(_id).duplicated().any():
        raise ValueError("native BUT source_idx must be present and unique")
    source = original.assign(source_window_key=original["source_idx"].map(_id)).set_index("source_window_key")
    source_split = source["split"].astype(str).to_dict()
    source_subject = source["record_id"].astype(str).str[:3].to_dict()

    pools: dict[str, pd.DataFrame] = {}
    selections: dict[tuple[str, str, int], np.ndarray] = {}
    validation: dict[str, Any] = {
        "status": "valid",
        "validation_test_native_only": heldout_native_only,
        "native_split_counts": {
            str(split): {str(name): int(value) for name, value in counts.items()}
            for split, counts in original.groupby(["split", "class_name"]).size().unstack(fill_value=0).to_dict(orient="index").items()
        },
        "candidate_pools": {},
        "selections": {},
    }
    leakage = False
    for class_name in CLASSES:
        class_root = root / "selector" / class_name
        pool = pd.read_csv(class_root / "candidate_pool.csv", low_memory=False)
        pool["source_window_key"] = pool.apply(_source_window, axis=1)
        pool["donor_split"] = pool["source_window_key"].map(source_split)
        pool["donor_subject"] = pool["source_window_key"].map(source_subject)
        if pool[["source_window_key", "donor_split", "donor_subject"]].isna().any().any():
            raise ValueError(f"{class_name} candidate pool has unresolved donor lineage")
        pool["carrier_key"] = pool.apply(_carrier, axis=1)
        pool_overlap = pool["donor_split"].value_counts().to_dict()
        validation["candidate_pools"][class_name] = {
            "rows": int(len(pool)),
            "donor_split_counts": {str(k): int(v) for k, v in pool_overlap.items()},
        }
        leakage |= any(str(name) != "train" and int(count) > 0 for name, count in pool_overlap.items())
        pools[class_name] = pool
        for seed in seeds:
            for kind in KINDS:
                path = class_root / f"{kind}_s{seed}.csv"
                selected = pd.read_csv(path)["pool_index"].to_numpy(dtype=int)
                if len(selected) == 0 or len(np.unique(selected)) != len(selected) or selected.min() < 0 or selected.max() >= len(pool):
                    raise ValueError(f"invalid {class_name} {kind} selection seed {seed}")
                chosen = pool.iloc[selected]
                counts = chosen["donor_split"].value_counts().to_dict()
                key = f"{class_name}:{kind}:{seed}"
                validation["selections"][key] = {
                    "rows": int(len(chosen)),
                    "donor_split_counts": {str(k): int(v) for k, v in counts.items()},
                    "manifest": str(path),
                    "manifest_sha256": _sha256(path),
                }
                leakage |= any(str(name) != "train" and int(count) > 0 for name, count in counts.items())
                selections[(class_name, kind, seed)] = selected
    if leakage:
        validation["status"] = INVALID_STATUS
    return atlas, pools, selections, validation


def _signal_path(root: Path) -> Path:
    protocol = root / "split" / "fold0" / "source_protocol.json"
    if protocol.exists():
        path = Path(json.loads(protocol.read_text(encoding="utf-8"))["signals"])
        if path.exists():
            return path
    for path in (root / "expanded_source_protocol" / "signals.npz", root / "signals.npz"):
        if path.exists():
            return path
    raise FileNotFoundError("BUT audit signals.npz")


def independent_raw_representation(signals: np.ndarray, fs: float = 125.0) -> np.ndarray:
    """Fixed single-lead relative log-PSD + dense ACF; it is not the SMC construction matrix."""
    x = np.asarray(signals, dtype=np.float32)
    if x.ndim == 3 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 2:
        raise ValueError(f"expected single-lead [windows,time], got {x.shape}")
    x = x - np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x), axis=1, keepdims=True) * 1.4826
    x = np.clip(x / np.maximum(mad, 1e-4), -20.0, 20.0)
    power = np.abs(np.fft.rfft(x, axis=1)) ** 2
    freq = np.fft.rfftfreq(x.shape[1], 1.0 / fs)
    total = np.maximum(power[:, (freq >= 0.5) & (freq < 40.0)].sum(axis=1, keepdims=True), 1e-12)
    bins = np.linspace(0.5, 40.0, 33)
    psd = np.stack(
        [np.log(np.maximum(power[:, (freq >= lo) & (freq < hi)].sum(axis=1, keepdims=False) / total[:, 0], 1e-12)) for lo, hi in zip(bins[:-1], bins[1:])],
        axis=1,
    )
    variance = np.maximum(np.mean(x * x, axis=1), 1e-8)
    lags = range(10, min(151, x.shape[1] - 1), 5)
    acf = np.stack([np.mean(x[:, :-lag] * x[:, lag:], axis=1) / variance for lag in lags], axis=1)
    return np.nan_to_num(np.concatenate([psd, acf], axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _balanced_indices(groups: np.ndarray, n: int, rng: np.random.Generator, *, keys: np.ndarray | None = None, replace: bool) -> np.ndarray:
    groups = np.asarray(groups).astype(str)
    candidates = np.arange(len(groups))
    if keys is not None:
        frame = pd.DataFrame({"row": candidates, "key": np.asarray(keys).astype(str)})
        candidates = frame.groupby("key", sort=False)["row"].apply(lambda rows: int(rng.choice(rows.to_numpy()))).to_numpy()
    by_group = {name: candidates[groups[candidates] == name].copy() for name in np.unique(groups[candidates])}
    if len(by_group) == 0:
        raise ValueError("no sampling groups")
    if replace:
        labels = np.asarray(sorted(by_group), dtype=object)
        selected = [int(rng.choice(by_group[str(group)])) for group in rng.choice(labels, size=n, replace=True)]
        return np.asarray(selected, dtype=int)
    if n > sum(len(rows) for rows in by_group.values()):
        raise ValueError("requested more unique rows than available")
    for rows in by_group.values():
        rng.shuffle(rows)
    positions = {name: 0 for name in by_group}
    selected: list[int] = []
    while len(selected) < n:
        active = [name for name, rows in by_group.items() if positions[name] < len(rows)]
        rng.shuffle(active)
        for name in active:
            selected.append(int(by_group[name][positions[name]]))
            positions[name] += 1
            if len(selected) == n:
                break
    return np.asarray(selected, dtype=int)


def _scale(reference: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    center = np.nanmedian(reference, axis=0)
    spread = np.nanpercentile(reference, 75, axis=0) - np.nanpercentile(reference, 25, axis=0)
    spread = np.where(np.isfinite(spread) & (spread > 1e-8), spread, np.nanstd(reference, axis=0))
    spread = np.where(np.isfinite(spread) & (spread > 1e-8), spread, 1.0)
    return tuple(np.nan_to_num((value - center) / spread) for value in arrays)


def _repeated_c2st(x: np.ndarray, y: np.ndarray, gx: np.ndarray, gy: np.ndarray, *, seed: int, repeats: int) -> tuple[float, float]:
    if min(np.unique(gx).size, np.unique(gy).size) < 3:
        raise ValueError("BUT grouped C2ST requires at least three native and generated groups")
    data = np.concatenate([x, y])
    label = np.concatenate([np.zeros(len(x), dtype=int), np.ones(len(y), dtype=int)])
    groups = np.concatenate([np.char.add("native:", gx.astype(str)), np.char.add("generated:", gy.astype(str))])
    values = []
    for repeat in range(repeats):
        score = np.zeros(len(label), dtype=float)
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + repeat)
        for train, test in cv.split(data, label, groups):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed + repeat))
            model.fit(data[train], label[train])
            score[test] = model.predict_proba(data[test])[:, 1]
        auc = float(roc_auc_score(label, score))
        values.append(max(auc, 1.0 - auc))
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _distribution_metrics(
    anchor: np.ndarray,
    audit: np.ndarray,
    generated: np.ndarray,
    audit_groups: np.ndarray,
    generated_groups: np.ndarray,
    generated_carriers: np.ndarray,
    *,
    seed: int,
    metric_repeats: int,
    c2st_repeats: int,
    max_rows: int,
) -> dict[str, float | int]:
    anchor, audit, generated = _scale(anchor, anchor, audit, generated)
    n = min(int(max_rows), len(audit), np.unique(generated_carriers).size)
    if n < 3:
        raise ValueError("too few independent rows for BUT distribution audit")
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(metric_repeats):
        ia = _balanced_indices(audit_groups, n, rng, replace=True)
        ig = _balanced_indices(generated_groups, n, rng, keys=generated_carriers, replace=False)
        left = _balanced_indices(audit_groups, n, rng, replace=True)
        right = _balanced_indices(audit_groups, n, rng, replace=True)
        rows.append((_mmd(audit[ia], generated[ig]), _swd(audit[ia], generated[ig], rng), _mmd(audit[left], audit[right])))
    values = np.asarray(rows)
    ia = _balanced_indices(audit_groups, n, rng, replace=False)
    ig = _balanced_indices(generated_groups, n, rng, keys=generated_carriers, replace=False)
    c2st_mean, c2st_sd = _repeated_c2st(audit[ia], generated[ig], audit_groups[ia], generated_groups[ig], seed=seed, repeats=c2st_repeats)
    return {
        "n_per_domain": n,
        "c2st_auc_mean": c2st_mean,
        "c2st_auc_sd": c2st_sd,
        "rbf_mmd_mean": float(values[:, 0].mean()),
        "rbf_mmd_sd": float(values[:, 0].std(ddof=1)) if len(values) > 1 else 0.0,
        "swd_mean": float(values[:, 1].mean()),
        "swd_sd": float(values[:, 1].std(ddof=1)) if len(values) > 1 else 0.0,
        "within_native_mmd_mean": float(values[:, 2].mean()),
        "delta_mmd_mean": float((values[:, 0] - values[:, 2]).mean()),
    }


def _transfer(atlas: pd.DataFrame, generated: pd.DataFrame, class_name: str, seed: int) -> dict[str, Any]:
    if any(column not in atlas or column not in generated for column in SQI7):
        raise ValueError("BUT transfer audit requires exactly seven genuine SQIs")
    original = atlas.loc[_candidate_type(atlas).eq("original_but")].copy()
    negative = (original["class_name"].eq("good") if class_name == "medium" else original["class_name"].isin(["good", "medium"]))
    train_negative = original.loc[original["split"].eq("train") & negative]
    positive_rows = _balanced_indices(
        generated["donor_subject"].to_numpy(),
        generated["carrier_key"].nunique(),
        np.random.default_rng(seed),
        keys=generated["carrier_key"].to_numpy(),
        replace=False,
    )
    positive = generated.iloc[positive_rows]
    n = min(len(positive), len(train_negative))
    negative_rows = _balanced_indices(
        train_negative["record_id"].astype(str).str[:3].to_numpy(), n, np.random.default_rng(seed + 1), replace=False
    )
    positive = positive.iloc[:n]
    train_negative = train_negative.iloc[negative_rows]
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        SVC(C=1.0, gamma=0.14, kernel="rbf", class_weight=None, random_state=seed),
    )
    train_x = np.concatenate([train_negative[list(SQI7)].to_numpy(float), positive[list(SQI7)].to_numpy(float)])
    train_y = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    model.fit(train_x, train_y)

    output: dict[str, Any] = {"train_negative_n": n, "train_generated_n": n}

    def score_split(split: str) -> tuple[np.ndarray, np.ndarray]:
        frame = original.loc[original["split"].eq(split) & (negative | original["class_name"].eq(class_name))]
        y = frame["class_name"].eq(class_name).to_numpy(dtype=int)
        score = model.decision_function(frame[list(SQI7)].to_numpy(float))
        output[f"{split}_n"] = int(len(y))
        output[f"{split}_auc"] = float(roc_auc_score(y, score))
        return y, score

    val_y, val_score = score_split("val")
    threshold = _sp95_threshold(val_y, val_score)
    output["threshold"] = threshold
    test_y, test_score = score_split("test")
    for split, y, score in (("val", val_y, val_score), ("test", test_y, test_score)):
        output[f"{split}_specificity"] = float(np.mean(score[y == 0] < threshold))
        output[f"{split}_recall"] = float(np.mean(score[y == 1] >= threshold))
    return output


def _selection_ledger(root: Path, atlas: pd.DataFrame, pools: dict[str, pd.DataFrame], selections: dict[tuple[str, str, int], np.ndarray], seeds: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, traces = [], []
    original = atlas.loc[_candidate_type(atlas).eq("original_but")]
    for class_name in CLASSES:
        pool = pools[class_name]
        anchor = original.loc[original["split"].eq("train") & original["class_name"].eq(class_name)]
        anchor_z, pool_z, columns = _but_robust_arrays(anchor, pool)
        for seed in seeds:
            meta_path = root / "selector" / class_name / f"smc_s{seed}.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            scale = np.asarray([meta["energy_scale"][name] for name in ("mean", "std", "quantile")], dtype=np.float32)
            chosen = {kind: pool.iloc[selections[(class_name, kind, seed)]] for kind in KINDS}
            objective: dict[str, Any] = {}
            for kind in KINDS:
                selected_z = pool_z[selections[(class_name, kind, seed)]][None]
                terms = _distance_terms(selected_z, anchor_z[None])[0] / scale
                objective[kind] = {"components": terms, "energy": float(energy_numpy(selected_z, anchor_z, scale)[0])}
            random_set, smc_set = (set(selections[(class_name, kind, seed)].tolist()) for kind in KINDS)
            row: dict[str, Any] = {
                "class_name": class_name,
                "selection_seed": seed,
                "feature_count": len(columns),
                "random_smc_overlap_n": len(random_set & smc_set),
                "random_smc_overlap_rate": len(random_set & smc_set) / len(random_set),
                "random_smc_jaccard": len(random_set & smc_set) / len(random_set | smc_set),
            }
            for kind in KINDS:
                frame = chosen[kind]
                counts = frame["source_window_key"].value_counts()
                ptb = frame.loc[frame["carrier_key"].str.startswith("ptb:"), "carrier_key"]
                row.update(
                    {
                        f"{kind}_source_counts": json.dumps(frame["candidate_type"].value_counts().to_dict(), sort_keys=True),
                        f"{kind}_support_counts": json.dumps(frame["support_bin"].value_counts().to_dict(), sort_keys=True),
                        f"{kind}_donor_subject_coverage": int(frame["donor_subject"].nunique()),
                        f"{kind}_donor_subject_max_reuse": int(frame["donor_subject"].value_counts().max()),
                        f"{kind}_source_window_coverage": int(frame["source_window_key"].nunique()),
                        f"{kind}_source_window_max_reuse": int(counts.max()),
                        f"{kind}_ptb_carrier_coverage": int(ptb.nunique()),
                        f"{kind}_ptb_carrier_max_reuse": int(ptb.value_counts().max()) if len(ptb) else 0,
                        f"{kind}_dmu_over_bmu": float(objective[kind]["components"][0]),
                        f"{kind}_dsigma_over_bsigma": float(objective[kind]["components"][1]),
                        f"{kind}_dq_over_bq": float(objective[kind]["components"][2]),
                        f"{kind}_energy": objective[kind]["energy"],
                    }
                )
            rows.append(row)
            trace_path = root / "selector" / class_name / f"smc_trace_s{seed}.csv"
            trace = pd.read_csv(trace_path)
            trace.insert(0, "selection_seed", seed)
            trace.insert(0, "class_name", class_name)
            trace["trace_sha256"] = _sha256(trace_path)
            traces.append(trace)
    return pd.DataFrame(rows), pd.concat(traces, ignore_index=True)


def run(
    root: Path,
    *,
    out: Path | None = None,
    seeds: tuple[int, ...] = SEEDS,
    metric_repeats: int = 200,
    c2st_repeats: int = 10,
    max_rows: int = 192,
) -> dict[str, Any]:
    root = Path(root).resolve()
    out = Path(out or root / "audit").resolve()
    out.mkdir(parents=True, exist_ok=True)
    atlas, pools, selections, validation = _read_inputs(root, seeds)
    write_json(out / "input_validation.json", validation)
    if validation["status"] != "valid":
        raise DescendantLeakageError(f"BUT revised-SMC audit rejected: {INVALID_STATUS}; see {out / 'input_validation.json'}")

    signal_path = _signal_path(root)
    signals = np.load(signal_path, allow_pickle=False)["X"].astype(np.float32)
    original = atlas.loc[_candidate_type(atlas).eq("original_but")].copy()
    required = set(original.loc[original["class_name"].isin(CLASSES), "idx"].astype(int))
    for (class_name, kind, seed), selected in selections.items():
        required.update(pools[class_name].iloc[selected]["global_index"].astype(int))
    indices = np.asarray(sorted(required), dtype=int)
    if indices.min() < 0 or indices.max() >= len(signals):
        raise ValueError("signal indices do not match source protocol")
    raw = independent_raw_representation(signals[indices])
    position = {int(index): offset for offset, index in enumerate(indices)}
    get_raw = lambda frame, column: raw[[position[int(value)] for value in frame[column].astype(int)]]

    distribution_rows, transfer_rows = [], []
    for class_name in CLASSES:
        anchor = original.loc[original["split"].eq("train") & original["class_name"].eq(class_name)]
        anchor_raw = get_raw(anchor, "idx")
        anchor_groups = anchor["record_id"].astype(str).str[:3].to_numpy()
        anchor_carriers = np.char.add("native:", anchor["source_idx"].map(_id).astype(str).to_numpy())
        pool = pools[class_name]
        for split in ("val", "test"):
            audit = original.loc[original["split"].eq(split) & original["class_name"].eq(class_name)]
            native_metrics = _distribution_metrics(
                anchor_raw,
                get_raw(audit, "idx"),
                anchor_raw,
                audit["record_id"].astype(str).str[:3].to_numpy(),
                anchor_groups,
                anchor_carriers,
                seed=SEEDS[0] + (0 if split == "val" else 1009),
                metric_repeats=metric_repeats,
                c2st_repeats=c2st_repeats,
                max_rows=max_rows,
            )
            distribution_rows.append(
                {
                    "class_name": class_name,
                    "audit_split": split,
                    "construction": "native_reference",
                    "selection_seed": SEEDS[0],
                    "representation": "single-lead relative 32-bin log-PSD + dense ACF; excluded from SMC objective",
                    **native_metrics,
                }
            )
        native_positive = anchor.copy()
        native_positive["donor_subject"] = anchor_groups
        native_positive["carrier_key"] = anchor_carriers
        transfer_rows.append(
            {
                "class_name": class_name,
                "construction": "native_reference",
                "selection_seed": SEEDS[0],
                "boundary": "medium-vs-good" if class_name == "medium" else "bad-vs-non-bad",
                "evidence_role": "native-train functional reference using the same seven genuine SQIs",
                **_transfer(atlas, native_positive, class_name, SEEDS[0]),
            }
        )
        for seed in seeds:
            for kind in KINDS:
                generated = pool.iloc[selections[(class_name, kind, seed)]].copy()
                generated_raw = get_raw(generated, "global_index")
                for split in ("val", "test"):
                    audit = original.loc[original["split"].eq(split) & original["class_name"].eq(class_name)]
                    metrics = _distribution_metrics(
                        anchor_raw, get_raw(audit, "idx"), generated_raw,
                        audit["record_id"].astype(str).str[:3].to_numpy(), generated["donor_subject"].to_numpy(), generated["carrier_key"].to_numpy(),
                        seed=seed + (0 if split == "val" else 1009), metric_repeats=metric_repeats,
                        c2st_repeats=c2st_repeats, max_rows=max_rows,
                    )
                    distribution_rows.append(
                        {"class_name": class_name, "audit_split": split, "construction": kind, "selection_seed": seed,
                         "representation": "single-lead relative 32-bin log-PSD + dense ACF; excluded from SMC objective", **metrics}
                    )
                transfer_rows.append(
                    {"class_name": class_name, "construction": kind, "selection_seed": seed,
                     "boundary": "medium-vs-good" if class_name == "medium" else "bad-vs-non-bad",
                     "evidence_role": "objective-adjacent 7-SQI functional transfer; not independent distribution evidence",
                     **_transfer(atlas, generated, class_name, seed)}
                )

    distribution = pd.DataFrame(distribution_rows)
    transfer = pd.DataFrame(transfer_rows)
    selector, trace = _selection_ledger(root, atlas, pools, selections, seeds)
    paths = {
        "distribution": out / "but_revised_smc_distribution_audit.csv",
        "transfer": out / "but_revised_smc_transfer_audit.csv",
        "selector": out / "but_revised_smc_selector_ledger.csv",
        "trace": out / "but_revised_smc_trace_ledger.csv",
    }
    for name, frame in (("distribution", distribution), ("transfer", transfer), ("selector", selector), ("trace", trace)):
        frame.to_csv(paths[name], index=False)
    summary = {
        "status": "complete",
        "protocol": "within-BUT-QDB window-level independent revised-SMC audit",
        "superseded_legacy_line_status": INVALID_STATUS,
        "descendant_overlap": 0,
        "selection_seeds": list(seeds),
        "raw_representation": "single-lead per-window median/MAD normalization; relative 0.5-40 Hz 32-bin log-PSD and dense ACF; no 44-D construction matrix",
        "c2st": {"model": "standardized logistic regression", "cv": "repeated subject/donor-grouped 3-fold", "repeats": c2st_repeats},
        "distance_repeats": metric_repeats,
        "audit_population": {
            "eligible_native_windows_loaded": "all validation/test native windows in each audited class",
            "distribution_subsampling": f"predefined donor-balanced equal-size sampling capped at {int(max_rows)} rows per domain",
            "test_labels_used_for_selection": False,
        },
        "transfer": "7 genuine global SQIs; validation freezes specificity>=0.95 threshold; test evaluates frozen threshold",
        "signal_path": str(signal_path),
        "signal_sha256": _sha256(signal_path),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    write_json(out / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent BUT revised-SMC distribution and transfer audit")
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--metric-repeats", type=int, default=200)
    parser.add_argument("--c2st-repeats", type=int, default=10)
    parser.add_argument("--max-rows", type=int, default=192)
    args = parser.parse_args()
    print(json.dumps(run(args.root, out=args.out, metric_repeats=args.metric_repeats, c2st_repeats=args.c2st_repeats, max_rows=args.max_rows), indent=2))


if __name__ == "__main__":
    main()
