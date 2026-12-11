from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.supplemental_transformer_experiments.chapter4_evidence.revision_but_audit import (
    DescendantLeakageError,
    INVALID_STATUS,
    SQI7,
    run,
)
from src.supplemental_transformer_experiments.chapter4_evidence.but_bad_sqi_gate_exploratory import (
    empirical_sqi99_gate,
)


def _fixture(root: Path) -> None:
    rng = np.random.default_rng(7)
    rows = []
    for split, subjects in (("train", ("100", "101", "102")), ("val", ("200", "201", "202")), ("test", ("300", "301", "302"))):
        for subject in subjects:
            for class_index, class_name in enumerate(("good", "medium", "bad")):
                index = len(rows)
                rows.append(
                    {
                        "idx": index,
                        "source_idx": index,
                        "record_id": f"{subject}001",
                        "split": split,
                        "class_name": class_name,
                        "v116_candidate_type": "original_but",
                        "raw_rms": class_index + rng.normal(scale=0.05),
                        "std": class_index + rng.normal(scale=0.05),
                        **{column: class_index + rng.normal(scale=0.1) for column in SQI7},
                    }
                )
    atlas = pd.DataFrame(rows)
    split = root / "split" / "fold0"
    split.mkdir(parents=True)
    atlas.to_csv(split / "original_region_atlas.csv", index=False)

    train_sources = atlas.loc[atlas["split"].eq("train"), ["source_idx", "record_id"]].reset_index(drop=True)
    signals = [rng.normal(class_index, 1.0, 256) for _split in range(3) for _subject in range(3) for class_index in range(3)]
    next_index = len(signals)
    for class_index, class_name in enumerate(("medium", "bad"), start=1):
        candidates = []
        for row_index in range(12):
            candidate_type = ("but_native_morph", "ptb_morph", "clean_style")[row_index % 3]
            donor = train_sources.iloc[(row_index % 3) * 3]
            record = {
                "record_id": f"{class_name}_{row_index}",
                "global_index": next_index,
                "candidate_type": candidate_type,
                "support_bin": f"{class_name}_{row_index % 2}",
                "raw_rms": class_index + rng.normal(scale=0.1),
                "std": class_index + rng.normal(scale=0.1),
                "v116_native_donor_id": donor.source_idx if candidate_type == "but_native_morph" else np.nan,
                "v114_donor_source_idx": donor.source_idx if candidate_type == "ptb_morph" else np.nan,
                "v115_style_source_idx": donor.source_idx if candidate_type == "clean_style" else np.nan,
                "v116_ptb_carrier_id": 1000 + row_index if candidate_type != "but_native_morph" else np.nan,
                **{column: class_index + rng.normal(scale=0.1) for column in SQI7},
            }
            candidates.append(record)
            signals.append(rng.normal(class_index, 1.0, 256))
            next_index += 1
        class_root = root / "selector" / class_name
        class_root.mkdir(parents=True)
        pd.DataFrame(candidates).to_csv(class_root / "candidate_pool.csv", index=False)
        for seed in (20260876, 20260877, 20260878):
            for kind, selected in (("random", np.arange(6)), ("smc", np.arange(6, 12))):
                pd.DataFrame({"pool_index": selected}).to_csv(class_root / f"{kind}_s{seed}.csv", index=False)
            (class_root / f"smc_s{seed}.json").write_text(
                json.dumps({"energy_scale": {"mean": 1.0, "std": 1.0, "quantile": 1.0}}), encoding="utf-8"
            )
            pd.DataFrame(
                [{"stage": 0, "beta": 0.5, "ess": 5.0}, {"stage": 1, "beta": 1.0, "ess": 4.0}]
            ).to_csv(class_root / f"smc_trace_s{seed}.csv", index=False)
    np.savez(root / "signals.npz", X=np.asarray(signals, dtype=np.float32))


def test_but_audit_smoke_and_descendant_rejection(tmp_path: Path) -> None:
    root = tmp_path / "revised_smc"
    _fixture(root)
    result = run(root, metric_repeats=2, c2st_repeats=1, max_rows=3)
    assert result["status"] == "complete"
    audit = root / "audit"
    distribution = pd.read_csv(audit / "but_revised_smc_distribution_audit.csv")
    transfer = pd.read_csv(audit / "but_revised_smc_transfer_audit.csv")
    selector = pd.read_csv(audit / "but_revised_smc_selector_ledger.csv")
    assert len(distribution) == 28  # four native-reference rows plus 24 random/SMC rows
    assert len(transfer) == 14  # two native-reference rows plus 12 random/SMC rows
    assert len(selector) == 6
    assert distribution["c2st_auc_mean"].between(0.5, 1.0).all()
    assert transfer["val_specificity"].ge(0.95).all()

    pool_path = root / "selector" / "medium" / "candidate_pool.csv"
    pool = pd.read_csv(pool_path)
    pool.loc[0, "v116_native_donor_id"] = 9  # source_idx 9 belongs to validation
    pool.to_csv(pool_path, index=False)
    rejected = tmp_path / "rejected"
    with pytest.raises(DescendantLeakageError):
        run(root, out=rejected, metric_repeats=1, c2st_repeats=1, max_rows=3)
    validation = json.loads((rejected / "input_validation.json").read_text(encoding="utf-8"))
    assert validation["status"] == INVALID_STATUS


def test_empirical_sqi99_gate_uses_anchor_bounds_and_keeps_native() -> None:
    anchor = pd.DataFrame({column: np.arange(100, dtype=float) for column in SQI7})
    inside = {column: 50.0 for column in SQI7}
    outside = {column: 50.0 for column in SQI7}
    outside[SQI7[0]] = 100.0
    pool = pd.DataFrame(
        [
            {**inside, "candidate_type": "ptb_morph"},
            {**outside, "candidate_type": "ptb_morph"},
            {**outside, "candidate_type": "but_native_morph"},
        ]
    )
    keep, limits = empirical_sqi99_gate(anchor, pool)
    assert keep.tolist() == [True, False, True]
    assert limits[SQI7[0]] == {"p01": 0.99, "p99": 98.01}
