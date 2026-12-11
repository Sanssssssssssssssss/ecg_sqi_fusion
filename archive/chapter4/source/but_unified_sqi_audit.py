from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .revision_audit import _metric_replicates


SQI7 = tuple(f"sqi_{name}" for name in ("iSQI", "bSQI", "pSQI", "sSQI", "kSQI", "fSQI", "basSQI"))


def validate_protocol(
    anchor: pd.DataFrame,
    audit: pd.DataFrame,
    candidates: pd.DataFrame,
    selected: pd.DataFrame,
    *,
    source_column: str,
    donor_column: str,
    candidate_type_column: str,
    native_type: str,
    expected_k: int,
    split_manifest: Path,
    expected_split_sha256: str | None = None,
    native_fraction: float = 0.30,
) -> dict[str, object]:
    """Fail fast on the frozen anchor/audit and exact-native protocol."""
    digest = hashlib.sha256(Path(split_manifest).read_bytes()).hexdigest()
    if expected_split_sha256 is not None and digest != expected_split_sha256:
        raise ValueError("4-minute split manifest hash changed")
    anchor_sources = set(anchor[source_column].astype(str))
    audit_sources = set(audit[source_column].astype(str))
    if anchor_sources & audit_sources:
        raise ValueError("anchor/audit source overlap")
    if not set(candidates[donor_column].astype(str)) <= anchor_sources:
        raise ValueError("candidate donor outside anchor")
    if len(selected) != expected_k:
        raise ValueError(f"selection has {len(selected)} rows, expected {expected_k}")
    expected_native = round(expected_k * native_fraction)
    selected_native = int(selected[candidate_type_column].astype(str).eq(native_type).sum())
    if selected_native != expected_native:
        raise ValueError(f"selection has {selected_native} native rows, expected {expected_native}")
    return {
        "split_manifest_sha256": digest,
        "anchor_audit_source_overlap": 0,
        "candidate_donors_all_anchor": True,
        "selected_k": expected_k,
        "selected_native": selected_native,
        "native_fraction": selected_native / expected_k,
    }


def audit_sqi7(
    anchor: pd.DataFrame,
    audit: pd.DataFrame,
    generated: pd.DataFrame,
    *,
    anchor_group: str,
    audit_group: str,
    generated_group: str,
    seed: int,
    repeats: int = 200,
) -> dict[str, dict[str, float]]:
    """Compare anchor and generated rows with native audit rows using Set-A's metric definitions."""
    frames = (("anchor", anchor, anchor_group), ("audit", audit, audit_group), ("generated", generated, generated_group))
    for name, frame, group in frames:
        missing = [column for column in (*SQI7, group) if column not in frame]
        if missing:
            raise ValueError(f"{name} is missing {missing}")
        if frame.empty or frame[group].isna().any():
            raise ValueError(f"{name} must contain rows with non-null donor groups")

    center = anchor.loc[:, SQI7].median().to_numpy(float)

    def values(frame: pd.DataFrame) -> np.ndarray:
        return np.nan_to_num(frame.loc[:, SQI7].to_numpy(float), nan=center)

    audit_x = values(audit)
    audit_groups = audit[audit_group].astype(str).to_numpy()
    result = {
        "native_reference": _metric_replicates(
            audit_x,
            values(anchor),
            audit_groups,
            anchor[anchor_group].astype(str).to_numpy(),
            seed=seed,
            repeats=repeats,
        ),
        "generated": _metric_replicates(
            audit_x,
            values(generated),
            audit_groups,
            generated[generated_group].astype(str).to_numpy(),
            seed=seed,
            repeats=repeats,
        ),
    }
    for name, compared in (("native_reference", anchor), ("generated", generated)):
        n = min(len(audit), len(compared))
        result[name].update({"n_audit_sampled": n, "n_compared_sampled": n})
    return result
