import numpy as np
import pandas as pd

import hashlib

import pytest

from src.supplemental_transformer_experiments.chapter4_evidence.but_unified_sqi_audit import SQI7, audit_sqi7, validate_protocol


def test_audit_sqi7_reuses_seta_metric_contract() -> None:
    rng = np.random.default_rng(7)

    def frame(offset: float) -> pd.DataFrame:
        out = pd.DataFrame(rng.normal(offset, 1.0, size=(50, 7)), columns=SQI7)
        out["group"] = np.repeat([f"g{i}" for i in range(10)], 5)
        return out

    result = audit_sqi7(frame(0.0), frame(0.0), frame(2.5), anchor_group="group", audit_group="group", generated_group="group", seed=11, repeats=3)

    assert set(result) == {"native_reference", "generated"}
    assert result["generated"]["rbf_mmd"] > result["native_reference"]["rbf_mmd"]
    assert result["generated"]["n_audit_sampled"] == result["generated"]["n_compared_sampled"] == 50


def test_validate_protocol_checks_frozen_split_and_exact30(tmp_path) -> None:
    manifest = tmp_path / "split_4min.csv"
    manifest.write_text("source,split\na,anchor\nb,audit\n", encoding="utf-8")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    anchor = pd.DataFrame({"source": ["a", "c"]})
    audit = pd.DataFrame({"source": ["b"]})
    candidates = pd.DataFrame({"donor": ["a", "c"]})
    selected = pd.DataFrame({"kind": ["native"] * 3 + ["ptb"] * 7})

    result = validate_protocol(
        anchor,
        audit,
        candidates,
        selected,
        source_column="source",
        donor_column="donor",
        candidate_type_column="kind",
        native_type="native",
        expected_k=10,
        split_manifest=manifest,
        expected_split_sha256=digest,
    )

    assert result["anchor_audit_source_overlap"] == 0
    assert result["candidate_donors_all_anchor"] is True
    assert result["selected_native"] == 3

    kwargs = dict(
        source_column="source",
        donor_column="donor",
        candidate_type_column="kind",
        native_type="native",
        expected_k=10,
        split_manifest=manifest,
        expected_split_sha256=digest,
    )
    with pytest.raises(ValueError, match="source overlap"):
        validate_protocol(anchor, pd.DataFrame({"source": ["a"]}), candidates, selected, **kwargs)
    with pytest.raises(ValueError, match="outside anchor"):
        validate_protocol(anchor, audit, pd.DataFrame({"donor": ["z"]}), selected, **kwargs)
    with pytest.raises(ValueError, match="native rows"):
        validate_protocol(anchor, audit, candidates, pd.DataFrame({"kind": ["native"] * 2 + ["ptb"] * 8}), **kwargs)
    with pytest.raises(ValueError, match="hash changed"):
        validate_protocol(anchor, audit, candidates, selected, **(kwargs | {"expected_split_sha256": "0" * 64}))
