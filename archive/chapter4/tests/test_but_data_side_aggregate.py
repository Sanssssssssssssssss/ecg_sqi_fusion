from pathlib import Path

import pytest

from src.supplemental_transformer_experiments.chapter4_evidence.but_data_side_aggregate import acceptance


def test_frozen_but_data_side_acceptance() -> None:
    root = Path(
        "outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/but/"
        "data_side_three_seeds"
    )
    if not root.exists():
        pytest.skip("frozen BUT data-side artifacts are not installed")
    assert acceptance(root.resolve(), write=False)["status"] == "passed"
