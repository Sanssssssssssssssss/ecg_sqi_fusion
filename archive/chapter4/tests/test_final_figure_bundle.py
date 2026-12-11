import inspect
import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from src.supplemental_transformer_experiments.chapter4_evidence.common import FROZEN_OUT, figure_export_path
from src.supplemental_transformer_experiments.chapter4_evidence.final_figure_bundle import FIGURES, _table_contract
from src.supplemental_transformer_experiments.chapter4_evidence.final_figures_but import _figure17
from src.supplemental_transformer_experiments.chapter4_evidence.final_figures_seta import _figure16
from src.supplemental_transformer_experiments.chapter4_evidence.figures import (
    _fig_d3_seta_ours_vs_paper,
    _fig_d4_but_balanced_classes,
)


def test_final_figure_bundle_table_contract() -> None:
    assert figure_export_path(FROZEN_OUT / "figures" / "example", "png").parent == FROZEN_OUT / "figures"
    assert figure_export_path(FROZEN_OUT / "figures" / "example", "svg").parent == FROZEN_OUT / "figures" / "svg"
    result = _table_contract(FROZEN_OUT)
    assert result["checks"]["table_row_counts"]
    assert result["checks"]["seta_n_149"]
    assert result["checks"]["but_n_1849"]
    assert result["checks"]["no_deterministic_fake_sd"]


def test_public_figures_use_canonical_pca_renderers_and_conformer_name() -> None:
    def visible_text(path):
        return " ".join(
            "".join(element.itertext())
            for element in ET.parse(path).getroot().iter()
            if element.tag.rsplit("}", 1)[-1] == "text"
        )

    figure_root = FROZEN_OUT / "figures"
    texts = {key: visible_text(figure_export_path(figure_root / base, "svg")) for key, base in FIGURES.items()}
    assert "Independent audit" in texts["D3"]
    assert "Matched random" not in texts["D3"]
    assert "Native acceptable" in texts["D3"] and "Fixed EM" in texts["D3"]
    assert "SMC" in texts["D3"] and "Revised SMC" not in texts["D3"]
    assert "gap fill" not in texts["D4"].lower()
    assert "medium" in texts["D4"].lower() and "bad" in texts["D4"].lower()
    assert "Native BUT" in texts["D4"] and "SMC" in texts["D4"] and "Revised SMC" not in texts["D4"]
    assert "Matched random" not in texts["D4"]
    assert all("E31" not in text for text in texts.values())
    assert "Selected-five SVM" in texts["M1"]
    assert "84-SQI LM-MLP" in texts["M1"]
    assert "Matched ResNet" in texts["M1"]
    assert "_plot_d3_distribution_axes(" in inspect.getsource(_fig_d3_seta_ours_vs_paper)
    assert "_plot_d3_distribution_axes(" in inspect.getsource(_figure16)
    assert "_plot_d4_distribution_axes(" in inspect.getsource(_fig_d4_but_balanced_classes)
    assert "_plot_d4_distribution_axes(" in inspect.getsource(_figure17)


def test_all_exported_svg_figures_hide_internal_public_labels() -> None:
    svg_root = FROZEN_OUT / "figures" / "svg"
    visible = {
        path.name: " ".join(
            "".join(element.itertext())
            for element in ET.parse(path).getroot().iter()
            if element.tag.rsplit("}", 1)[-1] == "text"
        )
        for path in svg_root.glob("*.svg")
    }
    forbidden = (
        "E31",
        "smc_gapfill",
        "fixed_synthetic",
        "quota_draw",
        "native_imbalanced",
        "synthesis",
        "original BUT",
        "original acceptable",
        "original unacceptable",
        "Revised SMC",
        "revised SMC",
        "revised-SMC",
    )
    offenders = {
        name: [token for token in forbidden if token in text]
        for name, text in visible.items()
        if any(token in text for token in forbidden)
    }
    assert not offenders


def test_distribution_figures_keep_the_original_pca_contracts() -> None:
    source = FROZEN_OUT / "figures" / "source_data"
    original_figures = FROZEN_OUT.parent / "chapter4_evidence" / "figures"
    assert (source / "fig_D3_seta_ours_vs_paper_em_ma_pca.csv").read_bytes() == (
        original_figures / "source_data" / "fig_D3_seta_ours_vs_paper_em_ma_pca.csv"
    ).read_bytes()
    d3 = json.loads((source / "fig_D3_seta_ours_vs_paper_em_ma_distribution_manifest.json").read_text(encoding="utf-8"))
    assert d3["fit"]["native_fit_n"] == 998
    np.testing.assert_allclose(d3["fit"]["explained_variance_ratio"], [0.56915, 0.10800], atol=5e-4)
    d4 = pd.read_csv(source / "fig_D4_but_medium_bad_pca.csv")
    assert d4["coordinate_basis"].nunique() == 1
    assert d4["coordinate_basis"].iloc[0] == "v116_shared_pca_44_features_fit_original_train"
    assert set(d4["domain"]) == {"original BUT", "synthesis"}
