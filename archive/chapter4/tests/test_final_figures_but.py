from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from src.supplemental_transformer_experiments.chapter4_evidence.final_figures_but import (
    _plot_normalized_confusion,
    aggregate_table9,
)


def test_table9_averages_splits_before_selector_seed_summary() -> None:
    rows = []
    for class_name in ("medium", "bad"):
        for construction in ("random", "smc"):
            for seed_offset, seed in enumerate((20260876, 20260877, 20260878)):
                for split_offset, split in enumerate(("val", "test")):
                    value = 0.1 + 0.01 * seed_offset + 0.002 * split_offset
                    rows.append(
                        {
                            "class_name": class_name,
                            "construction": construction,
                            "selection_seed": seed,
                            "audit_split": split,
                            "c2st_auc_mean": value,
                            "rbf_mmd_mean": value + 0.1,
                            "swd_mean": value + 0.2,
                        }
                    )
    raw = pd.DataFrame(rows)
    sqi = raw[["class_name", "construction", "selection_seed", "audit_split", "c2st_auc_mean"]].copy()
    table = aggregate_table9(raw, sqi)
    assert len(table) == 4
    expected_seed_means = np.asarray([0.101, 0.111, 0.121])
    assert np.allclose(table["raw_c2st_mean"], expected_seed_means.mean())
    assert np.allclose(table["raw_c2st_between_seed_sd"], expected_seed_means.std(ddof=1))
    assert set(table["selection_seeds"]) == {"20260876,20260877,20260878"}


def test_confusion_text_contrast_tracks_cell_depth() -> None:
    fig, axis = plt.subplots()
    _plot_normalized_confusion(axis, np.asarray([[90, 10, 0], [40, 60, 0], [0, 0, 100]]), "test")
    text = {item.get_position(): item for item in axis.texts}
    assert text[(0, 0)].get_color() == "white"
    assert text[(1, 0)].get_color() == "black"
    assert text[(1, 1)].get_color() == "white"
    assert text[(0, 0)].get_fontsize() >= 6.5
    plt.close(fig)
