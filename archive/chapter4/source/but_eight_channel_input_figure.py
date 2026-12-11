from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.transformer_pipeline.data_v1_gapfill.support import (
    run_clean_but_dualview_hier_transformer as dual,
)


PROTOCOL = (
    ROOT
    / "outputs"
    / "transformer"
    / "v116_e31"
    / "analysis"
    / "good_medium_geometry_repair"
    / "clean_but_protocols"
    / "v116_gapfill_dual_goodorig_nm40_ms10_smc_s20260876"
)
FIGURES = (
    ROOT
    / "outputs"
    / "transformer"
    / "supplemental"
    / "chapter4_evidence_frozen_final"
    / "figures"
)
OUTPUT = FIGURES / "transparent_png"
SOURCE = FIGURES / "source_data"

SOURCE_INDEX = 6611
FS = 125.0
RAW_COLOR = "#245B78"
ROW_COLORS = ("#7A5B9E", "#D98C3F", "#2A8C82", "#3F6F9F")
DISPLAY = (
    (5, "Fast local detail"),
    (6, "Slow local detail"),
    (3, "Long baseline"),
    (4, "Baseline-removed signal"),
    (1, "Robust-normalised morphology"),
    (2, "Morphology difference"),
    (0, "Physical amplitude"),
    (7, "Physical-amplitude trend"),
)


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 14.5,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def limits(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.quantile(np.asarray(x, dtype=float), [0.005, 0.995])
    pad = max((hi - lo) * 0.12, 1e-4)
    return float(lo - pad), float(hi + pad)


def draw_raw(time_s: np.ndarray, raw: np.ndarray) -> None:
    lo, hi = np.quantile(raw, [0.005, 0.995])
    shown = (raw - (lo + hi) / 2.0) / max((hi - lo) / 2.0, 1e-6)
    fig, ax = plt.subplots(figsize=(7.2, 2.1))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.plot(time_s, shown, color=RAW_COLOR, lw=1.8, solid_capstyle="round")
    ax.set(xlim=(0, 10), ylim=(-1.15, 1.15))
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(
        OUTPUT / "fig_but_raw_waveform_input.png",
        dpi=300,
        transparent=True,
        facecolor="none",
        edgecolor="none",
    )
    plt.close(fig)


def draw_channels(time_s: np.ndarray, channels: np.ndarray) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(9.2, 7.4), sharex=True)
    fig.patch.set_alpha(0)
    for row, ax_row in enumerate(axes):
        for col, ax in enumerate(ax_row):
            channel_index, label = DISPLAY[row * 2 + col]
            values = channels[channel_index]
            color = ROW_COLORS[row]
            ax.patch.set_alpha(0)
            ax.plot(time_s, values, color=color, lw=1.45, solid_capstyle="round")
            if np.nanmin(values) < 0 < np.nanmax(values):
                ax.axhline(0, color="#B8B8B8", lw=0.55, alpha=0.65, zorder=0)
            ax.set_xlim(0, 10)
            ax.set_ylim(*limits(values))
            ax.set_title(label, loc="left", fontsize=16.5, fontweight="bold", color="#2B2B2B", pad=6)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.spines["bottom"].set_color("#808080")
            ax.spines["bottom"].set_linewidth(0.7)
            ax.tick_params(axis="x", labelsize=12, colors="#555555", length=3)
            if row < 3:
                ax.spines["bottom"].set_visible(False)
                ax.tick_params(axis="x", bottom=False, labelbottom=False)
            else:
                ax.set_xticks([0, 5, 10])
                ax.set_xlabel("Time (s)", fontsize=13.5, labelpad=3)
    fig.subplots_adjust(left=0.025, right=0.99, bottom=0.075, top=0.965, wspace=0.13, hspace=0.34)
    fig.savefig(
        OUTPUT / "fig_but_8channel_input_grid.png",
        dpi=300,
        transparent=True,
        facecolor="none",
        edgecolor="none",
    )
    plt.close(fig)


def main() -> None:
    style()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    atlas = pd.read_csv(PROTOCOL / "original_region_atlas.csv", low_memory=False)
    signals = np.load(PROTOCOL / "signals.npz")["X"].astype(np.float32)
    if signals.ndim == 3:
        signals = signals[:, 0, :]
    sample_rows = atlas.loc[
        pd.to_numeric(atlas["source_idx"], errors="coerce").eq(SOURCE_INDEX)
        & atlas["class_name"].astype(str).eq("good")
        & atlas["v116_candidate_type"].astype(str).eq("original_but")
    ]
    assert len(sample_rows) == 1
    sample = sample_rows.iloc[0]
    sample_index = int(sample["idx"])
    train_indices = atlas.loc[atlas["split"].astype(str).eq("train"), "idx"].astype(int).to_numpy()
    stats = dual.compute_channel_stats(signals[train_indices])
    channels = dual.make_dualview_channels(signals[sample_index][None, :], stats)[0]
    assert channels.shape == (8, 1250) and np.isfinite(channels).all()
    time_s = np.arange(channels.shape[1], dtype=float) / FS

    draw_raw(time_s, signals[sample_index])
    draw_channels(time_s, channels)

    names = ["physical", "z", "dz", "baseline_long", "highpass", "detail_fast", "detail_slow", "physical_trend"]
    source = {"time_s": time_s, "processed_but_waveform": signals[sample_index]}
    source.update({name: values for name, values in zip(names, channels)})
    pd.DataFrame(source).to_csv(SOURCE / "fig_but_8channel_input.csv", index=False)
    (SOURCE / "fig_but_8channel_input.json").write_text(
        json.dumps(
            {
                "source_index": SOURCE_INDEX,
                "protocol_index": sample_index,
                "record_id": str(sample["record_id"]),
                "class_name": str(sample["class_name"]),
                "sampling_rate_hz": FS,
                "samples": int(channels.shape[1]),
                "channel_order": names,
                "display_order": [label for _, label in DISPLAY],
                "train_global_mean": float(stats.global_mean),
                "train_global_std": float(stats.global_std),
                "display_note": "Each channel uses its own vertical limits; values in the CSV are unaltered model inputs.",
                "outputs": ["fig_but_raw_waveform_input.png", "fig_but_8channel_input_grid.png"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for name in ("fig_but_raw_waveform_input.png", "fig_but_8channel_input_grid.png"):
        assert (OUTPUT / name).stat().st_size > 10_000


if __name__ == "__main__":
    main()
