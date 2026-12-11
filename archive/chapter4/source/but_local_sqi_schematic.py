from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sqi_pipeline.features.sqi import (  # noqa: E402
    sqi_basSQI,
    sqi_fSQI,
    sqi_kSQI,
    sqi_pSQI,
    sqi_sSQI,
)
from src.supplemental_transformer_experiments.but_sqi_baseline import run as but_sqi  # noqa: E402


DATA = ROOT / "outputs" / "transformer" / "v116_e31" / "source" / "processed_butqdb"
FIGURES = (
    ROOT
    / "outputs"
    / "transformer"
    / "supplemental"
    / "chapter4_evidence_frozen_final"
    / "figures"
)
OUTPUT = FIGURES / "transparent_png" / "fig_but_local_sqi_schematic.png"
SOURCE = FIGURES / "source_data"
INDEX = 2985
FS = 125.0
SQI_NAMES = ("pSQI", "sSQI", "kSQI", "fSQI", "basSQI")
WINDOW_COLORS = ("#D9E9E6", "#E8EFE9", "#DCE8F2", "#EEE5F2")
TEAL = "#2A8C82"
TEXT = "#2B2B2B"
MUTED = "#6F6F6F"


def display_scale(x: np.ndarray) -> np.ndarray:
    lo, hi = np.quantile(np.asarray(x, dtype=float), [0.005, 0.995])
    return (x - (lo + hi) / 2.0) / max((hi - lo) / 2.0, 1e-6)


def local_sqi_matrix(signal: np.ndarray) -> np.ndarray:
    rows = []
    for segment in np.array_split(np.asarray(signal, dtype=np.float32), 4):
        rows.append(
            [
                sqi_pSQI(segment, fs=but_sqi.FS, welch_kwargs=but_sqi.WELCH_KW),
                sqi_sSQI(segment),
                sqi_kSQI(segment),
                sqi_fSQI(segment, flatline_eps=but_sqi.FLATLINE_EPS),
                sqi_basSQI(segment, fs=but_sqi.FS, welch_kwargs=but_sqi.WELCH_KW),
            ]
        )
    values = np.asarray(rows, dtype=float)
    assert values.shape == (4, 5) and np.isfinite(values).all()
    return values


def arrow(ax, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, lw=1.4, color="#757575"))


def draw_matrix(ax, values: np.ndarray) -> None:
    x0, y0, width, height = 0.08, 0.105, 0.38, 0.275
    cell_w, cell_h = width / 5, height / 4
    scaled = np.zeros_like(values)
    for col in range(values.shape[1]):
        lo, hi = values[:, col].min(), values[:, col].max()
        scaled[:, col] = 0.5 if hi <= lo else (values[:, col] - lo) / (hi - lo)
    for col, name in enumerate(SQI_NAMES):
        ax.text(x0 + (col + 0.5) * cell_w, y0 + height + 0.032, name, ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=TEXT)
    for row in range(4):
        ax.text(x0 - 0.018, y0 + height - (row + 0.5) * cell_h, f"W{row + 1}", ha="right", va="center", fontsize=11.5, color=MUTED)
        for col in range(5):
            strength = float(scaled[row, col])
            face = mpl.colors.to_rgba(TEAL, 0.10 + 0.34 * strength)
            ax.add_patch(Rectangle((x0 + col * cell_w, y0 + height - (row + 1) * cell_h), cell_w, cell_h, facecolor=face, edgecolor="#AEBBB8", lw=0.8))
            value = values[row, col]
            label = f"{value:.3f}" if abs(value) < 1 else f"{value:.2f}"
            ax.text(x0 + (col + 0.5) * cell_w, y0 + height - (row + 0.5) * cell_h, label, ha="center", va="center", fontsize=9.5, color=TEXT)
    ax.text(x0 + width / 2, y0 - 0.035, "4 windows × 5 local SQIs", ha="center", va="top", fontsize=12.5, fontweight="bold", color=TEXT)


def draw_summary(ax) -> None:
    x0, y0, width, height = 0.59, 0.14, 0.22, 0.20
    labels = (("min", "median"), ("max", "IQR"))
    for row in range(2):
        for col in range(2):
            x = x0 + col * width / 2
            y = y0 + (1 - row) * height / 2
            ax.add_patch(Rectangle((x, y), width / 2, height / 2, facecolor=mpl.colors.to_rgba("#D5A62E", 0.14), edgecolor="#B9A76F", lw=1.0))
            ax.text(x + width / 4, y + height / 4, labels[row][col], ha="center", va="center", fontsize=12, fontweight="bold", color=TEXT)
    ax.text(x0 + width / 2, y0 + height + 0.045, "Aggregate each SQI", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=TEXT)
    ax.text(x0 + width / 2, y0 - 0.035, "5 SQIs × 4 summaries", ha="center", va="top", fontsize=11.5, color=MUTED)


def draw_output(ax) -> None:
    x0, y0 = 0.865, 0.175
    for row in range(4):
        for col in range(5):
            ax.scatter(x0 + col * 0.017, y0 + row * 0.034, s=38, color=TEAL, alpha=0.82)
    ax.text(x0 + 0.034, y0 + 0.155, "20-D local-SQI vector", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=TEXT)
    ax.text(x0 + 0.034, y0 - 0.040, "RBF-SVM", ha="center", va="top", fontsize=14, fontweight="bold", color=TEAL)


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 11,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    metadata = pd.read_csv(DATA / "metadata.csv")
    row = metadata.iloc[INDEX]
    assert row["y_class"] == "medium" and not bool(row["padded"])
    signal = np.load(DATA / "signals.npz")["X"][INDEX, 0].astype(np.float32)
    values = local_sqi_matrix(signal)
    shown = display_scale(signal)
    time_s = np.arange(signal.size) / FS

    fig = plt.figure(figsize=(13.2, 7.4))
    fig.patch.set_alpha(0)
    wave = fig.add_axes([0.055, 0.53, 0.89, 0.38])
    wave.patch.set_alpha(0)
    for window in range(4):
        wave.axvspan(window * 2.5, (window + 1) * 2.5, color=WINDOW_COLORS[window], alpha=0.58, lw=0)
        wave.text(window * 2.5 + 1.25, 1.36, f"Window {window + 1}\n{window * 2.5:.1f}–{(window + 1) * 2.5:.1f} s", ha="center", va="top", fontsize=11.5, fontweight="bold", color=TEXT)
    wave.plot(time_s, shown, color="#245B78", lw=1.55, solid_capstyle="round")
    wave.set(xlim=(0, 10), ylim=(-1.22, 1.48))
    wave.axis("off")

    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0.5, 0.945, "Split the 10 s waveform into four local windows", ha="center", va="center", fontsize=16.5, fontweight="bold", color=TEXT)
    ax.text(0.27, 0.455, "Compute the same five SQIs in every window", ha="center", va="center", fontsize=14, fontweight="bold", color=TEXT)
    arrow(ax, (0.50, 0.535), (0.50, 0.485))
    draw_matrix(ax, values)
    arrow(ax, (0.48, 0.245), (0.565, 0.245))
    draw_summary(ax)
    arrow(ax, (0.825, 0.245), (0.852, 0.245))
    draw_output(ax)
    ax.text(0.50, 0.025, "iSQI and bSQI are omitted because detector agreement is unstable in 2.5 s windows.", ha="center", va="bottom", fontsize=10.5, color=MUTED)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=300, transparent=True, facecolor="none", edgecolor="none")
    plt.close(fig)

    source_rows = []
    for window in range(4):
        for col, name in enumerate(SQI_NAMES):
            source_rows.append({"window": window + 1, "start_s": window * 2.5, "end_s": (window + 1) * 2.5, "sqi": name, "value": values[window, col]})
    pd.DataFrame(source_rows).to_csv(SOURCE / "fig_but_local_sqi_schematic.csv", index=False)
    (SOURCE / "fig_but_local_sqi_schematic.json").write_text(
        json.dumps(
            {
                "array_index": INDEX,
                "window_id": row["window_id"],
                "record_id": str(row["record_id"]),
                "native_class": row["y_class"],
                "sampling_rate_hz": FS,
                "contract": "four 2.5 s windows; pSQI/sSQI/kSQI/fSQI/basSQI; per-SQI min/median/max/IQR; 20 features",
                "output": OUTPUT.name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    assert OUTPUT.stat().st_size > 20_000


if __name__ == "__main__":
    main()
