from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "outputs" / "transformer" / "v116_e31" / "source" / "processed_butqdb"
FIGURE_DIR = (
    ROOT
    / "outputs"
    / "transformer"
    / "supplemental"
    / "chapter4_evidence_frozen_final"
    / "figures"
)
OUTPUT_DIR = FIGURE_DIR / "transparent_png"
SOURCE_DIR = FIGURE_DIR / "source_data"

EXAMPLES = {
    "good": {
        "index": 6611,
        "expected_class": "good",
        "filename": "fig_example_but_good_ecg.png",
        "color": "#245B78",
    },
    "baseline_wander": {
        "index": 25272,
        "expected_class": "bad",
        "filename": "fig_example_but_baseline_wander_ecg.png",
        "color": "#B44F52",
    },
}

ANIMATIONS = {
    "good": {
        "indices": [6611, 6628, 3154, 2905, 3079],
        "expected_class": "good",
        "filename": "fig_example_but_good_ecg_5frame.gif",
        "color": "#245B78",
    },
    "bad": {
        "indices": [25272, 25231, 25235, 25585, 25032],
        "expected_class": "bad",
        "filename": "fig_example_but_bad_ecg_5frame.gif",
        "color": "#B44F52",
    },
}

QUALITY_TRIO = (
    ("Good", 6611, "good", "#245B78"),
    ("Medium", 2985, "medium", "#2A8C82"),
    ("Bad", 25272, "bad", "#B44F52"),
)


def display_scale(signal: np.ndarray) -> np.ndarray:
    low, high = np.quantile(signal.astype(float), [0.005, 0.995])
    return (signal - (low + high) / 2) / ((high - low) / 2)


def draw_trace(time_s: np.ndarray, signal: np.ndarray, color: str, destination: Path) -> None:
    mpl.rcParams.update({"font.family": "sans-serif", "axes.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(8.0, 2.05))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.plot(time_s, signal, color=color, lw=1.8, solid_capstyle="round")
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.12, 1.12)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(destination, dpi=300, transparent=True, facecolor="none", edgecolor="none")
    plt.close(fig)


def render_trace(time_s: np.ndarray, signal: np.ndarray, color: str) -> Image.Image:
    fig, ax = plt.subplots(figsize=(8.0, 2.05))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.plot(time_s, signal, color=color, lw=1.8, solid_capstyle="round")
    ax.set(xlim=(0, 10), ylim=(-1.12, 1.12))
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=200, transparent=True, facecolor="none", edgecolor="none")
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGBA")


def gif_palette_frame(rgba: Image.Image, color: str) -> Image.Image:
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    indices = np.zeros(alpha.shape, dtype=np.uint8)
    visible = alpha > 8
    indices[visible] = 1 + (alpha[visible].astype(np.uint16) * 254 // 255).astype(np.uint8)
    frame = Image.fromarray(indices, mode="P")
    foreground = np.asarray(mpl.colors.to_rgb(color)) * 255
    background = np.asarray([249, 248, 246])
    palette = [0, 0, 0]
    for index in range(1, 256):
        weight = (index - 1) / 254
        palette.extend(np.rint(background * (1 - weight) + foreground * weight).astype(int).tolist())
    frame.putpalette(palette)
    frame.info["transparency"] = 0
    return frame


def draw_animation(
    time_s: np.ndarray,
    signals: list[np.ndarray],
    color: str,
    destination: Path,
) -> None:
    frames = [gif_palette_frame(render_trace(time_s, signal, color), color) for signal in signals]
    frames[0].save(
        destination,
        save_all=True,
        append_images=frames[1:],
        duration=1000,
        loop=0,
        disposal=2,
        transparency=0,
        optimize=False,
    )
    with Image.open(destination) as check:
        assert check.n_frames == len(frames) and check.info.get("duration") == 1000 and check.info.get("loop") == 0


def draw_quality_trio(time_s: np.ndarray, signals: list[np.ndarray], destination: Path) -> None:
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 10.5), sharex=True)
    fig.patch.set_alpha(0)
    for ax, (label, _, _, color), signal in zip(axes, QUALITY_TRIO, signals):
        ax.patch.set_alpha(0)
        ax.plot(time_s, signal, color=color, lw=1.7, solid_capstyle="round")
        ax.set(xlim=(0, 10), ylim=(-1.30, 1.90))
        ax.text(0.5, 0.95, label, transform=ax.transAxes, fontsize=20.5, fontweight="bold", color=color, ha="center", va="top")
        ax.axis("off")
    fig.subplots_adjust(left=0.025, right=0.99, bottom=0.015, top=0.995, hspace=0.16)
    fig.savefig(destination, dpi=300, transparent=True, facecolor="none", edgecolor="none")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(DATA_DIR / "metadata.csv")
    signals = np.load(DATA_DIR / "signals.npz")["X"][:, 0]
    time_s = np.arange(signals.shape[1]) / 125.0

    source = {"time_s": time_s}
    provenance = {"sampling_rate_hz": 125, "display_transform": "affine centring and scaling by the 0.5/99.5 percentile range"}
    for name, spec in EXAMPLES.items():
        row = metadata.iloc[spec["index"]]
        assert row["y_class"] == spec["expected_class"] and not bool(row["padded"])
        display_signal = display_scale(signals[spec["index"]])
        draw_trace(time_s, display_signal, spec["color"], OUTPUT_DIR / spec["filename"])
        source[f"{name}_processed_amplitude"] = signals[spec["index"]]
        source[f"{name}_display_amplitude"] = display_signal
        provenance[name] = {
            "array_index": spec["index"],
            "window_id": row["window_id"],
            "record_id": str(row["record_id"]),
            "subject_id": str(row["subject_id"]),
            "start_sec": float(row["start_sec"]),
            "end_sec": float(row["end_sec"]),
            "native_class": row["y_class"],
            "output": spec["filename"],
        }

    pd.DataFrame(source).to_csv(SOURCE_DIR / "fig_example_but_ecg_signals.csv", index=False)
    (SOURCE_DIR / "fig_example_but_ecg_signals.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    animation_source = []
    animation_manifest = {"sampling_rate_hz": 125, "frame_duration_ms": 1000, "loop": "infinite"}
    for name, spec in ANIMATIONS.items():
        display_signals = []
        animation_manifest[name] = {"output": spec["filename"], "frames": []}
        for frame_number, array_index in enumerate(spec["indices"], start=1):
            row = metadata.iloc[array_index]
            assert row["y_class"] == spec["expected_class"] and not bool(row["padded"])
            display_signal = display_scale(signals[array_index])
            display_signals.append(display_signal)
            animation_manifest[name]["frames"].append(
                {
                    "frame": frame_number,
                    "array_index": array_index,
                    "window_id": row["window_id"],
                    "record_id": str(row["record_id"]),
                    "subject_id": str(row["subject_id"]),
                    "start_sec": float(row["start_sec"]),
                    "native_class": row["y_class"],
                }
            )
            animation_source.extend(
                {
                    "group": name,
                    "frame": frame_number,
                    "array_index": array_index,
                    "time_s": time,
                    "processed_amplitude": processed,
                    "display_amplitude": display,
                }
                for time, processed, display in zip(time_s, signals[array_index], display_signal)
            )
        draw_animation(time_s, display_signals, spec["color"], OUTPUT_DIR / spec["filename"])

    pd.DataFrame(animation_source).to_csv(SOURCE_DIR / "fig_example_but_ecg_animations.csv", index=False)
    (SOURCE_DIR / "fig_example_but_ecg_animations.json").write_text(
        json.dumps(animation_manifest, indent=2), encoding="utf-8"
    )

    trio_signals = []
    trio_source = {"time_s": time_s}
    trio_manifest = {"sampling_rate_hz": 125, "display_transform": provenance["display_transform"], "rows": []}
    for label, array_index, expected_class, _ in QUALITY_TRIO:
        row = metadata.iloc[array_index]
        assert row["y_class"] == expected_class and not bool(row["padded"])
        shown = display_scale(signals[array_index])
        trio_signals.append(shown)
        trio_source[f"{expected_class}_processed_amplitude"] = signals[array_index]
        trio_source[f"{expected_class}_display_amplitude"] = shown
        trio_manifest["rows"].append(
            {
                "label": label,
                "array_index": array_index,
                "window_id": row["window_id"],
                "record_id": str(row["record_id"]),
                "subject_id": str(row["subject_id"]),
                "start_sec": float(row["start_sec"]),
                "native_class": row["y_class"],
            }
        )
    trio_output = OUTPUT_DIR / "fig_example_but_good_medium_bad_signals.png"
    draw_quality_trio(time_s, trio_signals, trio_output)
    pd.DataFrame(trio_source).to_csv(SOURCE_DIR / "fig_example_but_good_medium_bad_signals.csv", index=False)
    (SOURCE_DIR / "fig_example_but_good_medium_bad_signals.json").write_text(
        json.dumps(trio_manifest, indent=2), encoding="utf-8"
    )
    assert trio_output.stat().st_size > 10_000


if __name__ == "__main__":
    main()
