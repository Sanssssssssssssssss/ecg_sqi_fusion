from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "outputs" / "sqi_paper_aligned"
DATA = PAPER / "resampled_125" / "1005639.npz"
QRS = PAPER / "qrs" / "1005639.npz"
FIGURES = ROOT / "outputs" / "transformer" / "supplemental" / "chapter4_evidence_frozen_final" / "figures"
OUTPUT = FIGURES / "transparent_png" / "fig_example_but_two_qrs_detectors.png"
SOURCE = FIGURES / "source_data" / "fig_example_but_two_qrs_detectors.csv"
RECORD_ID, LEAD = "1005639", "V5"
START_S, END_S = 0.80, 5.60


def main() -> None:
    data = np.load(DATA, allow_pickle=True)
    qrs = np.load(QRS, allow_pickle=True)
    fs = int(data["fs"])
    lead_index = list(data["leads"]).index(LEAD)
    signal = data["sig_125"][:, lead_index].astype(float)
    start, end = round(START_S * fs), round(END_S * fs)
    view = signal[start:end]
    lo, hi = np.quantile(view, [0.005, 0.995])
    view = (view - (lo + hi) / 2) / max((hi - lo) / 2, 1e-9)
    time = np.arange(start, end) / fs - START_S
    qrs_lead = list(qrs["leads"]).index(LEAD)
    wqrs = np.asarray(qrs["rpeaks_1"][qrs_lead], dtype=int)
    eplimited = np.asarray(qrs["rpeaks_2"][qrs_lead], dtype=int)
    detections = {
        "wqrs": wqrs[(wqrs >= start) & (wqrs < end)],
        "EP Limited": eplimited[(eplimited >= start) & (eplimited < end)],
    }
    assert len(detections["wqrs"]) == len(detections["EP Limited"]) == 5
    assert np.max(np.abs(detections["wqrs"] - detections["EP Limited"])) <= round(0.15 * fs)
    display_peaks = []
    for left, right in zip(detections["wqrs"], detections["EP Limited"]):
        center = round((int(left) + int(right)) / 2)
        local_start, local_end = center - round(0.12 * fs), center + round(0.12 * fs) + 1
        display_peaks.append(local_start + int(np.argmax(signal[local_start:local_end])))
    display_peaks = np.asarray(display_peaks, dtype=int)

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 18,
        "legend.frameon": False,
    })
    fig, ax = plt.subplots(figsize=(13.5, 3.3))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.plot(time, view, color="#343434", lw=2.0, solid_capstyle="round", zorder=1)

    styles = {
        "wqrs": dict(marker="o", s=112, facecolors="none", edgecolors="#2F6FA5", linewidths=2.4),
        "EP Limited": dict(marker="x", s=92, color="#D18B28", linewidths=2.6),
    }
    rows = []
    for name, peaks in detections.items():
        x = display_peaks / fs - START_S
        y = view[display_peaks - start]
        ax.scatter(x, y, label=name, zorder=3, **styles[name])
        rows.extend(
            {
                "record_id": RECORD_ID,
                "lead": LEAD,
                "detector": name,
                "detector_sample": int(p),
                "detector_time_s": float(p / fs),
                "display_peak_sample": int(dp),
                "display_peak_time_s": float(dp / fs),
            }
            for p, dp in zip(peaks, display_peaks)
        )

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, handletextpad=0.45, columnspacing=1.5, fontsize=18)
    ax.plot([2.82, 3.82], [-1.30, -1.30], color="#343434", lw=2.1, clip_on=False)
    ax.text(3.32, -1.21, "1 s", ha="center", va="bottom", fontsize=17, color="#343434")
    ax.set(xlim=(0, END_S - START_S), ylim=(-1.39, 1.72))
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.04, top=0.99)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=300, transparent=True, facecolor="none", edgecolor="none")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(SOURCE, index=False)
    assert OUTPUT.stat().st_size > 20_000 and SOURCE.stat().st_size > 100


if __name__ == "__main__":
    main()
