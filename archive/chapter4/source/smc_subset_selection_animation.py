from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
FIGURE_DIR = (
    ROOT
    / "outputs"
    / "transformer"
    / "supplemental"
    / "chapter4_evidence_frozen_final"
    / "figures"
)
OUTPUT = FIGURE_DIR / "transparent_png" / "fig_smc_subset_selection_animation.gif"
SOURCE_DIR = FIGURE_DIR / "source_data"

COLORS = {
    "native-derived": "#4C78A8",
    "PTB-XL": "#F2A541",
    "noise-style": "#8C6BB1",
}
TEXT = "#2B2B2B"
MUTED = "#747474"
TEAL = "#2A8C82"
GOLD = "#D5A62E"
PANEL = "none"

CANDIDATE_SOURCES = ["native-derived", "PTB-XL", "noise-style"] * 6 + ["native-derived", "PTB-XL"]
INITIAL = [
    [0, 4, 8, 12, 16, 18],
    [1, 5, 9, 13, 15, 19],
    [2, 6, 10, 11, 14, 17],
    [0, 5, 7, 13, 16, 17],
    [3, 4, 9, 12, 14, 18],
    [1, 6, 8, 11, 15, 19],
]
INITIAL_ENERGY = [0.78, 0.31, 0.56, 0.85, 0.27, 0.67]
RESAMPLED_FROM = [1, 1, 4, 4, 4, 2]
RESAMPLED = [INITIAL[index].copy() for index in RESAMPLED_FROM]
MUTATIONS = [(1, 8), (4, 0), (0, 6), (5, 0), (2, 6), (3, 8)]
MUTATED = [members.copy() for members in RESAMPLED]
for members, (slot, replacement) in zip(MUTATED, MUTATIONS):
    members[slot] = replacement
FINAL_ENERGY = [0.35, 0.29, 0.24, 0.16, 0.22, 0.39]

BETA_PROGRESS = [0.00, 0.00, 0.00, 0.40, 0.40, 0.70, 1.00, 1.00]
STEPS = [
    "Build the train-only candidate bank",
    "Draw 64 feasible subsets at \u03b2 = 0",
    "Score each subset against the anchor distribution",
    "Increase \u03b2 and give lower-energy subsets more weight",
    "If ESS \u2264 P/2, resample the weighted particles",
    "Swap records within support bins while preserving feasibility",
    "At \u03b2 = 1, continue mutation until the best energy stabilises",
    "Append the lowest-energy feasible subset seen during the run",
]
DURATIONS_MS = [1800, 2000, 2200, 2200, 2400, 2600, 2400, 3200]
POSITIONS = [(0.30, 0.53), (0.53, 0.53), (0.76, 0.53), (0.30, 0.22), (0.53, 0.22), (0.76, 0.22)]


def rounded_box(ax, x, y, width, height, *, face=PANEL, edge="#C8C8C8", alpha=1.0, lw=1.2, zorder=1):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.005,rounding_size=0.007",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_header(ax, stage: int) -> None:
    progress = BETA_PROGRESS[stage]
    ax.text(0.04, 0.945, f"Step {stage + 1} of {len(STEPS)}", fontsize=11.5, fontweight="bold", color=TEAL, va="center")
    ax.text(0.66, 0.945, r"ESS-adaptive  $\beta$", fontsize=12, color=TEXT, ha="right", va="center")
    x0, x1, y = 0.68, 0.94, 0.945
    ax.plot([x0, x1], [y, y], color="#C9C9C9", lw=2.2, solid_capstyle="round")
    ax.plot([x0, x0 + progress * (x1 - x0)], [y, y], color=TEAL, lw=2.2, solid_capstyle="round")
    ax.scatter([x0 + progress * (x1 - x0)], [y], s=36, color=TEAL, edgecolor="white", linewidth=0.8, zorder=5)
    ax.text(x0, 0.914, "0", fontsize=9.5, color=MUTED, ha="center")
    ax.text((x0 + x1) / 2, 0.914, "adaptive", fontsize=9.5, color=MUTED, ha="center")
    ax.text(x1, 0.914, "1", fontsize=9.5, color=MUTED, ha="center")
    ax.text(0.50, 0.855, STEPS[stage], fontsize=15.5, fontweight="bold", color=TEXT, ha="center")


def draw_bank(ax, alpha=1.0) -> None:
    rounded_box(ax, 0.035, 0.17, 0.19, 0.65, edge="#A8B7C2", alpha=alpha)
    ax.text(0.13, 0.785, "Candidate bank", fontsize=14, fontweight="bold", color=TEXT, ha="center", alpha=alpha)
    ax.text(0.13, 0.746, "train-only candidates", fontsize=10.5, color=MUTED, ha="center", alpha=alpha)
    for index, source in enumerate(CANDIDATE_SOURCES):
        row, col = divmod(index, 4)
        x, y = 0.069 + col * 0.041, 0.69 - row * 0.083
        ax.scatter(x, y, s=150, color=COLORS[source], edgecolor="white", linewidth=1.0, alpha=alpha, zorder=4)
    for y, source in zip([0.255, 0.218, 0.181], COLORS):
        ax.scatter(0.067, y, s=55, color=COLORS[source], alpha=alpha)
        ax.text(0.085, y, source, fontsize=9.5, color=MUTED, va="center", alpha=alpha)


def draw_particle(
    ax,
    x,
    y,
    members,
    label,
    *,
    energy=None,
    alpha=1.0,
    edge="#BFC4C7",
    origin=None,
    mutation_slot=None,
    width=0.20,
    height=0.22,
    lw=1.2,
) -> None:
    rounded_box(ax, x, y, width, height, edge=edge, alpha=alpha, lw=lw)
    ax.text(x + 0.017, y + height - 0.031, label, fontsize=13, fontweight="bold", color=TEXT, alpha=alpha)
    if origin is not None:
        ax.text(x + width - 0.014, y + height - 0.031, origin, fontsize=9, color=MUTED, ha="right", alpha=alpha)
    dot_positions = []
    for slot, candidate in enumerate(members):
        row, col = divmod(slot, 3)
        px = x + 0.052 + col * (width * 0.27)
        py = y + height - 0.083 - row * (height * 0.32)
        dot_positions.append((px, py))
        source = CANDIDATE_SOURCES[candidate]
        ax.scatter(px, py, s=110 if width <= 0.21 else 170, color=COLORS[source], edgecolor="white", linewidth=0.9, alpha=alpha, zorder=5)
        if slot == mutation_slot:
            ax.scatter(px, py, s=205, facecolor="none", edgecolor=GOLD, linewidth=2.1, alpha=alpha, zorder=6)
    if energy is not None:
        bx, by, bw = x + 0.017, y + 0.025, width - 0.034
        ax.text(bx, by + 0.013, "E", fontsize=9.5, color=MUTED, va="center", alpha=alpha)
        ax.plot([bx + 0.022, bx + bw], [by + 0.013] * 2, color="#DADADA", lw=4, solid_capstyle="round", alpha=alpha)
        ax.plot([bx + 0.022, bx + 0.022 + (bw - 0.022) * energy], [by + 0.013] * 2, color="#787878", lw=4, solid_capstyle="round", alpha=alpha)
    return dot_positions


def draw_particles(ax, members, energies=None, *, alphas=None, edges=None, origins=None, mutation_card=None):
    for index, ((x, y), subset) in enumerate(zip(POSITIONS, members)):
        draw_particle(
            ax,
            x,
            y,
            subset,
            rf"$S_{{{index + 1}}}$",
            energy=None if energies is None else energies[index],
            alpha=1.0 if alphas is None else alphas[index],
            edge="#BFC4C7" if edges is None else edges[index],
            origin=None if origins is None else origins[index],
            mutation_slot=MUTATIONS[index][0] if mutation_card == index else None,
            lw=2.2 if edges is not None and edges[index] != "#BFC4C7" else 1.2,
        )


def draw_final(ax) -> None:
    selected = MUTATED[3]
    draw_particle(ax, 0.38, 0.34, selected, r"selected $S^*$", energy=FINAL_ENERGY[3], edge=TEAL, width=0.27, height=0.30, lw=2.6)
    ax.text(0.515, 0.675, "minimum E over all visited feasible subsets", fontsize=11, color=TEAL, fontweight="bold", ha="center")
    ax.add_patch(FancyArrowPatch((0.67, 0.49), (0.765, 0.49), arrowstyle="-|>", mutation_scale=17, lw=1.8, color=TEXT))
    ax.text(0.716, 0.53, "append", fontsize=11, color=MUTED, ha="center")
    rounded_box(ax, 0.775, 0.34, 0.18, 0.30, face="#F3F7F5", edge=TEAL, lw=2.0)
    ax.text(0.865, 0.595, "Training set", fontsize=14.5, fontweight="bold", color=TEXT, ha="center")
    for row in range(3):
        y = 0.535 - row * 0.044
        ax.plot([0.81, 0.915], [y, y], color="#9FA9A5", lw=3.2, solid_capstyle="round")
    for slot, candidate in enumerate(selected):
        row, col = divmod(slot, 3)
        ax.scatter(0.825 + col * 0.04, 0.402 - row * 0.035, s=72, color=COLORS[CANDIDATE_SOURCES[candidate]], edgecolor="white", linewidth=0.8)
    ax.text(0.865, 0.305, "selected records appended", fontsize=10.5, color=MUTED, ha="center")


def render_stage(stage: int) -> Image.Image:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
        }
    )
    fig, ax = plt.subplots(figsize=(10, 5.625))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    draw_header(ax, stage)
    draw_bank(ax, alpha=0.30 if stage == 7 else 1.0)

    if stage == 0:
        ax.add_patch(FancyArrowPatch((0.245, 0.50), (0.43, 0.50), arrowstyle="-|>", mutation_scale=18, lw=1.8, color=MUTED))
        ax.text(0.34, 0.55, "draw a constrained\nsubset", fontsize=13.5, color=MUTED, ha="center")
        rounded_box(ax, 0.46, 0.36, 0.25, 0.28, face="#FAFAFA", edge="#CFCFCF", alpha=0.55, lw=1.2)
        ax.text(0.585, 0.50, "Each particle is one\ncomplete feasible subset.", fontsize=15, color=MUTED, ha="center", va="center", linespacing=1.35)
    elif stage == 1:
        draw_particles(ax, INITIAL)
        ax.add_patch(FancyArrowPatch((0.235, 0.50), (0.285, 0.50), arrowstyle="-|>", mutation_scale=15, lw=1.5, color=MUTED))
        ax.text(0.26, 0.53, r"$\beta=0$", fontsize=10.5, color=MUTED, ha="center")
        ax.text(0.63, 0.805, "Every subset satisfies the frozen support, donor and patient constraints.", fontsize=11.5, color=MUTED, ha="center")
    elif stage == 2:
        draw_particles(ax, INITIAL, INITIAL_ENERGY)
        ax.text(0.61, 0.805, r"$E(S)=D_{\mu}/b_{\mu}+D_{\sigma}/b_{\sigma}+D_Q/b_Q$", fontsize=13.5, color=MUTED, ha="center")
        ax.text(0.925, 0.805, "lower E = closer to anchor", fontsize=10.5, color=TEAL, ha="right")
    elif stage == 3:
        alphas = [0.28, 1.0, 0.48, 0.22, 1.0, 0.36]
        edges = ["#BFC4C7", TEAL, "#BFC4C7", "#BFC4C7", TEAL, "#BFC4C7"]
        draw_particles(ax, INITIAL, INITIAL_ENERGY, alphas=alphas, edges=edges)
        ax.text(0.61, 0.805, r"weight $\propto \exp(-\Delta\beta E)$", fontsize=13.5, color=MUTED, ha="center")
        ax.text(0.925, 0.805, "low E \u2192 high weight", fontsize=10.5, color=TEAL, ha="right")
    elif stage == 4:
        origins = [rf"from $S_{{{index + 1}}}$" for index in RESAMPLED_FROM]
        draw_particles(ax, RESAMPLED, origins=origins)
        ax.text(0.63, 0.805, "High-weight particles are copied; low-weight particles disappear.", fontsize=11.5, color=MUTED, ha="center")
        for x, y in [POSITIONS[1], POSITIONS[3], POSITIONS[4]]:
            ax.add_patch(FancyArrowPatch((x - 0.015, y + 0.245), (x + 0.055, y + 0.245), connectionstyle="arc3,rad=-0.45", arrowstyle="-|>", mutation_scale=10, lw=1.2, color=TEAL))
    elif stage == 5:
        draw_particles(ax, MUTATED, origins=["mutated"] * 6, mutation_card=3)
        target_x = POSITIONS[3][0] + 0.052 + 2 * (0.20 * 0.27)
        target_y = POSITIONS[3][1] + 0.22 - 0.083 - 1 * (0.22 * 0.32)
        old_x, old_y = target_x + 0.027, target_y + 0.043
        ax.scatter(old_x, old_y, s=110, color=COLORS["native-derived"], edgecolor="white", linewidth=0.9, zorder=6)
        ax.plot([old_x - 0.008, old_x + 0.008], [old_y - 0.011, old_y + 0.011], color=GOLD, lw=1.7, zorder=7)
        ax.plot([old_x - 0.008, old_x + 0.008], [old_y + 0.011, old_y - 0.011], color=GOLD, lw=1.7, zorder=7)
        ax.add_patch(FancyArrowPatch((0.069, 0.441), (target_x - 0.012, target_y), connectionstyle="arc3,rad=-0.10", arrowstyle="-|>", mutation_scale=16, lw=1.6, linestyle="--", color=GOLD))
        ax.add_patch(FancyArrowPatch((old_x, old_y), (0.151, 0.358), connectionstyle="arc3,rad=-0.12", arrowstyle="-|>", mutation_scale=14, lw=1.4, linestyle="--", color=MUTED))
        ax.text(0.63, 0.805, "One record leaves as another enters; the subset remains feasible.", fontsize=11.5, color=MUTED, ha="center")
    elif stage == 6:
        best = int(np.argmin(FINAL_ENERGY))
        alphas = [0.45, 0.58, 0.72, 1.0, 0.78, 0.38]
        edges = [TEAL if index == best else "#BFC4C7" for index in range(6)]
        draw_particles(ax, MUTATED, FINAL_ENERGY, alphas=alphas, edges=edges)
        ax.text(0.63, 0.805, "The lowest energy reached so far is retained throughout this terminal phase.", fontsize=11.5, color=MUTED, ha="center")
    else:
        draw_final(ax)

    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=160, transparent=True, facecolor="none", edgecolor="none")
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGBA")


def gif_frame(rgba: Image.Image) -> Image.Image:
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    background = Image.new("RGBA", rgba.size, (249, 248, 246, 255))
    background.alpha_composite(rgba)
    quantized = background.convert("RGB").quantize(colors=255, dither=Image.Dither.NONE)
    indices = np.asarray(quantized, dtype=np.uint8).copy()
    indices[alpha <= 8] = 255
    frame = Image.fromarray(indices, mode="P")
    frame.putpalette(quantized.getpalette()[: 255 * 3] + [0, 0, 0])
    frame.info["transparency"] = 255
    return frame


def write_source_data() -> None:
    rows = []
    stage_sets = {"initial": INITIAL, "resampled": RESAMPLED, "mutated": MUTATED}
    stage_energy = {"initial": INITIAL_ENERGY, "resampled": [None] * 6, "mutated": FINAL_ENERGY}
    for stage, subsets in stage_sets.items():
        for particle, members in enumerate(subsets, start=1):
            for slot, candidate in enumerate(members, start=1):
                rows.append(
                    {
                        "stage": stage,
                        "particle": particle,
                        "slot": slot,
                        "candidate": candidate + 1,
                        "source": CANDIDATE_SOURCES[candidate],
                        "relative_energy": stage_energy[stage][particle - 1],
                    }
                )
    pd.DataFrame(rows).to_csv(SOURCE_DIR / "fig_smc_subset_selection_animation.csv", index=False)
    manifest = {
        "status": "schematic_not_measured_data",
        "algorithm_particle_count": 64,
        "displayed_particle_count": 6,
        "records_shown_per_particle": 6,
        "beta_schedule": "ESS-adaptive from 0 to 1; display progress is schematic",
        "resampling": "systematic and conditional on ESS <= P/2",
        "terminal_phase": "mutation at beta=1 until best-energy improvement stabilises",
        "frame_durations_ms": DURATIONS_MS,
        "steps": STEPS,
        "output": OUTPUT.name,
        "semantics": "Each particle is a complete constrained candidate subset; within-bin mutation swaps records while preserving feasibility and does not modify waveforms; the final subset is the lowest-energy feasible subset across all visited particles.",
    }
    (SOURCE_DIR / "fig_smc_subset_selection_animation.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    frames = [gif_frame(render_stage(stage)) for stage in range(len(STEPS))]
    frames[0].save(
        OUTPUT,
        save_all=True,
        append_images=frames[1:],
        duration=DURATIONS_MS,
        loop=0,
        disposal=2,
        transparency=255,
        optimize=False,
    )
    write_source_data()
    with Image.open(OUTPUT) as check:
        assert check.n_frames == len(STEPS) and check.info.get("loop") == 0


if __name__ == "__main__":
    main()
