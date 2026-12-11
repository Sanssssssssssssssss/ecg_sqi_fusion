from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .common import FROZEN_OUT, ROOT, Paths


MAIN_NAMES = (
    "fig_D1_distribution_repair_summary.png",
    "fig_D2_top_drift_features.png",
    "fig_D3_seta_ours_vs_paper_em_ma_distribution.png",
    "fig_D4_but_medium_bad_gapfill_distribution.png",
    "fig_D5_but_v116_generation_examples.png",
    "fig_M1_seta_model_performance.png",
    "fig_M19_but_corrected_local_noise_counterfactual.png",
    "fig_M2_but_model_comparison.png",
    "fig_M20_seta_roc_pr_curves.png",
    "fig_M3_but_good_medium_boundary_audit.png",
    "fig_M4_but_mlp_error_conformer_correct_examples.png",
    "fig_M4_good_candidate_gallery.png",
    "fig_M5_but_query_patching.png",
    "fig_M6_but_time_local_latent_transplant.png",
    "fig_M7_but_architecture_ablation.png",
    "fig_M8_but_sqi_locked_local_degradation.png",
    "fig_M9_but_real_pair_segment_transplant.png",
    "fig_R1_smc_convergence.png",
    "fig_R2_but_window_models.png",
    "fig_R3_seta_independent_audit.png",
    "fig_R4_but_revised_smc_audit.png",
    "fig_R4_subject111_bad_window_audit.png",
    "fig_R4_subject111_medium_window_audit.png",
    "fig_T1_but_training_dynamics.png",
    "fig_T2_seta_training_dynamics.png",
)

BASELINE_NAMES = (
    "lm_mlp_confmat_seed0.png",
    "val_metric_vs_J_seed0.png",
    "lm_mlp_roc_maxacc_seed0.png",
    "lm_mlp_roc_seed0.png",
    "bSQI_roc_maxacc_seed0.png",
)


@contextmanager
def _transparent_savefig() -> Iterator[None]:
    """Force native transparent export while the original renderers run."""
    original = matplotlib.figure.Figure.savefig

    def savefig(fig: matplotlib.figure.Figure, fname: object, *args: object, **kwargs: object) -> object:
        kwargs["transparent"] = True
        kwargs["facecolor"] = "none"
        kwargs["edgecolor"] = "none"
        return original(fig, fname, *args, **kwargs)

    matplotlib.figure.Figure.savefig = savefig  # type: ignore[method-assign]
    try:
        yield
    finally:
        matplotlib.figure.Figure.savefig = original  # type: ignore[method-assign]


def _legacy_paths(figures: Path) -> SimpleNamespace:
    source = Paths(FROZEN_OUT)
    values = {
        name: getattr(source, name)
        for name in (
            "out",
            "seta",
            "seta_arms",
            "seta_models",
            "but",
            "tables",
            "audit_json",
            "repair_json",
            "seta_models_json",
            "but_models_json",
            "report_md",
        )
    }
    values.update(
        figures=figures,
        source_data=figures / "source_data",
        reports=figures / "reports",
    )
    for path in (values["figures"], values["source_data"], values["reports"]):
        path.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(**values)


def _redraw_final_seta(figures: Path) -> None:
    from . import final_figures_seta as module

    paths = module._paths(FROZEN_OUT)
    paths["figures"] = figures
    paths["source"] = figures / "source_data"
    paths["source"].mkdir(parents=True, exist_ok=True)
    results = json.loads(paths["results"].read_text(encoding="utf-8"))
    workspace_hash = results["model_results"]["seta"]["materialization"]["workspace_hash"]
    module._figure16(paths, workspace_hash)
    module._figure18(paths, results, workspace_hash)
    module._figure_roc_pr(paths, results, workspace_hash)


def _redraw_final_but(figures: Path) -> None:
    # The renderer's audit import only needs this symbol to exist; redraw never calls it.
    from . import seta_sqi

    if not hasattr(seta_sqi, "revision_fixed_generated"):
        setattr(seta_sqi, "revision_fixed_generated", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("not available in redraw mode")))
    from . import final_figures_but as module

    original = module.FigurePaths.from_workspace(ROOT)
    paths = replace(original, figures=figures, source_data=figures / "source_data")
    paths.source_data.mkdir(parents=True, exist_ok=True)
    bundles = module._prediction_bundles(original)
    module._figure17(paths)
    module._figure19(paths, bundles)
    module._figure20(paths, bundles)


def _redraw_legacy_core(figures: Path, paths: SimpleNamespace) -> None:
    from . import figures as module

    module._fig_d1(paths)
    module._fig_d2(paths)
    module._fig_m4(paths)


def _redraw_d5(figures: Path, source_data: Path) -> None:
    frame = pd.read_csv(source_data / "fig_D5_but_v116_generation_examples_source_data.csv")
    fig, axes = plt.subplots(2, 4, figsize=(16, 5.7), sharex=True)
    colors = {"original": "#178C7A", "generated": "#326CB0"}
    for column in range(1, 5):
        for row_index, row_name in enumerate(("original", "generated")):
            axis = axes[row_index, column - 1]
            part = frame.loc[(frame["column"] == column) & (frame["row"] == row_name)].sort_values("time_s")
            axis.plot(part["time_s"], part["amplitude_au"], color=colors[row_name], lw=1.15)
            axis.set_xlim(0, 10)
            axis.grid(color="#E6E6E6", lw=0.55)
            axis.spines[["top", "right"]].set_visible(False)
            axis.text(
                0.98,
                0.08,
                f"idx {int(part['idx'].iloc[0])}",
                transform=axis.transAxes,
                ha="right",
                color="#666666",
                fontsize=7,
            )
            if column == 1:
                axis.set_ylabel("Amplitude (a.u.)")
            if row_index == 0:
                axis.set_title(str(part["column_title"].iloc[0]).replace(" / ", "\n"), fontsize=10)
            else:
                axis.set_xlabel("Time (s)")
    axes[0, 0].text(-0.34, 0.5, "Original", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="center", color=colors["original"], fontsize=9, fontweight="bold")
    axes[1, 0].text(-0.34, 0.5, "Generated", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="center", color=colors["generated"], fontsize=9, fontweight="bold")
    axes[0, 0].text(-0.33, 1.42, "a", transform=axes[0, 0].transAxes, fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.085, right=0.995, top=0.79, bottom=0.15, wspace=0.28, hspace=0.38)
    fig.savefig(figures / "fig_D5_but_v116_generation_examples.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


def _redraw_good_gallery(figures: Path, source_data: Path) -> None:
    selection = pd.read_csv(source_data / "fig_M4_good_candidate_gallery_selection.csv")
    waves = pd.read_csv(source_data / "fig_M4_good_candidate_gallery_waveforms.csv")
    selection = selection.reset_index(drop=True).head(16)
    fig, axes = plt.subplots(4, 4, figsize=(14, 8.5), sharex=True, sharey=True)
    for position, (axis, row) in enumerate(zip(axes.flat, selection.itertuples(index=False))):
        rank = position + 1
        part = waves.loc[waves["rank"].eq(rank)].sort_values("time_s")
        axis.plot(part["time_s"], part["z"], color="#4C78A8", lw=0.8)
        axis.set_xlim(0, 10)
        axis.set_ylim(-2.8, 2.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_title(
            f"{row.record_id}  L={row.l_detail:.2f}  M={row.mlp_gm_margin:.2f}  C={row.conformer_gm_margin:.2f}",
            fontsize=6.5,
        )
        if position % 4 == 0:
            axis.set_ylabel("Amplitude (a.u.)")
        if position >= 12:
            axis.set_xlabel("Time (s)")
    fig.tight_layout(h_pad=1.1, w_pad=1.0)
    fig.savefig(figures / "fig_M4_good_candidate_gallery.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _redraw_m9(figures: Path, source_data: Path) -> None:
    raw = pd.read_csv(source_data / "fig_M9_segment_transplant_raw.csv")
    waves = pd.read_csv(source_data / "fig_M9_example_waves.csv")
    fig = plt.figure(figsize=(7.4, 5.1))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])
    wave_axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    colors = {"good": "#4C78A8", "medium": "#C44E52", "transplanted": "#66A61E"}
    offsets = {"good": 1.65, "medium": 0.0, "transplanted": -1.65}
    for axis, pair_id in zip(wave_axes, sorted(waves["pair_id"].unique())[:3]):
        part = waves.loc[waves["pair_id"].eq(pair_id)]
        for trace in ("good", "medium", "transplanted"):
            line = part.loc[part["trace"].eq(trace)].sort_values("time_s")
            axis.plot(line["time_s"], line["value"] + offsets[trace], color=colors[trace], lw=0.7)
        window = raw.loc[raw["pair_id"].eq(pair_id)].iloc[0]
        axis.axvspan(float(window.window_start_s), float(window.window_stop_s), color="#E6AB02", alpha=0.18, lw=0)
        axis.set_xlim(float(part["time_s"].min()), float(part["time_s"].max()))
        axis.set_ylim(-2.9, 2.9)
        axis.set_yticks([1.65, 0.0, -1.65], ["good", "medium", "transplant"])
        axis.set_xlabel("Time (s)")
        axis.spines[["top", "right"]].set_visible(False)
    wave_axes[0].set_ylabel("Amplitude (a.u.)")
    wave_axes[0].text(-0.14, 1.08, "a", transform=wave_axes[0].transAxes, fontweight="bold", fontsize=9)

    accepted = raw.loc[raw["accepted"].eq(1)].copy()
    response = accepted.groupby(["recipient_class", "control"], as_index=False)["delta_conformer_medium_logit"].mean()
    axis_b = fig.add_subplot(grid[1, :2])
    controls = ["top-local", "random", "same-class"]
    x = np.arange(len(controls))
    width = 0.34
    for cls, offset, color in (("good", -width / 2, "#4C78A8"), ("medium", width / 2, "#C44E52")):
        values = [float(response.loc[response["recipient_class"].eq(cls) & response["control"].eq(control), "delta_conformer_medium_logit"].mean()) for control in controls]
        bars = axis_b.bar(x + offset, values, width, label=cls, color=color)
        axis_b.bar_label(bars, fmt="%.2f", padding=2, fontsize=7)
    axis_b.axhline(0, color="black", lw=0.8)
    axis_b.set_xticks(x, controls)
    axis_b.set_ylabel("Conformer delta medium logit")
    axis_b.legend(fontsize=6)
    axis_b.spines[["top", "right"]].set_visible(False)
    axis_b.text(-0.08, 1.08, "b", transform=axis_b.transAxes, fontweight="bold", fontsize=9)

    axis_c = fig.add_subplot(grid[1, 2])
    metrics = accepted.groupby("control", as_index=False).agg(sqi_distance=("sqi_distance", "median"), mlp_delta=("delta_mlp_gm_margin", "mean"))
    x = np.arange(len(metrics))
    axis_c.bar(x - 0.16, metrics["sqi_distance"], 0.32, color="#BDBDBD", label="SQI dist")
    axis_c.bar(x + 0.16, metrics["mlp_delta"], 0.32, color="#66A61E", label="MLP delta")
    axis_c.axhline(0, color="black", lw=0.8)
    axis_c.set_xticks(x, metrics["control"], rotation=25, ha="right")
    axis_c.set_ylabel("Control metric")
    axis_c.legend(fontsize=6)
    axis_c.spines[["top", "right"]].set_visible(False)
    axis_c.text(-0.18, 1.08, "c", transform=axis_c.transAxes, fontweight="bold", fontsize=9)
    fig.tight_layout()
    fig.savefig(figures / "fig_M9_but_real_pair_segment_transplant.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _redraw_mechanism_figures(figures: Path, paths: SimpleNamespace, source_data: Path) -> None:
    from . import but_architecture_ablation as m7
    from . import but_corrected_local_counterfactual as m19
    from . import but_local_counterfactuals as m89
    from . import but_query_patching as m5
    from . import but_time_local_transplant as m6

    m5._figure(paths, pd.read_csv(FROZEN_OUT / "tables" / "but_query_patching_summary.csv"))
    m6._figure(
        paths,
        pd.read_csv(source_data / "fig_M6_time_local_transplant_summary.csv"),
        pd.read_csv(source_data / "fig_M6_time_local_path_ablation.csv"),
    )
    m7._figure(
        paths,
        pd.read_csv(source_data / "fig_M7_architecture_ablation_seed_metrics.csv"),
        pd.read_csv(source_data / "fig_M7_architecture_ablation_summary.csv"),
    )
    shutil.copy2(source_data / "fig_M8_wave_examples.csv", paths.source_data / "fig_M8_wave_examples.csv")
    m89._fig_m8(
        paths,
        pd.read_csv(source_data / "fig_M8_local_degradation_raw.csv"),
        pd.read_csv(source_data / "fig_M8_local_degradation_summary.csv"),
    )
    _redraw_m9(figures, source_data)
    raw = pd.read_csv(source_data / "fig_M19_corrected_local_noise_raw.csv")
    m19._figure(
        m19._summarize(raw),
        pd.read_csv(source_data / "fig_M19_corrected_local_noise_wave_examples.csv"),
        figures / m19.FIGURE_NAME,
    )


def _redraw_revision_figures(paths: SimpleNamespace) -> None:
    from . import revision_report as module

    module._smc_figure(paths)
    but = json.loads((FROZEN_OUT / "revision_v2" / "but" / "summary.json").read_text(encoding="utf-8"))
    module._but_window_figure(paths, but)
    module._audit_figure(paths, module._audit_results(paths))
    module._but_data_side_figure(paths, module._but_data_side_audit(paths))


def _redraw_subject111(figures: Path, source_data: Path) -> None:
    from . import audit_subject111 as module

    sampled = pd.read_csv(source_data / "fig_R4_subject111_window_audit_manifest.csv", dtype={"subject_id": str})
    source_info = json.loads((module.SPLIT.parent / "source_protocol.json").read_text(encoding="utf-8"))
    signals = np.load(source_info["signals"])["X"]
    original = module.FIGURES
    module.FIGURES = figures
    try:
        module.make_contact_sheets(sampled, signals)
    finally:
        module.FIGURES = original


def _redraw_training(figures: Path) -> None:
    from . import seta_sqi

    if not hasattr(seta_sqi, "revision_fixed_generated"):
        setattr(seta_sqi, "revision_fixed_generated", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("not available in redraw mode")))
    from . import final_training_curves as module

    original = module.FigurePaths.from_workspace(ROOT)
    paths = replace(original, figures=figures, source_data=figures / "source_data")
    but, but_inputs = module._load_but(original)
    summary, summary_inputs = module._but_validation_summary(original, but)
    module._render(
        paths,
        but,
        summary,
        but_inputs + summary_inputs,
        module.BUT_MODELS,
        module.BUT_ALL_MODELS,
        "val_balanced_accuracy",
        "Validation balanced accuracy",
        "Validation balanced accuracy",
        "fig_T1_but_training_dynamics",
        "BUT QDB",
        "maximum validation balanced accuracy; earliest epoch breaks ties",
    )
    seta, seta_inputs = module._load_seta(original)
    module._render_seta(paths, seta, seta_inputs)


def _redraw_baselines(figures: Path) -> None:
    from src.sqi_pipeline.models import lm_mlp_search, svm_tables

    base = ROOT / "outputs" / "transformer" / "supplemental" / "but_sqi_baseline"
    lm = base / "models" / "lm_mlp_mainline_strict"
    probs = np.load(lm / "probs" / "lm_mlp_test_probs_seed0.npz")
    y, score = probs["y01_test"], probs["p_test"]
    lm_mlp_search.plot_val_curve(pd.read_csv(lm / "models" / "search_J_results_seed0.csv"), figures / "val_metric_vs_J_seed0.png")
    lm_mlp_search.plot_roc(y, score, figures / "lm_mlp_roc_seed0.png")
    lm_mlp_search.plot_roc_with_maxacc(y, score, figures / "lm_mlp_roc_maxacc_seed0.png")
    lm_mlp_search.plot_confmat(y, score, float(probs["threshold_fixed"]), figures / "lm_mlp_confmat_seed0.png")
    svm_probs = np.load(base / "models" / "svm_mainline_strict" / "probs" / "bSQI_seed0.npz")
    svm_tables.plot_roc_with_maxacc(svm_probs["y01_test"], svm_probs["p_test"], figures / "bSQI_roc_maxacc_seed0.png")


def _white_composite(path: Path) -> Image.Image:
    image = Image.open(path).convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(white, image).convert("RGB")


def _thumbnail_distance(left: Path, right: Path) -> float:
    size = (320, 240)
    a = np.asarray(_white_composite(left).resize(size), dtype=np.float32)
    b = np.asarray(Image.open(right).convert("RGB").resize(size), dtype=np.float32)
    return float(np.mean(np.abs(a - b)) / 255.0)


def _validate_and_collect(stage: Path, destination: Path) -> None:
    expected = MAIN_NAMES + BASELINE_NAMES
    missing = [name for name in expected if not (stage / name).exists()]
    if missing:
        raise RuntimeError(f"transparent source redraw missed: {missing}")
    distances: dict[str, float] = {}
    for name in expected:
        path = stage / name
        with Image.open(path) as image:
            if image.mode != "RGBA" or image.getchannel("A").getextrema()[0] != 0:
                raise RuntimeError(f"native transparency missing: {name}")
        original = FROZEN_OUT / "figures" / name
        if original.exists():
            distances[name] = _thumbnail_distance(path, original)

    replacement = destination.with_name(f".{destination.name}.replacement")
    if replacement.exists():
        shutil.rmtree(replacement)
    replacement.mkdir(parents=True)
    for name in expected:
        shutil.copy2(stage / name, replacement / name)
    if {path.suffix.lower() for path in replacement.iterdir()} != {".png"} or len(list(replacement.iterdir())) != len(expected):
        raise RuntimeError("transparent output folder must contain exactly 30 PNG files")
    if destination.exists():
        shutil.rmtree(destination)
    replacement.replace(destination)
    print(json.dumps({"white_page_thumbnail_distance": distances}, indent=2))


def build(destination: Path) -> None:
    source_data = FROZEN_OUT / "figures" / "source_data"
    destination = destination.resolve()
    expected_parent = (FROZEN_OUT / "figures").resolve()
    if destination.parent != expected_parent:
        raise ValueError(f"destination must be directly under {expected_parent}")
    with tempfile.TemporaryDirectory(prefix="transparent_redraw_", dir=expected_parent) as temporary:
        figures = Path(temporary) / "figures"
        figures.mkdir(parents=True)
        paths = _legacy_paths(figures)
        with _transparent_savefig():
            _redraw_legacy_core(figures, paths)
            _redraw_final_seta(figures)
            _redraw_final_but(figures)
            _redraw_d5(figures, source_data)
            _redraw_good_gallery(figures, source_data)
            _redraw_mechanism_figures(figures, paths, source_data)
            _redraw_revision_figures(paths)
            _redraw_subject111(figures, source_data)
            _redraw_training(figures)
            _redraw_baselines(figures)
        _validate_and_collect(figures, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Redraw the Chapter 4 and SQI-baseline PNGs with native alpha")
    parser.add_argument("--out", type=Path, default=FROZEN_OUT / "figures" / "transparent_png")
    args = parser.parse_args()
    build(args.out)
    print(json.dumps({"status": "passed", "output": str(args.out.resolve()), "png_count": 30}, indent=2))


if __name__ == "__main__":
    main()
