from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO = Path("E:/GPTProject2/ecg")
WORK = Path("E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work_v3")
LIB = WORK / "library"
DATA = LIB / "data"
FIG = LIB / "figures"
ECG_DIR = FIG / "ecg_cases"
CURVE_DIR = FIG / "curves"
MATRIX_DIR = FIG / "matrices"
QA_DIR = WORK / "qa"


C = {
    "bg": "#F7F9FB",
    "ink": "#142033",
    "muted": "#627184",
    "line": "#D8E1EA",
    "teal": "#117D80",
    "blue": "#2D6CDF",
    "green": "#20805A",
    "amber": "#B87900",
    "red": "#C84B3A",
    "clean": "#172033",
    "noisy": "#C84B3A",
    "denoise": "#117D80",
}


def ensure_dirs() -> None:
    for p in [DATA, ECG_DIR, CURVE_DIR, MATRIX_DIR, QA_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    ]
    for item in candidates:
        try:
            return ImageFont.truetype(item, size)
        except OSError:
            continue
    return ImageFont.load_default()


def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def format_pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:.{digits}f}%"


def format_float(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{digits}f}"


def best(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    vals = [r for r in rows if isinstance(r.get(key), (int, float))]
    if not vals:
        return None
    return max(vals, key=lambda r: float(r[key]))


def avg(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
    return sum(vals) / len(vals) if vals else None


def summarize_probe(path: Path) -> dict[str, Any]:
    obj = read_json(path)
    runs = obj.get("runs", [])
    if obj.get("task") == "multiclass":
        ranked = sorted(
            runs,
            key=lambda r: float(r.get("report", {}).get("acc", -1)),
            reverse=True,
        )
        top = ranked[0] if ranked else {}
        rep = top.get("report", {})
        return {
            "dataset": obj.get("dataset"),
            "task": obj.get("task"),
            "n_runs": len(runs),
            "best_feature_set": top.get("feature_set"),
            "best_model": top.get("model"),
            "best_acc": rep.get("acc"),
            "best_balanced_acc": rep.get("balanced_acc"),
            "best_macro_f1": rep.get("macro_f1"),
            "best_recall_good_medium_bad": rep.get("recall_good_medium_bad"),
        }
    ranked = sorted(
        runs,
        key=lambda r: float(r.get("report", {}).get("test", {}).get("auroc", -1)),
        reverse=True,
    )
    top = ranked[0] if ranked else {}
    rep = top.get("report", {}).get("test", {})
    return {
        "dataset": obj.get("dataset"),
        "task": obj.get("task"),
        "n_runs": len(runs),
        "best_feature_set": top.get("feature_set"),
        "best_model": top.get("model"),
        "best_auroc": rep.get("auroc"),
        "best_auprc": rep.get("auprc"),
        "best_balanced_acc": rep.get("balanced_acc"),
        "best_f1": rep.get("f1"),
        "best_noisy_recall": rep.get("noisy_recall"),
        "best_specificity": rep.get("specificity"),
    }


def build_catalog() -> dict[str, Any]:
    control = read_json(REPO / "reports/controls/e311f_ptb_sqi_three_class/summary.json")
    main = read_json(REPO / "reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json")
    ablation = read_jsonl(REPO / "reports/experiment_archive/e311_lineage_2026_06_02/metrics/uformer_king_ablation_summary_snapshot.jsonl")
    reentry = read_jsonl(REPO / "reports/experiment_archive/e311_lineage_2026_06_02/metrics/transformer_reentry_summary_snapshot.jsonl")
    transunet = read_jsonl(REPO / "reports/experiment_archive/e311_lineage_2026_06_02/metrics/transunet1d_summary_snapshot.jsonl")
    but_probe = summarize_probe(REPO / "reports/external_benchmarks/e311_realdata_2026_06_02/butqdb/frozen_probe_suite/probe_summary.json")
    cinc_probe = summarize_probe(REPO / "reports/external_benchmarks/e311_realdata_2026_06_02/cinc2017/frozen_probe_suite/probe_summary.json")
    but_zero = read_json(REPO / "reports/external_benchmarks/e311_realdata_2026_06_02/butqdb/zero_shot_current_uformer/test_report.json")
    cinc_zero = read_json(REPO / "reports/external_benchmarks/e311_realdata_2026_06_02/cinc2017/zero_shot_current_uformer/test_report.json")

    by_id = {r.get("run_id"): r for r in ablation}
    reentry_best = best(reentry, "test_acc") or {}
    transunet_best = best(transunet, "test_acc") or {}
    uformer_best_acc = best(ablation, "test_acc") or {}
    uformer_best_denoise = best(ablation, "denoise_score") or {}

    catalog = {
        "dataset": {
            "ptbxl_total_records": 21799,
            "strict_clean_records": 16789,
            "manual_exclusions": 2,
            "final_clean_source_pool": 16787,
            "unique_clean_source_ecg_ids": 5107,
            "segment": {"lead": "Lead I", "sample_rate_hz": 125, "duration_s": 10, "samples": 1250},
            "split_counts": control["data_audit"]["split_counts"],
            "class_counts": control["data_audit"]["class_counts"],
            "noise_kinds": ["em", "ma", "mix"],
            "placements": ["noncritical", "qrs_overlap", "tst_overlap", "uniform"],
            "label_rule": {
                "name": "e311f_lite_e310_morph",
                "snr_bands_db": {"good": "11.5-13", "medium": "8.5-10", "bad": "6.5-8"},
                "smooth_morph_score": "0.45*qrs + 0.25*tst + 0.20*(1-beat_corr) + 0.10*max_beat",
            },
        },
        "baseline": {
            "feature_count": control["data_audit"]["feature_count"],
            "feature_columns": control["data_audit"]["feature_columns"],
            "svm": control["models"]["sqi_svm_rbf_three_class"],
            "mlp": control["models"]["sqi_mlp_three_class"],
        },
        "mainline": {
            "stage1": {
                "best_epoch": main["stage1"]["best_epoch"],
                "denoise_score": main["stage1"]["denoise_metrics"]["denoise_score"],
                "snr_gain": main["stage1"]["denoise_metrics"]["snr_improve_db_mean"],
                "mse_ratio": main["stage1"]["denoise_metrics"]["mse_ratio_pred_over_noisy"],
            },
            "stage2": {
                "best_epoch": main["stage2"]["best_epoch"],
                "acc": main["stage2"]["test_report"]["acc"],
                "recall_good_medium_bad": main["stage2"]["test_report"]["recall_good_medium_bad"],
                "confusion_3x3": main["stage2"]["test_report"]["confusion_3x3"],
                "denoise_score": main["stage2"]["denoise_metrics"]["denoise_score"],
                "snr_gain": main["stage2"]["denoise_metrics"]["snr_improve_db_mean"],
                "mse_ratio": main["stage2"]["denoise_metrics"]["mse_ratio_pred_over_noisy"],
                "ssim_delta": main["stage2"]["denoise_metrics"]["ssim_delta_mean"],
                "local_mae_reduction": main["stage2"]["denoise_metrics"]["local_mae_reduction"],
                "critical_mae_reduction": main["stage2"]["denoise_metrics"]["critical_mae_reduction"],
                "qrs_mae_reduction": main["stage2"]["denoise_metrics"]["qrs_mae_reduction"],
                "tst_mae_reduction": main["stage2"]["denoise_metrics"]["tst_mae_reduction"],
            },
        },
        "ablation": {
            "selected": {
                "detach_full_tokens": by_id.get("a_repr_detach_full_tokens"),
                "detach_bottleneck_only": by_id.get("a_repr_detach_bottleneck_only"),
                "detach_summary_only": by_id.get("a_repr_detach_summary_only"),
                "residual_summary_only": by_id.get("a_repr_detach_residual_summary_only"),
                "freeze_full_tokens": by_id.get("a_repr_freeze_full_tokens"),
                "ce_backprop_full_tokens": by_id.get("a_training_ce_backprop_full_tokens"),
                "no_skip": by_id.get("b_repr_detach_full_tokens_uformer_no_skip"),
                "no_transformer": by_id.get("b_repr_detach_full_tokens_uformer_no_transformer"),
                "patch_stem": by_id.get("b_repr_detach_full_tokens_uformer_patch_stem"),
                "morph_clean_gdm": by_id.get("c_repr_detach_full_tokens_morph_clean_gdm"),
                "morph_soft_identity": by_id.get("c_repr_detach_full_tokens_morph_soft_identity"),
            },
            "all_rows": ablation,
            "best_acc": uformer_best_acc,
            "best_denoise": uformer_best_denoise,
        },
        "lineage": {
            "transformer_reentry": {
                "rows": reentry,
                "best_acc": reentry_best,
                "avg_adapter_acc": avg([r for r in reentry if r.get("stage") == "round2_transformer_latent_adapter"], "test_acc"),
                "best_adapter_acc": best([r for r in reentry if r.get("stage") == "round2_transformer_latent_adapter"], "test_acc"),
            },
            "transunet_uformer": {
                "rows": transunet,
                "best_acc": transunet_best,
                "best_round2_acc": best([r for r in transunet if r.get("stage") == "round2_sqi_head"], "test_acc"),
                "best_round2_denoise": best([r for r in transunet if r.get("stage") == "round2_sqi_head"], "denoise_score"),
            },
        },
        "external": {
            "butqdb_probe": but_probe,
            "cinc2017_probe": cinc_probe,
            "butqdb_zero_shot": {
                "raw_test_acc": but_zero.get("raw_test", {}).get("acc"),
                "calibrated_test_acc": but_zero.get("calibrated_test", {}).get("acc"),
                "calibrated_balanced_acc": but_zero.get("calibrated_test", {}).get("balanced_acc"),
                "runtime_latency_ms_per_window": but_zero.get("runtime_hardware", {}).get("latency_ms_per_window"),
                "runtime_throughput_windows_per_sec": but_zero.get("runtime_hardware", {}).get("throughput_windows_per_sec"),
            },
            "cinc2017_zero_shot": {
                "raw_auroc": cinc_zero.get("raw_test_pbad_thr0p5", {}).get("auroc"),
                "raw_acc": cinc_zero.get("raw_test_pbad_thr0p5", {}).get("acc"),
                "raw_noisy_recall": cinc_zero.get("raw_test_pbad_thr0p5", {}).get("noisy_recall"),
                "calibrated_auroc": cinc_zero.get("calibrated_test", {}).get("auroc"),
                "calibrated_noisy_recall": cinc_zero.get("calibrated_test", {}).get("noisy_recall"),
                "runtime_latency_ms_per_window": cinc_zero.get("runtime_hardware", {}).get("latency_ms_per_window"),
                "runtime_throughput_windows_per_sec": cinc_zero.get("runtime_hardware", {}).get("throughput_windows_per_sec"),
            },
        },
    }
    save_json(DATA / "metrics_catalog.json", catalog)
    return catalog


def normalize_trace(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo, hi = np.percentile(x, [1, 99])
    span = max(float(hi - lo), 1e-6)
    return np.clip((x - lo) / span, -0.2, 1.2)


def draw_poly(draw: ImageDraw.ImageDraw, pts: list[tuple[float, float]], color: str, width: int) -> None:
    if len(pts) > 1:
        draw.line(pts, fill=color, width=width, joint="curve")


def plot_ecg_case(clean: np.ndarray, noisy: np.ndarray, denoise: np.ndarray, out: Path) -> None:
    w, h = 1100, 320
    margin_l, margin_r, margin_t, margin_b = 36, 24, 24, 32
    img = Image.new("RGB", (w, h), C["bg"])
    dr = ImageDraw.Draw(img)
    plot_w = w - margin_l - margin_r
    plot_h = h - margin_t - margin_b
    # light ECG-style grid without numeric text; labels stay editable in PPT.
    for i in range(11):
        x = margin_l + i * plot_w / 10
        dr.line([(x, margin_t), (x, margin_t + plot_h)], fill="#EAF0F5", width=1)
    for i in range(6):
        y = margin_t + i * plot_h / 5
        dr.line([(margin_l, y), (margin_l + plot_w, y)], fill="#EAF0F5", width=1)
    dr.rectangle([margin_l, margin_t, margin_l + plot_w, margin_t + plot_h], outline=C["line"], width=2)
    stack = [
        (normalize_trace(clean), 0.20, C["clean"]),
        (normalize_trace(noisy), 0.50, C["noisy"]),
        (normalize_trace(denoise), 0.80, C["denoise"]),
    ]
    n = len(clean)
    for trace, band, color in stack:
        center = margin_t + plot_h * band
        amp = plot_h * 0.13
        pts = []
        for i, val in enumerate(trace):
            x = margin_l + i * plot_w / (n - 1)
            y = center - (float(val) - 0.5) * amp * 2.0
            pts.append((x, y))
        draw_poly(dr, pts, color, 4)
    img.save(out)


def choose_cases(npz: Any) -> list[dict[str, Any]]:
    y = npz["y"]
    yp = npz["y_pred"]
    placements = npz["placement"].astype(str)
    noise_kinds = npz["noise_kind"].astype(str)
    snr = npz["snr_db"]
    wanted = [
        (0, "noncritical", "good_noncritical"),
        (0, "uniform", "good_uniform"),
        (1, "tst_overlap", "medium_tst"),
        (1, "qrs_overlap", "medium_qrs"),
        (1, "uniform", "medium_uniform"),
        (2, "qrs_overlap", "bad_qrs"),
        (2, "tst_overlap", "bad_tst"),
        (2, "qrs_overlap", "bad_qrs_alt"),
        (2, "tst_overlap", "bad_tst_alt"),
    ]
    chosen: list[int] = []
    cases: list[dict[str, Any]] = []
    class_name = ["good", "medium", "bad"]
    for cls, placement, tag in wanted:
        mask = (y == cls) & (yp == cls) & (placements == placement)
        idxs = [int(i) for i in np.where(mask)[0].tolist() if int(i) not in chosen]
        if not idxs:
            mask = (y == cls) & (yp == cls)
            idxs = [int(i) for i in np.where(mask)[0].tolist() if int(i) not in chosen]
        if not idxs:
            continue
        # Prefer visually varied cases by walking away from the first repeated triplet.
        pick = idxs[min(len(idxs) - 1, len(cases) * 3)]
        chosen.append(pick)
        cases.append(
            {
                "tag": tag,
                "array_index": pick,
                "source_idx": int(npz["idx"][pick]),
                "ecg_id": int(npz["ecg_id"][pick]),
                "class": class_name[int(y[pick])],
                "pred": class_name[int(yp[pick])],
                "noise_kind": str(noise_kinds[pick]),
                "placement": str(placements[pick]),
                "snr_db": float(snr[pick]),
            }
        )
    return cases


def build_ecg_cases() -> list[dict[str, Any]]:
    npz_path = REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/test_denoise_outputs.npz"
    npz = np.load(npz_path, allow_pickle=True)
    cases = choose_cases(npz)
    for n, case in enumerate(cases, start=1):
        out = ECG_DIR / f"case_{n:02d}_{case['tag']}.png"
        i = int(case["array_index"])
        plot_ecg_case(npz["clean"][i], npz["noisy"][i], npz["denoise_pred"][i], out)
        case["figure"] = str(out)
        case["source_npz"] = str(npz_path)
    save_json(DATA / "ecg_case_manifest.json", cases)
    return cases


def scale(vals: list[float], y0: float, y1: float) -> list[float]:
    lo, hi = min(vals), max(vals)
    if abs(hi - lo) < 1e-9:
        return [(y0 + y1) / 2 for _ in vals]
    return [y1 - (v - lo) / (hi - lo) * (y1 - y0) for v in vals]


def draw_line_chart(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    series: list[tuple[str, list[float], str]],
    title: str,
    y_label: str,
    y_min: float | None = None,
    y_max: float | None = None,
) -> None:
    x, y, w, h = box
    draw.text((x, y), title, fill=C["ink"], font=font(28, True))
    plot = (x + 62, y + 54, w - 82, h - 88)
    px, py, pw, ph = plot
    draw.rectangle([px, py, px + pw, py + ph], outline=C["line"], width=2)
    all_vals = [v for _, vals, _ in series for v in vals]
    lo = y_min if y_min is not None else min(all_vals)
    hi = y_max if y_max is not None else max(all_vals)
    if hi <= lo:
        hi = lo + 1.0
    for k in range(5):
        gy = py + k * ph / 4
        draw.line([(px, gy), (px + pw, gy)], fill="#EAF0F5", width=1)
        val = hi - k * (hi - lo) / 4
        draw.text((x + 4, gy - 12), f"{val:.2f}", fill=C["muted"], font=font(18))
    # Keep axis annotation out of the plot area; slide text will carry the claim.
    if y_label:
        draw.text((x + 4, y + h - 24), y_label, fill=C["muted"], font=font(18))
    for label, vals, color in series:
        pts = []
        n = len(vals)
        for i, val in enumerate(vals):
            xx = px + i * pw / max(1, n - 1)
            yy = py + ph - (float(val) - lo) / (hi - lo) * ph
            pts.append((xx, yy))
        draw_poly(draw, pts, color, 5)
    lx = px + pw - 310
    ly = y + 10
    for label, _, color in series:
        draw.line([(lx, ly + 12), (lx + 38, ly + 12)], fill=color, width=5)
        draw.text((lx + 48, ly), label, fill=C["ink"], font=font(20))
        ly += 28


def build_training_curves() -> str:
    stage1 = read_json(REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/stage1_denoiser_pretrain/train_log.json")
    stage2 = read_json(REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/train_log.json")
    img = Image.new("RGB", (1800, 650), C["bg"])
    dr = ImageDraw.Draw(img)
    draw_line_chart(
        dr,
        (48, 44, 830, 560),
        [
            ("Stage 1 D-score", [float(r["val_denoise_score"]) for r in stage1], C["teal"]),
            ("Stage 2 D-score", [float(r["val_denoise_score"]) for r in stage2], C["blue"]),
        ],
        "Validation Denoise Score",
        "higher is better",
        y_min=2.6,
        y_max=4.35,
    )
    draw_line_chart(
        dr,
        (930, 44, 780, 560),
        [
            ("Stage 2 accuracy", [float(r["val_acc"]) for r in stage2], C["green"]),
        ],
        "Stage 2 Validation Accuracy",
        "accuracy",
        y_min=0.94,
        y_max=1.0,
    )
    out = CURVE_DIR / "stage1_stage2_training_curves.png"
    img.save(out)
    return str(out)


def build_confusion_matrix(catalog: dict[str, Any]) -> str:
    mat = catalog["mainline"]["stage2"]["confusion_3x3"]
    labels = ["good", "medium", "bad"]
    img = Image.new("RGB", (760, 560), C["bg"])
    dr = ImageDraw.Draw(img)
    dr.text((36, 26), "Test confusion matrix", fill=C["ink"], font=font(34, True))
    left, top, cell = 150, 130, 120
    dr.text((38, top + 120), "Actual", fill=C["muted"], font=font(24, True))
    dr.text((left + 118, 72), "Predicted", fill=C["muted"], font=font(24, True))
    maxv = max(max(row) for row in mat)
    for j, lab in enumerate(labels):
        dr.text((left + j * cell + 16, top - 28), lab, fill=C["ink"], font=font(22, True))
    for i, lab in enumerate(labels):
        dr.text((left - 104, top + i * cell + 40), lab, fill=C["ink"], font=font(22, True))
        for j, val in enumerate(mat[i]):
            alpha = val / maxv
            base = np.array([17, 125, 128])
            bg = np.array([245, 247, 250])
            rgb = tuple(int(x) for x in (bg * (1 - alpha) + base * alpha))
            fill = "#%02x%02x%02x" % rgb
            x0, y0 = left + j * cell, top + i * cell
            dr.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=fill, outline=C["line"], width=2)
            txt_color = "#FFFFFF" if alpha > 0.55 else C["ink"]
            t = str(val)
            bbox = dr.textbbox((0, 0), t, font=font(30, True))
            dr.text((x0 + cell / 2 - (bbox[2] - bbox[0]) / 2, y0 + 42), t, fill=txt_color, font=font(30, True))
    out = MATRIX_DIR / "mainline_confusion_matrix.png"
    img.save(out)
    return str(out)


def make_asset_contact_sheet(paths: list[Path]) -> None:
    thumbs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((360, 210))
        canvas = Image.new("RGB", (380, 250), "#FFFFFF")
        canvas.paste(im, ((380 - im.width) // 2, 10))
        dr = ImageDraw.Draw(canvas)
        name = p.name[:42]
        dr.text((16, 222), name, fill=C["ink"], font=font(16))
        thumbs.append(canvas)
    cols = 3
    rows = math.ceil(len(thumbs) / cols)
    sheet = Image.new("RGB", (cols * 380, rows * 250), C["bg"])
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * 380, (i // cols) * 250))
    sheet.save(QA_DIR / "asset_contact_sheet.png")


def write_sources() -> None:
    text = """slides:
  - title: Thesis and key metrics
    sources:
      - reports/controls/e311f_ptb_sqi_three_class/summary.json
      - reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json
  - title: Dataset construction
    sources:
      - reports/ptbxl_strict_clean_filter_audit.md
      - reports/controls/e311f_ptb_sqi_three_class/summary.json
  - title: Mainline and ablations
    sources:
      - reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json
      - reports/experiment_archive/e311_lineage_2026_06_02/metrics/uformer_king_ablation_summary_snapshot.jsonl
      - reports/experiment_archive/e311_lineage_2026_06_02/metrics/transformer_reentry_summary_snapshot.jsonl
      - reports/experiment_archive/e311_lineage_2026_06_02/metrics/transunet1d_summary_snapshot.jsonl
  - title: Denoise examples
    sources:
      - outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/test_denoise_outputs.npz
  - title: External benchmark
    sources:
      - reports/external_benchmarks/e311_realdata_2026_06_02/butqdb/frozen_probe_suite/probe_summary.json
      - reports/external_benchmarks/e311_realdata_2026_06_02/cinc2017/frozen_probe_suite/probe_summary.json
      - reports/external_benchmarks/e311_realdata_2026_06_02/butqdb/zero_shot_current_uformer/test_report.json
      - reports/external_benchmarks/e311_realdata_2026_06_02/cinc2017/zero_shot_current_uformer/test_report.json
"""
    (LIB / "sources.yml").write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    catalog = build_catalog()
    cases = build_ecg_cases()
    curve = build_training_curves()
    matrix = build_confusion_matrix(catalog)
    assets = [Path(c["figure"]) for c in cases] + [Path(curve), Path(matrix)]
    make_asset_contact_sheet(assets)
    manifest = {
        "metrics_catalog": str(DATA / "metrics_catalog.json"),
        "ecg_case_manifest": str(DATA / "ecg_case_manifest.json"),
        "training_curves": curve,
        "confusion_matrix": matrix,
        "asset_contact_sheet": str(QA_DIR / "asset_contact_sheet.png"),
        "ecg_cases": cases,
    }
    save_json(LIB / "library_manifest.json", manifest)
    write_sources()
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
