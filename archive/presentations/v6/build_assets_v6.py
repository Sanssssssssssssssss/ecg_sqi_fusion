from __future__ import annotations

import json
import math
import csv
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO = Path("E:/GPTProject2/ecg")
WORK = Path("E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work_v6")
LIB = WORK / "library"
DATA = LIB / "data"
DIAGRAMS = LIB / "figures" / "diagrams"
GALLERIES = LIB / "figures" / "ecg_galleries"
CHARTS = LIB / "figures" / "charts"
CROPS = LIB / "figures" / "slide_crops"
QA = WORK / "qa"

W, H = 2400, 1350

C = {
    "bg": "#F7F9FB",
    "paper": "#FFFFFF",
    "ink": "#142033",
    "muted": "#5F6F83",
    "line": "#D9E3EC",
    "teal": "#117D80",
    "teal2": "#E7F3F2",
    "blue": "#2D6CDF",
    "blue2": "#EAF1FF",
    "green": "#20805A",
    "green2": "#E9F5EF",
    "amber": "#B87900",
    "amber2": "#FFF4D9",
    "red": "#C84B3A",
    "red2": "#FCEAE7",
    "dark": "#142033",
    "clean": "#142033",
    "noisy": "#C84B3A",
    "denoise": "#117D80",
    "stage1": "#2D6CDF",
    "stage2": "#117D80",
}


def ensure_dirs() -> None:
    for p in [DATA, DIAGRAMS, GALLERIES, CHARTS, CROPS, QA]:
        p.mkdir(parents=True, exist_ok=True)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    ]
    for item in candidates:
        try:
            return ImageFont.truetype(item, size)
        except OSError:
            pass
    return ImageFont.load_default()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        words = para.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            trial = current + " " + word
            if text_size(draw, trial, fnt)[0] <= max_w:
                current = trial
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines


def draw_text_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    text: str,
    size: int = 36,
    color: str = C["ink"],
    bold: bool = False,
    align: str = "left",
    valign: str = "top",
    line_spacing: int = 8,
) -> None:
    x0, y0, x1, y1 = xy
    fnt = font(size, bold)
    lines = wrap_text(draw, text, fnt, x1 - x0)
    heights = [text_size(draw, line or " ", fnt)[1] for line in lines]
    total_h = sum(heights) + line_spacing * max(0, len(lines) - 1)
    if valign == "middle":
        y = y0 + max(0, (y1 - y0 - total_h) // 2)
    elif valign == "bottom":
        y = y1 - total_h
    else:
        y = y0
    for line, h in zip(lines, heights):
        w = text_size(draw, line, fnt)[0]
        if align == "center":
            x = x0 + (x1 - x0 - w) // 2
        elif align == "right":
            x = x1 - w
        else:
            x = x0
        draw.text((x, y), line, fill=color, font=fnt)
        y += h + line_spacing


def rounded(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str, outline: str = C["line"], radius: int = 24, width: int = 3) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: str = C["teal"], width: int = 6) -> None:
    draw.line([start, end], fill=color, width=width)
    sx, sy = start
    ex, ey = end
    ang = math.atan2(ey - sy, ex - sx)
    size = 20
    pts = [
        (ex, ey),
        (ex - size * math.cos(ang - math.pi / 6), ey - size * math.sin(ang - math.pi / 6)),
        (ex - size * math.cos(ang + math.pi / 6), ey - size * math.sin(ang + math.pi / 6)),
    ]
    draw.polygon(pts, fill=color)


def card(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, title: str, body: str, color: str = C["teal"], fill: str = C["paper"]) -> None:
    rounded(draw, (x, y, x + w, y + h), fill, C["line"], radius=18, width=2)
    draw.rectangle((x, y, x + w, y + 10), fill=color)
    draw_text_box(draw, (x + 28, y + 28, x + w - 28, y + 78), title, 34, C["ink"], True)
    draw_text_box(draw, (x + 28, y + 92, x + w - 28, y + h - 24), body, 25, C["muted"])


def canvas(title: str, subtitle: str = "") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), C["bg"])
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 18), fill=C["teal"])
    draw_text_box(draw, (90, 70, W - 90, 130), title, 54, C["ink"], True)
    if subtitle:
        draw_text_box(draw, (92, 150, W - 92, 205), subtitle, 31, C["muted"])
    return img, draw


def f(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{digits}f}"


def pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:.{digits}f}%"


def best(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    vals = [r for r in rows if isinstance(r.get(key), (int, float))]
    return max(vals, key=lambda r: r[key]) if vals else None


def avg(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
    return sum(vals) / len(vals) if vals else None


def summarize_probe(path: Path) -> dict[str, Any]:
    obj = read_json(path)
    runs = obj.get("runs", [])
    if obj.get("task") == "multiclass":
        top = max(runs, key=lambda r: r.get("report", {}).get("acc", -1))
        rep = top["report"]
        return {
            "task": obj.get("task"),
            "best_feature_set": top.get("feature_set"),
            "best_model": top.get("model"),
            "best_acc": rep.get("acc"),
            "best_balanced_acc": rep.get("balanced_acc"),
            "best_macro_f1": rep.get("macro_f1"),
        }
    top = max(runs, key=lambda r: r.get("report", {}).get("test", {}).get("auroc", -1))
    rep = top["report"]["test"]
    return {
        "task": obj.get("task"),
        "best_feature_set": top.get("feature_set"),
        "best_model": top.get("model"),
        "best_auroc": rep.get("auroc"),
        "best_auprc": rep.get("auprc"),
        "best_balanced_acc": rep.get("balanced_acc"),
        "best_noisy_recall": rep.get("noisy_recall"),
        "best_specificity": rep.get("specificity"),
    }


def build_catalog() -> dict[str, Any]:
    control = read_json(REPO / "reports/controls/e311f_ptb_sqi_three_class/summary.json")
    main = read_json(REPO / "reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json")
    stage1_den = read_json(REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/stage1_denoiser_pretrain/denoise_eval/denoise_metrics.json")
    stage2_den = read_json(REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/denoise_metrics.json")
    ablation = read_jsonl(REPO / "reports/experiment_archive/e311_lineage_2026_06_02/metrics/uformer_king_ablation_summary_snapshot.jsonl")
    reentry = read_jsonl(REPO / "reports/experiment_archive/e311_lineage_2026_06_02/metrics/transformer_reentry_summary_snapshot.jsonl")
    trans = read_jsonl(REPO / "reports/experiment_archive/e311_lineage_2026_06_02/metrics/transunet1d_summary_snapshot.jsonl")
    but_zero = read_json(REPO / "reports/external_benchmarks/e311_realdata_2026_06_02/butqdb/zero_shot_current_uformer/test_report.json")
    cinc_zero = read_json(REPO / "reports/external_benchmarks/e311_realdata_2026_06_02/cinc2017/zero_shot_current_uformer/test_report.json")
    by_id = {r["run_id"]: r for r in ablation}
    catalog = {
        "dataset": {
            "ptbxl_total": 21799,
            "strict_clean": 16789,
            "manual_exclusions": 2,
            "final_clean": 16787,
            "unique_clean_ids": 5107,
            "split": control["data_audit"]["split_counts"],
            "class_counts": control["data_audit"]["class_counts"],
        },
        "baseline": {
            "svm": control["models"]["sqi_svm_rbf_three_class"],
            "mlp": control["models"]["sqi_mlp_three_class"],
            "features": control["data_audit"]["feature_columns"],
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
                "recall": main["stage2"]["test_report"]["recall_good_medium_bad"],
                "confusion": main["stage2"]["test_report"]["confusion_3x3"],
                "denoise_score": main["stage2"]["denoise_metrics"]["denoise_score"],
                "snr_gain": main["stage2"]["denoise_metrics"]["snr_improve_db_mean"],
                "mse_ratio": main["stage2"]["denoise_metrics"]["mse_ratio_pred_over_noisy"],
                "local_mae_reduction": main["stage2"]["denoise_metrics"]["local_mae_reduction"],
                "critical_mae_reduction": main["stage2"]["denoise_metrics"]["critical_mae_reduction"],
                "qrs_mae_reduction": main["stage2"]["denoise_metrics"]["qrs_mae_reduction"],
                "tst_mae_reduction": main["stage2"]["denoise_metrics"]["tst_mae_reduction"],
            },
        },
        "denoise_audit": {
            "stage1": stage1_den,
            "stage2": stage2_den,
        },
        "ablation": {
            "detach_full": by_id["a_repr_detach_full_tokens"],
            "residual_summary": by_id["a_repr_detach_residual_summary_only"],
            "ce_backprop": by_id["a_training_ce_backprop_full_tokens"],
            "no_skip": by_id["b_repr_detach_full_tokens_uformer_no_skip"],
            "no_transformer": by_id["b_repr_detach_full_tokens_uformer_no_transformer"],
            "patch_stem": by_id["b_repr_detach_full_tokens_uformer_patch_stem"],
            "all": ablation,
        },
        "lineage": {
            "reentry_best": best(reentry, "test_acc"),
            "reentry_adapter_avg": avg([r for r in reentry if r.get("stage") == "round2_transformer_latent_adapter"], "test_acc"),
            "trans_best": best(trans, "test_acc"),
            "trans_best_d": best(trans, "denoise_score"),
        },
        "external": {
            "but_probe": summarize_probe(REPO / "reports/external_benchmarks/e311_realdata_2026_06_02/butqdb/frozen_probe_suite/probe_summary.json"),
            "cinc_probe": summarize_probe(REPO / "reports/external_benchmarks/e311_realdata_2026_06_02/cinc2017/frozen_probe_suite/probe_summary.json"),
            "but_zero_acc": but_zero.get("calibrated_test", {}).get("acc"),
            "cinc_zero_auroc": cinc_zero.get("raw_test_pbad_thr0p5", {}).get("auroc"),
            "latency_ms": cinc_zero.get("runtime_hardware", {}).get("latency_ms_per_window"),
        },
    }
    save_json(DATA / "metrics_catalog.json", catalog)
    return catalog


def diagram_dataset_pipeline(c: dict[str, Any]) -> str:
    img, d = canvas("PTB SQI Dataset Construction", "A diagnostic PTB-XL source is converted into a controlled quality-label benchmark.")
    nodes = [
        ("PTB-XL metadata", "21,799 records"),
        ("Strict clean filter", "reject any baseline, static, burst, or electrode issue"),
        ("Manual visual pass", "2 unacceptable ECGs removed"),
        ("Lead I segments", "10 s at 125 Hz, 1250 samples"),
        ("E3.11f triplets", "good / medium / bad counterfactual labels"),
    ]
    x0, y0, ww, hh, gap = 95, 315, 370, 210, 70
    colors = [C["blue"], C["teal"], C["amber"], C["green"], C["red"]]
    for i, (title, body) in enumerate(nodes):
        x = x0 + i * (ww + gap)
        card(d, x, y0, ww, hh, title, body, colors[i])
        if i < len(nodes) - 1:
            arrow(d, (x + ww + 8, y0 + hh // 2), (x + ww + gap - 10, y0 + hh // 2), C["line"], 7)
    split = c["dataset"]["split"]
    d.line((220, 760, 2180, 760), fill=C["line"], width=4)
    draw_text_box(d, (120, 815, 510, 890), "Final split is by ecg_id", 42, C["ink"], True)
    total = split["train"] + split["val"] + split["test"]
    bar_x, bar_y, bar_w = 570, 820, 1420
    chunks = [("train", split["train"], C["teal"]), ("val", split["val"], C["blue"]), ("test", split["test"], C["amber"])]
    cx = bar_x
    for name, value, color in chunks:
        w = int(bar_w * value / total)
        d.rounded_rectangle((cx, bar_y, cx + w, bar_y + 86), radius=14, fill=color)
        draw_text_box(d, (cx + 20, bar_y + 18, cx + w - 12, bar_y + 65), f"{name} {value}", 30, "#FFFFFF", True)
        cx += w
    draw_text_box(d, (570, 940, 2020, 1015), "No ECG source can leak across train, validation, and test.", 34, C["muted"])
    out = DIAGRAMS / "dataset_pipeline.png"
    img.save(out)
    return str(out)


def diagram_triplet() -> str:
    img, d = canvas("Counterfactual Triplet Generation", "Each clean segment becomes a controlled good / medium / bad quality family.")
    card(d, 110, 480, 390, 210, "Clean Lead I segment", "10 s, 1250 samples\nsource ECG remains known", C["teal"])
    card(d, 760, 450, 430, 270, "Controlled corruption", "noise kind: em / ma / mix\nplacement: noncritical, QRS, T-ST, uniform\nmeasured SNR and masks", C["blue"])
    arrow(d, (500, 585), (760, 585), C["line"], 8)
    classes = [
        ("good", "11.5-13 dB\nlow morphology damage", C["green"], 1410, 260),
        ("medium", "8.5-10 dB\nmoderate damage", C["amber"], 1410, 530),
        ("bad", "6.5-8 dB\nQRS or beat damage", C["red"], 1410, 800),
    ]
    for name, body, color, x, y in classes:
        arrow(d, (1190, 585), (x - 30, y + 105), color, 6)
        card(d, x, y, 370, 210, name, body, color, C["paper"])
    card(d, 1950, 470, 300, 250, "Outputs", "X_clean\nX_noisy\nlocal / critical mask\nQRS / T-ST mask\nlabel CSV", C["dark"])
    for _, _, color, x, y in classes:
        arrow(d, (x + 370, y + 105), (1950, 595), color, 5)
    out = DIAGRAMS / "triplet_generation.png"
    img.save(out)
    return str(out)


def diagram_label_rules() -> str:
    img, d = canvas("Label Rules: SNR + Morphology", "The label contract uses SNR bands but guards against pure SNR shortcuts.")
    rows = [
        ("good", "11.5-13 dB", "low qrs/tst error\nhigh beat_corr", "readable with mild corruption", C["green"], C["green2"]),
        ("medium", "8.5-10 dB", "moderate smooth_morph_score\nQRS not severely broken", "degraded but recoverable", C["amber"], C["amber2"]),
        ("bad", "6.5-8 dB", "high morphology damage\nor QRS / beat failure", "critical morphology unreliable", C["red"], C["red2"]),
    ]
    y = 300
    for name, snr, morph, interp, color, fill in rows:
        rounded(d, (120, y, 2240, y + 190), fill, color, radius=18, width=4)
        draw_text_box(d, (160, y + 45, 360, y + 125), name, 44, color, True)
        draw_text_box(d, (460, y + 42, 720, y + 125), snr, 38, C["ink"], True)
        draw_text_box(d, (850, y + 32, 1330, y + 145), morph, 32, C["ink"])
        draw_text_box(d, (1530, y + 52, 2180, y + 126), interp, 34, C["muted"])
        y += 245
    d.line((120, 1045, 2240, 1045), fill=C["line"], width=4)
    draw_text_box(d, (230, 1100, 2170, 1170), "smooth_morph_score = 0.45*qrs + 0.25*tst + 0.20*(1-beat_corr) + 0.10*max_beat", 36, C["teal"], True, "center")
    out = DIAGRAMS / "label_rules_ladder.png"
    img.save(out)
    return str(out)


def diagram_task_definition() -> str:
    img, d = canvas("Task Definition", "Noisy ECG is the only model input; clean signals and masks stay in synthesis and audit.")
    card(d, 130, 480, 390, 210, "Input", "Noisy Lead I ECG\n10 s, 1250 samples", C["red"], C["paper"])
    card(d, 790, 410, 500, 340, "Denoise-first Uformer", "learns corruption location\nrecovers waveform structure\nexports mature tokens", C["teal"], C["paper"])
    card(d, 1630, 350, 370, 210, "Output 1", "Denoised ECG", C["blue"], C["paper"])
    card(d, 1630, 670, 370, 210, "Output 2", "SQI class\ngood / medium / bad", C["amber"], C["paper"])
    arrow(d, (520, 585), (790, 585), C["line"], 8)
    arrow(d, (1290, 540), (1630, 455), C["blue"], 7)
    arrow(d, (1290, 620), (1630, 775), C["amber"], 7)
    draw_text_box(d, (210, 1020, 2190, 1100), "Forbidden as classifier input: clean ECG, masks, morphology scores, label metadata.", 40, C["red"], True, "center")
    out = DIAGRAMS / "task_definition.png"
    img.save(out)
    return str(out)


def diagram_uformer() -> str:
    img, d = canvas("Uformer Architecture", "A clean signal-flow view: local morphology, long-context tokens, U-shaped reconstruction, and a detached SQI readout.")

    def pill(x: int, y: int, w: int, h: int, text: str, color: str, fill: str = "#FFFFFF", size: int = 26, bold: bool = True) -> None:
        rounded(d, (x, y, x + w, y + h), fill, color, radius=h // 2, width=3)
        draw_text_box(d, (x + 18, y + 8, x + w - 18, y + h - 8), text, size, color, bold, "center", "middle")

    def draw_wave(x: int, y: int, w: int, h: int, color: str, noise: bool = False) -> None:
        pts = []
        for i in range(w):
            t = i / max(1, w - 1) * 10.0
            base = 0.08 * math.sin(2 * math.pi * 1.1 * t)
            beat = 0.0
            for k in range(1, 10):
                c0 = k + 0.18 * math.sin(k)
                beat += 1.1 * math.exp(-((t - c0) / 0.025) ** 2)
                beat -= 0.35 * math.exp(-((t - c0 - 0.035) / 0.018) ** 2)
                beat += 0.35 * math.exp(-((t - c0 - 0.22) / 0.08) ** 2)
            extra = 0.18 * math.sin(2 * math.pi * 7.5 * t) + 0.09 * math.sin(2 * math.pi * 13.0 * t) if noise else 0.0
            v = base + beat + extra
            yy = y + h * 0.58 - v * h * 0.23
            pts.append((x + i, yy))
        d.line(pts, fill=color, width=5, joint="curve")
        d.line((x, y + h * 0.58, x + w, y + h * 0.58), fill="#DCE6EE", width=2)

    def token_column(x: int, y: int, heights: list[int], color: str) -> None:
        for i, ht in enumerate(heights):
            xx = x + i * 34
            rounded(d, (xx, y + (150 - ht) // 2, xx + 18, y + (150 + ht) // 2), color + "22" if False else "#FFFFFF", color, radius=9, width=4)

    def token_grid(x: int, y: int, cols: int, rows: int, color: str, step: int = 38) -> None:
        for r in range(rows):
            for c0 in range(cols):
                xx, yy = x + c0 * step, y + r * step
                d.ellipse((xx, yy, xx + 16, yy + 16), fill=color, outline=color)

    # Main signal path.
    path_y = 650
    d.line((315, path_y, 1995, path_y), fill="#DCE6EE", width=9)
    arrow(d, (1995, path_y), (2125, path_y), C["line"], 8)

    # Input waveform.
    rounded(d, (95, 510, 360, 785), C["paper"], C["line"], radius=22, width=2)
    draw_wave(125, 570, 205, 130, C["noisy"], noise=True)
    draw_text_box(d, (105, 725, 350, 765), "Noisy Lead I ECG", 26, C["red"], True, "center")

    # Local stem icon.
    for i, (xx, ht) in enumerate([(465, 110), (505, 155), (545, 95), (585, 135)]):
        rounded(d, (xx, path_y - ht // 2, xx + 24, path_y + ht // 2), C["teal2"], C["teal"], radius=12, width=4)
    d.line((445, path_y + 120, 635, path_y + 120), fill=C["teal"], width=5)
    draw_text_box(d, (420, 780, 675, 855), "Conv1D local stem\nQRS / T-ST morphology", 28, C["ink"], True, "center")

    # Encoder token hierarchy.
    for level, (x, count, col) in enumerate([(780, 7, C["blue"]), (860, 5, C["blue"]), (925, 3, C["blue"])]):
        for i in range(count):
            yy = path_y - 105 + i * (210 // max(1, count - 1))
            d.ellipse((x, yy, x + 18, yy + 18), fill=col, outline=col)
        if level < 2:
            arrow(d, (x + 26, path_y), (x + 68, path_y), "#C9D8E5", 5)
    for arc_y in [565, 610, 695]:
        d.arc((760, arc_y - 90, 990, arc_y + 90), 205, 335, fill=C["blue"], width=3)
    draw_text_box(d, (725, 780, 1030, 855), "Hierarchical Transformer\nmulti-scale context tokens", 28, C["ink"], True, "center")

    # Bottleneck.
    token_grid(1135, 600, 4, 3, C["dark"], step=40)
    d.ellipse((1112, 575, 1308, 735), outline=C["dark"], width=4)
    draw_text_box(d, (1090, 780, 1330, 845), "Bottleneck tokens", 28, C["ink"], True, "center")

    # Decoder icon.
    for level, (x, count, col) in enumerate([(1450, 3, C["green"]), (1515, 5, C["green"]), (1595, 7, C["green"])]):
        for i in range(count):
            yy = path_y - 105 + i * (210 // max(1, count - 1))
            d.ellipse((x, yy, x + 18, yy + 18), fill=col, outline=col)
        if level < 2:
            arrow(d, (x + 28, path_y), (x + 58, path_y), "#C9D8E5", 5)
    draw_wave(1665, 585, 230, 105, C["green"], noise=False)
    draw_text_box(d, (1420, 780, 1910, 855), "U-shaped decoder\nwaveform reconstruction", 28, C["ink"], True, "center")

    # Output waveform.
    rounded(d, (2075, 510, 2325, 785), C["paper"], C["line"], radius=22, width=2)
    draw_wave(2105, 570, 190, 130, C["denoise"], noise=False)
    draw_text_box(d, (2088, 725, 2312, 765), "Denoised ECG", 26, C["teal"], True, "center")

    # Skip connections, drawn as clean arcs instead of more boxes.
    d.arc((410, 330, 1780, 830), 205, 340, fill=C["green"], width=7)
    d.arc((700, 390, 1655, 790), 205, 337, fill=C["green"], width=5)
    draw_text_box(d, (520, 382, 965, 445), "skip paths preserve local waveform detail", 27, C["green"], True, "center")

    # Detached SQI head.
    arrow(d, (1210, 575), (1210, 395), C["amber"], 7)
    pill(1000, 275, 420, 74, "Detached full-token SQI head", C["amber"], "#FFF7E6", 27, True)
    d.line((1210, 350, 1210, 390), fill=C["amber"], width=7)
    draw_text_box(d, (1460, 282, 2070, 350), "CE reads representation tokens; gradients do not rewrite the denoiser.", 28, C["muted"], False)

    # Residual denoising equation.
    d.line((500, 1015, 1900, 1015), fill="#DCE6EE", width=4)
    pill(440, 965, 365, 88, "noise_hat", C["blue"], "#EAF1FF", 31)
    d.line((805, 1009, 940, 1009), fill=C["blue"], width=6)
    draw_text_box(d, (940, 970, 1640, 1054), "denoise = noisy - 0.9 * noise_hat", 38, C["teal"], True, "center", "middle")
    d.line((1640, 1009, 1785, 1009), fill=C["teal"], width=6)
    pill(1785, 965, 360, 88, "SQI + denoise", C["teal"], "#E7F3F2", 31)
    draw_text_box(d, (330, 1105, 2145, 1185), "Design rationale: make the network localize and remove corruption first, then classify quality from the matured denoising representation.", 32, C["muted"], False, "center")
    out = DIAGRAMS / "uformer_architecture.png"
    img.save(out)
    return str(out)


def draw_axis(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    x_label: str,
    y_label: str,
    x_ticks: list[float] | None = None,
    y_ticks: list[float] | None = None,
    title: str | None = None,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    rounded(d, box, C["paper"], C["line"], radius=18, width=2)
    if title:
        draw_text_box(d, (x0 + 36, y0 + 22, x1 - 28, y0 + 62), title, 29, C["ink"], True)
    px0, py0, px1, py1 = x0 + 105, y0 + 94, x1 - 46, y1 - 92
    d.line((px0, py1, px1, py1), fill=C["ink"], width=3)
    d.line((px0, py0, px0, py1), fill=C["ink"], width=3)
    if x_ticks is None:
        x_ticks = [x_min, (x_min + x_max) / 2, x_max]
    if y_ticks is None:
        y_ticks = [y_min, (y_min + y_max) / 2, y_max]
    for t in y_ticks:
        yy = py1 - (t - y_min) / (y_max - y_min) * (py1 - py0)
        d.line((px0, yy, px1, yy), fill="#E8EEF4", width=2)
        d.line((px0 - 9, yy, px0, yy), fill=C["ink"], width=2)
        draw_text_box(d, (x0 + 16, int(yy - 18), px0 - 16, int(yy + 18)), f"{t:g}", 19, C["muted"], False, "right", "middle")
    for t in x_ticks:
        xx = px0 + (t - x_min) / (x_max - x_min) * (px1 - px0)
        d.line((xx, py1, xx, py1 + 9), fill=C["ink"], width=2)
        draw_text_box(d, (int(xx - 48), py1 + 18, int(xx + 48), py1 + 50), f"{t:g}", 19, C["muted"], False, "center")
    draw_text_box(d, (px0 + 120, y1 - 46, px1 - 120, y1 - 15), x_label, 22, C["muted"], False, "center")
    draw_text_box(d, (x0 + 22, y0 + 66, px0 - 20, y0 + 95), y_label, 19, C["muted"], False, "center")
    return px0, py0, px1, py1


def map_xy(plot: tuple[int, int, int, int], x: float, y: float, x_min: float, x_max: float, y_min: float, y_max: float) -> tuple[float, float]:
    px0, py0, px1, py1 = plot
    xx = px0 + (x - x_min) / (x_max - x_min) * (px1 - px0)
    yy = py1 - (y - y_min) / (y_max - y_min) * (py1 - py0)
    return xx, yy


def draw_academic_line_chart(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    series: list[tuple[str, list[float], str, list[float] | None]],
    y_min: float,
    y_max: float,
    x_label: str,
    y_label: str,
    title: str,
    x_ticks: list[float] | None = None,
    y_ticks: list[float] | None = None,
) -> None:
    x_values = series[0][3] if series[0][3] is not None else [float(i + 1) for i in range(len(series[0][1]))]
    x_min, x_max = min(x_values), max(x_values)
    plot = draw_axis(d, box, x_min, x_max, y_min, y_max, x_label, y_label, x_ticks, y_ticks, title)
    for label, vals, color, xs_override in series:
        xs = xs_override if xs_override is not None else [float(i + 1) for i in range(len(vals))]
        pts = []
        for x, v in zip(xs, vals):
            pts.append(map_xy(plot, float(x), float(v), x_min, x_max, y_min, y_max))
        d.line(pts, fill=color, width=6, joint="curve")
        for xx, yy in pts:
            d.ellipse((xx - 7, yy - 7, xx + 7, yy + 7), fill=C["paper"], outline=color, width=4)
    lx, ly = box[0] + 118, box[3] - 70
    for label, _, color, _ in series:
        d.line((lx, ly, lx + 52, ly), fill=color, width=6)
        d.ellipse((lx + 20, ly - 7, lx + 34, ly + 7), fill=C["paper"], outline=color, width=4)
        draw_text_box(d, (lx + 68, ly - 20, lx + 275, ly + 25), label, 21, C["muted"])
        lx += 260


def draw_academic_bar_chart(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    rows: list[tuple[str, float, str]],
    value_min: float,
    value_max: float,
    title: str,
    unit: str = "",
) -> None:
    x0, y0, x1, y1 = box
    rounded(d, box, C["paper"], C["line"], radius=18, width=2)
    draw_text_box(d, (x0 + 34, y0 + 22, x1 - 30, y0 + 62), title, 29, C["ink"], True)
    bar_x0, bar_x1 = x0 + 250, x1 - 120
    row_h = (y1 - y0 - 120) / max(1, len(rows))
    for i, (label, val, color) in enumerate(rows):
        yy = y0 + 92 + i * row_h
        draw_text_box(d, (x0 + 28, int(yy), x0 + 230, int(yy + row_h - 8)), label, 23, C["ink"], True, "right", "middle")
        rounded(d, (bar_x0, int(yy + 14), bar_x1, int(yy + row_h - 20)), "#E8EEF4", "#E8EEF4", radius=10, width=1)
        end = bar_x0 + int((bar_x1 - bar_x0) * (val - value_min) / (value_max - value_min))
        rounded(d, (bar_x0, int(yy + 14), max(bar_x0 + 2, end), int(yy + row_h - 20)), color, color, radius=10, width=1)
        draw_text_box(d, (bar_x1 + 18, int(yy + 5), x1 - 22, int(yy + row_h - 8)), f"{val:.2f}{unit}", 23, color, True, "left", "middle")


def diagram_training(c: dict[str, Any]) -> str:
    stage1_log = read_json(REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/stage1_denoiser_pretrain/train_log.json")
    stage2_log = read_json(REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/train_log.json")
    img, d = canvas("Two-Stage Training Flow", "Training is shown as an experimental protocol: objective, checkpoint transfer, and validation curves.")
    card(d, 100, 235, 500, 220, "Stage 1: denoiser pretrain", "denoise + morphology loss\nlambda_den = 1.0\nlambda_cls = 0.0\nbest epoch = 10", C["blue"], C["paper"])
    card(d, 810, 235, 500, 220, "Checkpoint transfer", "load best denoiser\nrepresentation is already\nwaveform-aware", C["teal"], C["paper"])
    card(d, 1520, 235, 500, 220, "Stage 2: detached head", "CE + small denoise term\nlambda_den = 0.5\nlambda_cls = 18.0\nbest epoch = 8", C["amber"], C["paper"])
    arrow(d, (600, 345), (810, 345), C["line"], 8)
    arrow(d, (1310, 345), (1520, 345), C["line"], 8)
    draw_text_box(d, (2050, 255, 2290, 435), "Key design test:\nclassification should not erase denoise behavior.", 27, C["red"], True, "center", "middle")

    e1 = [float(r["epoch"]) for r in stage1_log]
    e2 = [float(r["epoch"]) for r in stage2_log]
    draw_academic_line_chart(
        d,
        (80, 560, 785, 1190),
        [
            ("Stage 1", [r["val_denoise_score"] for r in stage1_log], C["blue"], e1),
            ("Stage 2", [r["val_denoise_score"] for r in stage2_log], C["teal"], e2),
        ],
        2.6,
        4.4,
        "epoch within stage",
        "score",
        "A. Validation denoise score",
        x_ticks=[1, 5, 10],
        y_ticks=[2.8, 3.6, 4.4],
    )
    draw_academic_line_chart(
        d,
        (835, 560, 1530, 1190),
        [
            ("Stage 1", [r["val_snr_gain"] for r in stage1_log], C["blue"], e1),
            ("Stage 2", [r["val_snr_gain"] for r in stage2_log], C["teal"], e2),
        ],
        7.0,
        12.8,
        "epoch within stage",
        "dB",
        "B. Validation SNR gain",
        x_ticks=[1, 5, 10],
        y_ticks=[8, 10, 12],
    )
    draw_academic_line_chart(
        d,
        (1580, 560, 2310, 1190),
        [
            ("Acc", [r["val_acc"] for r in stage2_log], C["green"], e2),
            ("Med recall", [r["val_recall_good_medium_bad"][1] for r in stage2_log], C["amber"], e2),
            ("Bad recall", [r["val_recall_good_medium_bad"][2] for r in stage2_log], C["red"], e2),
        ],
        0.90,
        1.00,
        "Stage 2 epoch",
        "fraction",
        "C. Classifier validation",
        x_ticks=[1, 4, 8],
        y_ticks=[0.90, 0.95, 1.00],
    )
    out = DIAGRAMS / "training_flow.png"
    img.save(out)
    return str(out)


def results_dashboard(c: dict[str, Any]) -> str:
    img, d = canvas("Main Results Figure", "Test accuracy and waveform recovery are reported together, with class and morphology-aware metrics.")
    st = c["mainline"]["stage2"]
    den = c["denoise_audit"]["stage2"]
    overall = den["overall"]
    metrics = [
        ("Test accuracy", f(st["acc"], 5), "balanced 3-class test set", C["teal"]),
        ("Denoise score", f(st["denoise_score"], 3), "higher is better", C["blue"]),
        ("SNR gain", f(st["snr_gain"], 2) + " dB", "mean test improvement", C["green"]),
        ("MSE ratio", f(st["mse_ratio"], 4), "pred error / noisy error", C["amber"]),
    ]
    for i, (name, value, note, color) in enumerate(metrics):
        x = 95 + i * 565
        rounded(d, (x, 230, x + 470, 385), C["paper"], C["line"], radius=16, width=2)
        d.rectangle((x, 230, x + 470, 240), fill=color)
        draw_text_box(d, (x + 26, 260, x + 430, 292), name, 25, C["muted"], True)
        draw_text_box(d, (x + 26, 303, x + 430, 355), value, 45, C["ink"], True)
        draw_text_box(d, (x + 260, 310, x + 445, 360), note, 20, C["muted"], False, "right")

    # Panel A: confusion matrix with counts and row recall.
    mat = st["confusion"]
    labels = ["good", "medium", "bad"]
    x0, y0, cell = 160, 540, 145
    rounded(d, (85, 450, 760, 1175), C["paper"], C["line"], radius=18, width=2)
    draw_text_box(d, (120, 475, 720, 520), "A. Confusion matrix (counts + row recall)", 30, C["ink"], True)
    draw_text_box(d, (95, y0 + 170, 155, y0 + 210), "true", 21, C["muted"], False, "center")
    for j, lab in enumerate(labels):
        draw_text_box(d, (x0 + 160 + j * cell, y0 - 42, x0 + 160 + (j + 1) * cell, y0 - 10), lab, 23, C["ink"], True, "center")
    for i, lab in enumerate(labels):
        row_sum = max(1, sum(mat[i]))
        draw_text_box(d, (x0, y0 + i * cell + 45, x0 + 145, y0 + (i + 1) * cell), lab, 24, C["ink"], True, "right")
        for j, val in enumerate(mat[i]):
            frac = val / row_sum
            if i == j:
                fill = C["teal"]
                text_color = C["paper"]
            else:
                shade = int(245 - 55 * min(frac * 10, 1))
                fill = f"#{shade:02x}{shade+3:02x}{shade+6:02x}"
                text_color = C["ink"]
            rounded(d, (x0 + 160 + j * cell, y0 + i * cell, x0 + 160 + (j + 1) * cell - 9, y0 + (i + 1) * cell - 9), fill, C["line"], radius=9, width=2)
            draw_text_box(d, (x0 + 160 + j * cell, y0 + i * cell + 30, x0 + 160 + (j + 1) * cell - 9, y0 + i * cell + 78), str(val), 35, text_color, True, "center")
            draw_text_box(d, (x0 + 160 + j * cell, y0 + i * cell + 82, x0 + 160 + (j + 1) * cell - 9, y0 + i * cell + 118), pct(frac, 1), 20, text_color if i == j else C["muted"], False, "center")
    for i, (lab, val, color) in enumerate(zip(labels, st["recall"], [C["green"], C["amber"], C["red"]])):
        y = 1022 + i * 50
        draw_text_box(d, (145, y, 270, y + 30), f"{lab} recall", 18, C["muted"], True, "right")
        rounded(d, (285, y + 7, 620, y + 27), "#E8EEF4", "#E8EEF4", radius=6, width=1)
        rounded(d, (285, y + 7, 285 + int(335 * val), y + 27), color, color, radius=6, width=1)
        draw_text_box(d, (635, y - 2, 735, y + 32), pct(val, 1), 19, color, True)

    # Panel B: SNR by class, noisy vs denoised.
    rounded(d, (815, 450, 1515, 800), C["paper"], C["line"], radius=18, width=2)
    draw_text_box(d, (850, 475, 1470, 520), "B. SNR by quality class", 30, C["ink"], True)
    class_rows = []
    for lab, color in zip(labels, [C["green"], C["amber"], C["red"]]):
        row = den["by_class"][lab]
        class_rows.append((lab, row["snr_noisy_db_mean"], row["snr_pred_db_mean"], color))
    base_x, base_y = 925, 575
    for i, (lab, noisy_snr, pred_snr, color) in enumerate(class_rows):
        y = base_y + i * 65
        draw_text_box(d, (840, y - 5, 925, y + 35), lab, 21, C["ink"], True, "right")
        for k, (v, ccol, name) in enumerate([(noisy_snr, C["red"], "noisy"), (pred_snr, C["teal"], "denoised")]):
            x = base_x + k * 250
            end = x + int((v + 2) / 24 * 200)
            rounded(d, (x, y, x + 210, y + 28), "#E8EEF4", "#E8EEF4", radius=7, width=1)
            rounded(d, (x, y, max(x + 2, min(x + 210, end)), y + 28), ccol, ccol, radius=7, width=1)
            draw_text_box(d, (x + 220, y - 3, x + 300, y + 31), f"{v:.1f}", 18, ccol, True)
    draw_text_box(d, (975, 735, 1390, 765), "bars: noisy SNR vs denoised SNR (dB)", 19, C["muted"], False, "center")

    # Panel C: morphology-aware error reduction.
    reductions = [
        ("local", overall["local_mae_reduction"], C["teal"]),
        ("critical", overall["critical_mae_reduction"], C["blue"]),
        ("QRS", overall["qrs_mae_reduction"], C["green"]),
        ("T-ST", overall["tst_mae_reduction"], C["amber"]),
        ("HF energy", overall["hf_error_energy_reduction"], C["red"]),
    ]
    draw_academic_bar_chart(d, (815, 840, 1515, 1175), reductions, 0.0, 1.0, "C. Error reduction by region", "")

    # Panel D: QRS timing and amplitude error before/after denoising.
    rounded(d, (1565, 450, 2315, 1175), C["paper"], C["line"], radius=18, width=2)
    draw_text_box(d, (1600, 475, 2260, 520), "D. Morphology preservation", 30, C["ink"], True)
    q_noisy = overall["qrs_noisy"]
    q_pred = overall["qrs_pred"]
    pairs = [
        ("QRS timing error", q_noisy["qrs_timing_abs_ms_mean"], q_pred["qrs_timing_abs_ms_mean"], "ms"),
        ("QRS amp rel. error", q_noisy["qrs_amp_rel_abs_err_mean"], q_pred["qrs_amp_rel_abs_err_mean"], ""),
        ("SSIM", overall["ssim_noisy_mean"], overall["ssim_pred_mean"], ""),
        ("Patch corr.", overall["patch_corr_noisy_mean"], overall["patch_corr_pred_mean"], ""),
    ]
    for i, (name, noisy_v, pred_v, unit) in enumerate(pairs):
        y = 590 + i * 130
        draw_text_box(d, (1600, y - 12, 1840, y + 38), name, 22, C["ink"], True)
        maxv = max(noisy_v, pred_v, 1e-6) * 1.15
        for k, (v, lab, col) in enumerate([(noisy_v, "noisy", C["red"]), (pred_v, "denoised", C["teal"])]):
            yy = y + 42 + k * 35
            rounded(d, (1880, yy, 2200, yy + 22), "#E8EEF4", "#E8EEF4", radius=6, width=1)
            rounded(d, (1880, yy, 1880 + int(320 * v / maxv), yy + 22), col, col, radius=6, width=1)
            draw_text_box(d, (2210, yy - 5, 2310, yy + 25), f"{v:.3g}{unit}", 18, col, True)
            draw_text_box(d, (1845, yy - 5, 1880, yy + 25), lab[0], 16, C["muted"], True, "right")
    out = CHARTS / "results_dashboard.png"
    img.save(out)
    return str(out)


def ablation_story(c: dict[str, Any]) -> str:
    img, d = canvas("Mechanism Ablation Figure", "Ablations are interpreted as positions on the classifier-accuracy and denoise-quality plane.")
    variants = [
        ("Detached full tokens", c["ablation"]["detach_full"], "mainline", C["teal"], (-465, -95)),
        ("Residual summary only", c["ablation"]["residual_summary"], "shortcut check", C["red"], (25, 22)),
        ("CE backprop", c["ablation"]["ce_backprop"], "detach test", C["red"], (-300, 22)),
        ("No skip", c["ablation"]["no_skip"], "detail recovery", C["amber"], (-390, 0)),
        ("No Transformer", c["ablation"]["no_transformer"], "long context", C["blue"], (-250, 72)),
        ("Patch stem", c["ablation"]["patch_stem"], "stem design", C["amber"], (-380, -62)),
    ]
    plot = draw_axis(
        d,
        (130, 285, 1525, 1185),
        0.54,
        1.00,
        -3.5,
        4.6,
        "test accuracy",
        "denoise score",
        x_ticks=[0.55, 0.70, 0.85, 1.00],
        y_ticks=[-3, 0, 2, 4],
        title="A. Accuracy vs denoise quality across variants",
    )
    px0, py0, px1, py1 = plot
    # Decision regions.
    xx = map_xy(plot, 0.95, 0, 0.54, 1.00, -3.5, 4.6)[0]
    yy = map_xy(plot, 0.54, 3.5, 0.54, 1.00, -3.5, 4.6)[1]
    d.line((xx, py0, xx, py1), fill="#CBD6E2", width=3)
    d.line((px0, yy, px1, yy), fill="#CBD6E2", width=3)
    draw_text_box(d, (830, 1005, 1330, 1070), "CE backprop enters a classifier-only failure mode", 24, C["red"], True, "center")
    for name, row, note, color, (dx, dy) in variants:
        acc = float(row["test_acc"])
        ds = float(row["denoise_score"])
        xx, yy = map_xy(plot, acc, ds, 0.54, 1.00, -3.5, 4.6)
        d.ellipse((xx - 18, yy - 18, xx + 18, yy + 18), fill=color, outline=C["paper"], width=5)
        if name not in {"Detached full tokens", "Residual summary only", "CE backprop"}:
            continue
        d.line((xx + (14 if dx > 0 else -14), yy, xx + dx, yy + dy), fill=color, width=3)
        if name in {"Detached full tokens", "Residual summary only", "CE backprop"}:
            label = f"{name}\nAcc {acc:.4f}, D {ds:.3f}"
            label_w = 360 if name == "Detached full tokens" else 320
            size = 19
        else:
            short = {"No Transformer": "no Transformer", "Patch stem": "patch stem", "No skip": "no skip"}[name]
            label = f"{short}\nD {ds:.2f}"
            label_w = 230
            size = 18
        lx = int(xx + dx)
        ly = int(yy + dy - 28)
        draw_text_box(d, (lx, ly, lx + label_w, ly + 58), label, size, color, True)

    rounded(d, (1605, 285, 2310, 1185), C["paper"], C["line"], radius=18, width=2)
    draw_text_box(d, (1645, 315, 2275, 365), "B. Mechanism takeaways", 31, C["ink"], True)
    takeaways = [
        ("Detached full tokens", "keeps both objectives strong", C["teal"]),
        ("Residual summary only", "does not solve SQI; not a simple residual or SNR shortcut", C["red"]),
        ("CE backprop", "classification remains high, but denoising collapses", C["red"]),
        ("No skip", "waveform detail recovery drops", C["amber"]),
        ("No Transformer", "long-context margin is lost", C["blue"]),
        ("Patch stem", "patch tokenization is weaker for ECG morphology", C["amber"]),
    ]
    for i, (head, body, color) in enumerate(takeaways):
        y = 425 + i * 130
        d.line((1650, y + 16, 1698, y + 16), fill=color, width=6)
        draw_text_box(d, (1720, y - 5, 2280, y + 35), head, 24, C["ink"], True)
        draw_text_box(d, (1720, y + 38, 2280, y + 88), body, 20, C["muted"])
    out = CHARTS / "ablation_story.png"
    img.save(out)
    return str(out)


def lineage_chart(c: dict[str, Any]) -> str:
    img, d = canvas("Experiment Lineage", "The project moved from handcrafted SQI features to denoise-first Transformer representations.")
    steps = [
        ("SQI baseline", f(c["baseline"]["svm"]["acc"], 3) + " SVM\n" + f(c["baseline"]["mlp"]["acc"], 3) + " MLP", "useful but insufficient", C["amber"]),
        ("Transformer re-entry", f(c["lineage"]["reentry_best"]["test_acc"], 3) + " best", "classification improves; denoise lower", C["blue"]),
        ("Uformer mainline", f(c["mainline"]["stage2"]["acc"], 3) + " acc\nD " + f(c["mainline"]["stage2"]["denoise_score"], 3), "main mechanism result", C["teal"]),
        ("External sanity", f(c["external"]["but_probe"]["best_acc"], 3) + " BUT probe\nAUROC " + f(c["external"]["cinc_probe"]["best_auroc"], 3), "transfer signal, calibration limit", C["red"]),
    ]
    for i, (title, value, body, color) in enumerate(steps):
        x = 130 + i * 560
        card(d, x, 360, 430, 280, title, body, color)
        draw_text_box(d, (x + 30, 500, x + 395, 610), value, 43, color, True, "center")
        if i < len(steps) - 1:
            arrow(d, (x + 430, 500), (x + 545, 500), C["line"], 8)
    draw_text_box(d, (280, 850, 2120, 940), "Conclusion: the key contribution is controlled PTB SQI construction plus a detached denoise-first Uformer representation.", 42, C["ink"], True, "center")
    out = CHARTS / "lineage_chart.png"
    img.save(out)
    return str(out)


def baseline_chart(c: dict[str, Any]) -> str:
    img, d = canvas("Baseline vs Uformer", "Seven traditional SQI features lag far behind the denoise-first Transformer representation.")
    rows = [
        ("SQI SVM", c["baseline"]["svm"]["acc"], C["amber"]),
        ("SQI MLP", c["baseline"]["mlp"]["acc"], C["amber"]),
        ("Uformer", c["mainline"]["stage2"]["acc"], C["teal"]),
    ]
    x0, y0 = 470, 340
    for i, (name, val, color) in enumerate(rows):
        y = y0 + i * 210
        draw_text_box(d, (180, y + 20, 420, y + 90), name, 38, C["ink"], True, "right")
        rounded(d, (x0, y + 20, 1900, y + 95), "#E8EEF4", "#E8EEF4", radius=16, width=1)
        rounded(d, (x0, y + 20, x0 + int(1430 * val), y + 95), color, color, radius=16, width=1)
        draw_text_box(d, (1940, y + 20, 2180, y + 95), f(val, 4), 42, color, True)
    draw_text_box(d, (520, 1030, 2040, 1120), "The baseline is kept as context, not as the main contribution of this update.", 36, C["muted"], False, "center")
    out = CHARTS / "baseline_comparison.png"
    img.save(out)
    return str(out)


def external_check(c: dict[str, Any]) -> str:
    img, d = canvas("External Check and Limitation", "Frozen probes show representation transfer, while zero-shot thresholds remain a domain-shift limitation.")
    cards = [
        ("BUT QDB frozen probe", f(c["external"]["but_probe"]["best_acc"], 3) + " acc\n" + f(c["external"]["but_probe"]["best_balanced_acc"], 3) + " bal acc", "full-token probe on expert quality labels", C["teal"]),
        ("CinC2017 frozen probe", f(c["external"]["cinc_probe"]["best_auroc"], 3) + " AUROC\n" + f(c["external"]["cinc_probe"]["best_auprc"], 3) + " AUPRC", "ranking signal under severe imbalance", C["blue"]),
        ("Zero-shot calibration", f(c["external"]["but_zero_acc"], 3) + " BUT acc\n" + f(c["external"]["cinc_zero_auroc"], 3) + " CinC AUROC", "operating point does not transfer cleanly", C["red"]),
        ("Runtime", f(c["external"]["latency_ms"], 3) + " ms/window", "throughput is practical; validation is the bottleneck", C["green"]),
    ]
    for i, (title, value, body, color) in enumerate(cards):
        col, row = i % 2, i // 2
        x, y = 180 + col * 1120, 310 + row * 360
        card(d, x, y, 900, 250, title, body, color)
        draw_text_box(d, (x + 360, y + 60, x + 840, y + 160), value, 42, color, True, "center")
    draw_text_box(d, (240, 1120, 2160, 1190), "Use this as a sanity check and limitation slide, not as a clinical deployment claim.", 38, C["red"], True, "center")
    out = CHARTS / "external_check.png"
    img.save(out)
    return str(out)


def load_label_lookup() -> dict[int, dict[str, str]]:
    path = REPO / "outputs/experiment/e311_morph_denoise_gap5_7_grid/data/med6p25_badgap7_badcm0p75/datasets/synth_10s_125hz_labels_with_level.csv"
    lookup: dict[int, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as fobj:
        reader = csv.DictReader(fobj)
        for row in reader:
            lookup[int(row["idx"])] = row
    return lookup


def case_snr(clean: np.ndarray, other: np.ndarray) -> float:
    sig = float(np.mean(clean.astype(np.float64) ** 2))
    err = float(np.mean((other.astype(np.float64) - clean.astype(np.float64)) ** 2))
    return 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))


def case_metrics(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    mse_noisy = float(np.mean((noisy - clean) ** 2))
    mse_pred = float(np.mean((pred - clean) ** 2))
    return {
        "snr_noisy": case_snr(clean, noisy),
        "snr_pred": case_snr(clean, pred),
        "snr_gain": case_snr(clean, pred) - case_snr(clean, noisy),
        "mse_noisy": mse_noisy,
        "mse_pred": mse_pred,
        "mse_ratio": mse_pred / max(mse_noisy, 1e-12),
    }


def robust_norm(arrs: list[np.ndarray]) -> list[np.ndarray]:
    base = arrs[0].astype(np.float64)
    center = float(np.median(base))
    scale = float(np.percentile(base, 95) - np.percentile(base, 5))
    scale = max(scale, 1e-4)
    return [np.clip((a.astype(np.float64) - center) / scale, -2.5, 2.5) for a in arrs]


def draw_plot_frame(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    y_label: str,
    x_label: str = "time (s)",
    y_ticks: list[float] | None = None,
    y_min: float = -1.6,
    y_max: float = 1.6,
    title: str | None = None,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    rounded(d, box, C["paper"], C["line"], radius=10, width=2)
    if title:
        draw_text_box(d, (x0 + 18, y0 + 10, x1 - 12, y0 + 38), title, 19, C["ink"], True)
    px0, py0, px1, py1 = x0 + 60, y0 + 42, x1 - 18, y1 - 38
    d.line((px0, py1, px1, py1), fill=C["ink"], width=2)
    d.line((px0, py0, px0, py1), fill=C["ink"], width=2)
    for t in [0, 2, 4, 6, 8, 10]:
        xx = px0 + (t / 10) * (px1 - px0)
        d.line((xx, py0, xx, py1), fill="#EEF3F7", width=1)
        d.line((xx, py1, xx, py1 + 5), fill=C["ink"], width=1)
        if t in [0, 5, 10] or t in [2, 4, 6, 8]:
            draw_text_box(d, (int(xx - 22), py1 + 8, int(xx + 22), py1 + 28), str(t), 13, C["muted"], False, "center")
    if y_ticks is None:
        y_ticks = [y_min, 0, y_max]
    for t in y_ticks:
        yy = py1 - (t - y_min) / (y_max - y_min) * (py1 - py0)
        d.line((px0, yy, px1, yy), fill="#EEF3F7", width=1)
        d.line((px0 - 5, yy, px0, yy), fill=C["ink"], width=1)
        draw_text_box(d, (x0 + 6, int(yy - 10), px0 - 8, int(yy + 12)), f"{t:g}", 12, C["muted"], False, "right")
    draw_text_box(d, (px0 + 80, y1 - 24, px1 - 80, y1 - 5), x_label, 13, C["muted"], False, "center")
    draw_text_box(d, (x0 + 6, y0 + 45, px0 - 6, y0 + 68), y_label, 12, C["muted"], False, "center")
    return px0, py0, px1, py1


def plot_series(
    d: ImageDraw.ImageDraw,
    plot: tuple[int, int, int, int],
    values: np.ndarray,
    color: str,
    y_min: float,
    y_max: float,
    width: int = 4,
) -> None:
    px0, py0, px1, py1 = plot
    n = len(values)
    pts = []
    for j, v in enumerate(values):
        xx = px0 + j * (px1 - px0) / (n - 1)
        yy = py1 - (float(v) - y_min) / (y_max - y_min) * (py1 - py0)
        yy = min(py1, max(py0, yy))
        pts.append((xx, yy))
    d.line(pts, fill=color, width=width, joint="curve")


def draw_mini_metric(d: ImageDraw.ImageDraw, x: int, y: int, label: str, value: str, color: str = C["ink"]) -> None:
    draw_text_box(d, (x, y, x + 160, y + 20), label, 15, C["muted"], True)
    draw_text_box(d, (x, y + 21, x + 160, y + 50), value, 21, color, True)


def draw_ecg_case(
    d: ImageDraw.ImageDraw,
    y_top: int,
    idx: int,
    s2: Any,
    labels: dict[int, dict[str, str]],
    case_no: int,
    title_prefix: str = "",
) -> None:
    names = ["good", "medium", "bad"]
    clean = s2["clean"][idx]
    noisy = s2["noisy"][idx]
    pred = s2["denoise_pred"][idx]
    source_idx = int(s2["idx"][idx])
    row = labels.get(source_idx, {})
    cls = names[int(s2["y"][idx])]
    pred_cls = names[int(s2["y_pred"][idx])]
    kind = str(s2["noise_kind"][idx])
    placement = str(s2["placement"][idx]).replace("_", " ")
    metrics = case_metrics(clean, noisy, pred)
    header = f"{title_prefix}Case {case_no}: {cls.upper()} -> {pred_cls.upper()} | {kind} | {placement} | ecg_id {int(s2['ecg_id'][idx])}"
    draw_text_box(d, (95, y_top, 1640, y_top + 35), header, 26, C["ink"], True)
    norm_clean, norm_noisy, norm_pred = robust_norm([clean, noisy, pred])
    wave_box = (95, y_top + 48, 1265, y_top + 250)
    plot = draw_plot_frame(d, wave_box, "norm. amp.", y_min=-1.4, y_max=1.4, y_ticks=[-1, 0, 1], title="Lead I waveform overlay")
    plot_series(d, plot, norm_clean, C["clean"], -1.4, 1.4, 4)
    plot_series(d, plot, norm_noisy, C["noisy"], -1.4, 1.4, 3)
    plot_series(d, plot, norm_pred, C["denoise"], -1.4, 1.4, 4)
    lx = 800
    for lab, col in [("clean", C["clean"]), ("noisy", C["noisy"]), ("denoised", C["denoise"])]:
        d.line((lx, y_top + 64, lx + 42, y_top + 64), fill=col, width=5)
        draw_text_box(d, (lx + 50, y_top + 52, lx + 150, y_top + 76), lab, 15, C["muted"])
        lx += 155
    err_noisy = np.abs(norm_noisy - norm_clean)
    err_pred = np.abs(norm_pred - norm_clean)
    max_err = max(0.8, float(np.percentile(np.concatenate([err_noisy, err_pred]), 98)))
    res_box = (1305, y_top + 48, 1785, y_top + 250)
    rplot = draw_plot_frame(d, res_box, "abs. err.", y_min=0, y_max=max_err, y_ticks=[0, round(max_err / 2, 1), round(max_err, 1)], title="Residual error")
    plot_series(d, rplot, err_noisy, C["noisy"], 0, max_err, 3)
    plot_series(d, rplot, err_pred, C["denoise"], 0, max_err, 4)
    d.line((1530, y_top + 64, 1572, y_top + 64), fill=C["noisy"], width=5)
    draw_text_box(d, (1580, y_top + 52, 1665, y_top + 76), "noisy", 15, C["muted"])
    d.line((1665, y_top + 64, 1707, y_top + 64), fill=C["denoise"], width=5)
    draw_text_box(d, (1715, y_top + 52, 1780, y_top + 76), "pred", 15, C["muted"])
    rounded(d, (1825, y_top + 48, 2310, y_top + 250), C["paper"], C["line"], radius=10, width=2)
    draw_text_box(d, (1848, y_top + 65, 2290, y_top + 92), "Case-level audit metadata", 20, C["ink"], True)
    draw_mini_metric(d, 1848, y_top + 108, "measured SNR", f"{float(row.get('measured_snr_db', s2['snr_db'][idx])):.1f} dB", C["red"])
    draw_mini_metric(d, 2018, y_top + 108, "pred SNR", f"{metrics['snr_pred']:.1f} dB", C["teal"])
    draw_mini_metric(d, 2188, y_top + 108, "MSE ratio", f"{metrics['mse_ratio']:.3f}", C["amber"])
    draw_mini_metric(d, 1848, y_top + 168, "QRS NPRD", f"{float(row.get('qrs_nprd', 0)):.3f}", C["blue"])
    draw_mini_metric(d, 2018, y_top + 168, "T-ST NPRD", f"{float(row.get('tst_nprd', 0)):.3f}", C["blue"])
    draw_mini_metric(d, 2188, y_top + 168, "beat corr", f"{float(row.get('beat_corr', 0)):.3f}", C["green"])


def choose_case(npz: Any, cls: int, placement: str | None, used: set[int], rank: int = 0, hardest: bool = False) -> int:
    y, yp = npz["y"], npz["y_pred"]
    placements = npz["placement"].astype(str)
    mask = (y == cls) & (yp == cls)
    if placement:
        mask = mask & (placements == placement)
    candidates = [int(i) for i in np.where(mask)[0] if int(i) not in used]
    if not candidates:
        candidates = [int(i) for i in np.where((y == cls) & (yp == cls))[0] if int(i) not in used]
    if not candidates:
        raise RuntimeError(f"No candidate found for class={cls}, placement={placement}")
    if hardest:
        noisy = npz["noisy"][candidates]
        clean = npz["clean"][candidates]
        scores = np.mean((noisy - clean) ** 2, axis=1)
        order = np.argsort(scores)[::-1]
        candidates = [candidates[int(i)] for i in order]
    pick = candidates[min(rank, len(candidates) - 1)]
    used.add(pick)
    return pick


def choose_cases(npz: Any) -> list[int]:
    used: set[int] = set()
    requests = [
        (0, "noncritical", 0, False),
        (0, "uniform", 2, False),
        (1, "tst_overlap", 1, False),
        (1, "qrs_overlap", 3, False),
        (1, "uniform", 2, True),
        (2, "qrs_overlap", 0, True),
        (2, "tst_overlap", 2, True),
        (2, "qrs_overlap", 5, True),
        (0, "noncritical", 4, False),
        (1, "qrs_overlap", 5, True),
        (2, "tst_overlap", 5, True),
        (2, "qrs_overlap", 8, True),
    ]
    return [choose_case(npz, cls, placement, used, rank, hardest) for cls, placement, rank, hardest in requests]


def build_ecg_galleries() -> tuple[list[dict[str, Any]], dict[str, str]]:
    stage2_path = REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/test_denoise_outputs.npz"
    stage1_path = REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/stage1_denoiser_pretrain/denoise_eval/test_denoise_outputs.npz"
    s2 = np.load(stage2_path, allow_pickle=True)
    s1 = np.load(stage1_path, allow_pickle=True)
    labels = load_label_lookup()
    picks = choose_cases(s2)
    names = ["good", "medium", "bad"]
    manifest: list[dict[str, Any]] = []
    for pos, idx in enumerate(picks, 1):
        row = labels.get(int(s2["idx"][idx]), {})
        metrics = case_metrics(s2["clean"][idx], s2["noisy"][idx], s2["denoise_pred"][idx])
        manifest.append({
            "case_id": pos,
            "array_index": idx,
            "source_idx": int(s2["idx"][idx]),
            "ecg_id": int(s2["ecg_id"][idx]),
            "class": names[int(s2["y"][idx])],
            "pred": names[int(s2["y_pred"][idx])],
            "noise_kind": str(s2["noise_kind"][idx]),
            "placement": str(s2["placement"][idx]),
            "measured_snr_db": float(row.get("measured_snr_db", s2["snr_db"][idx])),
            "pred_snr_db": metrics["snr_pred"],
            "mse_ratio": metrics["mse_ratio"],
            "qrs_nprd": float(row.get("qrs_nprd", 0)),
            "tst_nprd": float(row.get("tst_nprd", 0)),
            "beat_corr": float(row.get("beat_corr", 0)),
        })
    save_json(DATA / "ecg_case_manifest.json", manifest)

    def gallery(name: str, subpicks: list[int], title: str, subtitle: str) -> str:
        img, d = canvas(title, subtitle)
        for i, idx in enumerate(subpicks):
            draw_ecg_case(d, 230 + i * 280, idx, s2, labels, picks.index(idx) + 1)
        out = GALLERIES / name
        img.save(out)
        return str(out)

    gal1 = gallery("denoise_gallery_01.png", picks[:4], "ECG Evidence Figure I", "Representative good and medium cases with waveform overlay, residual error, and label metadata.")
    gal2 = gallery("denoise_gallery_02.png", picks[4:8], "ECG Evidence Figure II", "Harder medium and bad cases emphasize QRS/T-ST overlap and morphology-aware denoising.")

    img, d = canvas("Stage 1 vs Stage 2 Evidence", "Same-sample comparison shows the classifier stage preserves denoising and slightly improves error metrics.")
    for row_i, idx in enumerate(picks[8:12]):
        y_top = 230 + row_i * 280
        cls = names[int(s2["y"][idx])]
        kind = str(s2["noise_kind"][idx])
        placement = str(s2["placement"][idx]).replace("_", " ")
        draw_text_box(d, (95, y_top, 1560, y_top + 35), f"Case {picks.index(idx)+1}: {cls.upper()} | {kind} | {placement} | ecg_id {int(s2['ecg_id'][idx])}", 26, C["ink"], True)
        clean = s2["clean"][idx]
        noisy = s2["noisy"][idx]
        st1 = s1["denoise_pred"][idx]
        st2 = s2["denoise_pred"][idx]
        norm_clean, norm_noisy, norm_st1, norm_st2 = robust_norm([clean, noisy, st1, st2])
        plot = draw_plot_frame(d, (95, y_top + 48, 1455, y_top + 250), "norm. amp.", y_min=-1.4, y_max=1.4, y_ticks=[-1, 0, 1], title="Same test window")
        for arr, col, lw in [(norm_clean, C["clean"], 4), (norm_noisy, C["noisy"], 3), (norm_st1, C["stage1"], 4), (norm_st2, C["stage2"], 4)]:
            plot_series(d, plot, arr, col, -1.4, 1.4, lw)
        lx = 875
        for lab, col in [("clean", C["clean"]), ("noisy", C["noisy"]), ("stage 1", C["stage1"]), ("stage 2", C["stage2"])]:
            d.line((lx, y_top + 64, lx + 40, y_top + 64), fill=col, width=5)
            draw_text_box(d, (lx + 48, y_top + 52, lx + 125, y_top + 76), lab, 15, C["muted"])
            lx += 120
        m1 = case_metrics(clean, noisy, st1)
        m2 = case_metrics(clean, noisy, st2)
        rounded(d, (1500, y_top + 48, 2310, y_top + 250), C["paper"], C["line"], radius=10, width=2)
        draw_text_box(d, (1530, y_top + 65, 2250, y_top + 92), "Per-case improvement after classifier stage", 20, C["ink"], True)
        rows = [
            ("SNR gain", m1["snr_gain"], m2["snr_gain"], "dB", 0, 22),
            ("MSE ratio", m1["mse_ratio"], m2["mse_ratio"], "", 0, 0.20),
            ("pred SNR", m1["snr_pred"], m2["snr_pred"], "dB", 0, 28),
        ]
        for j, (name, v1, v2, unit, vmin, vmax) in enumerate(rows):
            yy = y_top + 110 + j * 46
            draw_text_box(d, (1530, yy - 2, 1648, yy + 26), name, 16, C["muted"], True, "right")
            for k, (v, col, lab) in enumerate([(v1, C["stage1"], "S1"), (v2, C["stage2"], "S2")]):
                x = 1680 + k * 330
                bar_w = 128
                fill_w = int(bar_w * min(1, max(0, (v - vmin) / max(vmax - vmin, 1e-6))))
                rounded(d, (x, yy, x + bar_w, yy + 24), "#E8EEF4", "#E8EEF4", radius=6, width=1)
                rounded(d, (x, yy, x + max(2, fill_w), yy + 24), col, col, radius=6, width=1)
                draw_text_box(d, (x + bar_w + 12, yy - 4, x + bar_w + 100, yy + 28), f"{v:.2f}{unit}", 14, col, True)
                draw_text_box(d, (x - 42, yy - 4, x - 8, yy + 28), lab, 14, C["muted"], True, "right")
    compare = GALLERIES / "stage1_stage2_compare.png"
    img.save(compare)
    return manifest, {"denoise_gallery_01": gal1, "denoise_gallery_02": gal2, "stage1_stage2_compare": str(compare)}


def make_contact_sheet(asset_paths: list[str]) -> None:
    thumbs = []
    for p in asset_paths:
        path = Path(p)
        im = Image.open(path).convert("RGB")
        im.thumbnail((360, 205))
        tile = Image.new("RGB", (390, 260), C["bg"])
        tile.paste(im, ((390 - im.width) // 2, 10))
        dr = ImageDraw.Draw(tile)
        draw_text_box(dr, (15, 220, 380, 252), path.name[:42], 17, C["ink"])
        thumbs.append(tile)
    cols = 3
    rows = math.ceil(len(thumbs) / cols)
    sheet = Image.new("RGB", (cols * 390, rows * 260), "#EEF3F7")
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * 390, (i // cols) * 260))
    sheet.save(QA / "asset_contact_sheet.png")


def build_body_crops(assets: dict[str, str]) -> dict[str, str]:
    crops: dict[str, str] = {}
    for key, value in assets.items():
        src = Path(value)
        im = Image.open(src).convert("RGB")
        crop = im.crop((0, 205, im.width, im.height))
        out = CROPS / f"{key}_body.png"
        crop.save(out)
        crops[key] = str(out)
    return crops


def main() -> None:
    ensure_dirs()
    catalog = build_catalog()
    ecg_manifest, galleries = build_ecg_galleries()
    assets = {
        "dataset_pipeline": diagram_dataset_pipeline(catalog),
        "triplet_generation": diagram_triplet(),
        "label_rules_ladder": diagram_label_rules(),
        "task_definition": diagram_task_definition(),
        "uformer_architecture": diagram_uformer(),
        "training_flow": diagram_training(catalog),
        "results_dashboard": results_dashboard(catalog),
        "ablation_story": ablation_story(catalog),
        "lineage_chart": lineage_chart(catalog),
        "baseline_comparison": baseline_chart(catalog),
        "external_check": external_check(catalog),
        **galleries,
    }
    body_crops = build_body_crops(assets)
    save_json(LIB / "asset_manifest.json", assets)
    save_json(LIB / "body_asset_manifest.json", body_crops)
    (LIB / "sources.yml").write_text(
        "repo_root: E:/GPTProject2/ecg\n"
        "metrics_catalog: library/data/metrics_catalog.json\n"
        "ecg_case_manifest: library/data/ecg_case_manifest.json\n",
        encoding="utf-8",
    )
    make_contact_sheet(list(assets.values()))
    print(json.dumps({"assets": assets, "body_crops": body_crops, "ecg_cases": len(ecg_manifest)}, indent=2))


if __name__ == "__main__":
    main()
