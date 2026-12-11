from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO = Path("E:/GPTProject2/ecg")
WORK = Path("E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work_v4")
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
    img, d = canvas("Uformer Mechanism Map", "The architecture combines local ECG detail, long-context tokens, U-shaped reconstruction, and a detached classifier head.")
    y = 535
    blocks = [
        ("Noisy ECG", C["red"], 90),
        ("Conv1D\nlocal stem", C["teal"], 410),
        ("Hierarchical\nTransformer", C["blue"], 750),
        ("Bottleneck\ntokens", C["dark"], 1090),
        ("U-shaped\ndecoder", C["green"], 1430),
        ("Denoised\nECG", C["blue"], 1770),
    ]
    for i, (name, color, x) in enumerate(blocks):
        card(d, x, y, 250, 170, name, "", color, C["paper"])
        if i < len(blocks) - 1:
            arrow(d, (x + 250, y + 85), (blocks[i + 1][2], y + 85), C["line"], 7)
    # Skip connections.
    d.arc((400, 320, 1600, 860), 198, 342, fill=C["green"], width=6)
    rounded(d, (430, 315, 960, 425), C["bg"], C["bg"], radius=16, width=1)
    draw_text_box(d, (465, 335, 925, 405), "skip connections preserve waveform detail", 30, C["green"], True, "center")
    # Detached SQI head.
    arrow(d, (1215, y), (1215, 335), C["amber"], 7)
    card(d, 1025, 210, 380, 150, "Detached SQI head", "full-token classifier\nCE does not rewrite denoiser", C["amber"], C["paper"])
    draw_text_box(d, (560, 910, 1480, 970), "residual denoising: denoise = noisy - 0.9 * noise_hat", 34, C["teal"], True, "center")
    draw_text_box(d, (1500, 910, 2180, 990), "classification reads representation tokens after denoising has matured", 34, C["muted"], False, "center")
    out = DIAGRAMS / "uformer_architecture.png"
    img.save(out)
    return str(out)


def draw_line_chart(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], series: list[tuple[str, list[float], str]], y_min: float, y_max: float) -> None:
    x0, y0, x1, y1 = box
    rounded(d, box, C["paper"], C["line"], radius=18, width=2)
    px, py, pw, ph = x0 + 80, y0 + 60, x1 - x0 - 120, y1 - y0 - 120
    for k in range(4):
        yy = py + k * ph / 3
        d.line((px, yy, px + pw, yy), fill="#EAF0F5", width=2)
    for label, vals, color in series:
        pts = []
        for i, v in enumerate(vals):
            xx = px + i * pw / max(1, len(vals) - 1)
            yy = py + ph - (float(v) - y_min) / (y_max - y_min) * ph
            pts.append((xx, yy))
        d.line(pts, fill=color, width=7, joint="curve")
    lx, ly = x0 + 95, y1 - 70
    for label, _, color in series:
        d.line((lx, ly, lx + 55, ly), fill=color, width=7)
        draw_text_box(d, (lx + 70, ly - 18, lx + 360, ly + 20), label, 24, C["muted"])
        lx += 380


def diagram_training(c: dict[str, Any]) -> str:
    stage1_log = read_json(REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/stage1_denoiser_pretrain/train_log.json")
    stage2_log = read_json(REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/train_log.json")
    img, d = canvas("Two-Stage Training Flow", "Stage 1 learns denoising; Stage 2 attaches a detached SQI head while retaining denoise quality.")
    card(d, 120, 290, 470, 220, "Stage 1: denoiser pretrain", "lambda_den = 1.0\nlambda_cls = 0.0\nbest epoch 10", C["blue"], C["paper"])
    card(d, 850, 290, 470, 220, "Load best denoiser", "checkpoint transfers waveform recovery into Stage 2", C["teal"], C["paper"])
    card(d, 1580, 290, 470, 220, "Stage 2: detached head", "lambda_den = 0.5\nlambda_cls = 18.0\nbest epoch 8", C["amber"], C["paper"])
    arrow(d, (590, 400), (850, 400), C["line"], 8)
    arrow(d, (1320, 400), (1580, 400), C["line"], 8)
    draw_line_chart(
        d,
        (150, 690, 1120, 1130),
        [
            ("Stage 1 D-score", [r["val_denoise_score"] for r in stage1_log], C["blue"]),
            ("Stage 2 D-score", [r["val_denoise_score"] for r in stage2_log], C["teal"]),
        ],
        2.6,
        4.35,
    )
    draw_text_box(d, (190, 720, 850, 770), "Validation denoise score", 34, C["ink"], True)
    draw_line_chart(
        d,
        (1260, 690, 2210, 1130),
        [("Stage 2 accuracy", [r["val_acc"] for r in stage2_log], C["green"])],
        0.94,
        1.0,
    )
    draw_text_box(d, (1300, 720, 1980, 770), "Stage 2 validation accuracy", 34, C["ink"], True)
    out = DIAGRAMS / "training_flow.png"
    img.save(out)
    return str(out)


def results_dashboard(c: dict[str, Any]) -> str:
    img, d = canvas("Main Results Dashboard", "Classification and denoising improve together on the mainline test set.")
    st = c["mainline"]["stage2"]
    metrics = [
        ("Test acc", f(st["acc"], 5), C["teal"]),
        ("D-score", f(st["denoise_score"], 3), C["blue"]),
        ("SNR gain", f(st["snr_gain"], 2) + " dB", C["green"]),
        ("MSE ratio", f(st["mse_ratio"], 4), C["amber"]),
    ]
    for i, (name, value, color) in enumerate(metrics):
        x = 120 + i * 530
        rounded(d, (x, 250, x + 420, 430), C["paper"], C["line"], radius=18, width=2)
        d.rectangle((x, 250, x + 420, 260), fill=color)
        draw_text_box(d, (x + 30, 288, x + 380, 330), name, 28, C["muted"], True)
        draw_text_box(d, (x + 30, 338, x + 380, 410), value, 52, C["ink"], True)
    # Confusion matrix.
    mat = st["confusion"]
    labels = ["good", "medium", "bad"]
    x0, y0, cell = 170, 610, 170
    draw_text_box(d, (160, 500, 680, 545), "Confusion matrix", 40, C["ink"], True)
    for j, lab in enumerate(labels):
        draw_text_box(d, (x0 + 160 + j * cell, y0 - 55, x0 + 160 + (j + 1) * cell, y0 - 15), lab, 26, C["ink"], True, "center")
    for i, lab in enumerate(labels):
        draw_text_box(d, (x0, y0 + i * cell + 55, x0 + 145, y0 + (i + 1) * cell), lab, 27, C["ink"], True, "right")
        for j, val in enumerate(mat[i]):
            fill = C["teal"] if i == j else "#EEF3F7"
            rounded(d, (x0 + 160 + j * cell, y0 + i * cell, x0 + 160 + (j + 1) * cell - 8, y0 + (i + 1) * cell - 8), fill, C["line"], radius=10, width=2)
            draw_text_box(d, (x0 + 160 + j * cell, y0 + i * cell + 50, x0 + 160 + (j + 1) * cell - 8, y0 + i * cell + 105), str(val), 42, "#FFFFFF" if i == j else C["ink"], True, "center")
    # Recall bars.
    draw_text_box(d, (1210, 545, 1760, 590), "Recall by class", 40, C["ink"], True)
    for i, (lab, val, color) in enumerate(zip(labels, st["recall"], [C["green"], C["amber"], C["red"]])):
        y = 650 + i * 120
        draw_text_box(d, (1210, y, 1410, y + 50), lab, 32, C["ink"], True)
        rounded(d, (1430, y + 8, 2110, y + 48), "#E8EEF4", "#E8EEF4", radius=10, width=1)
        rounded(d, (1430, y + 8, 1430 + int(680 * val), y + 48), color, color, radius=10, width=1)
        draw_text_box(d, (2140, y, 2300, y + 54), pct(val, 1), 30, C["muted"], True)
    out = CHARTS / "results_dashboard.png"
    img.save(out)
    return str(out)


def ablation_story(c: dict[str, Any]) -> str:
    img, d = canvas("Mechanism Ablation Story", "The failures are informative: shortcut features collapse classification, while joint CE damages denoising.")
    rows = [
        ("Detached full tokens", f(c["ablation"]["detach_full"]["test_acc"], 4), f(c["ablation"]["detach_full"]["denoise_score"], 3), "strong classifier and strong denoiser", C["teal"]),
        ("Residual summary only", f(c["ablation"]["residual_summary"]["test_acc"], 4), f(c["ablation"]["residual_summary"]["denoise_score"], 3), "not enough for SQI; not a residual/SNR shortcut", C["red"]),
        ("CE backprop", f(c["ablation"]["ce_backprop"]["test_acc"], 4), f(c["ablation"]["ce_backprop"]["denoise_score"], 3), "accuracy survives, denoising collapses", C["red"]),
        ("No skip", f(c["ablation"]["no_skip"]["test_acc"], 4), f(c["ablation"]["no_skip"]["denoise_score"], 3), "detail recovery matters", C["amber"]),
        ("No Transformer", f(c["ablation"]["no_transformer"]["test_acc"], 4), f(c["ablation"]["no_transformer"]["denoise_score"], 3), "long context adds margin", C["blue"]),
        ("Patch stem", f(c["ablation"]["patch_stem"]["test_acc"], 4), f(c["ablation"]["patch_stem"]["denoise_score"], 3), "local Conv1D is better for ECG morphology", C["amber"]),
    ]
    for i, (name, acc, ds, take, color) in enumerate(rows):
        col, row = i % 3, i // 3
        x, y = 120 + col * 740, 300 + row * 360
        rounded(d, (x, y, x + 640, y + 260), C["paper"], C["line"], radius=20, width=2)
        d.rectangle((x, y, x + 640, y + 10), fill=color)
        draw_text_box(d, (x + 28, y + 28, x + 600, y + 70), name, 33, C["ink"], True)
        draw_text_box(d, (x + 28, y + 100, x + 260, y + 160), "Acc " + acc, 36, color, True)
        draw_text_box(d, (x + 300, y + 100, x + 600, y + 160), "D " + ds, 36, color, True)
        draw_text_box(d, (x + 28, y + 184, x + 600, y + 240), take, 27, C["muted"])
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


def normalize_trace(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, [1, 99])
    span = max(float(hi - lo), 1e-6)
    return np.clip((x - lo) / span, -0.2, 1.2)


def draw_trace_panel(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], traces: list[tuple[np.ndarray, str]], labels: list[str] | None = None) -> None:
    x0, y0, x1, y1 = box
    rounded(d, box, C["paper"], C["line"], radius=12, width=2)
    plot_x0, plot_y0, plot_x1, plot_y1 = x0 + 15, y0 + 12, x1 - 15, y1 - 12
    for k in range(6):
        yy = plot_y0 + k * (plot_y1 - plot_y0) / 5
        d.line((plot_x0, yy, plot_x1, yy), fill="#EAF0F5", width=1)
    for k in range(10):
        xx = plot_x0 + k * (plot_x1 - plot_x0) / 9
        d.line((xx, plot_y0, xx, plot_y1), fill="#EAF0F5", width=1)
    n = len(traces[0][0])
    count = len(traces)
    for i, (arr, color) in enumerate(traces):
        center = plot_y0 + (i + 0.5) * (plot_y1 - plot_y0) / count
        amp = (plot_y1 - plot_y0) / count * 0.32
        vals = normalize_trace(arr)
        pts = []
        for j, v in enumerate(vals):
            xx = plot_x0 + j * (plot_x1 - plot_x0) / (n - 1)
            yy = center - (float(v) - 0.5) * amp * 2
            pts.append((xx, yy))
        d.line(pts, fill=color, width=4, joint="curve")
        if labels:
            draw_text_box(d, (plot_x0 + 5, int(center - amp), plot_x0 + 130, int(center - amp + 28)), labels[i], 16, color, True)


def choose_cases(npz: Any, count: int = 15) -> list[int]:
    y, yp = npz["y"], npz["y_pred"]
    placements = npz["placement"].astype(str)
    wanted = [
        (0, "noncritical"), (0, "noncritical"), (0, "uniform"),
        (1, "tst_overlap"), (1, "qrs_overlap"), (1, "uniform"), (1, "tst_overlap"), (1, "qrs_overlap"),
        (2, "qrs_overlap"), (2, "tst_overlap"), (2, "qrs_overlap"), (2, "tst_overlap"), (2, "qrs_overlap"), (2, "tst_overlap"), (2, "qrs_overlap"),
    ]
    picks: list[int] = []
    for k, (cls, placement) in enumerate(wanted):
        mask = (y == cls) & (yp == cls) & (placements == placement)
        candidates = [int(i) for i in np.where(mask)[0] if int(i) not in picks]
        if not candidates:
            candidates = [int(i) for i in np.where((y == cls) & (yp == cls))[0] if int(i) not in picks]
        if candidates:
            picks.append(candidates[min(len(candidates) - 1, k * 4)])
        if len(picks) >= count:
            break
    return picks


def build_ecg_galleries() -> tuple[list[dict[str, Any]], dict[str, str]]:
    stage2_path = REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/test_denoise_outputs.npz"
    stage1_path = REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0/stage1_denoiser_pretrain/denoise_eval/test_denoise_outputs.npz"
    s2 = np.load(stage2_path, allow_pickle=True)
    s1 = np.load(stage1_path, allow_pickle=True)
    picks = choose_cases(s2, 15)
    names = ["good", "medium", "bad"]
    manifest: list[dict[str, Any]] = []
    for pos, idx in enumerate(picks, 1):
        manifest.append({
            "case_id": pos,
            "array_index": idx,
            "source_idx": int(s2["idx"][idx]),
            "ecg_id": int(s2["ecg_id"][idx]),
            "class": names[int(s2["y"][idx])],
            "pred": names[int(s2["y_pred"][idx])],
            "noise_kind": str(s2["noise_kind"][idx]),
            "placement": str(s2["placement"][idx]),
        })
    save_json(DATA / "ecg_case_manifest.json", manifest)

    def gallery(name: str, subpicks: list[int], title: str) -> str:
        img, d = canvas(title, "Each panel shows clean, noisy, and denoised traces redrawn from the mainline test arrays.")
        legend = [("Clean", C["clean"]), ("Noisy", C["noisy"]), ("Denoised", C["denoise"])]
        lx = 110
        for lab, color in legend:
            d.line((lx, 230, lx + 70, 230), fill=color, width=7)
            draw_text_box(d, (lx + 85, 212, lx + 230, 245), lab, 24, C["muted"])
            lx += 250
        for i, idx in enumerate(subpicks):
            col, row = i % 3, i // 3
            x, y = 110 + col * 760, 310 + row * 410
            label = f"{names[int(s2['y'][idx])].upper()} | {str(s2['noise_kind'][idx])} | {str(s2['placement'][idx]).replace('_', ' ')}"
            draw_text_box(d, (x, y - 55, x + 680, y - 20), label, 26, C["ink"], True)
            draw_trace_panel(d, (x, y, x + 650, y + 250), [
                (s2["clean"][idx], C["clean"]),
                (s2["noisy"][idx], C["noisy"]),
                (s2["denoise_pred"][idx], C["denoise"]),
            ])
        out = GALLERIES / name
        img.save(out)
        return str(out)

    gal1 = gallery("denoise_gallery_01.png", picks[:6], "Denoise Gallery: Balanced Cases")
    gal2 = gallery("denoise_gallery_02.png", picks[6:12], "Denoise Gallery: More Medium and Bad Cases")

    img, d = canvas("Stage 1 vs Stage 2 Denoising", "The classifier stage keeps and slightly improves waveform recovery instead of destroying the denoiser.")
    legend = [("Clean", C["clean"]), ("Noisy", C["noisy"]), ("Stage 1", C["stage1"]), ("Stage 2", C["stage2"])]
    lx = 110
    for lab, color in legend:
        d.line((lx, 230, lx + 70, 230), fill=color, width=7)
        draw_text_box(d, (lx + 85, 212, lx + 230, 245), lab, 24, C["muted"])
        lx += 250
    for i, idx in enumerate(picks[2:8]):
        col, row = i % 3, i // 3
        x, y = 110 + col * 760, 310 + row * 410
        label = f"{names[int(s2['y'][idx])].upper()} | {str(s2['noise_kind'][idx])} | {str(s2['placement'][idx]).replace('_', ' ')}"
        draw_text_box(d, (x, y - 55, x + 680, y - 20), label, 26, C["ink"], True)
        draw_trace_panel(d, (x, y, x + 650, y + 250), [
            (s2["clean"][idx], C["clean"]),
            (s2["noisy"][idx], C["noisy"]),
            (s1["denoise_pred"][idx], C["stage1"]),
            (s2["denoise_pred"][idx], C["stage2"]),
        ])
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
