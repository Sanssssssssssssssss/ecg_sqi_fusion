from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


WORK = Path("E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work_v2")
REPO = Path("E:/GPTProject2/ecg")
ASSETS = WORK / "assets"
DIAGRAMS = ASSETS / "diagrams"
TABLES = ASSETS / "tables"
FIGURES = ASSETS / "figures"
HTML = ASSETS / "html"
QA = WORK / "qa"

MAINLINE = REPO / "outputs/mainline/e311_uformer_full_tokens_detach_seed0"
NPZ_MAINLINE = MAINLINE / "denoise_eval/test_denoise_outputs.npz"
TRAIN_LOG = MAINLINE / "train_log.json"
MAINLINE_SUMMARY = MAINLINE / "mainline_summary.json"
CONTROL_SUMMARY = REPO / "outputs/controls/e311f_ptb_sqi_three_class/summary.json"
ABLATION_MD = REPO / "reports/experiment_archive/e311_lineage_2026_06_02/legacy_reports/e311_uformer_mechanism_audit_2026_06_02/ABLATION_RESULTS.md"

W, H = 2400, 1350
BG = "#F5F7FA"
INK = "#152033"
MUTED = "#586477"
GRID = "#D9E2EA"
TEAL = "#117D80"
TEAL2 = "#DDF3F2"
BLUE = "#2266B2"
BLUE2 = "#E5F0FB"
GOLD = "#C88B19"
GOLD2 = "#FFF1CC"
RED = "#CC5848"
RED2 = "#FFE4DF"
GREEN = "#378A58"
GREEN2 = "#E3F4E8"
WHITE = "#FFFFFF"
NAVY = "#111B2D"


def ensure_dirs() -> None:
    for p in [DIAGRAMS, TABLES, FIGURES, HTML, QA]:
        p.mkdir(parents=True, exist_ok=True)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    ]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.multiline_textbbox((0, 0), text, font=fnt, spacing=8)
    return box[2] - box[0], box[3] - box[1]


def draw_centered(draw: ImageDraw.ImageDraw, box, text: str, fnt, fill=INK, spacing=8) -> None:
    x, y, w, h = box
    tw, th = text_size(draw, text, fnt)
    draw.multiline_text((x + (w - tw) / 2, y + (h - th) / 2), text, font=fnt, fill=fill, spacing=spacing, align="center")


def draw_wrapped(draw: ImageDraw.ImageDraw, text: str, xy, max_width: int, fnt, fill=INK, line_spacing=10) -> None:
    words = text.split()
    lines: list[str] = []
    line = ""
    for word in words:
        test = word if not line else f"{line} {word}"
        if draw.textbbox((0, 0), test, font=fnt)[2] <= max_width:
            line = test
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    x, y = xy
    for ln in lines:
        draw.text((x, y), ln, font=fnt, fill=fill)
        y += fnt.size + line_spacing


def rounded(draw, xy, fill, outline=GRID, width=3, radius=26):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw, start, end, color=TEAL, width=12):
    x1, y1 = start
    x2, y2 = end
    draw.line((x1, y1, x2, y2), fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    size = width * 3.2
    pts = [
        (x2, y2),
        (x2 - size * math.cos(ang - math.pi / 6), y2 - size * math.sin(ang - math.pi / 6)),
        (x2 - size * math.cos(ang + math.pi / 6), y2 - size * math.sin(ang + math.pi / 6)),
    ]
    draw.polygon(pts, fill=color)


def canvas(title: str, subtitle: str | None = None) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, W, 18), fill=TEAL)
    draw.text((100, 68), title, font=font(60, True), fill=INK)
    if subtitle:
        draw_wrapped(draw, subtitle, (102, 145), W - 204, font(34), fill=MUTED, line_spacing=10)
    return im, draw


def save(im: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=95)


def write_mermaid_assets() -> dict[str, str]:
    mmdc = WORK / "tools/node_modules/.bin/mmdc.cmd"
    config = DIAGRAMS / "mermaid_config.json"
    config.write_text(json.dumps({
        "theme": "base",
        "themeVariables": {
            "fontFamily": "Arial",
            "fontSize": "34px",
            "primaryColor": TEAL2,
            "primaryBorderColor": TEAL,
            "primaryTextColor": INK,
            "lineColor": TEAL,
            "secondaryColor": BLUE2,
            "tertiaryColor": GOLD2,
            "background": BG,
            "clusterBkg": "#FFFFFF",
            "clusterBorder": GRID,
        },
        "flowchart": {
            "curve": "basis",
            "nodeSpacing": 78,
            "rankSpacing": 95,
            "htmlLabels": True,
            "padding": 35,
        },
        "themeCSS": (
            ".nodeLabel{font-size:34px!important;font-weight:700!important;line-height:1.22!important;}"
            ".edgeLabel{font-size:28px!important;font-weight:700!important;}"
            ".cluster-label{font-size:32px!important;font-weight:700!important;}"
            ".flowchart-link{stroke-width:5px!important;}"
        )
    }), encoding="utf-8")

    diagrams = {
        "clean_filter_pipeline": """
%%{init: {"flowchart": {"htmlLabels": true}} }%%
flowchart LR
    A["PTB-XL metadata<br/>21,799 records"] --> B["Strict noise filter<br/>reject any non-empty<br/>baseline drift / static / burst / electrode issue"]
    B --> C["Strict clean source<br/>16,789 records"]
    C --> D["Manual visual exclusion<br/>2 ECGs"]
    D --> E["Final clean-source pool<br/>16,787 ECGs"]
    classDef teal fill:#DDF3F2,stroke:#117D80,color:#152033,stroke-width:4px;
    classDef blue fill:#E5F0FB,stroke:#2266B2,color:#152033,stroke-width:4px;
    classDef gold fill:#FFF1CC,stroke:#C88B19,color:#152033,stroke-width:4px;
    classDef red fill:#FFE4DF,stroke:#CC5848,color:#152033,stroke-width:4px;
    class A,B teal; class C blue; class D gold; class E red;
""",
        "triplet_generation": """
flowchart LR
    A["One clean Lead I segment<br/>10 s, 1250 samples"] --> B["Controlled corruption<br/>NSTDB-like noise tracks<br/>em / ma / mix"]
    B --> C["good<br/>11.5-13 dB<br/>low morphology damage"]
    B --> D["medium<br/>8.5-10 dB<br/>moderate morphology damage"]
    B --> E["bad<br/>6.5-8 dB<br/>QRS or beat morphology damaged"]
    C --> F["Label CSV + masks<br/>local / critical / QRS / T-ST"]
    D --> F
    E --> F
    classDef clean fill:#FFFFFF,stroke:#117D80,color:#152033,stroke-width:4px;
    classDef process fill:#E5F0FB,stroke:#2266B2,color:#152033,stroke-width:4px;
    classDef good fill:#E3F4E8,stroke:#378A58,color:#152033,stroke-width:4px;
    classDef med fill:#FFF1CC,stroke:#C88B19,color:#152033,stroke-width:4px;
    classDef bad fill:#FFE4DF,stroke:#CC5848,color:#152033,stroke-width:4px;
    class A clean; class B,F process; class C good; class D med; class E bad;
""",
        "task_definition": """
flowchart LR
    A["Input<br/>noisy ECG only"] --> B["Denoising representation<br/>learn where noise is<br/>and how to remove it"]
    B --> C["Output 1<br/>denoised ECG"]
    B --> D["Output 2<br/>SQI class<br/>good / medium / bad"]
    classDef input fill:#FFFFFF,stroke:#D9E2EA,color:#152033,stroke-width:4px;
    classDef repr fill:#DDF3F2,stroke:#117D80,color:#152033,stroke-width:4px;
    classDef den fill:#E5F0FB,stroke:#2266B2,color:#152033,stroke-width:4px;
    classDef cls fill:#FFE4DF,stroke:#CC5848,color:#152033,stroke-width:4px;
    class A input; class B repr; class C den; class D cls;
""",
        "uformer_architecture": """
flowchart LR
    A["Noisy ECG"] --> B["Conv1D local stem<br/>QRS / T / ST detail"]
    B --> C["Hierarchical Transformer encoder<br/>long context + multi-scale quality"]
    C --> D["Bottleneck Transformer"]
    D --> E["U-shaped decoder<br/>skip connections preserve waveform detail"]
    E --> F["noise_hat"]
    F --> G["Residual denoising<br/>denoise = noisy - 0.9 * noise_hat"]
    C --> H["Full-token representation<br/>multi-scale tokens + summaries"]
    H --> I["detach"]
    I --> J["MLP SQI head"]
    J --> K["good / medium / bad"]
    classDef core fill:#E5F0FB,stroke:#2266B2,color:#152033,stroke-width:4px;
    classDef den fill:#FFF1CC,stroke:#C88B19,color:#152033,stroke-width:4px;
    classDef sqi fill:#DDF3F2,stroke:#117D80,color:#152033,stroke-width:4px;
    classDef red fill:#FFE4DF,stroke:#CC5848,color:#152033,stroke-width:4px;
    class A,B core; class C,D core; class E,F,G den; class H,I,J,K sqi;
""",
        "training_flow": """
flowchart LR
    A["Stage 1<br/>Denoiser pretrain<br/>lambda_den = 1<br/>lambda_cls = 0"] --> B["Select best denoiser<br/>by denoise metrics"]
    B --> C["Stage 2<br/>Detached classifier head<br/>lambda_den = 0.5<br/>lambda_cls = 18"]
    C --> D["Validation<br/>accuracy + class recall<br/>SNR gain + MSE ratio<br/>denoise score"]
    classDef s1 fill:#DDF3F2,stroke:#117D80,color:#152033,stroke-width:4px;
    classDef mid fill:#FFFFFF,stroke:#D9E2EA,color:#152033,stroke-width:4px;
    classDef s2 fill:#FFF1CC,stroke:#C88B19,color:#152033,stroke-width:4px;
    classDef eval fill:#E5F0FB,stroke:#2266B2,color:#152033,stroke-width:4px;
    class A s1; class B mid; class C s2; class D eval;
""",
    }
    rendered: dict[str, str] = {}
    for name, body in diagrams.items():
        mmd = DIAGRAMS / f"{name}.mmd"
        out = DIAGRAMS / f"{name}.png"
        mmd.write_text(body.strip() + "\n", encoding="utf-8")
        ok = False
        if mmdc.exists():
            cmd = [str(mmdc), "-i", str(mmd), "-o", str(out), "-c", str(config), "-b", BG, "-w", str(W), "-H", str(H), "-s", "1"]
            try:
                subprocess.run(cmd, cwd=str(WORK / "tools"), check=True, capture_output=True, text=True, timeout=60)
                ok = out.exists() and out.stat().st_size > 20_000
            except Exception as exc:
                (DIAGRAMS / f"{name}.mmdc_error.txt").write_text(str(exc), encoding="utf-8")
        if not ok:
            fallback_diagram(name, out)
        rendered[name] = str(out)
    return rendered


def fallback_diagram(name: str, out: Path) -> None:
    title_map = {
        "clean_filter_pipeline": ("Clean-Source Filter Pipeline", ["PTB-XL metadata\n21,799", "Strict noise filter\nreject noise flags", "Strict kept\n16,789", "Manual exclusion\n2 ECGs", "Clean pool\n16,787"]),
        "triplet_generation": ("Counterfactual Triplet Generation", ["Clean segment\n10s / 1250", "Controlled noise\nem / ma / mix", "good\n11.5-13 dB", "medium\n8.5-10 dB", "bad\n6.5-8 dB", "CSV + masks"]),
        "task_definition": ("Model Task Definition", ["Noisy ECG", "Denoising representation\nwhere + how", "Denoised ECG", "SQI class\ngood / medium / bad"]),
        "uformer_architecture": ("Uformer Architecture", ["Noisy ECG", "Conv1D\nlocal stem", "Hierarchical\nTransformer", "Bottleneck", "U decoder\n+ skips", "noise_hat", "denoise\nnoisy - 0.9*noise", "full tokens", "detach", "SQI head"]),
        "training_flow": ("Training Flow", ["Stage 1\ndenoiser pretrain", "Best denoiser", "Stage 2\ndetached head", "Evaluation\nclass + denoise"]),
    }
    title, labels = title_map[name]
    im, draw = canvas(title)
    n = len(labels)
    x0, y0 = 120, 520
    bw = min(360, int((W - 240 - (n - 1) * 70) / n))
    xs = [x0 + i * (bw + 70) for i in range(n)]
    for i, label in enumerate(labels):
        fill = [TEAL2, BLUE2, GOLD2, RED2, GREEN2][i % 5]
        rounded(draw, (xs[i], y0, xs[i] + bw, y0 + 170), fill=fill, outline=[TEAL, BLUE, GOLD, RED, GREEN][i % 5], width=5, radius=34)
        draw_centered(draw, (xs[i], y0, bw, 170), label, font(34, True))
        if i < n - 1:
            arrow(draw, (xs[i] + bw + 12, y0 + 85), (xs[i + 1] - 18, y0 + 85), color=TEAL, width=10)
    save(im, out)


def html_shell(title: str, body: str) -> str:
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; }}
body {{ margin:0; width:{W}px; height:{H}px; background:{BG}; font-family: Arial, Segoe UI, sans-serif; color:{INK}; }}
.bar {{ position:absolute; left:0; top:0; width:{W}px; height:18px; background:{TEAL}; }}
.wrap {{ padding:72px 100px 70px 100px; }}
h1 {{ margin:0 0 36px 0; font-size:64px; line-height:1.04; letter-spacing:0; }}
.sub {{ font-size:34px; color:{MUTED}; line-height:1.25; margin-bottom:42px; }}
table {{ border-collapse:collapse; width:100%; table-layout:fixed; background:white; box-shadow:0 0 0 2px {GRID}; }}
th {{ background:{NAVY}; color:white; font-size:34px; line-height:1.12; text-align:left; padding:26px 24px; border:2px solid {GRID}; }}
td {{ font-size:30px; line-height:1.22; padding:24px 24px; border:2px solid {GRID}; vertical-align:middle; }}
.good td {{ background:{GREEN2}; }}
.medium td {{ background:{GOLD2}; }}
.bad td {{ background:{RED2}; }}
.note {{ margin-top:32px; font-size:30px; line-height:1.2; color:{MUTED}; }}
.kpi {{ display:grid; grid-template-columns: repeat(3, 1fr); gap:32px; margin-top:20px; }}
.card {{ border:4px solid {GRID}; border-radius:28px; padding:34px; background:white; min-height:185px; }}
.value {{ font-size:58px; font-weight:800; color:{TEAL}; line-height:1; margin-bottom:18px; }}
.label {{ font-size:29px; color:{MUTED}; line-height:1.2; }}
</style></head><body><div class="bar"></div><div class="wrap"><h1>{title}</h1>{body}</div></body></html>"""


def chrome_path() -> str:
    candidates = [
        "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
        "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
        "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    raise FileNotFoundError("No Chrome/Edge executable found for HTML screenshots")


def screenshot_html(html_path: Path, png_path: Path) -> None:
    browser = chrome_path()
    uri = html_path.resolve().as_uri()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--window-size={W},{H}",
        f"--screenshot={png_path}",
        uri,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=45)


def write_table_assets() -> dict[str, str]:
    assets: dict[str, str] = {}
    tables = {
        "label_rules": html_shell(
            "Label Rules: SNR + Morphology",
            f"""
<div class="sub">E3.11f uses <b>e311f_lite_e310_morph</b>: coarse SNR bands plus morphology constraints.</div>
<table>
<colgroup><col style="width:15%"><col style="width:19%"><col style="width:46%"><col style="width:20%"></colgroup>
<tr><th>Class</th><th>SNR band</th><th>Morphology rule</th><th>Intent</th></tr>
<tr class="good"><td><b>good</b></td><td>11.5-13 dB</td><td>score <= 0.10, QRS <= 0.10, beat_corr >= 0.95</td><td>Near-clean shape</td></tr>
<tr class="medium"><td><b>medium</b></td><td>8.5-10 dB</td><td>0.27 <= score <= 0.40, QRS < 0.35, beat_corr >= 0.80</td><td>Visible corruption, QRS preserved</td></tr>
<tr class="bad"><td><b>bad</b></td><td>6.5-8 dB</td><td>score >= 0.58 OR severe QRS damage OR very low beat_corr</td><td>High morphology damage</td></tr>
</table>
<div class="note"><b>smooth_morph_score</b> = 0.45*qrs + 0.25*tst + 0.20*(1-beat_corr) + 0.10*max_beat</div>
""",
        ),
        "ablation_baseline": html_shell(
            "Ablation and Baseline Comparison",
            """
<div class="sub">The strongest model is not just reading residual energy; the useful signal is the detached denoising representation.</div>
<table>
<colgroup><col style="width:32%"><col style="width:15%"><col style="width:19%"><col style="width:34%"></colgroup>
<tr><th>Method / variant</th><th>Accuracy</th><th>Denoise score</th><th>Interpretation</th></tr>
<tr><td><b>Uformer mainline</b></td><td>0.9882</td><td>4.293</td><td>High SQI accuracy and strong waveform recovery</td></tr>
<tr><td>Residual summary only</td><td>0.5627</td><td>4.280</td><td>Residual/SNR shortcut is not sufficient</td></tr>
<tr><td>CE backprop full tokens</td><td>0.9859</td><td>-3.121</td><td>Classification can corrupt denoising without detach</td></tr>
<tr><td>7-SQI SVM-RBF baseline</td><td>0.7243</td><td>n/a</td><td>Handcrafted SQI features are much weaker</td></tr>
</table>
""",
        ),
        "label_fields": html_shell(
            "Backup: Label Field Reference",
            """
<table>
<colgroup><col style="width:18%"><col style="width:32%"><col style="width:18%"><col style="width:32%"></colgroup>
<tr><th>Field</th><th>Meaning</th><th>Field</th><th>Meaning</th></tr>
<tr><td><b>y_class</b></td><td>Target class: good / medium / bad</td><td><b>label_subtype</b></td><td>Rule subtype used by generator</td></tr>
<tr><td><b>measured_snr_db</b></td><td>Measured SNR after synthesis</td><td><b>noise_kind</b></td><td>NSTDB-like source: em / ma / mix</td></tr>
<tr><td><b>placement</b></td><td>Local noise placement strategy</td><td><b>counterfactual_group</b></td><td>Links three samples from the same clean segment</td></tr>
<tr><td><b>qrs_nprd</b></td><td>QRS-region normalized PRD</td><td><b>tst_nprd</b></td><td>T/ST-region normalized PRD</td></tr>
<tr><td><b>beat_corr</b></td><td>Beat morphology correlation</td><td><b>max_beat_nprd</b></td><td>Worst beat-level distortion</td></tr>
<tr><td><b>local_mask</b></td><td>Local corruption region</td><td><b>critical_mask</b></td><td>Clinically important region mask</td></tr>
</table>
<div class="note">Classifier input remains noisy ECG only; these fields are for labeling, audit, or denoise evaluation.</div>
""",
        ),
        "full_ablation": html_shell(
            "Backup: Full Mechanism Ablation",
            """
<table>
<colgroup><col style="width:36%"><col style="width:13%"><col style="width:15%"><col style="width:12%"><col style="width:12%"><col style="width:12%"></colgroup>
<tr><th>Variant</th><th>Acc</th><th>D-score</th><th>Good</th><th>Med</th><th>Bad</th></tr>
<tr><td><b>detach full tokens</b></td><td>0.9900</td><td>4.282</td><td>0.9850</td><td>0.9891</td><td>0.9959</td></tr>
<tr><td>detach bottleneck only</td><td>0.9877</td><td>4.309</td><td></td><td></td><td></td></tr>
<tr><td>detach summary only</td><td>0.9882</td><td>4.296</td><td></td><td></td><td></td></tr>
<tr><td>residual summary only</td><td>0.5627</td><td>4.280</td><td>0.0000</td><td>0.7657</td><td>0.9223</td></tr>
<tr><td>CE backprop full tokens</td><td>0.9859</td><td>-3.121</td><td></td><td></td><td></td></tr>
<tr><td>no skip</td><td>0.9823</td><td>3.279</td><td></td><td></td><td></td></tr>
<tr><td>no Transformer</td><td>0.9787</td><td>4.078</td><td></td><td></td><td></td></tr>
<tr><td>patch stem</td><td>0.9814</td><td>4.088</td><td></td><td></td><td></td></tr>
</table>
""",
        ),
    }
    for name, html in tables.items():
        html_path = HTML / f"{name}.html"
        png_path = TABLES / f"{name}.png"
        html_path.write_text(html, encoding="utf-8")
        screenshot_html(html_path, png_path)
        assets[name] = str(png_path)
    return assets


def draw_axes_wave(draw, x, y, w, h, t, ys, label, color, mask=None, ylim=None):
    draw.rounded_rectangle((x, y, x + w, y + h), radius=18, fill=WHITE, outline=GRID, width=2)
    draw.text((x + 28, y + 18), label, font=font(30, True), fill=color)
    plot_x, plot_y = x + 38, y + 68
    plot_w, plot_h = w - 76, h - 92
    draw.line((plot_x, plot_y + plot_h / 2, plot_x + plot_w, plot_y + plot_h / 2), fill="#E9EEF4", width=3)
    if mask is not None and mask.max() > 0:
        idx = np.where(mask > 0.5)[0]
        if len(idx) > 0:
            groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            for g in groups[:4]:
                x1 = plot_x + (g[0] / (len(ys) - 1)) * plot_w
                x2 = plot_x + (g[-1] / (len(ys) - 1)) * plot_w
                draw.rectangle((x1, plot_y, x2, plot_y + plot_h), fill="#FFF0B8")
    if ylim is None:
        lo, hi = np.nanpercentile(ys, [1, 99])
        pad = max(1e-3, (hi - lo) * 0.25)
        ylim = (lo - pad, hi + pad)
    lo, hi = ylim
    pts = []
    for i, val in enumerate(ys):
        px = plot_x + (i / (len(ys) - 1)) * plot_w
        py = plot_y + (1 - (val - lo) / (hi - lo + 1e-9)) * plot_h
        pts.append((px, py))
    draw.line(pts, fill=color, width=5, joint="curve")
    draw.text((plot_x, y + h - 36), "0 s", font=font(22), fill=MUTED)
    draw.text((plot_x + plot_w - 48, y + h - 36), "10 s", font=font(22), fill=MUTED)


def selected_indices(z) -> list[int]:
    y = z["y"]
    pred = z["y_pred"]
    snr = z["snr_db"]
    choices = []
    for cls in [0, 1, 2]:
        idx = np.where((y == cls) & (pred == cls))[0]
        if len(idx) == 0:
            idx = np.where(y == cls)[0]
        if cls == 0:
            target = 12.0
        elif cls == 1:
            target = 9.0
        else:
            target = 7.0
        best = idx[np.argmin(np.abs(snr[idx] - target))]
        choices.append(int(best))
    return choices


def write_ecg_assets() -> dict[str, str]:
    z = np.load(NPZ_MAINLINE)
    summary = json.loads(MAINLINE_SUMMARY.read_text())["stage2"]
    choices = selected_indices(z)
    labels = ["good", "medium", "bad"]
    colors = [GREEN, GOLD, RED]
    # Main results panel: three class examples, clean/noisy/denoised.
    im, draw = canvas("Main Results", "Metrics and redrawn ECG traces from mainline test arrays.")
    metric_cards = [
        ("Test acc", f"{summary['test_report']['acc']:.5f}", TEAL),
        ("Recall", "0.989 / 0.980 / 0.996", BLUE),
        ("D-score", f"{summary['denoise_metrics']['denoise_score']:.3f}", GOLD),
    ]
    for i, (lab, val, col) in enumerate(metric_cards):
        x = 1180 + i * 370
        rounded(draw, (x, 78, x + 330, 178), fill=WHITE, outline=col, width=4, radius=20)
        draw.text((x + 26, 100), val, font=font(30, True), fill=col)
        draw.text((x + 26, 138), lab, font=font(24), fill=MUTED)
    left = 90
    top = 238
    col_w = 720
    row_h = 285
    for c, idx in enumerate(choices):
        x = left + c * (col_w + 40)
        y0 = top
        cls = labels[int(z["y"][idx])]
        header = f"{cls.upper()}  |  {str(z['noise_kind'][idx])} / {str(z['placement'][idx])}"
        rounded(draw, (x, y0, x + col_w, y0 + 62), fill=[GREEN2, GOLD2, RED2][c], outline=colors[c], width=4, radius=18)
        draw_centered(draw, (x, y0, col_w, 62), header, font(30, True), fill=colors[c])
        sigs = [z["clean"][idx], z["noisy"][idx], z["denoise_pred"][idx]]
        names = ["clean", "noisy", "denoised"]
        line_cols = [INK, RED, TEAL]
        lo = min(np.percentile(s, 1) for s in sigs)
        hi = max(np.percentile(s, 99) for s in sigs)
        pad = max(1e-3, (hi - lo) * 0.28)
        ylim = (lo - pad, hi + pad)
        for r in range(3):
            draw_axes_wave(draw, x, y0 + 82 + r * 220, col_w, 198, None, sigs[r], names[r], line_cols[r], mask=z["placement"][idx] and z["noisy"][idx]*0 if False else None, ylim=ylim)
    out = FIGURES / "main_results_ecg_panel.png"
    save(im, out)

    # Dataset audit: show local masks and class triplet style.
    im2, draw2 = canvas("Dataset Audit Examples", "Each class is a controlled noisy version of a clean Lead I segment; highlighted bands mark local corruption windows.")
    for r, idx in enumerate(choices):
        y = 250 + r * 310
        cls = labels[int(z["y"][idx])]
        rounded(draw2, (90, y, 420, y + 230), fill=[GREEN2, GOLD2, RED2][r], outline=colors[r], width=4, radius=26)
        draw_centered(draw2, (90, y, 330, 230), f"{cls.upper()}\n{str(z['noise_kind'][idx])}\n{str(z['placement'][idx])}", font(38, True), fill=colors[r])
        sigs = [z["clean"][idx], z["noisy"][idx]]
        ylim = (min(np.percentile(s, 1) for s in sigs) - 0.2, max(np.percentile(s, 99) for s in sigs) + 0.2)
        draw_axes_wave(draw2, 470, y, 820, 230, None, z["clean"][idx], "clean source", INK, ylim=ylim)
        mask = None
        if "local_mask" in z.files:
            mask = z["local_mask"][idx]
        draw_axes_wave(draw2, 1350, y, 900, 230, None, z["noisy"][idx], "noisy input", RED, mask=mask, ylim=ylim)
    out2 = FIGURES / "dataset_audit_examples.png"
    save(im2, out2)

    # Split infographic.
    im3, draw3 = canvas("Lead I Segments and Split", "One input format, split by ecg_id to avoid leakage across train / val / test.")
    boxes = [
        ("Lead I only", "single lead", TEAL, TEAL2),
        ("125 Hz", "resampled", BLUE, BLUE2),
        ("10 seconds", "1250 samples", GOLD, GOLD2),
        ("Flatline removed", "QC filter", RED, RED2),
    ]
    for i, (a, b, col, fill) in enumerate(boxes):
        x = 150 + i * 530
        rounded(draw3, (x, 270, x + 410, 470), fill=fill, outline=col, width=5, radius=28)
        draw_centered(draw3, (x, 295, 410, 70), a, font(42, True), fill=col)
        draw_centered(draw3, (x, 365, 410, 74), b, font(31), fill=INK)
        if i < len(boxes) - 1:
            arrow(draw3, (x + 430, 370), (x + 500, 370), color=TEAL, width=12)
    split = [("train", 10935, TEAL), ("val", 2184, BLUE), ("test", 2202, GOLD)]
    y0 = 655
    maxv = 10935
    draw3.text((440, 620), "Split counts", font=font(38, True), fill=INK)
    for i, (name, val, col) in enumerate(split):
        y = y0 + i * 115
        draw3.text((250, y + 20), name, font=font(38, True), fill=INK)
        rounded(draw3, (430, y + 18, 430 + int(1120 * val / maxv), y + 72), fill=col, outline=col, width=2, radius=18)
        draw3.text((1600, y + 14), f"{val:,}", font=font(42, True), fill=col)
    out3 = FIGURES / "split_infographic.png"
    save(im3, out3)

    # Training curves redrawn with large labels.
    log = json.loads(TRAIN_LOG.read_text())
    im4, draw4 = canvas("Stage 2 Training Curves", "Validation accuracy and denoise quality improve together after loading the Stage 1 denoiser.")
    metrics = [("val_acc", "Validation accuracy", TEAL), ("val_denoise_score", "Denoise score", GOLD), ("val_snr_gain", "SNR gain (dB)", BLUE)]
    for j, (key, title, col) in enumerate(metrics):
        x = 120 + j * 760
        y = 300
        w = 650
        h = 520
        rounded(draw4, (x, y, x + w, y + h), fill=WHITE, outline=GRID, width=3, radius=24)
        draw4.text((x + 34, y + 28), title, font=font(34, True), fill=INK)
        vals = np.array([float(e[key]) for e in log])
        epochs = np.array([int(e["epoch"]) for e in log])
        lo, hi = vals.min(), vals.max()
        pad = max(0.001, (hi - lo) * 0.18)
        lo -= pad
        hi += pad
        px0, py0 = x + 70, y + 120
        pw, ph = w - 120, h - 190
        for k in range(5):
            yy = py0 + ph * k / 4
            draw4.line((px0, yy, px0 + pw, yy), fill="#ECF0F4", width=3)
        pts = []
        for e, v in zip(epochs, vals):
            px = px0 + (e - epochs.min()) / (epochs.max() - epochs.min()) * pw
            py = py0 + (1 - (v - lo) / (hi - lo)) * ph
            pts.append((px, py))
        draw4.line(pts, fill=col, width=8, joint="curve")
        for p in pts:
            draw4.ellipse((p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9), fill=col)
        draw4.text((px0, y + h - 62), f"epoch {epochs.min()}", font=font(24), fill=MUTED)
        draw4.text((px0 + pw - 90, y + h - 62), f"epoch {epochs.max()}", font=font(24), fill=MUTED)
        draw4.text((x + w - 170, y + 32), f"{vals[-1]:.3f}", font=font(40, True), fill=col)
    out4 = FIGURES / "train_curves_large.png"
    save(im4, out4)

    # Cover metrics.
    summary = json.loads(MAINLINE_SUMMARY.read_text())["stage2"]
    metrics = [
        ("Clean sources", "16,787", TEAL),
        ("Mainline split", "10,935 / 2,184 / 2,202", BLUE),
        ("Test accuracy", f"{summary['test_report']['acc']:.5f}", RED),
    ]
    im5, draw5 = canvas("ECG SQI Fusion Update", "Controlled PTB/E3.11f SQI dataset + detached denoise-first Uformer representation.")
    for i, (lab, val, col) in enumerate(metrics):
        x = 140 + i * 735
        rounded(draw5, (x, 380, x + 610, 630), fill=WHITE, outline=col, width=5, radius=32)
        draw5.text((x + 42, 430), val, font=font(52, True), fill=col)
        draw_wrapped(draw5, lab, (x + 44, 535), 520, font(32), fill=MUTED, line_spacing=8)
    draw_wrapped(draw5, "Labels are not native PTB-XL SQI labels; they are generated from clean ECG plus controlled noise and morphology damage.", (160, 775), 2050, font(42, True), fill=INK)
    out5 = FIGURES / "cover_metrics.png"
    save(im5, out5)

    # Why rebuild.
    im6, draw6 = canvas("Why Rebuild a PTB SQI Dataset?", "PTB-XL is a diagnostic ECG dataset; this project needs an auditable quality task.")
    cards = [
        ("PTB-XL source", "Clean diagnostic ECG records\nwithout native good / medium / bad SQI labels", TEAL, TEAL2),
        ("Controlled SQI task", "Known clean signal, noisy signal,\nnoise placement, masks, and label rules", BLUE, BLUE2),
        ("Training target", "Denoise the waveform and classify\nquality from the noisy ECG only", GOLD, GOLD2),
    ]
    for i, (a, b, col, fill) in enumerate(cards):
        x = 150 + i * 740
        rounded(draw6, (x, 360, x + 590, 640), fill=fill, outline=col, width=5, radius=34)
        draw_centered(draw6, (x, 395, 590, 70), a, font(42, True), fill=col)
        draw_wrapped(draw6, b, (x + 55, 500), 480, font(32), fill=INK, line_spacing=10)
        if i < 2:
            arrow(draw6, (x + 615, 500), (x + 705, 500), color=TEAL, width=14)
    out6 = FIGURES / "why_rebuild.png"
    save(im6, out6)

    return {
        "main_results_ecg_panel": str(out),
        "dataset_audit_examples": str(out2),
        "split_infographic": str(out3),
        "train_curves_large": str(out4),
        "cover_metrics": str(out5),
        "why_rebuild": str(out6),
    }


def make_contact_sheet(files: list[Path], out: Path, cols: int = 3) -> None:
    thumb_w, thumb_h = 520, 292
    label_h, pad = 42, 28
    rows = math.ceil(len(files) / cols)
    sheet = Image.new("RGB", (cols * thumb_w + (cols + 1) * pad, rows * (thumb_h + label_h) + (rows + 1) * pad), "white")
    draw = ImageDraw.Draw(sheet)
    for i, f in enumerate(files):
        r, c = divmod(i, cols)
        x = pad + c * (thumb_w + pad)
        y = pad + r * (thumb_h + label_h + pad)
        im = Image.open(f).convert("RGB")
        im.thumbnail((thumb_w, thumb_h), Image.LANCZOS)
        bg = Image.new("RGB", (thumb_w, thumb_h), "#F8FAFC")
        bg.paste(im, ((thumb_w - im.width) // 2, (thumb_h - im.height) // 2))
        sheet.paste(bg, (x, y))
        draw.text((x, y + thumb_h + 8), f.stem, font=font(22, True), fill=INK)
    save(sheet, out)


def main() -> None:
    ensure_dirs()
    assets = {}
    assets.update(write_mermaid_assets())
    assets.update(write_table_assets())
    assets.update(write_ecg_assets())
    asset_paths = [Path(p) for p in assets.values()]
    make_contact_sheet(asset_paths, QA / "asset_contact_sheet.png", cols=3)
    (WORK / "asset_manifest.json").write_text(json.dumps(assets, indent=2), encoding="utf-8")
    print(json.dumps(assets, indent=2))


if __name__ == "__main__":
    main()
