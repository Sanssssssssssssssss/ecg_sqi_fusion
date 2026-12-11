import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "file:///C:/Users/ROG/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";

const W = 1280;
const H = 720;
const WORK = "E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work";
const REPO = "E:/GPTProject2/ecg";
const FIGS = `${REPO}/reports/experiment_archive/e311_lineage_2026_06_02/figures`;
const OUT = `${WORK}/output`;
const PREVIEW = `${WORK}/preview`;

const colors = {
  bg: "#F6F8FA",
  ink: "#172033",
  muted: "#5D6877",
  line: "#D5DEE8",
  teal: "#167C80",
  teal2: "#E2F3F2",
  blue: "#2C6FBB",
  blue2: "#E7F0FA",
  gold: "#D29A28",
  gold2: "#FFF3D6",
  coral: "#CC5B4A",
  coral2: "#FFE7E1",
  green: "#3F8F5D",
  green2: "#E8F5EC",
  white: "#FFFFFF",
  dark: "#111827",
};

const slides = [];

function transparentFill() {
  return { color: colors.white, transparency: 100 };
}

function transparentLine() {
  return { transparency: 100 };
}

function safeSet(target, prop, value) {
  if (value === undefined) return;
  try {
    target[prop] = value;
  } catch {
    // Some optional style props are renderer-dependent; ignore if unavailable.
  }
}

function applyTextStyle(text, style = {}) {
  safeSet(text, "typeface", style.typeface ?? "Aptos");
  safeSet(text, "fontSize", style.fontSize ?? 20);
  safeSet(text, "bold", style.bold ?? false);
  safeSet(text, "color", style.color ?? colors.ink);
  safeSet(text, "alignment", style.align ?? "left");
  safeSet(text, "verticalAlignment", style.valign ?? "top");
  safeSet(text, "wrap", true);
  safeSet(text, "insets", style.insets ?? { top: 6, right: 8, bottom: 6, left: 8 });
}

function addText(slide, text, x, y, w, h, style = {}) {
  const sh = slide.shapes.add({
    geometry: "textbox",
    position: { left: x, top: y, width: w, height: h },
    fill: transparentFill(),
    line: transparentLine(),
  });
  sh.text.set(text);
  applyTextStyle(sh.text, style);
  return sh;
}

function addBox(slide, text, x, y, w, h, opts = {}) {
  const sh = slide.shapes.add({
    geometry: opts.geometry ?? "roundRect",
    position: { left: x, top: y, width: w, height: h },
    fill: opts.fill ?? colors.white,
    line: opts.line ?? { fill: opts.lineColor ?? colors.line, width: opts.lineWidth ?? 1.3 },
    borderRadius: opts.radius ?? 8,
  });
  sh.text.set(text ?? "");
  applyTextStyle(sh.text, {
    typeface: opts.typeface ?? "Aptos",
    fontSize: opts.fontSize ?? 19,
    bold: opts.bold ?? false,
    color: opts.textColor ?? colors.ink,
    align: opts.align ?? "center",
    valign: opts.valign ?? "middle",
    insets: opts.insets ?? { top: 8, right: 10, bottom: 8, left: 10 },
  });
  return sh;
}

function addPill(slide, text, x, y, w, fill, textColor = colors.ink) {
  return addBox(slide, text, x, y, w, 34, {
    fill,
    line: transparentLine(),
    fontSize: 15,
    bold: true,
    textColor,
    radius: 8,
  });
}

function addKpi(slide, label, value, x, y, w, h, fill, accent) {
  addBox(slide, "", x, y, w, h, { fill, line: { fill: accent, width: 1.4 }, radius: 8 });
  addText(slide, value, x + 12, y + 12, w - 24, 44, {
    fontSize: 31,
    bold: true,
    color: accent,
    align: "left",
    valign: "middle",
  });
  addText(slide, label, x + 12, y + 57, w - 24, h - 62, {
    fontSize: 14,
    color: colors.muted,
    align: "left",
  });
}

function addArrow(slide, x, y, w, h, dir = "right", fill = colors.teal) {
  const geometry = dir === "down" ? "downArrow" : dir === "left" ? "leftArrow" : "rightArrow";
  return slide.shapes.add({
    geometry,
    position: { left: x, top: y, width: w, height: h },
    fill,
    line: transparentLine(),
  });
}

function addBase(slide, title, section, index) {
  slide.shapes.add({
    geometry: "rect",
    position: { left: 0, top: 0, width: W, height: H },
    fill: colors.bg,
    line: transparentLine(),
  });
  slide.shapes.add({
    geometry: "rect",
    position: { left: 0, top: 0, width: W, height: 8 },
    fill: colors.teal,
    line: transparentLine(),
  });
  addPill(slide, section, 64, 36, Math.max(130, section.length * 8 + 34), colors.teal2, colors.teal);
  addText(slide, title, 60, 76, 900, 52, {
    typeface: "Aptos Display",
    fontSize: 31,
    bold: true,
    color: colors.ink,
    valign: "middle",
  });
  addText(slide, "ECG SQI Fusion | E3.11f | 2026-06-02", 64, 674, 520, 24, {
    fontSize: 12,
    color: "#7A8594",
  });
  addText(slide, `${index}/14`, 1190, 674, 80, 24, {
    fontSize: 12,
    color: "#7A8594",
    align: "right",
  });
}

function addSlide(deck, title, section, notes) {
  const slide = deck.slides.add({ width: W, height: H });
  slides.push({ slide, title, notes });
  addBase(slide, title, section, slides.length);
  if (notes) slide.speakerNotes.setText(notes);
  return slide;
}

async function addPng(slide, file, x, y, w, h, alt) {
  const data = await fs.readFile(file);
  slide.images.add({
    data,
    contentType: "image/png",
    position: { left: x, top: y, width: w, height: h },
    alt,
    fit: "contain",
  });
}

function addTable(slide, x, y, widths, heights, values, opts = {}) {
  let cy = y;
  for (let r = 0; r < heights.length; r += 1) {
    let cx = x;
    for (let c = 0; c < widths.length; c += 1) {
      const isHeader = r === 0;
      const fill = isHeader ? opts.headerFill ?? colors.ink : opts.fills?.[r]?.[c] ?? colors.white;
      const textColor = isHeader ? opts.headerColor ?? colors.white : opts.textColor ?? colors.ink;
      addBox(slide, values[r]?.[c] ?? "", cx, cy, widths[c], heights[r], {
        geometry: "rect",
        fill,
        line: { fill: colors.line, width: 1 },
        fontSize: isHeader ? opts.headerFontSize ?? 14 : opts.fontSize ?? 13,
        bold: isHeader || opts.boldCells?.[r]?.[c],
        textColor,
        align: opts.align?.[c] ?? "center",
        valign: "middle",
        insets: { top: 5, right: 7, bottom: 5, left: 7 },
        radius: 0,
      });
      cx += widths[c];
    }
    cy += heights[r];
  }
}

function bulletText(items) {
  return items.map((item) => `- ${item}`).join("\n");
}

function metricBar(slide, label, value, max, x, y, w, color, note) {
  addText(slide, label, x, y - 8, 160, 26, { fontSize: 15, bold: true, color: colors.ink });
  addBox(slide, "", x + 165, y, w, 15, { fill: "#E8EDF2", line: transparentLine(), radius: 7 });
  addBox(slide, "", x + 165, y, Math.max(8, (value / max) * w), 15, { fill: color, line: transparentLine(), radius: 7 });
  addText(slide, note, x + 165 + w + 14, y - 10, 120, 28, { fontSize: 15, bold: true, color });
}

function addWaveMini(slide, x, y, w, h, color) {
  const pts = [
    [0.00, 0.60], [0.10, 0.58], [0.14, 0.55], [0.18, 0.62], [0.22, 0.60],
    [0.28, 0.60], [0.31, 0.35], [0.34, 0.85], [0.38, 0.58], [0.46, 0.60],
    [0.55, 0.54], [0.63, 0.50], [0.73, 0.60], [0.86, 0.61], [1.00, 0.58],
  ];
  for (let i = 0; i < pts.length - 1; i += 1) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[i + 1];
    const left = x + Math.min(x1, x2) * w;
    const top = y + Math.min(y1, y2) * h;
    const width = Math.max(2, Math.abs(x2 - x1) * w);
    const height = Math.max(2, Math.abs(y2 - y1) * h);
    slide.shapes.add({
      geometry: "line",
      position: { left, top, width, height },
      fill: transparentFill(),
      line: { fill: color, width: 2.2 },
    });
  }
}

async function build() {
  await fs.mkdir(OUT, { recursive: true });
  await fs.mkdir(PREVIEW, { recursive: true });

  const deck = Presentation.create();

  // 1
  {
    const s = addSlide(
      deck,
      "ECG SQI Fusion Update",
      "Goal",
      "这一页先把本次汇报主线讲清楚：上次已经完成 SQI baseline，这次重点不重复 baseline，而是讲 PTB/E3.11f 数据集怎么构造，以及为什么当前主线模型要用 denoise-first 的 Uformer 表征。"
    );
    addText(s, "PTB/E3.11f dataset construction + denoise-first Uformer mainline", 64, 140, 880, 44, {
      fontSize: 24,
      color: colors.teal,
      bold: true,
    });
    addText(
      s,
      "Key claim: the labels are not native PTB-XL labels. They are generated from clean ECG plus controlled noise placement and morphology damage.",
      64,
      194,
      770,
      72,
      { fontSize: 22, color: colors.ink }
    );
    addWaveMini(s, 790, 126, 320, 90, colors.teal);
    addKpi(s, "Clean-source pool after strict + manual filtering", "16,787", 70, 330, 330, 128, colors.white, colors.teal);
    addKpi(s, "Lead I segments in mainline train/val/test", "10,935 / 2,184 / 2,202", 430, 330, 420, 128, colors.white, colors.blue);
    addKpi(s, "Mainline test accuracy", "0.98819", 880, 330, 280, 128, colors.white, colors.coral);
    addText(s, "Main flow", 80, 520, 150, 26, { fontSize: 17, bold: true, color: colors.muted });
    addBox(s, "Clean PTB-XL\nLead I source", 170, 510, 190, 74, { fill: colors.teal2, lineColor: colors.teal, fontSize: 17, bold: true });
    addArrow(s, 370, 533, 64, 28, "right", colors.teal);
    addBox(s, "Counterfactual\nSQI triplets", 444, 510, 190, 74, { fill: colors.gold2, lineColor: colors.gold, fontSize: 17, bold: true });
    addArrow(s, 644, 533, 64, 28, "right", colors.gold);
    addBox(s, "Denoise-first\nUformer", 718, 510, 190, 74, { fill: colors.blue2, lineColor: colors.blue, fontSize: 17, bold: true });
    addArrow(s, 918, 533, 64, 28, "right", colors.blue);
    addBox(s, "SQI class +\ndenoised ECG", 992, 510, 190, 74, { fill: colors.coral2, lineColor: colors.coral, fontSize: 17, bold: true });
  }

  // 2
  {
    const s = addSlide(
      deck,
      "Why Rebuild a PTB SQI Dataset?",
      "Dataset",
      "这里强调动机：PTB-XL 本身是诊断数据集，不是质量三分类数据集。我们要的是一个可控的质量任务，既知道 clean，也知道 noisy、噪声位置和质量等级，这样分类和去噪可以互相验证。"
    );
    addBox(s, "PTB-XL native role\n\nDiagnostic ECG metadata and waveform records", 84, 170, 310, 210, {
      fill: colors.white,
      lineColor: colors.line,
      fontSize: 21,
      bold: true,
    });
    addBox(s, "SQI task needed\n\ngood / medium / bad quality labels with known corruption process", 490, 170, 330, 210, {
      fill: colors.teal2,
      lineColor: colors.teal,
      fontSize: 21,
      bold: true,
    });
    addBox(s, "Controlled outputs\n\nclean ECG, noisy ECG, masks, measured damage, label CSV", 916, 170, 330, 210, {
      fill: colors.gold2,
      lineColor: colors.gold,
      fontSize: 21,
      bold: true,
    });
    addArrow(s, 410, 255, 72, 36, "right", colors.teal);
    addArrow(s, 834, 255, 72, 36, "right", colors.gold);
    addBox(s, "This is a synthetic controllable SQI benchmark, not a direct real-clinic SQI annotation set.", 178, 450, 910, 74, {
      fill: colors.coral2,
      lineColor: colors.coral,
      fontSize: 23,
      bold: true,
      textColor: colors.coral,
    });
    addText(s, bulletText([
      "Keeps clean source, corruption process, and final label observable.",
      "Allows both classification metrics and denoising metrics to be audited.",
      "Makes label rules explicit enough to run ablations and leakage checks.",
    ]), 210, 545, 820, 105, { fontSize: 19, color: colors.ink });
  }

  // 3
  {
    const s = addSlide(
      deck,
      "Clean Source Filtering",
      "Dataset",
      "这一页讲 clean source pool 怎么来。输入是 PTB-XL metadata，严格去掉 baseline_drift、static_noise、burst_noise、electrodes_problems 这些任意非空记录，再加两个手工视觉排除，最后得到 16787 条 clean source。"
    );
    addText(s, "Strict rule: reject any record with non-empty baseline_drift / static_noise / burst_noise / electrodes_problems.", 74, 133, 1010, 36, {
      fontSize: 18,
      color: colors.muted,
    });
    addBox(s, "PTB-XL metadata\n21,799 records", 70, 240, 220, 92, { fill: colors.white, lineColor: colors.line, fontSize: 20, bold: true });
    addArrow(s, 305, 270, 74, 30, "right", colors.teal);
    addBox(s, "Strict noise filter\nreject 5,010", 394, 240, 220, 92, { fill: colors.teal2, lineColor: colors.teal, fontSize: 20, bold: true });
    addArrow(s, 630, 270, 74, 30, "right", colors.teal);
    addBox(s, "Strict kept\n16,789", 720, 240, 190, 92, { fill: colors.blue2, lineColor: colors.blue, fontSize: 20, bold: true });
    addArrow(s, 925, 270, 74, 30, "right", colors.gold);
    addBox(s, "Manual visual exclusion\n2 ECGs", 1014, 240, 200, 92, { fill: colors.gold2, lineColor: colors.gold, fontSize: 20, bold: true });
    addArrow(s, 594, 390, 74, 36, "down", colors.coral);
    addKpi(s, "Final strict + manual clean-source pool", "16,787", 430, 455, 420, 132, colors.white, colors.coral);
    addText(s, "Audit source: ptbxl_strict_clean_filter_audit.md", 432, 595, 420, 26, { fontSize: 13, color: colors.muted, align: "center" });
  }

  // 4
  {
    const s = addSlide(
      deck,
      "Lead I Segments and Split",
      "Dataset",
      "这一页讲从 clean source 到模型输入：只取 Lead I，重采样到 125Hz，每段十秒就是 1250 个采样点。flatline segment 会被去掉，train/val/test 按 ecg_id 切，避免同一个 ECG 出现在多个 split。"
    );
    addBox(s, "Lead selection", 74, 155, 230, 74, { fill: colors.white, lineColor: colors.line, fontSize: 19, bold: true });
    addText(s, "Lead I only", 92, 218, 194, 28, { fontSize: 18, color: colors.teal, bold: true, align: "center" });
    addBox(s, "Resampling", 340, 155, 230, 74, { fill: colors.white, lineColor: colors.line, fontSize: 19, bold: true });
    addText(s, "125 Hz", 362, 218, 188, 28, { fontSize: 18, color: colors.blue, bold: true, align: "center" });
    addBox(s, "Segment length", 606, 155, 230, 74, { fill: colors.white, lineColor: colors.line, fontSize: 19, bold: true });
    addText(s, "10 s = 1250 samples", 624, 218, 198, 28, { fontSize: 18, color: colors.gold, bold: true, align: "center" });
    addBox(s, "QC", 872, 155, 230, 74, { fill: colors.white, lineColor: colors.line, fontSize: 19, bold: true });
    addText(s, "remove flatline", 890, 218, 194, 28, { fontSize: 18, color: colors.coral, bold: true, align: "center" });
    addText(s, "Split by ecg_id, not by row, to avoid leakage across train/val/test.", 90, 292, 950, 34, {
      fontSize: 21,
      bold: true,
      color: colors.ink,
    });
    addBox(s, "train\n10,935", 170, 390, 300, 98, { fill: colors.teal2, lineColor: colors.teal, fontSize: 26, bold: true, textColor: colors.teal });
    addBox(s, "val\n2,184", 500, 390, 220, 98, { fill: colors.blue2, lineColor: colors.blue, fontSize: 26, bold: true, textColor: colors.blue });
    addBox(s, "test\n2,202", 750, 390, 220, 98, { fill: colors.gold2, lineColor: colors.gold, fontSize: 26, bold: true, textColor: colors.gold });
    metricBar(s, "train", 10935, 10935, 220, 545, 520, colors.teal, "10,935");
    metricBar(s, "val", 2184, 10935, 220, 585, 520, colors.blue, "2,184");
    metricBar(s, "test", 2202, 10935, 220, 625, 520, colors.gold, "2,202");
  }

  // 5
  {
    const s = addSlide(
      deck,
      "Counterfactual Triplet Generation",
      "Dataset",
      "这一页讲核心构造：每条 clean segment 不是只生成一个 noisy 样本，而是同源生成 good、medium、bad 三个 counterfactual 版本。这样三类共享 clean source，但噪声强度、放置位置、形态损伤不同。"
    );
    addBox(s, "Clean Lead I segment\n10 s / 1250 samples", 80, 300, 240, 92, {
      fill: colors.white,
      lineColor: colors.teal,
      fontSize: 19,
      bold: true,
    });
    addWaveMini(s, 108, 212, 190, 70, colors.teal);
    addArrow(s, 345, 330, 70, 28, "right", colors.teal);
    addBox(s, "good\nSNR 11.5-13 dB\nlow morph damage", 465, 180, 250, 86, {
      fill: colors.green2,
      lineColor: colors.green,
      textColor: colors.green,
      fontSize: 17,
      bold: true,
    });
    addBox(s, "medium\nSNR 8.5-10 dB\ncontrolled morph damage", 465, 318, 250, 86, {
      fill: colors.gold2,
      lineColor: colors.gold,
      textColor: colors.gold,
      fontSize: 17,
      bold: true,
    });
    addBox(s, "bad\nSNR 6.5-8 dB\nhigh morph/QRS damage", 465, 456, 250, 86, {
      fill: colors.coral2,
      lineColor: colors.coral,
      textColor: colors.coral,
      fontSize: 17,
      bold: true,
    });
    addArrow(s, 390, 220, 60, 26, "right", colors.green);
    addArrow(s, 390, 350, 60, 26, "right", colors.gold);
    addArrow(s, 390, 490, 60, 26, "right", colors.coral);
    addBox(s, "Noise tracks\nem / ma / mix", 820, 168, 235, 78, { fill: colors.white, lineColor: colors.line, fontSize: 18, bold: true });
    addBox(s, "Placement\nnoncritical / QRS / T-ST / uniform", 820, 285, 235, 90, { fill: colors.white, lineColor: colors.line, fontSize: 17, bold: true });
    addBox(s, "Outputs\nX_clean, X_noisy, local mask,\ncritical mask, QRS/TST masks,\nlabel CSV", 790, 430, 300, 128, {
      fill: colors.blue2,
      lineColor: colors.blue,
      fontSize: 17,
      bold: true,
      textColor: colors.blue,
    });
    addArrow(s, 730, 220, 55, 26, "right", colors.green);
    addArrow(s, 730, 350, 55, 26, "right", colors.gold);
    addArrow(s, 730, 490, 55, 26, "right", colors.coral);
  }

  // 6
  {
    const s = addSlide(
      deck,
      "Label Rules: SNR + Morphology",
      "Dataset",
      "这一页讲标签规则。E3.11f 使用 e311f_lite_e310_morph，先控制 SNR 档位，再用 smooth_morph_score 和 QRS、T/ST、beat_corr 约束三类边界。重点是标签来自可解释规则，不是直接从原始 PTB-XL 拿来的。"
    );
    addBox(s, "smooth_morph_score = 0.45*qrs + 0.25*tst + 0.20*(1-beat_corr) + 0.10*max_beat", 92, 138, 1060, 56, {
      fill: colors.white,
      lineColor: colors.teal,
      fontSize: 20,
      bold: true,
      textColor: colors.teal,
    });
    const widths = [145, 215, 505, 235];
    const heights = [44, 96, 96, 112];
    const values = [
      ["Class", "SNR range", "Morphology rule", "Intent"],
      ["good", "11.5-13 dB", "score <= 0.10, qrs <= 0.10, beat_corr >= 0.95", "near-clean; low QRS/T-ST damage"],
      ["medium", "8.5-10 dB", "0.27 <= score <= 0.40, qrs < 0.35, beat_corr >= 0.80", "noticeable corruption; QRS not destroyed"],
      ["bad", "6.5-8 dB", "score >= 0.58 OR QRS severe OR beat_corr very low", "high morph damage or clinically important distortion"],
    ];
    const fills = [
      [],
      [colors.green2, colors.green2, colors.green2, colors.green2],
      [colors.gold2, colors.gold2, colors.gold2, colors.gold2],
      [colors.coral2, colors.coral2, colors.coral2, colors.coral2],
    ];
    addTable(s, 86, 235, widths, heights, values, {
      fills,
      fontSize: 15,
      headerFontSize: 15,
      align: ["center", "center", "left", "left"],
    });
    addText(s, "Label version: e311f_lite_e310_morph", 90, 595, 480, 28, { fontSize: 15, bold: true, color: colors.muted });
    addText(s, "The SNR band gives coarse difficulty; morphology metrics prevent pure-SNR shortcut labeling.", 475, 595, 650, 34, {
      fontSize: 16,
      color: colors.muted,
      align: "right",
    });
  }

  // 7
  {
    const s = addSlide(
      deck,
      "Dataset Audit and Boundaries",
      "Dataset",
      "这一页说明我们怎么确认数据集没有偷看答案。分类输入只用 noisy ECG，不把 clean 或 mask 当输入；同时检查 split、class、noise_kind、placement 分布，并用图像样例做视觉审计。最后要明确这是合成可控质量任务。"
    );
    addBox(s, "Leakage check", 80, 160, 340, 112, {
      fill: colors.white,
      lineColor: colors.teal,
      fontSize: 22,
      bold: true,
      textColor: colors.teal,
    });
    addText(s, "No forbidden feature or clean/mask information is used as classifier input.", 105, 220, 290, 50, {
      fontSize: 17,
      color: colors.ink,
      align: "center",
    });
    addBox(s, "Distribution check", 80, 310, 340, 112, {
      fill: colors.white,
      lineColor: colors.blue,
      fontSize: 22,
      bold: true,
      textColor: colors.blue,
    });
    addText(s, "Audit split, class, noise_kind, placement, and subtype balance.", 105, 370, 290, 50, {
      fontSize: 17,
      color: colors.ink,
      align: "center",
    });
    addBox(s, "Visual check", 80, 460, 340, 112, {
      fill: colors.white,
      lineColor: colors.gold,
      fontSize: 22,
      bold: true,
      textColor: colors.gold,
    });
    addText(s, "Representative clean / noisy / denoised galleries support label plausibility.", 105, 520, 290, 50, {
      fontSize: 17,
      color: colors.ink,
      align: "center",
    });
    await addPng(s, `${FIGS}/mainline_same_sample_stage1_stage2.png`, 500, 170, 565, 443, "Same sample clean noisy stage1 stage2 gallery");
    addText(s, "Boundary: controlled synthetic SQI labels, not direct real-clinic SQI annotations.", 500, 618, 565, 34, {
      fontSize: 16,
      color: colors.coral,
      bold: true,
      align: "center",
    });
  }

  // 8
  {
    const s = addSlide(
      deck,
      "Model Task Definition",
      "Model",
      "从模型任务开始讲：输入只有 noisy ECG。模型同时输出 denoised ECG 和 good/medium/bad 分类。主张是先让模型学会噪声在哪里、怎么去掉，再基于这个成熟的 denoising representation 做分类。"
    );
    addBox(s, "Input\nnoisy ECG", 85, 300, 180, 84, { fill: colors.white, lineColor: colors.line, fontSize: 22, bold: true });
    addArrow(s, 285, 323, 72, 28, "right", colors.teal);
    addBox(s, "Denoising representation\nwhere is noise? how to remove it?", 380, 252, 340, 180, {
      fill: colors.teal2,
      lineColor: colors.teal,
      fontSize: 22,
      bold: true,
      textColor: colors.teal,
    });
    addArrow(s, 735, 276, 70, 28, "right", colors.blue);
    addBox(s, "Output 1\ndenoised ECG", 830, 220, 250, 82, { fill: colors.blue2, lineColor: colors.blue, fontSize: 22, bold: true, textColor: colors.blue });
    addArrow(s, 735, 380, 70, 28, "right", colors.coral);
    addBox(s, "Output 2\nSQI class", 830, 350, 250, 82, { fill: colors.coral2, lineColor: colors.coral, fontSize: 22, bold: true, textColor: colors.coral });
    addText(s, "Core idea", 130, 505, 180, 28, { fontSize: 18, bold: true, color: colors.muted });
    addBox(s, "Do not classify from handcrafted SQI features only.\nUse the denoiser's multi-scale tokens as the quality representation.", 260, 490, 780, 78, {
      fill: colors.white,
      lineColor: colors.line,
      fontSize: 23,
      bold: true,
      textColor: colors.ink,
    });
  }

  // 9
  {
    const s = addSlide(
      deck,
      "Uformer Architecture",
      "Model",
      "这一页是模型框架。Conv1D local stem 抓 ECG 局部形态，hierarchical Transformer encoder 抓长程和多尺度质量模式，U-shaped decoder 加 skip 恢复波形细节，residual denoising 预测 noise_hat，最终 noisy 减去 0.9 倍 noise_hat。分类头读取 full-token 表征，但通过 detach 避免 CE 反向破坏 denoiser。"
    );
    const y = 210;
    addBox(s, "Noisy ECG", 54, y, 120, 68, { fill: colors.white, lineColor: colors.line, fontSize: 16, bold: true });
    addArrow(s, 184, y + 22, 40, 24, "right", colors.teal);
    addBox(s, "Conv1D\nlocal stem", 232, y, 135, 68, { fill: colors.teal2, lineColor: colors.teal, fontSize: 16, bold: true, textColor: colors.teal });
    addArrow(s, 374, y + 22, 40, 24, "right", colors.teal);
    addBox(s, "Hierarchical\nTransformer\nencoder", 422, 175, 165, 138, { fill: colors.blue2, lineColor: colors.blue, fontSize: 17, bold: true, textColor: colors.blue });
    addArrow(s, 595, y + 22, 40, 24, "right", colors.blue);
    addBox(s, "Bottleneck\nTransformer", 643, y, 145, 68, { fill: colors.blue2, lineColor: colors.blue, fontSize: 16, bold: true, textColor: colors.blue });
    addArrow(s, 796, y + 22, 40, 24, "right", colors.gold);
    addBox(s, "U decoder\n+ skips", 844, y, 135, 68, { fill: colors.gold2, lineColor: colors.gold, fontSize: 16, bold: true, textColor: colors.gold });
    addArrow(s, 987, y + 22, 40, 24, "right", colors.gold);
    addBox(s, "noise_hat", 1035, y, 116, 68, { fill: colors.coral2, lineColor: colors.coral, fontSize: 17, bold: true, textColor: colors.coral });
    addBox(s, "denoise = noisy - 0.9 * noise_hat", 815, 333, 370, 56, {
      fill: colors.white,
      lineColor: colors.coral,
      fontSize: 19,
      bold: true,
      textColor: colors.coral,
    });
    addArrow(s, 928, 292, 32, 38, "down", colors.coral);
    addBox(s, "multi-scale tokens\n+ summaries", 400, 410, 205, 70, { fill: colors.white, lineColor: colors.line, fontSize: 16, bold: true });
    addArrow(s, 614, 432, 54, 24, "right", colors.teal);
    addBox(s, "detach", 676, 417, 82, 50, { fill: colors.teal, line: transparentLine(), textColor: colors.white, fontSize: 17, bold: true });
    addArrow(s, 766, 432, 54, 24, "right", colors.teal);
    addBox(s, "full-token\nMLP SQI head", 828, 410, 160, 70, { fill: colors.teal2, lineColor: colors.teal, fontSize: 16, bold: true, textColor: colors.teal });
    addArrow(s, 998, 432, 46, 24, "right", colors.teal);
    addBox(s, "good / medium /\nbad", 1052, 410, 160, 70, { fill: colors.white, lineColor: colors.line, fontSize: 16, bold: true });
    addTable(s, 80, 500, [235, 270, 270, 270], [40, 72], [
      ["Mechanism", "What it learns", "Why it matters", "Ablation signal"],
      ["Conv stem", "QRS/T/ST local morphology", "patch-free local detail", "patch stem degrades"],
    ], { fontSize: 13, align: ["center", "left", "left", "left"] });
    addTable(s, 80, 612, [235, 270, 270, 270], [56], [
      ["Transformer + U-shape", "long context + waveform reconstruction", "multi-scale quality + denoise fidelity", "no Transformer / no skip degrade"],
    ], { fontSize: 13, headerFill: colors.white, headerColor: colors.ink, align: ["center", "left", "left", "left"] });
  }

  // 10
  {
    const s = addSlide(
      deck,
      "Training and Validation Flow",
      "Training",
      "训练分两阶段讲。Stage 1 只预训练 denoiser，优化 denoise/morph loss。Stage 2 加载最好的 denoiser，接 detached full-token MLP classifier；分类 CE 不破坏 denoiser，同时保留小 denoise loss 防止表示漂移。"
    );
    addBox(s, "Stage 1\nDenoiser pretrain", 96, 190, 260, 95, {
      fill: colors.teal2,
      lineColor: colors.teal,
      fontSize: 22,
      bold: true,
      textColor: colors.teal,
    });
    addText(s, "lambda_den = 1\nlambda_cls = 0\noptimize denoise/morph loss", 112, 295, 230, 86, {
      fontSize: 17,
      color: colors.ink,
      align: "center",
    });
    addArrow(s, 380, 225, 76, 32, "right", colors.teal);
    addBox(s, "Load best denoiser", 475, 190, 220, 95, {
      fill: colors.white,
      lineColor: colors.line,
      fontSize: 22,
      bold: true,
    });
    addArrow(s, 716, 225, 76, 32, "right", colors.gold);
    addBox(s, "Stage 2\nDetached classifier", 815, 190, 260, 95, {
      fill: colors.gold2,
      lineColor: colors.gold,
      fontSize: 22,
      bold: true,
      textColor: colors.gold,
    });
    addText(s, "lambda_den = 0.5\nlambda_cls = 18\nCE uses detached features", 832, 295, 230, 86, {
      fontSize: 17,
      color: colors.ink,
      align: "center",
    });
    addText(s, "Validation metrics", 100, 450, 230, 30, { fontSize: 19, bold: true, color: colors.muted });
    addBox(s, "accuracy\nclass recall\nconfusion matrix", 100, 492, 230, 90, { fill: colors.white, lineColor: colors.line, fontSize: 18, bold: true });
    addBox(s, "SNR gain\nMSE ratio\ndenoise score", 355, 492, 230, 90, { fill: colors.white, lineColor: colors.line, fontSize: 18, bold: true });
    await addPng(s, `${FIGS}/mainline_train_curves.png`, 665, 420, 500, 150, "Mainline train curves");
    addText(s, "Stage 2 curves: val accuracy, denoise score, SNR gain", 672, 585, 500, 26, {
      fontSize: 14,
      color: colors.muted,
      align: "center",
    });
  }

  // 11
  {
    const s = addSlide(
      deck,
      "Main Results",
      "Results",
      "这里给主结果。Test accuracy 0.98819；good、medium、bad recall 分别是 0.98910、0.97956、0.99591。去噪也没有牺牲，denoise score 4.293，SNR gain 12.386 dB，MSE ratio 0.0445。"
    );
    addKpi(s, "Test accuracy", "0.98819", 74, 150, 240, 112, colors.white, colors.teal);
    addKpi(s, "Recall good / medium / bad", "0.989 / 0.980 / 0.996", 344, 150, 360, 112, colors.white, colors.blue);
    addKpi(s, "Denoise score", "4.293", 74, 300, 210, 112, colors.white, colors.gold);
    addKpi(s, "SNR gain", "12.386 dB", 304, 300, 230, 112, colors.white, colors.green);
    addKpi(s, "MSE ratio", "0.0445", 554, 300, 210, 112, colors.white, colors.coral);
    addBox(s, "Confusion matrix\n[[726, 7, 1], [14, 719, 1], [0, 3, 731]]", 92, 470, 590, 78, {
      fill: colors.white,
      lineColor: colors.line,
      fontSize: 19,
      bold: true,
    });
    addText(s, "Balanced gallery: clean / noisy / denoised examples", 765, 135, 380, 28, {
      fontSize: 15,
      color: colors.muted,
      align: "center",
    });
    await addPng(s, `${FIGS}/mainline_balanced_gallery.png`, 770, 166, 365, 449, "Mainline balanced clean noisy denoised gallery");
  }

  // 12
  {
    const s = addSlide(
      deck,
      "Ablation, Baseline, Takeaway",
      "Results",
      "最后一页正文用来收束。消融说明几个设计点不是装饰：residual_summary_only 崩溃，说明不是只读 residual 或 SNR shortcut；CE backprop 分类还能高但 denoise 崩溃，说明 detach 很关键；无 skip、无 Transformer、patch stem 都有退化。baseline 只作为对照背景。"
    );
    addText(s, "Selected ablations", 72, 132, 280, 28, { fontSize: 19, bold: true, color: colors.muted });
    addTable(s, 72, 168, [255, 100, 110, 330], [38, 54, 54, 54, 54], [
      ["Variant", "Acc", "D-score", "Interpretation"],
      ["mainline rerun", "0.9882", "4.293", "high classification + strong denoise"],
      ["residual summary only", "0.5627", "4.280", "residual/SNR shortcut is not enough"],
      ["CE backprop", "0.9859", "-3.121", "classification can corrupt denoising"],
      ["no skip / no Transformer / patch stem", "0.978-0.982", "3.279-4.088", "architecture pieces matter"],
    ], { fontSize: 12, align: ["left", "center", "center", "left"] });
    addText(s, "Baseline comparison", 72, 462, 280, 28, { fontSize: 19, bold: true, color: colors.muted });
    addTable(s, 72, 500, [260, 140, 170, 220], [38, 56, 56], [
      ["Method", "Accuracy", "Recall pattern", "Message"],
      ["7-SQI SVM-RBF", "0.7243", "0.624 / 0.747 / 0.803", "limited handcrafted SQI signal"],
      ["Uformer mainline", "0.9882", "0.989 / 0.980 / 0.996", "denoise-first tokens separate classes"],
    ], { fontSize: 12, align: ["left", "center", "center", "left"] });
    addBox(s, "Takeaway\nControllable PTB SQI dataset + detached denoise-first Transformer representation.", 860, 222, 285, 180, {
      fill: colors.teal2,
      lineColor: colors.teal,
      fontSize: 23,
      bold: true,
      textColor: colors.teal,
    });
    addBox(s, "Next validation boundary\nmove from synthetic controllable SQI toward external real-data stress tests.", 860, 450, 285, 112, {
      fill: colors.white,
      lineColor: colors.line,
      fontSize: 19,
      bold: true,
      textColor: colors.ink,
    });
  }

  // 13
  {
    const s = addSlide(
      deck,
      "Backup: Label Field Reference",
      "Backup",
      "备份页用于回答标签 CSV 字段问题。正讲时不用展开，但如果老师问 label_subtype、measured_snr_db、noise_kind、placement、qrs_nprd 等字段，就可以切到这里说明。"
    );
    addTable(s, 72, 148, [230, 365, 230, 365], [38, 62, 62, 62, 62, 62, 62, 62], [
      ["Field", "Meaning", "Field", "Meaning"],
      ["y_class", "target class: good / medium / bad", "label_subtype", "rule-specific subtype used by generator"],
      ["measured_snr_db", "measured SNR after synthesis", "noise_kind", "NSTDB-like source: em / ma / mix"],
      ["placement", "where the local noise is placed", "counterfactual_group", "links three samples from same clean segment"],
      ["qrs_nprd", "QRS-region normalized PRD", "tst_nprd", "T/ST-region normalized PRD"],
      ["beat_corr", "beat morphology correlation", "max_beat_nprd", "worst beat-level distortion"],
      ["local_mask", "local corruption region", "critical_mask", "clinically important region mask"],
      ["source_npz_index", "source clean segment index", "sample_source", "origin trace for audit"],
    ], { fontSize: 13, align: ["left", "left", "left", "left"] });
    addText(s, "Classifier input remains noisy ECG only; these fields are for labeling, audit, or denoise evaluation.", 126, 632, 1000, 30, {
      fontSize: 17,
      bold: true,
      color: colors.coral,
      align: "center",
    });
  }

  // 14
  {
    const s = addSlide(
      deck,
      "Backup: Full Ablation Table",
      "Backup",
      "备份页放完整机制消融。这里的数字来自 mechanism audit，不一定和主结果重跑完全同一随机过程；用途是解释机制方向。重点看 residual-only、CE backprop、no skip、no Transformer、patch stem 的退化。"
    );
    addTable(s, 62, 135, [270, 86, 96, 96, 96, 110], [36, 42, 42, 42, 42, 42, 42, 42, 42], [
      ["Variant", "Acc", "Recall good", "Recall med", "Recall bad", "D-score"],
      ["detach full tokens", "0.9900", "0.9850", "0.9891", "0.9959", "4.282"],
      ["detach bottleneck only", "0.9877", "", "", "", "4.309"],
      ["detach summary only", "0.9882", "", "", "", "4.296"],
      ["residual summary only", "0.5627", "0.0000", "0.7657", "0.9223", "4.280"],
      ["CE backprop full tokens", "0.9859", "", "", "", "-3.121"],
      ["no skip", "0.9823", "", "", "", "3.279"],
      ["no Transformer", "0.9787", "", "", "", "4.078"],
      ["patch stem", "0.9814", "", "", "", "4.088"],
    ], { fontSize: 12, align: ["left", "center", "center", "center", "center", "center"] });
    await addPng(s, `${FIGS}/uformer_mechanism_grid.png`, 870, 165, 330, 152, "Uformer mechanism grid");
    addText(s, "Mechanism grid excerpt:\nvisual denoise behavior under model variants", 872, 325, 325, 62, {
      fontSize: 13,
      color: colors.muted,
      align: "center",
    });
    addBox(s, "Read the table by failure mode:\nshortcut failure, denoise conflict, and architecture removal.", 875, 425, 318, 112, {
      fill: colors.white,
      lineColor: colors.line,
      fontSize: 17,
      bold: true,
    });
  }

  const pptx = await PresentationFile.exportPptx(deck);
  const pptxPath = `${OUT}/ecg_sqi_fusion_ptb_uformer_update.pptx`;
  await fs.writeFile(pptxPath, Buffer.from(pptx.data));

  const manifest = {
    generated_at: new Date().toISOString(),
    pptx: pptxPath,
    slide_count: slides.length,
    slides: slides.map((s, i) => ({ index: i + 1, title: s.title })),
    source_repo_read_only: REPO,
  };
  await fs.writeFile(`${OUT}/deck_manifest.json`, JSON.stringify(manifest, null, 2), "utf8");

  for (let i = 0; i < slides.length; i += 1) {
    const png = await slides[i].slide.export({ format: "png" });
    const name = `slide_${String(i + 1).padStart(2, "0")}.png`;
    await fs.writeFile(path.join(PREVIEW, name), Buffer.from(await png.arrayBuffer()));
  }

  console.log(JSON.stringify(manifest, null, 2));
}

build().catch((err) => {
  console.error(err);
  process.exit(1);
});
