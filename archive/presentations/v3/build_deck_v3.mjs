import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "file:///C:/Users/ROG/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";

const W = 1280;
const H = 720;
const WORK = "E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work_v3";
const OUT = `${WORK}/output`;
const PREVIEW = `${WORK}/preview`;
const QA = `${WORK}/qa`;
const LIB = `${WORK}/library`;
const catalog = JSON.parse(await fs.readFile(`${LIB}/data/metrics_catalog.json`, "utf8"));
const cases = JSON.parse(await fs.readFile(`${LIB}/data/ecg_case_manifest.json`, "utf8"));
const manifest = JSON.parse(await fs.readFile(`${LIB}/library_manifest.json`, "utf8"));

const C = {
  bg: "#F7F9FB",
  ink: "#142033",
  muted: "#627184",
  line: "#D8E1EA",
  line2: "#E9EEF4",
  teal: "#117D80",
  teal2: "#E7F3F2",
  blue: "#2D6CDF",
  blue2: "#EAF1FF",
  green: "#20805A",
  amber: "#B87900",
  amber2: "#FFF4D9",
  red: "#C84B3A",
  red2: "#FCEAE7",
  white: "#FFFFFF",
};

function tf() {
  return { color: C.white, transparency: 100 };
}

function tl() {
  return { color: C.white, transparency: 100 };
}

function styleText(t, opts = {}) {
  try { t.typeface = opts.typeface ?? "Arial"; } catch {}
  try { t.fontSize = opts.size ?? 20; } catch {}
  try { t.bold = opts.bold ?? false; } catch {}
  try { t.color = opts.color ?? C.ink; } catch {}
  try { t.alignment = opts.align ?? "left"; } catch {}
  try { t.verticalAlignment = opts.valign ?? "top"; } catch {}
  try { t.wrap = true; } catch {}
  try { t.insets = opts.insets ?? { top: 3, right: 5, bottom: 3, left: 5 }; } catch {}
}

function addShape(slide, geometry, x, y, w, h, fill = tf(), line = tl()) {
  return slide.shapes.add({
    geometry,
    position: { left: x, top: y, width: w, height: h },
    fill,
    line,
  });
}

function addText(slide, text, x, y, w, h, opts = {}) {
  const sh = addShape(slide, "textbox", x, y, w, h, tf(), tl());
  sh.text.set(String(text));
  styleText(sh.text, opts);
  return sh;
}

function addRect(slide, x, y, w, h, color, lineColor = color, transparency = 0) {
  return slide.shapes.add({
    geometry: "rect",
    position: { left: x, top: y, width: w, height: h },
    fill: color,
    line: lineColor ? { color: lineColor } : tl(),
  });
}

function addLine(slide, x, y, w, h = 2, color = C.line) {
  return addRect(slide, x, y, w, h, color, color);
}

function addBg(slide) {
  addRect(slide, 0, 0, W, H, C.bg, C.bg);
  addRect(slide, 0, 0, W, 8, C.teal, C.teal);
}

function addTitle(slide, title, claim) {
  addText(slide, title, 54, 36, 820, 42, { size: 28, bold: true });
  addText(slide, claim, 56, 86, 1060, 46, { size: 18, color: C.muted });
}

function addFooter(slide, n, source = "Source: PTB/E3.11f artifacts, mainline rerun, and archived experiment summaries.") {
  addText(slide, source, 54, 674, 870, 24, { size: 10.5, color: "#7B8797" });
  addText(slide, `${n}/20`, 1190, 674, 68, 22, { size: 11, color: "#7B8797", align: "right" });
}

async function addImage(slide, file, x, y, w, h, alt, fit = "contain") {
  const data = await fs.readFile(file);
  slide.images.add({
    data,
    contentType: "image/png",
    position: { left: x, top: y, width: w, height: h },
    alt,
    fit,
  });
}

function pct(v, digits = 1) {
  return `${(v * 100).toFixed(digits)}%`;
}

function f(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "n/a";
  return Number(v).toFixed(digits);
}

function metric(slide, x, y, w, label, value, detail, color = C.teal) {
  addLine(slide, x, y, w, 4, color);
  addText(slide, label, x, y + 12, w, 22, { size: 14, color: C.muted, bold: true });
  addText(slide, value, x, y + 40, w, 46, { size: 34, bold: true, color: C.ink });
  addText(slide, detail, x, y + 92, w, 42, { size: 15, color: C.muted });
}

function smallMetric(slide, x, y, w, label, value, color = C.teal) {
  addLine(slide, x, y, w, 3, color);
  addText(slide, value, x, y + 10, w, 32, { size: 24, bold: true, color: C.ink });
  addText(slide, label, x, y + 45, w, 40, { size: 13, color: C.muted });
}

function bullet(slide, text, x, y, w, color = C.teal) {
  addLine(slide, x, y + 10, 18, 3, color);
  addText(slide, text, x + 28, y, w - 28, 40, { size: 18, color: C.ink });
}

function nativeTable(slide, x, y, colWidths, rows, opts = {}) {
  const rowH = opts.rowH ?? 48;
  const headerFill = opts.headerFill ?? C.ink;
  const headerColor = opts.headerColor ?? C.white;
  let cy = y;
  const totalW = colWidths.reduce((a, b) => a + b, 0);
  rows.forEach((row, ri) => {
    if (ri === 0) addRect(slide, x, cy, totalW, rowH, headerFill, headerFill);
    else if (ri % 2 === 1) addRect(slide, x, cy, totalW, rowH, "#FFFFFF", "#FFFFFF");
    else addRect(slide, x, cy, totalW, rowH, "#F3F6F9", "#F3F6F9");
    let cx = x;
    row.forEach((cell, ci) => {
      const color = ri === 0 ? headerColor : C.ink;
      const bold = ri === 0 || (opts.boldFirstCol && ci === 0);
      addText(slide, cell, cx + 8, cy + 8, colWidths[ci] - 14, rowH - 12, {
        size: ri === 0 ? (opts.headerSize ?? 15) : (opts.bodySize ?? 14),
        bold,
        color,
      });
      if (ci > 0) addLine(slide, cx, cy, 1, rowH, C.line);
      cx += colWidths[ci];
    });
    addLine(slide, x, cy + rowH - 1, totalW, 1, C.line);
    cy += rowH;
  });
}

function stageStepper(slide, steps, x, y, w) {
  const gap = w / (steps.length - 1);
  addLine(slide, x + 28, y + 32, w - 56, 3, C.line);
  steps.forEach((s, i) => {
    const cx = x + i * gap;
    addRect(slide, cx, y + 8, 54, 54, i === steps.length - 1 ? C.teal : C.white, i === steps.length - 1 ? C.teal : C.line);
    addText(slide, String(i + 1), cx, y + 16, 54, 30, { size: 22, bold: true, color: i === steps.length - 1 ? C.white : C.teal, align: "center" });
    addText(slide, s.title, cx - 46, y + 82, 148, 42, { size: 16, bold: true, align: "center" });
    addText(slide, s.detail, cx - 68, y + 130, 192, 64, { size: 13.5, color: C.muted, align: "center" });
  });
}

function horizontalBar(slide, x, y, w, label, value, max = 1, color = C.teal) {
  addText(slide, label, x, y - 2, 220, 24, { size: 16, bold: true });
  addRect(slide, x + 230, y + 2, w, 18, "#E8EEF4", "#E8EEF4");
  addRect(slide, x + 230, y + 2, Math.max(1, w * value / max), 18, color, color);
  addText(slide, pct(value, 1), x + 240 + w, y - 2, 80, 24, { size: 15, color: C.muted });
}

function confusionNative(slide, x, y, mat) {
  const labels = ["good", "medium", "bad"];
  const cell = 72;
  addText(slide, "Confusion matrix", x, y, 320, 28, { size: 20, bold: true });
  addText(slide, "Predicted", x + 126, y + 34, 170, 22, { size: 14, bold: true, color: C.muted, align: "center" });
  addText(slide, "Actual", x, y + 136, 62, 24, { size: 14, bold: true, color: C.muted });
  labels.forEach((l, j) => addText(slide, l, x + 84 + j * cell, y + 62, cell, 24, { size: 14, bold: true, align: "center" }));
  labels.forEach((l, i) => {
    addText(slide, l, x + 20, y + 92 + i * cell + 20, 64, 24, { size: 14, bold: true });
    mat[i].forEach((v, j) => {
      const diag = i === j;
      addRect(slide, x + 86 + j * cell, y + 92 + i * cell, cell - 3, cell - 3, diag ? C.teal : "#EEF3F7", diag ? C.teal : C.line);
      addText(slide, String(v), x + 86 + j * cell, y + 112 + i * cell, cell - 3, 30, { size: 20, bold: true, color: diag ? C.white : C.ink, align: "center" });
    });
  });
}

function notes(slide, text) {
  slide.speakerNotes.setText(text);
}

function addEcgLegend(slide, x, y) {
  const items = [
    ["Clean", "#172033"],
    ["Noisy", C.red],
    ["Denoised", C.teal],
  ];
  let cx = x;
  items.forEach(([label, color]) => {
    addLine(slide, cx, y + 10, 34, 4, color);
    addText(slide, label, cx + 42, y, 82, 24, { size: 13.5, color: C.muted });
    cx += 132;
  });
}

function caseLabel(slide, c, x, y, w) {
  addText(slide, `${c.class.toUpperCase()} | ${c.noise_kind} | ${c.placement.replace("_", " ")}`, x, y, w, 22, { size: 13, bold: true, color: C.ink });
  addText(slide, `idx ${c.array_index}; pred ${c.pred}`, x, y + 21, w, 20, { size: 11.5, color: C.muted });
}

const deck = Presentation.create();
const slideRecords = [];

async function newSlide(title, claim, bodyFn, note, source) {
  const slide = deck.slides.add({ width: W, height: H });
  addBg(slide);
  addTitle(slide, title, claim);
  await bodyFn(slide);
  notes(slide, note);
  slideRecords.push({ slide, title, source });
  return slide;
}

await fs.mkdir(OUT, { recursive: true });
await fs.mkdir(PREVIEW, { recursive: true });
await fs.mkdir(QA, { recursive: true });

await newSlide(
  "ECG SQI Fusion Update",
  "A controlled PTB SQI dataset plus a denoise-first Uformer gives high three-class quality accuracy without sacrificing waveform recovery.",
  async (s) => {
    addText(s, "Controlled counterfactual SQI, not raw PTB-XL labels.", 58, 158, 720, 72, { size: 30, bold: true });
    addText(s, "Clean PTB-XL sources are filtered first; good / medium / bad samples are then generated with controlled noise placement and morphology damage.", 60, 255, 720, 78, { size: 20, color: C.muted });
    const st2 = catalog.mainline.stage2;
    metric(s, 60, 380, 250, "Test accuracy", f(st2.acc, 5), "good / medium / bad SQI", C.teal);
    metric(s, 365, 380, 250, "Denoise score", f(st2.denoise_score, 3), "denoise quality retained", C.blue);
    metric(s, 670, 380, 250, "SNR gain", `${f(st2.snr_gain, 3)} dB`, "mean test improvement", C.green);
    addLine(s, 1010, 162, 3, 398, C.line);
    addText(s, "Main claim", 1040, 170, 180, 24, { size: 16, bold: true, color: C.muted });
    addText(s, "Detached full-token head reads mature denoising tokens without rewriting the denoiser.", 1040, 205, 190, 138, { size: 20, bold: true });
    addText(s, "Baseline SQI features are shown later only as a comparator.", 1040, 382, 190, 64, { size: 16, color: C.muted });
  },
  "Open with one thesis: the project is no longer just an SQI baseline. We reconstructed a controlled PTB SQI task, then used a denoise-first Uformer representation for classification. The three headline numbers are accuracy, denoise score, and SNR gain.",
  "reports/controls/e311f_ptb_sqi_three_class/summary.json"
);

await newSlide(
  "Why Reconstruct PTB SQI",
  "PTB-XL is a diagnostic ECG source; it is not a direct good / medium / bad SQI label set.",
  async (s) => {
    addLine(s, 92, 190, 1080, 2, C.line);
    const cols = [
      ["PTB-XL source", "diagnostic records", "Good source of clean ECG morphology"],
      ["SQI objective", "quality labels", "Needs visible quality levels and audit targets"],
      ["Controlled task", "counterfactual labels", "Known clean, noisy, masks, and class"],
    ];
    cols.forEach((c, i) => {
      const x = 80 + i * 400;
      addText(s, c[0], x, 155, 300, 30, { size: 22, bold: true });
      addLine(s, x, 202, 260, 4, i === 0 ? C.blue : i === 1 ? C.amber : C.teal);
      addText(s, c[1], x, 222, 280, 42, { size: 28, bold: true, color: i === 0 ? C.blue : i === 1 ? C.amber : C.teal });
      addText(s, c[2], x, 282, 300, 86, { size: 18, color: C.muted });
    });
    bullet(s, "The classifier input remains noisy ECG only.", 110, 455, 480);
    bullet(s, "Clean signal and masks are used for synthesis and audit, not as classifier features.", 110, 512, 720);
    bullet(s, "This makes label quality inspectable instead of relying on hidden clinical SQI labels.", 110, 569, 730);
  },
  "This slide frames the motivation. PTB-XL gives a large diagnostic ECG source, but the SQI task needs labels about signal quality. The counterfactual setup makes quality labels controlled and auditable.",
  "reports/ptbxl_strict_clean_filter_audit.md"
);

await newSlide(
  "Clean-Source Filtering",
  "The source pool is filtered by strict metadata noise rules, then corrected by manual visual exclusion.",
  async (s) => {
    stageStepper(s, [
      { title: "PTB-XL metadata", detail: "21,799 records" },
      { title: "Strict noise reject", detail: "any non-empty baseline drift, static, burst, or electrode issue" },
      { title: "Strict clean", detail: "16,789 records" },
      { title: "Manual exclusion", detail: "2 visually unacceptable ECGs" },
      { title: "Clean pool", detail: "16,787 ECGs" },
    ], 90, 162, 1040);
    addText(s, "Why strict filtering matters", 90, 488, 340, 30, { size: 22, bold: true });
    bullet(s, "Rejects noise annotations from any lead, not only Lead I.", 90, 535, 620);
    bullet(s, "Manual exclusion catches visually bad sources with empty PTB-XL noise metadata.", 90, 586, 780);
  },
  "Walk left to right: total PTB-XL metadata, strict rejection of any noise or electrode annotation, two manual exclusions, and the final clean source pool. The point is source quality, not model training yet.",
  "reports/ptbxl_strict_clean_filter_audit.md"
);

await newSlide(
  "Lead I Segment and Split",
  "Each model input is a 10-second Lead I segment at 125 Hz, split by ECG ID to avoid leakage.",
  async (s) => {
    const seg = catalog.dataset.segment;
    smallMetric(s, 78, 178, 190, "lead", seg.lead, C.teal);
    smallMetric(s, 310, 178, 190, "sample rate", `${seg.sample_rate_hz} Hz`, C.blue);
    smallMetric(s, 542, 178, 190, "duration", `${seg.duration_s} s`, C.green);
    smallMetric(s, 774, 178, 190, "input length", `${seg.samples}`, C.amber);
    addLine(s, 84, 330, 1080, 2, C.line);
    addText(s, "Mainline split", 84, 360, 260, 30, { size: 22, bold: true });
    const split = catalog.dataset.split_counts;
    const total = split.train + split.val + split.test;
    const x = 380, y = 360, w = 760;
    const tw = w * split.train / total;
    const vw = w * split.val / total;
    const tew = w * split.test / total;
    addRect(s, x, y + 20, tw, 44, C.teal, C.teal);
    addRect(s, x + tw, y + 20, vw, 44, C.blue, C.blue);
    addRect(s, x + tw + vw, y + 20, tew, 44, C.amber, C.amber);
    addText(s, `train ${split.train}`, x + 12, y + 30, 180, 24, { size: 15, bold: true, color: C.white });
    addText(s, `val ${split.val}`, x + tw + 12, y + 30, 110, 24, { size: 15, bold: true, color: C.white });
    addText(s, `test ${split.test}`, x + tw + vw + 12, y + 30, 120, 24, { size: 15, bold: true, color: C.white });
    bullet(s, "Flatline segments are excluded before training.", 84, 492, 620);
    bullet(s, "Splitting is by ecg_id, so one ECG cannot appear across train, validation, and test.", 84, 548, 860);
  },
  "Define exactly what enters the model: Lead I, 125 Hz, ten seconds, 1250 samples. The split is by ECG ID, which is important for preventing the same ECG source from leaking across splits.",
  "reports/controls/e311f_ptb_sqi_three_class/summary.json"
);

await newSlide(
  "Counterfactual Triplet Generation",
  "One clean segment becomes a controlled good / medium / bad quality triplet.",
  async (s) => {
    const y = 244;
    addText(s, "Clean Lead I segment", 74, y, 210, 40, { size: 22, bold: true });
    addLine(s, 282, y + 22, 140, 3, C.line);
    addText(s, "Controlled corruption", 430, y - 18, 250, 38, { size: 22, bold: true });
    addText(s, "NSTDB-like noise: em / ma / mix\nPlacement: noncritical, QRS, T-ST, uniform", 430, y + 40, 280, 72, { size: 16, color: C.muted });
    addLine(s, 706, y + 22, 140, 3, C.line);
    const labs = [
      ["good", "11.5-13 dB", "low morphology damage", C.green],
      ["medium", "8.5-10 dB", "moderate damage", C.amber],
      ["bad", "6.5-8 dB", "QRS or beat damaged", C.red],
    ];
    labs.forEach((l, i) => {
      const yy = 150 + i * 128;
      addLine(s, 855, yy + 24, 32, 3, l[3]);
      addText(s, l[0], 900, yy, 120, 28, { size: 24, bold: true, color: l[3] });
      addText(s, `${l[1]}\n${l[2]}`, 900, yy + 36, 260, 56, { size: 17, color: C.muted });
    });
    addLine(s, 1008, 246, 100, 3, C.line);
    addText(s, "Outputs", 1118, 206, 120, 30, { size: 22, bold: true });
    addText(s, "X_clean\nX_noisy\nlocal / critical / QRS / T-ST masks\nlabel CSV", 1118, 246, 160, 112, { size: 16, color: C.muted });
  },
  "The counterfactual idea is central: the same clean source can be corrupted into multiple quality levels. Noise kind, placement, SNR band, and morphology damage create a label with known audit targets.",
  "outputs/experiment/e311_morph_denoise_gap5_7_grid/data/med6p25_badgap7_badcm0p75"
);

await newSlide(
  "Label Rule Contract",
  "Labels combine SNR bands with morphology damage, so the task is not pure SNR classification.",
  async (s) => {
    nativeTable(s, 66, 154, [150, 180, 360, 460], [
      ["Class", "SNR band", "Morphology rule", "Interpretation"],
      ["good", "11.5-13 dB", "low qrs/tst error; high beat_corr", "Signal remains clinically readable after mild corruption."],
      ["medium", "8.5-10 dB", "moderate smooth_morph_score; QRS not severely broken", "Quality is degraded, but diagnostic morphology is still partly recoverable."],
      ["bad", "6.5-8 dB", "high morphology damage, QRS damage, or low beat_corr", "Critical morphology is unreliable or strongly corrupted."],
    ], { rowH: 82, headerSize: 17, bodySize: 16, boldFirstCol: true });
    addText(s, "smooth_morph_score = 0.45*qrs + 0.25*tst + 0.20*(1-beat_corr) + 0.10*max_beat", 86, 500, 1080, 36, { size: 20, bold: true, color: C.teal, align: "center" });
    addText(s, "Clean signals and masks define labels and audit metrics; they are not classifier inputs.", 86, 558, 1080, 32, { size: 18, color: C.muted, align: "center" });
  },
  "This slide is the label contract. Emphasize that SNR provides coarse quality bands, but the morphology score and QRS or beat constraints keep the task from collapsing into a simple SNR shortcut.",
  "reports/controls/e311f_ptb_sqi_three_class/summary.json"
);

await newSlide(
  "Dataset Audit Examples",
  "Representative waveforms show that labels are visually plausible and inspectable.",
  async (s) => {
    addEcgLegend(s, 70, 142);
    const picks = [cases[0], cases[2], cases[5]];
    for (let i = 0; i < picks.length; i += 1) {
      const c = picks[i];
      const x = 64 + i * 405;
      caseLabel(s, c, x, 176, 330);
      await addImage(s, c.figure, x, 220, 350, 104, `ECG ${c.tag}`, "contain");
    }
    addLine(s, 80, 400, 1120, 2, C.line);
    bullet(s, "Labels are checked visually against clean, noisy, and denoised traces.", 96, 438, 720);
    bullet(s, "Class, noise kind, and placement distributions are audited separately.", 96, 496, 720);
    bullet(s, "Boundary statement: this is a synthetic controlled SQI task, not direct clinical SQI annotation.", 96, 554, 890, C.amber);
  },
  "Use this slide as proof that the label process is inspectable. The waveforms are redrawn from the mainline NPZ output. Reinforce the limitation: synthetic controlled labels are useful, but they are not the same thing as a direct real-world clinical label set.",
  "outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/test_denoise_outputs.npz"
);

await newSlide(
  "Model Task Definition",
  "The model receives noisy ECG only and returns both denoised ECG and SQI class.",
  async (s) => {
    addText(s, "Input", 110, 215, 170, 30, { size: 24, bold: true, color: C.muted });
    addText(s, "Noisy ECG", 110, 260, 220, 38, { size: 30, bold: true });
    addLine(s, 330, 278, 245, 3, C.line);
    addText(s, "Denoise-first Uformer", 590, 244, 320, 36, { size: 28, bold: true, color: C.teal });
    addText(s, "learn corruption location and waveform recovery", 590, 292, 320, 50, { size: 17, color: C.muted });
    addLine(s, 918, 278, 195, 3, C.line);
    addText(s, "Outputs", 1128, 215, 180, 30, { size: 24, bold: true, color: C.muted });
    addText(s, "Denoised ECG\nSQI class", 1128, 260, 190, 72, { size: 27, bold: true });
    addLine(s, 100, 430, 1080, 2, C.line);
    bullet(s, "No clean ECG, mask, morphology score, or label metadata is used as classifier input.", 120, 475, 850);
    bullet(s, "The classifier reads representation tokens learned by denoising.", 120, 532, 720);
  },
  "Define the supervised task cleanly. The only runtime input is noisy ECG. Denoising is the representation learning objective, and SQI classification reads that representation.",
  "reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json"
);

await newSlide(
  "Why Denoise First",
  "Quality classification improves when the representation first learns where corruption is and how to remove it.",
  async (s) => {
    const xs = [88, 350, 612, 874];
    const titles = ["Corruption", "Morphology", "Representation", "SQI decision"];
    const details = [
      "noise placement and local damage",
      "QRS and T/ST structure",
      "tokens with waveform context",
      "good / medium / bad",
    ];
    xs.forEach((x, i) => {
      addLine(s, x, 228, 180, 5, i === 0 ? C.red : i === 1 ? C.amber : i === 2 ? C.blue : C.teal);
      addText(s, titles[i], x, 250, 190, 30, { size: 22, bold: true });
      addText(s, details[i], x, 296, 192, 76, { size: 17, color: C.muted });
      if (i < xs.length - 1) addLine(s, x + 196, 276, 56, 3, C.line);
    });
    addLine(s, 90, 450, 1060, 2, C.line);
    metric(s, 120, 490, 245, "Stage 1 D-score", f(catalog.mainline.stage1.denoise_score, 3), "denoiser pretrain", C.blue);
    metric(s, 450, 490, 245, "Stage 2 D-score", f(catalog.mainline.stage2.denoise_score, 3), "classifier attached", C.teal);
    metric(s, 780, 490, 245, "MSE ratio", f(catalog.mainline.stage2.mse_ratio, 4), "lower is better", C.green);
  },
  "The design rationale is not simply to add another output head. Denoising forces the representation to learn local corruption and waveform structure. Stage 2 then classifies using that representation while preserving denoise quality.",
  "reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json"
);

await newSlide(
  "Uformer Architecture",
  "Local Conv1D detail, hierarchical Transformer context, U-shaped reconstruction, and detached full-token classification work together.",
  async (s) => {
    const lanes = [
      ["Local stem", "Conv1D captures QRS and T/ST local shape", C.teal],
      ["Encoder", "Hierarchical Transformer captures long context", C.blue],
      ["Decoder", "U-shaped skips restore waveform details", C.green],
      ["SQI head", "Detached full tokens feed a classifier", C.amber],
    ];
    lanes.forEach((l, i) => {
      const y = 165 + i * 104;
      addLine(s, 92, y, 1060, 2, C.line2);
      addLine(s, 92, y + 35, 120, 4, l[2]);
      addText(s, l[0], 230, y + 16, 210, 28, { size: 22, bold: true });
      addText(s, l[1], 470, y + 15, 600, 34, { size: 18, color: C.muted });
    });
    addLine(s, 250, 278, 0, 0, C.line);
    addText(s, "residual denoising: denoise = noisy - 0.9 * noise_hat", 240, 580, 620, 32, { size: 20, bold: true, color: C.teal });
    addText(s, "detach prevents CE from rewriting the denoiser", 780, 580, 360, 32, { size: 20, bold: true, color: C.amber });
  },
  "Read the architecture as four lanes rather than a pile of boxes: local stem, Transformer encoder, U-shaped decoder, and detached SQI head. The key mechanism is that the classifier reads tokens but cross-entropy does not damage the denoising pathway.",
  "reports/experiment_archive/e311_lineage_2026_06_02/code/uformer_king_ablation_experiment_reference.py"
);

await newSlide(
  "Stage 1 / Stage 2 Training",
  "Stage 1 learns denoising; Stage 2 adds the detached SQI head while keeping denoise quality stable.",
  async (s) => {
    addLine(s, 86, 170, 1080, 2, C.line);
    addText(s, "Stage 1", 90, 196, 170, 30, { size: 24, bold: true, color: C.blue });
    addText(s, "Denoiser pretrain\nlambda_den = 1.0, lambda_cls = 0.0\nbest epoch 10", 90, 238, 310, 90, { size: 17, color: C.muted });
    addLine(s, 430, 240, 170, 3, C.line);
    addText(s, "Stage 2", 620, 196, 170, 30, { size: 24, bold: true, color: C.teal });
    addText(s, "Detached classifier head\nlambda_den = 0.5, lambda_cls = 18.0\nbest epoch 8", 620, 238, 330, 90, { size: 17, color: C.muted });
    await addImage(s, manifest.training_curves, 78, 365, 1100, 235, "Stage 1 and Stage 2 training curves", "contain");
  },
  "Explain the two-stage training protocol. Stage 1 is pure denoising. Stage 2 loads the best denoiser, attaches the detached full-token classifier, and retains a denoise loss so the representation does not drift.",
  "outputs/mainline/e311_uformer_full_tokens_detach_seed0/train_log.json"
);

await newSlide(
  "Main Test Results",
  "The mainline is accurate across all classes and still improves waveform quality.",
  async (s) => {
    const st2 = catalog.mainline.stage2;
    metric(s, 72, 150, 190, "Accuracy", f(st2.acc, 5), "test set", C.teal);
    metric(s, 300, 150, 190, "D-score", f(st2.denoise_score, 3), "waveform recovery", C.blue);
    metric(s, 528, 150, 190, "SNR gain", `${f(st2.snr_gain, 2)} dB`, "mean improvement", C.green);
    confusionNative(s, 790, 138, st2.confusion_3x3);
    addText(s, "Class recall", 82, 382, 240, 28, { size: 22, bold: true });
    const rec = st2.recall_good_medium_bad;
    horizontalBar(s, 86, 432, 360, "good", rec[0], 1, C.green);
    horizontalBar(s, 86, 482, 360, "medium", rec[1], 1, C.amber);
    horizontalBar(s, 86, 532, 360, "bad", rec[2], 1, C.red);
    addText(s, "Denoise reductions", 790, 420, 240, 28, { size: 22, bold: true });
    addText(s, `local MAE ${pct(st2.local_mae_reduction, 1)}\ncritical MAE ${pct(st2.critical_mae_reduction, 1)}\nQRS MAE ${pct(st2.qrs_mae_reduction, 1)}\nT-ST MAE ${pct(st2.tst_mae_reduction, 1)}`, 792, 464, 360, 112, { size: 19, color: C.muted });
  },
  "Present classification and denoising together. Accuracy is high, class recalls are balanced, and denoising metrics improve local, critical, QRS, and T-ST errors.",
  "reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json"
);

await newSlide(
  "Denoise Evidence Gallery",
  "Six redrawn test cases show clean, noisy, and denoised waveforms across quality classes and placements.",
  async (s) => {
    addEcgLegend(s, 72, 138);
    const picks = cases.slice(0, 6);
    for (let i = 0; i < picks.length; i += 1) {
      const row = Math.floor(i / 3);
      const col = i % 3;
      const x = 54 + col * 410;
      const y = 178 + row * 220;
      caseLabel(s, picks[i], x, y, 340);
      await addImage(s, picks[i].figure, x, y + 44, 360, 105, `ECG ${picks[i].tag}`, "contain");
    }
  },
  "These six cases are not screenshots from the old gallery. They are redrawn from the mainline NPZ arrays. Use them to show the model recovers waveform structure in good, medium, and bad examples.",
  "outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/test_denoise_outputs.npz"
);

await newSlide(
  "Harder Denoise Cases and Boundaries",
  "The denoiser improves readable structure, but hard morphology damage remains the honest boundary.",
  async (s) => {
    addEcgLegend(s, 72, 138);
    const picks = cases.slice(6, 9);
    for (let i = 0; i < picks.length; i += 1) {
      const x = 86 + i * 390;
      caseLabel(s, picks[i], x, 178, 330);
      await addImage(s, picks[i].figure, x, 225, 345, 102, `ECG ${picks[i].tag}`, "contain");
    }
    addLine(s, 88, 420, 1080, 2, C.line);
    bullet(s, "Bad cases often still recover rhythm and QRS timing, but fine morphology can remain imperfect.", 108, 462, 900, C.red);
    bullet(s, "This is why denoise metrics stay in the story; accuracy alone would hide waveform quality.", 108, 520, 900);
    bullet(s, "External real-data validation should be read as a domain-shift sanity check, not proof of clinical deployment.", 108, 578, 930, C.amber);
  },
  "This slide adds nuance. The model improves structure in hard cases, but the deck should not overclaim clinical denoising. Keep the limitation visible.",
  "outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/test_denoise_outputs.npz"
);

await newSlide(
  "Ablation Findings",
  "The mechanism evidence supports full-token detached classification over shortcuts or joint CE backprop.",
  async (s) => {
    const a = catalog.ablation.selected;
    nativeTable(s, 58, 150, [260, 170, 170, 520], [
      ["Variant", "Acc", "D-score", "Takeaway"],
      ["detach full tokens", f(a.detach_full_tokens.test_acc, 4), f(a.detach_full_tokens.denoise_score, 3), "Strong classifier while preserving denoising."],
      ["residual summary only", f(a.residual_summary_only.test_acc, 4), f(a.residual_summary_only.denoise_score, 3), "Classification collapses; not a simple residual/SNR shortcut."],
      ["CE backprop full tokens", f(a.ce_backprop_full_tokens.test_acc, 4), f(a.ce_backprop_full_tokens.denoise_score, 3), "Accuracy remains high, but denoising collapses."],
      ["no skip", f(a.no_skip.test_acc, 4), f(a.no_skip.denoise_score, 3), "Removing U-shaped detail recovery hurts both quality and accuracy."],
      ["no Transformer", f(a.no_transformer.test_acc, 4), f(a.no_transformer.denoise_score, 3), "Long-context modeling contributes to the final margin."],
      ["patch stem", f(a.patch_stem.test_acc, 4), f(a.patch_stem.denoise_score, 3), "Local Conv1D stem is better for ECG morphology."],
    ], { rowH: 63, headerSize: 16, bodySize: 14.5, boldFirstCol: true });
  },
  "Do not read every row. The important patterns are: residual summary is not enough for classification, CE backprop damages denoising, and removing architectural pieces produces interpretable degradation.",
  "reports/experiment_archive/e311_lineage_2026_06_02/metrics/uformer_king_ablation_summary_snapshot.jsonl"
);

await newSlide(
  "Experiment Storyline",
  "The work progressed from baseline features to Transformer representation learning, then to a denoise-first detached Uformer.",
  async (s) => {
    const story = [
      ["SQI baseline", `${f(catalog.baseline.svm.acc, 3)} SVM\n${f(catalog.baseline.mlp.acc, 3)} MLP`, "Seven handcrafted SQI features are useful but insufficient.", C.amber],
      ["Transformer re-entry", `${f(catalog.lineage.transformer_reentry.best_acc.test_acc, 3)} best`, "Adapter variants improved classification but denoise quality stayed lower.", C.blue],
      ["Uformer mainline", `${f(catalog.mainline.stage2.acc, 3)} acc\n${f(catalog.mainline.stage2.denoise_score, 3)} D`, "Detached denoise tokens carry the main result.", C.teal],
      ["External sanity check", `${f(catalog.external.butqdb_probe.best_acc, 3)} BUT probe\nAUROC ${f(catalog.external.cinc2017_probe.best_auroc, 3)}`, "Representation transfers, but zero-shot calibration is unstable.", C.red],
    ];
    story.forEach((it, i) => {
      const x = 70 + i * 300;
      addLine(s, x, 202, 220, 5, it[3]);
      addText(s, it[0], x, 230, 230, 30, { size: 21, bold: true });
      addText(s, it[1], x, 282, 230, 66, { size: 25, bold: true, color: it[3] });
      addText(s, it[2], x, 374, 235, 115, { size: 16, color: C.muted });
      if (i < story.length - 1) addLine(s, x + 232, 306, 58, 3, C.line);
    });
    addLine(s, 90, 548, 1080, 2, C.line);
    addText(s, "Conclusion: the contribution is the combination of a controlled PTB SQI construction and a detached denoise-first Transformer representation.", 110, 585, 1040, 44, { size: 21, bold: true, align: "center" });
  },
  "Use this as the main-deck close. It acknowledges the baseline, shows the experimental path, states the Uformer result, and keeps external validation honest.",
  "reports/experiment_archive/e311_lineage_2026_06_02/registry.md"
);

await newSlide(
  "Backup: Label Fields",
  "The label CSV contains synthesis and audit fields; these are not classifier features.",
  async (s) => {
    nativeTable(s, 60, 144, [210, 260, 760], [
      ["Field", "Role", "Meaning"],
      ["y_class", "target", "Three-class SQI label: good, medium, or bad."],
      ["label_subtype", "audit", "Rule subtype used during counterfactual generation."],
      ["measured_snr_db", "audit", "Measured noisy-vs-clean SNR after corruption."],
      ["noise_kind", "synthesis", "Noise track family such as em, ma, or mix."],
      ["placement", "synthesis", "Where corruption is placed: noncritical, QRS, T-ST, or uniform."],
      ["qrs_nprd / tst_nprd", "morphology", "Normalized morphology damage around QRS and T-ST regions."],
      ["beat_corr / max_beat", "morphology", "Beat-level correlation and worst-beat damage terms."],
    ], { rowH: 58, headerSize: 15, bodySize: 14.5, boldFirstCol: true });
  },
  "Use this only if someone asks what the label CSV contains. The key statement is that these fields define labels and audit behavior, but they are not given to the classifier.",
  "reports/controls/e311f_ptb_sqi_three_class/summary.json"
);

await newSlide(
  "Backup: Full Ablation Table",
  "Detailed mechanism ablations separate representation choice, detach policy, and denoiser architecture.",
  async (s) => {
    const rows = [["Variant", "Acc", "D-score", "SNR gain", "MSE ratio"]];
    const selected = catalog.ablation.selected;
    [
      ["detach full tokens", selected.detach_full_tokens],
      ["detach bottleneck", selected.detach_bottleneck_only],
      ["detach summary", selected.detach_summary_only],
      ["residual summary", selected.residual_summary_only],
      ["freeze full tokens", selected.freeze_full_tokens],
      ["CE backprop", selected.ce_backprop_full_tokens],
      ["no skip", selected.no_skip],
      ["no Transformer", selected.no_transformer],
      ["patch stem", selected.patch_stem],
      ["morph clean gdm", selected.morph_clean_gdm],
      ["morph soft identity", selected.morph_soft_identity],
    ].forEach(([name, r]) => rows.push([name, f(r.test_acc, 4), f(r.denoise_score, 3), f(r.snr_gain, 2), f(r.mse_ratio, 4)]));
    nativeTable(s, 58, 136, [300, 130, 150, 150, 160], rows, { rowH: 43, headerSize: 14, bodySize: 13.3, boldFirstCol: true });
  },
  "This backup table contains the fuller mechanism ablation set. It is intentionally compact but still editable.",
  "reports/experiment_archive/e311_lineage_2026_06_02/metrics/uformer_king_ablation_summary_snapshot.jsonl"
);

await newSlide(
  "Backup: External Benchmark Details",
  "Frozen probes show transfer signal; direct zero-shot thresholds are still a domain-shift limitation.",
  async (s) => {
    const ex = catalog.external;
    nativeTable(s, 62, 154, [210, 240, 260, 430], [
      ["Dataset", "Protocol", "Best signal", "Interpretation"],
      ["BUT QDB", "frozen probe", `${f(ex.butqdb_probe.best_acc, 3)} acc; ${f(ex.butqdb_probe.best_balanced_acc, 3)} bal acc`, "Full-token probe is strong on good/medium; no bad support in test split."],
      ["CinC2017", "frozen probe", `${f(ex.cinc2017_probe.best_auroc, 3)} AUROC; ${f(ex.cinc2017_probe.best_auprc, 3)} AUPRC`, "Useful noisy-rejection ranking under strong imbalance."],
      ["BUT QDB", "zero-shot", `${f(ex.butqdb_zero_shot.calibrated_test_acc, 3)} calibrated acc`, "Direct thresholds do not transfer cleanly."],
      ["CinC2017", "zero-shot", `${f(ex.cinc2017_zero_shot.raw_auroc, 3)} AUROC`, "Ranking transfers better than calibrated operating point."],
      ["Runtime", "GPU inference", `${f(ex.cinc2017_zero_shot.runtime_latency_ms_per_window, 3)} ms/window`, "Throughput is practical; validation remains the bottleneck."],
    ], { rowH: 72, headerSize: 15, bodySize: 14.5, boldFirstCol: true });
  },
  "This is the honest external validation backup. Frozen probes suggest the representation is useful outside the synthetic task, while zero-shot calibration remains unstable under domain shift.",
  "reports/external_benchmarks/e311_realdata_2026_06_02/README.md"
);

await newSlide(
  "Backup: Source and Artifact Index",
  "Every plotted claim maps back to an external library artifact or read-only repository source.",
  async (s) => {
    nativeTable(s, 58, 138, [310, 770], [
      ["Topic", "Source"],
      ["Clean source audit", "reports/ptbxl_strict_clean_filter_audit.md"],
      ["Baseline and split", "reports/controls/e311f_ptb_sqi_three_class/summary.json"],
      ["Mainline metrics", "reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json"],
      ["Uformer ablations", "reports/experiment_archive/e311_lineage_2026_06_02/metrics/uformer_king_ablation_summary_snapshot.jsonl"],
      ["ECG examples", "outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/test_denoise_outputs.npz"],
      ["External benchmark", "reports/external_benchmarks/e311_realdata_2026_06_02/README.md"],
      ["Editable deck library", "E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work_v3/library/"],
    ], { rowH: 61, headerSize: 15, bodySize: 13.5, boldFirstCol: true });
  },
  "This backup makes the deck maintainable. The user can update metrics from the external library or trace claims back to the repository artifacts without modifying the repository.",
  "E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work_v3/library/sources.yml"
);

slideRecords.forEach(({ slide, source }, i) => addFooter(slide, i + 1, source ? `Source: ${source}` : undefined));

const pptx = await PresentationFile.exportPptx(deck);
const pptxPath = `${OUT}/ecg_sqi_fusion_ptb_uformer_update_v3_editable.pptx`;
await fs.writeFile(pptxPath, Buffer.from(pptx.data));

for (let i = 0; i < slideRecords.length; i += 1) {
  const png = await slideRecords[i].slide.export({ format: "png" });
  await fs.writeFile(path.join(PREVIEW, `slide_${String(i + 1).padStart(2, "0")}.png`), Buffer.from(await png.arrayBuffer()));
}

const deckManifest = {
  generated_at: new Date().toISOString(),
  pptx: pptxPath,
  slide_count: slideRecords.length,
  slides: slideRecords.map((s, i) => ({ index: i + 1, title: s.title, source: s.source })),
  library_manifest: `${LIB}/library_manifest.json`,
  editability_policy: "No full-slide raster backgrounds; images are limited to ECG cases and training/visual evidence.",
};
await fs.writeFile(`${OUT}/deck_manifest.json`, JSON.stringify(deckManifest, null, 2), "utf8");
console.log(JSON.stringify(deckManifest, null, 2));
