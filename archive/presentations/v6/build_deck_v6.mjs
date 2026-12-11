import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "file:///C:/Users/ROG/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";

const W = 1280;
const H = 720;
const WORK = "E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work_v6";
const OUT = `${WORK}/output`;
const PREVIEW = `${WORK}/preview`;
const QA = `${WORK}/qa`;
const LIB = `${WORK}/library`;
const assets = JSON.parse(await fs.readFile(`${LIB}/body_asset_manifest.json`, "utf8"));
const catalog = JSON.parse(await fs.readFile(`${LIB}/data/metrics_catalog.json`, "utf8"));

const C = {
  bg: "#F7F9FB",
  ink: "#142033",
  muted: "#5F6F83",
  line: "#D9E3EC",
  teal: "#117D80",
  blue: "#2D6CDF",
  green: "#20805A",
  amber: "#B87900",
  red: "#C84B3A",
  white: "#FFFFFF",
  dark: "#142033",
};

function tf() { return { color: C.white, transparency: 100 }; }
function tl() { return { color: C.white, transparency: 100 }; }

function styleText(t, opts = {}) {
  try { t.typeface = "Arial"; } catch {}
  try { t.fontSize = opts.size ?? 18; } catch {}
  try { t.bold = opts.bold ?? false; } catch {}
  try { t.color = opts.color ?? C.ink; } catch {}
  try { t.alignment = opts.align ?? "left"; } catch {}
  try { t.verticalAlignment = opts.valign ?? "top"; } catch {}
  try { t.wrap = true; } catch {}
  try { t.insets = opts.insets ?? { top: 3, right: 5, bottom: 3, left: 5 }; } catch {}
}

function addShape(slide, geometry, x, y, w, h, fill = tf(), line = tl()) {
  return slide.shapes.add({ geometry, position: { left: x, top: y, width: w, height: h }, fill, line });
}

function addText(slide, text, x, y, w, h, opts = {}) {
  const sh = addShape(slide, "textbox", x, y, w, h, tf(), tl());
  sh.text.set(String(text));
  styleText(sh.text, opts);
  return sh;
}

function addRect(slide, x, y, w, h, color, lineColor = color) {
  return slide.shapes.add({ geometry: "rect", position: { left: x, top: y, width: w, height: h }, fill: color, line: { color: lineColor } });
}

function addLine(slide, x, y, w, h = 2, color = C.line) {
  return addRect(slide, x, y, w, h, color, color);
}

function addBg(slide) {
  addRect(slide, 0, 0, W, H, C.bg, C.bg);
  addRect(slide, 0, 0, W, 8, C.teal, C.teal);
}

function addTitle(slide, title, claim) {
  addText(slide, title, 52, 34, 760, 38, { size: 28, bold: true });
  addText(slide, claim, 54, 82, 1040, 40, { size: 17.5, color: C.muted });
}

function addFooter(slide, n, source) {
  addText(slide, `Source: ${source}`, 54, 674, 900, 22, { size: 10.5, color: "#7A8797" });
  addText(slide, `${n}/20`, 1190, 674, 68, 22, { size: 11, color: "#7A8797", align: "right" });
}

async function addImage(slide, file, x, y, w, h, alt, fit = "contain") {
  const data = await fs.readFile(file);
  slide.images.add({ data, contentType: "image/png", position: { left: x, top: y, width: w, height: h }, alt, fit });
}

function f(x, digits = 3) {
  if (x === null || x === undefined || Number.isNaN(Number(x))) return "n/a";
  return Number(x).toFixed(digits);
}

function metric(slide, x, y, w, label, value, detail, color) {
  addLine(slide, x, y, w, 4, color);
  addText(slide, label, x, y + 12, w, 22, { size: 14, color: C.muted, bold: true });
  addText(slide, value, x, y + 40, w, 42, { size: 31, color: C.ink, bold: true });
  addText(slide, detail, x, y + 88, w, 38, { size: 14, color: C.muted });
}

function bullet(slide, text, x, y, w, color = C.teal) {
  addLine(slide, x, y + 11, 18, 3, color);
  addText(slide, text, x + 28, y, w - 28, 40, { size: 17, color: C.ink });
}

async function imageSlide(deck, title, claim, key, note, source, options = {}) {
  const slide = deck.slides.add({ width: W, height: H });
  addBg(slide);
  addTitle(slide, title, claim);
  const frame = options.frame ?? { x: 34, y: 130, w: 1212, h: 535 };
  await addImage(slide, assets[key], frame.x, frame.y, frame.w, frame.h, title, "contain");
  slide.speakerNotes.setText(note);
  slides.push({ slide, title, source });
  return slide;
}

function nativeTable(slide, x, y, colWidths, rows, opts = {}) {
  const rowH = opts.rowH ?? 46;
  const totalW = colWidths.reduce((a, b) => a + b, 0);
  let cy = y;
  rows.forEach((row, ri) => {
    addRect(slide, x, cy, totalW, rowH, ri === 0 ? C.dark : (ri % 2 ? "#FFFFFF" : "#EEF3F7"), ri === 0 ? C.dark : C.line);
    let cx = x;
    row.forEach((cell, ci) => {
      addText(slide, cell, cx + 8, cy + 8, colWidths[ci] - 14, rowH - 10, {
        size: ri === 0 ? (opts.headerSize ?? 14) : (opts.bodySize ?? 13.5),
        bold: ri === 0 || (opts.boldFirstCol && ci === 0),
        color: ri === 0 ? C.white : C.ink,
      });
      if (ci > 0) addLine(slide, cx, cy, 1, rowH, C.line);
      cx += colWidths[ci];
    });
    cy += rowH;
  });
}

await fs.mkdir(OUT, { recursive: true });
await fs.mkdir(PREVIEW, { recursive: true });
await fs.mkdir(QA, { recursive: true });

const deck = Presentation.create();
const slides = [];

{
  const slide = deck.slides.add({ width: W, height: H });
  addBg(slide);
  addText(slide, "ECG SQI Fusion Update", 54, 44, 760, 42, { size: 31, bold: true });
  addText(slide, "Controlled PTB SQI construction + denoise-first Uformer evidence", 56, 94, 920, 38, { size: 20, color: C.muted });
  addText(slide, "This version is diagram-first: the story is built around dataset flow, model mechanism, denoise evidence, and experiment conclusions.", 58, 174, 760, 90, { size: 24, bold: true });
  const st = catalog.mainline.stage2;
  metric(slide, 62, 342, 250, "Test accuracy", f(st.acc, 5), "good / medium / bad SQI", C.teal);
  metric(slide, 372, 342, 250, "Denoise score", f(st.denoise_score, 3), "waveform recovery retained", C.blue);
  metric(slide, 682, 342, 250, "SNR gain", `${f(st.snr_gain, 2)} dB`, "mean test improvement", C.green);
  addLine(slide, 1010, 154, 3, 430, C.line);
  addText(slide, "Main claim", 1040, 174, 190, 24, { size: 15, bold: true, color: C.muted });
  addText(slide, "The classifier works because it reads mature denoising tokens, not because it sees clean signals, masks, or a simple residual shortcut.", 1040, 212, 190, 210, { size: 20, bold: true });
  addText(slide, "Old SQI baseline stays as a comparator, not the main story.", 1040, 462, 190, 60, { size: 16, color: C.muted });
  slide.speakerNotes.setText("Open with the corrected story: this update is about dataset reconstruction and a denoise-first Transformer mechanism. The headline metrics are the anchor, but the rest of the deck should show how the dataset and model produce those numbers.");
  slides.push({ slide, title: "Cover", source: "reports/controls/e311f_ptb_sqi_three_class/summary.json" });
}

await imageSlide(deck, "PTB SQI Dataset Construction", "The dataset is built as a controlled benchmark, not read directly from PTB-XL SQI labels.", "dataset_pipeline", "Walk through the pipeline visually: strict clean source filtering, manual visual pass, Lead I segment construction, and counterfactual good / medium / bad triplets. Emphasize split by ECG ID.", "reports/ptbxl_strict_clean_filter_audit.md");
await imageSlide(deck, "Counterfactual Triplet Generation", "One clean segment becomes three quality levels through controlled noise and morphology damage.", "triplet_generation", "The key idea is counterfactual construction. The same source can become good, medium, or bad under controlled corruption, and outputs include clean, noisy, masks, and labels.", "outputs/experiment/e311_morph_denoise_gap5_7_grid/data/med6p25_badgap7_badcm0p75");
await imageSlide(deck, "Label Rules", "SNR bands define coarse quality, while morphology constraints prevent pure SNR shortcut labels.", "label_rules_ladder", "Use the ladder to explain the label contract. Good is low damage, medium is recoverable degradation, bad is critical morphology failure.", "reports/controls/e311f_ptb_sqi_three_class/summary.json");
await imageSlide(deck, "Task Definition", "The classifier receives noisy ECG only; clean signals and masks stay outside the classifier input.", "task_definition", "This slide prevents misunderstanding. Clean ECG and masks are for synthesis and audit only. Runtime input is noisy ECG, and outputs are denoised ECG plus SQI class.", "reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json");
await imageSlide(deck, "Uformer Architecture", "The model is a denoise-first signal-flow system with a detached SQI readout.", "uformer_architecture", "Use this cleaner schematic to explain the model without overloading the audience with implementation boxes. Read left to right: noisy Lead I enters the local Conv1D stem, Transformer tokens capture context, the U-shaped decoder reconstructs the waveform, residual denoising produces the denoised ECG, and the detached full-token SQI head reads the representation without rewriting the denoiser.", "reports/experiment_archive/e311_lineage_2026_06_02/code/uformer_king_ablation_experiment_reference.py");
await imageSlide(deck, "Two-Stage Training Evidence", "Stage 1 learns denoising; Stage 2 adds classification while keeping denoise quality alive.", "training_flow", "Stage 1 optimizes denoise only. Stage 2 loads the best denoiser, attaches the detached classifier, and keeps a denoise loss. The three curve panels show denoise score, SNR gain, and validation accuracy or recall by epoch.", "outputs/mainline/e311_uformer_full_tokens_detach_seed0/train_log.json");
await imageSlide(deck, "Main Results Figure", "The mainline is accurate across classes and improves morphology-aware waveform metrics.", "results_dashboard", "Use this as the main experimental result figure. It combines confusion matrix, class-wise SNR, region-wise error reduction, and morphology preservation rather than only KPI cards.", "reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json");
await imageSlide(deck, "Baseline vs Uformer", "Seven traditional SQI features are useful controls but far below the denoise-first Uformer.", "baseline_comparison", "This slide answers why the Transformer work matters after the baseline. The baseline is not wrong, but its feature space cannot match the controlled task as well as denoising representation tokens.", "reports/controls/e311f_ptb_sqi_three_class/summary.json");
await imageSlide(deck, "ECG Evidence Figure I", "Representative cases include waveform overlay, residual error, and per-case label metadata.", "denoise_gallery_01", "These cases are redrawn from the mainline test arrays. Each row has a 10-second Lead I overlay, residual error trace, measured SNR, predicted SNR, MSE ratio, and morphology metadata.", "outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/test_denoise_outputs.npz", { frame: { x: 28, y: 126, w: 1224, h: 555 } });
await imageSlide(deck, "ECG Evidence Figure II", "Harder medium and bad cases show QRS/T-ST overlap and morphology-aware denoising.", "denoise_gallery_02", "Use this slide to discuss difficult placements. The residual panels and QRS/T-ST metadata make the examples more interpretable than a simple waveform gallery.", "outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/test_denoise_outputs.npz", { frame: { x: 28, y: 126, w: 1224, h: 555 } });
await imageSlide(deck, "Stage 1 vs Stage 2 Evidence", "The classifier stage keeps denoising intact instead of turning the model into a pure classifier.", "stage1_stage2_compare", "Compare Stage 1 and Stage 2 on the same test windows. The right-side bars show per-case SNR gain, MSE ratio, and predicted SNR, so the visual claim is backed by numbers.", "outputs/mainline/e311_uformer_full_tokens_detach_seed0/stage1_denoiser_pretrain/denoise_eval/test_denoise_outputs.npz", { frame: { x: 28, y: 126, w: 1224, h: 555 } });
await imageSlide(deck, "Mechanism Ablation Figure", "Failures are informative: shortcut features collapse classification, while joint CE damages denoising.", "ablation_story", "The ablation plot places each variant on the accuracy versus denoise score plane. The detached full-token model occupies the target region; CE backprop shows the classifier-only failure mode.", "reports/experiment_archive/e311_lineage_2026_06_02/metrics/uformer_king_ablation_summary_snapshot.jsonl");
await imageSlide(deck, "Experiment Lineage", "The research path moves from handcrafted SQI features to denoise-first Transformer representations.", "lineage_chart", "Use this as the narrative close for experiments: baseline, Transformer re-entry, Uformer mainline, and external sanity check. The conclusion is the controlled dataset plus detached denoise-first representation.", "reports/experiment_archive/e311_lineage_2026_06_02/registry.md");
await imageSlide(deck, "External Check and Limitation", "Frozen probes show transfer signal, but zero-shot thresholds remain a domain-shift limitation.", "external_check", "Keep this honest. External results are useful as a sanity check and limitation, not as a deployment claim. Frozen probes are stronger than direct zero-shot calibration.", "reports/external_benchmarks/e311_realdata_2026_06_02/README.md");

{
  const slide = deck.slides.add({ width: W, height: H });
  addBg(slide);
  addTitle(slide, "Conclusion: What This Update Contributes", "The strongest story is dataset control + denoise-first detached representation + mechanism evidence.");
  bullet(slide, "Dataset contribution: PTB-XL clean sources are converted into an auditable good / medium / bad SQI benchmark.", 110, 190, 970, C.teal);
  bullet(slide, "Model contribution: Uformer learns waveform recovery first, then classifies from detached representation tokens.", 110, 292, 970, C.blue);
  bullet(slide, "Experiment contribution: ablations show the result is not a simple residual/SNR shortcut and not a CE-only classifier.", 110, 394, 970, C.amber);
  bullet(slide, "Boundary: external real-data checks are promising as frozen probes, but threshold calibration still needs domain-specific validation.", 110, 496, 970, C.red);
  slide.speakerNotes.setText("Use this as the final speaking slide before backup. It restates the project contribution in four precise claims, including the limitation.");
  slides.push({ slide, title: "Conclusion", source: "reports/experiment_archive/e311_lineage_2026_06_02/registry.md" });
}

{
  const slide = deck.slides.add({ width: W, height: H });
  addBg(slide);
  addTitle(slide, "Backup: Dataset Details", "Detailed construction values for questions about source filtering and splits.");
  nativeTable(slide, 74, 148, [300, 850], [
    ["Item", "Value"],
    ["PTB-XL total", "21,799 records"],
    ["Strict clean source", "16,789 records after rejecting any noise or electrode metadata"],
    ["Manual visual exclusion", "2 visually unacceptable ECGs removed"],
    ["Final clean source pool", "16,787 ECGs"],
    ["Segment", "Lead I, 10 seconds, 125 Hz, 1250 samples"],
    ["Mainline split", "train 10,935 / val 2,184 / test 2,202 by ecg_id"],
    ["Counterfactual outputs", "X_clean, X_noisy, local mask, critical mask, QRS mask, T-ST mask, label CSV"],
  ], { rowH: 58, headerSize: 15, bodySize: 14.5, boldFirstCol: true });
  slide.speakerNotes.setText("Backup for dataset construction details. Keep the explanation short and point back to the main pipeline slides.");
  slides.push({ slide, title: "Backup Dataset Details", source: "reports/ptbxl_strict_clean_filter_audit.md" });
}

{
  const slide = deck.slides.add({ width: W, height: H });
  addBg(slide);
  addTitle(slide, "Backup: Label Fields", "Label CSV fields are used for synthesis and audit, not as classifier inputs.");
  nativeTable(slide, 60, 142, [210, 270, 770], [
    ["Field", "Role", "Meaning"],
    ["y_class", "target", "Three-class SQI label: good, medium, bad."],
    ["label_subtype", "audit", "Rule subtype used during counterfactual generation."],
    ["measured_snr_db", "audit", "Measured noisy-vs-clean SNR after corruption."],
    ["noise_kind", "synthesis", "Noise family: em, ma, or mix."],
    ["placement", "synthesis", "Corruption placement: noncritical, QRS, T-ST, or uniform."],
    ["qrs_nprd / tst_nprd", "morphology", "Normalized morphology damage around QRS and T-ST regions."],
    ["beat_corr / max_beat", "morphology", "Beat-level correlation and worst-beat damage terms."],
  ], { rowH: 56, headerSize: 15, bodySize: 14.2, boldFirstCol: true });
  slide.speakerNotes.setText("Use this only if the audience asks what is inside the label CSV. The important distinction is that these fields are labels and audit metadata, not features.");
  slides.push({ slide, title: "Backup Label Fields", source: "reports/controls/e311f_ptb_sqi_three_class/summary.json" });
}

{
  const slide = deck.slides.add({ width: W, height: H });
  addBg(slide);
  addTitle(slide, "Backup: Full Ablation Table", "Compact table for mechanism ablation details.");
  const a = catalog.ablation;
  const rows = [["Variant", "Acc", "D-score", "SNR gain", "MSE ratio"]];
  [
    ["detach full", a.detach_full],
    ["residual summary", a.residual_summary],
    ["CE backprop", a.ce_backprop],
    ["no skip", a.no_skip],
    ["no Transformer", a.no_transformer],
    ["patch stem", a.patch_stem],
  ].forEach(([name, r]) => rows.push([name, f(r.test_acc, 4), f(r.denoise_score, 3), f(r.snr_gain, 2), f(r.mse_ratio, 4)]));
  nativeTable(slide, 104, 172, [300, 150, 170, 170, 180], rows, { rowH: 62, headerSize: 15, bodySize: 14.5, boldFirstCol: true });
  slide.speakerNotes.setText("This backup table supports the ablation story slide. Do not read every row in the main talk.");
  slides.push({ slide, title: "Backup Full Ablation", source: "reports/experiment_archive/e311_lineage_2026_06_02/metrics/uformer_king_ablation_summary_snapshot.jsonl" });
}

{
  const slide = deck.slides.add({ width: W, height: H });
  addBg(slide);
  addTitle(slide, "Backup: Source and Artifact Index", "The deck is backed by an external library and read-only repository artifacts.");
  nativeTable(slide, 60, 138, [330, 850], [
    ["Topic", "Source"],
    ["Visual library", "E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work_v6/library/"],
    ["Clean source audit", "reports/ptbxl_strict_clean_filter_audit.md"],
    ["Baseline and split", "reports/controls/e311f_ptb_sqi_three_class/summary.json"],
    ["Mainline metrics", "reports/experiment_archive/e311_lineage_2026_06_02/metrics/mainline_rerun_summary.json"],
    ["Uformer ablations", "reports/experiment_archive/e311_lineage_2026_06_02/metrics/uformer_king_ablation_summary_snapshot.jsonl"],
    ["ECG examples", "outputs/mainline/e311_uformer_full_tokens_detach_seed0/denoise_eval/test_denoise_outputs.npz"],
    ["External checks", "reports/external_benchmarks/e311_realdata_2026_06_02/README.md"],
  ], { rowH: 58, headerSize: 15, bodySize: 13.5, boldFirstCol: true });
  slide.speakerNotes.setText("This source index makes the deck maintainable without writing anything into the project repository.");
  slides.push({ slide, title: "Backup Source Index", source: "E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work_v6/library/sources.yml" });
}

slides.forEach(({ slide, source }, i) => addFooter(slide, i + 1, source));

const pptx = await PresentationFile.exportPptx(deck);
const pptxPath = `${OUT}/ecg_sqi_fusion_ptb_uformer_update_v6_clean_architecture.pptx`;
await fs.writeFile(pptxPath, Buffer.from(pptx.data));

for (let i = 0; i < slides.length; i += 1) {
  const png = await slides[i].slide.export({ format: "png" });
  await fs.writeFile(path.join(PREVIEW, `slide_${String(i + 1).padStart(2, "0")}.png`), Buffer.from(await png.arrayBuffer()));
}

const manifest = {
  generated_at: new Date().toISOString(),
  pptx: pptxPath,
  slide_count: slides.length,
  slides: slides.map((s, i) => ({ index: i + 1, title: s.title, source: s.source })),
  visual_policy: "Diagram-first deck. Body images are cropped assets, not full-slide backgrounds; titles, claims, footers, and notes are native PPT text.",
};
await fs.writeFile(`${OUT}/deck_manifest.json`, JSON.stringify(manifest, null, 2), "utf8");
console.log(JSON.stringify(manifest, null, 2));
