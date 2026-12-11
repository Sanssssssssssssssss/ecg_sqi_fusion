import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "file:///C:/Users/ROG/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";

const W = 1280;
const H = 720;
const WORK = "E:/GPTProject2/ecg/.workspace-archive/root-20260924/ecg_ppt_work_v2";
const OUT = `${WORK}/output`;
const PREVIEW = `${WORK}/preview`;
const QA = `${WORK}/qa`;
const ASSETS = JSON.parse(await fs.readFile(`${WORK}/asset_manifest.json`, "utf8"));

const C = {
  bg: "#F5F7FA",
  ink: "#152033",
  muted: "#586477",
  teal: "#117D80",
  line: "#D9E2EA",
  white: "#FFFFFF",
};

function tf() {
  return { color: C.white, transparency: 100 };
}

function tl() {
  return { transparency: 100 };
}

function styleText(t, opts = {}) {
  try { t.typeface = opts.typeface ?? "Arial"; } catch {}
  try { t.fontSize = opts.size ?? 20; } catch {}
  try { t.bold = opts.bold ?? false; } catch {}
  try { t.color = opts.color ?? C.ink; } catch {}
  try { t.alignment = opts.align ?? "left"; } catch {}
  try { t.verticalAlignment = opts.valign ?? "top"; } catch {}
  try { t.wrap = true; } catch {}
  try { t.insets = opts.insets ?? { top: 4, right: 6, bottom: 4, left: 6 }; } catch {}
}

function addText(slide, text, x, y, w, h, opts = {}) {
  const sh = slide.shapes.add({
    geometry: "textbox",
    position: { left: x, top: y, width: w, height: h },
    fill: tf(),
    line: tl(),
  });
  sh.text.set(text);
  styleText(sh.text, opts);
  return sh;
}

function addBg(slide) {
  slide.shapes.add({
    geometry: "rect",
    position: { left: 0, top: 0, width: W, height: H },
    fill: C.bg,
    line: tl(),
  });
  slide.shapes.add({
    geometry: "rect",
    position: { left: 0, top: 0, width: W, height: 8 },
    fill: C.teal,
    line: tl(),
  });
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

async function fullImageSlide(deck, file, notes, alt) {
  const slide = deck.slides.add({ width: W, height: H });
  await addImage(slide, file, 0, 0, W, H, alt, "fill");
  slide.speakerNotes.setText(notes);
  return slide;
}

async function diagramSlide(deck, title, claim, file, notes, options = {}) {
  const slide = deck.slides.add({ width: W, height: H });
  addBg(slide);
  addText(slide, title, 54, 42, 750, 42, { size: 30, bold: true });
  addText(slide, claim, 56, 94, 1120, 52, { size: 20, color: C.muted });
  const frame = options.frame ?? { x: 44, y: 145, w: 1190, h: 480 };
  await addImage(slide, file, frame.x, frame.y, frame.w, frame.h, title, "contain");
  addText(slide, options.footer ?? "Source: PTB/E3.11f artifacts and mainline rerun summary.", 58, 666, 820, 24, { size: 12, color: "#7B8797" });
  slide.speakerNotes.setText(notes);
  return slide;
}

function addPageNumber(slide, n) {
  addText(slide, `${n}/14`, 1188, 674, 70, 22, { size: 12, color: "#7B8797", align: "right" });
}

await fs.mkdir(OUT, { recursive: true });
await fs.mkdir(PREVIEW, { recursive: true });
await fs.mkdir(QA, { recursive: true });

const deck = Presentation.create();
const slideRecords = [];

async function record(slide, title) {
  slideRecords.push({ slide, title });
}

await record(await fullImageSlide(
  deck,
  ASSETS.cover_metrics,
  "Open by framing the update around one thesis: the dataset is a controlled SQI benchmark, and the model uses a detached denoise-first Uformer representation. Do not spend time on the old baseline here; it appears only as a comparator later.",
  "Cover metrics"
), "ECG SQI Fusion Update");

await record(await fullImageSlide(
  deck,
  ASSETS.why_rebuild,
  "Explain that PTB-XL is valuable as a clean diagnostic ECG source, but it does not directly provide the good, medium, and bad SQI labels needed for this project. The controlled construction makes clean, noisy, masks, and labels auditable.",
  "Why rebuild PTB SQI dataset"
), "Why Rebuild PTB SQI");

await record(await diagramSlide(
  deck,
  "Clean-Source Filter Pipeline",
  "The clean source pool is built by strict metadata noise filtering plus manual visual exclusion.",
  ASSETS.clean_filter_pipeline,
  "Walk left to right: start with PTB-XL metadata, reject any record with non-empty noise flags, keep the strict clean set, then remove two visually unacceptable examples. The final source pool is 16,787 ECGs.",
  { frame: { x: 30, y: 150, w: 1220, h: 390 }, footer: "Audit source: ptbxl_strict_clean_filter_audit.md." }
), "Clean-Source Filter Pipeline");

await record(await fullImageSlide(
  deck,
  ASSETS.split_infographic,
  "This slide defines the model input: Lead I only, resampled to 125 Hz, 10 seconds per segment, 1250 samples. The split is by ecg_id, not by row, so the same ECG cannot leak across train, validation, and test.",
  "Lead I segments and split"
), "Lead I Segments and Split");

await record(await diagramSlide(
  deck,
  "Counterfactual Triplet Generation",
  "Each clean segment becomes a controlled good / medium / bad quality triplet.",
  ASSETS.triplet_generation,
  "The key idea is counterfactual construction: the same clean source can produce three quality levels through controlled noise kind, placement, SNR band, and morphology damage. Outputs include label CSV and masks for audit and denoising evaluation.",
  { frame: { x: 72, y: 140, w: 1120, h: 520 }, footer: "Noise kinds: em, ma, mix. Placement includes noncritical, QRS, T-ST, and uniform patterns." }
), "Counterfactual Triplet Generation");

await record(await fullImageSlide(
  deck,
  ASSETS.label_rules,
  "This table is the label contract. The SNR bands create coarse quality levels, but the morphology score and QRS or beat constraints prevent the task from being pure SNR classification.",
  "Label rules table"
), "Label Rules");

await record(await fullImageSlide(
  deck,
  ASSETS.dataset_audit_examples,
  "Use this slide to show that labels are visually plausible and auditable. The examples are redrawn from mainline arrays, not just enlarged screenshots. Reinforce that the classifier input is noisy ECG only.",
  "Dataset audit examples"
), "Dataset Audit Examples");

await record(await diagramSlide(
  deck,
  "Model Task Definition",
  "The model receives noisy ECG only and produces both denoised ECG and SQI class.",
  ASSETS.task_definition,
  "The design philosophy is denoise first. The representation learns where the corruption is and how to remove it, then the SQI head reads that representation for good, medium, and bad classification.",
  { frame: { x: 90, y: 150, w: 1080, h: 450 }, footer: "No clean signal, mask, or morphology score is used as classifier input." }
), "Model Task Definition");

await record(await diagramSlide(
  deck,
  "Uformer Architecture",
  "Local Conv1D detail, hierarchical Transformer context, U-shaped reconstruction, and detached full-token classification work together.",
  ASSETS.uformer_architecture,
  "Read the diagram left to right. Conv1D captures QRS and T/ST local shape. The Transformer encoder captures longer context. The U-shaped decoder and skips restore waveform detail. The classifier reads full tokens through detach, so CE does not rewrite the denoiser.",
  { frame: { x: 20, y: 142, w: 1240, h: 420 }, footer: "Residual denoising: denoise = noisy - 0.9 * noise_hat." }
), "Uformer Architecture");

{
  const slide = deck.slides.add({ width: W, height: H });
  addBg(slide);
  addText(slide, "Training and Validation Flow", 54, 42, 760, 42, { size: 30, bold: true });
  addText(slide, "Stage 1 learns denoising; Stage 2 adds a detached SQI head while preserving denoise quality.", 56, 94, 1120, 52, { size: 20, color: C.muted });
  await addImage(slide, ASSETS.training_flow, 38, 136, 1204, 245, "Training flow", "contain");
  await addImage(slide, ASSETS.train_curves_large, 95, 366, 1090, 300, "Training curves", "contain");
  slide.speakerNotes.setText("Stage 1 optimizes denoise and morphology losses only. Stage 2 loads the best denoiser, attaches a detached full-token classifier, and keeps a smaller denoise loss to prevent representation drift. The curves show that validation accuracy and denoise metrics remain aligned.");
  await record(slide, "Training and Validation Flow");
}

await record(await fullImageSlide(
  deck,
  ASSETS.main_results_ecg_panel,
  "State the main result first: test accuracy 0.98819, recalls 0.989, 0.980, and 0.996, with denoise score 4.293. Then use the redrawn ECG examples to show that the model is not only classifying but also recovering readable waveform structure.",
  "Main results ECG evidence"
), "Main Results");

await record(await fullImageSlide(
  deck,
  ASSETS.ablation_baseline,
  "This is the conclusion slide for the main deck. Residual summary only collapses classification, so the model is not just using an SNR shortcut. CE backprop keeps high classification but destroys denoising, so detach is a core mechanism. The seven-SQI baseline is far below the Uformer.",
  "Ablation baseline comparison"
), "Ablation and Baseline");

await record(await fullImageSlide(
  deck,
  ASSETS.label_fields,
  "Use this backup if the audience asks what is inside the label CSV. The critical distinction is that these fields are used for synthesis, labeling, and audit, not as classifier features.",
  "Label fields reference"
), "Backup Label Fields");

await record(await fullImageSlide(
  deck,
  ASSETS.full_ablation,
  "Use this backup if the audience asks for the full ablation table. Emphasize the mechanism patterns rather than reading every row: full tokens, detach, U-shaped skips, Transformer blocks, and local stem each have a role.",
  "Full ablation table"
), "Backup Full Ablation");

slideRecords.forEach(({ slide }, i) => addPageNumber(slide, i + 1));

const pptx = await PresentationFile.exportPptx(deck);
const pptxPath = `${OUT}/ecg_sqi_fusion_ptb_uformer_update_v2.pptx`;
await fs.writeFile(pptxPath, Buffer.from(pptx.data));

for (let i = 0; i < slideRecords.length; i += 1) {
  const png = await slideRecords[i].slide.export({ format: "png" });
  await fs.writeFile(path.join(PREVIEW, `slide_${String(i + 1).padStart(2, "0")}.png`), Buffer.from(await png.arrayBuffer()));
}

const manifest = {
  generated_at: new Date().toISOString(),
  pptx: pptxPath,
  slide_count: slideRecords.length,
  slides: slideRecords.map((s, i) => ({ index: i + 1, title: s.title })),
  asset_manifest: `${WORK}/asset_manifest.json`,
};
await fs.writeFile(`${OUT}/deck_manifest.json`, JSON.stringify(manifest, null, 2), "utf8");
console.log(JSON.stringify(manifest, null, 2));

