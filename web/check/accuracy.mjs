// Accuracy of the browser app's pipeline (../pipeline.js) with a set of ONNX models.
//
//   node accuracy.mjs <models-dir> <photos.json> [--reference reference.json] [--limit N]
//                     [--runtime node|web] [--out result.json]
//
// photos.json and reference.json come from src/web/make_check_data.py. With a reference, it first
// compares boxes and logits with the Python app on those photos. --runtime web uses onnxruntime-web
// (WebAssembly), the browser's engine; the default, onnxruntime-node, runs the same graph faster.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import { identify, speciesProbs, NOT_SURE } from "../pipeline.js";

const args = process.argv.slice(2);
const opt = (name, dflt) => { const i = args.indexOf(name); return i >= 0 ? args.splice(i, 2)[1] : dflt; };
const limit = Number(opt("--limit", Infinity));
const runtime = opt("--runtime", "node");
const referenceFile = opt("--reference", null);
const outArg = opt("--out", null);
const [modelsDir, photosFile] = args;
const ort = runtime === "web" ? await import("onnxruntime-web") : await import("onnxruntime-node");

const sessions = {};
for (const name of ["det_fast", "det_slow", "classifier"]) {
  sessions[name] = await ort.InferenceSession.create(path.join(modelsDir, `${name}.onnx`),
    runtime === "web" ? { executionProviders: ["wasm"] } : { intraOpNumThreads: 8 });
}
async function run(name, feeds) {
  const t = {};
  for (const [k, v] of Object.entries(feeds)) t[k] = new ort.Tensor("float32", v.data, v.dims);
  const out = await sessions[name].run(t);
  return Object.fromEntries(Object.entries(out).map(([k, v]) => [k, Array.from(v.data, Number)]));
}

const webDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const meta = JSON.parse(fs.readFileSync(path.join(webDir, "data", "meta.json"), "utf8"));
const prior = JSON.parse(fs.readFileSync(path.join(webDir, "data", "prior.json"), "utf8"));

// Decoded like Pillow: first frame, no EXIF rotation, alpha dropped, grey expanded to RGB.
async function load(file) {
  const { data, info } = await sharp(file, { pages: 1 }).toColourspace("srgb").ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const rgb = new Uint8Array(info.width * info.height * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) { rgb[j] = data[i]; rgb[j + 1] = data[i + 1]; rgb[j + 2] = data[i + 2]; }
  return { data: rgb, width: info.width, height: info.height };
}
const argmax = (a) => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);

let parity = null;
if (referenceFile) {
  const ref = JSON.parse(fs.readFileSync(referenceFile, "utf8"));
  let sameTop = 0, worstLogit = 0, worstBox = 0, boxFoundDiffers = 0;
  for (const r of ref) {
    const res = await identify(run, await load(r.path), meta, prior);
    worstLogit = Math.max(worstLogit, ...res.logits.map((v, i) => Math.abs(v - r.logits[i])));
    sameTop += argmax(res.logits) === argmax(r.logits);
    if (!!res.box !== !!r.box) boxFoundDiffers++;
    else if (res.box) worstBox = Math.max(worstBox, ...res.box.slice(0, 4).map((v, i) => Math.abs(v - r.box[i])));
  }
  parity = { reference_photos: ref.length, same_top1: sameTop, box_found_differs: boxFoundDiffers,
    largest_box_diff_px: +worstBox.toFixed(2), largest_logit_diff: +worstLogit.toFixed(4) };
  console.log(JSON.stringify(parity));
}

const photos = JSON.parse(fs.readFileSync(photosFile, "utf8")).slice(0, limit);
let right = 0, rightPrior = 0, fast = 0, found = 0, notSure = 0;
const perPhoto = [];
const start = Date.now();
for (const [i, ph] of photos.entries()) {
  const res = await identify(run, await load(ph.path), meta, prior);
  const top = argmax(res.probs);
  const withPrior = argmax(speciesProbs(res.logits, meta, prior, ph.lat, ph.month));
  right += top === ph.label; rightPrior += withPrior === ph.label;
  fast += res.used === "fast"; found += !!res.box; notSure += res.probs[top] < NOT_SURE;
  perPhoto.push({ observation: ph.observation, correct: top === ph.label ? 1 : 0 });
  if ((i + 1) % 500 === 0) console.log(`${i + 1}/${photos.length}  top-1 ${(right / (i + 1) * 100).toFixed(2)}%`);
}
const n = photos.length;
const summary = { models: modelsDir, runtime, photos: n, top1: right / n, top1_with_prior: rightPrior / n,
  fast_box_used: fast / n, bird_found: found / n, not_sure: notSure / n,
  seconds_per_photo: +((Date.now() - start) / 1000 / n).toFixed(3), parity };
console.log(JSON.stringify(summary, null, 2));
fs.writeFileSync(outArg ?? path.join(modelsDir, `accuracy_${path.basename(photosFile, ".json")}.json`),
  JSON.stringify({ ...summary, per_photo: perPhoto }));
