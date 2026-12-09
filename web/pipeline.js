// Chile Bird ID: the photo -> species pipeline, in plain JavaScript.
// The same file runs in the browser (index.html) and in Node (check/accuracy.mjs), so the
// accuracy check measures exactly the code visitors run. It mirrors the Python app
// (app/app.py, app/birdcrop.py, app/prior.py) step by step.
//
// An image here is {data: Uint8Array of RGB bytes, width, height}.

export const MIN_SCORE = 0.3;   // detector boxes below this are dropped (inside the ONNX models)
export const FAST_SCORE = 0.7;  // MobileNet's box is used when it is at least this sure of a bird
export const MARGIN = 0.25;     // crop margin, as a fraction of the box's longer side
export const COCO_BIRD = 16;
export const NOT_SURE = 0.4;    // below this confidence the app says it is not sure
const CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD = [0.26862954, 0.26130258, 0.27577711];

// Python's round(): halves go to the even neighbour.
export function pyRound(x) {
  const f = Math.floor(x), d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

// --- Resizing, as Pillow does it (bicubic, antialiased, 8-bit fixed point) ---------------------
const PRECISION = 22;

function bicubic(x) {
  const a = -0.5;
  if (x < 0) x = -x;
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 2 * filterscale;
  const out = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const ss = 1 / filterscale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const k = new Float64Array(xmax);
    let ww = 0;
    for (let x = 0; x < xmax; x++) { k[x] = bicubic((x + xmin - center + 0.5) * ss); ww += k[x]; }
    const ik = new Int32Array(xmax);
    for (let x = 0; x < xmax; x++) {
      const v = ww !== 0 ? k[x] / ww : 0;
      ik[x] = Math.trunc(v < 0 ? v * (1 << PRECISION) - 0.5 : v * (1 << PRECISION) + 0.5);
    }
    out.push({ xmin, k: ik });
  }
  return out;
}

const clip8 = (v) => { const r = Math.floor(v / (1 << PRECISION)); return r < 0 ? 0 : r > 255 ? 255 : r; };

export function resize(img, outW, outH) {
  const { data, width: w, height: h } = img;
  let src = data, sw = w;
  if (outW !== w) {  // horizontal pass
    const cs = coefficients(w, outW);
    const tmp = new Uint8Array(outW * h * 3);
    for (let y = 0; y < h; y++) for (let x = 0; x < outW; x++) {
      const { xmin, k } = cs[x];
      for (let c = 0; c < 3; c++) {
        let s = 1 << (PRECISION - 1);
        for (let i = 0; i < k.length; i++) s += data[(y * w + xmin + i) * 3 + c] * k[i];
        tmp[(y * outW + x) * 3 + c] = clip8(s);
      }
    }
    src = tmp; sw = outW;
  }
  if (outH === h) return { data: src, width: sw, height: h };
  const cs = coefficients(h, outH);  // vertical pass
  const out = new Uint8Array(sw * outH * 3);
  for (let y = 0; y < outH; y++) {
    const { xmin, k } = cs[y];
    for (let x = 0; x < sw; x++) for (let c = 0; c < 3; c++) {
      let s = 1 << (PRECISION - 1);
      for (let i = 0; i < k.length; i++) s += src[((xmin + i) * sw + x) * 3 + c] * k[i];
      out[(y * sw + x) * 3 + c] = clip8(s);
    }
  }
  return { data: out, width: sw, height: outH };
}

export function cropImage(img, left, top, right, bottom) {
  const w = right - left, h = bottom - top, out = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const from = ((top + y) * img.width + left) * 3;
    out.set(img.data.subarray(from, from + w * 3), y * w * 3);
  }
  return { data: out, width: w, height: h };
}

// Shrink so neither side exceeds 500 px, like Pillow's thumbnail(): the size of the training photos.
export function thumbnail(img, max = 500) {
  const { width: w, height: h } = img;
  if (w <= max && h <= max) return img;
  const aspect = w / h;
  let x = max, y = max;
  if (x / y >= aspect) x = Math.max(pyRound(y * aspect), 1);  // too wide a box: fit the height
  else y = Math.max(pyRound(x / aspect), 1);
  return resize(img, x, y);
}

// --- Detector -----------------------------------------------------------------------------
export function detectorInput(img) {
  const { data, width: w, height: h } = img, n = w * h, t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) t[c * n + i] = data[i * 3 + c] / 255;
  return t;
}

// Best bird box from one detector's outputs, as [x0, y0, x1, y1, score], or null.
export function bestBird(boxes, labels, scores) {
  let best = null;
  for (let i = 0; i < scores.length; i++) {
    if (Number(labels[i]) !== COCO_BIRD) continue;
    if (!best || scores[i] > best[4]) best = [boxes[4 * i], boxes[4 * i + 1], boxes[4 * i + 2], boxes[4 * i + 3], scores[i]];
  }
  return best;
}

// Square crop around the box with a margin, clamped to the image (app/birdcrop.py: crop).
export function cropToBird(img, box) {
  if (!box) return img;
  const [x0, y0, x1, y1] = box, { width: w, height: h } = img;
  let side = Math.max(x1 - x0, y1 - y0) * (1 + 2 * MARGIN);
  side = Math.min(Math.max(side, 64), Math.max(w, h));
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const left = Math.min(Math.max(cx - side / 2, 0), Math.max(w - side, 0));
  const top = Math.min(Math.max(cy - side / 2, 0), Math.max(h - side, 0));
  return cropImage(img, pyRound(left), pyRound(top), pyRound(Math.min(left + side, w)), pyRound(Math.min(top + side, h)));
}

// --- Classifier ---------------------------------------------------------------------------
// BioCLIP's preprocessing: shorter side to 224 (bicubic), centre crop 224, normalise.
export function classifierInput(img, size = 224) {
  const { width: w, height: h } = img;
  const [ow, oh] = w <= h ? [size, Math.trunc(size * h / w)] : [Math.trunc(size * w / h), size];
  const r = resize(img, ow, oh);
  const top = pyRound((oh - size) / 2), left = pyRound((ow - size) / 2);
  const c = cropImage(r, left, top, left + size, top + size);
  const n = size * size, t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) t[k * n + i] = (c.data[i * 3 + k] / 255 - CLIP_MEAN[k]) / CLIP_STD[k];
  return t;
}

// --- Where and when (app/prior.py) ----------------------------------------------------------
export function priorProbs(prior, lat, month) {
  const k = prior.classes.length, uniform = new Array(k).fill(1 / k);
  if (lat == null) return uniform;
  const b = Math.floor(lat / 3);
  const counts = prior.band_counts[String(b)];
  if (!counts) return uniform;
  const total = counts.reduce((a, v) => a + v, 0);
  const pBand = counts.map((v) => (v + 1) / (total + k));
  if (month == null) return pBand;
  const cell = prior.cell_counts[`${b},${Math.floor((month % 12) / 3)}`];
  if (!cell) return pBand;
  const cellTotal = cell.reduce((a, v) => a + v, 0);
  return cell.map((v, i) => (v + 10 * pBand[i]) / (cellTotal + 10));
}

// Logits -> calibrated probabilities, with the optional place + season prior.
export function speciesProbs(logits, meta, prior, lat, month) {
  const max = Math.max(...logits);
  const lse = max + Math.log(logits.reduce((a, v) => a + Math.exp(v - max), 0));
  let logp = Array.from(logits, (v) => v - lse);
  if (lat != null || month != null) {
    const p = priorProbs(prior, lat, month);
    logp = logp.map((v, i) => v + meta.prior_weight * Math.log(p[i]));
  }
  const top = Math.max(...logp), T = meta.temperature ?? 1;
  const e = logp.map((v) => Math.exp((v - top) / T)), s = e.reduce((a, v) => a + v, 0);
  return e.map((v) => v / s);
}

// --- The whole pipeline -------------------------------------------------------------------
// run(name, feeds) runs one ONNX model and returns its outputs as plain arrays; it is
// onnxruntime-web in the browser and onnxruntime-node in the check.
export async function findBird(run, img) {
  const feeds = { image: { data: detectorInput(img), dims: [3, img.height, img.width] } };
  const fast = await run("det_fast", feeds);
  const box = bestBird(fast.boxes, fast.labels, fast.scores);
  if (box && box[4] >= FAST_SCORE) return { box, used: "fast" };
  const slow = await run("det_slow", feeds);
  return { box: bestBird(slow.boxes, slow.labels, slow.scores), used: "slow" };
}

export async function identify(run, photo, meta, prior, lat = null, month = null) {
  const img = thumbnail(photo);
  const { box, used } = await findBird(run, img);
  const seen = cropToBird(img, box);
  const out = await run("classifier", { crop: { data: classifierInput(seen), dims: [1, 3, 224, 224] } });
  const probs = speciesProbs(out.logits, meta, prior, lat, month);
  return { probs, logits: out.logits, box, used, seen };
}

// Up to `limit` characters, ending at a full stop (app/text.py: whole_sentences).
export function wholeSentences(text, limit) {
  text = text.replace(/\.\.\.$/, "").trim();
  if (text.length <= limit && text.endsWith(".")) return text;
  const head = text.slice(0, limit + 1), re = /(?<![ .(][A-Za-z])\.(?= )/g;
  let end = -1, m;
  while ((m = re.exec(head))) end = m.index + 1;
  if (end > 0) return text.slice(0, end);
  const cut = text.slice(0, limit);
  return cut.slice(0, cut.lastIndexOf(" ")) + "…";
}
