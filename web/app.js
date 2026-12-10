// Chile Bird ID in the browser: the models run on the visitor's own device (onnxruntime-web).
// pipeline.js holds the photo -> species steps; this file is the page around them.
import * as ort from "./vendor/ort/ort.wasm.min.mjs";
import { identify, thumbnail, NOT_SURE, wholeSentences } from "./pipeline.js";
import { exifHints } from "./exif.js";

const MODELS = { det_fast: "models/det_fast.onnx", classifier: "models/classifier.onnx", det_slow: "models/det_slow.onnx" };
const CACHE = "chile-bird-id-models-v1";  // bump when the model files change

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.wasm.proxy = true;  // run the models in a worker, so the page stays responsive

const $ = (id) => document.getElementById(id);
const [meta, prior, species, { text: TEXT, regions: REGIONS }] = await Promise.all(
  ["meta", "prior", "species", "text"].map((f) => fetch(`data/${f}.json`).then((r) => r.json())));
const UNKNOWN = "?";

let lang = (navigator.languages || [navigator.language]).map((l) => l.slice(0, 2)).find((l) => l in TEXT) || "en";
let photo = null;      // {img, lat, month} of the current photo
let busy = false, again = false;

// --- Text ---------------------------------------------------------------------------------
const t = (key, kw = {}) => TEXT[lang][key].replace(/\{(\w+)\}/g, (_, k) => kw[k] ?? "");
const escape = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
// Our own interface strings use a little Markdown; species text from Wikipedia is never put through this.
function md(s) {
  return escape(s).replace(/&lt;(\/?)sub&gt;/g, "<$1sub>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\*(.+?)\*/g, "<em>$1</em>")
    .replace(/\[(.+?)\]\((https:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
}
const pct = (p) => `${Math.round(p * 100)}%`;
const fmtInt = (n) => n.toLocaleString(lang === "es" ? "es-CL" : "en-US");

function relabel() {
  document.documentElement.lang = lang;
  for (const b of document.querySelectorAll("[data-lang]")) b.setAttribute("aria-pressed", b.dataset.lang === lang);
  const model = lang === "en" ? "BioCLIP, fine-tuned" : "BioCLIP, ajustado con fotos de Chile";
  const intro = t("intro", { n: meta.classes.length, top1: pct(meta.test_top1), top5: pct(meta.test_top5),
    photos: fmtInt(meta.test_photos), model }).replace(/^# .*\n/, "");
  $("intro").innerHTML = md(intro);
  $("ondevice").textContent = lang === "es"
    ? "Todo corre en tu dispositivo: la foto no sale de tu navegador."
    : "Everything runs on your device: the photo never leaves your browser.";
  $("thinking").textContent = lang === "es" ? "Identificando…" : "Identifying…";
  $("photo-label").textContent = t("photo");
  $("pick").textContent = lang === "es" ? "Elegir foto" : "Choose photo";
  $("drop-hint").textContent = lang === "es" ? "o arrástrala aquí" : "or drop it here";
  $("region-label").textContent = t("region");
  $("month-label").textContent = t("month");
  fillSelect($("region"), [[UNKNOWN, t("unknown")], ...Object.keys(REGIONS).map((r) => [r, r])]);
  fillSelect($("month"), [[UNKNOWN, t("unknown")], ...TEXT[lang].months.map((m, i) => [String(i + 1), m])]);
  $("looked-label").textContent = t("looked_at");
  $("top5-label").textContent = t("top5");
  $("ref-label").textContent = t("ref_photo");
  $("song-label").textContent = t("song");
  $("footer").innerHTML = md(t("footer"));
  $("code").innerHTML = md(lang === "es"
    ? "Código, entrenamiento y evaluación: [github.com/Piposaurio24/Bird-Recon](https://github.com/Piposaurio24/Bird-Recon)"
    : "Code, training and evaluation: [github.com/Piposaurio24/Bird-Recon](https://github.com/Piposaurio24/Bird-Recon)");
  if (photo) run(); else $("card").innerHTML = `<p class="muted">${escape(t("start"))}</p>`;
}

function fillSelect(sel, options) {
  const keep = sel.value || UNKNOWN;
  sel.replaceChildren(...options.map(([v, label]) => new Option(label, v)));
  sel.value = keep;
}

// --- Models: downloaded once, then kept in the browser's cache ---------------------------------
const sessions = {};
const loading = {};
const progress = {};

function showProgress() {
  const parts = Object.values(progress);
  if (!parts.length) { $("status").hidden = true; return; }
  const got = parts.reduce((a, p) => a + p.got, 0), total = parts.reduce((a, p) => a + p.total, 0);
  $("status").hidden = false;
  $("status-text").textContent = (lang === "es" ? "Descargando el modelo (solo la primera vez): " : "Downloading the model (first time only): ")
    + `${Math.round(got / 1e6)} / ${Math.round(total / 1e6)} MB`;
  $("status-bar").value = total ? got / total : 0;
}

async function fetchModel(name) {
  const url = new URL(MODELS[name], location.href).href;
  const cache = "caches" in self ? await caches.open(CACHE).catch(() => null) : null;
  const hit = cache && await cache.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  progress[name] = { got: 0, total };
  const reader = res.body.getReader(), chunks = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    progress[name].got += value.length;
    if (!total) progress[name].total = progress[name].got;
    showProgress();
  }
  const bytes = new Uint8Array(progress[name].got);
  let at = 0;
  for (const c of chunks) { bytes.set(c, at); at += c.length; }
  delete progress[name];
  showProgress();
  if (cache) cache.put(url, new Response(bytes)).catch(() => {});  // full storage: just download next time
  return bytes;
}

function session(name) {
  loading[name] ??= fetchModel(name)
    .then((bytes) => ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }))
    .then((s) => (sessions[name] = s))
    .catch((e) => { delete loading[name]; throw e; });
  return loading[name];
}

async function runModel(name, feeds) {
  const s = await session(name);
  const input = {};
  // A copy each time: with proxy on, onnxruntime-web moves the data to its worker and empties the original,
  // and the same photo may go to the second detector right after the first.
  for (const [k, v] of Object.entries(feeds)) input[k] = new ort.Tensor("float32", v.data.slice(), v.dims);
  const out = await s.run(input);
  return Object.fromEntries(Object.entries(out).map(([k, v]) => [k, Array.from(v.data, Number)]));
}

// --- Photo in ---------------------------------------------------------------------------------
async function loadPhoto(file) {
  const buffer = await file.arrayBuffer();
  const hints = exifHints(buffer);
  // The browser decodes and turns the photo upright; very large photos are first shrunk to
  // 1000 px here, then to 500 px by pipeline.js exactly as the Python app does.
  const probe = await createImageBitmap(file, { imageOrientation: "from-image" });
  const scale = Math.min(1, 1000 / Math.max(probe.width, probe.height));
  const bitmap = scale < 1
    ? await createImageBitmap(file, { imageOrientation: "from-image", resizeWidth: Math.round(probe.width * scale),
      resizeHeight: Math.round(probe.height * scale), resizeQuality: "high" })
    : probe;
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0);
  const rgba = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const rgb = new Uint8Array(bitmap.width * bitmap.height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }
  const img = thumbnail({ data: rgb, width: bitmap.width, height: bitmap.height });
  draw($("preview"), img);
  $("preview").hidden = false;
  return { img, ...hints };
}

function draw(canvas, img) {
  canvas.width = img.width; canvas.height = img.height;
  const data = new ImageData(img.width, img.height);
  for (let i = 0, j = 0; j < img.data.length; i += 4, j += 3) {
    data.data[i] = img.data[j]; data.data[i + 1] = img.data[j + 1]; data.data[i + 2] = img.data[j + 2]; data.data[i + 3] = 255;
  }
  canvas.getContext("2d").putImageData(data, 0, 0);
}

async function choose(file) {
  if (!file || !file.type.startsWith("image/")) return;
  try {
    photo = await loadPhoto(file);
  } catch {
    $("card").innerHTML = `<p class="warn">${escape(lang === "es" ? "No pude abrir esa imagen." : "Could not open that image.")}</p>`;
    return;
  }
  run();
}

// --- Identify and show ---------------------------------------------------------------------------
async function run() {
  if (!photo) return;
  if (busy) { again = true; return; }
  busy = true;
  $("results").setAttribute("aria-busy", "true");
  $("thinking").hidden = false;
  try {
    const region = $("region").value, month = $("month").value;
    const lat = region !== UNKNOWN ? REGIONS[region] : photo.lat;
    const mon = month !== UNKNOWN ? Number(month) : photo.month;
    const started = performance.now();
    const res = await identify(runModel, photo.img, meta, prior, lat, mon);
    show(res, { region, month, lat, mon, seconds: (performance.now() - started) / 1000 });
  } catch (e) {
    console.error(e);
    $("card").innerHTML = `<p class="warn">${escape(lang === "es"
      ? "No se pudo cargar o correr el modelo. Revisa tu conexión y vuelve a intentar."
      : "Could not load or run the model. Check your connection and try again.")}</p>`;
  } finally {
    busy = false;
    $("thinking").hidden = true;
    $("results").setAttribute("aria-busy", "false");
    if (again) { again = false; run(); }
  }
}

function nameOf(id) {
  const s = species[id];
  return lang === "en" && s.name_en ? `${s.name_en} · ${s.name_es}` : `${s.name_es} · ${s.scientific_name}`;
}

function show(res, ctx) {
  const order = res.probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
  $("top5").replaceChildren(...order.map(([p, i]) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="name"></span><span class="bar"><span style="width:${(p * 100).toFixed(1)}%"></span></span><span class="p">${pct(p)}</span>`;
    li.querySelector(".name").textContent = nameOf(meta.classes[i]);
    return li;
  }));

  const [best, bi] = order[0];
  const id = meta.classes[bi], s = species[id], other = lang === "es" ? "en" : "es";
  const card = document.createElement("div");
  if (best < NOT_SURE) {
    const warn = document.createElement("div");
    warn.className = "notice";
    warn.innerHTML = md(t("not_sure", { n: meta.classes.length }).replace(/^> /, "").trim());
    card.append(warn);
  }
  const h = document.createElement("h2");
  h.textContent = lang === "en" && s.name_en ? s.name_en : s.name_es;
  const sub = document.createElement("p");
  sub.className = "sub";
  const sci = document.createElement("em");
  sci.textContent = s.scientific_name;
  sub.append(sci, ` · ${lang === "en" && s.name_en ? `${s.name_es} in Chile` : s.name_en} · ${t("confidence", { p: pct(best) })}`);
  card.append(h, sub);

  const tags = [];
  if (["endemic", "native", "introduced"].includes(s.establishment_chile)) tags.push(t(s.establishment_chile).replace(/\*\*/g, ""));
  if (s.iucn_status) tags.push(t("iucn", { s: TEXT[lang].status[s.iucn_status] ?? s.iucn_status }));
  if (s.chile_status) tags.push(t("chile_status", { s: TEXT[lang].status[s.chile_status] ?? s.chile_status }));
  if (s.name_mapuche) tags.push(t("mapuche", { s: s.name_mapuche }));
  if (tags.length) {
    const ul = document.createElement("ul");
    ul.className = "tags";
    ul.append(...tags.map((x) => Object.assign(document.createElement("li"), { textContent: x })));
    card.append(ul);
  }

  let fact = s[`fact_${lang}`], note = "";
  if (!fact) { fact = s[`summary_${lang}`]; note = t("from_wikipedia"); }
  if (!fact) { fact = s[`fact_${other}`] || s[`summary_${other}`]; note = t("other_language"); }
  if (fact) {
    card.append(Object.assign(document.createElement("p"), { textContent: wholeSentences(fact, 450) }));
    if (note) card.append(Object.assign(document.createElement("p"), { className: "muted small", textContent: note }));
  }
  const links = document.createElement("p");
  links.className = "links";
  for (const [href, label] of [[s.inat_url, t("inat")], [s.avesdechile_url, t("avesdechile")]]) {
    if (!href) continue;
    links.append(Object.assign(document.createElement("a"), { href, textContent: label, target: "_blank", rel: "noopener" }));
  }
  card.append(links);
  $("card").replaceChildren(card);

  $("ref-photo").hidden = !s.photo_url;
  if (s.photo_url) { $("ref-photo").src = s.photo_url; $("ref-photo").alt = h.textContent; }
  $("song").hidden = !s.sound_url;
  if (s.sound_url) $("song").src = s.sound_url;
  $("media").hidden = !s.photo_url && !s.sound_url;

  const used = [];
  if (ctx.lat != null) used.push(ctx.region !== UNKNOWN ? t("u_region") : t("u_gps"));
  if (ctx.mon != null) used.push(ctx.month !== UNKNOWN ? t("u_month") : t("u_date"));
  let context = used.length ? t("used", { what: used.join(t("and")) }) : t("photo_only");
  // The Gradio app shows the crop on the left; here it sits under the photo, so drop "(left)".
  context += res.box ? t("crop_found").replace(/ \((izquierda|left)\)/, "") : t("crop_none");
  const credits = [context];
  if (s.photo_attribution) credits.push(t("ref_credit", { s: s.photo_attribution }));
  if (s.sound_attribution) credits.push(t("song_credit", { s: s.sound_attribution }));
  $("credits").textContent = credits.join(" · ");
  $("timing").textContent = (lang === "es" ? "Tiempo en tu dispositivo: " : "Time on your device: ")
    + `${ctx.seconds.toFixed(1)} s`;

  $("looked").hidden = !res.box;
  if (res.box) draw($("crop"), res.seen);
  $("results").hidden = false;
}

// --- Wiring ---------------------------------------------------------------------------------
for (const b of document.querySelectorAll("[data-lang]")) b.addEventListener("click", () => { lang = b.dataset.lang; relabel(); });
$("file").addEventListener("change", (e) => choose(e.target.files[0]));
$("pick").addEventListener("click", () => $("file").click());
$("region").addEventListener("change", run);
$("month").addEventListener("change", run);
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); choose(e.dataTransfer.files[0]); });
document.addEventListener("paste", (e) => choose([...e.clipboardData.files].find((f) => f.type.startsWith("image/"))));

relabel();
// Start downloading the two models every photo needs while the visitor picks one.
Promise.all([session("det_fast"), session("classifier")])
  .then(() => { document.body.dataset.ready = "1"; })  // tests and the demo recorder wait for this
  .catch(() => {});
