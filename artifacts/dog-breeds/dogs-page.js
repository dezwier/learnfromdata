// Dog Breeds page: inputs, ONNX Runtime sessions, the Classify section, and below it
// Training (metrics.json as cards, curves and mistakes), Architecture (feature maps of the
// current photo) and Code (the training files as tabs).
// Pure maths lives in dogs-core.js; this file owns the DOM. Sections below Classify listen for
// the `dogs:result` event on document (detail = window.dogs.current).
// The ?v=N below and the one on this file's <script> tag in index.html must be the same: bump both
// whenever dogs-page.js or dogs-core.js changes, so browsers do not keep the old JS (nginx caches .js for 7 days).
import { SIZE, MEAN, STD, toTensor, softmax, topK, camFor, colormap, isUnsure, compositeOnWhite, resizeBilinear } from './dogs-core.js?v=4';

const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const params = new URLSearchParams(location.search);
const PROXY = proxyOrigin(params.get('proxy'));

// ?proxy= (for local runs) is honoured only for a loopback host; anything else uses the page's own origin.
function proxyOrigin(value) {
  try {
    const u = new URL(value);
    if (/^https?:$/.test(u.protocol) && ['localhost', '127.0.0.1', '[::1]'].includes(u.hostname)) return u.origin;
  } catch {}
  return location.origin;
}
const MODEL_NAME = { finetuned: 'fine-tuned model', scratch: 'from-scratch model' };
const SAMPLE_BREEDS = ['Golden Retriever', 'Pug', 'Siberian Husky', 'Border Collie', 'Beagle',
  'German Shepherd', 'French Bulldog', 'Pembroke', 'Chihuahua', 'Samoyed'];
const SAMPLE_COUNT = 10;
// The photo on screen when the page opens: one of the sample buttons at random (?sample=<breed> picks one,
// ?sample=none leaves the frame empty).
const PREFILL = params.get('sample');
const DISPLAY_MAX = 1600; // long side of the photo as shown; the model always sees the whole photo at 224x224
const READ_MAX = 16_777_216; // pixels read back at full size (Safari's canvas limit); only bigger photos are pre-shrunk

const $ = id => document.getElementById(id);
const el = {
  drop: $('drop'), file: $('file'), urlForm: $('url-form'), url: $('url'), samples: $('samples'),
  photo: $('photo'), overlay: $('overlay'), pick: $('pick'), pickClose: $('pick-close'), tools: $('tools'),
  strength: $('strength'), heat: $('heat-toggle'),
  top10: $('top10'), nothing: $('nothing'), which: $('which'), unsure: $('unsure'), error: $('error'),
  model: $('model-switch'), loading: $('loading'), status: $('status'),
};

// A message meant for the reader, shown as is in #error.
class Shown extends Error {}

let breeds = [];
let current = null; // {model, probs, top, cams, blocks, unsure, selected}

/* ---------- ONNX Runtime, loaded lazily ---------- */

let ortPromise;
function loadOrt() {
  ortPromise ??= import(ORT + 'ort.wasm.min.mjs').then(ort => {
    ort.env.wasm.wasmPaths = ORT;
    return ort;
  });
  return ortPromise;
}

// Model files, breeds.json and sample photos are cached for days and have fixed names, so each URL carries
// ?v=<metrics.generated>: new models mean a new metrics.json (fetched with no-cache), which means new URLs.
let version = '';
const versioned = url => version ? `${url}?v=${version}` : url;

// metrics.json first: its `generated` stamp versions every other file. no-cache: always revalidate it.
const metricsReady = fetch('model/metrics.json', { cache: 'no-cache' }).then(r => {
  if (!r.ok) throw new Error(`metrics.json: HTTP ${r.status}`);
  return r.json();
});
const versionReady = metricsReady.then(m => { version = encodeURIComponent(m.generated ?? ''); }, () => {});

const sessions = {};
const downloads = new Map(); // model -> {loaded, total, done}

function getSession(model) {
  sessions[model] ??= openSession(model).catch(e => {
    delete sessions[model]; // let the next attempt try again
    throw new Shown("Couldn't load the model. Check your connection and try again.", { cause: e });
  });
  return sessions[model];
}

async function openSession(model) {
  downloads.set(model, { loaded: 0, total: 0 });
  updateLoading();
  try {
    await versionReady;
    const [ort, bytes] = await Promise.all([
      loadOrt(),
      download(versioned(`model/${model}.onnx`), p => { downloads.set(model, p); updateLoading(); }),
    ]);
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    session.queue = Promise.resolve();
    return session;
  } finally {
    downloads.delete(model);
    updateLoading();
  }
}

async function download(url, progress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    progress({ loaded, total });
  }
  progress({ loaded, total, done: true });
  const bytes = new Uint8Array(loaded);
  let at = 0;
  for (const p of parts) { bytes.set(p, at); at += p.length; }
  return bytes;
}

// The whole of inference: a normalised 224x224 photo in, probabilities and heatmaps out.
async function run(model, tensor, stale) {
  const [ort, session] = await Promise.all([loadOrt(), getSession(model)]);
  // One run at a time per session; a run that went stale while queued is skipped.
  const job = session.queue.then(() => stale() ? null
    : session.run({ image: new ort.Tensor('float32', tensor, [1, 3, SIZE, SIZE]) }));
  session.queue = job.catch(() => {});
  const out = await job;
  if (!out) return null;
  const blocks = out.block1
    ? [1, 2, 3, 4, 5].map(i => ({ dims: out['block' + i].dims.slice(1), data: out['block' + i].data }))
    : null;
  return { model, probs: softmax(out.logits.data), cams: out.cams.data, blocks };
}

/* ---------- Inputs ---------- */

let inputRun = 0;    // every new photo takes the next number; only the latest is shown
let analysisRun = 0; // every model run takes the next number (new photo or model switch)
let photoInput = 0;  // the input whose photo is on screen
let shownTensor = null;
let inputBusy = false, analysisBusy = false;

async function classify(input) {
  const id = ++inputRun;
  const live = () => id === inputRun;
  inputBusy = true;
  setError('');
  updateLoading();
  try {
    const blob = typeof input === 'string' ? await fetchPhoto(input) : input;
    if (!live()) return null;
    const bitmap = await decode(blob);
    if (!live()) { bitmap.close(); return null; }
    const tensor = toTensor(pixels224(bitmap));
    const shown = await photoBlob(bitmap);
    bitmap.close();
    if (!live()) return null;
    await setPhoto(id, shown, tensor);
    if (photoInput !== id) return null;
    return await analyse(tensor, id);
  } catch (e) {
    if (!live()) return null;
    setError(e instanceof Shown ? e.message : 'Something went wrong with that photo. Try another one.');
    throw e;
  } finally {
    if (live()) { inputBusy = false; updateLoading(); }
  }
}

async function analyse(tensor, input) {
  const aid = ++analysisRun;
  const stale = () => aid !== analysisRun || input !== photoInput;
  const model = el.model.value;
  analysisBusy = true;
  el.top10.classList.add('busy');
  updateLoading();
  try {
    const result = await run(model, tensor, stale);
    if (!result || stale()) return null;
    show(result);
    return { model, top: current.top, unsure: current.unsure };
  } catch (e) {
    if (stale()) return null;
    clearResults();
    throw e instanceof Shown ? e : new Shown("The model couldn't process that photo.", { cause: e });
  } finally {
    if (aid === analysisRun) { analysisBusy = false; updateLoading(); }
  }
}

async function fetchPhoto(link) {
  let url;
  try { url = new URL(link, location.href); } catch { url = null; }
  if (!url || !/^https?:$/.test(url.protocol)) throw new Shown('Enter a link that starts with http:// or https://.');
  if (url.origin === location.origin) {
    const res = await fetch(url).catch(() => null);
    if (!res?.ok) throw new Shown("Couldn't load that photo.");
    return res.blob();
  }
  const res = await fetch(`${PROXY}/api/image-proxy?url=${encodeURIComponent(url.href)}`).catch(() => null);
  if (!res) throw new Shown("Couldn't reach the image service. Try again, or save the photo and upload it.");
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Shown(body?.error || `Couldn't fetch that link (error ${res.status}).`);
  }
  return res.blob();
}

async function decode(blob) {
  try {
    return await createImageBitmap(blob, { imageOrientation: 'from-image', colorSpaceConversion: 'none' });
  } catch (e) {
    throw new Shown("Couldn't read that image. Try a JPEG, PNG, WebP or GIF photo.", { cause: e });
  }
}

// The whole photo squeezed to 224x224 (no crop) exactly as predict.py does it: transparent parts
// composited on white at full size, then Pillow's bilinear resize (dogs-core.js), not the canvas's.
function pixels224(bitmap) {
  const k = Math.min(1, Math.sqrt(READ_MAX / (bitmap.width * bitmap.height)));
  const w = Math.max(1, Math.round(bitmap.width * k)), h = Math.max(1, Math.round(bitmap.height * k));
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, 0, 0, w, h);
  return resizeBilinear(compositeOnWhite(ctx.getImageData(0, 0, w, h).data), w, h);
}

// The decoded (upright) photo re-encoded for display, so what you see is what the model saw.
function photoBlob(bitmap) {
  const k = Math.min(1, DISPLAY_MAX / Math.max(bitmap.width, bitmap.height));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(bitmap.width * k));
  c.height = Math.max(1, Math.round(bitmap.height * k));
  const ctx = c.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(bitmap, 0, 0, c.width, c.height);
  return new Promise((resolve, reject) => c.toBlob(b => b ? resolve(b) : reject(new Error('toBlob failed')), 'image/jpeg', 0.9));
}

let photoUrl = null;
// The photo and its tensor go on screen together, so a model switch always re-runs the photo you see.
async function setPhoto(id, blob, tensor) {
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = URL.createObjectURL(blob);
  photoInput = id;
  shownTensor = tensor;
  clearResults();
  mapsPending();
  el.photo.alt = 'The photo being classified';
  el.photo.src = photoUrl;
  el.photo.hidden = false;
  await el.photo.decode().catch(() => {});
  // The frame takes the photo's shape (within reason), so the photo fills it.
  const ar = el.photo.naturalWidth / el.photo.naturalHeight || 1.5;
  el.drop.style.setProperty('--ar', String(Math.min(2, Math.max(0.75, ar))));
  el.drop.classList.add('has-photo');
  closePick();
  syncOverlay();
}

/* ---------- Rendering ---------- */

function show(result) {
  const top = topK(result.probs, 10);
  current = {
    model: result.model, probs: result.probs, top, cams: result.cams,
    blocks: result.blocks || null, unsure: isUnsure(top), selected: top[0].index,
  };
  renderTop10();
  drawHeat();
  document.dispatchEvent(new CustomEvent('dogs:result', { detail: current }));
}

function clearResults() {
  current = null;
  el.top10.replaceChildren();
  el.top10.classList.remove('busy');
  el.nothing.hidden = false;
  el.unsure.hidden = true;
  el.which.textContent = '';
  drawHeat();
}

function renderTop10() {
  el.top10.classList.remove('busy');
  el.nothing.hidden = true;
  el.unsure.hidden = !current.unsure;
  el.which.textContent = 'by the ' + MODEL_NAME[current.model];
  el.top10.replaceChildren(...current.top.map(({ index, p }, rank) => {
    const li = document.createElement('li');
    li.dataset.index = index;
    const b = document.createElement('button');
    b.type = 'button';
    b.setAttribute('aria-pressed', String(index === current.selected));
    const pct = (100 * p).toFixed(1) + '%';
    b.innerHTML = '<span class="rk"></span><span class="name"></span><span class="pct"></span><span class="bar"><i></i></span>';
    b.querySelector('.rk').textContent = rank + 1;
    b.querySelector('.name').textContent = breeds[index] ?? `Breed ${index}`;
    b.querySelector('.pct').textContent = pct;
    b.querySelector('.bar i').style.setProperty('--w', `${(100 * p).toFixed(2)}%`);
    b.setAttribute('aria-label', `${breeds[index] ?? 'Breed ' + index}, ${pct}. Show its heatmap`);
    li.append(b);
    return li;
  }));
}

function selectBreed(index) {
  if (!current) return;
  current.selected = index;
  for (const li of el.top10.children) {
    li.firstChild.setAttribute('aria-pressed', String(Number(li.dataset.index) === index));
  }
  drawHeat();
}

// Fit the photo inside the drop zone (small photos are scaled up, at most 4x), keeping its shape.
function fitPhoto() {
  const { naturalWidth: w, naturalHeight: h } = el.photo;
  const k = Math.min(el.drop.clientWidth / w, el.drop.clientHeight / h, 4);
  el.photo.style.width = `${w * k}px`;
  el.photo.style.height = `${h * k}px`;
}

// Keep the overlay canvas exactly on the photo's box, however the photo is letterboxed.
function syncOverlay() {
  const o = el.overlay;
  if (el.photo.hidden || !el.photo.naturalWidth) {
    Object.assign(o.style, { left: '0px', top: '0px', width: '0px', height: '0px' });
    return false;
  }
  fitPhoto();
  const d = el.drop.getBoundingClientRect(), p = el.photo.getBoundingClientRect();
  Object.assign(o.style, {
    left: `${p.left - d.left}px`, top: `${p.top - d.top}px`, width: `${p.width}px`, height: `${p.height}px`,
  });
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(p.width * dpr)), h = Math.max(1, Math.round(p.height * dpr));
  if (o.width !== w || o.height !== h) { o.width = w; o.height = h; }
  return true;
}

const LUT = Array.from({ length: 256 }, (_, i) => colormap(i / 255));

// The selected breed's 7x7 map, upsampled bilinearly over the photo and coloured. It is drawn
// once per (result, breed, size); the strength slider only sets the canvas's opacity.
let drawn = null;
function drawHeat() {
  const o = el.overlay;
  const placed = syncOverlay();
  const key = current && placed ? [o.width, o.height, current.selected] : null;
  if (drawn && key && drawn.result === current && drawn.key.join() === key.join()) return;
  drawn = key && { result: current, key };
  const ctx = o.getContext('2d');
  ctx.clearRect(0, 0, o.width, o.height);
  if (!key) return;
  const cam = camFor(current.cams, current.selected);
  const W = o.width, H = o.height, n = 7;
  const img = ctx.createImageData(W, H);
  const d = img.data;
  const axis = (len) => Array.from({ length: len }, (_, i) => {
    const u = Math.min(n - 1, Math.max(0, (i + 0.5) * n / len - 0.5));
    const a = Math.min(n - 2, Math.floor(u));
    return [a, u - a];
  });
  const xs = axis(W), ys = axis(H);
  for (let y = 0, o4 = 0; y < H; y++) {
    const [y0, fy] = ys[y];
    const r0 = y0 * n, r1 = r0 + n;
    for (let x = 0; x < W; x++, o4 += 4) {
      const [x0, fx] = xs[x];
      const top = cam[r0 + x0] + (cam[r0 + x0 + 1] - cam[r0 + x0]) * fx;
      const bot = cam[r1 + x0] + (cam[r1 + x0 + 1] - cam[r1 + x0]) * fx;
      const v = top + (bot - top) * fy;
      const c = LUT[(v * 255 + 0.5) | 0];
      d[o4] = c[0]; d[o4 + 1] = c[1]; d[o4 + 2] = c[2];
      d[o4 + 3] = 255 * (0.2 + 0.8 * v);
    }
  }
  ctx.putImageData(img, 0, 0);
}

function setError(message) {
  el.error.textContent = message;
  el.error.hidden = !message;
}

function updateLoading() {
  const dl = [...downloads.entries()];
  const busy = dl.length > 0 || inputBusy || analysisBusy;
  el.loading.hidden = !busy;
  if (dl.length && !dl.every(([, p]) => p.done)) {
    const loaded = dl.reduce((a, [, p]) => a + p.loaded, 0), total = dl.reduce((a, [, p]) => a + p.total, 0);
    const mb = v => (v / 1e6).toFixed(1);
    if (total) el.loading.value = Math.min(1, loaded / total); else el.loading.removeAttribute('value');
    el.status.textContent = `Loading the ${dl.map(([m]) => MODEL_NAME[m]).join(' and ')}` + (total ? ` (${mb(loaded)} of ${mb(total)} MB)…` : '…');
  } else if (busy) {
    el.loading.removeAttribute('value');
    el.status.textContent = dl.length ? 'Starting the model…' : inputBusy && !analysisBusy ? 'Reading the photo…' : 'Looking at the photo…';
  } else {
    el.status.textContent = '';
  }
}

/* ---------- Wiring ---------- */

const quiet = p => p.catch(() => {}); // errors are already shown in #error

function preload(model) {
  getSession(model).catch(e => setError(e.message));
}

function isLink(text) {
  return /^https?:\/\/\S+$/i.test(text.trim());
}

// The ways in (file, link, samples) sit in the frame while it is empty. Over a photo they fold
// into three round buttons; the link and sample buttons float the same panel over the photo.
function openPick(focus) {
  el.pick.hidden = false;
  el.pick.classList.add('float');
  el.pickClose.hidden = false;
  el.tools.hidden = true;
  (focus === 'link' ? el.url : el.samples.querySelector('button') ?? el.url).focus({ preventScroll: true });
}

function closePick() {
  if (el.photo.hidden) return; // nothing on screen: the panel is the frame's content
  const had = el.pick.contains(document.activeElement);
  el.pick.hidden = true;
  el.pick.classList.remove('float');
  el.pickClose.hidden = true;
  el.tools.hidden = false;
  if (had) $('tool-samples').focus({ preventScroll: true });
}

$('tool-file').addEventListener('click', () => el.file.click());
$('tool-link').addEventListener('click', () => openPick('link'));
$('tool-samples').addEventListener('click', () => openPick('samples'));
el.pickClose.addEventListener('click', closePick);
el.pick.addEventListener('click', e => { if (e.target === el.pick) closePick(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !el.pick.hidden) closePick(); });

el.file.addEventListener('change', () => {
  const f = el.file.files[0];
  el.file.value = '';
  if (f) quiet(classify(f));
});

el.urlForm.addEventListener('submit', e => {
  e.preventDefault();
  const link = el.url.value.trim();
  if (link) quiet(classify(link));
});

document.addEventListener('paste', e => {
  const data = e.clipboardData;
  if (!data) return;
  const file = [...data.files].find(f => f.type.startsWith('image/')) || data.files[0];
  if (file) { e.preventDefault(); quiet(classify(file)); return; }
  const text = data.getData('text/plain');
  if (e.target.closest?.('input, textarea') || !isLink(text)) return;
  e.preventDefault();
  el.url.value = text.trim();
  quiet(classify(text.trim()));
});

// Drops anywhere on the page count, so a near miss doesn't open the photo in the tab.
// Text dragged into a field (no files) keeps its normal behaviour.
const intoField = e => e.target.closest?.('input, textarea') && !e.dataTransfer?.types.includes('Files');
document.addEventListener('dragover', e => {
  if (intoField(e)) return;
  e.preventDefault();
  el.drop.classList.add('over');
});
document.addEventListener('dragleave', e => { if (!e.relatedTarget) el.drop.classList.remove('over'); });
document.addEventListener('drop', e => {
  if (intoField(e)) return;
  e.preventDefault();
  el.drop.classList.remove('over');
  const dt = e.dataTransfer;
  if (!dt) return;
  if (dt.files.length) { quiet(classify(dt.files[0])); return; }
  const link = (dt.getData('text/uri-list') || dt.getData('text/plain')).split('\n').find(isLink);
  if (link) { el.url.value = link.trim(); quiet(classify(link.trim())); }
});

el.model.addEventListener('change', () => {
  setError('');
  if (shownTensor) quiet(analyse(shownTensor, photoInput).catch(e => { setError(e.message); throw e; }));
  else preload(el.model.value);
});

el.top10.addEventListener('click', e => {
  const li = e.target.closest('li[data-index]');
  if (li) selectBreed(Number(li.dataset.index));
});

const applyStrength = () => { el.overlay.style.opacity = String(Number(el.strength.value) / 100); };
el.strength.addEventListener('input', applyStrength);
applyStrength();
el.heat.addEventListener('change', () => {
  el.overlay.hidden = !el.heat.checked;
  el.strength.disabled = !el.heat.checked;
});

new ResizeObserver(drawHeat).observe(el.photo);
new ResizeObserver(drawHeat).observe(el.drop);

// Models load when their section comes into view: fine-tuned for Classify, scratch for Architecture
// (which then shows the feature maps of the photo on screen).
const lazy = new IntersectionObserver(entries => {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    lazy.unobserve(e.target);
    if (e.target.id === 'architecture') {
      archSeen = true;
      if (shownTensor) updateMaps(); else preload('scratch');
    } else {
      preload('finetuned');
    }
  }
}, { rootMargin: '200px' });
lazy.observe($('classify'));
lazy.observe($('architecture'));

// The preferred breeds that exist, then other breeds (in list order) up to SAMPLE_COUNT buttons.
function sampleBreeds() {
  const picked = SAMPLE_BREEDS.filter(name => breeds.includes(name));
  for (const name of breeds) {
    if (picked.length >= SAMPLE_COUNT) break;
    if (!picked.includes(name)) picked.push(name);
  }
  return picked;
}

function renderSamples() {
  for (const name of sampleBreeds()) {
    const index = breeds.indexOf(name);
    if (index < 0) continue;
    const src = samplePath(index);
    const b = document.createElement('button');
    b.type = 'button';
    b.dataset.index = index;
    b.title = name;
    b.innerHTML = '<img alt="" loading="lazy" decoding="async"><b></b>';
    b.querySelector('img').src = src;
    b.querySelector('b').textContent = name;
    b.addEventListener('click', () => quiet(classify(src)));
    el.samples.append(b);
  }
}

/* ---------- Shared helpers for the sections below ---------- */

const MODELS = [
  { key: 'finetuned', name: 'Fine-tuned', long: 'Fine-tuned EfficientNet-B0', slot: 's1' },
  { key: 'scratch', name: 'From scratch', long: 'From-scratch CNN', slot: 's2' },
];
const SVGNS = 'http://www.w3.org/2000/svg';
const pct0 = v => `${Math.round(100 * v)}%`;
const int = v => Math.round(v).toLocaleString('en-US');
const breedName = i => breeds[i] ?? `Breed ${i}`;
const samplePath = i => versioned(`model/samples/${String(i).padStart(3, '0')}.jpg`);

function h(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'text') n.textContent = v; else n.setAttribute(k, v);
  }
  n.append(...kids);
  return n;
}

function svgEl(tag, attrs = {}, text) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text != null) n.textContent = text;
  return n;
}

/* ---------- Training ---------- */

function renderGallery() {
  $('gallery').replaceChildren(...breeds.map((name, i) => {
    const img = h('img', { alt: name, loading: 'lazy', decoding: 'async', width: 64, height: 64 });
    img.src = samplePath(i);
    // tabindex -1: a tap focuses it (and shows the name) without 120 extra Tab stops.
    return h('figure', { tabindex: '-1', title: name }, img, h('figcaption', { text: name }));
  }));
}

function renderTraining(m) {
  $('placeholder-banner').hidden = !m.placeholder;
  const n = m.dataset, sum = a => a.reduce((x, y) => x + y, 0);
  const [tr, va, te] = [sum(n.train), sum(n.valid), sum(n.test)];
  $('dataset').textContent = `Stanford Dogs: ${n.train.length} breeds and ${int(tr + va + te)} photos. `
    + `${int(tr)} to train on (Train), ${int(va)} to pick the best epoch (Valid) `
    + `and ${int(te)} kept aside for the final score (Test).`;
  renderCards(m.models);
  curveModels = m.models;
  renderCurves();
  new ResizeObserver(() => renderCurves()).observe($('curves'));
  renderCurveTable(m.models);
  renderMistakes(m.models.finetuned);
  const p = m.models.finetuned.params, head = 1280 * 120 + 120;
  $('effnet-total').textContent = `${int(p)} parameters: ${int(p - head)} pretrained on ImageNet, `
    + `and ${int(head)} in the new last layer (1,280 × 120 weights plus 120 biases).`;
}

function trainingTime(sec) {
  return sec < 60 ? 'under a minute' : `${int(sec / 60)} min`;
}

function renderCards(models) {
  const device = (d, gpu) => gpu ? `a GPU (${gpu})` : ({ cuda: 'a GPU', cpu: 'a CPU' })[d] ?? d;
  $('cards').replaceChildren(...MODELS.map(({ key, long, slot }) => {
    const r = models[key];
    const best = r.epochs.reduce((b, e) => e.valid_acc > b.valid_acc ? e : b, r.epochs[0]);
    // The accuracy of the file the page really runs (package.py: shipped); older metrics only have the fp32 figure.
    const shipped = r.shipped;
    const top1 = shipped?.test_top1 ?? r.test_top1;
    const dl = h('dl', {},
      h('dt', { text: 'Parameters' }), h('dd', { text: `${(r.params / 1e6).toFixed(1)} million` }),
      h('dt', { text: 'File size' }), h('dd', { text: `${(r.onnx_bytes / 1e6).toFixed(1)} MB (${r.variant} weights)` }),
      h('dt', { text: 'Training' }), h('dd', { text: `${trainingTime(r.train_seconds)} on ${device(r.device, r.gpu)}` }),
      h('dt', { text: 'Epochs' }), h('dd', { text: `${r.epochs.length}, best Valid at epoch ${best.epoch}` }),
      ...(shipped ? [h('dt', { text: 'Test top-1 before shrinking' }), h('dd', { text: `${pct0(r.test_top1)} (PyTorch fp32)` })] : []));
    const card = h('article', { class: 'card', 'data-model': key },
      h('h3', {}, h('i', { class: `key ${slot}` }), long),
      h('div', { class: 'figs' },
        h('div', {}, h('span', { class: 'top1 big', text: pct0(top1) }),
          h('span', { class: 'l', text: shipped ? `Test top-1 (the ${shipped.variant} file you run)` : 'Test top-1' })),
        h('div', {}, h('span', { class: 'top5', text: pct0(r.test_top5) }), h('span', { class: 'l', text: 'Test top-5' }))),
      dl);
    if (key === 'finetuned') {
      const a = h('a', { href: '#overlap', text: 'Somewhat flattering' });
      card.append(h('p', { class: 'note' }, a, ': its pretraining on ImageNet may have included these Test photos.'));
    }
    return card;
  }));
}

// Learning curves: two small multiples (accuracy, loss), x = epoch, one path per model and split.
let curveModels = null, curveWidth = 0;
const PANELS = [
  { key: 'acc', title: 'Accuracy', fmt: pct0 },
  { key: 'loss', title: 'Loss (label-smoothed cross-entropy)', fmt: v => v.toFixed(2) },
];

function niceStep(raw) {
  const p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}

function renderCurves() {
  const box = $('curves');
  if (!curveModels) return;
  const width = box.clientWidth;
  if (width === curveWidth && box.childElementCount) return;
  curveWidth = width;
  const wraps = PANELS.map(() => h('div', { class: 'panel' }));
  box.replaceChildren(...wraps);
  PANELS.forEach((panel, i) => curvePanel(wraps[i], panel, curveModels));
}

// Drawn at the panel's own width (viewBox = pixels), so text stays 12px on a phone too.
function curvePanel(wrap, panel, models) {
  const W = Math.max(240, wrap.clientWidth);
  const H = Math.round(Math.min(300, Math.max(210, W * 0.58)));
  const m = { l: 46, r: 14, t: 26, b: 40 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const N = Math.max(2, ...MODELS.map(({ key }) => models[key].epochs.length));
  const series = split => `${split}_${panel.key}`;
  let top = 1, yticks = [0, 0.25, 0.5, 0.75, 1];
  if (panel.key === 'loss') {
    const max = Math.max(...MODELS.flatMap(({ key }) => models[key].epochs.flatMap(e => [e.train_loss, e.valid_loss])));
    const step = niceStep(max / 4);
    top = Math.ceil(max / step) * step;
    yticks = Array.from({ length: Math.round(top / step) + 1 }, (_, i) => i * step);
  }
  const x = e => m.l + (e - 1) / (N - 1) * pw;
  const y = v => m.t + ph - (v / top) * ph;
  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, tabindex: '0', role: 'img',
    'aria-label': `${panel.title} per epoch, train and valid, for both models. Use the arrow keys to read the values.` });
  svg.append(svgEl('text', { class: 'title', x: 0, y: 14 }, panel.title));
  const grid = svgEl('g', { class: 'grid' }), axis = svgEl('g', { class: 'axis' });
  for (const t of yticks) {
    grid.append(svgEl('line', { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }));
    axis.append(svgEl('text', { x: m.l - 8, y: y(t) + 4, 'text-anchor': 'end' }, panel.key === 'acc' ? pct0(t) : +t.toFixed(3)));
  }
  const xstep = [1, 2, 5, 10, 20, 50, 100].find(k => N / k <= Math.max(3, Math.floor(pw / 56))) ?? 100;
  const xticks = [1];
  for (let e = xstep; e <= N; e += xstep) if (e > 1) xticks.push(e);
  for (const e of xticks) axis.append(svgEl('text', { x: x(e), y: H - m.b + 18, 'text-anchor': 'middle' }, e));
  axis.append(svgEl('text', { x: m.l + pw / 2, y: H - 4, 'text-anchor': 'middle' }, 'Epoch'));
  svg.append(grid, axis);
  const lines = svgEl('g');
  for (const split of ['train', 'valid']) {
    for (const { key, slot } of MODELS) {
      const ep = models[key].epochs;
      const d = ep.map((e, i) => `${i ? 'L' : 'M'}${x(e.epoch).toFixed(1)},${y(e[series(split)]).toFixed(1)}`).join('');
      lines.append(svgEl('path', { class: `line ${slot} ${split}`, d, style: `stroke:var(--${slot})`,
        'data-model': key, 'data-series': series(split) }));
      if (split === 'valid' && ep.length) {
        const last = ep[ep.length - 1];
        lines.append(svgEl('circle', { class: 'dot', r: 4, cx: x(last.epoch), cy: y(last[series(split)]), style: `fill:var(--${slot})` }));
      }
    }
  }
  const cross = svgEl('line', { class: 'cross', y1: m.t, y2: m.t + ph, visibility: 'hidden' });
  const hit = svgEl('rect', { x: m.l - 10, y: m.t, width: pw + 20, height: ph, fill: 'transparent' });
  svg.append(cross, lines, hit);
  const tip = h('div', { class: 'tip', hidden: '' });
  wrap.append(svg, tip);

  // One tooltip lists every series at the epoch under the pointer (or chosen with the arrow keys).
  let at = null;
  const showAt = e => {
    at = Math.min(N, Math.max(1, e));
    cross.setAttribute('x1', x(at));
    cross.setAttribute('x2', x(at));
    cross.setAttribute('visibility', 'visible');
    const rows = [h('div', { class: 'h', text: `Epoch ${at}` })];
    for (const split of ['valid', 'train']) {
      for (const { key, name, slot } of MODELS) {
        const row = models[key].epochs.find(r => r.epoch === at);
        if (!row) continue;
        const keyLine = h('i', { style: `border-top-color:var(--${slot});border-top-style:${slot === 's2' ? 'dashed' : 'solid'};opacity:${split === 'train' ? 0.38 : 1}` });
        rows.push(h('div', {}, keyLine, h('b', { text: panel.fmt(row[series(split)]) }), ` ${name}, ${split === 'valid' ? 'Valid' : 'Train'}`));
      }
    }
    tip.replaceChildren(...rows);
    tip.hidden = false;
    const scale = svg.getBoundingClientRect().width / W || 1;
    const px = x(at) * scale, right = px > wrap.clientWidth / 2;
    tip.style.top = `${m.t * scale}px`;
    tip.style.left = right ? '' : `${px + 12}px`;
    tip.style.right = right ? `${wrap.clientWidth - px + 12}px` : '';
  };
  const hide = () => { at = null; tip.hidden = true; cross.setAttribute('visibility', 'hidden'); };
  svg.addEventListener('pointermove', ev => {
    const r = svg.getBoundingClientRect();
    const sx = (ev.clientX - r.left) * W / r.width;
    showAt(Math.round(1 + (sx - m.l) / pw * (N - 1)));
  });
  svg.addEventListener('pointerleave', hide);
  svg.addEventListener('blur', hide);
  svg.addEventListener('focus', () => showAt(N));
  svg.addEventListener('keydown', ev => {
    const step = { ArrowLeft: -1, ArrowRight: 1, Home: -N, End: N }[ev.key];
    if (!step) return;
    ev.preventDefault();
    showAt((at ?? N) + step);
  });
}

function renderCurveTable(models) {
  $('curve-table').replaceChildren(...MODELS.map(({ key, long }) => {
    const head = h('tr', {}, ...['Epoch', 'Train acc', 'Valid acc', 'Train loss', 'Valid loss'].map(t => h('th', { scope: 'col', text: t })));
    const rows = models[key].epochs.map(e => h('tr', {},
      h('td', { text: e.epoch }), h('td', { text: pct0(e.train_acc) }), h('td', { text: pct0(e.valid_acc) }),
      h('td', { text: e.train_loss.toFixed(3) }), h('td', { text: e.valid_loss.toFixed(3) })));
    return h('table', {}, h('caption', { text: long }), h('thead', {}, head), h('tbody', {}, ...rows));
  }));
}

function renderMistakes(r) {
  const pairs = [...r.confusions].sort((a, b) => b.count - a.count).slice(0, 8);
  const fig = i => {
    const img = h('img', { alt: '', loading: 'lazy', decoding: 'async' });
    img.src = samplePath(i);
    return h('figure', {}, img, h('figcaption', { text: breedName(i) }));
  };
  $('confusions').replaceChildren(...pairs.map(c => h('li', { class: 'pair' },
    fig(c.true), h('span', { class: 'to', 'aria-label': 'taken for', text: '→' }), fig(c.pred),
    h('p', { class: 'n', text: `mistaken ${c.count} ${c.count === 1 ? 'time' : 'times'}` }))));
  const order = r.per_breed_acc.map((acc, i) => ({ acc, i })).sort((a, b) => b.acc - a.acc || a.i - b.i);
  const bars = list => list.map(({ acc, i }) => h('li', {},
    h('span', { class: 'nm', text: breedName(i), title: breedName(i) }),
    h('span', { class: 'tr' }, h('i', { style: `--w:${(100 * acc).toFixed(1)}%` })),
    h('span', { class: 'v', text: pct0(acc) })));
  $('best').replaceChildren(...bars(order.slice(0, 5)));
  $('worst').replaceChildren(...bars(order.slice(-5).reverse()));
}

/* ---------- Architecture ---------- */

// ScratchCNN (train/model.py): five blocks of two 3x3 convs (no bias) with batch norm, then a 2x2 max pool.
const WIDTHS = [3, 32, 64, 128, 256, 512];
const blockParams = (cin, cout) => 9 * cin * cout + 9 * cout * cout + 2 * 2 * cout; // + BN scale and shift
const HEAD_PARAMS = 512 * 120 + 120;

let archSeen = false;
let mapsInput = 0; // the input whose feature maps are drawn
let mapsRun = 0;   // every scratch run made for the maps takes the next number

function buildScratchNet() {
  const slab = (spatial, ch) => h('div', { class: 'slabs' }, h('div', { class: 'slab',
    style: `height:${Math.round(7 * Math.sqrt(spatial))}px;width:${Math.round(3 * Math.sqrt(ch))}px` }));
  const cols = [h('div', { class: 'col' },
    slab(224, 3), h('span', { class: 'nm', text: 'Input' }), h('span', { class: 'shape', text: '3 × 224 × 224' }),
    h('span', { class: 'what', text: 'Your photo, as the network sees it' }), h('canvas', { id: 'seen', width: 224, height: 224 }))];
  let total = HEAD_PARAMS;
  for (let b = 1; b <= 5; b++) {
    const [cin, cout, size] = [WIDTHS[b - 1], WIDTHS[b], 224 >> b];
    const params = blockParams(cin, cout);
    total += params;
    const tiles = h('div', { class: 'tiles', role: 'img', 'aria-label': `8 of block ${b}'s ${cout} feature maps for your photo, ${size} by ${size}` });
    for (let c = 0; c < 8; c++) tiles.append(h('canvas', { class: 'tile', width: size, height: size }));
    cols.push(h('div', { class: 'col' }, slab(size, cout),
      h('span', { class: 'nm', text: `Block ${b}` }), h('span', { class: 'shape', text: `${cout} × ${size} × ${size}` }),
      h('span', { class: 'pc', text: `${int(params)} parameters` }), tiles));
  }
  cols.push(h('div', { class: 'col head' }, h('div', { class: 'slabs' }),
    h('span', { class: 'nm', text: 'Head' }), h('span', { class: 'shape', text: '512 → 120' }),
    h('span', { class: 'pc', text: `${int(HEAD_PARAMS)} parameters` }),
    h('span', { class: 'what', text: 'Global average pooling: each 7 × 7 map becomes one number. One linear layer: 120 breed scores.' })));
  $('fmaps').replaceChildren(...cols);
  const b5 = blockParams(256, 512);
  $('scratch-total').textContent = `${int(total)} parameters in all. Block 5 alone holds ${Math.round(100 * b5 / total)}% of them: `
    + 'a 3×3 filter over 512 channels has 4,608 weights.';
}

function mapsPending() {
  $('fmaps').classList.toggle('busy', mapsInput !== 0);
}

function setMapsStatus(text) {
  $('fmaps-status').textContent = text;
}

// The current photo's feature maps: from the scratch result itself, or by running the scratch
// model on the photo on screen once Architecture is in view. A newer photo wins.
function updateMaps() {
  if (current?.blocks) {
    mapsRun++;
    drawMaps(current.blocks, photoInput);
    return;
  }
  if (!archSeen || !shownTensor || mapsInput === photoInput) return;
  const input = photoInput, tensor = shownTensor, id = ++mapsRun;
  const stale = () => id !== mapsRun || input !== photoInput;
  setMapsStatus('Running the from-scratch network on your photo…');
  $('fmaps').classList.add('busy');
  run('scratch', tensor, stale).then(r => {
    if (r && !stale()) drawMaps(r.blocks, input);
  }).catch(() => {
    if (!stale()) setMapsStatus("Couldn't run the from-scratch network for the feature maps.");
  });
}

function drawMaps(blocks, input) {
  mapsInput = input;
  if (shownTensor) drawSeen(shownTensor);
  const tiles = $('fmaps').querySelectorAll('canvas.tile');
  blocks.forEach(({ dims, data }, b) => {
    const [ch, hh, ww] = dims, n = hh * ww;
    for (let c = 0; c < Math.min(8, ch); c++) {
      const cv = tiles[b * 8 + c];
      cv.width = ww;
      cv.height = hh;
      const ctx = cv.getContext('2d');
      const img = ctx.createImageData(ww, hh);
      let lo = Infinity, hi = -Infinity;
      for (let i = c * n; i < (c + 1) * n; i++) { if (data[i] < lo) lo = data[i]; if (data[i] > hi) hi = data[i]; }
      const k = hi - lo > 1e-12 ? 255 / (hi - lo) : 0;
      for (let i = 0; i < n; i++) {
        const v = Math.round((data[c * n + i] - lo) * k);
        img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = v;
        img.data[4 * i + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
      cv.dataset.drawn = '';
    }
  });
  $('fmaps').classList.remove('busy');
  setMapsStatus('');
}

// The normalised 224x224 tensor turned back into a picture.
function drawSeen(tensor) {
  const cv = $('seen'), ctx = cv.getContext('2d'), n = SIZE * SIZE;
  const img = ctx.createImageData(SIZE, SIZE);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) img.data[4 * i + c] = Math.round((tensor[c * n + i] * STD[c] + MEAN[c]) * 255);
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

document.addEventListener('dogs:result', updateMaps);

// EfficientNet-B0 (torchvision) at the level of its stages: [name, repeats, kernel, output shape].
const EFFNET = [
  ['Stem', 'conv 3×3, stride 2', '32 × 112 × 112'],
  ['MBConv1 ×1', '3×3', '16 × 112 × 112'],
  ['MBConv6 ×2', '3×3', '24 × 56 × 56'],
  ['MBConv6 ×2', '5×5', '40 × 28 × 28'],
  ['MBConv6 ×3', '3×3', '80 × 14 × 14'],
  ['MBConv6 ×3', '5×5', '112 × 14 × 14'],
  ['MBConv6 ×4', '5×5', '192 × 7 × 7'],
  ['MBConv6 ×1', '3×3', '320 × 7 × 7'],
  ['Head', 'conv 1×1', '1280 × 7 × 7'],
];

function buildEffnet() {
  const chips = EFFNET.map(([name, k, shape]) => h('div', { class: 'stage' },
    h('b', { text: name }), h('span', { text: k }), h('span', { text: shape })));
  chips.push(h('div', { class: 'stage new' }, h('b', { text: 'New last layer' }),
    h('span', { text: 'average pool, linear' }), h('span', { text: '1280 → 120' })));
  $('effnet').replaceChildren(...chips);
}

// How CAM is made, on three made-up 7x7 maps: weighted sum, then the colour map.
function buildCamFigure() {
  const blob = (cx, cy, r) => Float32Array.from({ length: 49 }, (_, i) =>
    Math.exp(-(((i % 7) - cx) ** 2 + (Math.floor(i / 7) - cy) ** 2) / (2 * r * r)));
  const maps = [blob(2, 2, 1.3), blob(5, 1, 1.0), blob(3.5, 4.5, 1.6)];
  const w = [0.9, -0.5, 0.7];
  const heat = new Float32Array(49);
  maps.forEach((m, k) => m.forEach((v, i) => { heat[i] += w[k] * v; }));
  const paint = (values, colour, cls = '') => {
    const cv = h('canvas', { width: 7, height: 7, class: cls });
    const ctx = cv.getContext('2d'), img = ctx.createImageData(7, 7);
    const lo = Math.min(...values), hi = Math.max(...values);
    values.forEach((v, i) => {
      const t = hi > lo ? (v - lo) / (hi - lo) : 0;
      const [r, g, b] = colour ? colormap(t) : [255 * t, 255 * t, 255 * t];
      img.data.set([r, g, b, 255], 4 * i);
    });
    ctx.putImageData(img, 0, 0);
    return cv;
  };
  const op = t => h('span', { class: 'op', 'aria-hidden': 'true', text: t });
  const terms = [];
  maps.forEach((m, k) => {
    if (k) terms.push(op('+'));
    terms.push(h('figure', {}, paint(m, false), h('figcaption', { text: `map ${k + 1} × ${String(w[k]).replace('-', '−')}` })));
  });
  terms.push(op('+'), op('…'));
  $('camfig').replaceChildren(h('div', { class: 'maps' }, ...terms), op('='),
    h('figure', {}, paint(heat, true, 'heatbig'), h('figcaption', { text: "one breed's heatmap" })));
}

buildScratchNet();
buildEffnet();
buildCamFigure();

/* ---------- Code ---------- */

const BROWSER_SNIPPET = `// How this page classifies a photo, condensed from dogs-page.js (maths in dogs-core.js).
import { toTensor, compositeOnWhite, resizeBilinear, softmax, topK, camFor } from './dogs-core.js';

const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const ort = await import(ORT + 'ort.wasm.min.mjs');
ort.env.wasm.wasmPaths = ORT;

// 1. Load the model once: the .onnx file as bytes, run by WebAssembly.
const bytes = new Uint8Array(await (await fetch('model/finetuned.onnx')).arrayBuffer());
const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });

// 2. The whole photo, upright, squeezed to 224x224 (no crop) with Pillow's bilinear filter,
//    scaled to [0, 1], normalised with ImageNet's mean and std, channels first.
const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image', colorSpaceConversion: 'none' });
const canvas = document.createElement('canvas');
canvas.width = bitmap.width;
canvas.height = bitmap.height;
const ctx = canvas.getContext('2d', { willReadFrequently: true });
ctx.drawImage(bitmap, 0, 0);
const rgba = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
const tensor = toTensor(resizeBilinear(compositeOnWhite(rgba), bitmap.width, bitmap.height));

// 3. Run it: 120 breed scores, and a 7x7 map per breed.
const out = await session.run({ image: new ort.Tensor('float32', tensor, [1, 3, 224, 224]) });
const probs = softmax(out.logits.data);
const top10 = topK(probs, 10); // [{ index, p }, ...], best first

// 4. The top breed's 7x7 map scaled to [0, 1]; the page stretches it over the photo
//    with bilinear smoothing and colours it.
const heat = camFor(out.cams.data, top10[0].index);
`;

const tabs = [...document.querySelectorAll('#code-tabs [role=tab]')];
let codeLoading = null;

function loadCode() {
  codeLoading ??= Promise.all(tabs.map(async tab => {
    const panel = $(tab.getAttribute('aria-controls'));
    const code = panel.querySelector('code'), copy = panel.querySelector('button.copy');
    const file = panel.dataset.file;
    if (!file) {
      code.textContent = BROWSER_SNIPPET;
      copy.disabled = false;
      return;
    }
    code.textContent = 'Loading…';
    try {
      const res = await fetch(file);
      if (!res.ok) throw new Error(`${file}: HTTP ${res.status}`);
      code.textContent = await res.text();
      copy.disabled = false;
    } catch {
      code.textContent = `Couldn't load ${file.split('/').pop()}. Follow the GitHub link above to read it.`;
    }
  }));
  return codeLoading;
}

function selectTab(tab, focus) {
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute('aria-selected', String(on));
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute('aria-controls')).hidden = !on;
  }
  if (focus) tab.focus();
  loadCode();
}

$('code-tabs').addEventListener('click', e => {
  const tab = e.target.closest('[role=tab]');
  if (tab) selectTab(tab, false);
});
$('code-tabs').addEventListener('keydown', e => {
  const i = tabs.indexOf(document.activeElement);
  if (i < 0) return;
  const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
  if (next === undefined) return;
  e.preventDefault();
  selectTab(tabs[(next + tabs.length) % tabs.length], true);
});

$('code').addEventListener('click', async e => {
  const copy = e.target.closest('button.copy');
  if (!copy) return;
  const text = copy.closest('[role=tabpanel]').querySelector('code').textContent;
  try {
    await navigator.clipboard.writeText(text);
    copy.textContent = 'Copied';
  } catch {
    copy.textContent = "Couldn't copy";
  }
  clearTimeout(copy.timer);
  copy.timer = setTimeout(() => { copy.textContent = 'Copy'; }, 2000);
});

// The three files are fetched once the Code section is near.
const nearCode = new IntersectionObserver(entries => {
  if (!entries.some(e => e.isIntersecting)) return;
  nearCode.disconnect();
  loadCode();
}, { rootMargin: '600px' });
nearCode.observe($('code'));

function endPrefill() { document.documentElement.classList.remove('prefill'); }
setTimeout(endPrefill, 10_000); // never leave the frame blank if the first photo is slow

window.dogs = {
  classify,
  show,
  get current() { return current; },
};

const breedsReady = versionReady
  .then(() => fetch(versioned('model/breeds.json')))
  .then(r => r.json())
  .then(list => {
    breeds = list;
    renderSamples();
    if (current) renderTop10();
    // A first photo, unless the reader got in first. Until it is on screen the frame shimmers instead
    // of showing the picker (the .prefill class, set before first paint in index.html).
    const choices = sampleBreeds();
    const first = breeds.indexOf(PREFILL ?? choices[Math.floor(Math.random() * choices.length)]);
    if (first >= 0 && inputRun === 0) quiet(classify(samplePath(first)).finally(endPrefill));
    else endPrefill();
  })
  .catch(() => { endPrefill(); setError("Couldn't load the list of breeds. Try reloading the page."); });

breedsReady.then(renderGallery);
Promise.all([metricsReady, breedsReady])
  .then(([m]) => renderTraining(m))
  .catch(() => {
    const p = document.createElement('p');
    p.className = 'cap';
    p.textContent = "Couldn't load the training results. Try reloading the page.";
    $('training').querySelector('h2').after(p);
  });
