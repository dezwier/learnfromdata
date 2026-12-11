// Dog Breeds page: inputs, ONNX Runtime sessions and the Classify section.
// Pure maths lives in dogs-core.js; this file owns the DOM. Later sections listen for
// the `dogs:result` event on document (detail = window.dogs.current).
import { SIZE, toTensor, softmax, topK, camFor, colormap, isUnsure, compositeOnWhite, resizeBilinear } from './dogs-core.js';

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
const DISPLAY_MAX = 1600; // long side of the photo as shown; the model always sees the whole photo at 224x224
const READ_MAX = 16_777_216; // pixels read back at full size (Safari's canvas limit); only bigger photos are pre-shrunk

const $ = id => document.getElementById(id);
const el = {
  drop: $('drop'), file: $('file'), urlForm: $('url-form'), url: $('url'), samples: $('samples'),
  photo: $('photo'), overlay: $('overlay'), empty: $('empty'), strength: $('strength'), heat: $('heat-toggle'),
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
    const [ort, bytes] = await Promise.all([
      loadOrt(),
      download(`model/${model}.onnx`, p => { downloads.set(model, p); updateLoading(); }),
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
  el.photo.alt = 'The photo being classified';
  el.photo.src = photoUrl;
  el.photo.hidden = false;
  el.empty.hidden = true;
  await el.photo.decode().catch(() => {});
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
    b.querySelector('.bar i').style.width = `max(2px, ${(100 * p).toFixed(2)}%)`;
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

// Models load when their section comes into view: fine-tuned for Classify, scratch for Architecture.
const lazy = new IntersectionObserver(entries => {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    lazy.unobserve(e.target);
    preload(e.target.id === 'architecture' ? 'scratch' : 'finetuned');
  }
}, { rootMargin: '200px' });
lazy.observe($('classify'));
lazy.observe($('architecture'));

function renderSamples() {
  for (const name of SAMPLE_BREEDS) {
    const index = breeds.indexOf(name);
    if (index < 0) continue;
    const src = `model/samples/${String(index).padStart(3, '0')}.jpg`;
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

window.dogs = {
  classify,
  show,
  get current() { return current; },
};

fetch('model/breeds.json')
  .then(r => r.json())
  .then(list => {
    breeds = list;
    renderSamples();
    if (current) renderTop10();
  })
  .catch(() => setError("Couldn't load the list of breeds. Try reloading the page."));
