// Playwright tests for the Dog Breeds page (Classify section).
// Serves artifacts/dog-breeds/ with python's http.server and uses the committed model files.
// The image proxy is mocked with page.route; ONNX Runtime Web itself comes from jsDelivr.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { startStatic } from './helpers.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PY = process.env.DOGS_PY ?? 'python3'; // needs Pillow
const T = { timeout: 60_000 };

let server, browser, context, base, dir;
const fx = {};

before(async () => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'dogs-page-'));
  // 40x20 stored pixels with EXIF Orientation 6 (shown rotated: 20 wide, 40 tall); a 2000x300 panorama.
  execFileSync(PY, ['-c', `
import sys
from PIL import Image
d = sys.argv[1]
im = Image.new('RGB', (40, 20), (200, 40, 40))
im.paste((40, 40, 200), (20, 0, 40, 20))
exif = Image.Exif()
exif[0x0112] = 6
im.save(d + '/exif6.jpg', exif=exif)
pano = Image.linear_gradient('L').resize((2000, 300)).convert('RGB')
pano.save(d + '/pano.jpg')
`, dir]);
  fs.writeFileSync(path.join(dir, 'text.jpg'), 'this is a text file, not a photo\n');
  for (const f of ['exif6.jpg', 'pano.jpg', 'text.jpg']) fx[f] = path.join(dir, f);
  fx.sample = path.join(root, 'model/samples/000.jpg');

  ({ server, base } = await startStatic(root));
  browser = await chromium.launch();
  // One context for all tests so ONNX Runtime's wasm is fetched from jsDelivr once.
  context = await browser.newContext({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 });
});

after(async () => {
  await browser?.close();
  server?.kill();
  if (dir) fs.rmSync(dir, { recursive: true, force: true });
});

// Pages open with an empty frame (?sample=none) unless a test asks for the first photo the page fills in.
async function open(query = '', { prefill = false } = {}) {
  if (!prefill && !query.includes('sample=')) query += (query ? '&' : '?') + 'sample=none';
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.done = async () => { await page.close(); assert.deepEqual(errors, [], 'no uncaught page errors'); };
  await page.goto(base + 'index.html' + query);
  await page.waitForFunction(() => window.dogs);
  return page;
}

// Runs action and resolves with the detail of the next dogs:result event.
async function nextResult(page, action) {
  await page.evaluate(() => {
    window.__next = new Promise(r => document.addEventListener('dogs:result', e => r({ model: e.detail.model }), { once: true }));
  });
  await action();
  const r = await page.evaluate(() => window.__next);
  await page.locator('#loading').waitFor({ state: 'hidden' });
  return r;
}

const overlayAlpha = page => page.evaluate(() => {
  const c = document.getElementById('overlay');
  if (!c.width || !c.height) return 0;
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
  let s = 0;
  for (let i = 3; i < d.length; i += 4) s += d[i];
  return s;
});

const overlayPixels = page => page.evaluate(() => {
  const c = document.getElementById('overlay');
  return Array.from(c.getContext('2d').getImageData(0, 0, c.width, c.height).data);
});

const fileAsBlob = (page, file, name) => page.evaluateHandle(([b64, name]) => {
  const bytes = Uint8Array.from(atob(b64), ch => ch.charCodeAt(0));
  return new File([bytes], name, { type: 'image/jpeg' });
}, [fs.readFileSync(file).toString('base64'), name]);

// The placeholder fine-tuned model ignores its input (flat heatmaps, the same scores for every photo),
// so tests that need photo-dependent output use the from-scratch model.
async function useScratch(page) {
  await page.locator('#model-switch').selectOption('scratch');
  await page.waitForFunction(() => document.getElementById('loading').hidden);
}

const box = async loc => loc.evaluate(el => { const r = el.getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; });

test('sample click gives the top 10 and draws the heatmap', T, async () => {
  const page = await open();
  await nextResult(page, () => page.locator('#samples button[data-index]').first().click());
  const rows = page.locator('#top10 li');
  assert.equal(await rows.count(), 10);
  const pcts = await page.locator('#top10 li .pct').allTextContents();
  const sum = pcts.map(t => parseFloat(t)).reduce((a, b) => a + b, 0);
  assert.ok(sum > 0 && sum <= 100.5, `percentages sum to ${sum}`);
  assert.ok((await page.locator('#top10 li .name').first().textContent()).trim().length > 0);
  assert.ok(await overlayAlpha(page) > 0, 'overlay has non-transparent pixels');
  assert.equal(await page.evaluate(() => window.dogs.current.model), 'finetuned');
  await page.done();
});

test('upload a JPEG through the file picker', T, async () => {
  const page = await open();
  await nextResult(page, () => page.locator('#file').setInputFiles(fx.sample));
  assert.equal(await page.locator('#top10 li').count(), 10);
  assert.ok(await page.locator('#photo').evaluate(img => img.complete && img.naturalWidth > 0));
  await page.done();
});

test('strength sets the overlay opacity (0 is transparent), and the switch hides it', T, async () => {
  const page = await open();
  await nextResult(page, () => page.locator('#samples button[data-index]').first().click());
  assert.equal(await page.locator('#strength').inputValue(), '55');
  const opacity = () => page.locator('#overlay').evaluate(c => getComputedStyle(c).opacity);
  assert.equal(await opacity(), '0.55');
  await page.locator('#strength').fill('0');
  assert.equal(await opacity(), '0');
  await page.locator('#strength').fill('80');
  assert.equal(await opacity(), '0.8');
  assert.ok(await overlayAlpha(page) > 0);
  await page.locator('#heat-toggle').uncheck();
  assert.ok(await page.locator('#overlay').isHidden());
  await page.done();
});

test('clicking the second row marks it and redraws the heatmap', T, async () => {
  const page = await open();
  await useScratch(page);
  await nextResult(page, () => page.locator('#samples button[data-index]').first().click());
  const before = await overlayPixels(page);
  const second = page.locator('#top10 li').nth(1);
  assert.equal(await page.locator('#top10 li button').first().getAttribute('aria-pressed'), 'true');
  await second.click();
  assert.equal(await second.locator('button').getAttribute('aria-pressed'), 'true');
  assert.equal(await page.locator('#top10 li button').first().getAttribute('aria-pressed'), 'false');
  const after = await overlayPixels(page);
  assert.notDeepEqual(after, before);
  await page.done();
});

test('model switch to scratch gives a result from scratch', T, async () => {
  const page = await open();
  await nextResult(page, () => page.locator('#samples button[data-index]').first().click());
  const r = await nextResult(page, () => page.locator('#model-switch').selectOption('scratch'));
  assert.equal(r.model, 'scratch');
  assert.equal(await page.evaluate(() => window.dogs.current.model), 'scratch');
  assert.equal(await page.locator('#top10 li').count(), 10);
  await page.done();
});

test('undecodable file shows error', T, async () => {
  const page = await open();
  await page.locator('#file').setInputFiles(fx['text.jpg']);
  await page.locator('#error').waitFor({ state: 'visible' });
  assert.match(await page.locator('#error').textContent(), /Couldn't read that image/);
  await page.locator('#loading').waitFor({ state: 'hidden' });
  assert.equal(await page.locator('#top10 li').count(), 0);
  await page.done();
});

test('exif photo is upright', T, async () => {
  const page = await open();
  await nextResult(page, () => page.locator('#file').setInputFiles(fx['exif6.jpg']));
  const [w, h] = await page.locator('#photo').evaluate(img => [img.naturalWidth, img.naturalHeight]);
  assert.ok(h > w, `photo is ${w}x${h}, expected portrait`);
  await page.done();
});

test('overlay matches image box for panorama', T, async () => {
  const page = await open();
  await nextResult(page, () => page.locator('#file').setInputFiles(fx['pano.jpg']));
  for (const width of [1280, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await page.waitForTimeout(150);
    const p = await box(page.locator('#photo'));
    const o = await box(page.locator('#overlay'));
    assert.ok(p[2] > p[3] * 5, `photo box ${p} is a panorama`);
    p.forEach((v, i) => assert.ok(Math.abs(v - o[i]) <= 1, `at ${width}px overlay ${o} vs photo ${p}`));
  }
  await page.done();
});

test('latest input wins', T, async () => {
  const page = await open();
  await useScratch(page);
  // A arrives through the (mocked) proxy and is slow; B is a file that comes right after it.
  await page.route('**/api/image-proxy**', async route => {
    await new Promise(r => setTimeout(r, 1500));
    await route.fulfill({ status: 200, contentType: 'image/jpeg', body: fs.readFileSync(fx['pano.jpg']) });
  });
  const b = await fileAsBlob(page, fx['exif6.jpg'], 'b.jpg');
  const a = await fileAsBlob(page, fx['pano.jpg'], 'a.jpg');
  const topOf = f => page.evaluate(async f => (await window.dogs.classify(f)).top, f);
  const bAlone = await topOf(b);
  const aAlone = await topOf(a);
  assert.notDeepEqual(aAlone, bAlone, 'A and B give different results');

  const [ra, rb] = await page.evaluate(async b => {
    const pa = window.dogs.classify('https://dogs.example/a.jpg');
    const pb = window.dogs.classify(b);
    return Promise.all([pa, pb]);
  }, b);
  assert.equal(ra, null, 'the superseded run resolves to null');
  assert.deepEqual(rb.top, bAlone);
  await page.waitForTimeout(300);
  assert.deepEqual(await page.evaluate(() => window.dogs.current.top), bAlone);
  const [w, h] = await page.locator('#photo').evaluate(img => [img.naturalWidth, img.naturalHeight]);
  assert.ok(h > w, `final photo is ${w}x${h}: B (portrait), not A (panorama)`);
  await page.done();
});

test('switching the model mid-run shows only the latest model', T, async () => {
  const page = await open();
  const sample = await fileAsBlob(page, fx.sample, 's.jpg');
  const pano = await fileAsBlob(page, fx['pano.jpg'], 'p.jpg');
  await page.evaluate(s => window.dogs.classify(s), sample); // a fine-tuned result is on screen
  // Classify the panorama with the fine-tuned model and switch to scratch while that run is in flight.
  const first = await page.evaluate(async p => {
    window.__models = [];
    document.addEventListener('dogs:result', e => window.__models.push(e.detail.model));
    const list = document.getElementById('top10'), sw = document.getElementById('model-switch');
    const started = new Promise(r => new MutationObserver((_, o) => {
      if (list.classList.contains('busy')) { o.disconnect(); r(); }
    }).observe(list, { attributes: true, attributeFilter: ['class'] }));
    const first = window.dogs.classify(p);
    await started;
    sw.value = 'scratch';
    sw.dispatchEvent(new Event('change'));
    return first;
  }, pano);
  assert.equal(first, null, 'the fine-tuned run was dropped');
  await page.waitForFunction(() => window.dogs.current?.model === 'scratch' && document.getElementById('loading').hidden);
  await page.waitForTimeout(300);
  assert.deepEqual(await page.evaluate(() => window.__models), ['scratch'], 'only the scratch result was shown');
  const mixed = await page.evaluate(() => window.dogs.current.top);
  const alone = await page.evaluate(async p => (await window.dogs.classify(p)).top, pano);
  assert.deepEqual(mixed, alone);
  const [w, h] = await page.locator('#photo').evaluate(img => [img.naturalWidth, img.naturalHeight]);
  assert.ok(w > h * 5, 'the panorama is on screen');
  await page.done();
});

test('URL form shows proxy errors and classifies a proxied image', T, async () => {
  const page = await open();
  let status = 415;
  await page.route('**/api/image-proxy**', route => status === 415
    ? route.fulfill({ status: 415, contentType: 'application/json', body: JSON.stringify({ error: "That link isn't an image." }) })
    : route.fulfill({ status: 200, contentType: 'image/jpeg', body: fs.readFileSync(fx.sample) }));
  await page.locator('#url').fill('https://dogs.example/not-a-dog.txt');
  await page.locator('#url-form button[type=submit]').click();
  await page.locator('#error').waitFor({ state: 'visible' });
  assert.equal((await page.locator('#error').textContent()).trim(), "That link isn't an image.");
  await page.locator('#loading').waitFor({ state: 'hidden' });

  status = 200;
  await page.locator('#url').fill('https://dogs.example/dog.jpg');
  await nextResult(page, () => page.locator('#url-form button[type=submit]').click());
  assert.equal(await page.locator('#top10 li').count(), 10);
  assert.ok(await page.locator('#error').isHidden());
  await page.done();
});

// Ruling R8: ?proxy= is honoured only for loopback hosts; anything else falls back to the page's origin.
for (const [proxy, expected] of [['https://evil.example', 'own'], ['http://localhost:9', 'http://localhost:9']]) {
  test(`?proxy=${proxy} sends URL photos to ${expected === 'own' ? "the page's own origin" : proxy}`, T, async () => {
    const page = await open('?proxy=' + encodeURIComponent(proxy));
    const target = expected === 'own' ? new URL(base).origin : expected;
    const hits = [];
    await page.route('**/api/image-proxy**', route => {
      hits.push(new URL(route.request().url()).origin);
      return route.fulfill({ status: 200, contentType: 'image/jpeg', body: fs.readFileSync(fx.sample) });
    });
    await page.locator('#url').fill('https://dogs.example/dog.jpg');
    await nextResult(page, () => page.locator('#url-form button[type=submit]').click());
    assert.deepEqual(hits, [target]);
    await page.done();
  });
}

test('paste and drop are accepted', T, async () => {
  const page = await open();
  const file = await fileAsBlob(page, fx.sample, 'pasted.jpg');
  await nextResult(page, () => page.evaluate(f => {
    const dt = new DataTransfer();
    dt.items.add(f);
    document.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true }));
  }, file));
  assert.equal(await page.locator('#top10 li').count(), 10);
  const pano = await fileAsBlob(page, fx['pano.jpg'], 'dropped.jpg');
  await nextResult(page, () => page.evaluate(f => {
    const dt = new DataTransfer();
    dt.items.add(f);
    document.getElementById('drop').dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
  }, pano));
  const [w, h] = await page.locator('#photo').evaluate(img => [img.naturalWidth, img.naturalHeight]);
  assert.ok(w > h * 5, 'the dropped panorama is shown');
  await page.done();
});

test('text dragged into the link field is left to the browser', T, async () => {
  const page = await open();
  const prevented = await page.evaluate(() => {
    const dt = new DataTransfer();
    dt.setData('text/plain', 'https://dogs.example/dog.jpg');
    const ev = new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true });
    document.getElementById('url').dispatchEvent(ev);
    return ev.defaultPrevented;
  });
  assert.equal(prevented, false);
  await page.done();
});

test('unsure note follows the top probability', T, async () => {
  const page = await open();
  const show = top => page.evaluate(top => {
    const probs = new Float32Array(120).fill((1 - top) / 119);
    probs[7] = top;
    window.dogs.show({ model: 'finetuned', probs, cams: new Float32Array(120 * 49) });
  }, top);
  await show(0.2);
  assert.ok(await page.locator('#unsure').isVisible());
  assert.ok(await page.evaluate(() => // above the list, so it sits next to the photo on phones
    document.getElementById('unsure').compareDocumentPosition(document.getElementById('top10')) & Node.DOCUMENT_POSITION_FOLLOWING));
  assert.equal(await page.locator('#top10 li').first().getAttribute('data-index'), '7');
  await show(0.9);
  assert.ok(await page.locator('#unsure').isHidden());
  await page.done();
});

/* ---------- Training, Architecture and Code (Task 8) ---------- */

const metrics = JSON.parse(fs.readFileSync(path.join(root, 'model/metrics.json'), 'utf8'));
const CREDIT = 'Photos: Stanford Dogs dataset (Khosla et al., 2011), from ImageNet, for non-commercial research and education.';

test('Training cards show Test top-1 from metrics.json as a percentage', T, async () => {
  const page = await open();
  for (const m of ['finetuned', 'scratch']) {
    const top1 = page.locator(`#cards [data-model=${m}] .top1`);
    await top1.waitFor();
    const shown = metrics.models[m].shipped?.test_top1 ?? metrics.models[m].test_top1;
    assert.equal((await top1.textContent()).trim(), `${Math.round(100 * shown)}%`);
  }
  await page.done();
});

// Opens the page with a mocked metrics.json, so these tests do not depend on the shipped file.
async function openWithMetrics(m) {
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.done = async () => { await page.close(); assert.deepEqual(errors, [], 'no uncaught page errors'); };
  await page.route('**/model/metrics.json*', route => route.fulfill({ contentType: 'application/json', body: JSON.stringify(m) }));
  await page.goto(base + 'index.html');
  await page.waitForFunction(() => window.dogs);
  return page;
}

test('cards show the shipped file top-1 and the GPU name when metrics have them', T, async () => {
  const m = structuredClone(metrics);
  for (const k of ['finetuned', 'scratch']) {
    m.models[k].shipped = { variant: 'int8', bytes: 1234567, test_top1: 0.4321 };
    m.models[k].test_top1 = 0.5;
    m.models[k].device = 'cuda';
    m.models[k].gpu = 'Tesla T4';
  }
  const page = await openWithMetrics(m);
  const card = page.locator('#cards [data-model=finetuned]');
  await card.locator('.top1').waitFor();
  assert.equal((await card.locator('.top1').textContent()).trim(), '43%');
  assert.match(await card.locator('.l').first().textContent(), /int8 file/);
  const text = await card.textContent();
  assert.match(text, /a GPU \(Tesla T4\)/);
  assert.match(text, /50% \(PyTorch fp32\)/);
  await page.done();
});

test('cards fall back to the PyTorch Test top-1 without a shipped entry', T, async () => {
  const m = structuredClone(metrics);
  for (const k of ['finetuned', 'scratch']) { delete m.models[k].shipped; m.models[k].test_top1 = 0.5; delete m.models[k].gpu; }
  const page = await openWithMetrics(m);
  const card = page.locator('#cards [data-model=scratch]');
  await card.locator('.top1').waitFor();
  assert.equal((await card.locator('.top1').textContent()).trim(), '50%');
  assert.equal((await card.locator('.l').first().textContent()).trim(), 'Test top-1');
  await page.done();
});

test('learning curves have one path per model per series', T, async () => {
  const page = await open();
  await page.locator('#curves svg').first().waitFor();
  for (const m of ['finetuned', 'scratch']) {
    for (const s of ['train_acc', 'valid_acc', 'train_loss', 'valid_loss']) {
      const p = page.locator(`#curves path.line[data-model=${m}][data-series=${s}]`);
      assert.equal(await p.count(), 1, `${m} ${s}`);
      const points = (await p.getAttribute('d')).match(/[ML]/g).length;
      assert.equal(points, metrics.models[m].epochs.length, `${m} ${s} has a point per epoch`);
    }
  }
  await page.done();
});

test('placeholder banner shows with placeholder metrics', T, async () => {
  const page = await openWithMetrics({ ...metrics, placeholder: true });
  const banner = page.locator('#placeholder-banner');
  await banner.waitFor({ state: 'visible' });
  assert.equal((await banner.textContent()).trim(), 'Placeholder model: real training results coming');
  await page.done();
});

test('placeholder banner is hidden for real metrics', T, async () => {
  const page = await openWithMetrics({ ...metrics, placeholder: undefined });
  await page.locator('#cards [data-model=finetuned] .top1').waitFor();
  assert.ok(await page.locator('#placeholder-banner').isHidden());
  await page.done();
});

const tiles = page => page.locator('#fmaps canvas.tile[data-drawn]');
const tilePixels = page => page.evaluate(() => [...document.querySelectorAll('#fmaps canvas.tile')]
  .map(c => Array.from(c.getContext('2d').getImageData(0, 0, c.width, c.height).data.filter((_, i) => i % 4 === 0))));

test('after classifying a sample, Architecture draws 40 feature tiles', T, async () => {
  const page = await open();
  await nextResult(page, () => page.locator('#samples button[data-index]').first().click());
  assert.equal(await page.evaluate(() => window.dogs.current.model), 'finetuned');
  await page.locator('#architecture').scrollIntoViewIfNeeded();
  await page.waitForFunction(() => document.querySelectorAll('#fmaps canvas.tile[data-drawn]').length === 40);
  const sizes = await tiles(page).evaluateAll(cs => cs.map(c => c.width));
  assert.deepEqual(sizes, [112, 56, 28, 14, 7].flatMap(s => Array(8).fill(s)));
  await page.done();
});

test('feature tiles for a fine-tuned result come from the photo on screen', T, async () => {
  const page = await open();
  await page.locator('#architecture').scrollIntoViewIfNeeded();
  const pano = await fileAsBlob(page, fx['pano.jpg'], 'p.jpg');
  const sample = await fileAsBlob(page, fx.sample, 's.jpg');
  await page.evaluate(([a, b]) => { window.dogs.classify(a); return window.dogs.classify(b); }, [sample, pano]);
  await page.waitForFunction(() => document.querySelectorAll('#fmaps canvas.tile[data-drawn]').length === 40);
  await page.waitForTimeout(300);
  const fromFinetuned = await tilePixels(page);
  // The scratch model's own result for the same photo carries its blocks directly.
  await nextResult(page, () => page.locator('#model-switch').selectOption('scratch'));
  await page.waitForFunction(() => document.querySelectorAll('#fmaps canvas.tile[data-drawn]').length === 40);
  assert.deepEqual(await tilePixels(page), fromFinetuned);
  await page.done();
});

// The visible panel's file has arrived (its copy button is enabled once the text is in).
const codeLoaded = page => page.waitForFunction(() =>
  document.querySelector('#code [role=tabpanel]:not([hidden]) button.copy')?.disabled === false);

test('code is fetched only near the Code section', T, async () => {
  const page = await context.newPage();
  const asked = [];
  page.on('request', r => { if (/\/train\/\w+\.py$/.test(r.url())) asked.push(r.url()); });
  await page.goto(base + 'index.html');
  await page.waitForFunction(() => window.dogs);
  await page.waitForTimeout(500);
  assert.deepEqual(asked, []);
  await page.locator('#code').scrollIntoViewIfNeeded();
  await page.locator('#code pre code').first().waitFor();
  await codeLoaded(page);
  assert.ok(asked.length > 0);
  await page.close();
});

test('Code tab predict.py shows the file and copies it', T, async () => {
  const file = fs.readFileSync(path.join(root, 'train/predict.py'), 'utf8');
  await context.grantPermissions(['clipboard-read', 'clipboard-write'], { origin: new URL(base).origin });
  const page = await open();
  const tab = page.getByRole('tab', { name: 'predict.py' });
  await tab.click();
  assert.equal(await tab.getAttribute('aria-selected'), 'true');
  const panel = page.locator('#code [role=tabpanel]:not([hidden])');
  await codeLoaded(page);
  const text = await panel.locator('pre code').textContent();
  assert.equal(text.split('\n')[0], file.split('\n')[0]);
  assert.equal(await panel.locator('a[href*=github]').getAttribute('href'),
    'https://github.com/dezwier/learnfromdata/blob/main/artifacts/dog-breeds/train/predict.py');
  await panel.locator('button.copy').click();
  await page.waitForFunction(() => document.querySelector('#code [role=tabpanel]:not([hidden]) button.copy').textContent.includes('Copied'));
  assert.equal(await page.evaluate(() => navigator.clipboard.readText()), file);
  await page.done();
});

test('Code tabs follow the arrow keys', T, async () => {
  const page = await open();
  const tabs = page.getByRole('tab');
  assert.equal(await tabs.count(), 4);
  await tabs.first().focus();
  await page.keyboard.press('ArrowRight');
  assert.equal(await tabs.nth(1).getAttribute('aria-selected'), 'true');
  assert.equal(await page.evaluate(() => document.activeElement.getAttribute('role')), 'tab');
  await page.keyboard.press('ArrowLeft');
  await page.keyboard.press('ArrowLeft');
  assert.equal(await tabs.nth(3).getAttribute('aria-selected'), 'true');
  assert.ok(await page.locator(`#${await tabs.nth(3).getAttribute('aria-controls')}`).isVisible());
  await page.done();
});

test('credit line is on the page verbatim', T, async () => {
  const page = await open();
  const footer = (await page.locator('footer').textContent()).replace(/\s+/g, ' ');
  assert.ok(footer.includes(CREDIT), footer);
  await page.done();
});

/* ---------- Final review fixes ---------- */

// Opens the page with mocked metrics.json and breeds.json, recording the model-folder requests.
async function openMocked({ m = metrics, breeds, asked = [] } = {}) {
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.done = async () => { await page.close(); assert.deepEqual(errors, [], 'no uncaught page errors'); };
  page.on('request', r => { if (/\/model\//.test(r.url())) asked.push({ url: r.url(), cache: r.headers()['cache-control'] }); });
  await page.route('**/model/metrics.json*', route => route.fulfill({ contentType: 'application/json', body: JSON.stringify(m) }));
  if (breeds) await page.route('**/model/breeds.json*', route => route.fulfill({ contentType: 'application/json', body: JSON.stringify(breeds) }));
  await page.goto(base + 'index.html?sample=none');
  await page.waitForFunction(() => window.dogs);
  return page;
}

test('model files, breeds list and samples are requested with the metrics version', T, async () => {
  const asked = [];
  const page = await openMocked({ m: { ...metrics, generated: '2031-02-03T04:05:06Z' }, asked });
  await nextResult(page, () => page.locator('#samples button[data-index]').first().click());
  await page.waitForFunction(() => document.querySelectorAll('#gallery img').length > 0);
  const v = '?v=2031-02-03T04%3A05%3A06Z';
  const urls = asked.map(a => a.url.replace(base, ''));
  assert.ok(urls.includes('model/breeds.json' + v), urls.join('\n'));
  assert.ok(urls.includes('model/finetuned.onnx' + v), urls.join('\n'));
  const samples = urls.filter(u => u.startsWith('model/samples/'));
  assert.ok(samples.length > 0 && samples.every(u => u.endsWith(v)), samples.join('\n'));
  await page.done();
});

test('metrics.json is fetched without trusting the cache, and before the files it versions', T, async () => {
  const asked = [];
  const page = await context.newPage();
  await page.addInitScript(() => {
    const real = window.fetch;
    window.__fetches = [];
    window.fetch = (input, init) => { window.__fetches.push([String(input), init?.cache]); return real(input, init); };
  });
  page.on('request', r => { if (/\/model\//.test(r.url())) asked.push(r.url()); });
  await page.goto(base + 'index.html');
  await page.waitForFunction(() => document.querySelectorAll('#gallery img').length > 0);
  const i = asked.findIndex(u => u.includes('/model/metrics.json'));
  const j = asked.findIndex(u => u.includes('/model/breeds.json'));
  assert.ok(i >= 0 && i < j, 'metrics.json is requested first');
  const fetches = await page.evaluate(() => window.__fetches);
  assert.deepEqual(fetches.find(([u]) => u.includes('metrics.json')), ['model/metrics.json', 'no-cache']);
  await page.close();
});

test('the page script and its core import share one version literal', T, async () => {
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  const js = fs.readFileSync(path.join(root, 'dogs-page.js'), 'utf8');
  const tag = html.match(/<script type="module" src="dogs-page\.js\?v=([^"]+)"/)?.[1];
  const imp = js.match(/from '\.\/dogs-core\.js\?v=([^']+)'/)?.[1];
  assert.ok(tag, 'script tag is versioned');
  assert.equal(imp, tag);
  const page = await open();
  assert.ok(await page.evaluate(() => performance.getEntriesByType('resource').some(e => /dogs-core\.js\?v=/.test(e.name))));
  await page.done();
});

test('the fine-tuned accuracy figures carry the ImageNet-overlap note', T, async () => {
  const page = await open();
  for (const id of ['perbreed-note', 'curves-note']) {
    const link = page.locator(`#${id} a[href="#overlap"]`);
    assert.equal(await link.count(), 1, id);
  }
  assert.equal(await page.locator('#overlap').count(), 1);
  await page.done();
});

test('sample buttons fall back to other breeds when preferred names are missing', T, async () => {
  const names = Array.from({ length: 120 }, (_, i) => `Breed ${String(i).padStart(3, '0')}`);
  let page = await openMocked({ breeds: names });
  await page.locator('#samples button[data-index]').first().waitFor();
  assert.deepEqual(await page.locator('#samples button[data-index]').evaluateAll(bs => bs.map(b => b.dataset.index)),
    ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']);
  await page.done();
  // Some preferred names present: they come first, in the preferred order, then the others fill up to ten.
  const mixed = names.slice();
  mixed[50] = 'Samoyed'; mixed[60] = 'Pug';
  page = await openMocked({ breeds: mixed });
  await page.locator('#samples button[data-index]').first().waitFor();
  assert.deepEqual(await page.locator('#samples button[data-index]').evaluateAll(bs => bs.map(b => b.dataset.index)),
    ['60', '50', '0', '1', '2', '3', '4', '5', '6', '7']);
  await page.done();
});

test('the page opens with a sample photo classified, in a frame of its shape', T, async () => {
  const page = await open('?sample=Golden%20Retriever', { prefill: true });
  await page.locator('#top10 li').first().waitFor({ timeout: 60_000 });
  await page.locator('#loading').waitFor({ state: 'hidden' });
  assert.ok(await page.locator('#pick').isHidden(), 'the picker folds away over a photo');
  assert.ok(await page.locator('#tools').isVisible(), 'the round buttons show');
  const [, , dw, dh] = await box(page.locator('#drop'));
  const [, , pw, ph] = await box(page.locator('#photo'));
  assert.ok(Math.abs(dw - pw) <= 2 && Math.abs(dh - ph) <= 2, `photo ${pw}x${ph} fills the frame ${dw}x${dh}`);
  await page.done();
});

test('over a photo, the round buttons float the picker, and Escape or a sample folds it again', T, async () => {
  const page = await open();
  assert.ok(await page.locator('#pick').isVisible(), 'empty frame shows the picker');
  assert.ok(await page.locator('#tools').isHidden());
  await nextResult(page, () => page.locator('#samples button[data-index]').first().click());
  assert.ok(await page.locator('#pick').isHidden());
  await page.locator('#tool-samples').click();
  assert.ok(await page.locator('#pick').isVisible());
  assert.ok(await page.locator('#pick-close').isVisible());
  await page.keyboard.press('Escape');
  assert.ok(await page.locator('#pick').isHidden());
  await page.locator('#tool-link').click();
  assert.equal(await page.evaluate(() => document.activeElement.id), 'url');
  await page.locator('#pick-close').click();
  assert.ok(await page.locator('#pick').isHidden());
  await page.locator('#tool-samples').click();
  await nextResult(page, () => page.locator('#samples button[data-index]').nth(1).click());
  assert.ok(await page.locator('#pick').isHidden());
  assert.ok(await page.locator('#tools').isVisible());
  await page.done();
});

test('score bars fill from the left edge of their track, in the site gold', T, async () => {
  const page = await open();
  await nextResult(page, () => page.locator('#samples button[data-index]').first().click());
  for (const li of await page.locator('#top10 li').all()) {
    const [tx] = await box(li.locator('.bar'));
    const [fx] = await box(li.locator('.bar i'));
    assert.ok(Math.abs(tx - fx) < 0.5, `fill starts at ${fx}, track at ${tx}`);
  }
  const gold = await page.locator('#top10 li button[aria-pressed=true] .bar i').evaluate(i => getComputedStyle(i).backgroundColor);
  assert.equal(gold, 'rgb(141, 94, 18)');
  await page.done();
});

test('on first visit the empty picker never flashes before the sample photo', T, async () => {
  const page = await context.newPage();
  await page.addInitScript(() => {
    window.__pickSeen = false;
    const look = () => {
      const pick = document.getElementById('pick'), photo = document.getElementById('photo');
      if (pick && pick.checkVisibility({ visibilityProperty: true }) && photo?.hidden) window.__pickSeen = true;
      if (!photo || photo.hidden) requestAnimationFrame(look);
    };
    requestAnimationFrame(look);
  });
  await page.goto(base + 'index.html');
  await page.locator('#photo').waitFor({ state: 'visible', timeout: 60_000 });
  assert.equal(await page.evaluate(() => window.__pickSeen), false);
  await page.locator('#top10 li').first().waitFor({ timeout: 60_000 });
  assert.equal(await page.evaluate(() => document.documentElement.classList.contains('prefill')), false);
  await page.close();
});

test('the first photo is a random one of the sample buttons', T, async () => {
  for (const [r, pick] of [[0, 0], [0.999, -1]]) {
    const page = await context.newPage();
    await page.addInitScript(r => {
      Math.random = () => r;
      const real = window.fetch;
      window.__samples = [];
      window.fetch = (input, init) => {
        if (/\/samples\//.test(String(input))) window.__samples.push(String(input));
        return real(input, init);
      };
    }, r);
    await page.goto(base + 'index.html');
    await page.locator('#top10 li').first().waitFor({ timeout: 60_000 });
    const buttons = await page.locator('#samples button[data-index]').evaluateAll(bs => bs.map(b => Number(b.dataset.index)));
    const want = buttons.at(pick);
    const got = await page.evaluate(() => window.__samples[0]);
    assert.match(got, new RegExp(`/samples/${String(want).padStart(3, '0')}\\.jpg`), got);
    await page.close();
  }
});
