// Browser vs Python: the page and train/predict.py must agree on the same photos, for both models.
// Checked with the trained models (2026-12-11): breaking the browser preprocessing on purpose (BGR channel
// order, a 3% scale change, a horizontal flip) makes 6-7 of these 8 tests fail.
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
const PY = process.env.DOGS_PY ?? 'python3'; // needs onnxruntime + Pillow
const T = { timeout: 90_000 };
const MODELS = ['finetuned', 'scratch'];
const TOL = 1e-3;

let server, browser, page, base, tmp;
const breeds = JSON.parse(fs.readFileSync(path.join(root, 'model/breeds.json'), 'utf8'));

function python(image, model) {
  const out = execFileSync(PY, [
    path.join(root, 'train/predict.py'), image,
    '--model', path.join(root, `model/${model}.onnx`),
    '--breeds', path.join(root, 'model/breeds.json'),
    '--top', '120', '--json', '--cams', '--cam-out', path.join(tmp, 'cam.png'),
  ], { encoding: 'utf8' });
  return JSON.parse(out);
}

async function browserRun(url, model) {
  await page.locator('#model-switch').selectOption(model);
  await page.waitForFunction(() => document.getElementById('loading').hidden);
  return page.evaluate(async url => {
    const blob = await (await fetch(url)).blob();
    await window.dogs.classify(blob);
    const c = window.dogs.current;
    return { model: c.model, probs: Array.from(c.probs), cams: Array.from(c.cams), top1: c.top[0].index };
  }, url);
}

const maxDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);

before(async () => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'dogs-parity-'));
  ({ server, base } = await startStatic(root));
  browser = await chromium.launch();
  page = await browser.newPage();
  page.on('pageerror', e => { throw e; });
  await page.goto(base + 'index.html');
  await page.waitForFunction(() => window.dogs);
});

after(async () => {
  await browser?.close();
  server?.kill();
  if (tmp) fs.rmSync(tmp, { recursive: true, force: true });
});

for (const model of MODELS) {
  for (const f of ['a', 'b', 'c']) {
    test(`${model}: ${f}.png probabilities and top-1 CAM match Python`, T, async () => {
      const py = python(path.join(root, `tests/fixtures/${f}.png`), model);
      const br = await browserRun(`tests/fixtures/${f}.png`, model);
      assert.equal(br.model, model);
      assert.equal(br.probs.length, 120);
      const d = maxDiff(py.probs, br.probs);
      assert.ok(d < TOL, `max |prob diff| = ${d}`);
      const k = py.probs.indexOf(Math.max(...py.probs));
      const cam = br.cams.slice(k * 49, (k + 1) * 49);
      const dc = maxDiff(py.cams, cam);
      assert.ok(dc < TOL, `max |cam diff| = ${dc}`);
    });
  }

  test(`${model}: JPEG samples 000-002 get the same top-1 breed`, T, async () => {
    for (const s of ['000', '001', '002']) {
      const py = python(path.join(root, `model/samples/${s}.jpg`), model);
      const br = await browserRun(`model/samples/${s}.jpg`, model);
      const pyTop = breeds[py.probs.indexOf(Math.max(...py.probs))];
      assert.equal(breeds[br.top1], pyTop, `sample ${s}`);
    }
  });
}
