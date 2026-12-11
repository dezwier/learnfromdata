import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { MEAN, STD, SIZE, toTensor, softmax, topK, camFor, colormap, isUnsure, compositeOnWhite, resizeBilinear } from '../dogs-core.js';

const rgba = (r, g, b, a) => {
  const px = new Uint8ClampedArray(SIZE * SIZE * 4);
  for (let i = 0; i < px.length; i += 4) { px[i] = r; px[i + 1] = g; px[i + 2] = b; px[i + 3] = a; }
  return px;
};
const close = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);

test('white RGBA normalises per channel', () => {
  const t = toTensor(rgba(255, 255, 255, 255));
  assert.equal(t.length, 3 * SIZE * SIZE);
  close(t[0], (1 - MEAN[0]) / STD[0]);
  close(t[SIZE * SIZE], (1 - MEAN[1]) / STD[1]);
  close(t[2 * SIZE * SIZE], (1 - MEAN[2]) / STD[2]);
});

test('rgba and grey become 3 channels', () => {
  const n = SIZE * SIZE;
  const clear = toTensor(rgba(10, 200, 30, 0));
  const white = toTensor(rgba(255, 255, 255, 255));
  for (let i = 0; i < clear.length; i += 997) close(clear[i], white[i]);
  const g = toTensor(rgba(128, 128, 128, 255));
  for (let c = 0; c < 3; c++) close(g[c * n], (128 / 255 - MEAN[c]) / STD[c]);
});

test('softmax sums to 1', () => {
  const p = softmax(new Float32Array([1000, 1001, 5, -3]));
  close(p.reduce((a, b) => a + b, 0), 1);
  assert.ok(p.every(Number.isFinite));
});

test('topK orders descending', () => {
  assert.deepEqual(topK([0.1, 0.5, 0.4], 2).map((r) => r.index), [1, 2]);
});

test('camFor normalises one breed to [0,1]', () => {
  const cams = new Float32Array(2 * 49);
  for (let i = 0; i < 49; i++) cams[49 + i] = i * 0.5 - 3;
  const m = camFor(cams, 1);
  assert.equal(m.length, 49);
  assert.equal(Math.min(...m), 0);
  assert.equal(Math.max(...m), 1);
  const flat = camFor(cams, 0);
  assert.ok(flat.every((v) => v === 0));
});

test('colormap runs dark to light and clamps', () => {
  const lum = ([r, g, b]) => r + g + b;
  assert.ok(lum(colormap(0)) < lum(colormap(1)));
  assert.deepEqual(colormap(-5), colormap(0));
  assert.deepEqual(colormap(7), colormap(1));
});

test('isUnsure threshold at 0.30', () => {
  assert.equal(isUnsure([{ p: 0.29 }]), true);
  assert.equal(isUnsure([{ p: 0.3 }]), false);
});

// Pillow references, generated at test time: each case is a source RGBA image (raw bytes) and what
// predict.py makes of it (alpha_composite on white, convert RGB, resize to 224x224 BILINEAR).
const PY = process.env.DOGS_PY ?? 'python3';
const CASES = [
  ['noise 640x480', 640, 480, 'noise', 224, 224],
  ['noise 1000x300', 1000, 300, 'noise', 224, 224],
  ['phone 4000x3000', 4000, 3000, 'noise', 224, 224],
  ['upscale 150x120', 150, 120, 'noise', 224, 224],
  ['upscale 100x100', 100, 100, 'smooth', 224, 224],
  ['identity 224x224', 224, 224, 'noise', 224, 224],
  ['odd 333x777 to 31x45 (vertical pass first)', 333, 777, 'noise', 31, 45],
  ['tall 100x1000 to 20x200 (vertical pass first)', 100, 1000, 'noise', 20, 200],
  ['portrait 480x640 (horizontal pass first)', 480, 640, 'noise', 224, 224],
  ['transparent 500x400', 500, 400, 'alpha', 224, 224],
];
let refDir = null, pillow = null;

before(() => {
  try {
    refDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dogs-core-'));
    execFileSync(PY, ['-c', `
import sys, json
import numpy as np
from PIL import Image
d, cases = sys.argv[1], json.loads(sys.argv[2])
for i, (name, w, h, kind, ow, oh) in enumerate(cases):
    rng = np.random.default_rng(i)
    if kind == 'smooth':
        y, x = np.mgrid[0:h, 0:w]
        rgb = np.stack([x * 255 // max(w - 1, 1), y * 255 // max(h - 1, 1), (x + y) % 256], -1).astype(np.uint8)
        a = np.full((h, w), 255, np.uint8)
    else:
        rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        a = rng.integers(0, 256, (h, w), dtype=np.uint8) if kind == 'alpha' else np.full((h, w), 255, np.uint8)
    rgba = np.dstack([rgb, a])
    open(f'{d}/{i}.src', 'wb').write(rgba.tobytes())
    img = Image.fromarray(rgba, 'RGBA')
    img = Image.alpha_composite(Image.new('RGBA', img.size, (255, 255, 255, 255)), img).convert('RGB')
    open(f'{d}/{i}.ref', 'wb').write(np.asarray(img.resize((ow, oh), Image.BILINEAR)).tobytes())
`, refDir, JSON.stringify(CASES)], { stdio: ['ignore', 'ignore', 'pipe'] });
    pillow = true;
  } catch (e) {
    pillow = `needs Python with Pillow and numpy (set DOGS_PY): ${String(e.stderr || e.message).trim().split('\n').pop()}`;
  }
});

after(() => { if (refDir) fs.rmSync(refDir, { recursive: true, force: true }); });

CASES.forEach(([name, w, h, , ow, oh], i) => {
  test(`resizeBilinear matches Pillow: ${name}`, (t) => {
    if (pillow !== true) return t.skip(pillow);
    const src = new Uint8ClampedArray(fs.readFileSync(path.join(refDir, `${i}.src`)));
    const ref = fs.readFileSync(path.join(refDir, `${i}.ref`));
    const out = resizeBilinear(compositeOnWhite(src), w, h, ow, oh);
    assert.equal(out.length, ow * oh * 4);
    let worst = 0;
    for (let p = 0; p < ow * oh; p++) {
      for (let c = 0; c < 3; c++) worst = Math.max(worst, Math.abs(out[p * 4 + c] - ref[p * 3 + c]));
      assert.equal(out[p * 4 + 3], 255);
    }
    assert.equal(worst, 0, `max abs diff ${worst} (Pillow-exact expected)`);
  });
});

test('resizeBilinear defaults to 224x224', () => {
  assert.equal(resizeBilinear(new Uint8ClampedArray(10 * 8 * 4).fill(255), 10, 8).length, SIZE * SIZE * 4);
});
