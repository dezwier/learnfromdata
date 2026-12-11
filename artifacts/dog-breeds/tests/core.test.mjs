import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MEAN, STD, SIZE, toTensor, softmax, topK, camFor, colormap, isUnsure } from '../dogs-core.js';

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
