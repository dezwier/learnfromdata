// Pure helpers for the Dog Breeds page: no DOM, no ONNX Runtime.
// toTensor mirrors preprocess() in train/predict.py (alpha on white, [0,1], ImageNet mean/std, NCHW).

export const MEAN = [0.485, 0.456, 0.406];
export const STD = [0.229, 0.224, 0.225];
export const SIZE = 224;
export const UNSURE = 0.30;

// rgba: 224*224*4 bytes from canvas getImageData -> Float32Array [3,224,224].
export function toTensor(rgba) {
  const n = SIZE * SIZE;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    const a = rgba[i * 4 + 3];
    for (let c = 0; c < 3; c++) {
      // Composite on white in 8 bits, as Pillow's alpha_composite does, then scale to [0,1].
      const v = Math.round((rgba[i * 4 + c] * a + 255 * (255 - a)) / 255);
      out[c * n + i] = (v / 255 - MEAN[c]) / STD[c];
    }
  }
  return out;
}

export function softmax(logits) {
  let max = -Infinity;
  for (const z of logits) if (z > max) max = z;
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += (out[i] = Math.exp(logits[i] - max));
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

export function topK(probs, k = 10) {
  return Array.from(probs, (p, index) => ({ index, p }))
    .sort((a, b) => b.p - a.p)
    .slice(0, k);
}

// One breed's h*w map from the flat [K,h,w] cams, min-max scaled to [0,1].
export function camFor(cams, index, h = 7, w = 7) {
  const m = cams.slice(index * h * w, (index + 1) * h * w);
  let lo = Infinity, hi = -Infinity;
  for (const v of m) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const out = new Float32Array(h * w);
  if (hi - lo < 1e-12) return out;
  for (let i = 0; i < out.length; i++) out[i] = (m[i] - lo) / (hi - lo);
  return out;
}

// Inferno-like anchors, evenly spaced from 0 to 1.
const STOPS = [
  [0, 0, 4], [31, 12, 72], [85, 15, 109], [136, 34, 106], [186, 54, 85],
  [227, 89, 51], [249, 140, 10], [249, 201, 50], [252, 255, 164],
];

export function colormap(v) {
  const t = Math.min(1, Math.max(0, v)) * (STOPS.length - 1);
  const i = Math.min(Math.floor(t), STOPS.length - 2);
  const f = t - i;
  return STOPS[i].map((s, c) => Math.round(s + (STOPS[i + 1][c] - s) * f));
}

export function isUnsure(top) {
  return top[0].p < UNSURE;
}
