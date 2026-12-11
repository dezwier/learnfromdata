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

// Straight-alpha RGBA composited on opaque white, with the integer maths of Pillow's
// Image.alpha_composite (libImaging/AlphaComposite.c), as load_rgb() in predict.py does.
export function compositeOnWhite(rgba) {
  let opaque = true;
  for (let i = 3; i < rgba.length && opaque; i += 4) opaque = rgba[i] === 255;
  if (opaque) return rgba; // nothing to composite (every JPEG)
  const out = new Uint8ClampedArray(rgba.length);
  for (let i = 0; i < rgba.length; i += 4) {
    const a = rgba[i + 3];
    if (a === 0) { out[i] = out[i + 1] = out[i + 2] = out[i + 3] = 255; continue; }
    const outa255 = a * 255 + 255 * (255 - a);
    const coef1 = Math.floor(a * 255 * 255 * 128 / outa255);
    const coef2 = 255 * 128 - coef1;
    for (let c = 0; c < 3; c++) {
      const t = rgba[i + c] * coef1 + 255 * coef2 + (0x80 << 7);
      out[i + c] = (((t >>> 8) + t) >>> 8) >>> 7;
    }
    out[i + 3] = 255;
  }
  return out;
}

// Pillow's Image.resize(size, BILINEAR) for 8-bit RGBA (libImaging/Resample.c): a triangle filter
// widened by the scale when shrinking, coefficients in 22-bit fixed point, a horizontal pass to
// uint8 and then a vertical pass (or the other way round, see resizeBilinear), each rounded and clipped.
const PRECISION_BITS = 22;

function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = filterscale; // bilinear support 1.0, widened
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kk = new Int32Array(outSize * ksize);
  const w = new Float64Array(ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(0, Math.trunc(center - support + 0.5));
    const xmax = Math.min(inSize, Math.trunc(center + support + 0.5)) - xmin;
    const ss = 1 / filterscale;
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const t = Math.abs((x + xmin - center + 0.5) * ss);
      ww += (w[x] = t < 1 ? 1 - t : 0);
    }
    for (let x = 0; x < xmax; x++) {
      const k = (ww !== 0 ? w[x] / ww : w[x]) * (1 << PRECISION_BITS);
      kk[xx * ksize + x] = Math.trunc(k < 0 ? k - 0.5 : k + 0.5);
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { ksize, bounds, kk };
}

const clip8 = (ss) => ss >= 1 << (PRECISION_BITS + 8) ? 255 : ss <= 0 ? 0 : ss >> PRECISION_BITS;
const HALF = 1 << (PRECISION_BITS - 1);

// One pass along x (step 4 bytes) or y (step one row): w x h in, the resized axis out.
function horizontal(src, w, h, outW) {
  const { ksize, bounds, kk } = coefficients(w, outW);
  const out = new Uint8ClampedArray(outW * h * 4);
  for (let y = 0; y < h; y++) {
    for (let xx = 0; xx < outW; xx++) {
      const n = bounds[xx * 2 + 1], k0 = xx * ksize;
      let s0 = HALF, s1 = HALF, s2 = HALF, s3 = HALF;
      for (let x = 0, p = (y * w + bounds[xx * 2]) * 4; x < n; x++, p += 4) {
        const k = kk[k0 + x];
        s0 += src[p] * k; s1 += src[p + 1] * k; s2 += src[p + 2] * k; s3 += src[p + 3] * k;
      }
      const o = (y * outW + xx) * 4;
      out[o] = clip8(s0); out[o + 1] = clip8(s1); out[o + 2] = clip8(s2); out[o + 3] = clip8(s3);
    }
  }
  return out;
}

function vertical(src, w, h, outH) {
  const { ksize, bounds, kk } = coefficients(h, outH);
  const out = new Uint8ClampedArray(w * outH * 4);
  for (let yy = 0; yy < outH; yy++) {
    const n = bounds[yy * 2 + 1], k0 = yy * ksize;
    for (let x = 0; x < w; x++) {
      let s0 = HALF, s1 = HALF, s2 = HALF, s3 = HALF;
      for (let y = 0, p = (bounds[yy * 2] * w + x) * 4; y < n; y++, p += w * 4) {
        const k = kk[k0 + y];
        s0 += src[p] * k; s1 += src[p + 1] * k; s2 += src[p + 2] * k; s3 += src[p + 3] * k;
      }
      const o = (yy * w + x) * 4;
      out[o] = clip8(s0); out[o + 1] = clip8(s1); out[o + 2] = clip8(s2); out[o + 3] = clip8(s3);
    }
  }
  return out;
}

export function resizeBilinear(rgba, w, h, outW = SIZE, outH = SIZE) {
  // Pillow runs the vertical pass first when the height shrinks by more than twice as many pixels
  // as the width; the order changes the intermediate rounding, so it is copied too.
  if (h - outH > 0 && h - outH > (w - outW) * 2) return horizontal(vertical(rgba, w, h, outH), w, outH, outW);
  return vertical(horizontal(rgba, w, h, outW), outW, h, outH);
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
