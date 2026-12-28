// The drawn baby: from an egg in its follicle to a newborn, alive as it grows (see the notes below).
import { W } from "./content.js";

// ------------------------------------------------------------------ helpers
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const f = (n) => (Math.round(n * 10) / 10).toString();
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
// Piecewise linear keyframes: [[week, value], ...]
const K = (tab, w) => {
  if (w <= tab[0][0]) return tab[0][1];
  for (let i = 1; i < tab.length; i++) if (w <= tab[i][0]) {
    const [w0, v0] = tab[i - 1], [w1, v1] = tab[i];
    return lerp(v0, v1, (w - w0) / (w1 - w0));
  }
  return tab[tab.length - 1][1];
};

// Interpolated numbers for a fractional week.
function sizeAt(w) {
  const i = clamp(Math.floor(w), 1, 40), j = Math.min(i + 1, 40), t = clamp(w - i, 0, 1);
  const a = W[i], b = W[j];
  const g = a.g == null ? null : (b.g == null ? a.g : lerp(a.g, b.g, t));
  return { l: a.l, g, wk: a };
}
const bpmAt = (w) => w < 5.1 ? 0 : K([[5.1, 85], [6, 110], [7, 140], [9, 170], [14, 152], [20, 145], [40, 140]], w);
const fmtLen = (cm) => cm == null ? "–" : cm < 0.1 ? f(cm * 10) + " mm" : cm < 1 ? f(cm * 10) + " mm" : f(cm) + " cm";
const fmtWt = (g) => g == null ? "–" : g < 1 ? "< 1 g" : g < 1000 ? Math.round(g) + " g" : (g / 1000).toFixed(2).replace(/0$/, "") + " kg";
const triOf = (w) => w < 14 ? 1 : w < 28 ? 2 : 3;

// ------------------------------------------------------------------ the illustration
// A soft, illustrated baby drawn in code, and alive: it floats, breathes, kicks, brings its hand to
// its mouth and its heart beats, while the cord sways and specks drift in the fluid. Growth follows
// the scroll, eased so a fast scroll still grows smoothly.
const SAC = { x: 200, y: 200, r: 168 };
const P = (p) => f(p[0]) + " " + f(p[1]);
const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const norm = (v) => { const l = Math.hypot(v[0], v[1]) || 1; return [v[0] / l, v[1] / l]; };
const rot = (v, deg) => { const r = deg * Math.PI / 180, c = Math.cos(r), s = Math.sin(r); return [v[0] * c - v[1] * s, v[0] * s + v[1] * c]; };
const dirOf = (deg) => [Math.cos(deg * Math.PI / 180), Math.sin(deg * Math.PI / 180)];
const sm = (x) => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };
// Smooth closed or open curve through points (Catmull-Rom as cubic Béziers).
function curve(pts, closed) {
  const n = pts.length;
  let d = "M" + P(pts[0]);
  const at = (i) => closed ? pts[(i + n) % n] : pts[clamp(i, 0, n - 1)];
  for (let i = 0; i < (closed ? n : n - 1); i++) {
    const p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
    d += "C" + P([p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6]) + " " + P([p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6]) + " " + P(p2);
  }
  return d + (closed ? "Z" : "");
}
// A tapered limb or body along a centreline, with rounded ends.
function tube(pts, ws) {
  const n = pts.length, L = [], R = [];
  for (let i = 0; i < n; i++) {
    const a = pts[Math.max(i - 1, 0)], b = pts[Math.min(i + 1, n - 1)], t = norm(sub(b, a)), nn = [-t[1], t[0]];
    L.push(add(pts[i], nn, ws[i] / 2)); R.push(add(pts[i], nn, -ws[i] / 2));
  }
  const t0 = norm(sub(pts[1], pts[0])), t1 = norm(sub(pts[n - 1], pts[n - 2]));
  return curve([add(pts[0], t0, -ws[0] * .5), ...L, add(pts[n - 1], t1, ws[n - 1] * .5), ...R.reverse()], true);
}
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const hmix = (a, b, t) => "#" + hex(a).map((v, i) => Math.round(lerp(v, hex(b)[i], t)).toString(16).padStart(2, "0")).join("");
const skinAt = (w) => { const s = [[5, "#f5a3a6"], [12, "#f6a9a4"], [24, "#f8b6a4"], [32, "#fbc3aa"], [40, "#fccbb0"]]; for (let i = 1; i < s.length; i++) if (w <= s[i][0]) return hmix(s[i - 1][1], s[i][1], clamp((w - s[i - 1][0]) / (s[i][0] - s[i - 1][0]), 0, 1)); return s[s.length - 1][1]; };
const kickAt = (t) => { const p = (t % 7.3) / 7.3; return p < .16 ? Math.sin(p / .16 * Math.PI) ** 2 : 0; };  // a kick every 7 seconds or so

function defs(px) {
  return `<defs>
  <radialGradient id="${px}F" cx="40%" cy="34%" r="72%"><stop offset="0" style="stop-color:var(--fluidA)"/><stop offset="1" style="stop-color:var(--fluidB)"/></radialGradient>
  <radialGradient id="${px}G" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#fff" stop-opacity=".55"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient>
  <radialGradient id="${px}H" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#ff4f6d" stop-opacity=".9"/><stop offset="1" stop-color="#ff4f6d" stop-opacity="0"/></radialGradient>
  <radialGradient id="${px}P" cx="50%" cy="20%" r="80%"><stop offset="0" style="stop-color:var(--plac)"/><stop offset="1" style="stop-color:var(--placd)"/></radialGradient>
  <radialGradient id="${px}E" cx="40%" cy="35%" r="70%"><stop offset="0" stop-color="#fff5ec"/><stop offset="1" stop-color="#f6d9c4"/></radialGradient>
  <clipPath id="${px}C"><circle cx="${SAC.x}" cy="${SAC.y}" r="${SAC.r - 6}"/></clipPath>
  </defs>`;
}

// Draw a layer of shapes as one outlined silhouette: an outline pass, then the fill on top.
function layer(shapes, fill, ol, ow) {
  const el = (s, extra) => s.c ? `<circle cx="${f(s.c[0])}" cy="${f(s.c[1])}" r="${f(s.r)}" ${extra}/>` : s.e ? `<ellipse cx="${f(s.e[0])}" cy="${f(s.e[1])}" rx="${f(s.rx)}" ry="${f(s.ry)}" transform="rotate(${f(s.a)} ${f(s.e[0])} ${f(s.e[1])})" ${extra}/>` : `<path d="${s.d}" ${extra}/>`;
  return shapes.map((s) => el(s, `fill="${ol}" stroke="${ol}" stroke-width="${f(ow * 2)}" stroke-linejoin="round"`)).join("") + shapes.map((s) => el(s, `fill="${fill}"`)).join("");
}

// The fetus from about 9 weeks: a sleeping baby curled up, head at the upper left, facing left.
function baby(w, t, still) {
  const m = still ? 0 : 1;
  const hr = K([[9, 46], [12, 45], [16, 42], [24, 39], [32, 37], [40, 37]], w);
  const breathe = 1 + m * K([[20, 0], [26, .018]], w) * Math.sin(t * 1.4);
  const trx = K([[9, 23], [12, 26], [16, 30], [24, 34], [32, 40], [40, 44]], w) * breathe, tryy = K([[9, 36], [12, 40], [16, 46], [24, 52], [32, 56], [40, 58]], w);
  const aw = K([[9, 8], [16, 9.5], [24, 11], [32, 12.5], [40, 13.5]], w), lw = K([[9, 10], [16, 13], [24, 16], [32, 20], [40, 23]], w);
  const ua = K([[9, 22], [16, 27], [24, 31], [40, 34]], w), fa = K([[9, 20], [16, 25], [24, 29], [40, 31]], w);
  const tl = K([[9, 28], [16, 37], [24, 44], [40, 50]], w), sl = K([[9, 25], [16, 33], [24, 40], [40, 44]], w);
  const kick = m * kickAt(t), nod = m * Math.sin(t * .5) * 3;
  const TR = -26;
  const tc = [hr * .55, hr * .9 + tryy * .38];
  const tv = (x, y) => add(tc, rot([x, y], TR));
  const neck = tv(-trx * .15, -tryy * .8);
  const H = add(neck, rot(sub([0, 0], neck), nod));      // the head turns a little about the neck
  const hv = (x, y) => add(H, rot([x, y], nod));
  const bumC = tv(trx * .22, tryy * .55), bumR = trx * .86;
  const sh = tv(-trx * .42, -tryy * .5), hip = tv(-trx * .2, tryy * .52);
  // legs fold up against the belly; a kick straightens the knee
  const thA = -150 + 16 * kick, shA = 78 + 62 * kick;
  const knee = add(hip, dirOf(thA), tl), ank = add(knee, dirOf(shA), sl);
  const footA = shA + 95, foot = add(ank, dirOf(footA), lw * .4);
  // the arm goes down, then the hand comes up to the mouth
  const mouth = hv(-hr * .78, hr * .42);
  const elb = add(sh, dirOf(112), ua);
  const wr = add(elb, norm(sub(add(mouth, [Math.sin(t * 1.7) * 2 * m, 3 + Math.cos(t * 1.3) * 2 * m]), elb)), fa);
  // far limbs, a little behind
  const fo = [7, -5];
  const fknee = add(add(hip, fo), dirOf(thA + 10), tl * .95), fank = add(fknee, dirOf(shA - 12), sl * .95);
  const felb = add(add(sh, fo), dirOf(100), ua * .95), fwr = add(felb, dirOf(205), fa * .9);
  const belly = tv(-trx * .85, tryy * .12);
  return { hr, trx, tryy, aw, lw, H, hv, nod, TR, tc, tv, bumC, bumR, sh, hip, knee, ank, foot, footA, elb, wr, mouth, fknee, fank, felb, fwr, fo, belly, kick, w,
    ext: [add(H, [-hr, 0]), add(H, [0, -hr]), add(H, [hr, 0]), add(bumC, [bumR, 0]), add(bumC, [0, bumR]), tv(trx, 0), tv(-trx, 0), knee, ank, foot, wr, add(foot, dirOf(footA), lw * .6)] };
}

function babySvg(b, w, t, cordD, ow, still) {
  const sk = "var(--sk)", skf = "var(--skf)", ol = "var(--ol)";
  const { hr, aw, lw } = b;
  let s = "";
  // far arm and leg, darker, behind the body
  s += layer([{ d: tube([add(b.hip, b.fo), b.fknee], [lw * 1.1, lw * .85]) }, { d: tube([b.fknee, b.fank], [lw * .8, lw * .5]) }, { e: b.fank, rx: lw * .62, ry: lw * .36, a: b.footA - 8 },
  ], skf, ol, ow);
  // body and head as one silhouette
  const torso = { e: b.tc, rx: b.trx, ry: b.tryy, a: b.TR };
  const nose = { c: b.hv(-hr * .97, hr * .12), r: hr * .14 };
  s += layer([torso, { c: b.bumC, r: b.bumR }, { c: b.H, r: hr }, nose, { d: tube([b.tv(-b.trx * .1, -b.tryy * .7), add(b.H, rot([hr * .2, hr * .6], b.nod))], [b.trx * 1.1, hr * .9]) }], sk, ol, ow);
  // a heartbeat glow in the chest
  const bpm = bpmAt(w), beat = still ? .5 : Math.pow(Math.max(0, Math.sin(t * bpm / 60 * Math.PI)), 6);
  const hc = b.tv(-b.trx * .3, -b.tryy * .22);
  s += `<circle cx="${f(hc[0])}" cy="${f(hc[1])}" r="${f(b.trx * (.55 + beat * .12))}" fill="url(#${b.px}H)" opacity="${f(K([[9, .55], [20, .3], [30, .16]], w) * (.6 + beat * .4))}"/>`;
  // soft light on the head, back and bottom
  s += `<ellipse cx="${f(b.H[0] - hr * .25)}" cy="${f(b.H[1] - hr * .42)}" rx="${f(hr * .45)}" ry="${f(hr * .28)}" fill="#fff" opacity=".28" transform="rotate(-25 ${P(b.H)})"/>`;
  { const p = b.tv(b.trx * .55, -b.tryy * .2); s += `<ellipse cx="${f(p[0])}" cy="${f(p[1])}" rx="${f(b.trx * .18)}" ry="${f(b.tryy * .45)}" fill="#fff" opacity=".2" transform="rotate(${b.TR} ${P(p)})"/>`; }
  { const p = add(b.bumC, [b.bumR * .25, -b.bumR * .35]); s += `<circle cx="${f(p[0])}" cy="${f(p[1])}" r="${f(b.bumR * .3)}" fill="#fff" opacity=".18"/>`; }
  // the cord, from the belly toward the placenta
  if (cordD) s += cordD;
  // near leg: thigh, shin, foot
  s += layer([{ d: tube([b.hip, b.knee], [lw * 1.25, lw * .9]) }, { d: tube([b.knee, b.ank], [lw * .88, lw * .55]) }, { e: b.foot, rx: lw * .66, ry: lw * .4, a: b.footA }], sk, ol, ow);
  for (let j = 0; j < 4; j++) { const tp = add(add(b.foot, dirOf(b.footA), lw * .56), dirOf(b.footA + 90), (j - 1.4) * lw * .17); s += `<circle cx="${f(tp[0])}" cy="${f(tp[1])}" r="${f(lw * (j === 0 ? .11 : .085))}" fill="var(--sk)" stroke="var(--ol)" stroke-width="${f(ow * .8)}"/>`; }
  { const p = add(b.knee, dirOf(-150), lw * .1); s += `<circle cx="${f(p[0])}" cy="${f(p[1])}" r="${f(lw * .28)}" fill="#fff" opacity=".2"/>`; }
  // a little ripple where the foot kicks
  if (b.kick > .05) { const p = add(b.foot, dirOf(b.footA), lw * 1.1); s += `<circle cx="${f(p[0])}" cy="${f(p[1])}" r="${f(lw * (.6 + b.kick * 1.4))}" fill="none" stroke="#fff" stroke-width="${f(ow * 1.2)}" opacity="${f(b.kick * .55)}"/>`; }
  // face: a sleeping baby
  const eye = b.hv(-hr * .5, -hr * .04), ew = hr * .3;
  const e0 = b.hv(-hr * .5 - ew / 2, -hr * .05), e1 = b.hv(-hr * .5 + ew / 2, -hr * .07), ec = b.hv(-hr * .5, hr * .1);
  s += `<path d="M${P(e0)}Q${P(ec)} ${P(e1)}" fill="none" stroke="var(--eye)" stroke-width="${f(hr * .065)}" stroke-linecap="round"/>`;
  const lash = K([[24, 0], [30, 1]], w);
  if (lash > .02) { let ls = ""; for (let j = 0; j < 3; j++) { const u = -hr * .5 - ew * .3 + j * ew * .3, p0 = b.hv(u, hr * .05 + (j === 1 ? hr * .02 : 0)), p1 = b.hv(u - hr * .03, hr * .13 + (j === 1 ? hr * .02 : 0)); ls += `M${P(p0)}L${P(p1)}`; } s += `<path d="${ls}" stroke="var(--eye)" stroke-width="${f(hr * .035)}" stroke-linecap="round" opacity="${f(lash)}"/>`; }
  const brow = K([[26, 0], [34, .5]], w);
  if (brow > .02) s += `<path d="M${P(b.hv(-hr * .66, -hr * .3))}Q${P(b.hv(-hr * .5, -hr * .38))} ${P(b.hv(-hr * .34, -hr * .3))}" fill="none" stroke="var(--hair)" stroke-width="${f(hr * .05)}" stroke-linecap="round" opacity="${f(brow)}"/>`;
  s += `<circle cx="${f(b.hv(-hr * .42, hr * .36)[0])}" cy="${f(b.hv(-hr * .42, hr * .36)[1])}" r="${f(hr * .2)}" fill="#ff6f86" opacity=".22"/>`;
  s += `<path d="M${P(b.hv(-hr * .86, hr * .4))}Q${P(b.hv(-hr * .78, hr * .52))} ${P(b.hv(-hr * .66, hr * .44))}" fill="none" stroke="var(--eye)" stroke-width="${f(hr * .05)}" stroke-linecap="round" opacity=".8"/>`;
  // ear
  const ear = b.hv(hr * .12, hr * .12);
  s += `<ellipse cx="${f(ear[0])}" cy="${f(ear[1])}" rx="${f(hr * .15)}" ry="${f(hr * .2)}" fill="var(--sk)" stroke="var(--ol)" stroke-width="${f(ow * 1.2)}" transform="rotate(${f(b.nod - 10)} ${P(ear)})"/><path d="M${P(b.hv(hr * .08, hr * .02))}Q${P(b.hv(hr * .2, hr * .1))} ${P(b.hv(hr * .1, hr * .22))}" fill="none" stroke="var(--ol)" stroke-width="${f(ow * .9)}" stroke-linecap="round" opacity=".7"/>`;
  // hair, from about 26 weeks
  const hair = K([[24, 0], [34, 1]], w);
  if (hair > .02) {
    let hs = "";
    for (let j = 0; j < 7; j++) { const a = -150 + j * 17, p0 = add(b.H, dirOf(a + b.nod), hr * .78), p1 = add(b.H, dirOf(a + 14 + b.nod), hr * 1.02), pc = add(b.H, dirOf(a + 2 + b.nod), hr * 1.06); hs += `M${P(p0)}Q${P(pc)} ${P(p1)}`; }
    s += `<path d="${hs}" fill="none" stroke="var(--hair)" stroke-width="${f(hr * .07)}" stroke-linecap="round" opacity="${f(hair * .75)}"/>`;
    const c0 = add(b.H, dirOf(-95 + b.nod), hr * .96), c1 = add(c0, dirOf(-40 + b.nod), hr * .25);
    s += `<path d="M${P(c0)}q${f((c1[0] - c0[0]) * .2 - hr * .12)} ${f((c1[1] - c0[1]) * .2 - hr * .2)} ${f(c1[0] - c0[0])} ${f(c1[1] - c0[1])}" fill="none" stroke="var(--hair)" stroke-width="${f(hr * .07)}" stroke-linecap="round" opacity="${f(hair * .8)}"/>`;
  }
  // near arm and hand last, so the hand rests over the chin
  s += layer([{ d: tube([b.sh, b.elb], [aw * 1.15, aw * .9]) }, { d: tube([b.elb, b.wr], [aw * .88, aw * .7]) }, { c: b.wr, r: aw * .72 }, { c: add(b.wr, norm(sub(b.mouth, b.wr)), aw * .55), r: aw * .3 }], sk, ol, ow);
  return s;
}

// The embryo, weeks 5 to 10: a curled little bean with a big head, a tail and a beating heart.
function embryo(w, t, still) {
  const m = still ? 0 : 1;
  const theta = K([[4.6, 268], [6, 255], [8, 236], [10, 218]], w) * Math.PI / 180;
  const R = K([[4.6, 30], [6, 36], [8, 43], [10, 48]], w), hr = K([[4.6, 15], [6, 22], [8, 30], [10, 36]], w);
  const bw = R * K([[4.6, .46], [6, .52], [8, .62], [10, .7]], w);
  const tail = (K([[4.6, 60], [6, 45], [8, 16], [9, 0]], w) + m * Math.sin(t * 2.2) * 5 * K([[4.6, 1], [9, 0]], w)) * Math.PI / 180;
  const a0 = -theta / 2, a1 = theta / 2;
  const sp = (a, rr = R) => [rr * Math.cos(a), rr * Math.sin(a)];
  const inw = (a) => [-Math.cos(a), -Math.sin(a)];
  const wAt = (s) => bw * (.62 + .38 * Math.pow(Math.sin(Math.PI * clamp(s * 1.05, 0, 1)), .7));
  const pts = [], ws = [];
  for (let i = 0; i <= 14; i++) { const s = i / 14; pts.push(sp(lerp(a0, a1, s))); ws.push(wAt(s)); }
  for (let i = 1; i <= 6; i++) { const a = a1 + tail * i / 6; pts.push(sp(a, R * (1 - .18 * i / 6))); ws.push(Math.max(.5, wAt(1) * (1 - i / 6.6))); }
  const at = (s, off) => { const a = lerp(a0, a1, s); return add(sp(a), inw(a), off); };
  const ta = [-Math.sin(a0), Math.cos(a0)], na = inw(a0);
  const C = add(add(sp(a0), ta, -hr * .6), na, hr * .3);
  const face = norm(add(na, ta, -.8));
  const arm = K([[5.6, 0], [6.5, .5], [8, 1], [10, 1.2]], w), leg = K([[6, 0], [7, .5], [8.5, 1], [10, 1.2]], w);
  const ab = at(.24, wAt(.24) * .4), lb = at(.82, wAt(.82) * .4);
  const ad = norm(add(inw(lerp(a0, a1, .24)), [Math.cos(a0 + 1.2), Math.sin(a0 + 1.2)], .4)), ld = inw(lerp(a0, a1, .82));
  const parts = [{ d: tube(pts, ws) }, { c: C, r: hr }];
  if (arm > .02) parts.push({ d: tube([ab, add(ab, ad, bw * .7 * arm)], [bw * .42, bw * .36 * (.7 + arm * .3)]) });
  if (leg > .02) parts.push({ d: tube([lb, add(lb, ld, bw * .65 * leg)], [bw * .44, bw * .36 * (.7 + leg * .3)]) });
  const eye = add(add(C, face, hr * .45), [0, -hr * .05]);
  const heart = at(.32, wAt(.32) * .7);
  const yolk = [-R * 1.75, R * .55];
  return { C, hr, bw, R, parts, eye, heart, yolk, belly: at(.56, wAt(.56) * .5), pts, ws, at, wAt, a0, a1,
    ext: [...pts, add(C, [-hr, 0]), add(C, [0, -hr]), add(C, [hr, 0]), add(C, [0, hr]), add(yolk, [R * .4, 0]), add(yolk, [0, R * .4])] };
}

function embryoSvg(e, w, t, ow, still) {
  const yr = clamp(e.R * .36, 9, 17);
  let s = `<path d="M${P(e.belly)}Q${P(add(mid2(e.belly, e.yolk), [0, 8]))} ${P(e.yolk)}" fill="none" stroke="var(--cord)" stroke-width="${f(ow * 2.4)}" stroke-linecap="round"/>`;
  s += `<circle cx="${f(e.yolk[0])}" cy="${f(e.yolk[1] + (still ? 0 : Math.sin(t * 1.1) * 2))}" r="${f(yr)}" fill="#f6d77e" stroke="#d9ab45" stroke-width="${f(ow * 1.2)}"/><circle cx="${f(e.yolk[0] - yr * .3)}" cy="${f(e.yolk[1] - yr * .3)}" r="${f(yr * .3)}" fill="#fff" opacity=".45"/>`;
  s += layer(e.parts, "var(--sk)", "var(--ol)", ow);
  // the bumps along the back that become vertebrae and muscles
  const so = K([[4.6, .9], [7, .7], [8.5, 0]], w);
  if (so > .02) for (let x = .12; x <= 1; x += .07) { const p = e.at(x, -e.wAt(x) * .3); s += `<circle cx="${f(p[0])}" cy="${f(p[1])}" r="${f(e.bw * .08)}" fill="var(--skf)" opacity="${f(so * .8)}"/>`; }
  // the heart, beating
  const bpm = bpmAt(w), beat = still ? .5 : Math.pow(Math.max(0, Math.sin(t * bpm / 60 * Math.PI)), 4);
  const hs = K([[4.8, 0], [5.3, 1], [8.5, .8], [10, .5]], w);
  if (hs > .02) s += `<circle cx="${f(e.heart[0])}" cy="${f(e.heart[1])}" r="${f(e.bw * (.42 + beat * .1) * hs)}" fill="url(#${e.px}H)"/><circle cx="${f(e.heart[0])}" cy="${f(e.heart[1])}" r="${f(e.bw * (.2 + beat * .05) * hs)}" fill="#e8445f" opacity=".85"/>`;
  s += `<ellipse cx="${f(e.C[0] - e.hr * .25)}" cy="${f(e.C[1] - e.hr * .4)}" rx="${f(e.hr * .42)}" ry="${f(e.hr * .25)}" fill="#fff" opacity=".3"/>`;
  const ey = K([[5.6, 0], [6.5, 1]], w);
  if (ey > .02) s += `<circle cx="${f(e.eye[0])}" cy="${f(e.eye[1])}" r="${f(e.hr * .13 * ey)}" fill="var(--eye)" opacity=".85"/><circle cx="${f(e.eye[0] - e.hr * .04)}" cy="${f(e.eye[1] - e.hr * .04)}" r="${f(e.hr * .04 * ey)}" fill="#fff"/>`;
  return s;
}
const mid2 = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];

function fitOf(ext, fill) {
  let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  for (const p of ext) { x0 = Math.min(x0, p[0]); y0 = Math.min(y0, p[1]); x1 = Math.max(x1, p[0]); y1 = Math.max(y1, p[1]); }
  const c = [(x0 + x1) / 2, (y0 + y1) / 2];
  let rad = 0; for (const p of ext) rad = Math.max(rad, Math.hypot(p[0] - c[0], p[1] - c[1]));
  return { c, sc: SAC.r * fill / rad };
}

function sacScene(w, t, op, px, still) {
  const m = still ? 0 : 1;
  const fill = K([[4.6, .26], [6, .34], [8, .46], [10, .5], [12, .58], [20, .7], [28, .78], [36, .8], [40, .8]], w);
  const spin = K([[29, 0], [34, -112], [40, -118]], w) + m * Math.sin(t * .45) * 3;
  const ox = SAC.x - 4, oy = SAC.y + 8 + m * Math.sin(t * .7) * 3;
  // placenta, pulsing gently with the mother's heart
  const plT = K([[4.6, 4], [8, 8], [14, 15], [24, 21], [40, 26]], w) * (1 + m * .03 * Math.sin(t * 7.3));
  const pa0 = -82, pa1 = -12, ro = SAC.r - 6;
  const arcPt = (dg, rr) => [SAC.x + rr * Math.cos(dg * Math.PI / 180), SAC.y + rr * Math.sin(dg * Math.PI / 180)];
  const inner = (u) => ro - plT * Math.pow(Math.sin(Math.PI * u), .55) - 1;
  const pl = [];
  for (let i = 0; i <= 16; i++) pl.push(arcPt(lerp(pa0, pa1, i / 16), ro));
  for (let i = 16; i >= 0; i--) pl.push(arcPt(lerp(pa0, pa1, i / 16), inner(i / 16)));
  let ves = "";
  for (const k of [-3, -2, -1, 1, 2, 3]) { const q = []; for (let j = 0; j <= 6; j++) { const u = .5 + k * .12 * j / 6; q.push(arcPt(lerp(pa0, pa1, u) + Math.sin(j * 1.7 + k) * 1.2, inner(clamp(u, 0, 1)) + 1.5)); } ves += curve(q); }
  const ins = arcPt(lerp(pa0, pa1, .5), inner(.5));
  // floating specks and moving light
  let fx = "";
  for (let i = 0; i < 16; i++) {
    const sp = 4 + (i % 5) * 1.6, x = SAC.x + Math.cos(i * 2.39996) * (30 + (i * 37) % 120) + m * Math.sin(t * .6 + i) * 6;
    const y = SAC.y + SAC.r - (((i * 53) % 330) + t * sp * m) % 330;
    fx += `<circle cx="${f(x)}" cy="${f(y)}" r="${f(1.2 + (i % 3) * .8)}" fill="#fff" opacity="${f(.25 + (i % 4) * .08)}"/>`;
  }
  const lx = SAC.x - 60 + m * Math.sin(t * .23) * 25, ly = SAC.y - 70 + m * Math.cos(t * .19) * 18;
  // from about 18 weeks, sound reaches the baby: your voice, as soft waves from outside
  let snd = "";
  const hear = K([[17, 0], [19, 1]], w);
  if (hear > .02 && !still) for (let k = 0; k < 3; k++) { const p = ((t / 4.5) + k / 3) % 1; snd += `<circle cx="${f(SAC.x - SAC.r - 20)}" cy="${f(SAC.y + 30)}" r="${f(40 + p * 170)}" fill="none" stroke="#fff" stroke-width="2" opacity="${f(hear * .35 * (1 - p) * sm(p * 5))}"/>`; }
  // the baby or embryo
  const ow = 1.3;
  let figure = "", belly = null, toW = null;
  const eA = w < 9.9 ? K([[9.3, 1], [9.85, 0]], w) : 0, bA = w > 9.75 ? K([[9.75, 0], [10.3, 1]], w) : 0;
  const placeOf = (ext, sc0) => {
    const fit = fitOf(ext, fill);
    const T = `translate(${f(ox)} ${f(oy)}) rotate(${f(spin)}) scale(${fit.sc.toFixed(4)}) translate(${f(-fit.c[0])} ${f(-fit.c[1])})`;
    const tw = (p) => { const r = rot(sub(p, fit.c), spin); return [ox + r[0] * fit.sc, oy + r[1] * fit.sc]; };
    const tl = (p) => add(rot([(p[0] - ox) / fit.sc, (p[1] - oy) / fit.sc], -spin), fit.c);
    return { T, tw, tl, sc: fit.sc };
  };
  const cordPath = (from, to, sc, wid) => {
    const dist = Math.hypot(...sub(to, from)), d = norm(sub(to, from)), n = [-d[1], d[0]], waves = Math.max(2, Math.round(dist * sc / 24)), M = waves * 6, q = [];
    for (let i = 0; i <= M; i++) { const u = i / M; q.push(add(add(from, d, dist * u), n, Math.sin(u * Math.PI) * dist * .22 + Math.sin(u * waves * 2 * Math.PI - t * 2.2 * m) * wid * .6)); }
    const st = (ph, k) => { const r = []; for (let i = 0; i <= M; i++) { const a = q[Math.max(i - 1, 0)], c = q[Math.min(i + 1, M)], nn = norm([-(c[1] - a[1]), c[0] - a[0]]); r.push(add(q[i], nn, Math.sin(i / M * waves * 9 + ph) * wid * k)); } return curve(r); };
    return `<path d="${curve(q)}" fill="none" stroke="var(--ol)" stroke-width="${f(wid + 2.4 / sc)}" stroke-linecap="round"/><path d="${curve(q)}" fill="none" stroke="var(--cord)" stroke-width="${f(wid)}" stroke-linecap="round"/><path d="${st(0, .26)}" fill="none" stroke="#d8607a" stroke-width="${f(wid * .18)}" opacity=".55" stroke-linecap="round"/><path d="${st(2.1, .24)}" fill="none" stroke="#7a86d0" stroke-width="${f(wid * .22)}" opacity=".5" stroke-linecap="round"/>`;
  };
  if (eA > .01) {
    const e = embryo(w, t, still); e.px = px;
    const pc = placeOf(embryo(w, 0, true).ext);
    const cw = K([[4.6, 3], [9, 5]], w) / pc.sc;
    const cd = cordPath(e.belly, pc.tl(ins), pc.sc, cw);
    figure += `<g opacity="${f(eA)}" transform="${pc.T}">${cd}${embryoSvg(e, w, t, ow / pc.sc, still)}</g>`;
  }
  if (bA > .01) {
    const b = baby(w, t, still); b.px = px;
    const pc = placeOf(baby(w, 0, true).ext);
    const cw = K([[9, 5], [16, 8], [40, 11]], w) / pc.sc;
    const cd = cordPath(b.belly, pc.tl(ins), pc.sc, cw);
    figure += `<g opacity="${f(bA)}" transform="${pc.T}">${babySvg(b, w, t, cd, ow / pc.sc, still)}</g>`;
  }
  return `<g opacity="${f(op)}">
    <circle cx="${SAC.x}" cy="${SAC.y}" r="${SAC.r - 6}" fill="url(#${px}F)"/>
    <g clip-path="url(#${px}C)">
      <ellipse cx="${f(lx)}" cy="${f(ly)}" rx="110" ry="80" fill="url(#${px}G)" opacity=".5"/>
      ${snd}
      <path d="${curve(pl, true)}" fill="url(#${px}P)" stroke="var(--placd)" stroke-width="1"/>
      <path d="${ves}" fill="none" stroke="var(--placd)" stroke-width="1.3" stroke-linecap="round" opacity="${f(K([[6, 0], [10, .7]], w))}"/>
      ${figure}
      ${fx}
    </g>
    <circle cx="${SAC.x}" cy="${SAC.y}" r="${SAC.r}" fill="none" stroke="var(--wall)" stroke-width="12" opacity="${f(K([[4.6, .5], [8, 1]], w))}"/>
    <circle cx="${SAC.x}" cy="${SAC.y}" r="${SAC.r - 6.5}" fill="none" stroke="#fff" stroke-opacity=".4" stroke-width="1.5"/>
  </g>`;
}

function eggScene(w, t, op, px, still) {
  // weeks 1 to 3: a follicle ripens, the egg is released, sperm arrive
  const m = still ? 0 : 1;
  const fol = K([[1, .55], [1.95, 1], [2.05, 0]], w);
  const er = 78;
  let s = `<g opacity="${f(op)}">`;
  if (fol > 0.01) s += `<circle class="foll" cx="200" cy="200" r="${f(110 + 60 * fol + m * Math.sin(t * .8) * 3)}" opacity="${f(clamp(fol, 0, 1) * .8)}"/>`;
  const corN = 34, corR = er + 24, spinC = m * t * .04;
  for (let i = 0; i < corN; i++) { const a = i / corN * Math.PI * 2 + (i % 2) * .1 + spinC, rr = corR + (i % 3) * 7 + m * Math.sin(t * 1.3 + i) * 1.5; s += `<circle class="cor" cx="${f(200 + rr * Math.cos(a))}" cy="${f(200 + rr * Math.sin(a))}" r="${f(11 + (i % 4))}"/>`; }
  s += `<circle class="zona" cx="200" cy="200" r="${er + 6}"/><circle cx="200" cy="200" r="${er}" fill="url(#${px}E)" stroke="#e3b79c" stroke-width="1.5"/>`;
  s += `<circle class="nuc" cx="${f(188 + m * Math.sin(t * .5) * 3)}" cy="${f(190 + m * Math.cos(t * .4) * 3)}" r="19" opacity=".8"/>`;
  s += `<ellipse cx="172" cy="168" rx="30" ry="18" fill="#fff" opacity=".35" transform="rotate(-30 172 168)"/>`;
  const sp = K([[2.1, 0], [2.4, 1]], w);
  if (sp > 0.01) {
    const n = 12, close = K([[2.1, 1], [2.95, 0]], w);
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2 + 0.3 + m * Math.sin(t * .7 + i * 1.3) * .06;
      let rr = er + 30 + close * (90 + (i % 3) * 20) + m * Math.sin(t * 2.1 + i) * 5;
      if (i === 0) rr = Math.max(er + 4, rr - K([[2.6, 0], [2.95, 40]], w));
      const hx = 200 + rr * Math.cos(a), hy = 200 + rr * Math.sin(a), q = [];
      for (let k = 0; k <= 10; k++) { const x = 5 + k * 4.6; q.push([x, Math.sin(x * .22 - t * 14 * m - i) * 3.2 * (x / 50)]); }
      s += `<g transform="translate(${f(hx)} ${f(hy)}) rotate(${f(a * 180 / Math.PI)})" opacity="${f(sp)}"><path class="sperm" d="${curve(q)}"/><ellipse class="sph" cx="0" cy="0" rx="5.5" ry="3.6"/></g>`;
    }
  }
  return s + "</g>";
}

function cellScene(w, t, op, still) {
  // week 3 to 4.6: cleavage, morula, blastocyst, implantation
  const m = still ? 0 : 1;
  let s = `<g opacity="${f(op)}">`;
  const imp = K([[3.75, 0], [4.3, 1]], w);
  const by = 200 + imp * 40 + m * Math.sin(t * .8) * 3;
  if (imp > 0.01) {
    const ly = 400 - imp * 150, wv = (i, k) => m * Math.sin(t * 1.2 + i * .9 + k) * 4;
    s += `<path class="lining" d="M0 ${f(ly + 10)} ${Array.from({ length: 9 }, (_, i) => `Q${i * 50 + 25} ${f(ly - 14 + wv(i, 0))} ${i * 50 + 50} ${f(ly + (i % 2 ? 10 : 4))}`).join(" ")} L400 400 L0 400Z" opacity="${f(imp)}"/>`;
    s += `<path class="lining2" d="M0 ${f(ly + 40)} ${Array.from({ length: 9 }, (_, i) => `Q${i * 50 + 25} ${f(ly + 24 + wv(i, 2))} ${i * 50 + 50} ${f(ly + 38)}`).join(" ")} L400 400 L0 400Z" opacity="${f(imp * .9)}"/>`;
  }
  const blast = K([[3.5, 0], [3.7, 1]], w);
  const R = 78 + blast * 16, jig = (i, k) => m * Math.sin(t * 1.6 + i * 1.7 + k) * 1.6;
  s += `<circle class="zona" cx="200" cy="${f(by)}" r="${f(R + 6)}" opacity="${f(1 - blast)}"/>`;
  if (blast < 1) {
    const k = clamp(Math.floor((w - 3) / 0.1), 0, 5), n = [1, 2, 4, 8, 16, 32][k];
    s += `<g opacity="${f(1 - blast)}">`;
    if (n === 1) s += `<circle class="cell" cx="200" cy="${f(by)}" r="${R - 4}"/><circle class="nuc" cx="200" cy="${f(by)}" r="12"/>`;
    else if (n === 2) s += `<circle class="cell" cx="${f(200 - R * .48 + jig(0, 0))}" cy="${f(by + jig(0, 1))}" r="${f(R * .5)}"/><circle class="cell" cx="${f(200 + R * .48 + jig(1, 0))}" cy="${f(by + jig(1, 1))}" r="${f(R * .5)}"/>`;
    else {
      const cr = R * Math.sqrt(0.78 / n) * 1.12;
      for (let i = 0; i < n; i++) { const rr = (R - cr) * Math.sqrt((i + .5) / n), a = i * 2.39996; s += `<circle class="cell" cx="${f(200 + rr * Math.cos(a) + jig(i, 0))}" cy="${f(by + rr * Math.sin(a) + jig(i, 1))}" r="${f(cr)}"/>`; }
    }
    s += "</g>";
  }
  if (blast > 0) {
    const rs = m * t * 3;
    s += `<g opacity="${f(blast)}" transform="rotate(${f(rs % 360)} 200 ${f(by)})"><circle cx="200" cy="${f(by)}" r="${f(R)}" fill="var(--fluidA)" stroke="#e1ac93" stroke-width="1"/>`;
    const n = 26;
    for (let i = 0; i < n; i++) { const a = i / n * Math.PI * 2, x = 200 + (R - 6) * Math.cos(a), y = by + (R - 6) * Math.sin(a); s += `<ellipse class="cell" cx="${f(x)}" cy="${f(y)}" rx="10" ry="6.5" transform="rotate(${f(a * 180 / Math.PI + 90)} ${f(x)} ${f(y)})"/>`; }
    s += "</g>";
    for (let i = 0; i < 9; i++) { const a = Math.PI / 2 + (i - 4) * .2, rr = R - 22 - (i % 2) * 11; s += `<circle class="icm" cx="${f(200 + rr * Math.cos(a) + jig(i, 2))}" cy="${f(by + rr * Math.sin(a) + jig(i, 3))}" r="10" opacity="${f(blast)}"/>`; }
  }
  return s + "</g>";
}

function draw(svg, w, t, still) {
  const e = K([[1, 1], [2.9, 1], [3.02, 0]], w);
  const c = w < 2.9 ? 0 : K([[2.9, 0], [3.02, 1], [4.4, 1], [4.75, 0]], w);
  const s = w < 4.4 ? 0 : K([[4.4, 0], [4.75, 1]], w);
  const sk = skinAt(w);
  svg.style.setProperty("--sk", sk);
  svg.style.setProperty("--skf", hmix(sk, "#c9707a", .32));
  svg.style.setProperty("--ol", hmix(sk, "#a2475a", .62));
  const px = svg.id;
  svg.innerHTML = defs(px) + (e > 0.01 ? eggScene(w, t, e, px, still) : "") + (c > 0.01 ? cellScene(Math.max(w, 3), t, c, still) : "") + (s > 0.01 ? sacScene(Math.max(w, 4.6), t, s, px, still) : "");
}


function caption(w) {
  if (w < 1.9) return "An egg ripening inside its follicle";
  if (w < 2.15) return "Ovulation: the egg is released";
  if (w < 2.95) return "Sperm reach the egg in the fallopian tube";
  if (w < 3.5) { const n = [1, 2, 4, 8, 16, 32][clamp(Math.floor((w - 3) / 0.1), 0, 5)]; return n === 1 ? "Fertilised egg: one cell, 46 chromosomes" : n >= 16 ? "Morula: a ball of " + n + " cells" : "Dividing: " + n + " cells"; }
  if (w < 3.8) return "Blastocyst: about 100 cells, hollow inside";
  if (w < 4.6) return "Implanting in the womb lining";
  if (w < 10) return "Embryo in its amniotic sac, with the yolk sac";
  if (w < 31) return "Fetus, joined to the placenta by the cord";
  if (w < 34) return "Turning head down";
  return "Head down, ready for birth";
}

export { draw, caption, sizeAt, bpmAt, fmtLen, fmtWt, triOf, K, lerp, clamp, f, esc };
