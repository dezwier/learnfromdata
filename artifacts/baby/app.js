// The page: one timeline from three months before conception to the first birthday, the drawn
// baby that follows the scroll, and the guides. Generic for everyone; journal.js adds what a
// signed-in family keeps (on private.learnfromdata.ai/baby/ only).
import { W, CHAPTERS, FOOD, CAFF, GAIN, MYTHS, WARN, STAGES, RELIEF, AFTER } from "./content.js?v=3";
import { BEFORE, OVER, BIRTH, POST, CATS, PREP, HORMONES, MEASURES } from "./journey.js?v=3";
import { draw, caption, sizeAt, bpmAt, fmtLen, fmtWt, K, clamp, f } from "./art.js?v=3";
import { buildRows, rowAt, toDay, fromDay, ageText, LMP, CONCEPTION, PHASES } from "./timeline.js?v=3";
import { initJournal } from "./journal.js?v=3";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
export const h = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const local = () => { const t = new Date(); return Math.round(Date.UTC(t.getFullYear(), t.getMonth(), t.getDate()) / 864e5); };
const dfmt = (opt) => (day) => new Date(day * 864e5).toLocaleDateString(undefined, { ...opt, timeZone: "UTC" });
export const fmtLong = dfmt({ weekday: "short", day: "numeric", month: "long", year: "numeric" });
export const fmtShort = dfmt({ day: "numeric", month: "short" });
const fmtShortY = dfmt({ day: "numeric", month: "short", year: "numeric" });

// due, birth: day numbers (days since 1970) or null. J: the signed-in family's journal, or null.
export const S = { due: null, birth: null, name: "", rows: buildRows(0), today: local(), track: "both", ticks: {}, J: null, journal: null };
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} },
};

// ------------------------------------------------------------------ dates
// Signed out: one date kept in this browser, as the old page did ({kind, v}).
let dateKind = "due";
function loadLocalDate() {
  const s = store.get("lfd-pregnancy-date", null);
  S.due = S.birth = null;
  if (!s || !s.v) return;
  dateKind = s.kind || "due";
  const d = toDay(s.v);
  if (dateKind === "lmp") S.due = d + 280;
  else if (dateKind === "birth") { S.due = d; S.birth = d; }
  else S.due = d;
}
export const born = () => S.birth != null;
export const birthOff = () => (born() ? S.birth - S.due : 0);
export const todayOff = () => (S.due == null ? null : S.today - S.due);
export const nowRow = () => (S.due == null ? null : rowAt(S.rows, todayOff()));
// The calendar day a row starts on, when a date is known.
export const rowDay = (r) => (S.due == null ? null : S.due + r.from);
// The row an entry's day belongs to (the first or last row when outside the timeline).
export function rowOfDay(day) {
  const off = day - S.due;
  if (off === birthOff()) return S.rows.find((r) => r.kind === "birth");   // the day itself
  return rowAt(S.rows, off) || (off < S.rows[0].from ? S.rows[0] : S.rows.at(-1));
}

// ------------------------------------------------------------------ rows
const info = (r) => r.kind === "pre" ? BEFORE[r.id] : r.kind === "preg" ? (W[r.n] || OVER[r.n]) : r.kind === "birth" ? BIRTH : POST[r.id];
export const rowTitle = (r) => r.kind === "preg" ? "Week " + r.n : info(r).t;
const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 40);
export const tickKey = (id, text) => id + ":" + slug(text);
const CHAP = {
  before: { k: "Before conception · three months", h: "Getting ready", p: "The months before matter more than most people expect: eggs and sperm are made now, and the first weeks of a pregnancy pass before a test turns positive.", c: ["Folic acid", "Check-up", "Cycle"] },
  t1: CHAPTERS[1], t2: CHAPTERS[14], t3: CHAPTERS[28],
  m0: { k: "The first twelve weeks", h: "The fourth trimester", p: "A newborn is finishing outside what a longer pregnancy would have done inside. Feeding, sleeping and crying fill the days, and somewhere around six weeks comes the first real smile. For you: recovery, and learning a new person.", c: ["Feeding", "Heel prick", "First smile", "First vaccines"] },
  m4: { k: "Months 4 to 12", h: "From rolling to walking", p: "The baby rolls, sits, eats, crawls and pulls up to stand, in that order for most and in their own order for some. By the first birthday it weighs about three times what it did at birth.", c: ["Solid food", "Sitting", "Crawling", "First words", "First steps"] },
};

function datesOf(r) {
  if (S.due == null) return "";
  const a = S.due + r.from, b = S.due + r.to - 1;
  return r.kind === "birth" ? (born() ? fmtLong(a) : "around " + fmtShortY(a)) : a === b ? fmtShortY(a) : `${fmtShort(a)} – ${fmtShortY(b)}`;
}

function rowHtml(r) {
  const x = info(r), t = todayOff(), now = nowRow() === r || (r.kind === "birth" && born() && t === r.from);
  const sub = r.kind === "preg" ? "" : x.h;
  let size = "";
  if (r.kind === "preg" && (x.fr || x.l)) size = `<p class="size">${x.e ? `<span class="e">${x.e}</span>` : ""}${x.fr ? `<span>The size of <b>${x.fr}</b></span>` : ""}${x.l ? `<span>· ${fmtLen(x.l)}</span>` : ""}${x.g ? `<span>· ${fmtWt(x.g)}</span>` : ""}</p>`;
  if (r.kind === "post") size = `<p class="size"><span class="e">👶</span><span>Typically <b>${f(x.l)} cm</b> and <b>${fmtWt(x.g)}</b></span></p>`;
  const prep = PREP[r.id] || [];
  return `<article class="row${now ? " now" : ""}${r.kind === "birth" ? " is-birth" : ""}" id="${r.id}" data-p="${r.phase}">
    <div class="row-h"><h3>${rowTitle(r)}</h3>${sub ? `<span class="sub">${sub}</span>` : ""}${now ? `<span class="nowpill">Today · ${ageText(t, birthOff(), born())}</span>` : ""}<span class="dates">${datesOf(r)}</span></div>
    ${x.m.length ? `<div class="tags">${x.m.map(([c, l]) => `<span class="tag ${c}">${l}</span>`).join("")}</div>` : ""}
    <div class="cols">
      <section class="c-baby"><h4>${r.kind === "pre" ? "The body" : r.kind === "preg" && r.n < 3 ? "The egg" : r.kind === "preg" && r.n < 11 ? "The embryo" : "The baby"}</h4>${size}<p>${x.b}</p>
        <h4 class="you-h">${r.kind === "pre" || r.kind === "post" ? "You two" : "You"}</h4><p>${x.y}</p>
        ${x.k ? `<div class="know"><h4>Good to know</h4><p>${x.k}</p></div>` : ""}</section>
      ${prep.length ? `<section class="c-prep"><h4>Preparations</h4>${prep.map(([c, text]) => ckHtml(r.id, c, text)).join("")}</section>` : ""}
    </div>
    <div class="mine" data-mine="${r.id}" hidden></div>
  </article>`;
}
const ckHtml = (id, c, text, extra = "") => { const k = tickKey(id, text); return `<label class="ck"><input type="checkbox" data-tick="${k}" data-row="${id}"${S.ticks[k] ? " checked" : ""}><i class="cat" title="${CATS[c][0]}">${CATS[c][1]}</i><span>${text}${extra}</span></label>`; };

function renderRows() {
  let html = "", phase = "";
  for (const r of S.rows) {
    if (r.phase !== phase) {
      phase = r.phase;
      const c = CHAP[phase];
      if (c) html += `<div class="chap" id="ch-${phase}"><p class="kick">${c.k}</p><h2>${c.h}</h2><p>${c.p}</p><div class="chips">${c.c.map((x) => `<span>${x}</span>`).join("")}</div></div>`;
    }
    html += rowHtml(r);
  }
  $("#rows").innerHTML = html;
  rowEls = $$(".row", $("#rows"));
  S.J?.decorate();
}
let rowEls = [];

// ------------------------------------------------------------------ the "you" panel
function renderYou() {
  const el = $("#you"), t = todayOff();
  if (S.journal) return void (el.innerHTML = S.J.youHtml(summary()));
  const invite = S.J ? S.J.inviteHtml() : "";
  if (S.due == null) {
    el.innerHTML = `<h3>Where are you now?</h3>
      <div class="rowf"><span class="seg" role="group" aria-label="Date type" id="kindSeg">${[["due", "Due date"], ["lmp", "First day of last period"], ["birth", "Birth date"]].map(([k, l]) => `<button type="button" data-k="${k}" aria-pressed="${k === dateKind}">${l}</button>`).join("")}</span>
      <input type="date" id="ddate" aria-label="Date"></div>
      <p class="hint">Enter a date to put real dates on the timeline and open it at today. It stays in this browser only.</p>${invite}`;
  } else {
    el.innerHTML = `${summary()}<div class="acts">${nowRow() ? `<button class="pri" type="button" data-go="today">Go to today</button>` : ""}<button type="button" id="dclear">Change the date</button></div>${invite}`;
  }
}
// Where they are today, in words, with a bar over the whole timeline.
function summary() {
  const t = todayOff(), r = nowRow(), first = S.rows[0].from, last = S.rows.at(-1).to;
  const p = clamp((t - first) / (last - first), 0, 1) * 100;
  let big, sub;
  if (t < first) { big = "Not started yet"; sub = `The timeline starts on ${fmtLong(S.due + first)}, three months before conception.`; }
  else if (t >= last) { big = "Past the first birthday"; sub = `Born ${fmtLong(S.due + birthOff())}. The timeline ends at one year.`; }
  else if (born() && t >= birthOff()) { big = ageText(t, birthOff(), true); sub = `Born ${fmtLong(S.birth)} · first birthday in ${last - t} days`; }
  else if (t < LMP) { big = "Getting ready"; sub = `${CONCEPTION - t} days to conception, if the dates hold · due ${fmtLong(S.due)}`; }
  else { const left = -t; big = ageText(t); sub = `${r ? rowTitle(r) + " · " : ""}Due ${fmtLong(S.due)} · ${left > 0 ? left + " days to go" : left === 0 ? "today!" : -left + " days past the due date"}`; }
  return `<b class="big ff">${big}</b><span class="sub">${sub}</span><div class="prog" title="Where today is on the whole timeline"><i style="width:${f(p)}%"></i></div>`;
}

// ------------------------------------------------------------------ overview strip
const PHASEBG = { before: "var(--soft)", t1: "var(--t1)", t2: "var(--t2)", t3: "var(--t3)", m0: "color-mix(in srgb,var(--plum) 22%,var(--bg))", m4: "color-mix(in srgb,var(--plum) 12%,var(--bg))" };
function renderRibbon() {
  const first = S.rows[0].from, last = S.rows.at(-1).to, B = birthOff();
  const x = (d) => 14 + (d - first) / (last - first) * 972;
  let s = "";
  for (const [id, label] of PHASES) {
    const rs = S.rows.filter((r) => r.phase === id && r.to > r.from);
    if (!rs.length) continue;
    const a = x(rs[0].from), b = x(rs.at(-1).to);
    s += `<rect x="${f(a)}" y="34" width="${f(b - a - 2)}" height="22" rx="6" fill="${PHASEBG[id]}"/><text class="ph" x="${f((a + b) / 2)}" y="49.5" text-anchor="middle">${b - a > 80 ? label : label.replace("Trimester ", "T").replace(" months", " m")}</text>`;
  }
  // Pregnancy milestones that an early birth overtook are left out.
  const ms = [[CONCEPTION, "Conception"], [LMP + 84, "12-week scan"], [LMP + 140, "20-week scan"], [LMP + 175, "Glucose test"], [LMP + 259, "Full term"]].filter(([d]) => d < B - 6)
    .concat([[B, "Birth"], [B + 45, "First smile"], [B + 183, "Solid food"], [B + 250, "Crawling"], [B + 365, "First birthday"]]);
  ms.forEach(([d, l], i) => {
    const up = i % 2 === 0, cx = x(d);
    s += `<line x1="${f(cx)}" x2="${f(cx)}" y1="${up ? 22 : 56}" y2="${up ? 34 : 68}" stroke="var(--mut)"/><circle cx="${f(cx)}" cy="${up ? 34 : 56}" r="${l === "Birth" ? 5 : 3}" fill="${l === "Birth" ? "var(--rose)" : "var(--ink)"}"/><text class="ms" x="${f(clamp(cx, 40, 960))}" y="${up ? 17 : 81}" text-anchor="middle">${l}</text>`;
  });
  const t = todayOff();
  if (t != null && t >= first && t < last) s += `<line x1="${f(x(t))}" x2="${f(x(t))}" y1="26" y2="64" stroke="var(--rose)" stroke-width="3" stroke-linecap="round"/><text class="td" x="${f(clamp(x(t), 30, 970))}" y="94" text-anchor="middle">Today</text>`;
  const svg = $("#ribbon");
  svg.innerHTML = s;
  svg.onclick = (e) => {
    const r = svg.getBoundingClientRect(), d = first + ((e.clientX - r.left) / r.width * 1000 - 14) / 972 * (last - first);
    const row = rowAt(S.rows, Math.round(clamp(d, first, last - 1)));
    if (row) goRow(row.id);
  };
}

// ------------------------------------------------------------------ phase bar, views
const nav = $("#nav"), bar = $("#bar");
$("#phases").innerHTML = PHASES.map(([id, l]) => `<button type="button" data-ph="${id}">${l}</button>`).join("");
$("#phases").onclick = (e) => { const b = e.target.closest("button"); if (b) goRow(S.rows.find((r) => r.phase === b.dataset.ph).id); };
// On a phone the phases are one select, to leave the bar to the switch and Today.
$("#phaseSel").innerHTML = PHASES.map(([id, l]) => `<option value="${id}">${l}</option>`).join("");
$("#phaseSel").onchange = (e) => goRow(S.rows.find((r) => r.phase === e.target.value).id, false);
$("#trackSeg").onclick = (e) => {
  const b = e.target.closest("button"); if (!b) return;
  S.track = b.dataset.t; document.body.dataset.track = S.track; store.set("lfd-baby-track", S.track);
  $$("#trackSeg button").forEach((x) => x.setAttribute("aria-pressed", x === b));
  if (curRow) jump(document.getElementById(curRow.id));
};
function setTops() {
  const sticky = getComputedStyle(nav).position === "sticky", nh = sticky ? nav.offsetHeight : 0;
  document.documentElement.style.setProperty("--navh", nh + "px");
  document.documentElement.style.setProperty("--top", nh + bar.offsetHeight + "px");
}
export function goRow(id, smooth = !reduce) {
  if (view !== "timeline") show("timeline");
  jump(document.getElementById(id), smooth);
}
// The stylesheet scrolls smoothly, but a browser's own smooth scroll over a long page can stop
// short (the page shifts under it as rows pass), so the glide is ours: eased, about a second, aimed
// at where the row is on each frame, and dropped the moment the reader scrolls themselves.
let gliding = 0;
const KEYS = ["wheel", "touchstart", "keydown", "pointerdown"];
function jump(el, smooth = false) {
  if (!el) return;
  cancelAnimationFrame(gliding);
  const root = document.documentElement;
  const gap = () => el.getBoundingClientRect().top - (parseFloat(getComputedStyle(el).scrollMarginTop) || 0);
  const to = (y) => { root.style.scrollBehavior = "auto"; scrollTo(0, y); };
  const done = () => { cancelAnimationFrame(gliding); KEYS.forEach((k) => removeEventListener(k, done)); requestAnimationFrame(() => (root.style.scrollBehavior = "")); };
  if (!smooth || Math.abs(gap()) < 2) { to(scrollY + gap()); done(); return; }
  const from = scrollY, t0 = performance.now(), ms = Math.min(1100, 450 + Math.abs(gap()) / 12);
  const step = (now) => {
    const k = Math.min(1, (now - t0) / ms), e = k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
    if (!el.isConnected) return done();
    to(from + (scrollY + gap() - from) * e);
    if (k < 1) gliding = requestAnimationFrame(step); else done();
  };
  KEYS.forEach((k) => addEventListener(k, done, { passive: true }));
  gliding = requestAnimationFrame(step);
}
export function goToday(smooth) { const r = nowRow(); if (r) goRow(born() && todayOff() === r.from && r.id === "pw1" ? "birth" : r.id, smooth); }

const VIEWS = ["timeline", "lists", "food", "body", "hormones", "warning", "birth", "after", "measures", "photos"];
let view = "timeline";
function show(v, push = true) {
  if (!VIEWS.includes(v)) v = "timeline";
  view = v;
  $$(".view").forEach((s) => (s.hidden = s.id !== "v-" + v));
  $$("#nav a[data-v]").forEach((a) => a.classList.toggle("on", a.dataset.v === v));
  if (push && location.hash.slice(1) !== v) history.replaceState(null, "", v === "timeline" ? location.pathname + location.search : "#" + v);
  if (v !== "timeline") scrollTo({ top: 0, behavior: "instant" }); else { setTops(); onScroll(); }
}
function route() {
  const id = location.hash.slice(1);
  if (VIEWS.includes(id)) return show(id, false);
  show("timeline", false);
  if (id === "today") goToday(false); else if (id && document.getElementById(id)?.classList.contains("row")) goRow(id, false);
}
nav.addEventListener("click", (e) => { const a = e.target.closest("a[data-v]"); if (a) { e.preventDefault(); show(a.dataset.v); } });
addEventListener("hashchange", route);

// ------------------------------------------------------------------ the stage: follows the scroll
const art = $("#art"), yearart = $("#yearart");
const sWk = $("#sWk"), sUnit = $("#sUnit"), sDay = $("#sDay"), sTri = $("#sTri"), sEmo = $("#sEmo"), sFruit = $("#sFruit"), sLen = $("#sLen"), sLenL = $("#sLenL"), sWt = $("#sWt"), sLeft = $("#sLeft"), sLeftL = $("#sLeftL"), sLike = $("#sLike"), sCapt = $("#sCapt"), sBeat = $("#sBeat"), sBpm = $("#sBpm"), sHead = $("#sHead");
const PHASEPILL = { before: ["Before conception", "var(--soft)"], t1: ["First trimester", "var(--t1)"], t2: ["Second trimester", "var(--t2)"], t3: ["Third trimester", "var(--t3)"], birth: ["Birth", "var(--t1)"], m0: ["First three months", "color-mix(in srgb,var(--plum) 22%,var(--bg))"], m4: ["Months 4 to 12", "color-mix(in srgb,var(--plum) 22%,var(--bg))"] };
let artTarget = 1, artW = 1, artOn = true, curRow = null, shown = "";

const growth = $("#growth");
const gx = (w) => 26 + (w - 8) / 32 * 186, gy = (g) => 92 - g / 3500 * 80;
{
  let d = "";
  for (let i = 8; i <= 40; i++) d += (i === 8 ? "M" : "L") + f(gx(i)) + " " + f(gy(W[i].g));
  growth.innerHTML = `<path d="${d}L${f(gx(40))} 92L${f(gx(8))} 92Z" fill="color-mix(in srgb,var(--rose) 16%,transparent)"/><path d="${d}" fill="none" stroke="var(--rose)" stroke-width="2"/>
  <line x1="26" x2="212" y1="92" y2="92" stroke="var(--rule)"/>${[1, 2, 3].map((k) => `<text x="22" y="${f(gy(k * 1000) + 4)}" text-anchor="end">${k} kg</text><line x1="26" x2="212" y1="${f(gy(k * 1000))}" y2="${f(gy(k * 1000))}" stroke="var(--rule)" stroke-dasharray="2 3"/>`).join("")}
  ${[8, 16, 24, 32, 40].map((k) => `<text x="${f(gx(k))}" y="106" text-anchor="middle">${k}</text>`).join("")}
  <line id="gml" y1="12" y2="92" stroke="var(--ink)" stroke-width="1" stroke-dasharray="2 2"/><circle id="gmc" r="4.5" fill="var(--rose)" stroke="var(--bg)" stroke-width="2"/>`;
}
const gml = $("#gml"), gmc = $("#gmc"), bodyEl = $("#womb"), bodyTxt = $("#bodyTxt");
const fundus = (w) => K([[1, 100], [12, 92], [16, 76], [20, 58], [36, 20], [38, 23], [40, 26]], w);
function fundusTxt(w) {
  if (w < 12) return "Still hidden behind the pubic bone";
  if (w < 15) return "Just above the pubic bone";
  if (w < 19) return "Halfway to the navel";
  if (w < 22) return "At the navel";
  if (w < 35) return `About ${Math.round(w)} cm above the pubic bone`;
  if (w < 37) return "Up under the ribs";
  return "Dropping as the baby engages";
}
function drawBody(w) {
  const top = fundus(w), wd = K([[1, 10], [12, 16], [20, 26], [30, 34], [40, 40]], w), bump = K([[12, 0], [20, 6], [30, 14], [40, 20]], w), cx = 64;
  bodyEl.innerHTML = `<path d="M${cx - 36} 4 C${cx - 40} 30 ${cx - 30} 46 ${cx - 34 - bump * .25} 62 C${cx - 40 - bump * .35} 80 ${cx - 40} 96 ${cx - 36} 108 M${cx + 36} 4 C${cx + 40} 30 ${cx + 30} 46 ${cx + 34 + bump * .25} 62 C${cx + 40 + bump * .35} 80 ${cx + 40} 96 ${cx + 36} 108" fill="none" stroke="var(--mut)" stroke-width="1.5" stroke-linecap="round"/>
  <path d="M${cx - 22} 18 Q${cx} 30 ${cx + 22} 18" fill="none" stroke="var(--rule)" stroke-width="2"/><path d="M${cx - 18} 95 Q${cx} 88 ${cx + 18} 95" fill="none" stroke="var(--rule)" stroke-width="3"/>
  <ellipse cx="${cx}" cy="${f((top + 100) / 2)}" rx="${f(wd / 2)}" ry="${f((100 - top) / 2)}" fill="color-mix(in srgb,var(--rose) 30%,transparent)" stroke="var(--rose)" stroke-width="1.5"/>
  <circle cx="${cx}" cy="58" r="2" fill="var(--ink)"/><line x1="${cx + 26}" x2="${cx + 54}" y1="${f(top)}" y2="${f(top)}" stroke="var(--ink)" stroke-dasharray="2 2"/>
  <text x="${cx + 58}" y="22">ribs</text><text x="${cx + 58}" y="61">navel</text><text x="${cx + 58}" y="96">pubic bone</text>`;
  const kg = w <= 13 ? [0.5 * w / 13, 2 * w / 13] : [0.5 + 0.35 * (w - 13), 2 + 0.5 * (w - 13)];
  bodyTxt.innerHTML = `<b>${fundusTxt(w)}.</b> Typical gain so far: ${w < 4 ? "none" : kg[0].toFixed(1) + "–" + kg[1].toFixed(1) + " kg"}.`;
}

// The first year: the typical weight, a marker for where the scroll is, and the family's own
// weighings when their journal has them.
function drawYear(dayAfterBirth) {
  const pts = [[0, 3300]];
  for (const r of buildRows(0)) if (r.kind === "post") pts.push([(r.from + r.to) / 2, POST[r.id].g]);
  pts.push([365, 9300]);
  const x = (d) => 44 + d / 365 * 340, y = (g) => 268 - (g - 2000) / 9000 * 230;
  const d = pts.map(([a, g], i) => (i ? "L" : "M") + f(x(a)) + " " + f(y(g))).join("");
  const at = K(pts, clamp(dayAfterBirth, 0, 365));
  const own = S.J ? S.J.babyWeights() : [];
  yearart.innerHTML = `<path d="${d}L${f(x(365))} 268L${f(x(0))} 268Z" fill="color-mix(in srgb,var(--plum) 14%,transparent)"/><path d="${d}" fill="none" stroke="var(--plum)" stroke-width="2.5"/>
  ${[3, 5, 7, 9, 11].map((k) => `<text x="38" y="${f(y(k * 1000) + 4)}" text-anchor="end">${k} kg</text><line x1="44" x2="384" y1="${f(y(k * 1000))}" y2="${f(y(k * 1000))}" stroke="var(--rule)" stroke-dasharray="2 3"/>`).join("")}
  ${[0, 3, 6, 9, 12].map((m) => `<text x="${f(x(m * 30.4375))}" y="288" text-anchor="middle">${m ? m + " m" : "birth"}</text>`).join("")}
  ${own.map(([a, g]) => `<circle cx="${f(x(clamp(a, 0, 365)))}" cy="${f(y(clamp(g, 2000, 11000)))}" r="4" fill="var(--rose)" stroke="var(--bg)" stroke-width="1.5"/>`).join("")}
  <line x1="${f(x(dayAfterBirth))}" x2="${f(x(dayAfterBirth))}" y1="30" y2="268" stroke="var(--ink)" stroke-dasharray="2 2"/><circle cx="${f(x(dayAfterBirth))}" cy="${f(y(at))}" r="6" fill="var(--plum)" stroke="var(--bg)" stroke-width="2"/>
  <text x="44" y="16" style="font-weight:600;fill:var(--ink)">Weight in the first year</text>${own.length ? `<text x="384" y="16" text-anchor="end" style="fill:var(--rose)">● yours</text>` : ""}`;
}

function update(r, frac) {
  const x = info(r), mode = r.kind === "preg" ? "preg" : r.kind === "pre" ? "pre" : "year";
  if (r.id !== shown) {
    shown = r.id;
    if (curRow) document.getElementById(curRow.id)?.classList.remove("cur");
    curRow = r; document.getElementById(r.id)?.classList.add("cur");
    const [pl, bg] = PHASEPILL[r.phase]; sTri.textContent = pl; sTri.style.background = bg;
    $$("#phases button").forEach((b) => b.classList.toggle("on", b.dataset.ph === r.phase));
    $("#phaseSel").value = r.phase;
    $("#phases .on")?.scrollIntoView({ block: "nearest", inline: "nearest" });
    art.toggleAttribute("hidden", mode === "year"); yearart.toggleAttribute("hidden", mode !== "year");  // SVG has no .hidden artOn = mode !== "year";
    $("#sExtra").hidden = mode !== "preg"; $("#sStats").hidden = mode === "pre"; sHead.hidden = mode === "preg";
    $(".st-size").hidden = mode !== "preg"; $(".hm").hidden = false;
    if (mode === "preg") {
      sWk.textContent = r.n; sUnit.textContent = "week";
      if (x.e) sEmo.textContent = x.e; else if (x.dot) sEmo.innerHTML = `<i class="dot" style="width:${x.dot * 2}px;height:${x.dot * 2}px"></i>`; else sEmo.textContent = "";
      sEmo.style.visibility = x.e || x.dot ? "visible" : "hidden";
      sLike.textContent = x.fr ? "The size of" : "Week 1"; sFruit.textContent = x.fr || "Your period";
      sLen.textContent = fmtLen(x.l); sLenL.textContent = r.n >= 20 ? "Head to heel" : r.n >= 6 ? "Head to bottom" : "Length";
      sLeftL.textContent = "Due in";
    } else if (mode === "pre") {
      sWk.textContent = r.n; sUnit.textContent = r.n > 1 ? "months" : "month"; sDay.textContent = "before conception";
      sHead.textContent = x.h; sCapt.textContent = "An egg ripening inside its follicle"; sBeat.hidden = true;
      artTarget = 1.2; if (reduce) draw(art, 1.2, 0, true);
    } else {
      sWk.textContent = r.kind === "birth" ? "0" : r.n; sUnit.textContent = r.kind === "birth" ? "day" : r.unit === "week" ? "week" : "months"; sDay.textContent = r.kind === "birth" ? "the birth" : "after birth";
      sHead.textContent = x.h; sCapt.textContent = ""; sBeat.hidden = true;
      sLenL.textContent = "Length"; sLen.textContent = (x.l || 50) + " cm"; sWt.textContent = fmtWt(x.g || 3400);
      sLeftL.textContent = "First birthday in"; const left = S.rows.at(-1).to - r.from; sLeft.textContent = left >= 60 ? Math.round(left / 30.4375) + " months" : Math.round(left / 7) + " weeks";
    }
  }
  if (mode === "preg") {
    const w = clamp(r.n + frac, 1, 40.99), day = Math.min(6, Math.floor(frac * 7));
    artTarget = w; if (reduce) draw(art, w, 0, true);
    sDay.textContent = `day ${day + 1} of 7`;
    const z = sizeAt(w); sWt.textContent = fmtWt(z.g);
    const left = Math.max(0, 280 - Math.round((w - 1) * 7)); sLeft.textContent = left >= 14 ? Math.round(left / 7) + " weeks" : left + " days";
    sCapt.textContent = caption(w);
    const bpm = bpmAt(w); sBeat.hidden = !bpm;
    if (bpm) { sBpm.textContent = Math.round(bpm) + " bpm"; sBeat.style.setProperty("--beat", (60 / bpm).toFixed(3) + "s"); }
    const gw = clamp(w, 8, 40);
    gml.setAttribute("x1", f(gx(gw))); gml.setAttribute("x2", f(gx(gw))); gmc.setAttribute("cx", f(gx(gw))); gmc.setAttribute("cy", f(gy(w < 8 ? 0 : z.g || 0)));
    drawBody(w);
  } else if (mode === "year") drawYear(clamp(r.from - birthOff() + frac * Math.max(r.to - r.from, 0), 0, 365));
}

let ticking = false;
function onScroll() {
  if (ticking || view !== "timeline") return; ticking = true;
  requestAnimationFrame(() => {
    ticking = false;
    const anchor = innerHeight * 0.42;
    let i = 0, frac = 0;
    for (let k = 0; k < rowEls.length; k++) {
      const b = rowEls[k].getBoundingClientRect();
      if (b.top <= anchor) { i = k; frac = clamp((anchor - b.top) / Math.max(b.height, 1), 0, 0.999); } else break;
    }
    if (rowEls.length) update(S.rows[i], frac);
  });
}
addEventListener("scroll", onScroll, { passive: true });
addEventListener("resize", () => { setTops(); onScroll(); });

// one loop draws whatever is on screen, at about 30 frames a second
const heroArt = $("#heroart"), heroCap = $("#herocap");
const vis = (el) => { const r = el.getBoundingClientRect(); return r.bottom > 0 && r.top < innerHeight && r.width > 0; };
if (reduce) { draw(heroArt, 24, 0, true); heroCap.textContent = "Week 24"; }
else {
  const t0 = performance.now(); let last = 0, prev = t0;
  const loop = (now) => {
    requestAnimationFrame(loop);
    if (now - last < 32 || view !== "timeline") return;
    const dt = Math.min(.1, (now - prev) / 1000); prev = now; last = now;
    const t = (now - t0) / 1000;
    if (vis(heroArt)) { const p = (t / 30) % 1, hw = 1 + 39.9 * (p < .92 ? p / .92 : 1); draw(heroArt, hw, t, false); const lbl = "Week " + Math.floor(hw); if (heroCap.textContent !== lbl) heroCap.textContent = lbl; }
    if (artOn && vis(art)) { artW += (artTarget - artW) * (1 - Math.exp(-dt * 7)); if (Math.abs(artTarget - artW) < .002) artW = artTarget; draw(art, artW, t, false); }
  };
  requestAnimationFrame(loop);
}

// ------------------------------------------------------------------ ticks and lists
// Signed out, ticks stay in this browser; with a journal they are the family's.
S.ticks = store.get("lfd-baby-ticks", {});
document.addEventListener("change", (e) => {
  const k = e.target.dataset?.tick; if (!k) return;
  const on = e.target.checked;
  if (on) S.ticks[k] = 1; else delete S.ticks[k];
  $$(`input[data-tick="${CSS.escape(k)}"]`).forEach((x) => (x.checked = on));
  if (S.journal) S.J.tick(k, on, e.target.dataset.row); else store.set("lfd-baby-ticks", S.ticks);
  listProgress();
});
function renderLists() {
  $("#lists").innerHTML = Object.entries(CATS).map(([c, [name, icon]]) => {
    const items = S.rows.flatMap((r) => (PREP[r.id] || []).filter((p) => p[0] === c).map((p) => [r, p[1]]));
    return `<div class="cl"><div class="cl-h"><h3>${icon} ${name}</h3><span></span></div><div class="pbar"><i></i></div>${items.map(([r, text]) => ckHtml(r.id, c, text, `<small><a href="#${r.id}" data-row-link="${r.id}">${rowTitle(r)}${S.due != null ? " · " + fmtShort(S.due + r.from) : ""}</a></small>`)).join("")}</div>`;
  }).join("");
  listProgress();
}
function listProgress() {
  $$("#lists .cl").forEach((cl) => {
    const all = $$("input", cl), on = all.filter((x) => x.checked).length;
    $(".cl-h span", cl).textContent = `${on} of ${all.length}`; $(".pbar i", cl).style.width = (on / all.length * 100) + "%";
  });
}
document.addEventListener("click", (e) => {
  const a = e.target.closest("[data-row-link]"); if (a) { e.preventDefault(); goRow(a.dataset.rowLink); return; }
  if (e.target.closest("[data-go=today]")) goToday();
  if (e.target.closest("#dclear")) { store.set("lfd-pregnancy-date", null); loadLocalDate(); refresh(); }
  const kb = e.target.closest("#kindSeg button");
  if (kb) { dateKind = kb.dataset.k; $$("#kindSeg button").forEach((x) => x.setAttribute("aria-pressed", x === kb)); }
});
document.addEventListener("change", (e) => {
  if (e.target.id !== "ddate" || !e.target.value) return;
  store.set("lfd-pregnancy-date", { kind: dateKind, v: e.target.value });
  loadLocalDate(); refresh(); goToday(false);
});
$("#todayBtn").onclick = () => goToday();

// ------------------------------------------------------------------ guides
$("#foodcols").innerHTML = [["eat", "Eat well", FOOD.eat], ["lim", "Limit", FOOD.lim], ["avoid", "Avoid", FOOD.avoid]].map(([c, t, list]) =>
  `<div class="col ${c}"><h3><i></i>${t}</h3><div class="items">${list.map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join("")}</div></div>`).join("");
const caffEl = $("#caff"), cfCount = CAFF.map(() => 0);
caffEl.innerHTML = CAFF.map(([n, mg], i) => `<div class="cf"><span>${n}</span><span class="t"><i style="width:${mg / 200 * 100}%"></i></span><span class="n">${mg} mg</span><span class="step"><button type="button" aria-label="One less ${n}" data-i="${i}" data-d="-1">−</button><output id="cf${i}">0</output><button type="button" aria-label="One more ${n}" data-i="${i}" data-d="1">+</button></span></div>`).join("");
caffEl.addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  const i = +b.dataset.i; cfCount[i] = clamp(cfCount[i] + +b.dataset.d, 0, 9);
  $("#cf" + i).textContent = cfCount[i];
  const tot = cfCount.reduce((s, c, k) => s + c * CAFF[k][1], 0);
  $("#cfTot").textContent = tot;
  const bar = $("#cfBar"); bar.style.width = Math.min(100, tot / 200 * 100) + "%"; bar.classList.toggle("over", tot > 200);
  $("#cfMsg").textContent = tot > 200 ? `${tot - 200} mg over the limit` : tot === 200 ? "Right at the limit" : `${200 - tot} mg left`;
});
const gtot = GAIN.reduce((s, g) => s + g[1], 0);
$("#stack").innerHTML = GAIN.map(([n, kg, c]) => `<div style="width:${kg / gtot * 100}%;background:${c}" title="${n}: ${kg} kg">${kg >= 1.2 ? n : ""}</div>`).join("");
$("#legend").innerHTML = GAIN.map(([n, kg, c]) => `<div><i style="background:${c}"></i>${n}<span>${kg.toFixed(1)} kg</span></div>`).join("");
$("#myths").innerHTML = MYTHS.map(([m, t]) => `<div class="myth"><s>${m}</s><p>${t}</p></div>`).join("");
$("#wgrid").innerHTML = WARN.map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join("");
const dil = (cm, tone) => `<circle cx="0" cy="0" r="${f(6 + cm * 3.4)}" fill="${tone}" stroke="var(--rose)" stroke-width="1.5"/>`;
$("#stages").innerHTML = STAGES.map((s, i) => {
  let g;
  if (i < 2) { const [a, b] = s.cm; g = `<g transform="translate(40 43)">${dil(a, "color-mix(in srgb,var(--rose) 14%,transparent)")}</g><path d="M86 43h30" stroke="var(--mut)" stroke-width="1.5" marker-end="url(#ar${i})"/><defs><marker id="ar${i}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="var(--mut)"/></marker></defs><g transform="translate(${b === 10 ? 170 : 160} 43)">${dil(b, "color-mix(in srgb,var(--rose) 22%,transparent)")}</g><text x="40" y="${a ? 47 : 26}" text-anchor="middle" font-size="12" fill="var(--ink)" font-weight="600">${a} cm</text><text x="${b === 10 ? 170 : 160}" y="47" text-anchor="middle" font-size="12" fill="var(--ink)" font-weight="600">${b} cm</text>`; }
  else if (i === 2) g = `<g transform="translate(60 43)">${dil(10, "color-mix(in srgb,var(--rose) 22%,transparent)")}<circle r="28" fill="#f3b9a2" stroke="#c58472"/><path d="M-18 -16q18 -12 36 0" stroke="#6b4a3a" stroke-width="2" fill="none"/></g><text x="160" y="40" font-size="12" fill="var(--mut)">fully open:</text><text x="160" y="56" font-size="12" fill="var(--ink)" font-weight="600">10 cm</text>`;
  else g = `<g transform="translate(60 43)"><circle r="34" fill="var(--plac)" opacity=".9"/><path d="M-20 -12l40 24M-24 8l46 -14M-6 -30l10 60" stroke="color-mix(in srgb,var(--plac) 55%,#000)" stroke-width="1.5" opacity=".5"/><path d="M0 0c20 10 40 -10 70 4s30 14 50 6" fill="none" stroke="var(--cord)" stroke-width="6" stroke-linecap="round"/></g><text x="236" y="80" font-size="12" fill="var(--mut)" text-anchor="end">about 600 g</text>`;
  return `<div class="stg"><svg viewBox="0 0 240 86" aria-hidden="true">${g}</svg><span class="num">${s.n}</span><h3>${s.h}</h3><p>${s.p}</p><div class="dur">${s.d}</div></div>`;
}).join("");
$("#relief").innerHTML = RELIEF.map(([b, s, l]) => `<div><b>${b}</b><span>${s}</span><div class="lvl" aria-label="Strength ${l} of 5">${[1, 2, 3, 4, 5].map((k) => `<i class="${k <= l ? "on" : ""}"></i>`).join("")}</div></div>`).join("");
$("#afterlist").innerHTML = AFTER.map(([t, items]) => `<div><h3>${t}</h3><ul>${items.map((x) => `<li>${x}</li>`).join("")}</ul></div>`).join("");

// hormones: last period to about four months after birth
{
  const x = (d) => 40 + d / 400 * 940, y = (v) => 270 - v * 230;
  let s = `<rect x="${x(0)}" y="26" width="${x(280) - x(0)}" height="244" fill="var(--soft)" rx="8"/>`;
  [[0, "Last period"], [91, "12 weeks"], [189, "27 weeks"], [280, "Birth"], [322, "6 weeks old"], [371, "3 months old"]].forEach(([d, l]) => {
    s += `<line x1="${f(x(d))}" x2="${f(x(d))}" y1="26" y2="276" stroke="${d === 280 ? "var(--rose)" : "var(--rule)"}" stroke-width="${d === 280 ? 2 : 1}"/><text x="${f(x(d))}" y="294" text-anchor="${d ? "middle" : "start"}"${d === 280 ? ` style="fill:var(--rose);font-weight:600"` : ""}>${l}</text>`;
  });
  HORMONES.forEach((hmn, i) => {
    let d = "";
    for (let k = 0; k <= 400; k += 2) d += (k ? "L" : "M") + f(x(k)) + " " + f(y(K(hmn.v, k)));
    s += `<path d="${d}" fill="none" stroke="${hmn.c}" stroke-width="2.5" stroke-linejoin="round"/><circle cx="${40 + i * 150}" cy="12" r="5" fill="${hmn.c}"/><text x="${50 + i * 150}" y="16" style="fill:var(--ink);font-weight:500">${hmn.n}</text>`;
  });
  $("#hchart").innerHTML = s;
  $("#hgrid").innerHTML = HORMONES.map((x) => `<div style="--c:${x.c}"><b>${x.n}</b><span>${x.p}</span></div>`).join("");
}
$("#measRef").innerHTML = `<thead><tr><th>What</th><th>Unit</th><th>Roughly</th></tr></thead><tbody>${MEASURES.map((m) => `<tr><td>${m.n}</td><td>${m.u}</td><td>${m.ref}</td></tr>`).join("")}</tbody>`;

// ------------------------------------------------------------------ putting it together
export function refresh() {
  const keep = view === "timeline" && curRow ? curRow.id : null;
  S.rows = buildRows(birthOff());
  shown = ""; curRow = null;
  renderYou(); renderRibbon(); renderRows(); renderLists();
  S.J?.renderViews();
  $("#todayBtn").hidden = !nowRow();
  setTops();
  if (keep) jump(document.getElementById(keep));
  onScroll();
}

S.track = store.get("lfd-baby-track", "both");
document.body.dataset.track = S.track;
$$("#trackSeg button").forEach((x) => x.setAttribute("aria-pressed", x.dataset.t === S.track));
loadLocalDate();
refresh();
// Open at today (or at the row or view the link names), once fonts and layout have settled.
const land = () => { if (location.hash.length > 1) route(); else goToday(false); };
if (document.readyState === "complete") land(); else addEventListener("load", land);
initJournal({ S, h, refresh, goRow, goToday, loadLocalDate }).then((changed) => { if (changed) { refresh(); land(); } });
