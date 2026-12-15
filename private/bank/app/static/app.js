// Bank: your KBC accounts as income and spending. Plain JS, no build step; charts are drawn as SVG.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const SVG = "http://www.w3.org/2000/svg";

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) if (kid != null && kid !== false) el.append(kid instanceof Node ? kid : String(kid));
  return el;
}
function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) el.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid != null) el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return el;
}

const EUR = new Intl.NumberFormat("nl-BE", { style: "currency", currency: "EUR" });
const EUR0 = new Intl.NumberFormat("nl-BE", { style: "currency", currency: "EUR", maximumFractionDigits: 0 });
const money = (x) => EUR.format(x || 0);
const money0 = (x) => EUR0.format(Math.round(x || 0));
const short = (x) => {
  const a = Math.abs(x);
  if (a >= 1e6) return `€ ${(x / 1e6).toFixed(1).replace(".", ",")}M`;
  if (a >= 1e3) return `€ ${(x / 1e3).toFixed(a >= 1e4 ? 0 : 1).replace(".", ",")}k`;
  return `€ ${Math.round(x)}`;
};
const pct = (x) => `${Math.round(x * 100)}%`;
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const monthLabel = (m, year = true) => `${MONTHS[+m.slice(5, 7) - 1]}${year ? " " + m.slice(0, 4) : ""}`;
const dayLabel = (d) => new Date(d + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
const iso = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const ibanFmt = (i) => (i || "").replace(/(.{4})/g, "$1 ").trim();
const ago = (t) => {
  if (!t) return "never";
  const m = Math.round((Date.now() - new Date(t).getTime()) / 60000);
  if (m < 1) return "just now";
  if (m < 60) return `${m} min ago`;
  const hrs = Math.round(m / 60);
  return hrs < 24 ? `${hrs} h ago` : new Date(t).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
};

async function api(path, opts = {}) {
  const r = await fetch(path.replace(/^\//, ""), { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  return r.json();
}
const put = (path, body) => api(path, { method: "PUT", body: JSON.stringify(body) });
const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body || {}) });

const MODES = ["all", "daily", "plan"];
const state = { mode: MODES.includes(localStorage.getItem("bank-mode")) ? localStorage.getItem("bank-mode") : "all",
  planYear: new Date().getFullYear(), plan: [], period: "12m", account: "all", status: null, overview: null, txs: [], txKind: "", txCat: "", txQ: "", txShown: 200, whoOpen: null };

// ---- period ---------------------------------------------------------------------------
function range(p) {
  const t = new Date();
  const y = t.getFullYear(), m = t.getMonth();
  const end = iso(t);
  if (p === "month") return [iso(new Date(y, m, 1)), end];
  if (p === "3m") return [iso(new Date(y, m - 2, 1)), end];
  if (p === "year") return [`${y}-01-01`, end];
  if (p === "lastyear") return [`${y - 1}-01-01`, `${y - 1}-12-31`];
  if (p === "all") return [state.overview?.first_day ? state.overview.first_day.slice(0, 7) + "-01" : `${y - 5}-01-01`, end];
  return [iso(new Date(y, m - 11, 1)), end];
}

// ---- tooltip ----------------------------------------------------------------------------
const tip = $("#tip");
function showTip(ev, html) {
  tip.innerHTML = html;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - 14;
  if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - 14;
  tip.style.left = `${Math.max(8, x)}px`;
  tip.style.top = `${Math.max(8, y)}px`;
}
const hideTip = () => { tip.hidden = true; };
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---- scales -------------------------------------------------------------------------------
function niceTicks(lo, hi, n = 4) {
  if (hi === lo) hi = lo + 1;
  const step0 = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((st) => st >= step0) || 10 * mag;
  const start = Math.floor(lo / step) * step;
  const ticks = [];
  for (let v = start; v <= hi + step * 0.001; v += step) ticks.push(+v.toFixed(6));
  if (ticks[ticks.length - 1] < hi) ticks.push(ticks[ticks.length - 1] + step);
  return ticks;
}

// ---- monthly bars --------------------------------------------------------------------------
function monthsChart(el, months) {
  el.replaceChildren();
  if (!months.length || months.every((m) => !m.income && !m.spending)) {
    el.append(h("div", { class: "empty" }, "No income or spending in this period."));
    return;
  }
  const W = Math.max(320, el.clientWidth || 800), H = 260, L = 56, R = 8, T = 10, B = 28;
  const max = Math.max(...months.map((m) => Math.max(m.income, m.spending)));
  const ticks = niceTicks(0, max);
  const top = ticks[ticks.length - 1];
  const y = (v) => T + (H - T - B) * (1 - v / top);
  const band = (W - L - R) / months.length;
  const gap = 2;
  const bw = Math.max(2, Math.min(26, (band - 10) / 2 - gap / 2));
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Income and spending per month" });
  svg.append(s("g", { class: "grid" }, ticks.map((t) => s("line", { x1: L, x2: W - R, y1: y(t), y2: y(t) }))));
  svg.append(s("g", {}, ticks.map((t) => s("text", { x: L - 8, y: y(t) + 4, "text-anchor": "end" }, short(t)))));
  const every = Math.ceil(months.length / Math.max(1, Math.floor((W - L) / 56)));
  const multiYear = months[0].month.slice(0, 4) !== months[months.length - 1].month.slice(0, 4);
  months.forEach((m, i) => {
    const cx = L + band * i + band / 2;
    const bar = (v, x, cls) => {
      if (v <= 0) return null;
      const yy = y(v), hh = Math.max(1, y(0) - yy), r = Math.min(4, bw / 2, hh);
      // rounded at the data end, square on the baseline
      return s("path", { class: cls, d: `M${x},${y(0)}V${yy + r}q0,-${r} ${r},-${r}h${bw - 2 * r}q${r},0 ${r},${r}V${y(0)}Z` });
    };
    svg.append(bar(m.income, cx - bw - gap / 2, "bar-in") || s("g"));
    svg.append(bar(m.spending, cx + gap / 2, "bar-out") || s("g"));
    if (i % every === 0) {
      const lab = m.month.endsWith("-01") || i === 0 ? monthLabel(m.month, multiYear || months.length <= 12 && i === 0) : monthLabel(m.month, false);
      svg.append(s("text", { x: cx, y: H - 8, "text-anchor": "middle" }, lab));
    }
    const hit = s("rect", { class: "hit", x: L + band * i, y: T, width: band, height: H - T - B, rx: 6 });
    hit.addEventListener("mousemove", (ev) => showTip(ev,
      `<b>${monthLabel(m.month)}</b>` +
      `<div class="r"><span><i style="background:var(--in)"></i>Income</span><span>${money(m.income)}</span></div>` +
      `<div class="r"><span><i style="background:var(--out)"></i>Spending</span><span>${money(m.spending)}</span></div>` +
      `<div class="r"><span>Net</span><span>${money(m.net)}</span></div>`));
    hit.addEventListener("mouseleave", hideTip);
    svg.append(hit);
  });
  svg.append(s("line", { class: "base", x1: L, x2: W - R, y1: y(0), y2: y(0) }));
  el.append(svg);
}

// ---- balance line ---------------------------------------------------------------------------
function balanceChart(el, points) {
  el.replaceChildren();
  if (points.length < 2) {
    el.append(h("div", { class: "empty" }, "Not enough history yet for a balance over time."));
    return;
  }
  const W = Math.max(320, el.clientWidth || 800), H = 220, L = 56, R = 12, T = 10, B = 28;
  const vals = points.map((p) => p.balance);
  let lo = Math.min(0, ...vals), hi = Math.max(...vals);
  const ticks = niceTicks(lo, hi);
  lo = Math.min(lo, ticks[0]); hi = ticks[ticks.length - 1];
  const x = (i) => L + (W - L - R) * (i / (points.length - 1));
  const y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo || 1));
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Balance over time" });
  svg.append(s("g", { class: "grid" }, ticks.map((t) => s("line", { x1: L, x2: W - R, y1: y(t), y2: y(t) }))));
  svg.append(s("g", {}, ticks.map((t) => s("text", { x: L - 8, y: y(t) + 4, "text-anchor": "end" }, short(t)))));
  const d = points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.balance).toFixed(1)}`).join("");
  svg.append(s("path", { class: "area", d: `${d}L${x(points.length - 1)},${y(Math.max(lo, 0))}L${x(0)},${y(Math.max(lo, 0))}Z` }));
  svg.append(s("path", { class: "line", d }));
  if (lo < 0) svg.append(s("line", { class: "base", x1: L, x2: W - R, y1: y(0), y2: y(0) }));
  // month marks along the bottom
  const firsts = points.map((p, i) => [p, i]).filter(([p], i) => p.day.endsWith("-01") || i === 0);
  const every = Math.ceil(firsts.length / Math.max(1, Math.floor((W - L) / 64)));
  firsts.forEach(([p, i], k) => {
    if (k % every) return;
    svg.append(s("text", { x: x(i), y: H - 8, "text-anchor": k === 0 ? "start" : "middle" },
      monthLabel(p.day.slice(0, 7), p.day.slice(5, 7) === "01" || k === 0)));
  });
  const cross = s("line", { class: "cross", y1: T, y2: H - B, visibility: "hidden" });
  const dot = s("circle", { class: "dot", r: 4.5, visibility: "hidden" });
  svg.append(cross, dot);
  const hit = s("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" });
  hit.addEventListener("mousemove", (ev) => {
    const box = svg.getBoundingClientRect();
    const px = (ev.clientX - box.left) * (W / box.width);
    const i = Math.max(0, Math.min(points.length - 1, Math.round(((px - L) / (W - L - R)) * (points.length - 1))));
    const p = points[i];
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    dot.setAttribute("cx", x(i)); dot.setAttribute("cy", y(p.balance)); dot.setAttribute("visibility", "visible");
    showTip(ev, `<b>${dayLabel(p.day)}</b><div class="r"><span>Balance</span><span>${money(p.balance)}</span></div>`);
  });
  hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); });
  svg.append(hit);
  el.append(svg);
}

// ---- categories ------------------------------------------------------------------------------
function catList(el, cats, kind) {
  el.replaceChildren();
  if (!cats.length) { el.append(h("div", { class: "empty" }, "Nothing in this period.")); return; }
  const max = cats[0].total;
  for (const c of cats) {
    const planMode = state.mode === "plan";
    const open = !planMode && state.whoOpen === `${kind}:${c.name}`;
    const row = h("button", { class: "cat", "aria-expanded": open ? "true" : "false",
      onclick: () => {
        if (planMode) { focusPlan(kind, c.name); return; }
        state.whoOpen = open ? null : `${kind}:${c.name}`; renderCats();
      } },
      h("span", { class: "label", title: c.name }, c.name),
      h("span", { class: "track" }, h("span", { class: "fill", style: `display:block;width:${(c.total / max) * 100}%;background:var(--${kind})` })),
      h("span", { class: "amt" }, money0(c.total), h("small", {}, pct(c.share))));
    const what = planMode ? "Planned" : `${c.count} transaction${c.count === 1 ? "" : "s"}`;
    row.addEventListener("mousemove", (ev) => showTip(ev, `<b>${esc(c.name)}</b><div class="r"><span>${what}</span><span>${money(c.total)}</span></div>`));
    row.addEventListener("mouseleave", hideTip);
    el.append(row);
    if (open) {
      el.append(h("div", { class: "who" },
        c.who.slice(0, 10).map((w) => h("div", {}, h("span", {}, w.name, h("span", { class: "muted" }, w.count > 1 ? ` · ${w.count}×` : "")), h("span", {}, money(w.total)))),
        c.who.length > 10 ? h("div", { class: "muted" }, h("span", {}, `and ${c.who.length - 10} more`), h("span", {}, "")) : null,
        h("a", { onclick: () => { setTxFilter(kind === "in" ? "in" : "out", c.name); $("#tx-card").scrollIntoView({ behavior: "smooth" }); } }, "Show the transactions →")));
    }
  }
}
function renderCats() {
  const o = state.overview;
  catList($("#out-cats"), o.spending_categories, "out");
  catList($("#in-cats"), o.income_categories, "in");
}

// ---- the table per month and category --------------------------------------------------------
function pivot(el, o) {
  const months = o.months.map((m) => m.month);
  if (!months.length) { el.replaceChildren(); return; }
  const multiYear = months[0].slice(0, 4) !== months[months.length - 1].slice(0, 4);
  const cell = (v, cls = "") => h("td", { class: `num ${cls} ${!v ? "zero" : ""}` }, v ? money0(v) : "–");
  const head = h("tr", {}, h("th", {}, "Category"), months.map((m) => h("th", { class: "num" }, monthLabel(m, multiYear))), h("th", { class: "num" }, "Total"));
  const rows = [];
  const section = (title, cats, total, perMonth) => {
    rows.push(h("tr", { class: "sec" }, h("td", {}, title), months.map((m) => cell(perMonth[m])), cell(total)));
    for (const c of cats) rows.push(h("tr", {}, h("td", {}, c.name), months.map((m) => cell(c.months[m])), cell(c.total)));
  };
  const inM = Object.fromEntries(o.months.map((m) => [m.month, m.income]));
  const outM = Object.fromEntries(o.months.map((m) => [m.month, m.spending]));
  section("Income", o.income_categories, o.income, inM);
  section("Spending", o.spending_categories, o.spending, outM);
  rows.push(h("tr", { class: "tot" }, h("td", {}, "Net"),
    o.months.map((m) => h("td", { class: `num ${m.net < 0 ? "neg" : ""}` }, money0(m.net))),
    h("td", { class: `num ${o.net < 0 ? "neg" : ""}` }, money0(o.net))));
  el.replaceChildren(h("table", { class: "pivot" }, h("thead", {}, head), h("tbody", {}, rows)));
}

// ---- the plan: a year per category, a month apart where needed ------------------------------------
const NUM0 = new Intl.NumberFormat("nl-BE", { maximumFractionDigits: 0 });
const plainNum = (x) => (x == null ? "" : String(Math.round(x)));
function parseAmount(text) {
  let t = String(text).replace(/[€\s]/g, "");
  if (!t) return null;
  if (t.includes(",")) t = t.replace(/\./g, "").replace(",", ".");
  else if (/^\d{1,3}(\.\d{3})+$/.test(t)) t = t.replace(/\./g, "");
  const v = Number(t);
  return Number.isFinite(v) && v >= 0 ? v : NaN;
}
function planGet(kind, cat, month) {
  const r = state.plan.find((p) => p.kind === kind && p.category === cat && p.month === month);
  return r ? r.amount : null;
}
// What a month comes to: the month set apart, else a twelfth of the year.
function planMonth(kind, cat, month) {
  const v = planGet(kind, cat, month);
  return v != null ? v : (planGet(kind, cat, 0) || 0) / 12;
}

async function loadPlan() {
  const r = await api(`/api/plan?year=${state.planYear}`);
  state.plan = r.rows;
  const now = new Date().getFullYear();
  const years = [...new Set([...r.years, now - 1, now, now + 1, state.planYear])].sort();
  $("#plan-year").replaceChildren(...years.map((y) => h("option", { value: y }, y)));
  $("#plan-year").value = state.planYear;
  renderPlan();
}

function renderPlan() {
  const lists = state.status.plan_categories;
  const cells = (first, rest) => [first, ...rest];
  const rows = [h("div", { class: "prow head" }, cells(h("span", {}, "Category"),
    [h("span", { class: "num" }, "Year"), ...MONTHS.map((m) => h("span", { class: "num" }, m))]))];
  const totalRow = (label, key, cls) => h("div", { class: `prow total ${cls}`, "data-total": key },
    h("span", { class: "name" }, label), Array.from({ length: 13 }, (_, i) =>
      h("span", { class: "num", "data-m": i ? MONTHS[i - 1] : "Year" })));
  for (const [kind, title] of [["in", "Income"], ["out", "Spending"]]) {
    rows.push(totalRow(title, kind, "sec"));
    for (const cat of lists[kind]) {
      const input = (month) => h("label", { class: month ? "cell" : "cell year", "data-m": month ? MONTHS[month - 1] : "Year" },
        h("input", {
          class: "amt-in", inputmode: "decimal", "aria-label": `${cat}, ${month ? MONTHS[month - 1] : "the year"}`,
          "data-kind": kind, "data-cat": cat, "data-month": month, value: plainNum(planGet(kind, cat, month)),
          onchange: (e) => savePlan(e.target),
          onkeydown: (e) => { if (e.key === "Enter") e.target.blur(); },
        }));
      rows.push(h("div", { class: "prow", "data-row": `${kind}|${cat}` }, h("span", { class: "name" }, cat),
        input(0), MONTHS.map((_, i) => input(i + 1))));
    }
  }
  rows.push(totalRow("Net", "net", "tot"));
  $("#plan").replaceChildren(h("div", { class: "plan" }, rows));
  for (const row of $$("#plan .prow[data-row]")) planRow(row);
  planTotals();
}

// A row's months: a twelfth of the year shown greyed, a month set apart in full.
function planRow(tr) {
  for (const input of $$("input", tr)) {
    const { kind, cat } = input.dataset;
    const month = +input.dataset.month;
    if (!month) continue;
    const year = planGet(kind, cat, 0);
    input.placeholder = year ? plainNum(year / 12) : "";
    input.classList.toggle("apart", planGet(kind, cat, month) != null);
  }
}

function planTotals() {
  const sums = { in: Array(13).fill(0), out: Array(13).fill(0) };
  for (const tr of $$("#plan .prow[data-row]")) {
    const [kind, ...rest] = tr.dataset.row.split("|");
    const cat = rest.join("|");
    for (let m = 1; m <= 12; m++) {
      const v = planMonth(kind, cat, m);
      sums[kind][m] += v;
      sums[kind][0] += v;
    }
  }
  sums.net = sums.in.map((v, i) => v - sums.out[i]);
  for (const key of ["in", "out", "net"]) {
    const cells = $$(`#plan .prow[data-total="${key}"] .num`);
    cells.forEach((td, i) => {
      td.textContent = sums[key][i] ? NUM0.format(Math.round(sums[key][i])) : "–";
      td.classList.toggle("neg", key === "net" && sums[key][i] < 0);
      td.classList.toggle("zero", !sums[key][i]);
    });
  }
}

async function savePlan(input) {
  const { kind, cat } = input.dataset;
  const month = +input.dataset.month;
  const v = parseAmount(input.value);
  if (Number.isNaN(v)) { input.classList.add("bad"); input.title = "An amount, like 1200 or 1.200,50"; return; }
  input.classList.remove("bad");
  input.removeAttribute("title");
  state.plan = state.plan.filter((p) => !(p.kind === kind && p.category === cat && p.month === month));
  if (v != null) state.plan.push({ year: state.planYear, kind, category: cat, month, amount: v });
  input.value = plainNum(v);
  planRow(input.closest(".prow"));
  planTotals();
  try {
    await put("/api/plan", { year: state.planYear, kind, category: cat, month, amount: v });
    await loadData({ keepPlan: true });
  } catch (e) {
    input.classList.add("bad");
    input.title = e.message;
  }
}

function focusPlan(kind, cat) {
  const input = $$("#plan input").find((i) => i.dataset.kind === kind && i.dataset.cat === cat && i.dataset.month === "0");
  if (!input) return;
  input.scrollIntoView({ behavior: "smooth", block: "center" });
  input.focus({ preventScroll: true });
}

// ---- transactions -------------------------------------------------------------------------------
function setTxFilter(kind, cat) {
  state.txKind = kind; state.txCat = cat; state.txShown = 200;
  $$("#tx-kind button").forEach((b) => b.classList.toggle("on", b.dataset.k === kind));
  $("#tx-cat").value = cat;
  renderTx();
}
function renderTx() {
  const q = state.txQ.toLowerCase();
  const accName = Object.fromEntries((state.status?.accounts || []).map((a) => [a.uid, a.name || a.product || ibanFmt(a.iban)]));
  const rows = state.txs.filter((t) =>
    (!state.txKind || (state.txKind === "in" ? t.amount > 0 : t.amount < 0)) &&
    (!state.txCat || t.category === state.txCat) &&
    (!q || `${t.name} ${t.text} ${t.iban} ${t.category}`.toLowerCase().includes(q)));
  const shown = rows.slice(0, state.txShown);
  const sum = rows.filter((t) => !t.pending).reduce((a, t) => a + t.amount, 0);
  const multi = (state.status?.accounts || []).filter((a) => !a.hidden).length > 1 && state.account === "all";
  $("#tx").replaceChildren(
    h("thead", {}, h("tr", {}, h("th", {}, "Date"), h("th", {}, "With"), h("th", {}, "Category"), multi ? h("th", {}, "Account") : null, h("th", { class: "num" }, "Amount"))),
    h("tbody", {}, shown.map((t) => h("tr", {},
      h("td", {}, dayLabel(t.day)),
      h("td", { class: "who-cell" }, t.name, t.pending ? h("span", { class: "pending" }, "pending") : null,
        t.text && t.text !== t.name ? h("small", { title: t.text }, t.text) : null),
      h("td", {}, h("button", { class: "catbtn", title: "Change the category", onclick: () => openCat(t) }, t.category)),
      multi ? h("td", { class: "muted" }, accName[t.uid] || "") : null,
      h("td", { class: `num ${t.amount > 0 ? "pos" : ""}` }, money(t.amount))))),
    h("tfoot", {}, h("tr", {}, h("td", { colspan: multi ? 4 : 3, class: "muted" }, `${rows.length} transaction${rows.length === 1 ? "" : "s"}`),
      h("td", { class: "num" }, h("b", {}, money(sum))))));
  $("#tx-more").hidden = rows.length <= state.txShown;
}
$("#tx-more").onclick = () => { state.txShown += 300; renderTx(); };
$$("#tx-kind button").forEach((b) => (b.onclick = () => setTxFilter(b.dataset.k, state.txCat)));
$("#tx-cat").onchange = (e) => setTxFilter(state.txKind, e.target.value);
$("#tx-q").oninput = (e) => { state.txQ = e.target.value; state.txShown = 200; renderTx(); };

// ---- category of a counterparty ----------------------------------------------------------------
let catTx = null;
function openCat(t) {
  catTx = t;
  const cats = state.status.categories;
  const used = [...new Set(state.txs.map((x) => x.category))];
  const all = [...new Set([...(t.amount > 0 ? cats.income : cats.spending), ...cats.both, ...used])];
  $("#cat-title").textContent = t.name;
  $("#cat-who").textContent = `Every transaction with ${t.name} goes in this category, past and future.`;
  $("#cat-pick").replaceChildren(...all.map((c) => h("option", { value: c, selected: c === t.category ? "selected" : null }, c)));
  $("#cat-new").value = "";
  $("#cat-dlg").showModal();
}
$("#cat-form").addEventListener("submit", async (ev) => {
  if (ev.submitter?.value !== "save" || !catTx) return;
  const category = $("#cat-new").value.trim() || $("#cat-pick").value;
  await put("/api/rules", { who: catTx.who, category });
  await loadData();
});
$("#cat-reset").onclick = async () => {
  $("#cat-dlg").close();
  await put("/api/rules", { who: catTx.who, category: null });
  await loadData();
};

// ---- accounts, tiles, status ----------------------------------------------------------------------
function renderMode(o) {
  $$("#mode button").forEach((b) => b.classList.toggle("on", b.dataset.m === state.mode));
  const note = $("#mode-note");
  const left = o.left_out || { in: 0, out: 0 };
  if (state.mode === "plan") {
    note.hidden = false;
    note.textContent = o.income || o.spending ? "What you planned, not what happened. Change it in the plan below the categories."
      : "Nothing planned in this period yet: fill in the plan below the categories.";
    return;
  }
  note.hidden = state.mode !== "daily" || (!left.in && !left.out);
  note.textContent = `Left out: ${money0(left.in)} in and ${money0(left.out)} out (${(left.categories || []).join(", ").toLowerCase()}).`;
}

function renderTiles(o) {
  renderMode(o);
  const tile = (label, value, small, cls = "") => h("div", { class: "tile" }, h("span", {}, label), h("strong", { class: cls }, value), h("small", {}, small || ""));
  const months = o.months.length || 1;
  $("#tiles").replaceChildren(
    tile(h("span", {}, h("i", { class: "sw in" }), " Income"), money0(o.income), `${money0(o.income / months)} a month`),
    tile(h("span", {}, h("i", { class: "sw out" }), " Spending"), money0(o.spending), `${money0(o.spending / months)} a month`),
    tile("Net", money0(o.net), o.saving_rate != null ? `${pct(o.saving_rate)} of income kept` : "", o.net < 0 ? "neg" : ""),
    state.mode === "plan"
      ? tile("Net a month", money0(o.net / months), "planned", o.net < 0 ? "neg" : "")
      : tile("Moved between your accounts", money0(o.transfers), "not counted as income or spending"));
}

function renderNotice() {
  const st = state.status;
  const n = $("#notice");
  const expired = st.links.filter((l) => l.status !== "active");
  const soon = st.links.filter((l) => l.status === "active" && l.days_left != null && l.days_left <= 14);
  const reading = st.links.some((l) => l.reading);
  const hashErr = decodeURIComponent((location.hash.match(/error=([^&]*)/) || [])[1] || "");
  n.className = "notice";
  if (hashErr) {
    n.replaceChildren(h("span", {}, `The bank login did not work: ${hashErr}`));
  } else if (reading) {
    n.className = "notice info";
    n.replaceChildren(h("span", {}, "Reading your accounts and their history for the first time… This page fills in by itself."));
  } else if (expired.length) {
    n.replaceChildren(h("span", {}, `Your ${expired.map((l) => l.bank).join(" and ")} login has ended: the numbers stop at the last read.`),
      h("button", { class: "primary", onclick: () => startLink(expired[0].bank) }, "Log in again"));
  } else if (soon.length) {
    n.className = "notice info";
    n.replaceChildren(h("span", {}, `Your ${soon[0].bank} login ends in ${soon[0].days_left} day${soon[0].days_left === 1 ? "" : "s"}.`),
      h("button", { onclick: () => startLink(soon[0].bank) }, "Log in again now"));
  } else if (st.last_error) {
    n.replaceChildren(h("span", {}, `The last read from the bank failed: ${st.last_error}`));
  } else {
    n.hidden = true;
    return;
  }
  n.hidden = false;
}

function renderRead() {
  const st = state.status;
  $("#read").textContent = st.demo ? "Demo data" : `Read ${ago(st.last_read)}`;
  $("#read").title = st.demo ? "" : `Next scheduled read: ${new Date(st.next_read).toLocaleString("en-GB", { weekday: "short", hour: "2-digit", minute: "2-digit" })}`;
}

// ---- settings -----------------------------------------------------------------------------------
function renderSettings() {
  const st = state.status;
  $("#links").replaceChildren(...(st.links.length ? st.links.map((l) => h("div", { class: "linkrow" },
    h("span", {}, h("b", {}, l.bank), " ",
      h("span", { class: `badge ${l.status !== "active" ? "bad" : ""}` }, l.status === "active" ? `valid ${l.days_left} more days` : "ended")),
    h("span", { class: "row", style: "margin:0" },
      h("button", { type: "button", onclick: () => startLink(l.bank) }, "Log in again"),
      h("button", { type: "button", onclick: () => unlink(l) }, "Disconnect")))) : [h("p", { class: "muted small" }, "No bank login yet.")]));
  $("#acc-list").replaceChildren(...st.accounts.map((a) => h("div", { class: "accrow" },
    h("label", {}, h("input", { type: "checkbox", checked: !a.hidden, onchange: async (e) => { await put(`/api/accounts/${a.uid}`, { hidden: !e.target.checked }); await loadAll(); } }),
      h("span", {}, `${a.name || a.product || "Account"}`, h("span", { class: "muted small" }, ` ${ibanFmt(a.iban)}`))),
    h("span", { class: "muted small" }, a.balance == null ? "" : money(a.balance)))));
}
async function unlink(l) {
  if (!confirm(`Disconnect ${l.bank}? Its accounts and the transactions read from them are deleted here.`)) return;
  await api(`/api/links/${encodeURIComponent(l.session)}`, { method: "DELETE" });
  $("#settings").close();
  await loadAll();
}
$("#settings-open").onclick = () => { renderSettings(); $("#settings").showModal(); };
$("#link-more").onclick = () => { $("#settings").close(); showConnect(true); };

// ---- bank login --------------------------------------------------------------------------------
async function showConnect(force = false) {
  $("#connect").hidden = false;
  if (force) $("#connect").scrollIntoView({ behavior: "smooth" });
  const sel = $("#bank");
  if (sel.options.length) return;
  $("#connect-msg").textContent = "";
  try {
    const { banks } = await api("/api/banks");
    sel.replaceChildren(...banks.map((b) => h("option", { value: b.name }, b.name)));
    if (!banks.length) $("#connect-msg").textContent = "Enable Banking lists no KBC bank right now.";
  } catch (e) {
    sel.replaceChildren(h("option", { value: "KBC" }, "KBC"));
    $("#connect-msg").textContent = e.message;
  }
}
async function startLink(bank) {
  try {
    const { url } = await post("/api/link", { bank });
    (window.top || window).location.href = url; // the bank's pages don't open inside a frame
  } catch (e) {
    alert(e.message);
  }
}
$("#link").onclick = () => startLink($("#bank").value || "KBC");

// ---- loading ----------------------------------------------------------------------------------
async function loadData(opts = {}) {
  const [start, end] = range(state.period);
  const qs = `start=${start}&end=${end}&account=${encodeURIComponent(state.account)}`;
  const plan = state.mode === "plan";
  for (const id of ["#balance-card", "#pivot-card", "#tx-card"]) $(id).hidden = plan;
  $("#plan-card").hidden = !plan;
  if (plan && !opts.keepPlan) loadPlan();
  const [o, t] = await Promise.all([api(`/api/overview?${qs}&mode=${state.mode}`),
    plan && opts.keepPlan ? { transactions: state.txs } : api(`/api/transactions?${qs}`)]);
  state.overview = o;
  state.txs = t.transactions;
  renderTiles(o);
  monthsChart($("#months-chart"), o.months);
  balanceChart($("#balance-chart"), o.balances);
  $("#balance-note").textContent = o.balances.length && o.balances[0].day > start ? `known from ${dayLabel(o.balances[0].day)}` : "";
  $("#out-total").textContent = money0(o.spending);
  $("#in-total").textContent = money0(o.income);
  renderCats();
  pivot($("#pivot"), o);
  const cats = [...new Set(state.txs.map((x) => x.category))].sort();
  if (state.txCat && !cats.includes(state.txCat)) state.txCat = "";
  $("#tx-cat").replaceChildren(h("option", { value: "" }, "Every category"), ...cats.map((c) => h("option", { value: c }, c)));
  $("#tx-cat").value = state.txCat;
  renderTx();
}

async function loadStatus() {
  state.status = await api("/api/status");
  renderRead();
  renderNotice();
  return state.status;
}

async function loadAll() {
  const st = await loadStatus();
  if (!st.configured) {
    $("#notice").hidden = false;
    $("#notice").replaceChildren(h("span", {}, "Enable Banking is not set up on the server yet (ENABLEBANKING_APP_ID and ENABLEBANKING_PRIVATE_KEY)."));
    return;
  }
  const has = st.accounts.length > 0;
  $("#content").hidden = !has;
  if (!has) { showConnect(); } else { $("#connect").hidden = true; }
  if (has) await loadData();
  // the first read after a login: look again until it is done
  if (st.links.some((l) => l.reading)) setTimeout(loadAll, 4000);
}

async function refresh(auto = false) {
  const btn = $("#refresh");
  if (btn.disabled) return;
  btn.disabled = true;
  btn.classList.add("spin");
  try {
    const res = await post("/api/refresh");
    if (res.read) await loadAll();
    else if (!auto && res.wait) $("#read").textContent = `Read ${ago(state.status.last_read)} · again in ${Math.ceil(res.wait / 60)} min`;
  } catch (e) {
    if (!auto) alert(e.message);
  } finally {
    btn.disabled = false;
    btn.classList.remove("spin");
  }
}
$("#refresh").onclick = () => refresh(false);

$$("#periods button").forEach((b) => (b.onclick = () => {
  state.period = b.dataset.p;
  $$("#periods button").forEach((x) => x.classList.toggle("on", x === b));
  loadData();
}));
$("#plan-year").onchange = (e) => { state.planYear = +e.target.value; loadPlan(); };
$("#plan-fill").onclick = async (e) => {
  const b = e.currentTarget;
  b.disabled = true;
  try {
    const r = await post("/api/plan/fill", { year: state.planYear });
    b.textContent = r.filled ? `${r.filled} categories filled` : "Nothing left to fill";
    await loadPlan();
    await loadData({ keepPlan: true });
  } catch (err) {
    b.textContent = err.message;
  }
  setTimeout(() => { b.textContent = "Fill from the last 12 months"; b.disabled = false; }, 2500);
};
$$("#mode button").forEach((b) => (b.onclick = () => {
  state.mode = b.dataset.m;
  localStorage.setItem("bank-mode", state.mode);
  loadData();
}));

let resizeT;
addEventListener("resize", () => {
  clearTimeout(resizeT);
  resizeT = setTimeout(() => {
    if (!state.overview) return;
    monthsChart($("#months-chart"), state.overview.months);
    balanceChart($("#balance-chart"), state.overview.balances);
  }, 150);
});

(async () => {
  try {
    await loadAll();
    // Opening the page is a read you asked for: fresh numbers if the last read is a while ago.
    const st = state.status;
    if (st.configured && !st.demo && st.accounts.length && st.refresh_in === 0) refresh(true);
    if (location.hash) history.replaceState(null, "", location.pathname + location.search);
  } catch (e) {
    $("#notice").hidden = false;
    $("#notice").replaceChildren(h("span", {}, e.message));
  }
})();
