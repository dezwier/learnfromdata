const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

// Online the app lives in the site's page (/accounting/: its top bar around this frame). Opened on
// its own (an old link, a bookmark), it goes there, keeping the tab.
if (window.top === window && /\/accounting\/app\/$/.test(location.pathname)) location.replace(`/accounting/${location.hash}`);

// A button with a shorter label for phones ("Upload invoice" -> "Upload").
const SHORT = { "Upload invoice": "Upload", "Link invoice": "Link", "Say what it is": "Explain", "I don't know either": "Don't know",
  "I don't know": "Don't know", "That's the one": "That's it", "Another invoice": "Other", "Ask to book as a debt": "Book as debt",
  "Not this one": "Undo", "Undo answer": "Undo", "Link payment": "Link", "How was it paid?": "Paid how?" };
const act = (label, onclick, cls = "ghost small") => h("button", { class: cls, onclick },
  SHORT[label] ? [h("span", { class: "long" }, label), h("span", { class: "short" }, SHORT[label])] : label);

function storeGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function storeSet(k, v) { try { localStorage.setItem(k, v); } catch {} }

const state = {
  admin: storeGet("admin"),
  tab: location.hash === "#rc" ? "bank"
    : ["pnl", "bank", "invoices", "checks"].includes(location.hash.slice(1)) ? location.hash.slice(1)
    : location.hash === "#vat" ? "pnl"  // VAT used to be its own tab; it is on Results now
    : ["pnl", "bank", "invoices", "checks"].includes(storeGet("tab")) ? storeGet("tab") : "pnl",
  year: new Date().getFullYear(),
  years: [],
  pnl: null, bank: null, invoices: null, vat: null, rc: null, checks: null, rcOpen: false,
  mine: null, mineOn: storeGet("mine") !== "booked", // what you added (/user-layer), and whether the numbers include it
  bankFilter: "", invStatus: "",
};

// ---- formatting ----------------------------------------------------------
const eur = new Intl.NumberFormat("nl-BE", { style: "currency", currency: "EUR" });
const eur0 = new Intl.NumberFormat("nl-BE", { style: "currency", currency: "EUR", maximumFractionDigits: 0 });
const money = (v) => (v == null ? "–" : eur.format(v));
const money0 = (v) => (v == null ? "–" : eur0.format(v));
const fmtDate = (d) => (d ? new Date(`${d}T00:00:00`).toLocaleDateString("nl-BE", { day: "numeric", month: "short", year: "numeric" }) : "");
// In a table of one year (the year picked at the top): the year only when it is another one.
const fmtDay = (d) => (!d ? "" : d.startsWith(`${state.year}-`)
  ? new Date(`${d}T00:00:00`).toLocaleDateString("nl-BE", { day: "numeric", month: "short" }) : fmtDate(d));

function h(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v);
  }
  for (const c of children.flat(Infinity)) if (c !== null && c !== undefined) e.append(c instanceof Node ? c : String(c));
  return e;
}
// A cell cut off with "…" when too long; hover (desktop) or tap (phone) shows all of it.
const clipCell = (text, cls) => h("td", { class: `clip ${cls}`, "data-tip": text || null }, text || "");
const amountCell = (v, extra = "") => h("td", { class: `num ${v < 0 ? "neg" : ""} ${extra}` }, money(v));
// An invoice you said is in another currency, with what you added on: euro at the ECB rate, booked under it.
function fxCell(r) {
  const e = mineOn() && r.wrongCurrency && (state.mine?.currency || []).find((x) => x.doc === (r.file || r.id));
  if (!e) return null;
  const orig = `${e.booked.toLocaleString("nl-BE", { minimumFractionDigits: 2 })} ${e.currency}`;
  return h("td", { class: "num fx", "data-tip": `${orig} at the ECB rate of ${fmtDate(e.date)}; booked as ${money(e.booked)}` },
    money(e.eur), h("small", {}, orig));
}
// An invoice whose own amount differs from what the books have in euro (another currency, mostly):
// the euro amount counts, the document's under it.
function foreignCell(r) {
  const orig = r.foreign.amount.toLocaleString("nl-BE", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  return h("td", { class: "num fx", "data-tip": `${orig} on the invoice itself, in its own currency; ${money(r.amount)} as booked in your books` },
    money(r.amount), h("small", {}, `${orig} on invoice`));
}

// ---- api -----------------------------------------------------------------
// Paths are relative ("api/..."), so the app works at / locally and at /accounting/app/ online.
// A deploy restarts the app: for a few seconds the site answers 502/504 or not at all. Reads
// are retried quietly (with a note after the first miss); changes are never sent twice, unless
// the call says it is safe to repeat (opts.retry: an AI read that changes nothing).
const RETRY_WAITS = [1500, 3000, 5000, 8000];
const RETRY_WITHIN = 20000; // ms
let retrying = 0;
function updatingNote(on) {
  retrying += on ? 1 : -1;
  let n = $("#updating");
  if (!n) { n = h("div", { id: "updating", role: "status" }, "The app is updating, one moment…"); document.body.append(n); }
  n.hidden = retrying <= 0;
}
async function fetchRetrying(url, opts) {
  const read = !opts?.method || opts.method === "GET" || opts.retry;
  let noted = false;
  try {
    for (let i = 0; ; i++) {
      let res = null, err = null;
      const started = Date.now();
      try { res = await fetch(url, opts); } catch (e) { err = e; }
      // Only quick failures: a restart fails within seconds, slow books take minutes (never retried).
      const quick = Date.now() - started < RETRY_WITHIN;
      const retry = read && quick && i < RETRY_WAITS.length && (err || [502, 503, 504].includes(res.status));
      if (!retry) {
        if (err) throw new Error("The app could not be reached: check your connection");
        return res;
      }
      if (!noted) { noted = true; updatingNote(true); }
      await new Promise((ok) => setTimeout(ok, RETRY_WAITS[i]));
    }
  } finally {
    if (noted) updatingNote(false);
  }
}
async function api(path, opts) {
  const res = await fetchRetrying(path.replace(/^\//, ""), { ...opts, redirect: "manual" });
  // Online, an expired session answers with a redirect to the login: reload the page around
  // the app, which nginx then sends through Google sign-in.
  if (res.type === "opaqueredirect") {
    (window.top || window).location.reload();
    throw new Error("Signed out");
  }
  booksNote(res);
  const body = await res.json().catch(() => ({}));
  const why = { 413: "the file is too large", 502: "the app could not be reached", 504: "your books took too long to answer" };
  if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}${why[res.status] ? `: ${why[res.status]}` : ""}`);
  return body;
}
// The books platform refused (Yuki's daily limit, an outage): the server answered with what it
// read last, and says from when. Shown until the page is opened again.
function booksNote(res) {
  const from = Number(res.headers.get("X-Books-From"));
  if (!from) return;
  const why = decodeURIComponent(res.headers.get("X-Books-Why") || "");
  const when = new Date(from * 1000);
  const today = when.toDateString() === new Date().toDateString();
  const at = when.toLocaleTimeString("nl-BE", { hour: "2-digit", minute: "2-digit" });
  const shown = today ? `today at ${at}` : `${fmtDate(when.toISOString().slice(0, 10))}, ${at}`;
  let n = $("#books-note");
  if (!n) {
    n = h("div", { id: "books-note", role: "status" });
    document.body.append(n);
  }
  const name = (me?.platformName || "your books").replace(/^./, (c) => c.toUpperCase());
  n.replaceChildren(
    h("span", {}, `${name} did not answer (${why}), so you see the books as read ${shown}.`),
    h("button", { type: "button", class: "ghost", "aria-label": "Close", onclick: () => n.remove() }, "×"));
}
function showError(err) {
  $("#error").hidden = !err;
  if (err) $("#error").textContent = err.message || String(err);
}
async function guarded(fn) {
  showError(null);
  try { await fn(); } catch (e) { showError(e); }
}

// ---- tooltip -------------------------------------------------------------
const tip = $("#tip");
// A .clip cell only has something to show when its text is cut off.
const tipFor = (target) => {
  const t = target.closest("[data-tip]");
  return t && !(t.classList.contains("clip") && t.scrollWidth <= t.clientWidth) ? t : null;
};
function showTip(t, x, y) {
  tip.textContent = t.dataset.tip;
  tip.hidden = false;
  tip.style.left = `${Math.max(8, Math.min(x + 12, innerWidth - tip.offsetWidth - 8))}px`;
  tip.style.top = `${Math.min(y + 14, innerHeight - tip.offsetHeight - 8)}px`;
}
document.addEventListener("mousemove", (ev) => {
  if (ev.sourceCapabilities?.firesTouchEvents) return; // the mouse event a tap makes
  const t = tipFor(ev.target);
  if (t) showTip(t, ev.clientX, ev.clientY); else tip.hidden = true;
});
// Phones have no hover: a tap on a cut-off value shows it whole, the next tap anywhere hides it.
document.addEventListener("touchstart", (ev) => {
  const t = tipFor(ev.target);
  if (!t) { tip.hidden = true; return; }
  const r = t.getBoundingClientRect();
  showTip(t, r.left, r.bottom - 10);
}, { passive: true });
addEventListener("scroll", () => (tip.hidden = true), { passive: true, capture: true });

// ---- navigation ----------------------------------------------------------
function showTab(tab) {
  state.tab = tab;
  storeSet("tab", tab);
  history.replaceState(null, "", `#${tab}`);
  $$("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $$(".tab").forEach((s) => (s.hidden = s.id !== tab));
  guarded(() => loaders[tab]());
  // Keep the Checks badge current for the selected year, loading in the background.
  if (tab !== "checks" && (!state.checks || state.checks.year !== state.year)) loadChecksBadge();
}
$$("#tabs button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));

function renderYears() {
  const box = $("#years");
  box.replaceChildren(...state.years.map((y) =>
    h("button", { class: y === state.year ? "active" : "", onclick: () => { state.year = y; renderYears(); showTab(state.tab); } }, y)));
}

function chipGroup(sel, key, onChange) {
  $$(`${sel} button`).forEach((b) => (b.onclick = () => {
    state[key] = b.dataset.v;
    $$(`${sel} button`).forEach((x) => x.classList.toggle("active", x === b));
    onChange();
  }));
}

// In the Books dialog: forget what was read and read the books again.
$("#conn-refresh").onclick = () => guarded(async () => {
  $("#conn").close();
  await api("/api/refresh", { method: "POST" });
  state.pnl = state.bank = state.invoices = state.vat = state.rc = state.checks = state.bankAi = state.checkAi = state.mine = null;
  showTab(state.tab);
});

const loading = (sel) => $(sel).replaceChildren(h("div", { class: "empty" }, "Loading…"));

// ---- 1. income & expenses -----------------------------------------------
async function loadPnl() {
  if (!state.pnl) {
    loading("#p-table");
    state.pnl = await api(`/api/${state.admin}/income-expenses`);
  }
  await loadMine();
  renderPnl();
  // VAT is extra on Results: if it cannot be read, the card stays away and the rest shows.
  try {
    await loadVat();
  } catch {
    $("#v-card").hidden = true;
  }
}

function delta(cur, prev) {
  if (prev == null || !prev) return "";
  const pct = ((cur - prev) / Math.abs(prev)) * 100;
  const arrow = pct >= 0 ? "▲" : "▼";
  return `${arrow} ${Math.abs(pct).toFixed(0)}% vs ${state.year - 1}`;
}

// ---- what you added ---------------------------------------------------------
// Links, ways of paying and private payments you made here, that the books don't have yet. On Results
// and Bank a switch shows the numbers as booked or with them (the switch is kept on this device).
async function loadMine() {
  if (!me.signedIn) { state.mine = null; return; }
  if (!state.mine) {
    try { state.mine = await api(`/api/${state.admin}/user-layer`); } catch { state.mine = null; }
  }
}
const mineYear = (list, yr) => (list || []).filter((e) => e.date.startsWith(`${yr}-`));
const mineRcUpTo = (yr) => (state.mine?.rc || []).filter((e) => e.date <= `${yr}-12-31`);
const hasMine = () => !!state.mine && !!(state.mine.expenses.length || state.mine.rc.length || state.mine.lines.length
  || state.mine.dropped?.length || state.mine.currency?.length);
const mineOn = () => state.mineOn && hasMine();
// The switch above Results or Bank, and one line on what it adds for the year picked.
function mineBar(sel, note) {
  const bar = $(sel);
  bar.hidden = !hasMine();
  if (bar.hidden) return;
  $$(`${sel} .mine-switch button`).forEach((b) => {
    b.classList.toggle("active", (b.dataset.v === "mine") === state.mineOn);
    b.onclick = () => {
      state.mineOn = b.dataset.v === "mine";
      storeSet("mine", state.mineOn ? "mine" : "booked");
      RENDER[state.tab]?.();
    };
  });
  bar.querySelector(".mine-note").textContent = state.mineOn ? note : "What you added is left out.";
}
// Results with what you said about invoices: the ones you handled that are not booked yet as one
// expense category, the booked ones you dropped taken out (negative), an invoice a row.
const droppedBooked = () => (state.mine?.dropped || []).filter((d) => d.booked);
function pnlWithMine(p) {
  const years = p.years.map(String);
  const byYear = (v) => Object.fromEntries(years.map((yr) => [yr, v(yr)]));
  const inYears = (list) => list.filter((e) => years.includes(e.date.slice(0, 4)));
  const category = (name, list, sign) => ({
    category: name, mine: true, years: byYear((yr) => sign * mineYear(list, yr).reduce((t, e) => t + e.net, 0)),
    accounts: list.map((e) => ({ code: fmtDay(e.date), name: `${e.name}${e.vat == null ? " (incl. VAT)" : ""}`, mine: e,
      years: byYear((yr) => (e.date.startsWith(`${yr}-`) ? sign * e.net : 0)) })),
  });
  const cats = [];
  const added = inYears(state.mine.expenses), dropped = inYears(droppedBooked());
  const fxd = inYears((state.mine.currency || []).map((e) => ({ ...e, name: `${e.name} (${e.booked.toLocaleString("nl-BE", { minimumFractionDigits: 2 })} ${e.currency})` })));
  if (added.length) cats.push(category("Added by you, not booked yet", added, 1));
  if (dropped.length) cats.push(category("Dropped by you, still in the books", dropped, -1));
  if (fxd.length) cats.push(category("Wrong currency, at the ECB rate", fxd, -1));
  if (!cats.length) return p;
  const add = byYear((yr) => cats.reduce((t, c) => t + c.years[yr], 0));
  const t = p.totals, plus = (a, sign) => byYear((yr) => (a[yr] || 0) + sign * add[yr]);
  return { ...p, expenses: [...p.expenses, ...cats],
    totals: { ...t, expenses: plus(t.expenses, 1), beforeTax: plus(t.beforeTax, -1), result: plus(t.result, -1) } };
}

function renderPnl() {
  const p = mineOn() ? pnlWithMine(state.pnl) : state.pnl;
  const y = String(state.year), prev = String(state.year - 1);
  const mineNow = mineYear(state.mine?.expenses, state.year), dropNow = mineYear(droppedBooked(), state.year);
  const fxNow = mineYear(state.mine?.currency, state.year);
  const noVat = [...mineNow, ...dropNow].filter((e) => e.vat == null).length;
  const total = (list) => list.reduce((t, e) => t + e.net, 0);
  const sum = (list) => money0(total(list));
  const net = total(mineNow) - total(dropNow) - total(fxNow);
  const parts = [mineNow, dropNow, fxNow].filter((l) => l.length).length;
  mineBar("#p-mine", parts
    ? [mineNow.length ? `${plural(mineNow.length, "invoice")} you handled, not booked yet: ${sum(mineNow)} more expenses` : "",
       dropNow.length ? `${plural(dropNow.length, "booked invoice")} you dropped: ${sum(dropNow)} less` : "",
       fxNow.length ? `${plural(fxNow.length, "invoice")} in another currency, at the ECB rate: ${sum(fxNow)} less` : ""]
      .filter(Boolean).join(" · ")
      + (parts > 1 ? `. In all ${money0(Math.abs(net))} ${net >= 0 ? "more" : "less"} expenses` : "")
      + (noVat ? ` (${noVat} without VAT: tap one under Expenses to set it).` : ".")
    : `Nothing you added changes the results of ${state.year}.`);
  const t = p.totals;
  $("#p-income").textContent = money0(t.income[y]);
  $("#p-expenses").textContent = money0(t.expenses[y]);
  $("#p-before").textContent = money0(t.beforeTax[y]);
  $("#p-before").classList.toggle("neg", t.beforeTax[y] < 0);
  $("#p-before").classList.toggle("pos", t.beforeTax[y] > 0);
  $("#p-tax").textContent = money0(t.tax[y]);
  $("#p-result").textContent = money0(t.result[y]);
  $("#p-result").classList.toggle("neg", t.result[y] < 0);
  $("#p-result").classList.toggle("pos", t.result[y] > 0);
  // A running year is not comparable with a full previous year: show the previous total instead.
  const ytd = state.year === new Date().getFullYear();
  const sub = (cur, before) => (ytd ? `year to date · ${state.year - 1}: ${money0(before)}` : delta(cur, before));
  $("#p-income-d").textContent = sub(t.income[y], t.income[prev]);
  $("#p-expenses-d").textContent = sub(t.expenses[y], t.expenses[prev]);
  $("#p-before-d").textContent = sub(t.beforeTax[y], t.beforeTax[prev]);
  $("#p-tax-d").textContent = t.tax[y] && t.beforeTax[y] > 0
    ? `${((t.tax[y] / t.beforeTax[y]) * 100).toFixed(0)}% of profit before tax`
    : t.tax[y] ? "" : "nothing booked yet";
  $("#p-result-d").textContent = sub(t.result[y], t.result[prev]);

  // Year-by-year table
  const years = p.years;
  // An extended first financial year (e.g. Dec 2020 – Dec 2021) is one column, labelled "2020–21".
  const fy = p.firstYear;
  const yearLabel = (yr) => (fy && yr === fy.year ? `${yr - 1}–${String(yr).slice(2)}` : yr);
  const yearTip = (yr) => (fy && yr === fy.year ? `First financial year: ${fmtDate(fy.from)} – ${fmtDate(fy.to)}` : undefined);
  const head = h("tr", {}, h("th", {}, ""), years.map((yr) =>
    h("th", { class: `num ${String(yr) === y ? "sel" : ""}`, "data-tip": yearTip(yr) }, yearLabel(yr))));
  const row = (cls, label, values, attrs = {}) =>
    h("tr", { class: cls, ...attrs }, h("td", { class: "label", "data-tip": label }, label),
      years.map((yr) => {
        const v = values?.[yr];
        return h("td", { class: `num ${String(yr) === y ? "sel" : ""} ${v < 0 ? "neg" : ""}` }, v ? money0(v) : (values ? "–" : ""));
      }));
  const body = h("tbody");
  // A category row that expands into its accounts; a single-account category is a plain row.
  const addGroup = (c) => {
    if (c.accounts.length === 1 && c.category === "Revenue") { body.append(row("", c.category, c.years)); return; }
    const subs = c.accounts.map((a) => row(a.mine ? "sub mine" : "sub", `${a.code} ${a.name}`, a.years, { hidden: true,
      ...(a.mine ? { onclick: () => openDocs([{ file: a.mine.doc, kind: "purchase", contact: a.mine.name, date: a.mine.date, amount: a.mine.amount }]) } : {}) }));
    const group = row(c.mine ? "group mine" : "group", c.category, c.years, {
      onclick: () => { group.classList.toggle("open"); subs.forEach((s) => (s.hidden = !s.hidden)); },
    });
    body.append(group, ...subs);
  };
  body.append(row("section", "Income"));
  p.incomeGroups.forEach(addGroup);
  body.append(row("total", "Total income", t.income));
  body.append(row("section", "Expenses"));
  p.expenses.forEach(addGroup);
  body.append(row("total", "Total expenses", t.expenses));
  body.append(row("result", "Profit before tax", t.beforeTax));
  if (p.tax.accounts.length) addGroup(p.tax);
  else body.append(row("", "Corporate tax", t.tax));
  body.append(row("result", "Result after tax", t.result));
  const ap = p.appropriation;
  if (ap) {
    body.append(row("section", "What happened to the profit (not part of the result)"));
    body.append(row("appr", "Profit brought forward from earlier years", ap.broughtForward));
    body.append(row("appr", "+ Result of the year, after tax", t.result));
    ap.distributions.forEach((d) => {
      const out = Object.fromEntries(Object.entries(d.years).map(([yr, v]) => [yr, -v]));
      body.append(row("appr", `− ${d.name}`, out));
    });
    body.append(row("total", "= Profit carried forward", ap.carriedForward));
  }
  $("#p-table").replaceChildren(h("table", { class: "pnl" }, h("thead", {}, head), body));
}

// ---- 2. bank -------------------------------------------------------------
const BANK_STATUS = {
  unmatched: ["Unmatched", "bad"],
  invoice: ["Matched to invoice", "good"],
  booked: ["Booked directly", ""],
  unknown: ["Unknown", "warn"],
};

async function loadBank() {
  if (!state.bank || state.bank.year !== state.year) {
    loading("#b-table");
    state.bank = { year: state.year, ...(await api(`/api/${state.admin}/bank?year=${state.year}`)) };
  }
  await loadMine();
  renderBank();
  if (state.rcOpen) await loadRc();
}

// Rekening courant breakdown (opens from the tile)
$("#b-rc-tile").onclick = () => guarded(async () => {
  state.rcOpen = !state.rcOpen;
  $("#b-rc-tile").setAttribute("aria-expanded", state.rcOpen);
  $("#b-rc-tile .more").textContent = state.rcOpen ? "hide ▴" : "details ▾";
  $("#rc-card").hidden = !state.rcOpen;
  if (state.rcOpen) await loadRc();
});

async function loadRc() {
  if (!state.rc || state.rc.year !== state.year) {
    loading("#rc-table");
    state.rc = { year: state.year, ...(await api(`/api/${state.admin}/rekening-courant?year=${state.year}`)) };
  }
  const r0 = state.rc;
  // With what you added: your private payments of this year as rows, the balances moved by them.
  const before = mineOn() ? mineRcUpTo(state.year - 1).reduce((t, e) => t + e.amount, 0) : 0;
  const now = mineOn() ? mineYear(state.mine.rc, state.year) : [];
  const r = !before && !now.length ? r0 : {
    ...r0, opening: r0.opening + before, closing: r0.closing + before + now.reduce((t, e) => t + e.amount, 0),
    lines: [...r0.lines, ...now.map((e) => ({ date: e.date, amount: e.amount, description: e.text, mine: true }))]
      .sort((a, b) => a.date.localeCompare(b.date)),
  };
  $("#rc-title").textContent = `${state.year} · ${r.accounts.map((a) => a.name).join(", ")}`;
  const owed = (v) => h("td", { class: `num ${v < 0 ? "neg" : ""}` }, money(v));
  const signed = (v) => h("td", { class: "num" }, `${v > 0 ? "+" : v < 0 ? "−" : ""}${money(Math.abs(v))}`);
  const balanceLabel = (v) => (v > 0 ? "company owes you" : v < 0 ? "you owe the company" : "settled");
  const head = h("tr", {}, h("th", {}, "Date"), h("th", {}, "Booking"), h("th", { class: "num" }, "Amount"));
  const body = h("tbody", {},
    h("tr", { class: "total" }, h("td", {}, fmtDate(`${state.year - 1}-12-31`)), h("td", {}, `Opening balance · ${balanceLabel(r.opening)}`), owed(r.opening)),
    r.lines.map((l) => h("tr", {},
      h("td", {}, fmtDate(l.date)),
      h("td", { class: "desc", "data-tip": l.description }, l.description || (l.direction === "to_company" ? "You → company" : "Company → you"),
        l.mine ? h("span", { class: "mine-tag", title: "You said so; not booked yet" }, "you") : null),
      signed(l.amount))),
    r.lines.length ? null : h("tr", {}, h("td", {}, ""), h("td", { class: "muted" }, "No bookings this year"), h("td", {}, "")),
    h("tr", { class: "result" }, h("td", {}, fmtDate(r.asOf)), h("td", {}, `Balance · ${balanceLabel(r.closing)}`), owed(r.closing)));
  $("#rc-table").replaceChildren(h("table", {}, h("thead", {}, head), body));

  const box = $("#rc-suggest");
  if (!r.suggestions.length) { box.replaceChildren(); return; }
  const extra = r.suggestions.reduce((t, s) => t + s.amount, 0);
  box.replaceChildren(h("div", { class: "notice" },
    h("strong", {}, `${r.suggestions.length} unmatched bank line${r.suggestions.length > 1 ? "s" : ""} from you, not yet on the rekening courant`),
    ` · if booked here the balance would be ${money(r.closing + extra)}`,
    h("ul", {}, r.suggestions.map((s) => h("li", {}, `${fmtDate(s.date)} · ${money(s.amount)} · ${s.description}`)))));
}

function renderBank() {
  const b = state.bank;
  const bal = b.bank.reduce((t, x) => t + x.amount, 0);
  $("#b-balance").textContent = money(bal);
  $("#b-balance-d").textContent = `on ${fmtDate(b.asOf)}`;
  // What you added: private payments on your current account, bank lines you handled out of "unmatched".
  const on = mineOn();
  const rcMine = on ? mineRcUpTo(state.year).reduce((t, e) => t + e.amount, 0) : 0;
  const rc = b.rekeningCourant.reduce((t, x) => t + x.amount, 0) - rcMine; // books: negative = the company owes you
  $("#b-rc").textContent = money(Math.abs(rc));
  // Credit (negative) balance on the RC account: the company owes the director.
  $("#b-rc-d").textContent = !b.rekeningCourant.length ? "no RC account found"
    : rc < 0 ? "the company owes you" : rc > 0 ? "you owe the company" : "settled";
  const handled = b.lines.filter((l) => l.matched && l.status === "unmatched");
  const left = on ? b.unmatched.count - handled.length : b.unmatched.count;
  const leftTotal = on ? b.unmatched.total - handled.reduce((t, l) => t + l.amount, 0) : b.unmatched.total;
  $("#b-unmatched").textContent = left;
  $("#b-unmatched").classList.toggle("neg", left > 0);
  $("#b-unmatched-d").textContent = left
    ? `${money(leftTotal)} still to book${handled.length ? ` · ${handled.length} handled by you${on ? ", left out" : ""}` : ""}`
    : handled.length ? `${handled.length} handled by you, not booked yet` : "everything is booked";
  const rcNow = mineYear(state.mine?.rc, state.year);
  const rcPaid = rcNow.filter((e) => e.line.startsWith("paid:")), rcOut = rcNow.filter((e) => e.line.startsWith("bank:"));
  mineBar("#b-mine", handled.length || rcNow.length
    ? [handled.length ? `${plural(handled.length, "unmatched line")} you handled left out of Unmatched` : "",
       rcPaid.length ? `${plural(rcPaid.length, "invoice")} you paid privately` : "",
       rcOut.length ? `${plural(rcOut.length, "private payment")} from the company` : ""].filter(Boolean).join(" · ")
      + (rcNow.length ? " on your current account." : ".")
    : `Nothing you added changes the bank of ${state.year}.`);

  $("#b-ai").hidden = !me.ai || !b.unmatched.count;
  const ai = state.bankAi && state.bankAi.year === state.year ? state.bankAi : null;
  $("#b-ai-note").hidden = !ai;
  if (ai) {
    $("#b-ai-note").textContent = `AI suggestions for ${ai.considered === ai.unmatched ? "the" : `the ${ai.considered} most recent of ${ai.unmatched}`} unmatched lines: check them before you ask your accountant to book them.`;
  }

  const counts = { "": b.lines.length, ...b.counts };
  $$("#b-filter button").forEach((btn) => (btn.querySelector("b").textContent = counts[btn.dataset.v] ?? 0));

  const q = $("#b-search").value.toLowerCase();
  const rows = b.lines.filter((l) => (!state.bankFilter || l.status === state.bankFilter)
    && (!q || `${l.description} ${l.contact} ${l.bookedTo.map((x) => x.name).join(" ")}`.toLowerCase().includes(q)));
  if (!rows.length) { $("#b-table").replaceChildren(h("div", { class: "empty" }, "Nothing here.")); return; }
  const head = h("tr", {}, ["Date", "Status", "Counterparty", "Booked to", "Description"].map((c) => h("th", {}, c)), h("th", { class: "num" }, "Amount"), h("th", {}, ""));
  const body = h("tbody", {}, rows.map((l) => {
    const [label, cls] = l.matched?.how === "nobusiness" ? ["Not for the company", "good"]
      : l.matched ? ["Matched by you", "good"] : BANK_STATUS[l.status];
    const desc = l.description.replace(/\s+/g, " ");
    const pay = { line: `bank:${l.id}`, date: l.date, amount: l.amount, text: l.summary };
    const linkable = !l.matched && l.status !== "booked" && l.status !== "invoice" && l.amount < 0 && me.signedIn;
    const row = h("tr", {},
      h("td", { class: "day" }, fmtDay(l.date)),
      h("td", {}, l.matched && me.signedIn ? undoPill(label, cls, pay.line)
        : linkable ? tapPill(label, cls, "Which invoice is it?", () => openLink(pay))
        : h("span", { class: `pill ${cls}` }, label)),
      clipCell(l.contact, "contact"),
      clipCell(l.bookedTo.map((x) => x.name || x.code).join(", "), "contact"),
      h("td", { class: "desc clip", "data-tip": desc }, l.summary),
      amountCell(l.amount),
      l.matched?.how === "nobusiness" ? h("td", {}, "") : l.matched ? matchedCell(l) : docCell(l.invoice ? [l.invoice] : null));
    const s = ai && l.status === "unmatched" ? ai.byId[l.id] : null;
    return s ? [row, aiSuggestionRow(s)] : row;
  }));
  $("#b-table").replaceChildren(h("table", { class: "fit" }, h("thead", {}, head), body));
}
chipGroup("#b-filter", "bankFilter", renderBank);
// A status you can tap: what to do about it, or (a link you made) undo it after asking.
const tapPill = (label, cls, title, onclick) =>
  h("button", { type: "button", class: `pill tap ${cls}`, title, onclick }, label);
const undoPill = (label, cls, line) => tapPill(label, cls, "Tap to undo", () => {
  if (line && confirm(`Undo "${label}"? It goes back to how your books show it. Nothing changes in your books.`)) undoMatch(line);
});
// A bank line the director uploaded the invoice for: the invoice, waiting for the accountant.
function matchedCell(l) {
  const m = l.matched;
  const doc = m.doc ? [{ file: m.doc, kind: "purchase", contact: m.fileName, date: m.date, amount: m.amount,
    reference: `uploaded by you for the payment of ${fmtDate(l.date)} ${money(Math.abs(l.amount))} ${l.summary}` }] : null;
  const cell = doc ? docCell(doc) : h("td", { class: "muted", "data-tip": m.fileName }, m.fileName);
  cell.title = `${m.fileName}, uploaded ${fmtDate(m.date)}: your accountant still has to book it`;
  return cell;
}

const CONFIDENCE = { high: ["likely", "good"], medium: ["maybe", "warn"], low: ["unsure", ""] };
function aiSuggestionRow(s) {
  const [word, cls] = CONFIDENCE[s.confidence] || CONFIDENCE.low;
  let what = "AI: no good match";
  if (s.type === "invoice") {
    const i = s.invoice;
    what = `AI: ${i.kind === "sales" ? "payment of sales invoice" : "payment of purchase invoice"} ${i.reference || ""} · ${i.contact} · ${money(i.amount)} (${fmtDate(i.date)})`;
  } else if (s.type === "account") {
    what = `AI: book on ${s.account.code} ${s.account.name}`;
  }
  return h("tr", { class: "ai-suggest" }, h("td", {}, ""),
    h("td", { colspan: 6 }, h("span", { class: `pill ${cls}` }, word), what, s.why ? h("span", { class: "muted" }, ` — ${s.why}`) : null));
}

$("#b-ai").onclick = () => guarded(async () => {
  const btn = $("#b-ai");
  btn.disabled = true;
  btn.textContent = "Thinking…";
  try {
    const res = await api(`/api/${state.admin}/ai/bank?year=${state.year}`, { method: "POST" });
    state.bankAi = { year: state.year, considered: res.considered, unmatched: res.unmatched,
      byId: Object.fromEntries(res.suggestions.map((x) => [x.id, x])) };
    if (!state.bankFilter) {
      state.bankFilter = "unmatched";
      $$("#b-filter button").forEach((x) => x.classList.toggle("active", x.dataset.v === "unmatched"));
    }
    renderBank();
  } finally {
    btn.disabled = false;
    btn.textContent = "Suggest with AI";
  }
});
$("#b-search").oninput = renderBank;

// ---- 3. invoices ---------------------------------------------------------
const INV_STATUS = {
  paid: ["Paid", "good"],
  open: ["Unpaid", "warn"],
  partial: ["Partly paid", "warn"],
  overdue: ["Overdue", "bad"],
  pending: ["Not booked yet", ""],
};

async function loadInvoices() {
  if (!state.invoices || state.invoices.year !== state.year) {
    loading("#i-table-sales"); loading("#i-table-purchase");
    state.invoices = { year: state.year, ...(await api(`/api/${state.admin}/invoices?year=${state.year}`)) };
  }
  await loadMine();
  renderInvoices();
}

function renderInvoices() {
  const d = state.invoices;
  const s = d.sales;
  // With what you added: supplier invoices you linked to a payment or said how they were paid are no
  // longer unpaid (or waiting), and the ones you dropped are not counted at all.
  const said = d.invoices.filter((r) => r.kind === "purchase" && r.matched);
  const unpaid = said.filter((r) => ["open", "partial", "overdue"].includes(r.status));
  const waiting = said.filter((r) => r.status === "pending");
  const dropped = said.filter((r) => r.matched.how === "drop");
  // Invoices you said are in another currency: at the ECB rate of their date (not dropped ones).
  const fxs = mineOn() ? (state.mine.currency || []).filter((e) => d.invoices.some((r) => (r.file || r.id) === e.doc
    && r.kind === "purchase" && r.matched?.how !== "drop")) : [];
  const fxUnpaid = fxs.filter((e) => ["open", "partial", "overdue"].includes(e.status)
    && !unpaid.some((r) => (r.file || r.id) === e.doc));
  const on = mineOn() && (said.length || fxs.length);
  const sum = (list, k) => list.reduce((t, r) => t + r[k], 0);
  const p = !on ? d.purchase : {
    ...d.purchase,
    count: d.purchase.count - dropped.length, total: d.purchase.total - sum(dropped, "amount") - sum(fxs, "diff"),
    unpaidCount: d.purchase.unpaidCount - unpaid.length,
    unpaidTotal: d.purchase.unpaidTotal - sum(unpaid, "open") - sum(fxUnpaid, "openDiff"),
    pendingCount: d.purchase.pendingCount - waiting.length, pendingTotal: d.purchase.pendingTotal - sum(waiting, "amount"),
  };
  const paid = said.length - dropped.length;
  $("#i-status-mine").hidden = !on;
  if (!on && state.invStatus === "mine") $$("#i-status button")[0].click();
  mineBar("#i-mine", said.length || fxs.length
    ? [paid ? `${plural(paid, "supplier invoice")} paid or linked by you, no longer unpaid` : "",
       dropped.length ? `${plural(dropped.length, "invoice")} you dropped, not counted` : "",
       fxs.length ? `${plural(fxs.length, "invoice")} in another currency, at the ECB rate` : ""].filter(Boolean).join(" · ") + "."
    : `Nothing you added changes the invoices of ${state.year}.`);
  $("#i-sales").textContent = money0(s.total);
  $("#i-sales-d").textContent = `${s.count} invoices`;
  const openNote = (x) => `${x.unpaidCount} invoices`
    + (x.pendingCount ? ` · ${x.pendingCount} not booked yet (${money0(x.pendingTotal)})` : "");
  $("#i-sales-open").textContent = money0(s.unpaidTotal);
  $("#i-sales-open-d").textContent = openNote(s);
  $("#i-purchase").textContent = money0(p.total);
  $("#i-purchase-d").textContent = `${p.count} invoices`;
  $("#i-purchase-open").textContent = money0(p.unpaidTotal);
  $("#i-purchase-open-d").textContent = openNote(p);
  const q = $("#i-search").value.toLowerCase();
  const match = (r) => {
    const st = state.invStatus;
    // With what you added, an invoice you said something about is under "By you", not under its status in the books.
    const status = on && r.kind === "purchase" && r.matched ? "mine" : r.status;
    if (st === "unpaid" && !["open", "partial", "overdue"].includes(status)) return false;
    if (st && st !== "unpaid" && status !== st) return false;
    return !q || `${r.contact} ${r.description} ${r.reference}`.toLowerCase().includes(q);
  };
  for (const kind of ["sales", "purchase"]) {
    const all = d.invoices.filter((r) => r.kind === kind);
    const rows = all.filter(match);
    $(`#i-${kind}-n`).textContent = rows.length === all.length ? `${all.length}` : `${rows.length} of ${all.length}`;
    $(`#i-table-${kind}`).replaceChildren(invoiceTable(rows, kind));
  }
}

// The invoice's own file (PDF, photo or e-invoice), in a new tab. The path is relative, as in api().
// "View" opens the invoice in a drawer (a ctrl/cmd-click still opens the file in a new tab).
// With several (`all`), the drawer shows them side by side, e.g. the copies of a duplicate.
const docUrl = (file) => `api/${encodeURIComponent(state.admin)}/documents/${encodeURIComponent(file)}`;
const docLink = (r, all = [r], compare = false) => h("a", {
  class: "doc-link", href: docUrl(r.file), target: "_blank", rel: "noopener",
  title: compare ? "Show them side by side" : all.length > 1 ? "Show the invoices" : "Show the invoice",
  "aria-label": compare ? "Compare the invoices" : all.length > 1 ? "View the invoices" : "View the invoice",
  onclick: (ev) => {
    if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.button) return;
    ev.preventDefault();
    openDocs(all, compare);
  },
}, docIcon(), h("span", {}, compare ? "Compare" : "View"));
const docCell = (docs, compare = false) => h("td", { class: "doc-cell" },
  docs && docs.length ? docLink(docs[0], docs, compare) : "");
const openDoc = (r) => openDocs([r]);

// A small page icon for the View button.
function docIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  for (const [k, v] of Object.entries({ viewBox: "0 0 24 24", width: 14, height: 14, fill: "none", stroke: "currentColor",
    "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" })) svg.setAttribute(k, v);
  for (const d of ["M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z", "M14 3v5h5", "M9 13h6M9 17h4"]) {
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}

const docDlg = $("#doc");
let docShown = null; // what the drawer shows: a late answer for something else is dropped
function docPages(p) {
  if (p.pages.length) {
    const pages = p.pages.map((src, i) => h("img", { src, alt: `Page ${i + 1}`, class: "doc-page" }));
    if (p.more) pages.push(h("p", { class: "empty" }, `${p.more} more pages: open the file to see them.`));
    return pages;
  }
  if (p.text) return [h("pre", { class: "doc-text" }, p.text)];
  return [h("p", { class: "empty" }, "This file can't be shown here: open it to see it.")];
}
// compare: the invoices are copies of one (a duplicate), shown side by side; otherwise one after another.
async function openDocs(docs, compare = false) {
  const key = docs.map((d) => d.file).join(",");
  docShown = key;
  const one = docs.length === 1, r = docs[0];
  const sameContact = docs.every((d) => d.contact === r.contact);
  docDlg.classList.toggle("wide", compare && !one);
  $("#doc-title").textContent = one
    ? [r.contact, r.reference].filter(Boolean).join(" · ") || "Invoice"
    : `${(sameContact && r.contact) || "Invoices"} · ${docs.length} ${compare ? "copies" : "invoices"}`;
  $("#doc-sub").textContent = one ? `${fmtDate(r.date)} · ${money(r.amount)}`
    : compare ? "Side by side" : `${money(docs.reduce((t, d) => t + (d.amount || 0), 0))} in all`;
  $("#doc-open").hidden = !one;
  $("#doc-open").href = docUrl(r.file);
  docVat(one ? r.file : null);
  const body = $("#doc-body");
  body.replaceChildren(h("div", { class: "empty" }, one ? "Loading the invoice…" : "Loading the invoices…"));
  body.scrollTop = 0;
  if (!docDlg.open) docDlg.showModal();
  const results = await Promise.allSettled(docs.map((d) => api(`${docUrl(d.file)}/preview`)));
  if (docShown !== key) return;
  const show = (res) => res.status === "fulfilled" ? docPages(res.value) : [h("p", { class: "empty bad" }, res.reason.message)];
  if (one) { body.replaceChildren(...show(results[0])); return; }
  body.replaceChildren(h("div", { class: compare ? "doc-cols" : "doc-list" }, docs.map((d, i) => h("div", { class: "doc-col" },
    h("div", { class: "doc-col-head" },
      h("span", {}, h("b", {}, d.reference || `${compare ? "Copy" : "Invoice"} ${i + 1}`), h("small", {}, `${fmtDate(d.date)} · ${money(d.amount)}`)),
      h("a", { class: "ghost", href: docUrl(d.file), target: "_blank", rel: "noopener" }, "Open file")),
    show(results[i])))));
}
$("#doc-close").onclick = () => docDlg.close();

// In the drawer, for an invoice you handled that is not booked yet: its VAT, typed or read by the AI,
// so your numbers count what it costs the company (the total less the VAT).
function docVat(file, msg = "", bad = false) {
  const box = $("#doc-vat");
  const e = file && [...(state.mine?.expenses || []), ...droppedBooked()].find((x) => x.doc === file);
  box.hidden = !e || !me.signedIn;
  if (box.hidden) return;
  const input = h("input", { type: "text", inputmode: "decimal", value: e.vat == null ? "" : e.vat.toFixed(2).replace(".", ","),
    placeholder: "e.g. 12,50", "aria-label": "VAT on this invoice" });
  const save = async (body) => {
    try {
      const res = await api(`/api/${state.admin}/documents/${encodeURIComponent(file)}/vat`, jsonBody("POST", body));
      e.vat = res.vat; e.vatSource = res.source; e.net = Math.round((e.amount - (res.vat || 0)) * 100) / 100;
      docVat(file, res.vat == null ? "VAT left out: the whole amount counts." : res.source === "ai" ? "Read by the AI: check it against the invoice." : "Saved.");
      if (state.tab === "pnl" && state.pnl) renderPnl();
    } catch (err) { docVat(file, err.message, true); }
  };
  const ai = h("button", { type: "button", class: "ghost small" }, "Read with AI");
  ai.onclick = () => { ai.disabled = true; ai.textContent = "Reading…"; save({ ai: true }); };
  const parse = () => { const v = input.value.trim().replace(/\./g, "").replace(",", "."); return v === "" ? null : Number(v); };
  input.addEventListener("keydown", (ev) => { if (ev.key === "Enter") save({ vat: parse() }); });
  box.replaceChildren(
    h("span", {}, "VAT"), input,
    h("button", { type: "button", class: "ghost small", onclick: () => save({ vat: parse() }) }, "Save"),
    me.ai ? ai : null,
    h("span", { class: "muted" }, e.vat == null ? `Counts as ${money(e.amount)} (VAT included)`
      : `Counts as ${money(e.net)}${e.vatSource === "ai" ? " · VAT read by AI" : ""}`),
    msg ? h("span", { class: `msg ${bad ? "bad-text" : "muted"}` }, msg) : null);
}
// A click on the backdrop (outside the drawer) closes it.
docDlg.addEventListener("click", (ev) => { if (ev.target === docDlg) docDlg.close(); });
docDlg.addEventListener("close", () => { docShown = null; $("#doc-body").replaceChildren(); });

function invoiceTable(rows, kind) {
  if (!rows.length) return h("div", { class: "empty" }, "Nothing here.");
  const head = h("tr", {},
    ["Date", "Status", kind === "sales" ? "Customer" : "Supplier", "Description", "Reference", "Due"].map((c) => h("th", {}, c)),
    h("th", { class: "num" }, "Amount"), h("th", { class: "num" }, "Open"), h("th", {}, ""));
  const body = h("tbody", {}, rows.map((r) => {
    const dropped = r.matched?.how === "drop";
    const way = r.matched && (dropped ? "Dropped by you" : PAID_WAYS[r.matched.how]);
    const [label, cls] = dropped ? [way, ""] : way ? [way, "good"] : r.matched ? ["Linked by you", "good"] : INV_STATUS[r.status];
    const p = r.matched && !way && r.matched.payment;
    const linkedTip = r.matched ? `${dropped ? "It doesn't belong in the books, you said. " : way ? `${way}, you said. ` : p ? `Paid ${fmtDate(p.date)} · ${p.text} · ${money(Math.abs(p.amount))}. ` : ""}`
      + `${INV_STATUS[r.status][0]} in Yuki: your accountant still has to book it there.` : null;
    return h("tr", {},
      h("td", { class: "day" }, fmtDay(r.date)),
      h("td", { "data-tip": linkedTip, class: r.wrongCurrency ? "two-pills" : "" }, kind === "purchase" && r.matched && me.signedIn
        ? undoPill(label, cls, r.matched.line)
        : kind === "purchase" && payable(r) ? tapPill(label, cls, "How was it paid?", () => openPayLink(r))
        : kind === "purchase" && r.status === "paid" && me.signedIn && !r.wrongCurrency && !r.foreign
          ? tapPill(label, cls, "Wrong in the books?", () => openBookedFix(r))
        : h("span", { class: `pill ${cls}` }, label),
        r.wrongCurrency && me.signedIn ? undoPill(`In ${r.wrongCurrency.currency || "other currency"}`, "warn", r.wrongCurrency.line) : null),
      r.contact ? clipCell(r.contact, "contact") : h("td", {}, h("span", { class: "muted" }, "unknown")),
      clipCell(r.description, "desc"),
      clipCell(r.reference, "ref"),
      h("td", { class: "day" }, fmtDay(r.dueDate)),
      r.foreign ? foreignCell(r) : fxCell(r) || amountCell(r.amount),
      h("td", { class: r.open && Math.abs(r.open) < Math.abs(r.amount) - 0.005 ? "num part" : "num" }, r.open ? money(r.open) : "–"),
      h("td", { class: "acts" }, r.file ? docLink(r) : ""));
  }));
  return h("table", { class: "fit" }, h("thead", {}, head), body);
}
// A purchase invoice the books don't link to a payment yet: you can say how it was paid.
const payable = (r) => !r.matched && ["open", "overdue", "partial", "pending"].includes(r.status) && r.amount > 0 && me.signedIn;
chipGroup("#i-status", "invStatus", renderInvoices);
$("#i-search").oninput = renderInvoices;

// ---- VAT per quarter ------------------------------------------------------------
const VAT_STATUS = { filed: ["Return filed", "good"], draft: ["Return in progress", "warn"], "to file": ["To file", "warn"], running: ["Running", ""] };
async function loadVat() {
  if (!state.vat || state.vat.year !== state.year) {
    state.vat = { year: state.year, ...(await api(`/api/${state.admin}/vat?year=${state.year}`)) };
  }
  renderVat();
}
function renderVat() {
  const v = state.vat;
  $("#v-card").hidden = !v.found;
  if (!v.found) return;
  const today = new Date().toISOString().slice(0, 10);
  // Closed, the card's one line says what matters now: VAT past its due date, else the newest quarter.
  const lateQ = v.quarters.filter((q) => q.amount <= -0.01 && !q.settled && q.due < today);
  const now = v.quarters[0];
  $("#v-now").replaceChildren(lateQ.length
    ? h("span", { class: "bad-text" }, `${lateQ.map((q) => `Q${q.quarter}`).join(", ")}: ${money0(-lateQ.reduce((s, q) => s + q.amount, 0))} was due`)
    : now ? `Q${now.quarter}: ${Math.abs(now.amount) < 0.01 ? "nothing to pay"
      : now.amount > 0 ? `${money0(now.amount)} comes back` : `${money0(-now.amount)} to pay${now.settled ? ", paid" : ` by ${fmtDate(now.due)}`}`}` : "");
  // Oldest first, so a year reads left to right; newest first in the data.
  $("#v-quarters").replaceChildren(...[...v.quarters].reverse().map((q) => {
    const [label, cls] = VAT_STATUS[q.status] || VAT_STATUS.running;
    const back = q.amount >= 0.01, none = Math.abs(q.amount) < 0.01;
    const late = !q.settled && !back && !none && q.due < today;
    let when;
    if (none) when = "Nothing to pay";
    else if (q.settled) when = `${back ? "Received" : "Paid"} ${fmtDate(q.settled.date)}`;
    else if (back) when = "Comes back · not received yet";
    else when = `To pay · ${late ? "was due" : "due"} ${fmtDate(q.due)}`;
    const estimate = !q.fromReturn && q.status !== "running";
    return h("div", { class: `vat-q${q.settled ? " settled" : ""}${late ? " late" : ""}` },
      h("span", { class: "vat-head" }, h("b", {}, `Q${q.quarter}`), h("span", { class: `pill ${cls}` }, label)),
      h("strong", { class: back ? "pos-text" : "" }, `${back ? "+" : ""}${money0(Math.abs(q.amount))}`),
      h("small", { class: late ? "bad-text" : "" }, when),
      estimate ? h("small", { class: "muted" }, "estimate from the bookings") : null);
  }));
}

// ---- 4. checks ------------------------------------------------------------
async function loadChecks() {
  if (!state.checks || state.checks.year !== state.year) {
    loading("#c-list");
    state.checks = { year: state.year, ...(await api(`/api/${state.admin}/checks?year=${state.year}`)) };
  }
  renderChecks();
}

async function loadChecksBadge() {
  try {
    state.checks = { year: state.year, ...(await api(`/api/${state.admin}/checks?year=${state.year}`)) };
    updateChecksBadge();
  } catch { /* the badge is optional */ }
}

// Three groups by who acts (app/checks.py's `owner`): for you, for your accountant, good to know.
// What the director did with an item (mailed, answered) is kept per item key on the
// server for someone signed in; a visitor's lasts until the page reloads.
const todayIso = () => new Date().toISOString().slice(0, 10);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const itemState = (k) => (state.checks && state.checks.state[k]) || {};
// Ticked for the mail: what the director changed, else everything not mailed yet (but no AI
// questions: those only go when ticked).
const ticks = new Map();
const isTicked = (i) => (ticks.has(i.key) ? ticks.get(i.key) : !itemState(i.key).sent && !i.question);

async function setItemState(keys, changes) {
  if (!keys.length) return;
  for (const k of keys) {
    const s = { ...itemState(k) };
    if ("sent" in changes) s.sent = changes.sent ? todayIso() : null;
    for (const f of ["answer", "note"]) if (f in changes) s[f] = changes[f];
    state.checks.state[k] = s;
  }
  renderChecks();
  if (state.checks.saved) {
    await guarded(() => api(`/api/${state.admin}/checks/state`, jsonBody("PUT", { keys, ...changes })));
  }
}

// The page's model: cards per group. An answered item of a check for you moves to the
// accountant's group, under its answer's mail line.
function checkCards() {
  const groups = { you: [], accountant: [], info: [] };
  for (const c of state.checks.checks) {
    const shown = c.items;
    if (c.owner === "you") {
      const open = shown.filter((i) => !itemState(i.key).answer);
      if (open.length || !c.items.length) groups.you.push({ c, items: open });
      for (const a of c.answers) {
        const answered = shown.filter((i) => itemState(i.key).answer === a.id);
        if (!answered.length) continue;
        groups.accountant.push({
          c, answer: a, mailLine: a.line,
          items: answered.map((i) => {
            const note = itemState(i.key).note;
            return note ? { ...i, text: `${i.text} → ${note}`, mail: `${i.mail}: ${note}` } : i;
          }),
        });
      }
    } else if (shown.length || !c.items.length) {
      const items = c.kind === "question" ? shown.map((i) => ({ ...i, question: true })) : shown;
      groups[c.owner].push({ c, items, mailLine: c.mailLine });
    }
  }
  // What you said leads (and so leads the mail): your links and ways of paying, then your answers.
  const rank = (card) => (MINE_CARDS.test(card.c.id) ? 0 : card.answer ? 1 : 2);
  groups.accountant.sort((a, b) => rank(a) - rank(b));
  return { groups };
}
const MINE_CARDS = /^(matched-by-you|paid-\w+|not-business|dropped|wrong-currency)$/;

function mailPoints() {
  if (!state.checks) return [];
  return checkCards().groups.accountant
    .map((card) => ({ line: card.mailLine, items: card.items.filter(isTicked), keys: card.items.filter(isTicked).map((i) => i.key) }))
    .filter((p) => p.line && p.items.length)
    .map((p) => ({ line: p.line, items: p.items.map((i) => i.mail), keys: p.keys }));
}

function updateChecksBadge() {
  let n = 0;
  if (state.checks) {
    const { groups } = checkCards();
    n = groups.you.filter((card) => card.items.length).length
      + groups.accountant.filter((card) => card.c.kind === "fix" && card.items.some((i) => !itemState(i.key).sent)).length;
  }
  $("#checks-count").textContent = n || "";
}

const CONF_PILL = { high: ["likely", "good"], medium: ["maybe", "warn"], low: ["unsure", ""] };
let noteFor = null; // the item whose "Say what it is" box is open

function itemRows(card, group) {
  const { c } = card;
  const rows = [];
  for (const it of card.items) {
    const s = itemState(it.key);
    const actions = [];
    if (group === "you") {
      for (const a of c.answers) {
        actions.push(act(a.label, () => {
          if (a.note) { noteFor = { key: it.key, answer: a.id, text: s.note || "" }; renderChecks(); return; }
          setItemState([it.key], { answer: a.id });
        }));
      }
    }
    if (it.line && !it.matched && !card.answer) {
      const pay = { line: it.line, date: it.date, amount: it.amount, text: it.text.replace(/^Probably .*? · /, "") };
      const found = [];
      if (it.suggested && me.signedIn) found.push(act("That's the one", () => linkDoc(pay, it.docs[0].file)));
      if (it.upload && me.signedIn) found.push(act(it.suggested ? "Another invoice" : "Link invoice", () => openLink(pay)));
      if (it.upload && me.canUpload) found.push(act("Upload invoice", () => openUpload(pay)));
      actions.unshift(...found);
    }
    if (it.invoice && me.signedIn && !card.answer) actions.unshift(act("How was it paid?", () => openPayLink(it.invoice)));
    if (it.matched && me.signedIn) actions.push(act("Not this one", () => undoMatch(it.line)));
    if (card.answer) actions.push(act("Undo answer", () => setItemState([it.key], { answer: null, note: null })));
    const tags = [];
    if (group === "accountant" && s.sent) tags.push(h("span", { class: "pill" }, `mailed ${fmtDate(s.sent)}`));
    if (it.confidence) { const [w, cls] = CONF_PILL[it.confidence]; tags.push(h("span", { class: `pill ${cls}` }, `AI: ${w}`)); }
    rows.push(h("tr", {},
      group === "accountant"
        ? h("td", { class: "pick" }, h("input", { type: "checkbox", "aria-label": "Put in the mail", ...(isTicked(it) ? { checked: "" } : {}),
            onchange: (ev) => { ticks.set(it.key, ev.target.checked); updateMailButton(); } }))
        : null,
      h("td", { class: "date" }, fmtDate(it.date)),
      h("td", { class: "desc clip", "data-tip": it.text }, tags, it.text),
      it.amount == null ? h("td") : amountCell(it.amount),
      docCell(it.docs, it.compare),
      h("td", { class: "acts" }, actions)));
    // What the AI says about this item.
    const ai = state.checkAi && state.checkAi.year === state.year ? state.checkAi : null;
    const bankHint = ai && it.bank && ai.bank[it.bank];
    if (group === "you" && bankHint) {
      const [w, cls] = CONF_PILL[bankHint.confidence] || CONF_PILL.low;
      rows.push(h("tr", { class: "ai-suggest" }, h("td", { class: "date" }),
        h("td", { colspan: 3, class: "clip", "data-tip": `${bankHint.text} · ${bankHint.why}` }, h("span", { class: `pill ${cls}` }, `AI: ${w}`), `${bankHint.text} · ${bankHint.why}`),
        h("td", { class: "acts" }, bankHint.type !== "unknown"
          ? h("button", { class: "ghost small", onclick: () => setItemState([it.key], { answer: "explain", note: bankHint.text }) }, "Use this")
          : null)));
    }
    const verdict = ai && ai.dupes[it.key];
    if (verdict) {
      const [label, cls] = verdict.same === true ? ["AI: same document", "bad"] : verdict.same === false ? ["AI: different invoices", "good"] : ["AI: can't tell", ""];
      rows.push(h("tr", { class: "ai-suggest" }, group === "accountant" ? h("td") : null, h("td", { class: "date" }),
        h("td", { colspan: 4, class: "clip", "data-tip": verdict.why }, h("span", { class: `pill ${cls}` }, label), verdict.why)));
    }
    if (noteFor && noteFor.key === it.key) {
      const input = h("input", { type: "text", value: noteFor.text, placeholder: "E.g. fuel for the company car, receipt lost", "aria-label": "What this bank line is" });
      const save = () => { const text = input.value.trim(); noteFor = null; if (text) setItemState([it.key], { answer: "explain", note: text }); else renderChecks(); };
      input.addEventListener("keydown", (ev) => { if (ev.key === "Enter") save(); if (ev.key === "Escape") { noteFor = null; renderChecks(); } });
      rows.push(h("tr", { class: "note-row" }, group === "accountant" ? h("td") : null, h("td", { class: "date" }), h("td", { colspan: 3 }, input),
        h("td", { class: "acts" }, h("button", { class: "primary small", onclick: save }, "Save"),
          h("button", { class: "ghost small", onclick: () => { noteFor = null; renderChecks(); } }, "Cancel"))));
      setTimeout(() => input.focus());
    }
  }
  return rows;
}

// Forget an uploaded invoice's match (wrong payment): the document itself stays in the books.
async function undoMatch(line) {
  await guarded(async () => {
    await api(`/api/${state.admin}/matches/${line}`, { method: "DELETE" });
    await linksChanged(() => {
      for (const r of state.invoices?.invoices || []) if (r.matched?.line === line) delete r.matched;
      for (const l of state.bank?.lines || []) if (`bank:${l.id}` === line) delete l.matched;
    });
  });
}

// A link made or undone: the rows on screen change at once, then the data behind them is fetched
// again without "Loading…", so the page keeps its place. Other tabs fetch theirs when opened.
const RENDER = { pnl: () => renderPnl(), bank: () => { renderBank(); if (state.rcOpen && state.rc) loadRc(); },
  invoices: () => renderInvoices(), checks: () => renderChecks() };
const FETCH = { bank: "bank", invoices: "invoices", checks: "checks" };
const sync = "BroadcastChannel" in window ? new BroadcastChannel("lfd-accounting") : null;
if (sync) sync.onmessage = (ev) => { if (ev.data?.admin === state.admin) linksChanged(null, false).catch(() => {}); };
async function linksChanged(patch, tell = true) {
  if (tell) sync?.postMessage({ admin: state.admin });
  const tab = state.tab, year = state.year;
  if (state[tab]) { patch?.(); RENDER[tab]?.(); }
  for (const t of Object.keys(FETCH)) if (t !== tab) state[t] = null;
  state.mine = null;
  const [data] = await Promise.all([FETCH[tab] ? api(`/api/${state.admin}/${FETCH[tab]}?year=${year}`) : null, loadMine()]);
  if (state.tab !== tab || state.year !== year) return;
  if (data) state[tab] = { year, ...data };
  if (state[tab]) RENDER[tab]?.();
  if (tab !== "checks") loadChecksBadge();
}

// Which invoice in the books a payment is for: documents not booked yet and booked invoices still
// open, closest first. Picking one only records the match here (the books are not changed).
const linkDlg = $("#link");
let linkFor = null;
async function openLink(pay) {
  linkDlg.classList.remove("pay");
  linkFor = pay;
  $("#link-title").textContent = pay.line.startsWith("bank:") ? "What is it?" : "Which invoice is it?";
  $("#link-intro").textContent = pay.line.startsWith("bank:")
    ? "Something private, or an invoice in your books that no payment is linked to yet. Nothing changes in your books: your accountant books it the way you say."
    : "Invoices in your books that no payment is linked to yet, the closest first. Nothing changes in your books: your accountant links them.";
  $("#link-for").replaceChildren("The payment: ", h("b", {}, `${fmtDate(pay.date)} · ${pay.text} · ${money(Math.abs(pay.amount))}`));
  $("#link-msg").hidden = true;
  $("#link-upload").hidden = !me.canUpload;
  // A bank line can also be something private, paid from the company's account.
  const head = (text) => h("p", { class: "label-row" }, h("b", {}, text));
  const pre = pay.line.startsWith("bank:") ? [head("Not for the company"),
    h("div", { class: "way-cards" }, wayCard(["👤", "Private", "Not for the company: you owe it back"], () => setNotBusiness(pay))), head("An invoice in your books, the closest first")] : [];
  $("#link-list").replaceChildren(...pre, h("div", { class: "empty" }, "Loading…"));
  linkDlg.showModal();
  try {
    const { candidates } = await api(`/api/${state.admin}/match-candidates?day=${pay.date}&amount=${pay.amount}`);
    if (!candidates.length) {
      $("#link-list").replaceChildren(...pre, h("div", { class: "empty" }, "No open or unbooked supplier invoices in your books. Upload it instead."));
      return;
    }
    const STATUS = { pending: ["not booked yet", "warn"], open: ["open", ""], overdue: ["open", ""], partial: ["partly paid", ""] };
    $("#link-list").replaceChildren(...pre, h("table", { class: "fit" }, h("tbody", {}, candidates.map((c) => {
      const [label, cls] = STATUS[c.status] || ["", ""];
      const name = [c.contact || "Not booked yet", c.reference].filter(Boolean).join(" · ");
      return h("tr", {},
        h("td", { class: "desc clip", "data-tip": name },
          h("b", {}, name),
          h("small", {}, fmtDate(c.date), " ", h("span", { class: `pill ${cls}` }, label),
            c.same ? h("span", { class: "pill good" }, "same amount") : null)),
        amountCell(c.status === "pending" ? c.amount : c.open),
        docCell(c.file ? [c] : null),
        h("td", { class: "acts" }, h("button", { class: c.same ? "primary small" : "ghost small", onclick: () => linkDoc(pay, c.file || c.id) }, "Link")));
    }))));
  } catch (e) {
    $("#link-list").replaceChildren();
    $("#link-msg").hidden = false;
    $("#link-msg").className = "bad";
    $("#link-msg").textContent = e.message;
  }
}
async function setNotBusiness(pay) {
  await saveLink(`/api/${state.admin}/not-business`, { line: pay.line, day: pay.date, amount: pay.amount, text: pay.text }, () => {
    for (const l of state.bank?.lines || []) if (`bank:${l.id}` === pay.line) l.matched = { how: "nobusiness", doc: "", fileName: "Not for the company", date: pay.date };
  });
}
async function setWrongCurrency(r) {
  const cur = (prompt(`Which currency is the invoice of ${money(r.amount)} in? A code like PLN, USD or GBP.`) || "").trim().toUpperCase();
  if (!cur) return;
  if (!/^[A-Z]{3}$/.test(cur) || cur === "EUR") return alert("Give a currency code like PLN, USD or GBP.");
  const doc = r.file || r.id;
  await saveLink(`/api/${state.admin}/invoice-currency`, { doc, day: r.date, currency: cur }, () => {
    for (const x of state.invoices?.invoices || []) if ((x.file || x.id) === doc) x.wrongCurrency = { currency: cur, line: null };
  });
}
async function dropInvoice(r) {
  const doc = r.file || r.id;
  await saveLink(`/api/${state.admin}/invoice-drop`, { doc, day: r.date }, () => {
    for (const x of state.invoices?.invoices || []) if ((x.file || x.id) === doc) x.matched = { doc, how: "drop", line: null };
  });
}
async function setPaidWay(r, how) {
  const doc = r.file || r.id;
  await saveLink(`/api/${state.admin}/invoice-paid`, { doc, day: r.date, how }, () => {
    for (const x of state.invoices?.invoices || []) if ((x.file || x.id) === doc) x.matched = { doc, how, line: null };
  });
}
async function linkDoc(pay, doc) {
  await saveLink(`/api/${state.admin}/matches`, { line: pay.line, doc, day: pay.date, amount: pay.amount, text: pay.text }, () => {
    const payment = { date: pay.date, amount: pay.amount, text: pay.text };
    for (const x of state.invoices?.invoices || []) if ((x.file || x.id) === doc) x.matched = { doc, how: "document", line: pay.line, payment };
    for (const l of state.bank?.lines || []) if (`bank:${l.id}` === pay.line) l.matched = { doc, fileName: "", date: pay.date };
  });
}
async function saveLink(path, data, patch) {
  try {
    await api(path, jsonBody("POST", data));
  } catch (e) {
    if (!linkDlg.open) { showError(e); return; }
    $("#link-msg").hidden = false;
    $("#link-msg").className = "bad";
    $("#link-msg").textContent = e.message;
    return;
  }
  if (linkDlg.open) linkDlg.close();
  await guarded(() => linksChanged(patch));
}

// From an invoice: how it was paid. Privately, from the company cash or credit card (no bank line of
// the company), or one of the bank lines going out that nobody booked or linked yet.
const PAID_WAYS = { private: "Paid privately", cash: "From the company cash", card: "Company credit card" };
const WAY_CARDS = {
  private: ["👤", "Paid privately", "From your own account: the company owes you"],
  cash: ["💶", "Company cash", "Paid from the cash box"],
  card: ["💳", "Company card", "The company's credit card"],
};
// A way of paying as a card in a row you scroll sideways.
const wayCard = ([icon, title, sub], onclick, cls = "") =>
  h("button", { type: "button", class: `way-card ${cls}`, onclick },
    h("span", { class: "way-icon", "aria-hidden": "true" }, icon), h("b", {}, title), h("small", {}, sub));
// A paid invoice: nothing to say about how it was paid, but it may be booked in the wrong currency.
function openBookedFix(r) {
  linkDlg.classList.remove("pay");
  const label = [r.contact, r.reference].filter(Boolean).join(" · ");
  $("#link-title").textContent = "Wrong in the books?";
  $("#link-intro").textContent = "Nothing changes in your books: your accountant books it again. Paid already, the difference goes on your current account.";
  $("#link-for").replaceChildren("The invoice: ", h("b", {}, `${fmtDate(r.date)} · ${label} · ${money(r.amount)}`));
  $("#link-msg").hidden = true;
  $("#link-upload").hidden = true;
  $("#link-list").replaceChildren(h("div", { class: "way-cards" },
    wayCard(["💱", "Wrong currency", "In zloty, dollars…, but booked as euro"], () => setWrongCurrency(r))));
  linkDlg.showModal();
}
async function openPayLink(r) {
  const label = [r.contact || "Not booked yet", r.reference].filter(Boolean).join(" · ");
  $("#link-title").textContent = "How was it paid?";
  $("#link-intro").textContent = "Nothing changes in your books: your accountant books it the way you say.";
  $("#link-for").replaceChildren("The invoice: ", h("b", {}, `${fmtDate(r.date)} · ${label} · ${money(r.status === "pending" ? r.amount : r.open)}`));
  $("#link-msg").hidden = true;
  $("#link-upload").hidden = true;
  const ways = h("div", { class: "way-cards" }, Object.entries(WAY_CARDS).map(([how, card]) => wayCard(card, () => setPaidWay(r, how))));
  const head = (text) => h("p", { class: "label-row" }, h("b", {}, text));
  // Or it doesn't belong in the books at all: not for the company, a copy, a mistake.
  // Booked already: it may be booked wrong, in euro while the invoice is in another currency.
  const booked = r.status !== "pending" && !r.wrongCurrency && !r.foreign;
  const drop = [head("Wrong in the books"), h("div", { class: "way-cards" },
    booked ? wayCard(["💱", "Wrong currency", "In zloty, dollars…, but booked as euro"], () => setWrongCurrency(r)) : null,
    wayCard(["🗑", "Drop it", "Not for the company, a copy or a mistake"], () => dropInvoice(r), "danger"))];
  // Three rows: how it was paid, something wrong, and the bank payments (the only part that scrolls).
  const fill = (...nodes) => $("#link-list").replaceChildren(head("Not from the company's bank account"), ways, ...drop,
    head("A payment from the bank, the closest first"), h("div", { class: "link-scroll" }, ...nodes));
  linkDlg.classList.add("pay");
  fill(h("div", { class: "empty" }, "Loading…"));
  linkDlg.showModal();
  try {
    const owed = r.status === "pending" ? r.amount : r.open;
    const { candidates } = await api(`/api/${state.admin}/payment-candidates?day=${r.date}&amount=${owed}`);
    // Not there? The bank statement may not be in Yuki yet, or Yuki booked the payment already.
    const missing = h("p", { class: "muted small-note" }, "Not in the list? Bank statements reach Yuki a day or two late, and a payment Yuki "
      + "booked or linked already isn't listed.");
    if (!candidates.length) {
      fill(h("div", { class: "empty" }, "No payments in your books that are still unlinked."), missing);
      return;
    }
    fill(h("table", { class: "fit" }, h("tbody", {}, candidates.map((c) => {
      const name = c.contact || c.text;
      return h("tr", {},
        h("td", { class: "desc clip", "data-tip": c.text },
          h("b", {}, name),
          h("small", {}, fmtDate(c.date), c.contact ? ` · ${c.text}` : "",
            c.same ? h("span", { class: "pill good" }, "same amount") : null),
          c.yours ? h("small", { class: "warn-text" }, `${c.yours}: linking moves it here`) : null),
        amountCell(c.amount),
        h("td", { class: "acts" }, h("button", { class: c.same && !c.yours ? "primary small" : "ghost small",
          onclick: () => linkDoc({ line: c.line, date: c.date, amount: c.amount, text: c.text }, r.file || r.id) }, c.yours ? "Move" : "Link")));
    }))), missing);
  } catch (e) {
    $("#link-list").replaceChildren();
    $("#link-msg").hidden = false;
    $("#link-msg").className = "bad";
    $("#link-msg").textContent = e.message;
  }
}
$("#link-close").onclick = () => linkDlg.close();
$("#link-upload").onclick = () => { linkDlg.close(); openUpload(linkFor); };

const SHOW_ITEMS = 6;
const expanded = new Set(); // cards showing all their items

function checkCard(card, group) {
  const { c } = card;
  const id = `${c.id}|${card.answer ? card.answer.id : ""}`;
  const many = card.items.length > SHOW_ITEMS && !expanded.has(id);
  const shown = itemRows(many ? { ...card, items: card.items.slice(0, SHOW_ITEMS) } : card, group);
  const more = many ? h("button", { class: "ghost more", onclick: () => { expanded.add(id); renderChecks(); } }, `Show all ${card.items.length}`) : null;
  const aiButtons = [];
  if (me.ai && c.ai === "bank" && group === "you") aiButtons.push(aiButton("Suggest with AI", () => checkBankAi()));
  if (me.ai && c.ai === "duplicates") aiButtons.push(aiButton("Check with AI", () => checkDupesAi()));
  const pills = [];
  if (card.answer) pills.push(h("span", { class: "pill good" }, "Your answer"));
  if (c.kind === "question") pills.push(h("span", { class: "pill warn" }, "Question · AI"));
  const amount = card.answer ? card.items.reduce((t, i) => t + (i.amount || 0), 0) : c.amount;
  return h("article", { class: `check ${group}` },
    h("header", {},
      pills,
      h("h3", {}, card.answer ? card.answer.line.replace(/:$/, "") : c.title),
      amount == null ? null : h("span", { class: "num" }, money(Math.abs(amount)))),
    card.answer ? null : h("p", {}, c.text),
    aiButtons.length ? h("div", { class: "ai-bar" }, aiButtons) : null,
    card.items.length ? h("div", { class: "table" }, h("table", {}, h("tbody", {}, shown)), more) : null);
}

function aiButton(label, run) {
  const btn = h("button", { class: "ghost small" }, label);
  btn.onclick = () => guarded(async () => {
    btn.disabled = true;
    btn.textContent = "Thinking…";
    try { await run(); } finally { btn.disabled = false; btn.textContent = label; }
  });
  return btn;
}

function checkAiState() {
  if (!state.checkAi || state.checkAi.year !== state.year) state.checkAi = { year: state.year, bank: {}, dupes: {} };
  return state.checkAi;
}

async function checkBankAi() {
  const res = await api(`/api/${state.admin}/ai/bank?year=${state.year}`, { method: "POST" });
  const ai = checkAiState();
  for (const s of res.suggestions) {
    let text = "no good match";
    if (s.type === "invoice") text = `payment of ${s.invoice.kind === "sales" ? "sales" : "purchase"} invoice ${s.invoice.reference || ""} of ${s.invoice.contact} (${money(s.invoice.amount)}, ${fmtDate(s.invoice.date)})`.replace("  ", " ");
    else if (s.type === "account") text = `belongs on ${s.account.code} ${s.account.name}`;
    ai.bank[s.id] = { ...s, text };
  }
  renderChecks();
}

async function checkDupesAi() {
  const res = await api(`/api/${state.admin}/ai/duplicates?year=${state.year}`, { method: "POST" });
  Object.assign(checkAiState().dupes, res.verdicts);
  renderChecks();
}

async function reviewBookings() {
  const res = await api(`/api/${state.admin}/ai/review?year=${state.year}`, { method: "POST" });
  state.checks.checks = [...state.checks.checks.filter((c) => c.id !== "ai-review"), ...res.checks];
  const order = ["you", "accountant", "info"];
  state.checks.checks.sort((a, b) => order.indexOf(a.owner) - order.indexOf(b.owner));
  state.checks.reviewedAt = res.reviewedAt;
  state.checks.reviewNote = res.checks.length ? null : `Nothing odd in ${plural(res.reviewed, "group")} of bookings.`;
  renderChecks();
}

function updateMailButton() {
  const n = mailPoints().reduce((t, p) => t + p.items.length, 0);
  $("#c-mail").hidden = !n;
  $("#c-mail").textContent = `Mail accountant (${n})`;
  updateChecksBadge();
}

const GROUPS = {
  you: ["For you", "Only you can do these: pay, decide or say what something is. An answer goes to your accountant."],
  accountant: ["For your accountant", "Bookings to fix. Tick what goes in the mail; once mailed, a point is marked and unticked, and it disappears when the books are fixed."],
  info: ["Good to know", "Nothing to do."],
  mine: ["What you said", "Your links, ways of paying and answers, not in the books yet. They lead the mail to your accountant, and go away once the books have them."],
};

function renderChecks() {
  updateMailButton();
  const { groups } = checkCards();
  // What you said comes first: its own section, and the first points of the mail (checkCards ranks them first).
  const said = groups.accountant.filter((card) => MINE_CARDS.test(card.c.id) || card.answer);
  const sections = said.length ? [h("section", { class: "check-group accountant mine" },
    h("div", { class: "group-head" }, h("h2", {}, GROUPS.mine[0], h("b", { class: "count" }, said.length))),
    h("p", { class: "muted group-help" }, GROUPS.mine[1]),
    said.map((card) => checkCard(card, "accountant")))] : [];
  for (const g of ["you", "accountant"]) {
    const cards = g === "accountant" ? groups.accountant.filter((card) => !said.includes(card)) : groups[g];
    const [title, help] = GROUPS[g];
    const extra = [];
    if (g === "accountant") {
      const sent = Object.values(state.checks.state).map((s) => s.sent).filter(Boolean).sort().pop();
      if (sent) extra.push(h("span", { class: "muted" }, `last mailed ${fmtDate(sent)}`));
      if (me.ai) {
        extra.push(aiButton("Review bookings with AI", reviewBookings));
        const note = state.checks.reviewNote
          || (state.checks.reviewedAt ? `reviewed ${fmtDate(state.checks.reviewedAt.slice(0, 10))}` : null);
        if (note) extra.push(h("span", { class: "muted" }, note));
      }
    }
    sections.push(h("section", { class: `check-group ${g}` },
      h("div", { class: "group-head" }, h("h2", {}, title, h("b", { class: "count" }, cards.length || "")), extra),
      h("p", { class: "muted group-help" }, help),
      cards.length ? cards.map((card) => checkCard(card, g))
        : h("div", { class: "check ok" }, h("p", {}, g === "you" ? "Nothing for you to do ✓" : "Nothing for your accountant ✓"))));
  }
  if (groups.info.length) {
    sections.push(h("details", { class: "check-group info" },
      h("summary", {}, h("h2", {}, GROUPS.info[0], h("b", { class: "count" }, groups.info.length))),
      groups.info.map((card) => checkCard(card, "info"))));
  }
  $("#c-list").replaceChildren(...sections);
}

// ---- mail to the accountant ------------------------------------------------
let mailKeys = []; // the items in the mail being written: marked as mailed once it is copied or opened

function accountantMail(points) {
  const lines = points.map((m) => [`• ${m.line}`, ...m.items.map((i) => `   – ${i}`)].join("\n"));
  // Points go one after another, without blank lines in between: shorter to read.
  return [
    "Dear accountant,",
    "",
    `A few things in ${me.mode === "demo" ? "the books" : me.platformName} caught my attention. Would you be able to take a look at them?`,
    "",
    lines.join("\n"),
    "",
    "Kind regards,",
    "",
  ].join("\n");
}

async function markMailed() {
  const keys = mailKeys;
  mailKeys = [];
  for (const k of keys) ticks.delete(k);
  await setItemState(keys, { sent: true });
}

const mailDlg = $("#mail");
const mailMsg = (text) => { $("#mail-msg").hidden = !text; $("#mail-msg").textContent = text || ""; };
$("#c-mail").onclick = () => {
  const points = mailPoints();
  mailKeys = points.flatMap((p) => p.keys);
  $("#mail-text").value = accountantMail(points);
  mailMsg(null);
  $("#mail-copy").textContent = "Copy";
  $("#mail-ai-bar").hidden = !me.ai;
  mailDlg.showModal();
};
$("#mail-ai").onclick = async () => {
  const btn = $("#mail-ai");
  btn.disabled = true;
  btn.textContent = "Writing…";
  mailMsg(null);
  try {
    const points = mailPoints().map(({ line, items }) => ({ line, items }));
    const res = await api(`/api/${state.admin}/ai/mail?year=${state.year}`, jsonBody("POST", { language: $("#mail-lang").value, points }));
    $("#mail-text").value = res.text;
    $("#mail-copy").textContent = "Copy";
  } catch (e) { mailMsg(e.message); }
  finally {
    btn.disabled = false;
    btn.textContent = "Write with AI";
  }
};
$("#mail-close").onclick = () => mailDlg.close();
$("#mail-copy").onclick = async () => {
  const text = $("#mail-text").value;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    $("#mail-text").select();
    document.execCommand("copy");
  }
  $("#mail-copy").textContent = "Copied";
  markMailed();
};
$("#mail-open").onclick = (ev) => {
  ev.preventDefault();
  const company = $("#company").textContent;
  const subject = `Questions about the books${company ? ` of ${company}` : ""}`;
  markMailed();
  (window.top || window).location.href = `mailto:?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent($("#mail-text").value)}`;
};

// The VAT card opens and closes; it remembers which (closed at first).
$("#v-card").open = storeGet("vatOpen") === "1";
$("#v-card").addEventListener("toggle", () => storeSet("vatOpen", $("#v-card").open ? "1" : "0"));

const loaders = { pnl: loadPnl, bank: loadBank, invoices: loadInvoices, checks: loadChecks };

// ---- upload (Yuki only; the only write the app does) ----------------------
const PRIVATE_PAYMENT = 10; // "Privé betaald (onkosten nota)"
const dlg = $("#upload");
const uploadMsg = (text, cls) => {
  const m = $("#upload-msg");
  m.hidden = !text;
  m.className = cls || "";
  m.textContent = text || "";
};
// AI help is opt-in: where it would help, offer to turn it on right here.
function offerAi(note, after) {
  if (me.ai || !me.aiConfigured || me.mode !== "connected") return false;
  note.hidden = false;
  note.classList.remove("bad");
  note.replaceChildren("AI help can read the receipt and fill in the amount for you. ",
    h("button", { type: "button", class: "link", onclick: async () => {
      try {
        await api("/api/connection/ai", jsonBody("PUT", { on: true }));
        me.ai = true;
        renderMe();
        note.hidden = true;
        if (after) after();
      } catch (e) { note.textContent = e.message; note.classList.add("bad"); }
    } }, "Turn on AI help"),
    " (receipts and the figures a question needs go to OpenAI; turn it off under Books).");
  return true;
}

// Several receipts at once: one row each, with its own amount and note. AI help (when on) reads
// them one by one. Each row warns about a likely duplicate (same amount already in the books) and
// about a screenshot picked instead of a photo. Uploads go one by one; a failed one stays.
let upRows = [];
let upSeq = 0;
const knownDocs = {}; // year -> invoices, for the duplicate warning

// Purchase (a receipt or supplier invoice, with how it was paid) or sales (an invoice you sent a
// customer: to Yuki's sales folder, nothing to say about how it was paid).
const uploadKind = () => $("#upload-form").kind.value;
const upWord = () => (uploadKind() === "sales" ? "invoice" : "receipt");
function renderKind() {
  const sales = uploadKind() === "sales";
  $("#upload-intro").textContent = sales
    ? "Invoices you sent to customers. They go to the sales folder: your accountant books them from there."
    : "Receipts and supplier invoices. They go to the purchase folder: your accountant books them from there.";
  $("#upload-method-row").hidden = sales;
  updateDrop();
}
for (const radio of $("#upload-form").kind) radio.onchange = () => {
  renderKind();
  // What AI read and the duplicate warning were for the other kind: again.
  for (const row of upRows.filter((r) => r.status !== "done")) {
    if (row.status === "new" && row.ai) { row.ai = null; rowNote(row, "ai", null); queueAi(row); }
    checkDuplicate(row);
  }
};

// With `pay` ({line, date, amount, text}): the invoice for one payment (a bank line or a check
// item). Its amount and a note on the payment are filled in, and the app remembers the match.
let uploadFor = null;
$("#upload-open").onclick = () => openUpload();
async function openUpload(pay = null) {
  uploadMsg(null);
  aiNote(null);
  upRows.filter((r) => r.status === "done").forEach(removeRow);
  if (pay) upRows.filter((r) => r.status !== "reading").forEach(removeRow);
  uploadFor = pay;
  if (pay) $("#upload-form").kind.value = "purchase"; // a payment going out: the invoice is a purchase
  $("#upload-kind").hidden = !!pay;
  renderKind();
  $("#upload-for").hidden = !pay;
  if (pay) $("#upload-for").replaceChildren("The invoice for: ", h("b", {}, `${fmtDate(pay.date)} · ${pay.text} · ${money(Math.abs(pay.amount))}`));
  $("#upload-form").file.multiple = !pay;
  updateDrop();
  for (const y of Object.keys(knownDocs)) delete knownDocs[y]; // the books may have changed
  offerAi($("#upload-ai"), () => upRows.forEach(queueAi));
  dlg.showModal();
  const sel = $("#upload-method");
  if (!sel.options.length) {
    try {
      const methods = await api("/api/payment-methods");
      methods.forEach((m) => sel.add(new Option(m.name, m.id, false, m.id === PRIVATE_PAYMENT)));
    } catch (e) { uploadMsg(e.message, "bad"); }
  }
  // A bank line was paid from the company's account, not privately: suggest the bank card.
  const card = pay && pay.line.startsWith("bank:") && [...sel.options].find((o) => /bancontact|debet|bank/i.test(o.text));
  if (card) sel.value = card.value;
}
$("#upload-cancel").onclick = () => dlg.close();
dlg.addEventListener("close", () => {
  if (!uploaded) return;
  uploaded = false;
  if (state.tab === "checks" || state.tab === "bank") guarded(() => loaders[state.tab]());
});
let uploaded = false; // something went up: the open page reloads when the dialog closes

const aiNote = (text, bad) => { const n = $("#upload-ai"); n.hidden = !text; n.textContent = text || ""; n.classList.toggle("bad", !!bad); };
const DROP_ICON = $("#upload-drop .drop-thumb").innerHTML;
const fileSize = (n) => (n < 1e6 ? `${Math.max(1, Math.round(n / 1e3))} KB` : `${(n / 1e6).toFixed(1)} MB`);

function updateDrop() {
  const n = upRows.length;
  if (uploadFor) {
    $("#upload-drop-name").textContent = n ? "Pick another file instead" : "Choose the photo or PDF";
    $("#upload-drop-hint").textContent = "One invoice for this payment";
    $("#upload-submit").textContent = "Upload";
    return;
  }
  $("#upload-drop-name").textContent = n ? "Add more photos or PDFs" : "Choose photos or PDFs";
  $("#upload-drop-hint").textContent = n
    ? `${n} ${upWord()}${n > 1 ? "s" : ""} below`
    : "Tap to take a photo or pick files: several at once is fine";
  const todo = upRows.filter((r) => r.status !== "done").length;
  $("#upload-submit").textContent = todo > 1 ? `Upload ${todo}` : "Upload";
}

// One note per kind on a row ("ai", "dup", "shot", "status"), replaced when it changes.
function rowNote(row, kind, content, cls = "") {
  row.notes[kind] = content ? { content, cls } : null;
  row.notesEl.replaceChildren(...Object.values(row.notes).filter(Boolean).map((n) =>
    h("p", { class: `up-note ${n.cls}` }, n.content)));
}

function addFiles(files) {
  if (uploadFor) {  // one invoice per payment: a new pick replaces the last
    files = files.slice(0, 1);
    if (files.length) upRows.filter((r) => r.status !== "done").forEach(removeRow);
  }
  for (const file of files) {
    if (upRows.some((r) => r.file.name === file.name && r.file.size === file.size && r.status !== "done")) {
      uploadMsg(`${file.name} is already in the list.`, "bad");
      continue;
    }
    const row = { id: ++upSeq, file, status: "new", notes: {}, ai: null, aiFilled: { amount: "", remarks: "" } };
    const thumb = h("span", { class: "up-thumb", "aria-hidden": "true" });
    if (/^image\/(jpeg|png|gif|webp)$/.test(file.type)) {
      row.url = URL.createObjectURL(file);
      thumb.append(h("img", { src: row.url, alt: "" }));
    } else thumb.innerHTML = DROP_ICON;
    row.amountEl = h("input", { type: "text", inputmode: "decimal", autocomplete: "off", placeholder: "Amount incl. VAT (€)",
      "aria-label": `Amount of ${file.name}`, oninput: () => { rowNote(row, "status", null); checkDuplicate(row); } });
    row.remarksEl = h("input", { type: "text", maxlength: 250, placeholder: "Note for your accountant (optional)", "aria-label": `Note for ${file.name}` });
    if (uploadFor) {
      row.match = uploadFor.line;
      row.pay = uploadFor;
      row.amountEl.value = showAmount(Math.abs(uploadFor.amount));
      row.remarksEl.value = `Paid ${fmtDate(uploadFor.date)} · ${uploadFor.text}`.slice(0, 250);
    }
    row.notesEl = h("div", { class: "up-notes" });
    row.el = h("div", { class: "up-row" }, thumb,
      h("div", { class: "up-main" },
        h("div", { class: "up-top" },
          h("span", { class: "up-name" }, h("b", {}, file.name), h("small", {}, fileSize(file.size))),
          h("button", { type: "button", class: "ghost drawer-x", "aria-label": `Remove ${file.name}`, onclick: () => removeRow(row) }, "✕")),
        h("div", { class: "up-fields" }, row.amountEl, row.remarksEl),
        row.notesEl));
    upRows.push(row);
    $("#upload-list").append(row.el);
    if (row.url) checkScreenshot(row);
    queueAi(row);
  }
  updateDrop();
}
function removeRow(row) {
  if (row.url) URL.revokeObjectURL(row.url);
  row.el.remove();
  upRows = upRows.filter((r) => r !== row);
  updateDrop();
}
const fileInput = $("#upload-form").file;
fileInput.addEventListener("change", () => { addFiles([...fileInput.files]); fileInput.value = ""; uploadMsg(null); });
for (const [ev, on] of [["dragenter", true], ["dragover", true], ["dragleave", false], ["drop", false]]) {
  $("#upload-drop").addEventListener(ev, () => $("#upload-drop").classList.toggle("over", on));
}

// Phone screenshots are PNGs about twice as tall as wide; photos of receipts are JPEG or HEIC.
function checkScreenshot(row) {
  if (row.file.type !== "image/png") return;
  const img = new Image();
  img.onload = () => {
    const tall = Math.max(img.naturalWidth, img.naturalHeight) / Math.min(img.naturalWidth, img.naturalHeight);
    const screen = Math.round(Math.min(window.screen.width, window.screen.height) * devicePixelRatio) === Math.min(img.naturalWidth, img.naturalHeight);
    if (tall >= 1.85 || screen) rowNote(row, "shot", "This looks like a screenshot, not a photo of a receipt: is it the right file?", "warn");
  };
  img.src = row.url;
}

// A receipt with the same amount already in the books (and the same supplier or a date close by).
async function kindDocs(year) {
  if (!knownDocs[year]) knownDocs[year] = api(`/api/${state.admin}/invoices?year=${year}`).then((d) => d.invoices).catch(() => []);
  const kind = uploadKind();
  return (await knownDocs[year]).filter((r) => r.kind === kind);
}
const firstWord = (s) => ((s || "").toLowerCase().match(/[a-z0-9]{3,}/) || [""])[0];
async function checkDuplicate(row) {
  const amount = parseAmount(row.amountEl.value);
  const seq = (row.dupSeq = (row.dupSeq || 0) + 1);
  if (!(amount > 0)) { rowNote(row, "dup", null); return; }
  const day = row.ai?.date || "";
  const year = Number((day || new Date().toISOString()).slice(0, 4));
  const docs = [...(await kindDocs(year)), ...(new Date().getMonth() < 2 || day.slice(5, 7) <= "02" ? await kindDocs(year - 1) : [])];
  if (seq !== row.dupSeq) return; // the amount changed meanwhile
  const days = (a, b) => Math.abs((new Date(a) - new Date(b)) / 864e5);
  const supplier = firstWord(row.ai?.supplier);
  const match = docs.find((d) => Math.abs(Math.abs(d.amount) - amount) < 0.005
    && ((supplier && firstWord(d.contact) === supplier) || (day ? days(d.date, day) <= 7 : days(d.date, new Date()) <= 60)));
  rowNote(row, "dup", match ? [
    `Possibly already in your books: ${match.contact || match.reference || `a${upWord() === "invoice" ? "n" : ""} ${upWord()}`}, ${fmtDate(match.date)} (${money(match.amount)}). `,
    docLink(match),
  ] : null, "warn");
}

// The file's bytes, read once: a File only points at the disk, and Chrome drops the request when
// the file changes or goes away after it was picked (a download still finishing, a cloud folder).
async function fileBlob(row) {
  if (!row.blob) {
    try { row.blob = new Blob([await row.file.arrayBuffer()], { type: row.file.type }); }
    catch { throw new Error("the file could not be read: remove it and add it again"); }
  }
  return row.blob;
}

// AI help: read the receipts one by one, filling only what is empty or still the AI's own.
const aiQueue = [];
let aiBusy = false;
function queueAi(row) {
  if (!me.ai || row.status !== "new" || row.ai) return;
  row.status = "reading";
  rowNote(row, "ai", `Reading the ${upWord()} with AI…`);
  aiQueue.push(row);
  runAi();
}
async function runAi() {
  if (aiBusy) return;
  aiBusy = true;
  while (aiQueue.length) {
    const row = aiQueue.shift();
    if (!upRows.includes(row)) continue;
    try {
      const body = new FormData();
      const kind = uploadKind();
      body.append("file", await fileBlob(row), row.file.name);
      body.append("kind", kind);
      const r = await api("/api/ai/receipt", { method: "POST", body, retry: true });
      if (kind !== uploadKind()) {  // switched meanwhile: read it again as the other kind
        if (row.status === "reading") { row.status = "new"; queueAi(row); }
        continue;
      }
      row.ai = r;
      if (!r.isInvoice) {
        rowNote(row, "ai", "This does not look like an invoice or receipt. Fill in the amount yourself.", "bad");
      } else {
        if (r.total != null && r.currency === "EUR" && (!row.amountEl.value || row.amountEl.value === row.aiFilled.amount)) {
          row.amountEl.value = row.aiFilled.amount = showAmount(r.total);
        }
        if (r.remarks && (!row.remarksEl.value || row.remarksEl.value === row.aiFilled.remarks)) {
          row.remarksEl.value = row.aiFilled.remarks = r.remarks;
        }
        const vat = r.vat != null ? `, VAT ${money(r.vat)}` : "";
        const total = r.total != null ? `${r.currency === "EUR" ? money(r.total) : `${r.total} ${r.currency}`}${vat}` : "no total found";
        const payAmount = row.match ? parseAmount(row.amountEl.value) : null;
        const differs = payAmount && r.total != null && r.currency === "EUR" && Math.abs(r.total - payAmount) >= 0.01;
        const check = differs ? `The payment was ${money(payAmount)}: is this the right invoice?`
          : r.confidence === "high" ? "Check before uploading." : "Not sure about the amount: check it.";
        rowNote(row, "ai", `${differs ? "AI read" : "Filled in by AI"}: ${r.supplier || (kind === "sales" ? "unknown customer" : "unknown supplier")} · ${total}. ${check}`,
          r.currency !== "EUR" || r.total == null ? "bad" : differs ? "warn" : "");
      }
      checkDuplicate(row);
    } catch (e) {
      rowNote(row, "ai", `AI could not read it: ${e.message}`, "bad");
    }
    if (row.status === "reading") row.status = "new";
  }
  aiBusy = false;
}

// "12,50", "12.50", "1.234,56" and "1 234,56" all mean the same amount: a comma is the decimal
// separator here (Belgium), so with one present, dots and spaces only group thousands.
function parseAmount(text) {
  let t = String(text).replace(/[\s€]/g, "");
  if (t.includes(",")) t = t.replace(/\./g, "").replace(",", ".");
  return /^\d+(\.\d{1,2})?$/.test(t) ? Number(t) : NaN;
}
const showAmount = (v) => v.toFixed(2).replace(".", ",");

$("#upload-form").onsubmit = async (ev) => {
  ev.preventDefault();
  uploadMsg(null);
  const todo = upRows.filter((r) => r.status !== "done");
  if (!todo.length) { uploadMsg("Choose a photo or PDF first.", "bad"); return; }
  const bad = todo.filter((r) => !(parseAmount(r.amountEl.value) > 0));
  bad.forEach((r) => rowNote(r, "status", "Enter the amount as a number, like 12,50", "bad"));
  if (bad.length) { bad[0].amountEl.focus(); return; }
  const btn = $("#upload-submit");
  btn.disabled = true;
  let done = 0;
  for (const row of todo) {
    btn.textContent = todo.length > 1 ? `Uploading ${done + 1} of ${todo.length}…` : "Uploading…";
    rowNote(row, "status", "Uploading…");
    const body = new FormData();
    try { body.append("file", await fileBlob(row), row.file.name); }
    catch (e) { rowNote(row, "status", e.message, "bad"); continue; }
    body.append("amount", parseAmount(row.amountEl.value).toFixed(2));
    body.append("kind", uploadKind());
    if (uploadKind() === "purchase") body.append("paymentMethod", $("#upload-method").value);
    body.append("remarks", row.remarksEl.value);
    if (row.match) {
      body.append("match", row.match);
      body.append("matchDay", row.pay.date);
      body.append("matchAmount", row.pay.amount);
      body.append("matchText", row.pay.text);
    }
    try {
      const res = await api(`/api/${state.admin}/upload`, { method: "POST", body });
      uploaded = true;
      row.status = "done";
      row.el.classList.add("done");
      row.amountEl.disabled = row.remarksEl.disabled = true;
      rowNote(row, "status", `Uploaded to Yuki as ${res.fileName} ✓`, "ok");
      done++;
    } catch (e) {
      rowNote(row, "status", e.message, "bad");
    }
  }
  btn.disabled = false;
  updateDrop();
  if (done) {
    state.pnl = state.bank = state.invoices = state.vat = state.rc = state.checks = state.mine = null;
    for (const y of Object.keys(knownDocs)) delete knownDocs[y];
  }
  const failed = todo.length - done;
  uploadMsg(failed ? `${done} uploaded, ${failed} not: see the red notes.` : `Uploaded ${done} ${upWord()}${done > 1 ? "s" : ""} to Yuki.`,
    failed ? "bad" : "ok");
};

// ---- who is looking: demo company or their own books ----------------------
let me = { mode: "demo", signedIn: false, write: false };
const connDlg = $("#conn");
const connMsg = (text, cls) => {
  const m = $("#conn-msg");
  m.hidden = !text;
  m.className = cls || "";
  m.textContent = text || "";
};
// The login page must open in the whole window, not inside the site's iframe.
const login = () => { (window.top || window).location.href = me.loginUrl; };

function renderMe() {
  const banner = $("#banner");
  banner.replaceChildren();
  banner.hidden = me.mode !== "demo";
  if (me.mode === "demo") {
    const platforms = (me.exactRegions || []).length ? "Yuki or Exact Online" : "your Yuki";
    const text = me.signedIn
      ? `This is a demo company with made-up numbers. Connect ${platforms} to see your own books here.`
      : `This is a demo company with made-up numbers. Log in and connect ${platforms} to see your own company.`;
    banner.append(
      h("span", { class: "banner-tag" }, "Demo"),
      h("p", {}, text),
      me.signedIn
        ? h("button", { class: "primary", onclick: openConn }, "Connect your books")
        : h("button", { class: "primary", onclick: login }, "Log in"));
  }
  $("#conn-open").hidden = !me.signedIn;
  $("#upload-open").hidden = !me.canUpload;
  $("#ask-open").hidden = !me.ai;
  // Connected: a sliders icon; not yet: the word, so it's clear what to do.
  const gear = me.mode === "connected";
  $("#conn-open").classList.toggle("icon", gear);
  $("#conn-open").title = gear ? "Settings" : "Connect your books";
  $("#conn-open").setAttribute("aria-label", gear ? "Settings" : "Connect");
  if (gear) $("#conn-open").innerHTML = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/></svg>';
  else $("#conn-open").textContent = "Connect";
}

const ACCESS = { yuki: (w) => (w ? "Read and upload" : "Read only"), exact: () => "Read only" };
const REGIONS = { be: "Belgium", nl: "Netherlands" };

function pickPlatform() {
  const exact = $("#conn-form").platform.value === "exact";
  $("#conn-yuki").hidden = exact;
  $("#conn-exact").hidden = !exact;
  $("#conn-key").required = !exact;
  const none = exact && !(me.exactRegions || []).length;
  $("#conn-exact-none").hidden = !none;
  $("#conn-submit").textContent = exact ? "Sign in with Exact Online" : "Connect";
  $("#conn-submit").disabled = !me.canConnect || none;
}
$$("#conn-form input[name=platform]").forEach((r) => (r.onchange = pickPlatform));

function openConn() {
  const connected = me.mode === "connected";
  $("#conn-form").reset();
  connMsg(connected || me.canConnect ? null : "Connecting is not available yet: the server has no key for storing secrets safely.", "bad");
  $("#conn-title").textContent = connected ? "Settings" : "Connect your books";
  $("#conn-status").hidden = !connected;
  $("#conn-status").textContent = connected
    ? `Connected to ${me.company || me.platformName}: ${me.platformName}, ${(ACCESS[me.platform] || ACCESS.exact)(me.write).toLowerCase()}. To use other books, disconnect first.`
    : "";
  $("#conn-fields").hidden = connected;
  $("#conn-ai").hidden = !connected || !me.aiConfigured;
  $("#conn-ai-on").checked = !!me.ai;
  $("#conn-chart").hidden = !(connected && me.region === "nl");
  $("#conn-delete").hidden = !connected;
  $("#conn-refresh").hidden = !connected;
  $("#conn-refresh").title = `Read your books again from ${me.platformName}`;
  $("#conn-submit").hidden = connected;
  $("#conn-cancel").textContent = connected ? "Close" : "Cancel";
  const sel = $("#conn-exact-region");
  sel.replaceChildren(...(me.exactRegions || []).map((r) => new Option(REGIONS[r] || r, r)));
  // Exact Online is only offered once its app registration is set on the server.
  $("#conn-platforms").hidden = !(me.exactRegions || []).length;
  if (!connected) pickPlatform();
  $("#conn-mine").hidden = true;
  if (me.signedIn) showMineCounts();
  connDlg.showModal();
}
// Settings: what you added for these books (links, ways of paying, drops, VATs, answers), and clearing it.
async function showMineCounts() {
  try {
    const c = await api(`/api/${state.admin}/user-layer/counts`);
    const parts = [[c.links, "payment linked", "payments linked"], [c.paid, "invoice paid another way", "invoices paid another way"],
      [c.private, "private bank payment", "private bank payments"], [c.dropped, "invoice dropped", "invoices dropped"],
      [c.currency, "invoice in the wrong currency", "invoices in the wrong currency"],
      [c.vat, "VAT amount", "VAT amounts"], [c.answers, "answer on Checks", "answers on Checks"]]
      .filter(([n]) => n).map(([n, one, many]) => `${n} ${n === 1 ? one : many}`);
    $("#conn-mine").hidden = false;
    $("#conn-mine-text").textContent = parts.length ? `${parts.join(" · ")}. Kept for you on every device until the books have it.`
      : "Nothing yet. Links, ways of paying and answers you give here show up in your numbers until the books have them.";
    $("#conn-mine-clear").hidden = !parts.length;
  } catch { /* Settings work without it */ }
}
$("#conn-mine-clear").onclick = () => guarded(async () => {
  if (!confirm("Clear everything you added for these books? Your links, ways of paying, private bank payments, dropped invoices, "
    + "VAT amounts and answers are forgotten. Nothing changes in your books, and this can't be undone.")) return;
  await api(`/api/${state.admin}/user-layer`, { method: "DELETE" });
  state.checks = null;
  await linksChanged(null);
  await showMineCounts();
});
$("#conn-open").onclick = openConn;
$("#conn-ai-on").onchange = async (ev) => {
  const on = ev.target.checked;
  try {
    await api("/api/connection/ai", jsonBody("PUT", { on }));
    me.ai = on;
    connMsg(on ? "AI help is on." : "AI help is off: nothing is sent to OpenAI.", "ok");
    renderMe();
    if (state.tab === "bank" && state.bank) renderBank();
  } catch (e) {
    ev.target.checked = !on;
    connMsg(e.message, "bad");
  }
};
$("#conn-cancel").onclick = () => connDlg.close();

async function reloadAll() {
  me = await api("/api/me");
  state.admin = null;
  await start();
}

const jsonBody = (method, data) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
$("#conn-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const form = new FormData(ev.target);
  const btn = $("#conn-submit");
  btn.disabled = true;
  try {
    if (form.get("platform") === "exact") {
      connMsg("Opening Exact Online…");
      const { url } = await api("/api/exact/start", jsonBody("POST", { region: form.get("exactRegion") }));
      // Exact Online's sign-in page must fill the whole window, not the site's iframe.
      (window.top || window).location.href = url;
      return;
    }
    connMsg("Checking the key with Yuki…");
    const write = form.get("write") === "1";
    const key = String(form.get("accessKey") || "").trim();
    await api("/api/connection", jsonBody("POST", { accessKey: key, region: form.get("region"), write }));
    connDlg.close();
    await reloadAll();
  } catch (e) {
    connMsg(e.message, "bad");
  } finally {
    btn.disabled = false;
  }
};
$("#conn-delete").onclick = async () => {
  if (!confirm(`Disconnect ${me.platformName}? What is stored is deleted and you see the demo company again.`)) return;
  try {
    await api("/api/connection", { method: "DELETE" });
    connDlg.close();
    await reloadAll();
  } catch (e) { connMsg(e.message, "bad"); }
};

// ---- ask about the books (AI) --------------------------------------------------
// Conversations are saved in this browser only (localStorage), never on the server: per
// signed-in user and company. The server gets the last few messages with each question.
const askDlg = $("#ask");
const ASK_KEEP = 50;
const ASK_EXAMPLES = [
  "Why is my result different from last year?",
  "What are my biggest expenses this year?",
  "Which invoices are still unpaid?",
];
let askConv = null; // {id, title, updated, year, messages: [{role, content}]}

const askKey = () => `lfd-ask:${me.email || me.mode}:${state.admin}`;
function askLoad() {
  try { return JSON.parse(storeGet(askKey()) || "[]"); } catch { return []; }
}
function askStore(list) { storeSet(askKey(), JSON.stringify(list.slice(0, ASK_KEEP))); }
function askSave() {
  if (!askConv || !askConv.messages.length) return;
  askConv.updated = new Date().toISOString();
  askStore([askConv, ...askLoad().filter((c) => c.id !== askConv.id)]);
}

function askLine(cls, text) {
  const el = h("div", { class: cls }, text);
  $("#ask-log").append(el);
  el.scrollIntoView({ block: "nearest" });
  return el;
}
function askRender() {
  const log = $("#ask-log");
  if (!askConv || !askConv.messages.length) {
    log.replaceChildren(h("div", { class: "ask-empty" },
      h("p", {}, "Ask anything about your figures. For example:"),
      ASK_EXAMPLES.map((q) => h("button", { type: "button", class: "ask-example", onclick: () => askSend(q) }, q))));
    return;
  }
  log.replaceChildren(...askConv.messages.map((m) => h("div", { class: m.role === "user" ? "q" : "a" }, m.content)));
  log.lastElementChild?.scrollIntoView({ block: "nearest" });
}
function askShowSaved(on) {
  $("#ask-saved-btn").setAttribute("aria-pressed", String(on));
  $("#ask-saved").hidden = !on;
  $("#ask-log").hidden = on;
  $("#ask-form").hidden = on;
  if (on) renderAskSaved();
}
function renderAskSaved() {
  const list = askLoad();
  const box = $("#ask-saved");
  if (!list.length) { box.replaceChildren(h("p", { class: "empty" }, "No saved conversations yet.")); return; }
  box.replaceChildren(
    h("p", { class: "muted small" }, "Saved in this browser only: the server never keeps them."),
    ...list.map((c) => h("div", { class: "ask-item" },
      h("button", { type: "button", class: "ask-open-conv", onclick: () => { askConv = c; askShowSaved(false); askRender(); $("#ask-q").focus(); } },
        h("b", {}, c.title),
        h("small", {}, `${fmtDate(c.updated.slice(0, 10))} · ${c.year} · ${c.messages.length / 2 | 0} ${c.messages.length < 4 ? "question" : "questions"}`)),
      h("button", { type: "button", class: "ghost drawer-x", "aria-label": `Delete “${c.title}”`, title: "Delete",
        onclick: () => {
          askStore(askLoad().filter((x) => x.id !== c.id));
          if (askConv?.id === c.id) askConv = null;
          renderAskSaved();
        } }, "✕"))),
    h("button", { type: "button", class: "ghost ask-clear-all", onclick: () => {
      if (!confirm("Delete all saved conversations in this browser?")) return;
      askStore([]); askConv = null; renderAskSaved();
    } }, "Delete all"));
}

async function askSend(q) {
  q = q.trim();
  if (!q) return;
  if (!askConv || !askConv.messages.length) {
    askConv = { id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`,
      title: q.length > 80 ? `${q.slice(0, 79)}…` : q, year: state.year, messages: [] };
    $("#ask-log").replaceChildren();
  }
  const conv = askConv;
  $("#ask-q").value = "";
  askLine("q", q);
  const wait = askLine("a muted", "Thinking…");
  const btn = $("#ask-send");
  btn.disabled = true;
  try {
    const history = conv.messages.slice(-6);
    const res = await api(`/api/${state.admin}/ai/ask`, jsonBody("POST", { question: q, year: state.year, history }));
    conv.messages.push({ role: "user", content: q }, { role: "assistant", content: res.answer });
    if (askConv === conv) { wait.textContent = res.answer; wait.className = "a"; }
    const keep = askConv; askConv = conv; askSave(); askConv = keep;
  } catch (e) {
    wait.textContent = e.message;
    wait.className = "a bad";
  } finally {
    btn.disabled = false;
    $("#ask-q").focus();
  }
}

$("#ask-open").onclick = () => {
  askShowSaved(false);
  askRender();
  askDlg.showModal();
  $("#ask-q").focus();
};
$("#ask-close").onclick = () => askDlg.close();
askDlg.addEventListener("click", (ev) => { if (ev.target === askDlg) askDlg.close(); });
$("#ask-new").onclick = () => { askConv = null; askShowSaved(false); askRender(); $("#ask-q").focus(); };
$("#ask-saved-btn").onclick = () => askShowSaved($("#ask-saved").hidden);
$("#ask-form").onsubmit = (ev) => { ev.preventDefault(); askSend($("#ask-q").value); };

// ---- Dutch chart of accounts: a role per account ---------------------------------
const chartDlg = $("#chart");
let chartData = null;
const chartMsg = (text, cls) => { const m = $("#chart-msg"); m.hidden = !text; m.className = cls || ""; m.textContent = text || ""; };
function renderChart() {
  const roles = Object.entries(chartData.roles);
  const head = h("tr", {}, h("th", {}, "Account"), h("th", {}, "Role"));
  const body = h("tbody", {}, chartData.accounts.map((a) => h("tr", {},
    h("td", {}, `${a.code} ${a.name}`),
    h("td", {}, h("select", { "data-code": a.code },
      h("option", { value: "" }, "—"),
      roles.map(([k, label]) => h("option", { value: k, selected: a.role === k ? "selected" : null }, label)))))));
  $("#chart-table").replaceChildren(h("table", {}, h("thead", {}, head), body));
  $("#chart-delete").hidden = !chartData.mapped;
  $("#chart-propose").hidden = !me.ai;
}
$("#conn-chart").onclick = () => guarded(async () => {
  connDlg.close();
  chartMsg("Loading your accounts…");
  $("#chart-table").replaceChildren();
  chartDlg.showModal();
  try {
    chartData = await api(`/api/${state.admin}/chart`);
    chartMsg(chartData.mapped
      ? (chartData.unmapped ? `${chartData.unmapped} new account(s) have no role yet.` : null)
      : "No mapping yet: let AI propose one, or choose the roles yourself.");
    renderChart();
  } catch (e) { chartMsg(e.message, "bad"); }
});
$("#chart-close").onclick = () => chartDlg.close();
$("#chart-propose").onclick = async () => {
  const btn = $("#chart-propose");
  btn.disabled = true;
  chartMsg("AI is proposing a role for each account… This can take a minute.");
  try {
    const res = await api(`/api/${state.admin}/ai/chart`, { method: "POST" });
    chartData.accounts = res.accounts;
    renderChart();
    chartMsg("Proposed by AI: check the roles, then save.");
  } catch (e) { chartMsg(e.message, "bad"); }
  finally { btn.disabled = false; }
};
const resetData = () => { state.pnl = state.bank = state.invoices = state.vat = state.rc = state.checks = state.bankAi = state.checkAi = state.mine = null; };
$("#chart-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const mapping = Object.fromEntries($$("#chart-table select").filter((s) => s.value).map((s) => [s.dataset.code, s.value]));
  try {
    const res = await api(`/api/${state.admin}/chart`, jsonBody("PUT", { mapping }));
    chartDlg.close();
    resetData();
    showTab(state.tab);
    showError(null);
    chartMsg(`${res.mapped} accounts saved.`);
  } catch (e) { chartMsg(e.message, "bad"); }
};
$("#chart-delete").onclick = async () => {
  if (!confirm("Remove the mapping? The reports read your account numbers as Belgian ones again.")) return;
  try {
    await api(`/api/${state.admin}/chart`, { method: "DELETE" });
    chartDlg.close();
    resetData();
    showTab(state.tab);
  } catch (e) { chartMsg(e.message, "bad"); }
};

// ---- boot ----------------------------------------------------------------
async function start() {
  await guarded(async () => {
    renderMe();
    const cfg = await api("/api/config");
    const admins = await api("/api/administrations");
    if (!admins.length) throw new Error("No companies found in your books.");
    const pickAdmin = (id) => {
      const a = admins.find((x) => x.id === id) || admins[0];
      state.admin = a.id;
      storeSet("admin", a.id);
      $("#company").textContent = a.name;
      const now = new Date().getFullYear();
      state.years = Array.from({ length: now - a.startYear + 1 }, (_, i) => now - i);
      state.pnl = state.bank = state.invoices = state.vat = state.rc = state.checks = state.mine = null;
      renderYears();
    };
    const sel = $("#admin");
    sel.replaceChildren();
    sel.hidden = admins.length < 2;
    if (admins.length > 1) {
      admins.forEach((a) => sel.add(new Option(a.name, a.id)));
      sel.onchange = () => { pickAdmin(sel.value); showTab(state.tab); };
    }
    pickAdmin([state.admin, cfg.defaultAdministrationId].find((id) => admins.some((a) => a.id === id)));
    sel.value = state.admin;
    const openRc = location.hash === "#rc";
    showTab(state.tab);
    if (openRc) $("#b-rc-tile").click();
  });
}

(async function boot() {
  try { me = await api("/api/me"); } catch (e) { showError(e); }
  const failed = location.hash === "#connect-failed";
  if (failed) history.replaceState(null, "", location.pathname + location.search);
  await start();
  if (failed) showError(new Error("Connecting was cancelled or failed. Try again from Connect."));
})();

// ---- phones: room for the site's top bar ---------------------------------------
// Inside learnfromdata.ai the site's top bar moves away with the content while you scroll down (its
// lib/topbar.ts watches this page's scrolling). Told that this app keeps its own bottom in sight
// (the hello), the site keeps the frame the whole screen tall, so a scroll is never cut short by
// a resize. While the bar shows, the frame's bottom --chrome pixels are under the screen's edge:
// style.css keeps the floating button, drawers and dialogs above that.
(() => {
  const root = document.documentElement;
  if (!root.classList.contains("lfd-embed")) return;
  const narrow = matchMedia("(max-width: 900px)");
  let bar = 0;
  let visible = 0; // how much of the site's bar shows: that much of this frame's bottom is off screen
  const gap = () => root.style.setProperty("--chrome", `${narrow.matches ? visible : 0}px`);
  addEventListener("message", (e) => {
    if (e.origin !== location.origin || !e.data || e.data.type !== "lfd-chrome-h") return;
    bar = e.data.height || 0;
    visible = Math.max(0, Math.min(bar, e.data.visible ?? bar));
    root.style.setProperty("--chrome-h", `${bar}px`);
    gap();
  });
  narrow.addEventListener("change", gap);
  window.parent.postMessage({ type: "lfd-chrome" }, location.origin); // hello
})();
