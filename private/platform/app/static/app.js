// App Monitoring: usage and cost of all apps (default) or one (?app=<slug>), over 24 hours, 7 or 30 days.
// ?view=hosting (default): Railway, and Google Cloud's non-AI services. ?view=storage: Cloudflare R2. ?view=ai: AI models, OpenAI
// (each app's own record) and Google's AI services (Gemini, Vertex AI, speech, ...). A provider an
// app does not use is left out. Every amount is in euros (dollars at the ECB's daily rate).
const params = new URLSearchParams(location.search);
const ONLY = params.get("app");
// Old view names (railway, openai, google) still land on their tab.
const VIEW = { ai: "ai", openai: "ai", storage: "storage", cloudflare: "storage", status: "status" }[params.get("view")] || "hosting";
const VIEW_LABEL = { ai: "AI models", storage: "Storage", status: "Status" }[VIEW] || "Hosting";
const SERIES = ["CPU_USAGE", "MEMORY_USAGE_GB", "DISK_USAGE_GB", "NETWORK_TX_GB"];
const SERVICE_COLORS = ["#c9962f", "#d0574b", "#5f9e6e", "#6f95c4", "#a77bc2", "#c27b4f", "#4fa3a5", "#9a8f5a", "#b5667f", "#7c8a99"];
// Chart.js is fetched from here, alongside the data: placeholders and data requests need not wait
// for it, drawing the charts does. Status draws none, so it never fetches it: on a phone the page
// (and the site page around its frame) is done loading that much sooner.
const chartReady = VIEW === "status"
  ? new Promise(() => {})
  : new Promise((r) => {
    const s = document.createElement("script");
    s.src = "static/chart.umd.min.js";
    s.onload = s.onerror = r;
    document.head.append(s);
  });
const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};
// Euros per dollar, from the server (ECB reference rate); every response carries it.
let fx = { eurPerUsd: 0.92, date: null, source: "fallback" };
const takeFx = (body) => {
  if (body && body.fx && body.fx.eurPerUsd) fx = body.fx;
  const note = $("#fx-note");
  const day = fx.date ? new Date(`${fx.date}T00:00:00Z`).toLocaleDateString([], { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" }) : "";
  note.textContent = fx.source === "ECB"
    ? `Amounts in dollars (Railway, OpenAI) are shown in euros at the ECB's reference rate of ${day}: $1 = €${fx.eurPerUsd.toFixed(4)}.`
    : `Amounts in dollars (Railway, OpenAI) are shown in euros at an approximate rate ($1 = €${fx.eurPerUsd.toFixed(2)}); the ECB's rate could not be read.`;
  note.hidden = false;
};
const eur = (v) => {
  if (v == null) return "–";
  const a = Math.abs(v);
  return `${v < 0 ? "−" : ""}€${a.toFixed(a && a < 0.1 ? 3 : a < 100 ? 2 : 0)}`;
};
const usdToEur = (v) => (v == null ? null : v * fx.eurPerUsd);
const money = (usd) => eur(usdToEur(usd));
const num = (v, d = 2) => (v == null || Number.isNaN(v) ? "–" : v.toFixed(d));
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

let range = localStorage.getItem("lfd-usage-range") || "7d";
let data = null;
let llm = null;
const charts = {};

// Until a provider's data is in: a pulsing placeholder just before its section, laid out like it
// (tiles, cost bars, charts, table) and as tall as that section was last time (per tab and app),
// so the page keeps its length while it loads and nothing jumps under a scrolling finger.
const PH_KEY = `lfd-usage-h:${VIEW}:${ONLY || "all"}`;
const phSizes = (() => {
  try {
    return JSON.parse(localStorage.getItem(PH_KEY)) || {};
  } catch {
    return {};
  }
})();
const PH_SHAPE = {
  railway: { tiles: ONLY ? 4 : 5, bars: 6, charts: 4 },
  cloudflare: { tiles: 4, bars: 0, charts: 3 },
  llm: { tiles: 4, bars: 0, charts: 1 },
  google: { tiles: 4, bars: 0, charts: 1 },
  status: { tiles: 0, bars: 0, charts: 0 },
};
function placeholder(id) {
  const shape = PH_SHAPE[id];
  const text = (tag, width) => {
    const n = el(tag, "skel-text", "\u00a0");
    if (width) n.style.width = width;
    return n;
  };
  const panelHead = () => {
    const h = el("div", "panel-head");
    h.append(text("h2", "30%"));
    return h;
  };
  const tile = () => {
    const k = el("div", "kpi");
    k.append(el("p", "kpi-label", "\u00a0"), el("p", "kpi-value", "\u00a0"), el("p", "kpi-sub", "\u00a0"));
    return k;
  };
  const chart = () => {
    const p = el("div", "panel");
    p.append(panelHead(), el("div", "chart"));
    return p;
  };
  const ph = el("section", "ph");
  ph.id = `ph-${id}`;
  ph.setAttribute("aria-hidden", "true");
  const head = el("div", "provider-head");
  head.append(text("h2", "120px"));
  const kpis = el("section", "kpis");
  kpis.append(...Array.from({ length: shape.tiles }, tile));
  ph.append(head, kpis);
  if (shape.bars) {
    const costs = el("section", "panel");
    costs.append(panelHead());
    for (let i = 0; i < shape.bars; i++) {
      const row = el("div", "cost-row");
      row.append(text("span"), el("div", "cost-track"), text("span"));
      costs.append(row);
    }
    ph.append(costs);
  }
  const grid = el("section", shape.charts > 1 ? "charts" : "");
  grid.append(...Array.from({ length: shape.charts }, chart));
  const table = el("section", "panel");
  const t = el("table");
  for (let i = 0; i < 9; i++) {
    const tr = el("tr");
    const c = el(i ? "td" : "th");
    c.append(text("span"));
    tr.append(c);
    t.append(tr);
  }
  const wrap = el("div", "table-wrap");
  wrap.append(t);
  table.append(panelHead(), wrap);
  ph.append(grid, table);
  if (phSizes[id]) {
    ph.style.height = `${phSizes[id]}px`;
    ph.style.overflow = "hidden";
  }
  $(`#${id}`).before(ph);
}
// Hosting, Storage and AI models: the provider's own section at once, its titles, tile labels,
// chart frames and table heads in place and the figures pulsing until they come; the data fills
// it in where it stands. (Status draws its own matrix of placeholders.) A provider that was not
// shown last time (an app without it) waits instead of appearing and going.
const PREFILL = {
  railway: {
    tiles: ONLY ? ["Cost so far", "Projected", "Memory now", "Volumes"] : ["Billed so far", "Apps so far", "Projected", "Memory now", "Volumes"],
    kpis: "#kpis", table: "#table", bars: "#costs",
    heads: ["Service", "Environment", "CPU avg", "Memory avg", "Memory peak", "Volume", "Cost so far"],
  },
  cloudflare: {
    tiles: ["Stored", "Class A requests", "Class B requests", "Cost so far"],
    kpis: "#cf-kpis", table: "#cf-table", heads: ["Bucket", "Stored", "Objects", "Class A", "Class B"],
  },
  llm: {
    tiles: ["OpenAI cost", "Per day", "Calls", "Tokens"],
    kpis: "#llm-kpis", table: "#llm-table",
    heads: ["Feature", "Model", "Calls", "Input tokens", "Cached", "Output tokens", "Images", "Audio", "Cost"],
  },
  google: {
    tiles: [VIEW === "ai" ? "Google AI cost" : "Google Cloud cost", "Per day", "Services"],
    kpis: "#g-kpis", table: "#g-table", heads: ["Service", "SKU", "Cost"],
  },
};
function prefill(id) {
  const shape = PREFILL[id];
  const sec = $(`#${id}`);
  const bone = (width) => {
    const n = el("span", "skel-text skel bone", " ");
    n.style.width = width;
    n.style.display = "inline-block";
    return n;
  };
  const tile = (label) => {
    const k = el("div", "kpi bone");
    const v = el("p", "kpi-value");
    v.append(bone("60%"));
    const sub = el("p", "kpi-sub");
    sub.append(bone("75%"));
    k.append(el("p", "kpi-label", label), v, sub);
    return k;
  };
  $(shape.kpis).replaceChildren(...shape.tiles.map(tile));
  const rows = phSizes[`${id}:rows`] || (ONLY ? 3 : 6);
  if (shape.bars) {
    $(shape.bars).replaceChildren(...Array.from({ length: Math.min(rows, 8) }, () => {
      const row = el("div", "cost-row bone");
      row.append(bone("90px"), el("div", "cost-track skel"), bone("70px"));
      return row;
    }));
  }
  const table = $(shape.table);
  const head = el("tr");
  for (const h of shape.heads) head.append(el("th", "", h));
  const thead = el("thead");
  thead.append(head);
  const body = el("tbody", "bone");
  for (let i = 0; i < rows; i++) {
    const tr = el("tr");
    shape.heads.forEach((_, j) => {
      const td = el("td");
      td.append(bone(j ? "48px" : "130px"));
      tr.append(td);
    });
    body.append(tr);
  }
  table.replaceChildren(thead, body);
  for (const c of sec.querySelectorAll(".chart")) c.classList.add("skel", "bone-chart");
  if (id === "google") {
    $("#g-on").hidden = false;
    $("#g-off").hidden = true;
  }
  sec.hidden = false;
}
for (const id of { hosting: ["railway", "google"], storage: ["cloudflare"], ai: ["llm", "google"], status: ["status"] }[VIEW]) {
  if (phSizes[id] === 0) continue;
  if (id === "status") placeholder(id);
  else prefill(id);
}
// A provider is in (or failed): what is still pulsing goes (the figures never came), and whether
// it was shown, and how many rows its table had, are kept for next time.
function settle(id) {
  $(`#ph-${id}`)?.remove();
  const sec = $(`#${id}`);
  for (const n of sec.querySelectorAll(".bone")) n.remove();
  for (const c of sec.querySelectorAll(".bone-chart")) c.classList.remove("skel", "bone-chart");
  // Never filled in (it failed): no empty frames left standing.
  if (id === "railway" && !data) sec.hidden = true;
  if (id === "google" && !gcp) $("#g-on").hidden = true;
  if (id in PREFILL && !$(PREFILL[id].table).tBodies.length) $(PREFILL[id].table).replaceChildren();
  phSizes[id] = sec.hidden ? 0 : sec.offsetHeight;
  const tbody = id in PREFILL ? $(PREFILL[id].table).tBodies[0] : null;
  if (tbody && tbody.rows.length) phSizes[`${id}:rows`] = tbody.rows.length;
  try {
    localStorage.setItem(PH_KEY, JSON.stringify(phSizes));
  } catch {
    /* private mode: no memory */
  }
}

// Several providers load at once: the page is "loading" until all are in.
let pending = 0;
const busy = (on) => {
  pending += on ? 1 : -1;
  // Dimmed while a new range loads; not over the placeholders of the first load.
  document.body.classList.toggle("loading", pending > 0 && !document.querySelector(".ph, .bone"));
  if (pending === 0) showEmpty();
};

// The tab's own name; the app's name once any provider has told it.
let appName = null;
function header() {
  $("#kicker").textContent = `${VIEW_LABEL} · ${ONLY ? appName || ONLY : "all apps"}`;
  const what = VIEW === "status" ? "status and releases" : "usage and cost";
  $("#title").textContent = ONLY && appName ? `${appName}: ${what}` : what[0].toUpperCase() + what.slice(1);
}
const learnName = (apps) => {
  const a = ONLY && apps && apps.find((x) => x.slug === ONLY);
  if (a && !appName) {
    appName = a.name;
    header();
  }
};

// No provider shown at all (an app without AI models, say): say so.
function showEmpty() {
  const any = [...document.querySelectorAll(".provider")].some((p) => !p.hidden);
  const empty = $("#empty");
  empty.hidden = any || $("#error").hidden === false;
  empty.textContent = VIEW === "ai"
    ? `${ONLY ? appName || "This app" : "No app"} uses no AI models${ONLY ? "" : " yet"} in this range.`
    : VIEW === "storage"
      ? `${ONLY ? appName || "This app" : "No app"} keeps no media on Cloudflare R2${ONLY ? "" : " yet"}.`
      : VIEW === "status"
        ? "Nothing to show."
        : "Nothing to show in this range.";
}

function load() {
  if (VIEW === "status") return loadStatus();
  if (VIEW === "storage") return loadCloudflare();
  if (VIEW === "hosting") loadRailway();
  else loadLlm();
  loadGoogle();
}

async function loadRailway() {
  $("#error").hidden = true;
  busy(true);
  try {
    const res = await fetch(`api/usage?range=${range}`, { redirect: "manual" });
    if (res.type === "opaqueredirect") {
      (window.top || window).location.reload(); // signed out: the page around us signs in again
      return;
    }
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
    data = body;
    takeFx(body);
    learnName(body.apps);
    $("#railway").hidden = false;
    await chartReady;
    render();
  } catch (err) {
    $("#error").textContent = `Could not load Railway data: ${err.message}`;
    $("#error").hidden = false;
  } finally {
    settle("railway");
    busy(false);
  }
}

// Lines: one per app (all apps) or one per service (one app).
function lines() {
  if (!ONLY) return data.apps.map((a) => ({ label: a.name, color: a.color, series: a.series }));
  const app = data.apps.find((a) => a.slug === ONLY);
  if (!app) return [];
  return app.services.map((s, i) => ({
    label: s.environment && s.environment !== "production" ? `${s.name} (${s.environment})` : s.name,
    color: SERVICE_COLORS[i % SERVICE_COLORS.length],
    series: s.series,
  }));
}

function tickLabel(ts) {
  const d = new Date(ts * 1000);
  return range === "24h"
    ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : d.toLocaleDateString([], { day: "numeric", month: "short" });
}

function drawCharts() {
  const ink = css("--muted"), grid = css("--line");
  for (const m of SERIES) {
    const datasets = lines()
      .filter((l) => l.series[m] && l.series[m].some(([, v]) => v > 0))
      .map((l) => ({
        label: l.label,
        data: l.series[m].map(([x, y]) => ({ x, y })),
        borderColor: l.color,
        backgroundColor: l.color,
        borderWidth: 1.6,
        pointRadius: 0,
        tension: 0.25,
      }));
    // Pin the time axis to the data, or Chart.js rounds it out to a "nice" start well before it.
    const xs = datasets.flatMap((d) => (d.data.length ? [d.data[0].x, d.data[d.data.length - 1].x] : []));
    charts[m]?.destroy();
    charts[m] = new Chart(document.getElementById(`c-${m}`), {
      type: "line",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        interaction: { mode: "index", intersect: false },
        parsing: false,
        scales: {
          x: { type: "linear", min: xs.length ? Math.min(...xs) : undefined, max: xs.length ? Math.max(...xs) : undefined, ticks: { color: ink, maxTicksLimit: 7, callback: tickLabel }, grid: { color: grid } },
          y: { beginAtZero: true, ticks: { color: ink }, grid: { color: grid } },
        },
        plugins: {
          legend: { labels: { color: ink, boxWidth: 10, boxHeight: 10 } },
          tooltip: {
            callbacks: {
              title: (items) => (items.length ? new Date(items[0].parsed.x * 1000).toLocaleString() : ""),
              label: (item) => ` ${item.dataset.label}: ${num(item.parsed.y, 3)}`,
            },
          },
        },
      },
    });
  }
}

const avg = (pts) => (pts.length ? pts.reduce((s, [, v]) => s + v, 0) / pts.length : null);
const peak = (pts) => (pts.length ? Math.max(...pts.map(([, v]) => v)) : null);
const last = (pts) => (pts.length ? pts[pts.length - 1][1] : null);

function kpi(label, value, sub) {
  const box = el("div", "kpi");
  box.append(el("p", "kpi-label", label), el("p", "kpi-value", value));
  if (sub) box.append(el("p", "kpi-sub", sub));
  return box;
}

function render() {
  const apps = ONLY ? data.apps.filter((a) => a.slug === ONLY) : data.apps;
  const app = ONLY ? apps[0] : null;
  const b = data.billing || {};
  const day = (s) => (s ? new Date(s).toLocaleDateString([], { day: "numeric", month: "short" }) : "");
  $("#period").textContent = b.periodStart ? `${day(b.periodStart)} – ${day(b.periodEnd)}` : "";
  $("#updated").textContent = `Updated ${new Date(data.generatedAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;

  const kpis = $("#kpis");
  kpis.replaceChildren();
  const so = apps.reduce((s, a) => s + a.monthCost, 0);
  const proj = apps.reduce((s, a) => s + a.projectedCost, 0);
  // The billing period comes from Railway (it follows the subscription, not the calendar month).
  const since = b.periodStart ? `since ${day(b.periodStart)}` : "this billing period";
  const until = b.periodEnd ? `${day(b.periodStart)} – ${day(b.periodEnd)}` : "the whole billing period";
  $("#billed-note").hidden = Boolean(app);
  if (!app) kpis.append(kpi("Billed so far", money(b.currentUsage), `Railway, ${since}, whole workspace`));
  kpis.append(kpi(app ? "Cost so far" : "Apps so far", money(so), `${since}, estimated`));
  kpis.append(kpi("Projected", money(proj), `billing period ${until}`));
  const svcs = apps.flatMap((a) => a.services);
  const memNow = svcs.reduce((s, x) => s + (last(x.series.MEMORY_USAGE_GB) || 0), 0);
  const vol = svcs.reduce((s, x) => s + (last(x.series.DISK_USAGE_GB) || 0), 0);
  kpis.append(kpi("Memory now", `${num(memNow)} GB`, `${svcs.length} service${svcs.length === 1 ? "" : "s"}`));
  kpis.append(kpi("Volumes", `${num(vol)} GB`, "used now"));

  // cost bars: per app (all apps) or per service (one app)
  const rows = app
    ? app.services.map((s, i) => ({ name: s.environment && s.environment !== "production" ? `${s.name} (${s.environment})` : s.name, color: SERVICE_COLORS[i % SERVICE_COLORS.length], so: s.monthCost, proj: null }))
    : apps.map((a) => ({ name: a.name, color: a.color, so: a.monthCost, proj: a.projectedCost, slug: a.slug }));
  const max = Math.max(0.01, ...rows.map((r) => Math.max(r.so, r.proj || 0)));
  const costs = $("#costs");
  costs.replaceChildren();
  for (const r of rows.sort((x, y) => (y.proj ?? y.so) - (x.proj ?? x.so))) {
    const row = el("div", "cost-row");
    const name = el("span", "cost-name", r.name);
    const track = el("div", "cost-track");
    if (r.proj != null) {
      const p = el("div", "cost-bar cost-proj");
      p.style.width = `${(r.proj / max) * 100}%`;
      p.style.background = r.color;
      track.append(p);
    }
    const s = el("div", "cost-bar");
    s.style.width = `${(r.so / max) * 100}%`;
    s.style.background = r.color;
    track.append(s);
    const val = el("span", "cost-val", r.proj != null ? `${money(r.so)} · ${money(r.proj)} projected` : money(r.so));
    row.append(name, track, val);
    costs.append(row);
  }

  // services table
  $("#table-title").textContent = app ? "Services" : "Apps and services";
  const table = $("#table");
  table.replaceChildren();
  const head = el("tr");
  for (const h of ["Service", "Environment", "CPU avg", "Memory avg", "Memory peak", "Volume", "Cost so far"]) head.append(el("th", "", h));
  table.append(el("thead"));
  table.tHead.append(head);
  const body = el("tbody");
  for (const a of apps) {
    if (!app) {
      const tr = el("tr", "app-row");
      const td = el("td");
      td.colSpan = 6;
      const dot = el("span", "dot");
      dot.style.background = a.color;
      td.append(dot, el("span", "", a.name), el("span", "muted", ` · ${a.project}`));
      tr.append(td, el("td", "num", money(a.monthCost)));
      body.append(tr);
    }
    for (const s of a.services) {
      const tr = el("tr");
      tr.append(
        el("td", "", s.name),
        el("td", "muted", s.environment || "–"),
        el("td", "num", num(avg(s.series.CPU_USAGE), 3)),
        el("td", "num", `${num(avg(s.series.MEMORY_USAGE_GB))} GB`),
        el("td", "num", `${num(peak(s.series.MEMORY_USAGE_GB))} GB`),
        el("td", "num", last(s.series.DISK_USAGE_GB) ? `${num(last(s.series.DISK_USAGE_GB))} GB` : "–"),
        el("td", "num", money(s.monthCost)),
      );
      body.append(tr);
    }
  }
  table.append(body);
  if (data.errors && data.errors.length) {
    $("#error").textContent = `Some projects could not be read: ${data.errors.join("; ")}`;
    $("#error").hidden = false;
  }
  drawCharts();
}

// ---- OpenAI: per app from each app's own record (shared lfd-llm).
async function loadLlm() {
  const section = $("#llm");
  busy(true);
  try {
    const res = await fetch(`api/llm?range=${range}`, { redirect: "manual" });
    if (res.type === "opaqueredirect") {
      (window.top || window).location.reload(); // signed out: the page around us signs in again
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    llm = await res.json();
    takeFx(llm);
    learnName(llm.apps);
    await chartReady;
    renderLlm();
  } catch (err) {
    llm = null;
    section.hidden = false;
    $("#llm-error").textContent = `Could not load OpenAI usage: ${err.message}`;
    $("#llm-error").hidden = false;
  } finally {
    settle("llm");
    busy(false);
  }
}

// ---- Cloudflare R2: each app's media bucket (and its staging twin). The Storage view.
let cf = null;

async function loadCloudflare() {
  busy(true);
  try {
    const res = await fetch(`api/cloudflare?range=${range}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    cf = await res.json();
    takeFx(cf);
    learnName(cf.apps);
    await chartReady;
    renderCloudflare();
  } catch (err) {
    cf = null;
    $("#cloudflare").hidden = false;
    $("#cf-error").textContent = `Could not load Cloudflare: ${err.message}`;
    $("#cf-error").hidden = false;
  } finally {
    settle("cloudflare");
    busy(false);
  }
}

function renderCloudflare() {
  const apps = ONLY ? cf.apps.filter((a) => a.slug === ONLY) : cf.apps;
  const section = $("#cloudflare");
  // Only where it is used: connected, and an app with a bucket.
  section.hidden = !cf.connected || !apps.length;
  if (cf.errors.length) section.hidden = false;
  if (section.hidden) return;
  $("#cf-error").hidden = !cf.errors.length;
  $("#cf-error").textContent = cf.errors.length ? `Cloudflare: ${cf.errors.join("; ")}` : "";
  const gb = (v) => (v == null ? "–" : v < 1 ? `${(v * 1000).toFixed(v * 1000 < 10 ? 1 : 0)} MB` : `${v.toFixed(2)} GB`);
  const sum = (k) => apps.reduce((s, a) => s + a[k], 0) + (!ONLY && cf.other ? cf.other[k] : 0);
  const days = { "24h": "last 24 hours", "7d": "last 7 days", "30d": "last 30 days" }[cf.range];
  const m = cf.month;
  const since = m ? `since ${new Date(`${m.start}T00:00:00Z`).toLocaleDateString([], { day: "numeric", month: "short", timeZone: "UTC" })}` : "";
  const kpis = [
    kpi("Stored", gb(sum("storedGb")), `${int(sum("objects"))} objects`),
    kpi("Class A requests", int(sum("classA")), `uploads and listings, ${days}`),
    kpi("Class B requests", int(sum("classB")), `downloads, ${days}`),
  ];
  if (ONLY && apps[0]) kpis.push(kpi("Cost so far", money(apps[0].monthListCost), `${since}, list price, before the free tier`));
  else if (m) kpis.push(kpi("Cost so far", money(m.cost), `${since}, whole account, after the free tier`));
  $("#cf-kpis").replaceChildren(...kpis);
  $("#cf-range").textContent = days;

  const table = $("#cf-table");
  table.replaceChildren();
  const head = el("tr");
  for (const h of ["Bucket", "Stored", "Objects", "Class A", "Class B"]) head.append(el("th", h === "Bucket" ? "" : "num", h));
  table.append(el("thead"));
  table.tHead.append(head);
  const body = el("tbody");
  const row = (first, u, cls) => {
    const tr = el("tr", cls || "");
    tr.append(first, el("td", "num", gb(u.storedGb)), el("td", "num", int(u.objects)), el("td", "num", int(u.classA)), el("td", "num", int(u.classB)));
    body.append(tr);
  };
  for (const a of apps) {
    if (!ONLY) {
      const td = el("td");
      const dot = el("span", "dot");
      dot.style.background = a.color;
      td.append(dot, el("span", "", a.name));
      row(td, a, "app-row");
    }
    for (const b of a.buckets) row(el("td", "", b.bucket), b);
  }
  if (!ONLY && cf.other) {
    const td = el("td", "muted", "Other buckets on the account");
    const tr = el("tr", "app-row");
    tr.append(td, el("td", "num muted", "–"), el("td", "num muted", "–"), el("td", "num", int(cf.other.classA)), el("td", "num", int(cf.other.classB)));
    body.append(tr);
  }
  table.append(body);
  drawCloudflareCharts(apps);
}

// Lines: one per app (all apps), or one per bucket (one app). Requests per chart step.
function drawCloudflareCharts(apps) {
  const ink = css("--muted"), grid = css("--line");
  const per = { 3600: "per hour", 21600: "per 6 hours", 86400: "per day" }[cf.step] || "";
  $("#cf-a-unit").textContent = `Class A requests ${per}`;
  $("#cf-b-unit").textContent = `Class B requests ${per}`;
  const sets = ONLY && apps[0]
    ? apps[0].buckets.map((b, i) => ({ label: b.bucket, color: SERVICE_COLORS[i % SERVICE_COLORS.length], series: b.series }))
    : apps.map((a) => ({ label: a.name, color: a.color, series: a.series }));
  for (const m of ["storedGb", "classA", "classB"]) {
    const datasets = sets
      .filter((s) => s.series && s.series[m] && s.series[m].length)
      .map((s) => ({
        label: s.label,
        data: s.series[m].filter(([, y]) => y != null).map(([x, y]) => ({ x, y })),
        borderColor: s.color,
        backgroundColor: s.color,
        borderWidth: 1.6,
        pointRadius: 0,
        tension: m === "storedGb" ? 0 : 0.25,
        stepped: m === "storedGb" ? "before" : false,
      }));
    const xs = datasets.flatMap((d) => (d.data.length ? [d.data[0].x, d.data[d.data.length - 1].x] : []));
    const key = `cf-${m}`;
    charts[key]?.destroy();
    charts[key] = new Chart(document.getElementById(`c-${key}`), {
      type: "line",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        interaction: { mode: "index", intersect: false },
        parsing: false,
        scales: {
          x: { type: "linear", min: xs.length ? Math.min(...xs) : undefined, max: xs.length ? Math.max(...xs) : undefined, ticks: { color: ink, maxTicksLimit: 7, callback: tickLabel }, grid: { color: grid } },
          y: { beginAtZero: true, ticks: { color: ink, precision: m === "storedGb" ? undefined : 0 }, grid: { color: grid } },
        },
        plugins: {
          legend: { labels: { color: ink, boxWidth: 10, boxHeight: 10 } },
          tooltip: {
            callbacks: {
              title: (items) => (items.length ? new Date(items[0].parsed.x * 1000).toLocaleString() : ""),
              label: (item) => ` ${item.dataset.label}: ${m === "storedGb" ? `${num(item.parsed.y, 3)} GB` : int(item.parsed.y)}`,
            },
          },
        },
      },
    });
  }
}

// ---- Google: per app from the Cloud Billing export (each Cloud project mapped to an app). Under
// Hosting its non-AI services, under AI models its AI ones (kind=hosting / ai).
let gcp = null;
const G_KIND = VIEW === "ai" ? "ai" : "hosting";

async function loadGoogle() {
  busy(true);
  try {
    const res = await fetch(`api/google?range=${range}&kind=${G_KIND}`, { redirect: "manual" });
    if (res.type === "opaqueredirect") {
      (window.top || window).location.reload();
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    gcp = await res.json();
    takeFx(gcp);
    learnName(gcp.apps);
    await chartReady;
    renderGoogle();
  } catch (err) {
    gcp = null;
    $("#google").hidden = false;
    $("#g-error").textContent = `Could not load Google billing: ${err.message}`;
    $("#g-error").hidden = false;
  } finally {
    settle("google");
    busy(false);
  }
}

function renderGoogle() {
  const apps = ONLY ? gcp.apps.filter((a) => a.slug === ONLY) : gcp.apps;
  const ai = G_KIND === "ai";
  const other = ONLY ? 0 : (gcp.otherProjects || []).reduce((s, o) => s + o.cost, 0);
  const total = apps.reduce((s, a) => s + a.cost, 0) + other;
  // Only where it is used: an app with Cloud projects (Hosting), or with AI cost in this range (AI models).
  const section = $("#google");
  section.hidden = gcp.connected ? !apps.length || (ai && !total) : ai || Boolean(ONLY);
  if (gcp.errors.length) section.hidden = false;
  if (section.hidden) return;
  $("#g-name").textContent = ai ? "Google AI" : "Google Cloud";
  $("#g-sub").textContent = ai ? "Gemini, Vertex AI, speech and other AI services" : "Firebase, Cloud Run, storage and other services";
  $("#g-error").hidden = !gcp.errors.length;
  $("#g-error").textContent = gcp.errors.length ? `Google billing: ${gcp.errors.join("; ")}` : "";
  $("#g-off").hidden = gcp.connected;
  $("#g-on").hidden = !gcp.connected;
  if (!gcp.connected) return;
  // In euros: the billing account's currency is euros; dollars are converted like the rest.
  const cur = gcp.currency || "EUR";
  const fmt = (v) => (v == null ? "–" : cur === "USD" ? money(v) : cur === "EUR" ? eur(v) : `${v.toFixed(2)} ${cur}`);
  // All apps: cost on Cloud projects that are no app's counts too, so the total is the whole bill.
  const days = gcp.days.length;
  const projects = apps.flatMap((a) => a.projects || []);
  $("#g-kpis").replaceChildren(
    kpi(ai ? "Google AI cost" : "Google Cloud cost", fmt(total), days === 1 ? "today (UTC)" : `last ${days} days (UTC)`),
    kpi("Per day", fmt(total / days), "average"),
    kpi("Services", int(new Set(apps.flatMap((a) => a.breakdown.map((r) => r.service))).size), "with cost in this range"),
    ...(projects.length ? [kpi("Cloud projects", int(projects.length), projects.join(", "))] : []),
  );
  $("#g-currency").textContent = cur === "USD" ? "EUR" : cur;
  $("#g-chart-title").textContent = ONLY ? "Cost per day, by service" : "Cost per day, by app";
  $("#g-range").textContent = `${gcp.days[0]} – ${gcp.days[gcp.days.length - 1]}`;

  const table = $("#g-table");
  table.replaceChildren();
  const head = el("tr");
  for (const h of ["Service", "SKU", "Cost"]) head.append(el("th", "", h));
  table.append(el("thead"));
  table.tHead.append(head);
  const body = el("tbody");
  const rows = (cells, cls) => {
    const tr = el("tr", cls || "");
    cells.forEach((c) => tr.append(c));
    body.append(tr);
  };
  for (const a of apps) {
    if (!ONLY) {
      const td = el("td");
      td.colSpan = 2;
      const dot = el("span", "dot");
      dot.style.background = a.color;
      td.append(dot, el("span", "", a.name));
      rows([td, el("td", "num", fmt(a.cost))], "app-row");
    }
    if (!a.breakdown.length) {
      const td = el("td", "muted", "No cost in this range");
      td.colSpan = 3;
      rows([td]);
    }
    for (const r of a.breakdown) rows([el("td", "", r.service), el("td", "muted", r.sku), el("td", "num", fmt(r.cost))]);
  }
  if (!ONLY && gcp.otherProjects?.length) {
    const td = el("td");
    td.colSpan = 2;
    td.append(el("span", "", "Other Cloud projects on the billing account"));
    rows([td, el("td", "num", fmt(other))], "app-row");
    for (const o of gcp.otherProjects) rows([el("td", "", o.project), el("td", "muted", "not mapped to an app"), el("td", "num", fmt(o.cost))]);
  }
  table.append(body);
  drawGoogleChart(apps, fmt);
}

function drawGoogleChart(apps, fmt) {
  const ink = css("--muted"), grid = css("--line");
  let bars;
  if (ONLY && apps[0]) {
    // One app: stacked by service.
    bars = Object.entries(apps[0].dailyByService || {}).map(([s, pts], i) => ({ label: s, color: SERVICE_COLORS[i % SERVICE_COLORS.length], pts }));
  } else {
    bars = apps.filter((a) => a.cost).map((a) => ({ label: a.name, color: a.color, pts: a.daily }));
    if (gcp.otherDaily?.some(([, v]) => v)) bars.push({ label: "Other Cloud projects", color: "#7c8a99", pts: gcp.otherDaily });
  }
  const label = (d) => new Date(`${d}T00:00:00Z`).toLocaleDateString([], { day: "numeric", month: "short", timeZone: "UTC" });
  charts.google?.destroy();
  charts.google = new Chart(document.getElementById("c-google"), {
    type: "bar",
    data: { labels: gcp.days.map(label), datasets: bars.map((b) => ({ label: b.label, data: b.pts.map(([, v]) => v), backgroundColor: b.color, borderRadius: 3 })) },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { stacked: true, ticks: { color: ink, maxTicksLimit: 10 }, grid: { display: false } },
        y: { stacked: true, beginAtZero: true, ticks: { color: ink, callback: (v) => fmt(v) }, grid: { color: grid } },
      },
      plugins: {
        legend: { labels: { color: ink, boxWidth: 10, boxHeight: 10 } },
        tooltip: { callbacks: { label: (item) => ` ${item.dataset.label}: ${fmt(item.parsed.y)}` } },
      },
    },
  });
}

const int = (v) => (v == null ? "–" : v.toLocaleString());
const usd = money; // OpenAI's dollars, shown in euros

function llmApps() {
  return ONLY ? llm.apps.filter((a) => a.slug === ONLY) : llm.apps;
}

function renderLlm() {
  const apps = llmApps();
  const section = $("#llm");
  // Only for apps that record OpenAI calls (they have an API serving lfd-llm's usage).
  section.hidden = apps.length === 0;
  if (!apps.length) return;
  const err = $("#llm-error");
  err.hidden = !llm.errors.length;
  err.textContent = llm.errors.length ? `Some apps could not be read: ${llm.errors.join("; ")}` : "";
  const total = apps.reduce((s, a) => s + a.costUsd, 0);
  const days = llm.days.length;
  const kpis = $("#llm-kpis");
  kpis.replaceChildren(
    kpi("OpenAI cost", usd(total), days === 1 ? "today (UTC)" : `last ${days} days (UTC)`),
    kpi("Per day", usd(total / days), "average"),
    kpi("Calls", int(apps.reduce((s, a) => s + a.calls, 0)), "requests to OpenAI"),
    kpi("Tokens", int(apps.reduce((s, a) => s + a.tokens, 0)), "input + output"),
    kpi("Images", int(apps.reduce((s, a) => s + a.images, 0)), "generated"),
  );
  // The whole account, from OpenAI itself: more than the apps recorded when something called
  // OpenAI without lfd-llm (a script, a test with the key).
  const account = llm.account;
  if (account) {
    kpis.firstChild.firstChild.textContent = ONLY ? "Recorded by this app" : "Recorded by the apps";
    kpis.firstChild.after(
      kpi("Billed by OpenAI", usd(account.costUsd), "the whole account, all apps"),
      kpi("Not recorded", usd(account.unrecordedUsd), "billed, but no app recorded it"),
    );
  }
  $("#llm-note").textContent = account
    ? "one key for all apps; each app records its own calls, OpenAI reports what it billed"
    : "one key for all apps; each app records its own calls";
  $("#llm-chart-title").textContent = ONLY ? "Cost per day, by feature" : "Cost per day, by app";
  $("#llm-range").textContent = `${llm.days[0]} – ${llm.days[llm.days.length - 1]}`;

  const table = $("#llm-table");
  table.replaceChildren();
  const head = el("tr");
  for (const h of ["Feature", "Model", "Calls", "Input tokens", "Cached", "Output tokens", "Images", "Audio", "Cost"]) head.append(el("th", "", h));
  table.append(el("thead"));
  table.tHead.append(head);
  const body = el("tbody");
  for (const a of apps) {
    if (!ONLY) {
      const tr = el("tr", "app-row");
      const td = el("td");
      td.colSpan = 8;
      const dot = el("span", "dot");
      dot.style.background = a.color;
      td.append(dot, el("span", "", a.name));
      tr.append(td, el("td", "num", usd(a.costUsd)));
      body.append(tr);
    }
    if (!a.breakdown.length) {
      const tr = el("tr");
      const td = el("td", "muted", "No calls in this range");
      td.colSpan = 9;
      tr.append(td);
      body.append(tr);
    }
    for (const r of a.breakdown) {
      const tr = el("tr");
      tr.append(
        el("td", "", r.feature),
        el("td", "muted", r.model),
        el("td", "num", int(r.calls)),
        el("td", "num", int(r.input_tokens)),
        el("td", "num", int(r.cached_tokens)),
        el("td", "num", int(r.output_tokens)),
        el("td", "num", r.images ? int(r.images) : "–"),
        el("td", "num", r.audio_seconds ? `${Math.round(r.audio_seconds / 60)} min` : "–"),
        el("td", "num", usd(r.cost_usd)),
      );
      body.append(tr);
    }
  }
  table.append(body);
  drawLlmChart();
}

function drawLlmChart() {
  const apps = llmApps();
  if (!apps.length) return;
  const ink = css("--muted"), grid = css("--line");
  const bars = ONLY
    ? Object.entries(apps[0].dailyByFeature).map(([f, pts], i) => ({ label: f, color: SERVICE_COLORS[i % SERVICE_COLORS.length], pts }))
    : apps.map((a) => ({ label: a.name, color: a.color, pts: a.daily }));
  if (llm.account && !ONLY && llm.account.unrecordedUsd > 0) bars.push({ label: "Not recorded", color: ink, pts: llm.account.unrecordedDaily });
  const label = (d) => new Date(`${d}T00:00:00Z`).toLocaleDateString([], { day: "numeric", month: "short", timeZone: "UTC" });
  charts.llm?.destroy();
  charts.llm = new Chart(document.getElementById("c-llm"), {
    type: "bar",
    data: {
      labels: llm.days.map(label),
      datasets: bars.map((b) => ({ label: b.label, data: b.pts.map(([, v]) => v), backgroundColor: b.color, borderRadius: 3 })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { stacked: true, ticks: { color: ink, maxTicksLimit: 10 }, grid: { display: false } },
        y: { stacked: true, beginAtZero: true, ticks: { color: ink, callback: (v) => usd(v) }, grid: { color: grid } },
      },
      plugins: {
        legend: { labels: { color: ink, boxWidth: 10, boxHeight: 10 } },
        tooltip: { callbacks: { label: (item) => ` ${item.dataset.label}: ${usd(item.parsed.y)}` } },
      },
    },
  });
}

// ---- Status: what each app runs where (Railway, GitHub release tags, the stores) and whether it
// answers. Three parts, asked for at once, each drawn as it comes: services (Railway, health),
// repos (GitHub) and stores (App Store, Google Play). Until a part is in, its places pulse.
const ST_PARTS = ["services", "repos", "stores"];
const st = { services: null, repos: null, stores: null };
let stApps = null; // [{slug, name, color, mobile}], from whichever part comes first
function loadStatus() {
  return Promise.all(ST_PARTS.map(loadStatusPart));
}
async function loadStatusPart(part) {
  try {
    const res = await fetch(`api/status/${part}`, { redirect: "manual" });
    if (res.type === "opaqueredirect") {
      (window.top || window).location.reload();
      return;
    }
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
    st[part] = body;
    if (!stApps) stApps = body.apps.map(({ slug, name, color, mobile }) => ({ slug, name, color, mobile }));
    learnName(body.apps);
  } catch (err) {
    // A part that cannot be read stops pulsing; the others still show.
    if (!st[part]) st[part] = { apps: [], errors: [`${part}: ${err.message}`] };
  }
  if (!stApps) return;
  $("#status").hidden = false;
  settle("status");
  renderStatus();
}

const ago = (iso) => {
  if (!iso) return "";
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 90) return "just now";
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 129600) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
};
const badge = (cls, text, title) => {
  const b = el("span", `badge ${cls}`, text);
  if (title) b.title = title;
  return b;
};
const link = (href, child) => {
  const a = el("a");
  a.href = href;
  a.target = "_blank";
  a.rel = "noopener";
  a.append(child);
  return a;
};
const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

const STATE = {
  running: ["ok", "Running"],
  deploying: ["busy", "Deploying"],
  failed: ["bad", "Last deploy failed"],
  crashed: ["bad", "Crashed"],
  sleeping: ["", "Sleeping"],
  none: ["", "Not deployed"],
};
const pretty = (s) => (s ? s.toLowerCase().replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase()) : "");
// App Store Connect's appStoreState, as a badge.
const ASC_STATE = {
  READY_FOR_SALE: ["ok", "live"],
  WAITING_FOR_REVIEW: ["busy", "waiting for review"],
  IN_REVIEW: ["busy", "in review"],
  PROCESSING_FOR_APP_STORE: ["busy", "processing"],
  PENDING_DEVELOPER_RELEASE: ["warn", "approved, not released"],
  PENDING_APPLE_RELEASE: ["busy", "approved, releasing"],
  PREPARE_FOR_SUBMISSION: ["", "preparing"],
  READY_FOR_REVIEW: ["warn", "not submitted"],
  REJECTED: ["bad", "rejected"],
  METADATA_REJECTED: ["bad", "metadata rejected"],
  INVALID_BINARY: ["bad", "invalid binary"],
  DEVELOPER_REJECTED: ["", "withdrawn"],
};
const ciBadge = (r) => {
  const cls = r.status !== "completed" ? "busy" : r.conclusion === "success" ? "ok" : r.conclusion === "skipped" || r.conclusion === "cancelled" ? "" : "bad";
  const text = r.status !== "completed" ? "running" : r.conclusion;
  return badge(cls, `${r.workflow}: ${text}`, `${r.sha} · ${ago(r.at)}`);
};
// One app, from the parts in so far: undefined while its part is coming, null when there is none.
function stApp(a) {
  const from = (part, key) => (st[part] ? ((st[part].apps.find((x) => x.slug === a.slug) || {})[key] ?? null) : undefined);
  return { ...a, services: from("services", "services"), repo: from("repos", "repo"), stores: from("stores", "stores") };
}
// What needs a look, per app: services down or broken, red CI, a failed release, the stores.
function problems(a) {
  const out = [];
  for (const s of a.services || []) {
    if (["failed", "crashed"].includes(s.state)) out.push(`${s.service} (${s.environment}): ${STATE[s.state][1].toLowerCase()}`);
    if (s.health && !s.health.up) out.push(`${s.service} (${s.environment}) is not answering`);
  }
  const r = a.repo;
  if (r) {
    for (const c of r.ci) if (c.status === "completed" && !["success", "skipped", "cancelled"].includes(c.conclusion)) out.push(`CI ${c.workflow}: ${c.conclusion}`);
    const rel = r.mobile && r.mobile.release;
    if (rel && rel.status === "completed" && rel.conclusion !== "success") out.push(`Release ${rel.branch}: ${rel.conclusion}`);
  }
  const ss = a.stores || {};
  if (ss.ios && ss.ios.latest && ASC_STATE[ss.ios.latest.state]?.[0] === "bad") out.push(`App Store ${ss.ios.latest.version}: ${ASC_STATE[ss.ios.latest.state][1]}`);
  if (ss.android && ss.android.production && ss.android.production.status === "halted") out.push("Google Play: rollout halted");
  return out;
}

function fact(k, v, sub) {
  const box = el("div", "st-fact");
  const val = el("p", "v");
  val.append(...(Array.isArray(v) ? v : [v]).map((x) => (typeof x === "string" ? el("span", "", x) : x)));
  box.append(el("p", "k", k), val);
  if (sub) box.append(el("p", "s", sub));
  return box;
}
// Placeholders, the size of what is coming.
const skel = (width, tag = "span") => {
  const n = el(tag, "skel-text skel", " ");
  n.style.width = width;
  n.style.display = "inline-block";
  return n;
};
const factSkel = (label) => {
  const box = el("div", "st-fact");
  const k = el("p", "k");
  k.append(label ? document.createTextNode(label) : skel("45%"));
  const v = el("p", "v");
  v.append(skel("70%"));
  const s = el("p", "s");
  s.append(skel("50%"));
  box.append(k, v, s);
  return box;
};

// ---- The matrix: one column per app (the mobile apps first), one row per tier, from what people
// have down to development. Every cell says which version or commit it is, checks it against the tier it
// comes from, and says how many commits it is behind. On a narrow screen the apps come two by two.
const short = (sha) => (sha || "").slice(0, 7);
const commitLink = (repo, sha) => {
  const code = el("code", "", short(sha));
  return repo ? link(`https://github.com/${repo}/commit/${sha}`, code) : code;
};
const ver = (text, cls = "") => el("span", `ver ${cls}`, text);
const sub = (text) => el("span", "muted", text);
function line(...parts) {
  const p = el("p", "c-line");
  p.append(...parts.filter(Boolean).map((x) => (typeof x === "string" ? el("span", "", x) : x)));
  return p;
}
const skelCell = () => [line(skel("70px")), line(skel("120px")), line(skel("90px"))];
const none = (text = "–") => [line(sub(text))];
// "= main", or "4 behind" (its branch on hover; amber when those commits change the part this cell is about)
function behindBadge(info, ref, what) {
  if (!info || info.behind == null) return null;
  if (info.behind === 0) return badge("ok", `= ${ref}`);
  // out of sync: orange, whatever changed (the tooltip says what)
  return badge("drift", `${info.behind} behind`,
    `${info.behind} behind ${ref}: ` + (info.changed ? `${ref} has changed the ${what} since` : `${ref} moved on, but not in the ${what}`));
}
// a store build: its release tag, its commit, and how far its branch (main, or development for a test build) is ahead of it
function buildLine(repo, c) {
  if (!c) return line(sub("no release tag found"));
  const commit = commitLink(repo, c.sha);
  commit.title = `release tag ${c.tag}`;
  return line(commit, behindBadge(c, c.ref || "main", "app"));
}

const ROWS = [
  { key: "ios", label: "App Store", group: "store" },
  { key: "android", label: "Google Play", group: "store" },
  { key: "livebranch", label: "main branch", group: "prod" },
  { key: "railprod", label: "Railway production", group: "prod" },
  { key: "devbranch", label: "development branch", group: "stage" },
  { key: "railstage", label: "Railway staging", group: "stage" },
];

// The live badge opens the app's public store page.
const storeBadge = (b, href, store) => {
  if (!href) return b;
  b.title = `Open on ${store} ↗`;
  return link(href, b);
};
function iosCell(a) {
  if (!a.mobile) return none("no app");
  if (a.stores === undefined) return skelCell();
  const i = a.stores && a.stores.ios;
  if (!i) return none(a.stores && !a.stores.iosConfigured ? "keys not set" : "not read");
  const repo = a.repo && a.repo.repo;
  // App Store Connect's page of the app, where a version in review or waiting is followed
  const asc = i.appId && `https://appstoreconnect.apple.com/apps/${i.appId}/distribution`;
  const next = i.latest && i.latest.version !== i.live ? i.latest : null;
  const nextBadge = () => {
    const [cls, label] = ASC_STATE[next.state] || ["", pretty(next.state)];
    const nb = badge(cls, label);
    if (!asc) return nb;
    nb.title = "Open in App Store Connect ↗";
    return link(asc, nb);
  };
  const out = [];
  if (i.live) {
    out.push(line(ver(i.live), storeBadge(badge("ok", "live"), i.appId && `https://apps.apple.com/app/id${i.appId}`, "App Store")),
      buildLine(repo, i.liveCommit));
    if (next) out.push(line(ver(next.version, "next"), nextBadge()), buildLine(repo, next.commit));
  } else if (next) {
    // nothing live yet: the version on its way takes the first line, as a live one would
    out.push(line(ver(next.version), nextBadge()), buildLine(repo, next.commit));
  } else out.push(line(ver("not live", "none")));
  const b = i.build;
  if (b && b.version !== i.live && (!next || b.version !== next.version)) {
    out.push(line(ver(`${b.version} (${b.build})`, "next"), badge("busy", "TestFlight")), buildLine(repo, b.commit));
  }
  return out;
}
function androidCell(a) {
  if (!a.mobile) return none("no app");
  if (a.stores === undefined) return skelCell();
  const tr = a.stores && a.stores.android;
  if (!tr) return none(a.stores && !a.stores.androidConfigured ? "keys not set" : "not read");
  const repo = a.repo && a.repo.repo;
  const prod = tr.production;
  const pkg = a.stores.package;
  const play = pkg && `https://play.google.com/store/apps/details?id=${pkg}`;
  const code = (r) => Math.max(0, ...(r.codes || []).map(Number));
  const out = [];
  if (prod) {
    const roll = prod.status === "inProgress" ? badge("busy", `${Math.round((prod.fraction || 0) * 100)}% rollout`)
      : prod.status === "halted" ? badge("bad", "halted") : badge("ok", "live");
    out.push(line(ver(prod.name || prod.codes.join(", ")), storeBadge(roll, play, "Google Play")), buildLine(repo, prod.commit));
  } else out.push(line(ver("not live", "none")));
  for (const k of ["beta", "alpha", "internal"]) {
    const r = tr[k];
    if (r && (!prod || code(r) > code(prod))) out.push(line(ver(r.name || r.codes.join(", "), "next"), badge("busy", `${k} testing`)), buildLine(repo, r.commit));
  }
  return out;
}
// A Railway environment: the commit it runs (its newest deploy), checked against its branch.
// The mobile apps deploy every push (no watch paths), so Railway should run the branch's own
// commit: any commit behind counts. learnfromdata keeps watch paths: only its folder counts.
function synced(a, d) {
  if (!d || !a.mobile) return d;
  return { ...d, changed: d.rewritten || d.behind > 0 || d.changed };
}
// One badge for an environment's services: "all up (5/5)", or how many are up, each on hover.
function servicesBadge(a, services) {
  const isBad = (s) => ["failed", "crashed"].includes(s.state) || (s.health && !s.health.up);
  const isUp = (s) => !isBad(s) && !["deploying", "none"].includes(s.state);
  const up = services.filter(isUp).length;
  const n = services.length;
  const lagging = services.filter((s) => synced(a, s.drift) && synced(a, s.drift).changed);
  const deploying = services.some((s) => s.state === "deploying");
  const cls = up < n ? (services.some(isBad) ? "bad" : deploying ? "busy" : "warn") : "ok";
  const text = up === n ? `all up (${up}/${n})` : deploying && !services.some(isBad) ? `deploying (${up}/${n} up)` : `${up}/${n} up`;
  const detail = services.map((s) => {
    const state = isBad(s) && s.health && !s.health.up ? "down" : (STATE[s.state]?.[1] || s.state).toLowerCase();
    return [`${s.service}: ${state}`, s.health && s.health.up && `${s.health.ms} ms`, s.sha && `runs ${short(s.sha)}`,
      lagging.includes(s) && `behind ${s.branch}`, s.pending && `latest deploy ${s.pending.toLowerCase()}`].filter(Boolean).join(", ");
  });
  const b = badge(cls, text, detail.join("\n"));
  return services[0] && services[0].railway ? link(services[0].railway, b) : b;
}
// "deployed": every service runs its branch's head (learnfromdata: its folder there); else "3/5 deployed"
function deployedBadge(a, withCode, branch) {
  const behind = withCode.filter((s) => synced(a, s.drift) && synced(a, s.drift).changed);
  if (!behind.length) return badge("ok", "deployed", `runs the head of ${branch}`);
  return badge("warn", `${withCode.length - behind.length}/${withCode.length} deployed`,
    `behind ${branch}: ${behind.map((s) => s.service).join(", ")}`);
}
function railCell(a, env) {
  if (a.services === undefined) return skelCell();
  const services = a.services.filter((s) => s.environment === env);
  if (!services.length) return none(env === "staging" ? "no staging" : "–");
  const withCode = services.filter((s) => s.sha && !s.image);
  const newest = withCode.slice().sort((x, y) => (y.deployedAt || "").localeCompare(x.deployedAt || ""))[0];
  const out = [];
  if (newest) {
    const d = synced(a, newest.drift);
    const ref = `${newest.branch} branch`;
    const check = !d ? null
      : d.rewritten ? (a.mobile ? badge("warn", `not on ${newest.branch}`, `its commit is no longer in ${newest.branch}'s history`)
        : badge(d.changed ? "warn" : "", d.changed ? `older than ${newest.branch}` : `same code as ${newest.branch}`, `its commit is no longer in ${newest.branch}'s history`))
        : d.behind === 0 ? deployedBadge(a, withCode, newest.branch) : behindBadge(d, ref, a.mobile ? "code" : "service's folder");
    const commit = commitLink(newest.repo, newest.sha);
    commit.title = newest.message || "";
    out.push(line(commit, sub(ago(newest.deployedAt))));
    out.push(line(check, servicesBadge(a, services)));
  } else out.push(line(sub("nothing deployed from git")), line(servicesBadge(a, services)));
  return out;
}
// CI chips for a set of runs: each failing run, then "running" or "green" (linking to runs, or the one running run)
function ciBadges(runsOf, runs) {
  const failing = runsOf.filter((c) => c.status === "completed" && !["success", "skipped", "cancelled"].includes(c.conclusion));
  const running = runsOf.filter((c) => c.status !== "completed");
  const out = failing.map((c) => (c.url ? link(c.url, ciBadge(c)) : ciBadge(c)));
  if (running.length) out.push(link(running.length === 1 && running[0].url || runs, badge("busy", "CI running", running.map((c) => c.workflow).join(", "))));
  if (!failing.length && !running.length && runsOf.length) out.push(link(runs, badge("ok", "CI green", runsOf.map((c) => c.workflow).join(", "))));
  return out;
}
function branchCell(a, name) {
  if (a.repo === undefined) return skelCell();
  const r = a.repo;
  const head = r && r[name];
  // learnfromdata has main alone: live, and where its work lands
  if (!head) return none(name === "development" && r && r.main ? "no development" : "–");
  // like every cell: commit and time, its message, then the badges
  const out = [line(commitLink(r.repo, head.sha), sub(ago(head.date)))];
  if (head.message) {
    const m = el("span", "msg one muted", head.message);
    m.title = head.message;
    out.push(line(m));
  }
  const ci = el("div", "chips");
  const behind = name === "main" && r.promote
    ? behindBadge({ behind: r.promote.ahead, changed: r.promote.backendChanged }, "development", "backend") : null;
  if (behind) ci.append(behind);
  // development is ahead of main by what promote would take live
  if (name === "development" && r.promote && r.promote.ahead) {
    ci.append(badge("drift", `${r.promote.ahead} ahead`,
      `${r.promote.ahead} ahead of main: ` + (r.promote.backendChanged ? "the backend changed (make promote takes it live)" : "no backend change")));
  }
  if (name === r.work) ci.append(...ciBadges(r.ci, `https://github.com/${r.repo}/actions?query=branch%3A${name}`));
  else if (name === "main" && r.mainCi && r.mainCi.length) ci.append(...ciBadges(r.mainCi, `https://github.com/${r.repo}/commit/${head.sha}/checks`));
  if (ci.childNodes.length) out.push(ci);
  return out;
}
const CELL = {
  ios: iosCell,
  android: androidCell,
  railprod: (a) => railCell(a, "production"),
  livebranch: (a) => branchCell(a, "main"),
  railstage: (a) => railCell(a, "staging"),
  devbranch: (a) => branchCell(a, "development"),
};

// The app's logo, as the website has it (the page is framed at learnfromdata.ai); its colour dot
// where there is none.
function appLogo(a) {
  const img = el("img", "app-logo");
  img.alt = "";
  // ?v= as the site header has it: logos are cached a week, so a new one needs a new url
  img.src = `/work/logos/${a.slug === "learnfromdata" ? "lfd" : a.slug}-mark.png?v=4`;
  img.addEventListener("error", () => {
    const dot = el("span", "dot");
    dot.style.background = a.color;
    img.replaceWith(dot);
  });
  return img;
}
function appHead(a) {
  const head = el("div", "m-app");
  const h = el("h2");
  h.append(appLogo(a), a.repo ? link(`https://github.com/${a.repo.repo}`, el("span", "", a.name)) : el("span", "", a.name));
  // only trouble gets a badge here
  const issues = problems(a);
  head.append(h);
  if (issues.length) {
    const state = badge("bad", plural(issues.length, "issue"));
    state.title = issues.join("\n");
    head.append(state);
  }
  return head;
}

// Below this width the matrix shows two apps side by side (style.css .matrix.narrow).
const NARROW = window.matchMedia("(max-width: 960px)");
NARROW.addEventListener("change", () => {
  if (VIEW === "status" && stApps) renderStatus();
});

function renderStatus() {
  const ordered = [...stApps.filter((a) => a.mobile), ...stApps.filter((a) => !a.mobile)];
  const apps = (ONLY ? ordered.filter((a) => a.slug === ONLY) : ordered).map(stApp);

  // The grid, row by row: apps across, tiers down. On a narrow screen the apps come two by two,
  // each pair its own grid with the tier named in every cell (style.css .matrix.narrow).
  const narrow = NARROW.matches && apps.length > 1;
  const groups = narrow ? apps.reduce((g, a, i) => (i % 2 ? g[g.length - 1].push(a) : g.push([a]), g), []) : [apps];
  $("#st-apps").replaceChildren(...groups.map((group) => {
    const m = el("div", narrow ? `matrix narrow${group.length === 1 ? " lone" : ""}` : "matrix");
    m.style.setProperty("--apps", narrow ? 2 : group.length); // a lone last app keeps its half
    if (!narrow) m.append(el("div", "m-corner"));
    m.append(...group.map(appHead));
    ROWS.forEach((row, r) => {
      // the first row of a tier (bar the first) gets space above it
      const gap = r > 0 && ROWS[r - 1].group !== row.group ? " g-start" : "";
      if (!narrow) {
        const label = el("div", `m-row g-${row.group}${gap}`);
        label.append(el("h3", "", row.label));
        m.append(label);
      }
      for (const a of group) {
        const cell = el("div", `m-cell g-${row.group}${gap}`);
        cell.dataset.row = row.label;
        cell.append(...CELL[row.key](a));
        m.append(cell);
      }
    });
    return m;
  }));

  const errors = ST_PARTS.flatMap((p) => (st[p] && st[p].errors) || []);
  $("#error").textContent = errors.length ? `Not everything could be read: ${errors.join("; ")}` : "";
  $("#error").hidden = !errors.length;
}
// Is it up: checked again every minute while the tab is shown (the server keeps it a minute).
if (VIEW === "status") {
  setInterval(() => {
    if (!document.hidden) loadStatus();
  }, 60000);
}

for (const b of document.querySelectorAll("#ranges button")) {
  b.classList.toggle("active", b.dataset.range === range);
  b.addEventListener("click", () => {
    range = b.dataset.range;
    localStorage.setItem("lfd-usage-range", range);
    for (const x of document.querySelectorAll("#ranges button")) x.classList.toggle("active", x === b);
    load();
  });
}
if (VIEW === "status") $("#ranges").hidden = true; // no range: it is about now
header();
window.addEventListener("lfd-theme", async () => {
  await chartReady; // a theme change while Chart.js is still on its way
  if (data) drawCharts();
  if (llm) drawLlmChart();
  if (gcp) renderGoogle();
  if (cf) renderCloudflare();
});
load();
