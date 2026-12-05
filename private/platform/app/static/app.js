// Usage and cost on Railway: all apps (default) or one (?app=<slug>), over 24 hours, 7 or 30 days.
// ?view= shows one service: railway, openai, google or github; without it, Railway and OpenAI.
const params = new URLSearchParams(location.search);
const ONLY = params.get("app");
const VIEW = ["railway", "openai", "google", "github"].includes(params.get("view")) ? params.get("view") : "both";
const SERIES = ["CPU_USAGE", "MEMORY_USAGE_GB", "DISK_USAGE_GB", "NETWORK_TX_GB"];
const SERVICE_COLORS = ["#c9962f", "#d0574b", "#5f9e6e", "#6f95c4", "#a77bc2", "#c27b4f", "#4fa3a5", "#9a8f5a", "#b5667f", "#7c8a99"];
const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};
const money = (v) => (v == null ? "–" : v < 10 ? `$${v.toFixed(2)}` : `$${v.toFixed(0)}`);
const num = (v, d = 2) => (v == null || Number.isNaN(v) ? "–" : v.toFixed(d));
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

let range = localStorage.getItem("lfd-usage-range") || "7d";
let data = null;
let llm = null;
const charts = {};

async function load(fresh = false) {
  if (VIEW === "openai") return loadLlm(fresh);
  if (VIEW === "google") return loadGoogle(fresh);
  if (VIEW === "github") return loadCode();
  $("#error").hidden = true;
  document.body.classList.add("loading");
  try {
    const res = await fetch(`api/usage?range=${range}${fresh ? "&fresh=1" : ""}`, { redirect: "manual" });
    if (res.type === "opaqueredirect") {
      (window.top || window).location.reload(); // signed out: the page around us signs in again
      return;
    }
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
    data = body;
    render();
    if (VIEW === "both") loadLlm(fresh);
  } catch (err) {
    $("#error").textContent = `Could not load Railway data: ${err.message}`;
    $("#error").hidden = false;
  } finally {
    document.body.classList.remove("loading");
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
  $("#kicker").textContent = app ? `Railway · ${app.project}` : "Railway · all apps";
  $("#title").textContent = app ? `${app.name}: usage and cost` : "Usage and cost";

  const kpis = $("#kpis");
  kpis.replaceChildren();
  const so = apps.reduce((s, a) => s + a.monthCost, 0);
  const proj = apps.reduce((s, a) => s + a.projectedCost, 0);
  // The billing period comes from Railway (it follows the subscription, not the calendar month).
  const since = b.periodStart ? `since ${day(b.periodStart)}` : "this billing period";
  const until = b.periodEnd ? `${day(b.periodStart)} – ${day(b.periodEnd)}` : "the whole billing period";
  const admin = data.scope === "admin";
  $("#refresh").hidden = !admin;
  $("#billed-note").hidden = !admin;
  if (!app && admin) kpis.append(kpi("Billed so far", money(b.currentUsage), `Railway, ${since}, whole workspace`));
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

// ---- OpenAI: per app from each app's own record (shared lfd-llm). Public and admin.
async function loadLlm(fresh = false) {
  const section = $("#llm");
  if (VIEW === "openai") document.body.classList.add("loading");
  try {
    const res = await fetch(`api/llm?range=${range}${fresh ? "&fresh=1" : ""}`, { redirect: "manual" });
    if (res.type === "opaqueredirect") {
      (window.top || window).location.reload(); // signed out: the page around us signs in again
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    llm = await res.json();
  } catch (err) {
    llm = null;
    section.hidden = false;
    $("#llm-error").textContent = `Could not load OpenAI usage: ${err.message}`;
    $("#llm-error").hidden = false;
    return;
  } finally {
    document.body.classList.remove("loading");
  }
  renderLlm();
}

// ---- Google Cloud: per app from the Cloud Billing export (each Cloud project mapped to an app).
let gcp = null;

async function loadGoogle(fresh = false) {
  document.body.classList.add("loading");
  $("#google").hidden = false;
  try {
    const res = await fetch(`api/google?range=${range}${fresh ? "&fresh=1" : ""}`, { redirect: "manual" });
    if (res.type === "opaqueredirect") {
      (window.top || window).location.reload();
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    gcp = await res.json();
  } catch (err) {
    gcp = null;
    $("#g-error").textContent = `Could not load Google billing: ${err.message}`;
    $("#g-error").hidden = false;
    return;
  } finally {
    document.body.classList.remove("loading");
  }
  renderGoogle();
}

function renderGoogle() {
  const apps = ONLY ? gcp.apps.filter((a) => a.slug === ONLY) : gcp.apps;
  $("#kicker").textContent = `Google · ${ONLY ? (apps[0]?.name ?? ONLY) : "all apps"}`;
  $("#title").textContent = ONLY && apps[0] ? `${apps[0].name}: usage and cost` : "Usage and cost";
  $("#refresh").hidden = gcp.scope !== "admin";
  $("#g-error").hidden = !gcp.errors.length;
  $("#g-error").textContent = gcp.errors.length ? `Google billing: ${gcp.errors.join("; ")}` : "";
  $("#g-off").hidden = gcp.connected;
  $("#g-on").hidden = !gcp.connected;
  if (!gcp.connected) return;
  const cur = gcp.currency || "";
  const fmt = (v) => (v == null ? "–" : `${v < 0 ? "−" : ""}${cur === "EUR" ? "€" : cur === "USD" ? "$" : ""}${Math.abs(v).toFixed(Math.abs(v) < 100 ? 2 : 0)}${cur && !["EUR", "USD"].includes(cur) ? ` ${cur}` : ""}`);
  const total = apps.reduce((s, a) => s + a.cost, 0);
  const days = gcp.days.length;
  const projects = apps.flatMap((a) => a.projects || []);
  $("#g-kpis").replaceChildren(
    kpi("Google cost", fmt(total), days === 1 ? "today (UTC)" : `last ${days} days (UTC)`),
    kpi("Per day", fmt(total / days), "average"),
    kpi("Services", int(new Set(apps.flatMap((a) => a.breakdown.map((r) => r.service))).size), "with cost in this range"),
    ...(projects.length ? [kpi("Cloud projects", int(projects.length), projects.join(", "))] : []),
  );
  $("#g-currency").textContent = cur;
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
    td.colSpan = 3;
    td.append(el("span", "muted", "Other Cloud projects on the billing account"));
    rows([td], "app-row");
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
const usd = (v) => (v == null ? "–" : v < 1 ? `$${v.toFixed(3)}` : v < 100 ? `$${v.toFixed(2)}` : `$${v.toFixed(0)}`);

function llmApps() {
  return ONLY ? llm.apps.filter((a) => a.slug === ONLY) : llm.apps;
}

function renderLlm() {
  const apps = llmApps();
  const section = $("#llm");
  if (VIEW === "openai") {
    $("#kicker").textContent = `OpenAI · ${ONLY ? (apps[0]?.name ?? ONLY) : "all apps"}`;
    $("#title").textContent = ONLY && apps[0] ? `${apps[0].name}: usage and cost` : "Usage and cost";
    $("#refresh").hidden = llm.scope !== "admin";
  }
  section.hidden = apps.length === 0 && VIEW !== "openai";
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
        y: { stacked: true, beginAtZero: true, ticks: { color: ink, callback: (v) => `$${v}` }, grid: { color: grid } },
      },
      plugins: {
        legend: { labels: { color: ink, boxWidth: 10, boxHeight: 10 } },
        tooltip: { callbacks: { label: (item) => ` ${item.dataset.label}: ${usd(item.parsed.y)}` } },
      },
    },
  });
}


// ---- GitHub: lines of code per app over time, from each app's git history (app/code.py). Public.
let code = null;
let codeRange = localStorage.getItem("lfd-code-range") || "30d";
let codeSplit = localStorage.getItem("lfd-code-split") || (ONLY ? "part" : "app");
if (ONLY && codeSplit === "app") codeSplit = "part";

async function loadCode() {
  document.body.classList.add("loading");
  $("#code").hidden = false;
  try {
    const res = await fetch(`api/code?range=${codeRange}`, { redirect: "manual" });
    if (res.type === "opaqueredirect") {
      (window.top || window).location.reload();
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    code = await res.json();
    $("#code-error").hidden = true;
  } catch (err) {
    $("#code-error").textContent = `Could not load lines of code: ${err.message}`;
    $("#code-error").hidden = false;
    return;
  } finally {
    document.body.classList.remove("loading");
  }
  renderCode();
}

const signed = (v) => (v > 0 ? `+${v.toLocaleString()}` : v < 0 ? `−${Math.abs(v).toLocaleString()}` : "0");
const kfmt = (v) => (Math.abs(v) >= 10000 ? `${Math.round(v / 1000)}k` : Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(1)}k` : `${Math.round(v)}`);
const pct = (d, base) => (base ? `${d >= 0 ? "+" : "−"}${Math.abs((d / base) * 100).toFixed(1)}%` : "");
const ago = (ts) => {
  const m = Math.round((Date.now() / 1000 - ts) / 60);
  if (m < 60) return `${Math.max(m, 1)} min ago`;
  if (m < 48 * 60) return `${Math.round(m / 60)} h ago`;
  return `${Math.round(m / 1440)} days ago`;
};

// One record per category of the split picked, summed over the apps in scope.
function codeCategories() {
  const apps = ONLY ? code.apps.filter((a) => a.slug === ONLY) : code.apps;
  const n = code.points.length;
  const sumSeries = (lists) => {
    const out = new Array(n).fill(0);
    for (const l of lists) l.forEach((v, i) => (out[i] += v));
    return out;
  };
  if (codeSplit === "app") {
    return apps.map((a) => {
      const series = sumSeries(Object.values(a.series.part));
      const now = Object.values(a.totals.part).reduce((s, v) => s + v, 0);
      const start = Object.values(a.start.part).reduce((s, v) => s + v, 0);
      return { name: a.name, color: a.color, now, start, series };
    });
  }
  const names = new Set(apps.flatMap((a) => [...Object.keys(a.series[codeSplit]), ...Object.keys(a.totals[codeSplit]), ...Object.keys(a.start[codeSplit])]));
  // Colours follow the category (alphabetical over every app), not its rank, so filtering never repaints.
  const all = [...new Set(code.apps.flatMap((a) => [...Object.keys(a.series[codeSplit]), ...Object.keys(a.start[codeSplit])]))].sort();
  return [...names].map((name) => ({
    name,
    color: SERVICE_COLORS[all.indexOf(name) % SERVICE_COLORS.length],
    now: apps.reduce((s, a) => s + (a.totals[codeSplit][name] || 0), 0),
    start: apps.reduce((s, a) => s + (a.start[codeSplit][name] || 0), 0),
    series: sumSeries(apps.map((a) => a.series[codeSplit][name] || [])),
  }));
}

function renderCode() {
  const apps = ONLY ? code.apps.filter((a) => a.slug === ONLY) : code.apps;
  const app = ONLY ? apps[0] : null;
  $("#kicker").textContent = `GitHub · ${app ? app.github : "all apps"}`;
  $("#title").textContent = app ? `${app.name}: lines of code` : "Lines of code";
  for (const b of document.querySelectorAll("#code-splits button")) {
    b.hidden = ONLY && b.dataset.split === "app";
    b.classList.toggle("active", b.dataset.split === codeSplit);
  }
  for (const b of document.querySelectorAll("#code-ranges button")) b.classList.toggle("active", b.dataset.range === codeRange);
  const loading = apps.filter((a) => !a.ready);
  const failed = apps.filter((a) => a.error);
  const msgs = [];
  if (loading.length) msgs.push(`Still reading the history of ${loading.map((a) => a.name).join(", ")}; this page refreshes when it is in.`);
  if (failed.length) msgs.push(`${failed.map((a) => a.name).join(", ")} could not be read from GitHub just now.`);
  $("#code-error").textContent = msgs.join(" ");
  $("#code-error").hidden = !msgs.length;
  if (loading.length) setTimeout(loadCode, 10000);

  const cats = codeCategories();
  const now = cats.reduce((s, c) => s + c.now, 0);
  const start = cats.reduce((s, c) => s + c.start, 0);
  const added = apps.reduce((s, a) => s + a.added, 0);
  const removed = apps.reduce((s, a) => s + a.removed, 0);
  const commits = apps.reduce((s, a) => s + a.commitsInRange, 0);
  const lastC = apps.map((a) => a.lastCommit && { ...a.lastCommit, app: a.name }).filter(Boolean).sort((x, y) => y.ts - x.ts)[0];
  const first = new Date(code.points[0] * 1000).toLocaleDateString([], { day: "numeric", month: "short", year: "numeric" });
  const rangeText = codeRange === "all" ? "since the first commit" : `since ${first}`;
  const changeBox = kpi("Change", signed(now - start), `${pct(now - start, start)} ${rangeText}`);
  changeBox.querySelector(".kpi-value").classList.add(now - start <= 0 ? "delta-up" : "delta-down");
  const lastBox = lastC ? kpi("Last commit", ago(lastC.ts), `${app ? "" : `${lastC.app}: `}${lastC.subject}`) : kpi("Last commit", "–");
  lastBox.querySelector(".kpi-sub")?.classList.add("clip");
  $("#code-kpis").replaceChildren(
    kpi("Lines now", now.toLocaleString(), app ? `${app.commitsTotal.toLocaleString()} commits` : `${apps.length} repos`),
    changeBox,
    kpi("Added / removed", `${kfmt(added)} / ${kfmt(removed)}`, `${commits.toLocaleString()} commit${commits === 1 ? "" : "s"} ${rangeText}`),
    lastBox,
  );
  const splitName = { app: "app", part: "part", language: "language", feature: "feature" }[codeSplit];
  $("#code-change-title").textContent = `Change by ${splitName}`;
  $("#code-stack-title").textContent = `Lines by ${splitName}`;
  $("#code-table-title").textContent = { app: "Apps", part: "Parts", language: "Languages", feature: "Features" }[codeSplit];
  $("#code-range-label").textContent = `${first} – today`;
  $("#code-churn-unit").textContent = code.stepDays === 1 ? "per day" : code.stepDays === 7 ? "per week" : "per month";

  // Categories table
  const table = $("#code-table");
  table.replaceChildren();
  const head = el("tr");
  for (const h of [{ app: "App", part: "Part", language: "Language", feature: "Feature" }[codeSplit], "Start", "Now", "Change", "%", "Share"]) head.append(el("th", "", h));
  table.append(el("thead"));
  table.tHead.append(head);
  const body = el("tbody");
  for (const c of [...cats].sort((x, y) => y.now - x.now)) {
    const tr = el("tr");
    const td = el("td");
    const dot = el("span", "dot");
    dot.style.background = c.color;
    td.append(dot, el("span", "", c.name));
    const d = c.now - c.start;
    const dc = el("td", `num ${d < 0 ? "delta-up" : d > 0 ? "delta-down" : ""}`, signed(d));
    tr.append(td, el("td", "num", c.start.toLocaleString()), el("td", "num", c.now.toLocaleString()), dc,
      el("td", "num muted", c.start ? pct(d, c.start) : c.now ? "new" : ""), el("td", "num muted", now ? `${((c.now / now) * 100).toFixed(1)}%` : ""));
    body.append(tr);
  }
  const total = el("tr", "app-row");
  total.append(el("td", "", "Total"), el("td", "num", start.toLocaleString()), el("td", "num", now.toLocaleString()), el("td", "num", signed(now - start)), el("td", "num", pct(now - start, start)), el("td", "num", "100%"));
  body.append(total);
  table.append(body);

  // Biggest commits
  const ct = $("#code-commits");
  ct.replaceChildren();
  const ch = el("tr");
  for (const h of [...(app ? [] : ["App"]), "Commit", "When", "Added", "Removed", "Net"]) ch.append(el("th", "", h));
  ct.append(el("thead"));
  ct.tHead.append(ch);
  const cb = el("tbody");
  const big = apps.flatMap((a) => a.biggest.map((c) => ({ ...c, app: a }))).sort((x, y) => Math.abs(y.added - y.removed) - Math.abs(x.added - x.removed)).slice(0, 12);
  if (!big.length) {
    const td = el("td", "muted", "No commits in this range");
    td.colSpan = 6;
    const tr = el("tr");
    tr.append(td);
    cb.append(tr);
  }
  for (const c of big) {
    const tr = el("tr");
    if (!app) {
      const td = el("td");
      const dot = el("span", "dot");
      dot.style.background = c.app.color;
      td.append(dot, el("span", "", c.app.name));
      tr.append(td);
    }
    const sub = el("td", "subject");
    const a = el("a", "", c.subject);
    a.href = `https://github.com/${c.app.github}/commit/${c.sha}`;
    a.target = "_blank";
    a.rel = "noopener";
    sub.append(a);
    const d = c.added - c.removed;
    tr.append(sub, el("td", "muted", new Date(c.ts * 1000).toLocaleDateString([], { day: "numeric", month: "short" })),
      el("td", "num", `+${c.added.toLocaleString()}`), el("td", "num", `−${c.removed.toLocaleString()}`),
      el("td", `num ${d < 0 ? "delta-up" : d > 0 ? "delta-down" : ""}`, signed(d)));
    cb.append(tr);
  }
  ct.append(cb);
  drawCodeCharts(cats, apps);
}

function drawCodeCharts(cats, apps) {
  const ink = css("--muted"), grid = css("--line");
  const xs = code.points;
  const label = (ts) => new Date(ts * 1000).toLocaleDateString([], { day: "numeric", month: "short", ...(code.stepDays > 7 ? { year: "2-digit" } : {}) });
  const common = {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: "index", intersect: false },
  };
  const legend = { labels: { color: ink, boxWidth: 10, boxHeight: 10 } };

  // 1. Total lines, axis zoomed to the range (not from zero) so the change shows.
  const total = xs.map((_, i) => cats.reduce((s, c) => s + (c.series[i] || 0), 0));
  const lo = Math.min(...total), hi = Math.max(...total);
  const pad = Math.max((hi - lo) * 0.15, hi * 0.002, 10);
  charts.codeTotal?.destroy();
  charts.codeTotal = new Chart(document.getElementById("c-code-total"), {
    type: "line",
    data: { labels: xs.map(label), datasets: [{ label: "Lines", data: total, borderColor: ONLY ? apps[0]?.color : "#c9962f", backgroundColor: "transparent", borderWidth: 2, pointRadius: 0, tension: 0.2 }] },
    options: { ...common, scales: { x: { ticks: { color: ink, maxTicksLimit: 8 }, grid: { display: false } }, y: { min: Math.max(0, Math.floor(lo - pad)), max: Math.ceil(hi + pad), ticks: { color: ink, callback: kfmt }, grid: { color: grid } } },
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (i) => ` ${i.parsed.y.toLocaleString()} lines` } } } },
  });

  // 2. Net change per category in the range: horizontal bars, every label shown.
  const changes = cats.map((c) => ({ ...c, d: c.now - c.start })).filter((c) => c.d || c.now).sort((x, y) => x.d - y.d);
  $("#code-change-wrap").style.height = `${Math.max(240, changes.length * 26 + 50)}px`;
  charts.codeChange?.destroy();
  charts.codeChange = new Chart(document.getElementById("c-code-change"), {
    type: "bar",
    data: { labels: changes.map((c) => c.name), datasets: [{ data: changes.map((c) => c.d), backgroundColor: changes.map((c) => c.color), borderRadius: 3, barThickness: 16 }] },
    options: { ...common, indexAxis: "y", interaction: { mode: "nearest", intersect: true },
      scales: { x: { ticks: { color: ink, callback: kfmt }, grid: { color: grid } }, y: { ticks: { color: ink, autoSkip: false }, grid: { display: false } } },
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (i) => ` ${signed(i.parsed.x)} lines (${changes[i.dataIndex].now.toLocaleString()} now)` } } } },
  });

  // 3. Lines by category, stacked.
  const order = [...cats].sort((x, y) => y.now - x.now);
  charts.codeStack?.destroy();
  charts.codeStack = new Chart(document.getElementById("c-code-stack"), {
    type: "line",
    data: { labels: xs.map(label), datasets: order.map((c) => ({ label: c.name, data: c.series, borderColor: c.color, backgroundColor: `${c.color}55`, fill: true, borderWidth: 1.2, pointRadius: 0, tension: 0.2 })) },
    options: { ...common, scales: { x: { ticks: { color: ink, maxTicksLimit: 8 }, grid: { display: false } }, y: { stacked: true, beginAtZero: true, ticks: { color: ink, callback: kfmt }, grid: { color: grid } } },
      plugins: { legend, tooltip: { callbacks: { label: (i) => ` ${i.dataset.label}: ${i.parsed.y.toLocaleString()}` } } } },
  });

  // 4. Lines added and removed per day or week (removed below the axis).
  const churn = xs.map((_, i) => apps.reduce((s, a) => [s[0] + a.churn[i][1], s[1] + a.churn[i][2]], [0, 0]));
  charts.codeChurn?.destroy();
  charts.codeChurn = new Chart(document.getElementById("c-code-churn"), {
    type: "bar",
    data: { labels: xs.map(label), datasets: [
      { label: "Added", data: churn.map((c) => c[0]), backgroundColor: "#5f9e6e", borderRadius: 2 },
      { label: "Removed", data: churn.map((c) => -c[1]), backgroundColor: "#d0574b", borderRadius: 2 },
    ] },
    options: { ...common, scales: { x: { stacked: true, ticks: { color: ink, maxTicksLimit: 8 }, grid: { display: false } }, y: { stacked: true, ticks: { color: ink, callback: kfmt }, grid: { color: grid } } },
      plugins: { legend, tooltip: { callbacks: { label: (i) => ` ${i.dataset.label}: ${Math.abs(i.parsed.y).toLocaleString()}` } } } },
  });
}

for (const b of document.querySelectorAll("#code-splits button")) {
  b.addEventListener("click", () => {
    codeSplit = b.dataset.split;
    localStorage.setItem("lfd-code-split", codeSplit);
    if (code) renderCode();
  });
}
for (const b of document.querySelectorAll("#code-ranges button")) {
  b.addEventListener("click", () => {
    codeRange = b.dataset.range;
    localStorage.setItem("lfd-code-range", codeRange);
    loadCode();
  });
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
$("#refresh").addEventListener("click", () => load(true));
// One service per view: hide the others' sections.
if (VIEW !== "railway" && VIEW !== "both") for (const id of ["#railway", "#services", "#railway-note"]) $(id).hidden = true;
if (VIEW === "openai") $("#llm").classList.add("only");
if (VIEW === "github") $("#ranges").hidden = true;
window.addEventListener("lfd-theme", () => {
  if (data) drawCharts();
  if (llm) drawLlmChart();
  if (gcp && gcp.connected) renderGoogle();
  if (code) renderCode();
});
load();
