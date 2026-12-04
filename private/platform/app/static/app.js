// Usage and cost on Railway: all apps (default) or one (?app=<slug>), over 24 hours, 7 or 30 days.
const params = new URLSearchParams(location.search);
const ONLY = params.get("app");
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
const charts = {};

async function load(fresh = false) {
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
window.addEventListener("lfd-theme", () => data && drawCharts());
load();
