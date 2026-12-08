// Code Analysis: lines of code of all repos (default) or one (#<slug>), over time, split by
// repo, part, language or feature, from each repo's git history (app/code.py). Visitors see the
// studio's apps as a demo; signed-in users add their own repos ("Your repos", api/repos).
const params = new URLSearchParams(location.search);
const fromHash = () => {
  const s = decodeURIComponent(location.hash.slice(1));
  return s && s !== "all" ? s : params.get("app") || null;
};
let ONLY = fromHash();
const SERVICE_COLORS = ["#c9962f", "#d0574b", "#5f9e6e", "#6f95c4", "#a77bc2", "#c27b4f", "#4fa3a5", "#9a8f5a", "#b5667f", "#7c8a99"];
// app.js runs before Chart.js (index.html): placeholders and data requests need not wait for it,
// drawing the charts does.
const chartReady = new Promise((r) => (document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", r) : r()));
const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const charts = {};
// localStorage can throw (blocked storage in a frame): fall back to defaults.
const stored = (k) => {
  try {
    return localStorage.getItem(k);
  } catch {
    return null;
  }
};
const store = (k, v) => {
  try {
    localStorage.setItem(k, v);
  } catch {}
};

function kpi(label, value, sub) {
  const box = el("div", "kpi");
  box.append(el("p", "kpi-label", label), el("p", "kpi-value", value));
  if (sub) box.append(el("p", "kpi-sub", sub));
  return box;
}

// Placeholder rows until a table's data is in: a header and `n` rows as tall as real ones.
function skelTable(table, n) {
  const row = (tag) => {
    const tr = el("tr");
    const c = el(tag);
    c.colSpan = 6;
    c.append(el("span", "skel-text", "\u00a0"));
    tr.append(c);
    return tr;
  };
  table.replaceChildren(el("thead", "skel"), el("tbody", "skel"));
  table.tHead.append(row("th"));
  table.tBodies[0].append(...Array.from({ length: n }, () => row("td")));
}
for (const id of ["code-table", "code-latest", "code-commits"]) skelTable($(`#${id}`), 10);
for (const id of ["health-dead", "health-dup", "health-long"]) skelTable($(`#${id}`), 10);

let code = null;
let codeRange = stored("lfd-code-range") || "30d";
let codeSplit = stored("lfd-code-split") || (ONLY ? "part" : "app");
if (ONLY && codeSplit === "app") codeSplit = "part";

async function loadCode() {
  document.body.classList.add("loading");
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
    if (!code) ["#code-kpis", "#code-table", "#code-latest", "#code-commits"].forEach((id) => $(id).replaceChildren());
    document.body.classList.remove("wait-code");
    return;
  } finally {
    document.body.classList.remove("loading");
  }
  await chartReady;
  renderCode();
  document.body.classList.remove("wait-code");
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

function renderSwitch() {
  const nav = $("#switch");
  nav.replaceChildren();
  if (!code || code.apps.length < 2) return;
  const link = (slug, label, color, locked) => {
    const a = el("a");
    a.href = `#${slug}`;
    if ((slug === "all" && !ONLY) || slug === ONLY) a.setAttribute("aria-current", "page");
    if (color) {
      const dot = el("span", "dot");
      dot.style.background = color;
      a.append(dot);
    }
    a.append(el("span", "", label));
    if (locked) a.append(el("span", "lock", "private"));
    return a;
  };
  nav.append(link("all", `All ${noun()}s`));
  for (const a of code.apps) nav.append(link(a.slug, a.name, a.color, a.private));
  // Keep the picked one in view on the scrolling line.
  const cur = nav.querySelector("[aria-current]");
  if (cur && cur.offsetLeft + cur.offsetWidth > nav.clientWidth) nav.scrollLeft = cur.offsetLeft - 24;
}

function renderCode() {
  if (ONLY && !code.apps.some((a) => a.slug === ONLY)) ONLY = null;
  renderSwitch();
  const apps = ONLY ? code.apps.filter((a) => a.slug === ONLY) : code.apps;
  const app = ONLY ? apps[0] : null;
  $("#kicker").textContent = `Code Analysis · ${app ? app.github : `all ${noun()}s`}${me && me.mode === "demo" ? " · demo" : ""}`;
  $("#title").textContent = app ? `${app.name}: lines of code` : "Lines of code";
  for (const b of document.querySelectorAll("#code-splits button")) {
    b.hidden = ONLY && b.dataset.split === "app";
    if (b.dataset.split === "app") b.textContent = noun() === "repo" ? "Repo" : "App";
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
    kpi("Lines now", now.toLocaleString(), app ? `${app.commitsTotal.toLocaleString()} commits` : `${apps.length} ${apps.length === 1 ? "repo" : "repos"}`),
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
  for (const h of [{ app: noun() === "repo" ? "Repo" : "App", part: "Part", language: "Language", feature: "Feature" }[codeSplit], "Start", "Now", "Change", "%", "Share"]) head.append(el("th", "", h));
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

  // Latest commits (whatever the range) and the biggest ones in the range
  const latest = apps.flatMap((a) => (a.latest || []).map((c) => ({ ...c, app: a }))).sort((x, y) => y.ts - x.ts).slice(0, 50);
  commitTable($("#code-latest"), latest, app, true, "No commits yet");
  const big = apps.flatMap((a) => a.biggest.map((c) => ({ ...c, app: a }))).sort((x, y) => Math.abs(y.added - y.removed) - Math.abs(x.added - x.removed)).slice(0, 50);
  commitTable($("#code-commits"), big, app, false, "No commits in this range");
  drawCodeCharts(cats, apps);
}

// Commit messages show on one line, cut with an ellipsis; holding one (touch or mouse) shows it
// in full, and holding again cuts it again. A short tap still opens the commit on GitHub.
function holdToExpand(cell, link) {
  let timer = null;
  let held = false;
  const cancel = () => clearTimeout(timer);
  cell.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    held = false;
    timer = setTimeout(() => {
      held = true;
      cell.classList.toggle("full");
    }, 450);
  });
  for (const ev of ["pointerup", "pointerleave", "pointercancel"]) cell.addEventListener(ev, cancel);
  link.addEventListener("click", (e) => {
    if (held) {
      e.preventDefault();
      held = false;
    }
  });
  cell.addEventListener("contextmenu", (e) => held && e.preventDefault());
}

// A table of commits: repo (when showing all), subject linking to GitHub, when, lines added, removed, net.
// `exact` shows the date and time (latest commits), else the day.
function commitTable(table, list, app, exact, empty) {
  const when = (ts) => {
    const d = new Date(ts * 1000);
    return exact
      ? d.toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })
      : d.toLocaleDateString([], { day: "numeric", month: "short" });
  };
  const rows = list.map((c) => {
    const cells = [];
    if (!app) {
      const td = el("td");
      const dot = el("span", "dot");
      dot.style.background = c.app.color;
      td.append(dot, el("span", "", c.app.name));
      cells.push(td);
    }
    const sub = el("td", "subject");
    const a = el("a", "", c.subject);
    a.href = `https://github.com/${c.app.github}/commit/${c.sha}`;
    a.target = "_blank";
    a.rel = "noopener";
    a.title = c.subject;
    sub.append(a);
    holdToExpand(sub, a);
    const d = c.added - c.removed;
    const t = el("td", "muted", when(c.ts));
    t.title = ago(c.ts);
    cells.push(sub, t, el("td", "num", `+${c.added.toLocaleString()}`), el("td", "num", `−${c.removed.toLocaleString()}`),
      el("td", `num ${d < 0 ? "delta-up" : d > 0 ? "delta-down" : ""}`, signed(d)));
    return cells;
  });
  fillTable(table, [...(app ? [] : [noun() === "repo" ? "Repo" : "App"]), "Commit", "When", "Added", "Removed", "Net"], rows, empty);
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
    store("lfd-code-split", codeSplit);
    if (code) renderCode();
  });
}
for (const b of document.querySelectorAll("#code-ranges button")) {
  b.addEventListener("click", () => {
    codeRange = b.dataset.range;
    store("lfd-code-range", codeRange);
    loadCode();
loadHealth();
  });
}


// ---- Code health at each app's newest commit: dead code, duplication, longest files (app/health.py).
let health = null;

async function loadHealth() {
  try {
    const res = await fetch("api/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    health = await res.json();
    $("#health-error").hidden = true;
  } catch (err) {
    $("#health-error").textContent = `Could not load code health: ${err.message}`;
    $("#health-error").hidden = false;
    ["#health-kpis", "#health-dead", "#health-dup", "#health-long"].forEach((id) => $(id).replaceChildren());
    document.body.classList.remove("wait-health");
    return;
  }
  renderHealth();
  document.body.classList.remove("wait-health");
}

const ghLink = (app, path, line) => {
  const a = el("a", "", line > 1 ? `${path}:${line}` : path);
  a.href = `https://github.com/${app.github}/blob/${app.head}/${path}${line > 1 ? `#L${line}` : ""}`;
  a.target = "_blank";
  a.rel = "noopener";
  return a;
};
// A file path on one line, cut at the start so the file name stays in view; hold to see it whole.
const pathCell = (app, path, line) => {
  const td = el("td", "path");
  const a = ghLink(app, path, line);
  a.title = a.textContent;
  td.append(a);
  holdToExpand(td, a);
  return td;
};
const appCell = (app) => {
  const td = el("td");
  const dot = el("span", "dot");
  dot.style.background = app.color;
  td.append(dot, el("span", "", app.name));
  return td;
};
// Long tables show 10 rows, then "Show more" adds 10 at a time; "Show less" folds back.
const PAGE = 10;
function paginate(table) {
  const wrap = table.closest(".table-wrap");
  wrap.nextElementSibling?.classList.contains("more-row") && wrap.nextElementSibling.remove();
  const rows = [...table.tBodies[0].rows].filter((r) => !r.classList.contains("total"));
  if (rows.length <= PAGE) return;
  let shown = PAGE;
  const bar = el("div", "more-row");
  const more = el("button", "ghost more-btn");
  const less = el("button", "ghost more-btn");
  less.textContent = "Show less";
  bar.append(more, less);
  wrap.after(bar);
  const apply = () => {
    rows.forEach((r, i) => (r.hidden = i >= shown));
    const left = rows.length - shown;
    more.hidden = left <= 0;
    more.textContent = `Show ${Math.min(PAGE, left)} more · ${rows.length} in all`;
    less.hidden = shown <= PAGE;
  };
  more.onclick = () => { shown += PAGE; apply(); };
  less.onclick = () => {
    shown = PAGE;
    apply();
    table.closest(".panel").scrollIntoView({ block: "nearest" });
  };
  apply();
}

function fillTable(table, heads, rows, empty) {
  table.replaceChildren();
  const tr = el("tr");
  for (const h of heads) tr.append(el("th", "", h));
  table.append(el("thead"));
  table.tHead.append(tr);
  const body = el("tbody");
  if (!rows.length) {
    const td = el("td", "muted", empty);
    td.colSpan = heads.length;
    const r = el("tr");
    r.append(td);
    body.append(r);
  }
  for (const cells of rows) {
    const r = el("tr");
    r.append(...cells);
    body.append(r);
  }
  table.append(body);
  paginate(table);
}

function renderHealth() {
  const apps = health.apps.filter((a) => (!ONLY || a.slug === ONLY));
  const ready = apps.filter((a) => a.ready);
  if (ready.length < apps.length) setTimeout(loadHealth, 15000);
  const one = ONLY ? apps[0] : null;
  $("#health-head").textContent = one && one.head ? `at ${one.head.slice(0, 7)}` : "";
  const sum = (f) => ready.reduce((s, a) => s + f(a.health), 0);
  const sig = sum((h) => h.duplication.significantLines);
  const dupPct = sig ? (100 * sum((h) => h.duplication.duplicatedLines)) / sig : 0;
  const deadBox = kpi("Dead code", `${sum((h) => h.dead.lines).toLocaleString()} lines`,
    `${sum((h) => h.dead.count)} candidates, plus ${sum((h) => h.dead.testsOnlyLines).toLocaleString()} lines only tests use`);
  const dupBox = kpi("Duplicated", `${dupPct.toFixed(1)}%`, `${sum((h) => h.duplication.duplicatedLines).toLocaleString()} of ${sig.toLocaleString()} significant lines`);
  const longBox = kpi("Files over 800 lines", sum((h) => h.longest.over800).toLocaleString(), `${sum((h) => h.longest.over500).toLocaleString()} over 500`);
  const longest = ready.flatMap((a) => a.health.longest.files.map((f) => ({ ...f, app: a }))).sort((x, y) => y.lines - x.lines);
  const top = longest[0];
  const topBox = kpi("Longest file", top ? `${top.lines.toLocaleString()} lines` : "–", top ? top.path.split("/").pop() : "");
  topBox.querySelector(".kpi-sub")?.classList.add("clip");
  $("#health-kpis").replaceChildren(deadBox, dupBox, longBox, topBox);
  if (!ready.length) {
    for (const id of ["#health-dead", "#health-dup", "#health-long"]) fillTable($(id), [""], [], "Analysing the newest commit…");
    return;
  }
  const withApp = (cells, a) => (one ? cells : [appCell(a), ...cells]);
  const appHead = one ? [] : [noun() === "repo" ? "Repo" : "App"];

  const dead = ready.flatMap((a) => a.health.dead.items.map((i) => ({ ...i, app: a })))
    .sort((x, y) => (x.where === y.where ? y.lines - x.lines : x.where === "nowhere" ? -1 : 1)).slice(0, 100);
  fillTable($("#health-dead"), [...appHead, "Where", "What", "Lines", "Used by"], dead.map((i) => {
    const where = pathCell(i.app, i.path, i.line);
    const tag = el("td");
    tag.append(el("span", "tag", i.where));
    return withApp([where, el("td", "", `${i.name} (${i.kind})`), el("td", "num", i.lines.toLocaleString()), tag], i.app);
  }), "No dead code found");

  const dups = ready.flatMap((a) => a.health.duplication.blocks.map((b) => ({ ...b, app: a })))
    .sort((x, y) => y.significant - x.significant).slice(0, 100);
  fillTable($("#health-dup"), [...appHead, "Block", "Also at", "Lines"], dups.map((b) => {
    const a = pathCell(b.app, b.a.path, b.a.line);
    const c = pathCell(b.app, b.b.path, b.b.line);
    return withApp([a, c, el("td", "num", b.lines.toLocaleString())], b.app);
  }), "No duplicated blocks");

  fillTable($("#health-long"), [...appHead, "File", "Part", "Feature", "Lines"], longest.slice(0, 100).map((f) => {
    const p = pathCell(f.app, f.path, 1);
    const n = el("td", `num ${f.lines > 800 ? "delta-down" : ""}`, f.lines.toLocaleString());
    return withApp([p, el("td", "muted", f.part), el("td", "muted", f.feature), n], f.app);
  }), "No files");
}

window.addEventListener("lfd-theme", () => {
  if (code) renderCode();
});
window.addEventListener("hashchange", () => {
  ONLY = fromHash();
  if (ONLY && codeSplit === "app") codeSplit = "part";
  if (code) renderCode();
  if (health) renderHealth();
});

// ---- Who is looking: the demo (the studio's apps), the owner, or a user with repos of their own.
let me = null;
const noun = () => (me && me.mode === "connected" ? "repo" : "app");

async function loadMe() {
  try {
    const res = await fetch("api/me");
    if (res.ok) me = await res.json();
  } catch {}
  renderMe();
}

function renderMe() {
  const banner = $("#banner");
  banner.replaceChildren();
  banner.hidden = !me || me.mode !== "demo";
  if (me && me.mode === "demo") {
    const action = el("button", "primary", me.signedIn ? "Add your repo" : "Log in");
    action.type = "button";
    action.onclick = me.signedIn ? openRepos : () => ((window.top || window).location.href = me.loginUrl);
    banner.append(
      el("span", "banner-tag", "Demo"),
      el("span", "", me.signedIn
        ? "These are the studio's own apps. Add a GitHub repo of yours, public or private, to analyse it instead."
        : "These are the studio's own apps. Log in to analyse your own GitHub repos, public or private."),
      el("span", "spacer"),
      action,
    );
  }
  $("#repos-open").hidden = !(me && me.canAddRepos);
}

const reposDlg = $("#repos");
const repoMsg = (text, bad) => {
  const m = $("#repo-msg");
  m.textContent = text;
  m.className = bad ? "bad" : "";
  m.hidden = !text;
};

// One compact row per connected repo: status dot, name (opens it here), GitHub link, last read,
// Disconnect (the studio's apps: off until connected again; yours: removed). Details on hover.
function connectionRow(c) {
  const li = el("li", c.connected ? "" : "off");
  const detail = { ok: "Up to date", reading: "Reading its history…", error: `Can't be read: ${c.detail || "unknown error"}`,
                   off: "Disconnected: not read, not shown" }[c.status];
  li.title = `${detail}\n${c.private ? "Private, " : ""}${c.via}`;
  const dot = el("span", `dot ${c.status}`);
  const name = el("a", "name", c.name);
  if (c.connected) {
    name.href = `#${c.slug}`;
    name.onclick = () => reposDlg.close();
  }
  const gh = el("a", "gh", "GitHub ↗");
  gh.href = c.url;
  gh.target = "_blank";
  gh.rel = "noopener";
  gh.title = c.github;
  const when = el("span", `when ${c.status}`,
    { ok: c.readAt ? ago(c.readAt) : "", reading: "reading…", error: "can't read", off: "off" }[c.status]);
  const btn = el("button", "act", c.connected ? "Disconnect" : "Connect");
  btn.type = "button";
  btn.onclick = async () => {
    if (c.connected && btn.dataset.sure !== "1") {
      btn.dataset.sure = "1";
      btn.textContent = "Sure?";
      btn.classList.add("sure");
      return;
    }
    btn.disabled = true;
    try {
      const res = c.kind === "yours"
        ? await fetch(`api/repos/${c.id}`, { method: "DELETE" })
        : await fetch(`api/studio/${c.slug}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ on: !c.connected }),
          });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
      if (location.hash === `#${c.slug}`) location.hash = "";
      repoMsg("");
      await refreshAll();
    } catch (err) {
      repoMsg(err.message, true);
      btn.disabled = false;
    }
  };
  li.append(dot, name, gh, el("span", "spacer"), when, btn);
  return li;
}

function renderRepoList() {
  $("#repo-list").replaceChildren(...(me.connections || []).map(connectionRow));
  const full = me.repos.length >= me.maxRepos;
  $("#repo-fields").hidden = full;
  $("#repo-private").hidden = full || !me.canStoreTokens;
  if (full) repoMsg(`Up to ${me.maxRepos} repos: disconnect one to add another.`);
}

function openRepos() {
  if (!me) return;
  $("#repos-form").reset();
  repoMsg("");
  renderRepoList();
  reposDlg.showModal();
}

async function refreshAll() {
  await loadMe();
  if (reposDlg.open) renderRepoList();
  await Promise.all([loadCode(), loadHealth()]);
}

$("#repos-open").onclick = openRepos;
$("#repos-close").onclick = () => reposDlg.close();
$("#repos-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const btn = $("#repo-add");
  btn.disabled = true;
  repoMsg("Checking on GitHub…");
  try {
    const res = await fetch("api/repos", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo: $("#repo-name").value, token: $("#repo-token").value }),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
    $("#repos-form").reset();
    location.hash = body.slug;
    await refreshAll();
    repoMsg(`Added ${body.github}: reading it now.`);
  } catch (err) {
    repoMsg(err.message, true);
  } finally {
    btn.disabled = false;
  }
};

loadMe().then(() => {
  loadCode();
  loadHealth();
});
