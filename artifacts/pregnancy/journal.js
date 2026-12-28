// What a signed-in family keeps on the timeline: photos, notes, to-dos, measurements and ticks,
// shared by the people in one journal. Only on private.learnfromdata.ai/baby/ (and locally, next
// to private/baby): there the API is at ./api/. Everywhere else the page stays generic and this
// only offers the way in.
import { MEASURES } from "./journey.js?v=2";
import { toDay, fromDay, rowAt } from "./timeline.js?v=2";
import { S, h, fmtLong, fmtShort, rowOfDay, rowTitle, nowRow, born, birthOff } from "./app.js?v=2";

const PRIVATE = "https://private.learnfromdata.ai";
const HOSTED = location.hostname === "private.learnfromdata.ai";
const LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const dlg = $("#dlg");
let app, me = "", J = null;   // J: {id, due, birth, name, members, entries}
const MBY = Object.fromEntries(MEASURES.map((m) => [m.k, m]));
const ICON = { note: "📝", todo: "☑️", measure: "🩸", photo: "📷" };

async function api(path, opt = {}) {
  const r = await fetch("api/" + path, { credentials: "same-origin", cache: "no-store", ...opt, headers: opt.body && !(opt.body instanceof FormData) ? { "Content-Type": "application/json" } : undefined });
  if (r.status === 204) return null;
  const body = await r.json().catch(() => null);
  if (!r.ok) throw new Error(typeof body?.detail === "string" ? body.detail : r.status === 401 ? "Your login has ended. Log in again." : r.status === 413 ? "That is too large." : "That did not work. Try again.");
  return body;
}
const send = (method, path, data) => api(path, { method, body: data === undefined ? undefined : JSON.stringify(data) });

function toast(text) {
  $(".toast")?.remove();
  const t = Object.assign(document.createElement("div"), { className: "toast", textContent: text });
  document.body.append(t); setTimeout(() => t.remove(), 3500);
}
const loginHref = () => (HOSTED ? "/login?next=/baby/" : PRIVATE + "/baby/");

// ------------------------------------------------------------------ taking the journal in
function adopt(j) {
  J = j; S.journal = j;
  if (j) {
    S.due = toDay(j.due); S.birth = j.birth ? toDay(j.birth) : null; S.name = j.name;
    S.ticks = {};
    for (const e of j.entries) if (e.kind === "tick" && e.data.done) S.ticks[e.data.key] = 1;
  }
}
const entries = (kind) => J.entries.filter((e) => e.kind === kind);
const short = (email) => email.split("@")[0];
const byLine = (e) => (J.members.length > 1 && e.by ? ` · ${h(short(e.by))}` : "");

export async function initJournal(ctx) {
  app = ctx;
  const acct = $("#acct");
  S.J = { decorate() {}, renderViews, inviteHtml, youHtml, tick, babyWeights: () => [] };
  if (!HOSTED && !LOCAL) {   // the public page: generic, with the way to the journal
    acct.hidden = false; acct.textContent = "Keep a journal"; acct.href = PRIVATE + "/baby/";
    renderViews();
    return true;
  }
  let info;
  try { info = await api("me"); } catch (e) { renderViews(); return true; }
  me = info.email;
  acct.hidden = false;
  if (!me) { acct.textContent = "Log in"; acct.href = loginHref(); renderViews(); return true; }
  acct.textContent = short(me); acct.href = "#"; acct.title = me;
  acct.onclick = (e) => { e.preventDefault(); J ? openSettings() : openStart(); };
  adopt(info.journal);
  Object.assign(S.J, { decorate, babyWeights });
  $("#navPhotos").hidden = !J;
  return true;
}

// ------------------------------------------------------------------ the "you" panel
function inviteHtml() {
  if (J) return "";
  if (!me) return `<p class="hint">Want to keep photos, notes, to-dos and blood values on this timeline, together with your partner? <a href="${loginHref()}" target="_top">${HOSTED || LOCAL ? "Log in" : "Open your journal"}</a>.</p>`;
  return `<p class="hint">You are logged in as ${h(me)}. <a href="#" data-j="start">Start your journal</a> to keep photos, notes, to-dos and blood values here, and share them with your partner.</p>`;
}
function youHtml(summary) {
  const open = entries("todo").filter((e) => !e.data.done).length, ph = entries("photo").length, notes = entries("note").length, vals = entries("measure").length;
  return `<p class="who">${h(J.name || "Your baby")} · ${J.members.map((m) => h(short(m))).join(" & ")}</p>${summary}
    <div class="counts"><span><b>${ph}</b> photo${ph === 1 ? "" : "s"}</span><span><b>${notes}</b> note${notes === 1 ? "" : "s"}</span><span><b>${open}</b> open to-do${open === 1 ? "" : "s"}</span><span><b>${vals}</b> value${vals === 1 ? "" : "s"}</span></div>
    <div class="acts">${nowRow() ? `<button class="pri" type="button" data-go="today">Go to today</button>` : ""}<button type="button" data-j="add">Add to today</button><button type="button" data-j="settings">Settings</button></div>`;
}

// ------------------------------------------------------------------ entries in their rows
function measureText(e) {
  const m = MBY[e.data.k], v = e.data.v2 != null ? `${e.data.v}/${e.data.v2}` : e.data.v;
  return { name: m ? m.n : e.data.n || "Value", val: `${v} ${m ? m.u : e.data.u || ""}`.trim(), flag: flagOf(e) };
}
// A value outside the rough range gets a quiet note, never an alarm.
function flagOf(e) {
  const m = MBY[e.data.k]; if (!m) return "";
  const v = +e.data.v, v2 = +e.data.v2;
  if (m.two) return v >= m.hi || v2 >= m.hi2 ? "above the usual range" : "";
  if (m.lo != null && v < m.lo) return "below the usual range";
  if (m.hi != null && v > m.hi) return "above the usual range";
  return "";
}
function entHtml(e) {
  const date = fmtShort(toDay(e.day));
  if (e.kind === "note") return `<div class="ent"><span class="ic">📝</span><div class="tx"><span>${h(e.data.text)}</span><small>${date}${byLine(e)}</small></div><button class="ed" type="button" data-j="edit" data-id="${e.id}">Edit</button></div>`;
  if (e.kind === "todo") return `<div class="ent${e.data.done ? " done" : ""}"><input type="checkbox" data-todo="${e.id}" aria-label="Done"${e.data.done ? " checked" : ""}><div class="tx"><span>${h(e.data.text)}</span><small>by ${date}${byLine(e)}</small></div><button class="ed" type="button" data-j="edit" data-id="${e.id}">Edit</button></div>`;
  if (e.kind === "measure") { const t = measureText(e); return `<div class="ent"><span class="ic">${MBY[e.data.k]?.who === "baby" ? "👶" : "🩸"}</span><div class="tx"><span>${h(t.name)} <b class="val">${h(t.val)}</b> ${t.flag ? `<i class="flag">${t.flag}</i>` : ""}</span><small>${date}${e.data.note ? " · " + h(e.data.note) : ""}${byLine(e)}</small></div><button class="ed" type="button" data-j="edit" data-id="${e.id}">Edit</button></div>`; }
  return "";
}
function decorate() {
  if (!J) return;
  const by = {};
  for (const e of J.entries) if (e.kind !== "tick") (by[rowOfDay(toDay(e.day)).id] ||= []).push(e);
  for (const el of $$("[data-mine]")) {
    const id = el.dataset.mine, list = by[id] || [], shots = list.filter((e) => e.kind === "photo"), rest = list.filter((e) => e.kind !== "photo");
    el.hidden = false;
    el.innerHTML = `<div class="mine-h"><h4>Your journal</h4><button class="sm" type="button" data-j="add" data-row="${id}" data-kind="photo">+ Photo</button><button class="sm" type="button" data-j="add" data-row="${id}" data-kind="note">+ Note</button><button class="sm" type="button" data-j="add" data-row="${id}" data-kind="todo">+ To-do</button><button class="sm" type="button" data-j="add" data-row="${id}" data-kind="measure">+ Value</button></div>
      ${shots.length ? `<div class="shots">${shots.map((e) => `<button type="button" data-j="photo" data-id="${e.id}" aria-label="Photo, ${fmtShort(toDay(e.day))}"><img loading="lazy" src="api/photos/${e.id}" alt="${h(e.data.caption || "Photo")}" width="${e.data.w}" height="${e.data.h}"></button>`).join("")}</div>` : ""}
      ${rest.length ? `<div class="ents">${rest.map(entHtml).join("")}</div>` : ""}`;
  }
}

// Baby weighings after birth, for the first-year chart: [days after birth, grams].
function babyWeights() {
  if (!J || !born()) return [];
  return entries("measure").filter((e) => e.data.k === "bweight" && toDay(e.day) >= S.birth).map((e) => [toDay(e.day) - S.birth, +e.data.v]);
}

// ------------------------------------------------------------------ the views
function chart(m, list) {
  const pts = list.map((e) => [toDay(e.day), +e.data.v, e.data.v2 != null ? +e.data.v2 : null]);
  const xs = pts.map((p) => p[0]), vals = pts.flatMap((p) => [p[1], p[2]]).filter((v) => v != null);
  if (m?.lo != null) vals.push(m.lo); if (m?.hi != null) vals.push(m.hi); if (m?.hi2 != null) vals.push(m.hi2);
  let lo = Math.min(...vals), hi = Math.max(...vals); const pad = (hi - lo || Math.abs(hi) || 1) * .15; lo -= pad; hi += pad;
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1);
  const x = (d) => 34 + (d - x0) / (x1 - x0) * 276, y = (v) => 104 - (v - lo) / (hi - lo) * 92;
  const line = (i, c) => `<path d="${pts.map((p, k) => (k ? "L" : "M") + x(p[0]).toFixed(1) + " " + y(p[i]).toFixed(1)).join("")}" fill="none" stroke="${c}" stroke-width="2"/>${pts.map((p) => `<circle cx="${x(p[0]).toFixed(1)}" cy="${y(p[i]).toFixed(1)}" r="3.5" fill="${c}" stroke="var(--card)" stroke-width="1.5"/>`).join("")}`;
  let band = "";
  if (m && !m.two && (m.lo != null || m.hi != null)) { const a = y(m.hi ?? hi), b = y(m.lo ?? lo); band = `<rect x="34" y="${a.toFixed(1)}" width="276" height="${Math.max(0, b - a).toFixed(1)}" fill="color-mix(in srgb,var(--teal) 12%,transparent)"/>`; }
  if (m?.two) band = `<line x1="34" x2="310" y1="${y(m.hi).toFixed(1)}" y2="${y(m.hi).toFixed(1)}" stroke="var(--gold)" stroke-dasharray="3 3"/><line x1="34" x2="310" y1="${y(m.hi2).toFixed(1)}" y2="${y(m.hi2).toFixed(1)}" stroke="var(--gold)" stroke-dasharray="3 3"/>`;
  const tick = (v) => `<text x="30" y="${(y(v) + 4).toFixed(1)}" text-anchor="end">${+v.toFixed(v < 10 ? 1 : 0)}</text>`;
  return `<svg viewBox="0 0 320 124" role="img" aria-label="${h(m?.n || "Values")} over time">${band}${tick(lo + pad)}${tick(hi - pad)}${line(1, "var(--rose)")}${pts[0][2] != null ? line(2, "var(--plum)") : ""}<text x="34" y="121">${fmtShort(x0)}</text>${pts.length > 1 ? `<text x="310" y="121" text-anchor="end">${fmtShort(x1)}</text>` : ""}</svg>`;
}
function renderViews() {
  const mm = $("#measMine"), pm = $("#photosMine"), mt = $("#myTodos");
  if (!J) {
    const way = me ? `<a href="#" data-j="start">Start your journal</a>` : `<a href="${loginHref()}" target="_top">${HOSTED || LOCAL ? "Log in" : "Open your journal"}</a>`;
    mm.innerHTML = `<p class="empty"><b>Keep your own values here.</b> In a journal you can note blood results, blood pressure, weight and the baby's growth, each with its date, and see them as a line over time. ${way}.</p>`;
    pm.innerHTML = `<p class="empty"><b>No photos yet.</b> ${way} to keep scans and photos on the timeline.</p>`;
    mt.innerHTML = "";
    return;
  }
  const groups = {};
  for (const e of entries("measure")) (groups[e.data.k === "custom" ? "custom:" + (e.data.n || "") : e.data.k] ||= []).push(e);
  const order = [...MEASURES.map((m) => m.k), ...Object.keys(groups).filter((k) => k.startsWith("custom:"))].filter((k) => groups[k]);
  mm.innerHTML = `<div class="acts" style="display:flex;gap:8px;margin-bottom:16px"><button class="pri" type="button" data-j="add" data-kind="measure">Add a value</button></div>` + (order.length ? `<div class="mgrid">${order.map((k) => {
    const list = groups[k].sort((a, b) => a.day.localeCompare(b.day)), m = MBY[k], last = measureText(list.at(-1));
    return `<div class="mcard"><h3>${h(last.name)}</h3><div class="last">${h(last.val.replace(/ .*/, ""))} <small>${h(last.val.replace(/^\S+ ?/, ""))} · ${fmtShort(toDay(list.at(-1).day))}</small></div>${chart(m, list)}<p class="cap" style="margin:0 0 6px">${m ? m.ref : ""}</p><div class="vals">${[...list].reverse().map((e) => { const t = measureText(e); return `<button type="button" data-j="edit" data-id="${e.id}"><span>${fmtLong(toDay(e.day))}${t.flag ? " · " + t.flag : ""}</span><b>${h(t.val)}</b></button>`; }).join("")}</div></div>`;
  }).join("")}</div>` : `<p class="empty"><b>Nothing measured yet.</b> Add a blood result, your blood pressure or weight, or the baby's weight and length. Each kind gets its own line over time.</p>`);
  const shots = entries("photo").sort((a, b) => a.day.localeCompare(b.day));
  pm.innerHTML = `<div style="margin-bottom:16px"><button class="pri" type="button" data-j="add" data-kind="photo">Add photos</button></div>` + (shots.length ? `<div class="pgrid">${shots.map((e) => `<button type="button" data-j="photo" data-id="${e.id}"><img loading="lazy" src="api/photos/${e.id}" alt="${h(e.data.caption || "Photo")}"><span><b>${rowTitle(rowOfDay(toDay(e.day)))} · ${fmtShort(toDay(e.day))}</b>${h(e.data.caption || "")}</span></button>`).join("")}</div>` : `<p class="empty"><b>No photos yet.</b> The first scan is a good place to start.</p>`);
  const todos = entries("todo").sort((a, b) => (a.data.done - b.data.done) || a.day.localeCompare(b.day));
  mt.innerHTML = `<div class="cl" style="margin-bottom:18px"><div class="cl-h"><h3>Your own to-dos</h3><button class="sm" type="button" data-j="add" data-kind="todo">+ To-do</button></div>${todos.length ? `<div class="ents" style="margin-top:10px">${todos.map(entHtml).join("")}</div>` : `<p class="cap" style="margin:8px 0 0">Nothing of your own yet. The lists below are the page's; add what is yours.</p>`}</div>`;
}
function redraw() { app.refresh(); }

// ------------------------------------------------------------------ ticks, to-dos
async function tick(key, done, rowId) {
  const r = S.rows.find((x) => x.id === rowId), day = fromDay(S.due + (r ? r.from : 0));
  try {
    const e = await send("POST", "entries", { kind: "tick", day, data: { key, done } });
    J.entries = J.entries.filter((x) => x.id !== e.id).concat(e);
  } catch (err) { toast(err.message); }
}
document.addEventListener("change", async (ev) => {
  const id = ev.target.dataset?.todo; if (!id || !J) return;
  const e = J.entries.find((x) => x.id === id);
  try { Object.assign(e, await send("PATCH", "entries/" + id, { data: { ...e.data, done: ev.target.checked } })); redraw(); }
  catch (err) { toast(err.message); ev.target.checked = !ev.target.checked; }
});

// ------------------------------------------------------------------ dialogs
function openDialog(html, cls = "") {
  dlg.className = cls; dlg.innerHTML = html;
  if (!dlg.open) dlg.showModal();
  return dlg;
}
dlg.addEventListener("click", (e) => { if (e.target === dlg || e.target.closest("[data-close]")) dlg.close(); });
const fail = (err) => { const p = $(".err", dlg); if (p) p.textContent = err.message; };
const busy = (on) => $$("button", dlg).forEach((b) => (b.disabled = on));

// The day a new entry gets: today when it falls in that row, else the row's first day.
function defaultDay(rowId) {
  const r = S.rows.find((x) => x.id === rowId);
  if (!r) return fromDay(S.today);
  const t = S.today - S.due;
  return fromDay(S.due + (t >= r.from && t < Math.max(r.to, r.from + 1) ? t : r.from));
}
const measureFields = (d = {}) => {
  const k = d.k || "hb", m = MBY[k];
  return `<label>What<select name="k">${["you", "baby"].map((who) => `<optgroup label="${who === "you" ? "You" : "The baby"}">${MEASURES.filter((x) => x.who === who).map((x) => `<option value="${x.k}"${x.k === k ? " selected" : ""}>${x.n} (${x.u})</option>`).join("")}</optgroup>`).join("")}<option value="custom"${k === "custom" ? " selected" : ""}>Something else</option></select></label>
    <div class="two2" id="customF"${k === "custom" ? "" : " hidden"}><label>Name<input type="text" name="n" maxlength="60" value="${h(d.n || "")}"></label><label>Unit<input type="text" name="u" maxlength="20" value="${h(d.u || "")}"></label></div>
    <div class="two2"><label><span id="v1l">${m?.two ? "Upper (systolic)" : "Value"}</span><input type="number" name="v" step="any" inputmode="decimal" required value="${h(d.v ?? "")}"></label><label id="v2w"${m?.two ? "" : " hidden"}>Lower (diastolic)<input type="number" name="v2" step="any" inputmode="decimal" value="${h(d.v2 ?? "")}"></label></div>
    <p class="refn" id="refn">${m ? m.ref : ""}</p>
    <label>Note (optional)<input type="text" name="note" maxlength="200" value="${h(d.note || "")}"></label>`;
};
const KINDS = [["photo", "Photo"], ["note", "Note"], ["todo", "To-do"], ["measure", "Value"]];
function fieldsFor(kind, d = {}) {
  if (kind === "note") return `<label>Note<textarea name="text" maxlength="5000" required placeholder="How it went, what was said, how you feel">${h(d.text || "")}</textarea></label>`;
  if (kind === "todo") return `<label>To do<input type="text" name="text" maxlength="300" required value="${h(d.text || "")}" placeholder="Order the pram"></label>`;
  if (kind === "measure") return measureFields(d);
  return `<label>Photos<input type="file" name="files" accept="image/*" multiple required></label><label>Caption (optional)<input type="text" name="caption" maxlength="300"></label>`;
}
function openAdd(rowId, kind = "note") {
  let day = defaultDay(rowId);
  const draw = (k) => {
    openDialog(`<form id="ef"><h3>Add to your journal</h3>
      <span class="seg" role="group" aria-label="Kind">${KINDS.map(([v, l]) => `<button type="button" data-kind="${v}" aria-pressed="${v === k}">${l}</button>`).join("")}</span>
      <label>${k === "todo" ? "By when" : "Date"}<input type="date" name="day" required value="${day}"></label>
      <div id="kf">${fieldsFor(k)}</div>
      <p class="err"></p><div class="acts"><button type="button" data-close>Cancel</button><button class="pri" type="submit">Save</button></div></form>`);
    $("#ef").dataset.kind = k;
    $$("#ef .seg button").forEach((b) => (b.onclick = () => { day = $("#ef [name=day]").value || day; draw(b.dataset.kind); }));
    $("#ef").onsubmit = (e) => { e.preventDefault(); save(null); };
    wireMeasure();
  };
  draw(kind);
}
function openEdit(id) {
  const e = J.entries.find((x) => x.id === id); if (!e) return;
  openDialog(`<form id="ef"><h3>${{ note: "Note", todo: "To-do", measure: "Value", photo: "Photo" }[e.kind]}</h3>
    <label>${e.kind === "todo" ? "By when" : "Date"}<input type="date" name="day" required value="${e.day}"></label>
    <div id="kf">${e.kind === "photo" ? `<label>Caption<input type="text" name="caption" maxlength="300" value="${h(e.data.caption || "")}"></label>` : fieldsFor(e.kind, e.data)}</div>
    <p class="err"></p><div class="acts"><button type="button" class="danger l" id="del">Delete</button><button type="button" data-close>Cancel</button><button class="pri" type="submit">Save</button></div></form>`);
  $("#ef").dataset.kind = e.kind;
  $("#ef").onsubmit = (ev) => { ev.preventDefault(); save(e); };
  $("#del").onclick = async () => {
    if (!confirm("Delete this for good?")) return;
    busy(true);
    try { await send("DELETE", "entries/" + e.id); J.entries = J.entries.filter((x) => x !== e); dlg.close(); redraw(); } catch (err) { busy(false); fail(err); }
  };
  wireMeasure();
}
function wireMeasure() {
  const sel = $("#ef [name=k]"); if (!sel) return;
  sel.onchange = () => {
    const m = MBY[sel.value];
    $("#customF").hidden = sel.value !== "custom"; $("#v2w").hidden = !m?.two;
    $("#v1l").textContent = m?.two ? "Upper (systolic)" : "Value"; $("#refn").textContent = m ? m.ref : "";
  };
}
// Photos are scaled down here first: quicker to send, and it reads formats the server may not.
async function shrink(file) {
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const k = Math.min(1, 1600 / Math.max(bmp.width, bmp.height));
    const c = Object.assign(document.createElement("canvas"), { width: Math.round(bmp.width * k), height: Math.round(bmp.height * k) });
    c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
    const blob = await new Promise((res) => c.toBlob(res, "image/jpeg", .88));
    return blob || file;
  } catch (e) { return file; }
}
async function save(existing) {
  const form = $("#ef"), kind = form.dataset.kind, fd = new FormData(form), day = fd.get("day");
  $(".err", dlg).textContent = "";
  let data;
  if (kind === "note") data = { text: fd.get("text").trim() };
  else if (kind === "todo") data = { text: fd.get("text").trim(), done: existing ? !!existing.data.done : false };
  else if (kind === "measure") {
    const k = fd.get("k"), v = parseFloat(fd.get("v")), v2 = parseFloat(fd.get("v2"));
    if (!isFinite(v)) return fail(new Error("Enter a number."));
    data = { k, v, ...(MBY[k]?.two && isFinite(v2) ? { v2 } : {}), ...(k === "custom" ? { n: fd.get("n").trim() || "Value", u: fd.get("u").trim() } : {}), ...(fd.get("note").trim() ? { note: fd.get("note").trim() } : {}) };
    if (MBY[k]?.two && !isFinite(v2)) return fail(new Error("Blood pressure has two numbers."));
  }
  busy(true);
  try {
    if (existing) {
      Object.assign(existing, await send("PATCH", "entries/" + existing.id, { day, data: kind === "photo" ? { caption: fd.get("caption") } : data }));
    } else if (kind === "photo") {
      const files = fd.getAll("files").filter((x) => x && x.size);
      for (const [i, file] of files.entries()) {
        $(".err", dlg).textContent = files.length > 1 ? `Sending ${i + 1} of ${files.length}…` : "Sending…";
        const up = new FormData();
        up.append("file", await shrink(file), "photo.jpg"); up.append("day", day); up.append("caption", fd.get("caption") || "");
        J.entries.push(await api("photos", { method: "POST", body: up }));
      }
    } else J.entries.push(await send("POST", "entries", { kind, day, data }));
    dlg.close(); redraw();
  } catch (err) { busy(false); fail(err); redraw(); }
}
function openPhoto(id) {
  const e = J.entries.find((x) => x.id === id); if (!e) return;
  openDialog(`<img src="api/photos/${e.id}" alt="${h(e.data.caption || "Photo")}"><div class="dbody"><div><b>${rowTitle(rowOfDay(toDay(e.day)))} · ${fmtLong(toDay(e.day))}</b>${byLine(e)}<p style="margin:4px 0 0">${h(e.data.caption || "")}</p></div><div class="acts"><button type="button" class="l" data-j="edit" data-id="${e.id}">Edit</button><button type="button" class="pri" data-close>Close</button></div></div>`, "photo");
}
function openStart() {
  const guess = S.due != null ? fromDay(S.due) : "";
  openDialog(`<form id="sf"><h3>Start your journal</h3><p class="refn" style="font-size:14.5px">One journal for your family. You can invite your partner afterwards, and delete everything whenever you like.</p>
    <label>Due date<input type="date" name="due" required value="${guess}"></label>
    <p class="refn">No due date yet? Enter the day you hope for; you can change it later. If the baby is already here, enter the birth date in both.</p>
    <label>Birth date (once the baby is born)<input type="date" name="birth" value="${born() ? fromDay(S.birth) : ""}"></label>
    <label>The baby's name or nickname (optional)<input type="text" name="name" maxlength="80"></label>
    <p class="err"></p><div class="acts"><button type="button" data-close>Cancel</button><button class="pri" type="submit">Start</button></div></form>`);
  $("#sf").onsubmit = async (e) => {
    e.preventDefault(); const fd = new FormData(e.target); busy(true);
    try { adopt(await send("POST", "journal", { due: fd.get("due"), birth: fd.get("birth") || null, name: fd.get("name") })); after(); dlg.close(); app.goToday(false); }
    catch (err) { busy(false); fail(err); }
  };
}
function after() { Object.assign(S.J, { decorate, babyWeights }); $("#navPhotos").hidden = !J; redraw(); }
function openSettings() {
  openDialog(`<form id="sf"><h3>Your journal</h3>
    <label>The baby's name or nickname<input type="text" name="name" maxlength="80" value="${h(J.name)}"></label>
    <div class="two2"><label>Due date<input type="date" name="due" required value="${J.due}"></label><label>Birth date<input type="date" name="birth" value="${J.birth || ""}"></label></div>
    <p class="refn">Once you enter the birth date, the first year hangs from that day.</p>
    <p class="err"></p><div class="acts"><button class="pri" type="submit">Save</button></div><hr>
    <label>Who shares this journal</label>
    <div class="members">${J.members.map((m) => `<div><span>${h(m)}${m === me ? " (you)" : ""}</span><button type="button" class="sm" data-rm="${h(m)}">${m === me ? "Leave" : "Remove"}</button></div>`).join("")}</div>
    <div class="two2" style="grid-template-columns:1fr auto;align-items:end"><label>Invite by the email of their Google login<input type="email" id="inv" placeholder="partner@example.com"></label><button type="button" id="invB">Invite</button></div>
    <p class="refn">They log in on this page with that address and see the same journal. Nothing is sent to them: tell them yourself.</p><hr>
    <div class="acts"><button type="button" class="danger l" id="wipe">Delete the journal</button><a class="btn" href="/logout" target="_top">Log out</a><button type="button" data-close>Close</button></div></form>`);
  $("#sf").onsubmit = async (e) => {
    e.preventDefault(); const fd = new FormData(e.target); busy(true);
    try { const entriesNow = J.entries; adopt({ ...(await send("PATCH", "journal", { name: fd.get("name"), due: fd.get("due"), birth: fd.get("birth") || null })) }); J.entries = J.entries || entriesNow; dlg.close(); redraw(); }
    catch (err) { busy(false); fail(err); }
  };
  $("#invB").onclick = async () => {
    const email = $("#inv").value.trim(); if (!email) return;
    try { adopt(await send("POST", "journal/members", { email })); openSettings(); toast(email + " can now open this journal"); } catch (err) { fail(err); }
  };
  $$("[data-rm]", dlg).forEach((b) => (b.onclick = async () => {
    const m = b.dataset.rm;
    if (!confirm(m === me ? "Leave this journal? You will no longer see it." : `Remove ${m} from this journal?`)) return;
    try { const j = await send("DELETE", "journal/members/" + encodeURIComponent(m)); if (m === me || !j) return gone(); adopt(j); openSettings(); } catch (err) { fail(err); }
  }));
  $("#wipe").onclick = async () => {
    if (prompt("This deletes every photo, note, to-do and value in this journal, for everyone who shares it. Type DELETE to go ahead.") !== "DELETE") return;
    try { await send("DELETE", "journal"); gone(); } catch (err) { fail(err); }
  };
}
// The journal is gone (deleted or left): back to the generic page.
function gone() {
  J = null; S.journal = null; S.ticks = {}; $("#navPhotos").hidden = true;
  Object.assign(S.J, { decorate() {}, babyWeights: () => [] });
  dlg.close(); app.loadLocalDate(); redraw();
}

document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-j]"); if (!b) return;
  const a = b.dataset.j;
  if (a === "start") { e.preventDefault(); openStart(); }
  else if (!J) return;
  else if (a === "add") openAdd(b.dataset.row || nowRow()?.id, b.dataset.kind || "note");
  else if (a === "edit") openEdit(b.dataset.id);
  else if (a === "photo") openPhoto(b.dataset.id);
  else if (a === "settings") openSettings();
});
