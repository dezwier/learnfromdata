// The page around the 3D brain: part cards, journeys, messenger chemicals, and the links in the text.
import { PARTS, GROUPS, LOBES, NODES, JOURNEYS, TRANSMITTERS } from "./content.js?v=1";
import { createBrain, loadModel } from "./brain.js?v=1";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const h = (tag, attrs = {}, html = "") => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) el.setAttribute(k, v);
  el.innerHTML = html;
  return el;
};
const byId = new Map(PARTS.map((p) => [p.id, p]));
const SHORT = {
  broca: "Broca's area", sts: "Superior temporal gyrus", striatum: "Striatum", basalforebrain: "Basal forebrain",
  mtl: "Entorhinal cortex", temporal: "Temporal cortex", v1: "Visual cortex (V1)", visual: "Visual areas",
  retina: "Retina", somato: "Touch strip", motor: "Motor cortex", parietal: "Parietal cortex",
  auditory: "Auditory cortex", lgn: "LGN", prefrontal: "Prefrontal cortex", scn: "Body clock (SCN)",
  vta: "VTA", acc: "Anterior cingulate", pcc: "Posterior cingulate", medulla: "Medulla",
};
const short = (id) => SHORT[id] || byId.get(id)?.name || id;
const isCortex = (p) => !!p.labels;

const stage = $("#stage");
let brain = null;
let wanted = null; // what the brain should show; applied again once it has loaded
const show = (opts) => { wanted = opts; if (opts) brain?.show(opts); else brain?.clear(); };
let current = null; // {kind:"part", id} | {kind:"journey", j, i} | {kind:"set", el}

// ───────────── render: parts
const partsBox = $("#parts-list");
for (const g of GROUPS) {
  const sec = h("section", { class: "group" }, `<h3>${g.title}</h3><p class="cap">${g.note}</p>`);
  for (const p of PARTS.filter((x) => x.group === g.id)) {
    const card = h("article", { class: "part", "data-id": p.id, id: "part-" + p.id });
    card.style.setProperty("--c", p.color);
    card.innerHTML = `
      <button class="part-head" aria-expanded="false">
        <i class="dot"></i><span class="nm"><b>${p.name}</b><em>${p.plain}</em></span><span class="chev" aria-hidden="true"></span>
      </button>
      <div class="part-body" hidden>
        <p>${p.does}</p>
        ${p.damage ? `<p class="dmg"><b>When it fails</b> ${p.damage}</p>` : ""}
        <ul>${p.facts.map((f) => `<li>${f}</li>`).join("")}</ul>
      </div>`;
    $(".part-head", card).addEventListener("click", () => selectPart(p.id, "card"));
    sec.append(card);
  }
  partsBox.append(sec);
}
$("#n-parts").textContent = PARTS.length;

// ───────────── render: journeys
const journeysBox = $("#journeys-list");
for (const j of JOURNEYS) {
  const art = h("article", { class: "journey", "data-id": j.id, id: "journey-" + j.id });
  art.style.setProperty("--c", j.color);
  art.innerHTML = `
    <header><div><h3>${j.title}</h3><p class="cap">${j.time}</p></div><button class="play pri">▶ Play on the brain</button></header>
    <p>${j.intro}</p>
    <ol class="steps">${j.steps.map((s, i) => `<li data-i="${i}" tabindex="0"><span class="n">${i + 1}</span><div>${s.t}</div></li>`).join("")}</ol>`;
  $(".play", art).addEventListener("click", () => (current?.kind === "journey" && current.j === j ? clearAll() : showStep(j, 0, true)));
  for (const li of $$(".steps li", art)) {
    const go = () => showStep(j, +li.dataset.i, false);
    li.addEventListener("click", go);
    li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
  }
  journeysBox.append(art);
}

// ───────────── render: messenger chemicals
const chemBox = $("#chem-list");
for (const t of TRANSMITTERS) {
  const row = h("button", { class: "chem" + (t.on.length ? "" : " everywhere") }, `<b>${t.name}</b><span>${t.role}</span><em>${t.note}</em><i>${t.on.length ? "Show where it comes from" : "Made all over the brain"}</i>`);
  if (t.on.length) row.addEventListener("click", () => showSet(row, { on: t.on, view: t.view, hide: t.hide || null, glass: t.hide ? 0.6 : 0.86 }, t.name));
  else row.disabled = true;
  chemBox.append(row);
}

// ───────────── the stage's own controls
const cap = $("#cap");
const tip = $("#tip");
function caption() {
  if (!current) {
    cap.innerHTML = `<span class="hint">Drag to turn · <span class="long">pinch or ctrl + scroll to zoom · </span>click a part</span>`;
  } else if (current.kind === "part") {
    const p = byId.get(current.id);
    cap.innerHTML = `<i class="dot" style="--c:${p.color}"></i><span class="nm"><b>${p.name}</b><em>${p.plain}</em></span><button class="x" aria-label="Clear selection">✕</button>`;
  } else if (current.kind === "journey") {
    const { j, i } = current;
    cap.innerHTML = `<button class="step-btn" data-d="-1" aria-label="Previous step" ${i ? "" : "disabled"}>‹</button><span class="nm"><b>${j.title}</b><em>Step ${i + 1} of ${j.steps.length}</em></span><button class="step-btn" data-d="1" aria-label="Next step" ${i < j.steps.length - 1 ? "" : "disabled"}>›</button><button class="x" aria-label="Stop">✕</button>`;
  } else {
    cap.innerHTML = `<span class="nm"><b>${current.title}</b></span><button class="x" aria-label="Clear">✕</button>`;
  }
}
cap.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.classList.contains("x")) clearAll();
  else if (current?.kind === "journey") showStep(current.j, current.i + +b.dataset.d, true);
});
document.addEventListener("keydown", (e) => {
  if (current?.kind !== "journey" || e.target.closest("input,textarea,select")) return;
  const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
  const i = current.i + d;
  if (d && i >= 0 && i < current.j.steps.length) { e.preventDefault(); showStep(current.j, i, true); }
  if (e.key === "Escape") clearAll();
});

function markActive() {
  for (const c of $$(".part")) {
    const open = current?.kind === "part" && c.dataset.id === current.id;
    c.classList.toggle("open", open);
    $(".part-head", c).setAttribute("aria-expanded", open);
    $(".part-body", c).hidden = !open;
  }
  for (const a of $$(".journey")) {
    const on = current?.kind === "journey" && a.dataset.id === current.j.id;
    a.classList.toggle("on", on);
    $(".play", a).textContent = on ? "■ Stop" : "▶ Play on the brain";
    for (const li of $$(".steps li", a)) li.classList.toggle("on", on && +li.dataset.i === current.i);
  }
  for (const b of $$(".ref.on, .chem.on")) b.classList.remove("on");
  if (current?.kind === "set") current.el.classList.add("on");
  if (current?.kind === "part") for (const b of $$(`.ref[data-part="${current.id}"]`)) b.classList.add("on");
  caption();
}

function reveal(el) {
  if (!el) return;
  const r = el.getBoundingClientRect();
  const top = stage.getBoundingClientRect();
  const stacked = matchMedia("(max-width: 900px)").matches;
  const min = stacked ? top.bottom + 8 : 70;
  if (r.top < min || r.bottom > innerHeight - 20) {
    const y = scrollY + r.top - (stacked ? top.bottom + 14 : Math.max(90, (innerHeight - r.height) / 2));
    scrollTo({ top: y, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }
}

function selectPart(id, from) {
  const p = byId.get(id);
  if (!p) return;
  if (current?.kind === "part" && current.id === id && from !== "ref") return clearAll();
  current = { kind: "part", id };
  show({
    on: [id], view: p.view, hide: p.hide || null, xray: !!p.xray,
    glass: p.glass ?? (isCortex(p) || ["cerebellum", "callosum"].includes(id) ? 0 : 0.86),
    labels: [{ at: id + ":L", text: short(id) }],
  });
  markActive();
  if (from === "brain") reveal($("#part-" + id));
}

let lastView = null;
function showStep(j, i, scroll) {
  const s = j.steps[i];
  if (!s) return;
  const fresh = !(current?.kind === "journey" && current.j === j);
  current = { kind: "journey", j, i };
  const view = s.view ?? j.view;
  const key = JSON.stringify(view);
  show({
    on: s.on, paths: s.paths, color: j.color,
    view: fresh || key !== lastView ? view : null,
    hide: s.hide !== undefined ? s.hide : j.hide || null,
    glass: s.glass ?? j.glass, xray: !!s.xray,
    labels: s.on.slice(0, 6).map((id) => ({ at: id + ":L", text: short(id) })),
  });
  lastView = key;
  markActive();
  if (scroll) reveal($(`#journey-${j.id} .steps li[data-i="${i}"]`));
}

function showSet(el, opts, title) {
  if (current?.kind === "set" && current.el === el) return clearAll();
  current = { kind: "set", el, title };
  show({ ...opts, labels: (opts.on || []).slice(0, 6).map((id) => ({ at: id + ":L", text: short(id) })) });
  markActive();
}

function clearAll() {
  current = null;
  lastView = null;
  show(null);
  markActive();
}

// links in the text that light up the brain
for (const b of $$(".ref")) {
  b.addEventListener("click", () => {
    if (b.dataset.part) return selectPart(b.dataset.part, "ref");
    const on = (b.dataset.on || "").split(",").filter(Boolean);
    const hide = b.dataset.hide || null;
    showSet(b, { on, view: b.dataset.view || null, hide, glass: b.dataset.glass !== undefined ? +b.dataset.glass : hide ? 0.6 : 0.86, xray: b.dataset.xray !== undefined }, b.textContent);
  });
}

// toolbar
const glass = $("#glass");
glass.addEventListener("input", () => brain?.setGlass(+glass.value / 100));
for (const b of $$("[data-mode]")) b.addEventListener("click", () => brain?.setMode(b.dataset.mode));
for (const b of $$("[data-hide]", $("#halves"))) b.addEventListener("click", () => brain?.setHide(b.dataset.hide || null));
$("#zoom-in").addEventListener("click", () => brain?.zoom(0.85));
$("#zoom-out").addEventListener("click", () => brain?.zoom(1.18));
$("#reset").addEventListener("click", () => { clearAll(); brain?.setGlass(0); brain?.setHide(null); brain?.reset(); });
function syncTools(s) {
  glass.value = Math.round((s.xray ? 0.7 : s.glass) * 100);
  for (const b of $$("[data-mode]")) b.setAttribute("aria-pressed", b.dataset.mode === s.mode);
  for (const b of $$("[data-hide]", $("#halves"))) b.setAttribute("aria-pressed", (b.dataset.hide || null) === (s.hide || null));
  const legend = $("#legend");
  legend.hidden = s.mode !== "lobes";
}
$("#legend").innerHTML = Object.values(LOBES).map((l) => `<span><i class="dot" style="--c:${l.color}"></i>${l.name}</span>`).join("");

// nav: mark the section in view
const links = $$(".nav a[href^='#']");
const spy = new IntersectionObserver((es) => {
  for (const e of es) if (e.isIntersecting) for (const a of links) a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id);
}, { rootMargin: "-45% 0px -50% 0px" });
for (const a of links) { const t = $(a.getAttribute("href")); if (t) spy.observe(t); }

caption();

// ───────────── start the 3D brain
(async () => {
  try {
    const model = await loadModel("");
    brain = createBrain(stage, model, { parts: PARTS, nodes: NODES, lobes: LOBES });
    stage.classList.add("ready");
    brain.on("pick", (id) => (id ? (current?.kind === "part" && current.id === id ? null : selectPart(id, "brain")) : current?.kind === "part" || current?.kind === "set" ? clearAll() : null));
    brain.on("hover", (id, x, y) => {
      const p = id && byId.get(id);
      tip.hidden = !p;
      if (!p) return;
      tip.innerHTML = `<b>${p.name}</b><em>${p.plain}</em>`;
      const r = stage.getBoundingClientRect();
      tip.style.transform = `translate(${Math.min(r.width - 200, Math.max(8, x - r.left + 14))}px,${y - r.top + 16}px)`;
    });
    brain.on("state", syncTools);
    if (wanted) brain.show(wanted);
    syncTools(brain.state());
    window.__brain = brain;
  } catch (err) {
    console.error(err);
    stage.classList.add("failed");
  }
})();
