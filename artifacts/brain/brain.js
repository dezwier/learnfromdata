// The 3D brain: loads meshes.bin, draws it, and lets the page light up parts and play signal paths.
// Coordinates are fsaverage surface millimetres: x to the right, y to the front, z up.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const NEUTRAL = new THREE.Color("#d9c9be");
const CENTER = new THREE.Vector3(0, -18, 2);
const HOME_DIST = 395;
export const VIEWS = {
  home: [-0.78, 0.5, 0.3],
  left: [-1, 0.1, 0.16],
  right: [1, 0.1, 0.16],
  front: [-0.12, 1, 0.14],
  frontLeft: [-0.72, 0.62, 0.24],
  back: [-0.1, -1, 0.2],
  backLeft: [-0.68, -0.66, 0.26],
  top: [-0.05, -0.2, 1],
  topLeft: [-0.75, 0.05, 0.66],
  bottom: [-0.05, 0.25, -1],
  underLeft: [-0.62, 0.3, -0.72],
  medial: [1, 0.06, 0.12], // the inner face of the left half, seen from the right
  medialUnder: [0.85, 0.15, -0.45],
};

export async function loadModel(base = "") {
  const [meta, buf] = await Promise.all([
    fetch(base + "meshes.json").then((r) => { if (!r.ok) throw new Error("model"); return r.json(); }),
    fetch(base + "meshes.bin").then((r) => { if (!r.ok) throw new Error("model"); return r.arrayBuffer(); }),
  ]);
  return { meta, buf };
}

function glowTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.25, "rgba(255,255,255,.55)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

export function createBrain(stage, model, { parts, nodes, lobes }) {
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const canvas = stage.querySelector("canvas");
  const labelBox = stage.querySelector(".labels");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 10, 2000);
  camera.up.set(0, 0, 1);
  camera.position.copy(CENTER).addScaledVector(new THREE.Vector3(...VIEWS.home).normalize(), HOME_DIST);

  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a7f88, 1.15));
  const head = new THREE.DirectionalLight(0xffffff, 1.9);
  camera.add(head);
  head.position.set(-0.4, 0.7, 1);
  scene.add(camera);

  // The page scrolls with the wheel; the brain zooms only on pinch or ctrl + wheel.
  canvas.addEventListener("wheel", (e) => { if (!e.ctrlKey && !e.metaKey) e.stopImmediatePropagation(); }, { capture: true });
  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(CENTER);
  controls.enablePan = false;
  controls.enableDamping = true;
  controls.dampingFactor = 0.09;
  controls.rotateSpeed = 0.75;
  controls.minDistance = 150;
  controls.maxDistance = 620;
  controls.autoRotate = !still;
  controls.autoRotateSpeed = 0.7;

  // ---- parts lookup
  const partById = new Map(parts.map((p) => [p.id, p]));
  const labelPart = model.meta.labels.map((name) => parts.find((p) => p.labels?.includes(name)) || null);
  const meshPart = new Map();
  for (const p of parts) for (const m of p.meshes || []) meshPart.set(m, p);
  const colorOf = (p, mode) => new THREE.Color(mode === "lobes" && p.lobe ? lobes[p.lobe].color : p.color);

  // ---- meshes
  const { meta, buf } = model;
  const root = new THREE.Group();
  scene.add(root);
  const cortex = []; // {side, mesh, pre, labels, sulc, colors}
  const deep = []; // {id, side, mesh, part}
  const centroid = new Map(); // "id:side" -> Vector3
  const cortexMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0.02 });
  const preMat = new THREE.MeshBasicMaterial({ colorWrite: false });
  // Lit-up areas stay solid inside a glass cortex: a second pass that draws only their points.
  const actMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0.02, transparent: true, alphaTest: 0.5 });

  for (const m of meta.meshes) {
    const raw = new Int16Array(buf, m.vOff, m.nv * 3);
    const pos = new Float32Array(m.nv * 3);
    for (let i = 0; i < pos.length; i++) pos[i] = raw[i] / meta.scale;
    const idx = m.nv > 65535 ? new Uint32Array(buf, m.fOff, m.nf * 3) : new Uint16Array(buf, m.fOff, m.nf * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setIndex(new THREE.BufferAttribute(idx, 1));
    geo.computeVertexNormals();
    centroid.set(m.id + ":" + m.side, new THREE.Vector3(...m.centroid));
    if (m.kind === "cortex") {
      const colors = new Float32Array(m.nv * 3);
      geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      const mesh = new THREE.Mesh(geo, cortexMat);
      mesh.renderOrder = 3;
      const pre = new THREE.Mesh(geo, preMat);
      pre.renderOrder = 2;
      pre.visible = false;
      const actGeo = new THREE.BufferGeometry();
      actGeo.setAttribute("position", geo.attributes.position);
      actGeo.setAttribute("normal", geo.attributes.normal);
      actGeo.setIndex(geo.index);
      const actColors = new Float32Array(m.nv * 4);
      actGeo.setAttribute("color", new THREE.BufferAttribute(actColors, 4));
      const act = new THREE.Mesh(actGeo, actMat);
      act.renderOrder = 1.5;
      act.visible = false;
      root.add(act, pre, mesh);
      cortex.push({ side: m.side, mesh, pre, act, actColors, labels: new Uint8Array(buf, m.lOff, m.nv), sulc: new Uint8Array(buf, m.sOff, m.nv), colors, pos });
    } else {
      const part = meshPart.get(m.id) || null;
      const mat = new THREE.MeshStandardMaterial({ color: NEUTRAL, roughness: 0.5, metalness: 0.02 });
      if (m.id.startsWith("ventricle")) { mat.transparent = true; mat.opacity = 0.78; }
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = 1;
      mesh.userData.part = part?.id || null;
      root.add(mesh);
      deep.push({ id: m.id, side: m.side, mesh, part });
    }
  }

  // Centre of every cortex part per side: the labelled point nearest the mean, pulled a little inward.
  for (const c of cortex) {
    const sums = new Map();
    for (let i = 0; i < c.labels.length; i++) {
      const p = labelPart[c.labels[i]];
      if (!p) continue;
      let s = sums.get(p.id);
      if (!s) sums.set(p.id, (s = [0, 0, 0, 0]));
      s[0] += c.pos[i * 3]; s[1] += c.pos[i * 3 + 1]; s[2] += c.pos[i * 3 + 2]; s[3]++;
    }
    const best = new Map();
    for (let i = 0; i < c.labels.length; i++) {
      const p = labelPart[c.labels[i]];
      if (!p) continue;
      const s = sums.get(p.id);
      const d = (c.pos[i * 3] - s[0] / s[3]) ** 2 + (c.pos[i * 3 + 1] - s[1] / s[3]) ** 2 + (c.pos[i * 3 + 2] - s[2] / s[3]) ** 2;
      const b = best.get(p.id);
      if (!b || d < b.d) best.set(p.id, { d, i });
    }
    const mid = new THREE.Vector3(c.side === "L" ? -28 : 28, -20, 12);
    for (const [id, b] of best) {
      const v = new THREE.Vector3(c.pos[b.i * 3], c.pos[b.i * 3 + 1], c.pos[b.i * 3 + 2]);
      v.add(mid.clone().sub(v).setLength(3));
      centroid.set(id + ":" + c.side, v);
    }
  }

  // ---- things the atlas does not hold: eyes, optic nerves, spinal cord, small nuclei as markers
  const extras = []; // {mesh, part}
  const addExtra = (mesh, partId) => { mesh.userData.part = partId; mesh.renderOrder = 1; root.add(mesh); const x = { mesh, part: partById.get(partId), side: null }; extras.push(x); return x; };
  const tube = (pts, r, segs = 40) => new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts.map((p) => new THREE.Vector3(...p))), segs, r, 10);
  const chiasm = centroid.get("chiasm:M");
  for (const s of [-1, 1]) {
    const eye = new THREE.Vector3(...nodes[s < 0 ? "eyeL" : "eyeR"]);
    const side = s < 0 ? "L" : "R";
    const ball = addExtra(new THREE.Mesh(new THREE.SphereGeometry(11.5, 32, 20), new THREE.MeshStandardMaterial({ color: "#f3efe9", roughness: 0.35 })), "retina");
    ball.mesh.position.copy(eye);
    // iris and pupil: caps of a sphere, which point along +y (forward) by default
    const iris = addExtra(new THREE.Mesh(new THREE.SphereGeometry(5.6, 24, 12, 0, Math.PI * 2, 0, 0.9), new THREE.MeshStandardMaterial({ color: "#3d5a73", roughness: 0.3 })), "retina");
    iris.mesh.userData.fixed = true;
    iris.mesh.position.copy(eye).add(new THREE.Vector3(0, 6.3, 0));
    const pupil = addExtra(new THREE.Mesh(new THREE.SphereGeometry(2.6, 16, 8, 0, Math.PI * 2, 0, 0.9), new THREE.MeshBasicMaterial({ color: "#14161a" })), "retina");
    pupil.mesh.userData.fixed = true;
    pupil.mesh.position.copy(eye).add(new THREE.Vector3(0, 9.4, 0));
    const nerve = addExtra(new THREE.Mesh(tube([[eye.x * 0.97, eye.y - 10.5, eye.z + 0.5], [eye.x * 0.62, eye.y - 26, eye.z + 6], [s * 5, chiasm.y + 3, chiasm.z]], 1.9), new THREE.MeshStandardMaterial({ color: NEUTRAL, roughness: 0.5 })), "retina");
    for (const x of [ball, iris, pupil, nerve]) x.side = side;
  }
  const medulla = meta.meshes.find((m) => m.id === "medulla");
  const cordTop = [medulla.centroid[0], medulla.centroid[1] - 1.5, medulla.min[2] + 5];
  addExtra(new THREE.Mesh(tube([cordTop, [cordTop[0], cordTop[1] - 3, cordTop[2] - 22], [cordTop[0], cordTop[1] - 3.5, cordTop[2] - 48]], 5.2, 24), new THREE.MeshStandardMaterial({ color: NEUTRAL, roughness: 0.5 })), "spinal");
  centroid.set("spinal:M", new THREE.Vector3(cordTop[0], cordTop[1] - 3, cordTop[2] - 24));
  centroid.set("retina:L", new THREE.Vector3(...nodes.eyeL));
  centroid.set("retina:R", new THREE.Vector3(...nodes.eyeR));

  const glow = glowTexture();
  const markers = []; // {part, group, core, halo}
  for (const p of parts) {
    if (!p.marker) continue;
    p.marker.forEach((pos) => {
      const group = new THREE.Group();
      group.position.set(...pos);
      const col = new THREE.Color(p.color);
      const core = new THREE.Mesh(new THREE.SphereGeometry(p.r || 1.7, 16, 12), new THREE.MeshBasicMaterial({ color: col, depthTest: false, transparent: true }));
      const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: glow, color: col, depthTest: false, transparent: true, opacity: 0.6 }));
      halo.scale.setScalar((p.r || 1.7) * 6.5);
      core.renderOrder = 8; halo.renderOrder = 7;
      core.userData.part = p.id;
      group.add(halo, core);
      root.add(group);
      markers.push({ part: p, group, core, halo });
      const side = pos[0] < -0.9 ? "L" : pos[0] > 0.9 ? "R" : "M";
      if (!centroid.has(p.id + ":" + side)) centroid.set(p.id + ":" + side, new THREE.Vector3(...pos));
    });
  }

  function nodePos(name) {
    if (Array.isArray(name)) return new THREE.Vector3(...name);
    if (nodes[name]) return new THREE.Vector3(...nodes[name]);
    const [id, side] = name.split(":");
    const tries = side ? [side, "M", "L"] : ["L", "M", "R"];
    for (const s of tries) { const v = centroid.get(id + ":" + s); if (v) return v.clone(); }
    const p = partById.get(id);
    for (const m of p?.meshes || []) for (const s of tries) { const v = centroid.get(m + ":" + s); if (v) return v.clone(); }
    console.warn("brain: no place for", name);
    return CENTER.clone();
  }

  // ---- state
  const user = { glass: 0, hide: null, mode: "areas" };
  let shown = null; // {on:Set, glass, hide, xray}
  let hoverId = null;
  let pathGroup = null;
  let pulses = [];
  let labels = [];
  let fly = null;
  const listeners = { pick: [], hover: [], state: [] };
  const eff = () => ({ glass: shown?.glass ?? user.glass, hide: shown ? shown.hide ?? null : user.hide, xray: !!shown?.xray });

  function paint() {
    const on = shown?.on?.size ? shown.on : null;
    const e = eff();
    // cortex: colour per area, darker in the folds
    const perLabel = labelPart.map((p) => {
      if (!p) return NEUTRAL.clone().multiplyScalar(0.93);
      let k = on ? (on.has(p.id) ? 1 : 0.1) : 0.74;
      if (p.id === hoverId) k = Math.min(1, k + 0.3);
      return NEUTRAL.clone().lerp(colorOf(p, user.mode), k);
    });
    const see = e.glass > 0.01 || e.xray;
    const labelOn = labelPart.map((p) => !!(on && p && on.has(p.id)));
    for (const c of cortex) {
      const col = c.colors, ac = c.actColors;
      for (let i = 0; i < c.labels.length; i++) {
        const base = perLabel[c.labels[i]];
        const shade = 1 - 0.56 * (c.sulc[i] / 255) ** 1.2;
        const r = base.r * shade, g = base.g * shade, b = base.b * shade;
        col[i * 3] = r; col[i * 3 + 1] = g; col[i * 3 + 2] = b;
        ac[i * 4] = r; ac[i * 4 + 1] = g; ac[i * 4 + 2] = b; ac[i * 4 + 3] = labelOn[c.labels[i]] ? 1 : 0;
      }
      c.mesh.geometry.attributes.color.needsUpdate = true;
      c.act.geometry.attributes.color.needsUpdate = true;
      c.mesh.visible = e.hide !== c.side;
      c.pre.visible = c.mesh.visible && e.glass > 0.01 && !e.xray;
      c.act.visible = c.mesh.visible && see && !!on;
    }
    cortexMat.transparent = see;
    cortexMat.opacity = e.xray ? 0.26 : 1 - 0.9 * e.glass;
    cortexMat.depthWrite = !see;
    cortexMat.needsUpdate = true;
    const tint = (mesh, p, hidden) => {
      mesh.visible = !hidden;
      if (mesh.userData.fixed) return;
      const mat = mesh.material;
      if (!p) { mat.color.copy(NEUTRAL).multiplyScalar(0.9); mat.emissive?.setScalar(0); return; }
      const active = on ? on.has(p.id) : true;
      let k = on ? (active ? 1 : 0.34) : 0.85;
      if (p.id === hoverId) k = Math.min(1, k + 0.25);
      mat.color.copy(NEUTRAL).lerp(new THREE.Color(p.pale || p.color), k);
      mat.emissive?.set(on && active ? p.color : 0x000000).multiplyScalar(0.28);
    };
    for (const d of deep) tint(d.mesh, d.part, d.side !== "M" && e.hide === d.side);
    for (const x of extras) tint(x.mesh, x.part, !!e.hide && x.side === e.hide);
    const inside = e.glass > 0.3 || e.hide || e.xray;
    for (const m of markers) {
      const active = on ? on.has(m.part.id) : false;
      m.group.visible = active || (inside && !(e.hide && m.group.position.x * (e.hide === "L" ? -1 : 1) > 1));
      const dim = on && !active;
      m.core.material.opacity = dim ? 0.35 : 1;
      m.halo.material.opacity = dim ? 0.12 : active ? 0.85 : 0.5;
      m.active = active;
    }
  }

  function emit(kind, ...a) { for (const f of listeners[kind]) f(...a); }
  function stateChanged() { paint(); emit("state", { ...eff(), mode: user.mode, user: { ...user } }); }

  // ---- signal paths
  function clearPaths() {
    if (pathGroup) { root.remove(pathGroup); pathGroup.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); }); }
    pathGroup = null; pulses = [];
  }
  function setPaths(paths, color = "#ffd76a") {
    clearPaths();
    if (!paths?.length) return;
    pathGroup = new THREE.Group();
    for (const path of paths) {
      const pts = path.map(nodePos);
      if (pts.length < 2) continue;
      const curve = new THREE.CatmullRomCurve3(pts, false, "catmullrom", 0.35);
      const len = curve.getLength();
      const line = new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(24, Math.round(len / 2)), 0.9, 8), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.8, depthTest: false }));
      line.renderOrder = 9;
      pathGroup.add(line);
      const n = still ? 1 : Math.max(2, Math.round(len / 55));
      for (let i = 0; i < n; i++) {
        const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glow, color, depthTest: false, transparent: true }));
        s.scale.setScalar(9);
        s.renderOrder = 10;
        pathGroup.add(s);
        pulses.push({ s, curve, off: i / n, speed: 70 / len });
        if (still) s.position.copy(curve.getPointAt(1));
      }
    }
    root.add(pathGroup);
  }

  // ---- labels (HTML chips that follow a place on the brain)
  function setLabels(list) {
    labelBox.textContent = "";
    labels = (list || []).map(({ at, text }) => {
      const el = document.createElement("span");
      el.className = "chip";
      el.textContent = text;
      labelBox.append(el);
      return { el, pos: nodePos(at) };
    });
  }
  const proj = new THREE.Vector3();
  function placeLabels() {
    const w = stage.clientWidth, h = stage.clientHeight;
    const placed = [];
    for (const l of labels) {
      proj.copy(l.pos).project(camera);
      l.w ||= l.el.offsetWidth;
      const x = Math.min(w - l.w / 2 - 6, Math.max(l.w / 2 + 6, (proj.x * 0.5 + 0.5) * w));
      let y = Math.min(h - 60, Math.max(70, (-proj.y * 0.5 + 0.5) * h - 16));
      // keep chips from sitting on top of each other
      for (let n = 0; n < 6; n++) {
        const hit = placed.find((p) => Math.abs(p.y - y) < 24 && Math.abs(p.x - x) < (p.w + l.w) / 2 + 4);
        if (!hit) break;
        y = hit.y + 25;
      }
      placed.push({ x, y, w: l.w });
      l.el.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) translate(-50%,-50%)`;
    }
  }

  // ---- camera
  function flyTo(view, ms = 900) {
    const dir = new THREE.Vector3(...(typeof view === "string" ? VIEWS[view] || VIEWS.home : view)).normalize();
    controls.autoRotate = false;
    const from = camera.position.clone().sub(CENTER);
    const dist = Math.min(Math.max(from.length(), 300), 440);
    if (still) ms = 0;
    fly = { from: from.clone().normalize(), fromDist: from.length(), to: dir, dist, t0: performance.now(), ms };
  }
  function zoom(f) {
    const v = camera.position.clone().sub(CENTER);
    v.setLength(Math.min(controls.maxDistance, Math.max(controls.minDistance, v.length() * f)));
    camera.position.copy(CENTER).add(v);
  }

  // ---- picking
  const ray = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  function pickAt(ev) {
    const r = canvas.getBoundingClientRect();
    ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const e = eff();
    // markers glow on top of everything, so they win; generous hit area
    let best = null, bestD = 9;
    for (const m of markers) {
      if (!m.group.visible) continue;
      const d = ray.ray.distanceToPoint(m.group.position);
      if (d < Math.max(4.5, (m.part.r || 1.7) * 2) && d < bestD) { best = m.part.id; bestD = d; }
    }
    if (best) return best;
    const targets = [...deep, ...extras].filter((d) => d.mesh.visible && d.mesh.userData.part).map((d) => d.mesh);
    const solid = !e.xray && e.glass < 0.5;
    if (solid) for (const c of cortex) if (c.mesh.visible) targets.push(c.mesh);
    const hit = ray.intersectObjects(targets, false)[0];
    if (!hit) return null;
    if (hit.object.userData.part) return hit.object.userData.part;
    const c = cortex.find((k) => k.mesh === hit.object);
    return labelPart[c.labels[hit.face.a]]?.id || null;
  }
  let down = null, hoverQueued = null;
  canvas.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; fly = null; controls.autoRotate = false; });
  canvas.addEventListener("pointerup", (e) => {
    if (!down) return;
    const moved = Math.hypot(e.clientX - down[0], e.clientY - down[1]);
    down = null;
    if (moved < 6) emit("pick", pickAt(e));
  });
  canvas.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch" || e.buttons) return;
    hoverQueued = e;
  });
  canvas.addEventListener("pointerleave", () => { hoverQueued = null; setHover(null); emit("hover", null); });
  function setHover(id) {
    if (id === hoverId) return;
    hoverId = id;
    canvas.style.cursor = id ? "pointer" : "grab";
    paint();
  }

  // ---- loop
  let visible = true, running = true;
  new IntersectionObserver((es) => { visible = es[0].isIntersecting; }).observe(stage);
  function resize() {
    const w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // keep the whole brain in view on tall, narrow stages
    camera.fov = w / h < 0.9 ? 30 / Math.max(0.55, w / h / 0.9) : 30;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(stage);
  resize();
  const clock = new THREE.Clock();
  function frame() {
    if (!running) return;
    requestAnimationFrame(frame);
    if (!visible || document.hidden) return;
    const t = clock.getElapsedTime();
    if (hoverQueued) {
      const id = pickAt(hoverQueued);
      setHover(id);
      emit("hover", id, hoverQueued.clientX, hoverQueued.clientY);
      hoverQueued = null;
    }
    if (fly) {
      const k = fly.ms ? Math.min(1, (performance.now() - fly.t0) / fly.ms) : 1;
      const e = k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;
      const q = new THREE.Quaternion().setFromUnitVectors(fly.from, fly.to);
      const dir = fly.from.clone().applyQuaternion(new THREE.Quaternion().slerp(q, e));
      camera.position.copy(CENTER).addScaledVector(dir, fly.fromDist + (fly.dist - fly.fromDist) * e);
      if (k >= 1) fly = null;
    }
    controls.update();
    if (!still) {
      for (const p of pulses) p.s.position.copy(p.curve.getPointAt((t * p.speed + p.off) % 1));
      for (const m of markers) m.halo.scale.setScalar((m.part.r || 1.7) * (m.active ? 7.5 + 2.5 * Math.sin(t * 3.2) : 6.5));
    }
    placeLabels();
    renderer.render(scene, camera);
  }
  paint();
  frame();

  return {
    parts: partById,
    nodePos,
    on(kind, f) { listeners[kind].push(f); },
    /** Light up parts, draw paths, turn the view. Everything else dims. */
    show({ on = [], paths = [], color, view, hide = null, glass, xray = false, labels: lab = [] } = {}) {
      shown = { on: new Set(on), hide, glass, xray };
      setPaths(paths, color);
      setLabels(lab);
      if (view) flyTo(view);
      stateChanged();
    },
    clear() { shown = null; clearPaths(); setLabels([]); stateChanged(); },
    setMode(mode) { user.mode = mode; stateChanged(); },
    setGlass(v) { user.glass = v; if (shown) { shown.glass = v; shown.xray = false; } stateChanged(); },
    setHide(side) { user.hide = side; if (shown) shown.hide = side; stateChanged(); },
    flyTo,
    zoom,
    reset() { flyTo("home"); },
    state: () => ({ ...eff(), mode: user.mode }),
    destroy() { running = false; renderer.dispose(); },
  };
}
