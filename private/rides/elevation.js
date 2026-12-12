// A ride's elevation: the full chart (grid lines, axes, the line coloured by gradient, a readout
// under the cursor) and a small sparkline for the drawer's peek. Drawn at the box's real size and
// again when it changes, so text and lines stay crisp.
(function () {
  const number = new Intl.NumberFormat("en");
  const NS = "http://www.w3.org/2000/svg";
  // Gradient bands (%), as the phone app's climbs: easy, steady, steep, very steep.
  const GRADES = [
    [3, "g0", "0–3%"],
    [6, "g1", "3–6%"],
    [9, "g2", "6–9%"],
    [Infinity, "g3", "9%+"],
  ];

  function niceStep(range, lines) {
    const raw = range / lines;
    const mag = 10 ** Math.floor(Math.log10(raw));
    for (const m of [1, 2, 2.5, 5, 10]) if (m * mag >= raw) return m * mag;
    return 10 * mag;
  }

  function samplesOf(detail) {
    return (detail?.elevation_profile || []).filter((s) => Number.isFinite(s.ele_m) && Number.isFinite(s.d_m));
  }

  // Gradient (%) at each sample, over about 150 m either side so GPS noise does not spike it.
  function grades(samples) {
    const out = [];
    let a = 0, b = 0;
    for (let i = 0; i < samples.length; i++) {
      const d = samples[i].d_m;
      while (samples[a].d_m < d - 150) a++;
      while (b < samples.length - 1 && samples[b + 1].d_m <= d + 150) b++;
      const run = samples[b].d_m - samples[a].d_m;
      out.push(run > 20 ? ((samples[b].ele_m - samples[a].ele_m) / run) * 100 : 0);
    }
    return out;
  }

  function band(g) {
    const up = Math.abs(g);
    return GRADES.find(([max]) => up < max)[1];
  }

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    if (parent) parent.append(node);
    return node;
  }

  // ---- the chart ----
  function draw(box, detail, { onPoint, along }) {
    const samples = samplesOf(detail);
    if (samples.length < 2) return false;
    const g = grades(samples);
    let lo = Infinity, hi = -Infinity, up = 0, down = 0;
    samples.forEach((s, i) => {
      lo = Math.min(lo, s.ele_m); hi = Math.max(hi, s.ele_m);
      if (i) { const dz = s.ele_m - samples[i - 1].ele_m; dz > 0 ? (up += dz) : (down -= dz); }
    });
    const maxD = samples[samples.length - 1].d_m || 1;
    const steep = Math.max(...g);

    box.innerHTML = `
      <div class="elev-head">
        <span><b>↑ ${number.format(Math.round(detail.elevation_m ?? up))}</b> m</span>
        <span><b>↓ ${number.format(Math.round(detail.elevation_loss_m ?? down))}</b> m</span>
        <span>high <b>${number.format(Math.round(hi))}</b> m</span>
        <span>low <b>${number.format(Math.round(lo))}</b> m</span>
        <span>steepest <b>${steep.toFixed(0)}</b>%</span>
        <span class="elev-legend">${GRADES.map(([, c, l]) => `<i class="${c}"></i>${l}`).join("")}</span>
      </div>
      <div class="elev-plot"><div class="elev-tip" hidden></div></div>`;
    const plot = box.querySelector(".elev-plot");
    const tip = box.querySelector(".elev-tip");

    const render = () => {
      plot.querySelector("svg")?.remove();
      const W = plot.clientWidth, H = plot.clientHeight;
      if (W < 50 || H < 50) return;
      const m = { l: 44, r: 10, t: 8, b: 20 };
      const pw = W - m.l - m.r, ph = H - m.t - m.b;
      const yStep = niceStep(Math.max(hi - lo, 20), 4);
      const y0 = Math.floor(lo / yStep) * yStep, y1 = Math.ceil(hi / yStep) * yStep || yStep;
      const xStepKm = niceStep(maxD / 1000, Math.max(3, Math.round(pw / 90)));
      const x = (d) => m.l + (d / maxD) * pw;
      const y = (e) => m.t + ph - ((e - y0) / (y1 - y0 || 1)) * ph;

      const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, "aria-label": "Elevation profile" });
      const defs = el("defs", {}, svg);
      const grad = el("linearGradient", { id: "elev-fill", x1: 0, y1: 0, x2: 0, y2: 1 }, defs);
      el("stop", { offset: "0%", class: "fill-top" }, grad);
      el("stop", { offset: "100%", class: "fill-bottom" }, grad);

      const grid = el("g", { class: "grid" }, svg);
      for (let e = y0; e <= y1 + 1e-6; e += yStep) {
        el("line", { x1: m.l, x2: W - m.r, y1: y(e), y2: y(e) }, grid);
        el("text", { x: m.l - 6, y: y(e) + 4, "text-anchor": "end" }, grid).textContent = `${number.format(e)} m`;
      }
      for (let k = 0; k * 1000 <= maxD + 1; k += xStepKm) {
        el("line", { x1: x(k * 1000), x2: x(k * 1000), y1: m.t, y2: m.t + ph }, grid);
        el("text", { x: x(k * 1000), y: H - 5, "text-anchor": k ? "middle" : "start" }, grid).textContent =
          `${number.format(Math.round(k * 10) / 10)}${k ? "" : " km"}`;
      }

      const pts = samples.map((s) => [x(s.d_m), y(s.ele_m)]);
      const line = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("");
      el("path", { class: "area", d: `${line}L${x(maxD)},${m.t + ph}L${m.l},${m.t + ph}Z`, fill: "url(#elev-fill)" }, svg);
      // The line in runs of one gradient band.
      let start = 0;
      for (let i = 1; i <= samples.length; i++) {
        if (i < samples.length && band(g[i]) === band(g[start])) continue;
        const run = pts.slice(start, i + (i < samples.length ? 1 : 0));
        el("path", { class: `line ${band(g[start])}`, d: run.map((p, j) => `${j ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("") }, svg);
        start = i;
      }

      const cursor = el("line", { class: "cursor", y1: m.t, y2: m.t + ph, visibility: "hidden" }, svg);
      const dot = el("circle", { class: "dot", r: 4, visibility: "hidden" }, svg);
      const hit = el("rect", { x: m.l, y: m.t, width: pw, height: ph, class: "hit" }, svg);
      const hide = () => {
        cursor.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden");
        tip.hidden = true; onPoint(null);
      };
      hit.onpointermove = (ev) => {
        const r = svg.getBoundingClientRect();
        const d = Math.max(0, Math.min(1, (ev.clientX - r.left - m.l) / pw)) * maxD;
        let i = 1;
        while (i < samples.length - 1 && samples[i].d_m < d) i++;
        const a = samples[i - 1], b = samples[i];
        const f = (d - a.d_m) / ((b.d_m - a.d_m) || 1);
        const e = a.ele_m + (b.ele_m - a.ele_m) * f;
        cursor.setAttribute("x1", x(d)); cursor.setAttribute("x2", x(d)); cursor.setAttribute("visibility", "visible");
        dot.setAttribute("cx", x(d)); dot.setAttribute("cy", y(e)); dot.setAttribute("visibility", "visible");
        tip.innerHTML = `<b>${(d / 1000).toFixed(1)} km</b> · ${number.format(Math.round(e))} m · ${g[i].toFixed(1)}%`;
        tip.hidden = false;
        const left = Math.min(Math.max(x(d) - tip.offsetWidth / 2, m.l), W - m.r - tip.offsetWidth);
        tip.style.left = `${left}px`;
        onPoint(along(d));
      };
      hit.onpointerleave = hide;
      plot.prepend(svg);
    };
    render();
    new ResizeObserver(render).observe(plot);
    return true;
  }

  // ---- the peek's sparkline ----
  function spark(box, detail) {
    const samples = samplesOf(detail);
    if (samples.length < 2) return false;
    const W = 120, H = 40;
    const maxD = samples[samples.length - 1].d_m || 1;
    let lo = Infinity, hi = -Infinity;
    for (const s of samples) { lo = Math.min(lo, s.ele_m); hi = Math.max(hi, s.ele_m); }
    const x = (d) => (d / maxD) * W;
    const y = (e) => H - 2 - ((e - lo) / ((hi - lo) || 1)) * (H - 4);
    const line = samples.map((s, i) => `${i ? "L" : "M"}${x(s.d_m).toFixed(1)},${y(s.ele_m).toFixed(1)}`).join("");
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><path class="area" d="${line}L${W},${H}L0,${H}Z"/><path class="line" d="${line}"/></svg>`;
    return true;
  }

  window.ElevationChart = { draw, spark, has: (detail) => samplesOf(detail).length >= 2 };
})();
