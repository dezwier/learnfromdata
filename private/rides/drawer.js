// The drawer along the bottom of the map: a ride (stats, elevation, photos) or a travel (stats,
// photos). A photo opens full screen (the viewer: arrows, Esc). rides.js opens and closes it.
(function () {
  const $ = (id) => document.getElementById(id);
  const number = new Intl.NumberFormat("en");
  const day = new Intl.DateTimeFormat("en", { weekday: "short", day: "numeric", month: "short", year: "numeric" });
  const clock = new Intl.DateTimeFormat("en", { hour: "2-digit", minute: "2-digit" });

  let io = null; // { json(path), viewUrl(url), onTravel(id), onClose(), onPoint(lngLat|null), onHeight(px) }
  let token = 0; // the drawer's current content; a late answer for an older one is dropped
  let photos = [];
  const blobs = [];

  // ---- open / close ----
  function open(kind) {
    token++;
    const el = $("drawer");
    el.dataset.kind = kind;
    el.hidden = false;
    requestAnimationFrame(() => {
      el.classList.add("open");
      io.onHeight(el.offsetHeight + 16);
    });
    return token;
  }

  function close() {
    token++;
    const el = $("drawer");
    if (el.hidden) return;
    el.classList.remove("open");
    io.onPoint(null);
    io.onHeight(0);
    setTimeout(() => { if (!el.classList.contains("open")) el.hidden = true; }, 350);
    blobs.splice(0).forEach((u) => URL.revokeObjectURL(u));
  }

  function head(color, title, sub, chip) {
    $("drawer-dot").style.background = color || "var(--accent)";
    $("drawer-title").textContent = title;
    $("drawer-sub").textContent = sub;
    const c = $("drawer-chip");
    c.hidden = !chip;
    if (chip) { c.textContent = chip.label; c.onclick = chip.onClick; }
  }

  function stats(items) {
    $("drawer-stats").innerHTML = items
      .filter(([v]) => v !== null && v !== undefined && v !== "")
      .map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join("");
  }

  // ---- a ride ----
  function showRide(p, base) {
    const mine = open("ride");
    const when = p.started_at ? new Date(p.started_at) : null;
    head(p.route_color, p.name || "Ride", when ? `${day.format(when)} · ${clock.format(when)}` : "",
      p.story_id && p.story_title ? { label: p.story_title, onClick: () => io.onTravel(p.story_id) } : null);
    stats([
      [p.distance_m ? (p.distance_m / 1000).toFixed(1) : null, "km"],
      [p.duration_s ? duration(p.duration_s) : null, "moving"],
      [p.distance_m && p.duration_s ? (p.distance_m / p.duration_s * 3.6).toFixed(1) : null, "km/h"],
      [p.elevation_m ? number.format(Math.round(p.elevation_m)) : null, "m climbed"],
    ]);
    $("drawer-chart").hidden = false;
    $("drawer-chart").innerHTML = '<span class="pulse chart"></span>';
    showPhotosLoading();
    io.json(`${base}/activities/${p.id}/detail`).then(
      (d) => mine === token && drawChart(d),
      () => mine === token && ($("drawer-chart").hidden = true),
    );
    io.json(`${base}/activities/${p.id}/photos`).then(
      (list) => mine === token && showPhotos(list),
      () => mine === token && showPhotos([]),
    );
  }

  // ---- a travel ----
  function showTravel(t, totals, base) {
    const mine = open("travel");
    head(t.color, t.title, t.span || "", null);
    stats([
      [number.format(totals.rides), totals.rides === 1 ? "ride" : "rides"],
      [number.format(Math.round(totals.km)), "km"],
      [number.format(Math.round(totals.climb)), "m climbed"],
      [totals.days ? number.format(totals.days) : null, totals.days === 1 ? "day on the bike" : "days on the bike"],
    ]);
    $("drawer-chart").hidden = true;
    showPhotosLoading();
    io.json(`${base}/stories/${t.id}/photos`).then(
      (list) => mine === token && showPhotos(list),
      () => mine === token && showPhotos([]),
    );
  }

  // ---- elevation ----
  function drawChart(detail) {
    const box = $("drawer-chart");
    const samples = (detail.elevation_profile || []).filter((s) => Number.isFinite(s.ele_m));
    if (samples.length < 2) { box.hidden = true; return; }
    const W = 600, H = 120;
    const maxD = samples[samples.length - 1].d_m || 1;
    let lo = Infinity, hi = -Infinity;
    for (const s of samples) { lo = Math.min(lo, s.ele_m); hi = Math.max(hi, s.ele_m); }
    const pad = Math.max(10, (hi - lo) * 0.12);
    const y0 = lo - pad, y1 = hi + pad;
    const x = (d) => (d / maxD) * W;
    const y = (e) => H - ((e - y0) / (y1 - y0)) * H;
    const line = samples.map((s, i) => `${i ? "L" : "M"}${x(s.d_m).toFixed(1)},${y(s.ele_m).toFixed(1)}`).join("");
    box.innerHTML = `
      <div class="chart-labels"><span>${number.format(Math.round(hi))} m</span><span>${number.format(Math.round(lo))} m</span></div>
      <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-label="Elevation profile">
        <path class="area" d="${line}L${W},${H}L0,${H}Z"/><path class="line" d="${line}"/>
        <line class="cursor" x1="0" x2="0" y1="0" y2="${H}" hidden/>
      </svg>
      <div class="chart-km"><span>0</span><span>${(maxD / 1000).toFixed(maxD < 10000 ? 1 : 0)} km</span></div>`;
    const svg = box.querySelector("svg");
    const cursor = box.querySelector(".cursor");
    const along = alongTrack(detail.coordinates || []);
    svg.onpointermove = (e) => {
      const r = svg.getBoundingClientRect();
      const d = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * maxD;
      cursor.setAttribute("x1", x(d)); cursor.setAttribute("x2", x(d));
      cursor.hidden = false;
      io.onPoint(along(d));
    };
    svg.onpointerleave = () => { cursor.hidden = true; io.onPoint(null); };
  }

  // The point d metres along the track (coordinates [lng, lat, ...]).
  function alongTrack(coords) {
    const pts = coords.filter((c) => Array.isArray(c) && c.length >= 2);
    const cum = [0];
    for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + metres(pts[i - 1], pts[i]));
    const total = cum[cum.length - 1] || 1;
    return (d) => {
      if (pts.length < 2) return null;
      const want = Math.min(d, total);
      let i = 1;
      while (i < cum.length - 1 && cum[i] < want) i++;
      const f = (want - cum[i - 1]) / ((cum[i] - cum[i - 1]) || 1);
      return [pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * f, pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * f];
    };
  }

  function metres(a, b) {
    const rad = Math.PI / 180;
    const dLat = (b[1] - a[1]) * rad, dLng = (b[0] - a[0]) * rad;
    const h = Math.sin(dLat / 2) ** 2 + Math.cos(a[1] * rad) * Math.cos(b[1] * rad) * Math.sin(dLng / 2) ** 2;
    return 12742000 * Math.asin(Math.sqrt(h));
  }

  // ---- photos ----
  function showPhotosLoading() {
    $("drawer-photos").innerHTML = '<span class="pulse photo"></span>'.repeat(5);
  }

  function showPhotos(list) {
    photos = list || [];
    const strip = $("drawer-photos");
    strip.innerHTML = "";
    if (!photos.length) {
      strip.innerHTML = '<p class="muted no-photos">No photos.</p>';
      return;
    }
    photos.forEach((ph, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = `photo ${ph.kind === "video" ? "video" : ""}`;
      b.setAttribute("aria-label", ph.kind === "video" ? "Play video" : "Open photo");
      b.innerHTML = '<span class="pulse"></span>';
      b.onclick = () => viewer(i);
      strip.append(b);
      io.viewUrl(ph.view_url).then((src) => {
        if (!src) return b.remove();
        const media = document.createElement(ph.kind === "video" ? "video" : "img");
        media.src = ph.kind === "video" ? `${src}#t=0.5` : src;
        if (ph.kind === "video") { media.muted = true; media.preload = "metadata"; media.playsInline = true; }
        else { media.loading = "lazy"; media.alt = ""; media.decoding = "async"; }
        const ready = () => b.querySelector(".pulse")?.remove();
        media.addEventListener(ph.kind === "video" ? "loadeddata" : "load", ready);
        media.addEventListener("error", () => b.remove());
        ph.src = src;
        b.append(media);
      });
    });
  }

  // ---- full screen ----
  let at = 0;
  function viewer(i) {
    at = (i + photos.length) % photos.length;
    const ph = photos[at];
    const stage = $("viewer-stage");
    stage.innerHTML = "";
    if (!ph?.src) return;
    const media = document.createElement(ph.kind === "video" ? "video" : "img");
    media.src = ph.src;
    if (ph.kind === "video") { media.controls = true; media.autoplay = true; media.playsInline = true; }
    stage.append(media);
    $("viewer-count").textContent = `${at + 1} / ${photos.length}`;
    $("viewer-when").textContent = ph.captured_at ? `${day.format(new Date(ph.captured_at))} · ${clock.format(new Date(ph.captured_at))}` : "";
    $("viewer").hidden = false;
  }

  function closeViewer() {
    $("viewer").hidden = true;
    $("viewer-stage").innerHTML = "";
  }

  function duration(s) {
    const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60);
    return h ? `${h}h ${m}m` : `${m}m`;
  }

  window.RideDrawer = {
    init(handlers) {
      io = handlers;
      $("drawer-close").onclick = () => { close(); io.onClose(); };
      $("viewer-close").onclick = closeViewer;
      $("viewer-prev").onclick = () => viewer(at - 1);
      $("viewer-next").onclick = () => viewer(at + 1);
      $("viewer").onclick = (e) => { if (e.target.id === "viewer" || e.target.id === "viewer-stage") closeViewer(); };
      document.addEventListener("keydown", (e) => {
        if ($("viewer").hidden) {
          if (e.key === "Escape" && !$("drawer").hidden) { close(); io.onClose(); }
          return;
        }
        if (e.key === "Escape") closeViewer();
        if (e.key === "ArrowLeft") viewer(at - 1);
        if (e.key === "ArrowRight") viewer(at + 1);
      });
      window.addEventListener("resize", () => { if (!$("drawer").hidden) io.onHeight($("drawer").offsetHeight + 16); });
    },
    showRide,
    showTravel,
    close,
    keepBlob(url) { blobs.push(url); },
  };
})();
