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

  // ---- a ride: two tabs, Photos and Elevation, and a peek of the one not shown ----
  let tab = "photos"; // the last one chosen, kept from ride to ride
  let ride = null; // { photos: list|null, detail: object|null } as they arrive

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
    ride = { photos: null, detail: null };
    $("drawer-tabs").hidden = false;
    $("tab-photos-count").textContent = "";
    $("drawer-chart").innerHTML = '<span class="pulse chart"></span>';
    showPhotosLoading();
    $("drawer-peek").innerHTML = '<span class="pulse"></span>';
    $("drawer-peek").hidden = false;
    setTab(tab);
    io.json(`${base}/activities/${p.id}/detail`).then(
      (d) => { if (mine === token) { ride.detail = ElevationChart.has(d) ? d : false; arrived(); } },
      () => { if (mine === token) { ride.detail = false; arrived(); } },
    );
    io.json(`${base}/activities/${p.id}/photos`).then(
      (list) => { if (mine === token) { ride.photos = list || []; showPhotos(ride.photos); arrived(); } },
      () => { if (mine === token) { ride.photos = []; showPhotos([]); arrived(); } },
    );
  }

  // Each answer: draw it, then drop a tab that has nothing to show.
  function arrived() {
    if (ride.detail) {
      if (!$("drawer-chart").querySelector(".elev-plot")) {
        ElevationChart.draw($("drawer-chart"), ride.detail, { onPoint: io.onPoint, along: alongTrack(ride.detail.coordinates || []) });
      }
    }
    if (ride.photos) $("tab-photos-count").textContent = ride.photos.length ? ride.photos.length : "";
    const noPhotos = ride.photos && !ride.photos.length;
    const noChart = ride.detail === false;
    if (noPhotos || noChart) {
      $("drawer-tabs").hidden = true;
      $("drawer-peek").hidden = true;
      setTab(noPhotos && !noChart ? "elevation" : "photos", false);
      return;
    }
    peek();
  }

  function setTab(name, remember = true) {
    if (remember) tab = name;
    for (const b of $("drawer-tabs").children) b.setAttribute("aria-selected", String(b.dataset.tab === name));
    $("drawer-photos").hidden = name !== "photos";
    $("drawer-chart").hidden = name !== "elevation";
    $("drawer").dataset.tab = name;
    if (name !== "elevation") io.onPoint(null);
    if (ride) peek();
  }

  // The peek: the tab not shown, small, at the side; a click opens it.
  function peek() {
    const box = $("drawer-peek");
    if ($("drawer-tabs").hidden) return;
    const other = $("drawer").dataset.tab === "photos" ? "elevation" : "photos";
    box.onclick = () => setTab(other);
    if (other === "elevation") {
      if (!ride.detail) { box.innerHTML = '<span class="pulse"></span>'; return; }
      box.innerHTML = '<span class="peek-art"></span><span class="peek-label">Elevation ›</span>';
      ElevationChart.spark(box.querySelector(".peek-art"), ride.detail);
      box.setAttribute("aria-label", "Show the elevation");
    } else {
      if (!ride.photos) { box.innerHTML = '<span class="pulse"></span>'; return; }
      const shown = ride.photos.filter((ph) => ph.src).slice(0, 3);
      box.innerHTML = `<span class="peek-art stack">${shown.map((ph) => ph.kind === "video"
        ? `<video src="${ph.src}#t=0.5" muted preload="metadata"></video>` : `<img src="${ph.src}" alt="">`).join("")}</span>`
        + `<span class="peek-label">${ride.photos.length} ${ride.photos.length === 1 ? "photo" : "photos"} ›</span>`;
      box.setAttribute("aria-label", "Show the photos");
    }
  }

  // ---- a travel ----
  function showTravel(t, totals, base) {
    const mine = open("travel");
    ride = null;
    head(t.color, t.title, t.span || "", null);
    stats([
      [number.format(totals.rides), totals.rides === 1 ? "ride" : "rides"],
      [number.format(Math.round(totals.km)), "km"],
      [number.format(Math.round(totals.climb)), "m climbed"],
      [totals.days ? number.format(totals.days) : null, totals.days === 1 ? "day on the bike" : "days on the bike"],
    ]);
    $("drawer-tabs").hidden = true;
    $("drawer-peek").hidden = true;
    setTab("photos", false);
    showPhotosLoading();
    io.json(`${base}/stories/${t.id}/photos`).then(
      (list) => mine === token && showPhotos(list),
      () => mine === token && showPhotos([]),
    );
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
        if (ride && $("drawer").dataset.tab === "elevation") peek();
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
      for (const b of $("drawer-tabs").children) b.onclick = () => setTab(b.dataset.tab);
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
