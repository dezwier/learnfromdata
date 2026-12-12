// Ride Map: every ride on one map, the travels beside it. Data from the Cycle Travels API,
// through this site's nginx (api/ next to this page, see private/rides/README.md):
// signed in, the rider's own rides (api/session trades the site login for an app session);
// signed out, the example rider's travels (api/v1/example/*).
(function () {
  const $ = (id) => document.getElementById(id);
  const number = new Intl.NumberFormat("en");
  const month = new Intl.DateTimeFormat("en", { month: "short", year: "numeric" });
  const wide = () => window.matchMedia("(min-width: 721px)").matches;

  const state = { token: null, rides: null, travels: [], travelId: null, rider: null, drawer: 0 };
  const mine = () => Boolean(state.token);
  const base = () => (mine() ? "v1" : "v1/example");

  // ---- API ----
  async function api(path, options = {}) {
    const headers = { ...(options.headers || {}) };
    if (state.token) headers.Authorization = `Bearer ${state.token}`;
    const res = await fetch(`api/${path}`, { ...options, headers, credentials: "same-origin" });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw Object.assign(new Error(body.detail || `HTTP ${res.status}`), { status: res.status });
    return body;
  }

  async function signIn() {
    try {
      const session = await api("session", { method: "POST" });
      state.token = session.access_token;
    } catch (e) {
      state.token = null;
    }
  }

  // A file the API serves (an /api/... path): through this site's api/, and with the token as a
  // blob when it needs one. A signed link (https://...) opens as it is.
  async function viewUrl(url) {
    if (!url) return null;
    const path = url.replace(/^https?:\/\/[^/]+(?=\/api\/v1\/images\/files\/)/, "");
    if (!path.startsWith("/api/")) return url;
    if (path.startsWith("/api/v1/images/files/")) return `api/${path.slice(5)}`;
    try {
      const res = await fetch(`api/${path.slice(5)}`, { headers: state.token ? { Authorization: `Bearer ${state.token}` } : {} });
      if (!res.ok) return null;
      const blob = URL.createObjectURL(await res.blob());
      RideDrawer.keepBlob(blob);
      return blob;
    } catch (e) { return null; }
  }

  async function load() {
    const prefix = base();
    showLoading();
    try {
      const [rides, stories] = await Promise.all([
        api(`${prefix}/activities/map`),
        api(`${prefix}/stories?limit=100`),
      ]);
      state.rides = rides;
      state.travels = travelsOf(stories, rides);
      state.rider = stories.items?.find((s) => s.author)?.author?.name || null;
    } catch (e) {
      state.rides = { type: "FeatureCollection", features: [] };
      state.travels = [];
      toast(mine() ? "Could not load your rides." : "The example map is not available.", true);
    }
    state.travelId = null;
    RideMap.setRides(state.rides);
    RideMap.setTravel(null);
    closeDrawer();
    render();
    RideMap.setCovers(state.travels.map((t) => ({ id: t.id, title: t.title, lngLat: t.middle, src: t.cover })), chooseTravel);
    RideMap.fit(overview());
  }

  // ---- data ----
  function boundsOf(features) {
    let b = [Infinity, Infinity, -Infinity, -Infinity];
    const visit = (c) => {
      if (!Array.isArray(c) || !c.length) return;
      if (typeof c[0] === "number") {
        b = [Math.min(b[0], c[0]), Math.min(b[1], c[1]), Math.max(b[2], c[0]), Math.max(b[3], c[1])];
      } else c.forEach(visit);
    };
    features.forEach((f) => visit(f.geometry?.coordinates));
    return Number.isFinite(b[0]) ? b : null;
  }

  // The view of all rides: Europe (null) when any ride is there or there are none, else all of them.
  function overview() {
    const b = boundsOf(state.rides.features);
    const inEurope = !b || (b[0] < 32 && b[2] > -11 && b[1] < 62 && b[3] > 35);
    return inEurope ? null : b;
  }

  function travelsOf(stories, rides) {
    const members = new Map();
    for (const f of rides.features) {
      const id = f.properties?.story_id;
      if (id) members.set(id, [...(members.get(id) || []), f]);
    }
    return (stories.items || []).map((s) => {
      const own = members.get(s.id) || [];
      const first = s.first_activity_at, last = s.last_activity_at;
      return {
        id: s.id, title: s.title || "Travel", color: s.route_color || "#5E8B73",
        first, last, distance: s.distance_m, rides: own.length, bounds: boundsOf(own),
        middle: middleOf(own), cover: s.image_url || null,
      };
    });
  }

  // Where a travel's cover sits: halfway along its middle ride (by date).
  function middleOf(rides) {
    if (!rides.length) return null;
    const sorted = [...rides].sort((a, b) => String(a.properties?.started_at).localeCompare(String(b.properties?.started_at)));
    let c = sorted[Math.floor(sorted.length / 2)].geometry?.coordinates;
    while (Array.isArray(c) && Array.isArray(c[0])) c = c[Math.floor(c.length / 2)];
    return Array.isArray(c) && c.length >= 2 ? [c[0], c[1]] : null;
  }

  function totals() {
    let rides = 0, km = 0, climb = 0;
    const days = new Set();
    for (const f of state.rides.features) {
      const p = f.properties || {};
      if (state.travelId && p.story_id !== state.travelId) continue;
      rides++;
      if (p.started_at) days.add(String(p.started_at).slice(0, 10));
      km += (p.distance_m || 0) / 1000;
      climb += p.elevation_m || 0;
    }
    return { rides, km, climb, days: days.size };
  }

  // ---- view ----
  // What the open panel covers, from its layout (not its slide transform).
  function panelInset() {
    const panel = $("panel");
    const bottom = state.drawer;
    if (document.body.classList.contains("panel-closed")) return { top: 0, left: 0, bottom };
    return wide() ? { left: panel.offsetLeft + panel.offsetWidth, bottom } : { top: panel.offsetTop + panel.offsetHeight, bottom };
  }

  function showLoading() {
    for (const id of ["t-rides", "t-km", "t-climb"]) $(id).innerHTML = '<span class="pulse num"></span>';
    $("travels").innerHTML = '<li class="pulse row"></li>'.repeat(4);
  }

  function render() {
    const t = totals();
    $("t-rides").textContent = number.format(t.rides);
    $("t-km").textContent = number.format(Math.round(t.km));
    $("t-climb").textContent = number.format(Math.round(t.climb));

    const signedIn = mine();
    // Inside the site its top bar has Log in already; the panel's note links to it too.
    $("login").hidden = signedIn || document.documentElement.classList.contains("lfd-embed");
    $("upload").hidden = !signedIn;
    const note = $("note");
    note.hidden = signedIn && state.rides.features.length > 0;
    if (!signedIn) {
      note.innerHTML = `An example: the travels of ${escape(state.rider || "a rider")}. `
        + '<a href="#" data-login>Log in</a> to put your own rides on the map.';
    } else {
      note.textContent = "No rides yet. Upload GPX files, or a zip of them, to put your rides on the map. "
        + "Rides from the Cycle Travels app show here too when you sign in there with the same email.";
    }

    const list = $("travels");
    list.innerHTML = "";
    if (!state.travels.length && signedIn && state.rides.features.length) {
      list.innerHTML = '<li class="empty">No travels yet: group rides into travels in the Cycle Travels app.</li>';
    }
    if (state.travels.length) list.append(travelRow(null, signedIn ? "All rides" : "All travels", `${state.travels.length} travels`));
    for (const t of state.travels) list.append(travelRow(t, t.title, travelLine(t)));
  }

  function travelRow(travel, title, sub) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.classList.toggle("active", (travel?.id || null) === state.travelId);
    b.innerHTML = `<span class="dot ${travel ? "" : "all"}"></span><span class="name"></span><span class="sub"></span>`;
    if (travel) b.querySelector(".dot").style.background = travel.color;
    b.querySelector(".name").textContent = title;
    b.querySelector(".sub").textContent = sub;
    b.onclick = () => chooseTravel(travel?.id || null);
    li.append(b);
    return li;
  }

  function travelSpan(t) {
    if (!t.first) return "";
    const from = month.format(new Date(t.first));
    const to = t.last ? month.format(new Date(t.last)) : from;
    return from === to ? from : `${from} – ${to}`;
  }

  function travelLine(t) {
    const parts = [];
    if (t.first) parts.push(travelSpan(t));
    if (t.distance) parts.push(`${number.format(Math.round(t.distance / 1000))} km`);
    parts.push(`${t.rides} ${t.rides === 1 ? "ride" : "rides"}`);
    return parts.join(" · ");
  }

  function chooseTravel(id) {
    state.travelId = id;
    RideMap.setTravel(id);
    RideMap.select(null);
    const travel = state.travels.find((t) => t.id === id);
    if (!wide()) togglePanel(false);
    render();
    if (travel) RideDrawer.showTravel({ ...travel, span: travelSpan(travel) }, totals(), base());
    else closeDrawer();
    // After the drawer has said how tall it is, so the travel fits above it.
    requestAnimationFrame(() => RideMap.fit(travel ? travel.bounds : overview()));
  }

  function showRide(p) {
    RideMap.select(p.id);
    if (!wide()) togglePanel(false);
    RideDrawer.showRide(p, base());
  }

  function closeDrawer() {
    RideMap.select(null);
    RideDrawer.close();
  }

  // The drawer's height (0: closed): the camera keeps the map's middle above it.
  function drawerHeight(px) {
    if (px === state.drawer) return;
    state.drawer = px;
    RideMap.setInset(panelInset());
  }

  function togglePanel(open) {
    document.body.classList.toggle("panel-closed", !open);
    $("panel").inert = !open;
    $("panel-open").inert = open;
    RideMap.setInset(panelInset());
  }

  let toastTimer = 0;
  function toast(text, error = false) {
    const el = $("toast");
    el.textContent = text;
    el.classList.toggle("error", error);
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (el.hidden = true), 5000);
  }

  function escape(text) {
    return text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  }

  // ---- actions ----
  function logIn() {
    (window.top || window).location.href = "/login?next=/rides/";
  }

  async function upload(files) {
    const label = $("upload");
    label.classList.add("busy");
    let added = 0, dupes = 0, failed = 0;
    for (const file of files) {
      toast(`Uploading ${file.name}…`);
      const form = new FormData();
      form.append("file", file);
      try {
        const r = await api("v1/activities/upload?provider=upload", { method: "POST", body: form });
        added += r.imported || 0; dupes += r.duplicates || 0; failed += r.failed || 0;
      } catch (e) {
        failed++;
        toast(`${file.name}: ${e.message}`, true);
      }
    }
    label.classList.remove("busy");
    toast([`${added} ${added === 1 ? "ride" : "rides"} added`, dupes && `${dupes} already there`, failed && `${failed} failed`].filter(Boolean).join(", "), failed > 0 && !added);
    if (added) await load();
  }

  // ---- start ----
  async function start() {
    const token = window.RIDES_CONFIG?.mapboxToken;
    if (!token || token.startsWith("__")) {
      toast("The map needs a Mapbox token (MAPBOX_TOKEN on the site).", true);
    } else {
      RideMap.create($("map"), token, { onRide: showRide, onEmpty: closeDrawer, initialLook: MapSettings.get() });
      RideMap.setInset(panelInset(), false);
    }
    MapSettings.attach($("looks"), (look) => RideMap.setLook(look));
    $("panel-open").inert = true;
    window.addEventListener("resize", () => RideMap.setInset(panelInset(), false));
    RideDrawer.init({
      json: (path) => api(path),
      viewUrl,
      onTravel: chooseTravel,
      onClose: () => RideMap.select(null),
      onPoint: (lngLat) => RideMap.setPoint(lngLat),
      onHeight: drawerHeight,
    });
    $("panel-close").onclick = () => togglePanel(false);
    $("panel-open").onclick = () => togglePanel(true);
    $("login").onclick = logIn;
    $("note").addEventListener("click", (e) => {
      if (e.target.closest("[data-login]")) { e.preventDefault(); logIn(); }
    });
    $("upload-file").onchange = (e) => {
      const files = [...e.target.files];
      e.target.value = "";
      if (files.length) upload(files);
    };
    await signIn();
    await load();
  }

  start();
})();
