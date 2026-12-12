// Ride Map: every ride on one map, the travels beside it. Data from the Cycle Travels API,
// through this site's nginx (api/ next to this page, see private/rides/README.md):
// signed in, the rider's own rides (api/session trades the site login for an app session);
// signed out, the example rider's travels (api/v1/example/*).
(function () {
  const $ = (id) => document.getElementById(id);
  const number = new Intl.NumberFormat("en");
  const month = new Intl.DateTimeFormat("en", { month: "short", year: "numeric" });
  const day = new Intl.DateTimeFormat("en", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
  const wide = () => window.matchMedia("(min-width: 721px)").matches;

  const state = { token: null, rides: null, travels: [], travelId: null, rider: null };
  const mine = () => Boolean(state.token);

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

  async function load() {
    const prefix = mine() ? "v1" : "v1/example";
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
    closeRide();
    render();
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
      return {
        id: s.id, title: s.title || "Travel", color: s.route_color || "#5E8B73",
        first: s.first_activity_at, last: s.last_activity_at, distance: s.distance_m,
        rides: own.length, bounds: boundsOf(own),
      };
    });
  }

  function totals() {
    let rides = 0, km = 0, climb = 0;
    for (const f of state.rides.features) {
      const p = f.properties || {};
      if (state.travelId && p.story_id !== state.travelId) continue;
      rides++;
      km += (p.distance_m || 0) / 1000;
      climb += p.elevation_m || 0;
    }
    return { rides, km, climb };
  }

  // ---- view ----
  // What the open panel covers, from its layout (not its slide transform).
  function panelInset() {
    const panel = $("panel");
    if (document.body.classList.contains("panel-closed")) return { top: 0, left: 0 };
    return wide() ? { left: panel.offsetLeft + panel.offsetWidth } : { top: panel.offsetTop + panel.offsetHeight };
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

  function travelLine(t) {
    const parts = [];
    if (t.first) {
      const from = month.format(new Date(t.first));
      const to = t.last ? month.format(new Date(t.last)) : from;
      parts.push(from === to ? from : `${from} – ${to}`);
    }
    if (t.distance) parts.push(`${number.format(Math.round(t.distance / 1000))} km`);
    parts.push(`${t.rides} ${t.rides === 1 ? "ride" : "rides"}`);
    return parts.join(" · ");
  }

  function chooseTravel(id) {
    state.travelId = id;
    RideMap.setTravel(id);
    const travel = state.travels.find((t) => t.id === id);
    RideMap.fit(travel ? travel.bounds : overview());
    if (!wide()) togglePanel(false);
    render();
  }

  function showRide(p) {
    RideMap.select(p.id);
    $("ride-name").textContent = p.name || "Ride";
    $("ride-when").textContent = p.started_at ? day.format(new Date(p.started_at)) : "";
    const chip = $("ride-travel");
    chip.hidden = !p.story_id || !p.story_title;
    chip.textContent = p.story_title || "";
    chip.onclick = () => chooseTravel(p.story_id);
    const stats = [];
    if (p.distance_m) stats.push([`${(p.distance_m / 1000).toFixed(1)}`, "km"]);
    if (p.duration_s) stats.push([duration(p.duration_s), "moving"]);
    if (p.elevation_m) stats.push([number.format(Math.round(p.elevation_m)), "m climbed"]);
    $("ride-stats").innerHTML = stats.map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join("");
    $("ride").hidden = false;
  }

  function closeRide() {
    RideMap.select(null);
    $("ride").hidden = true;
  }

  function duration(s) {
    const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60);
    return h ? `${h}h ${m}m` : `${m}m`;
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
      RideMap.create($("map"), token, { onRide: showRide, onEmpty: closeRide, initialLook: MapSettings.get() });
      RideMap.setInset(panelInset(), false);
    }
    MapSettings.attach($("looks"), (look) => RideMap.setLook(look));
    $("panel-open").inert = true;
    window.addEventListener("resize", () => RideMap.setInset(panelInset(), false));
    $("ride-close").onclick = closeRide;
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
