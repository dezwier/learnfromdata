// The map: Mapbox GL JS, styled like the Cycle Travels phone app (its lib/features/map/
// ride_line_style.dart): each ride in its travel's colour with a pale hairline, the chosen one
// wider; the other travels fade while one is chosen. The camera's padding keeps the world and
// every fit in the part of the screen the side panel leaves free.
(function () {
  const SOURCE = "rides";
  const LINE = "rides-line";
  const SELECTED = "rides-line-selected";
  const DEFAULT_COLOR = "#5E8B73";
  const BORDER = "#F2F7F4";
  // The three looks (settings.js picks one): Mapbox Standard in grey or in colour, or its
  // satellite version. Roads, transit, points of interest and 3D are off in all of them.
  const LOOKS = {
    monotone: { style: "mapbox://styles/mapbox/standard", theme: "monochrome" },
    colour: { style: "mapbox://styles/mapbox/standard", theme: "default" },
    satellite: { style: "mapbox://styles/mapbox/standard-satellite" },
  };
  const NONE = "hsla(0, 0%, 0%, 0)";
  const EUROPE = [-18, 31, 40, 66];
  const color = ["coalesce", ["get", "route_color"], DEFAULT_COLOR];
  // Wider as you zoom in, so a route stays readable over streets. On the globe (zoomed out) Mapbox
  // draws a line cos(latitude) as wide as at the equator, so a ride's width is multiplied by its
  // own 1/cos(latitude) ("w", from setRides) until the map turns flat around zoom 6.
  const globeScale = ["coalesce", ["get", "w"], 1];
  const width = (base) => [
    "interpolate", ["linear"], ["zoom"],
    2, ["*", base, globeScale],
    5, ["*", base * 1.15, globeScale],
    7, base * 1.25,
    9, base * 1.35,
    14, base * 1.8,
  ];

  function middleLatitude(geometry) {
    let c = geometry?.coordinates;
    while (Array.isArray(c) && Array.isArray(c[0])) c = c[Math.floor(c.length / 2)];
    return Array.isArray(c) && typeof c[1] === "number" ? c[1] : 0;
  }

  function withGlobeScale(collection) {
    const features = (collection.features || []).map((f) => {
      const lat = Math.max(-80, Math.min(80, middleLatitude(f.geometry)));
      return { ...f, properties: { ...f.properties, w: 1 / Math.cos((lat * Math.PI) / 180) } };
    });
    return { ...collection, features };
  }

  let map = null;
  let ready = false;
  let rides = { type: "FeatureCollection", features: [] };
  let travelId = null;
  let selectedId = null;
  let inset = { top: 0, left: 0, bottom: 0 };
  let point = null;
  let covers = [];
  let look = "monotone";
  const opacity = () => (travelId ? ["case", ["==", ["get", "story_id"], travelId], 0.95, 0.22] : 0.95);

  function addLayers() {
    map.addSource(SOURCE, { type: "geojson", data: rides, tolerance: 0.05 });
    const line = (id, w, border, extra) => ({
      id, type: "line", source: SOURCE, slot: "top",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": color, "line-width": width(w), "line-border-width": border,
        "line-border-color": BORDER, "line-emissive-strength": 1, ...extra,
      },
    });
    map.addLayer(line(LINE, 3.4, 0.35, { "line-opacity": opacity() }));
    map.addLayer({ ...line(SELECTED, 6.5, 0.5, { "line-opacity": 1 }), filter: ["==", ["get", "id"], ""] });
  }

  function paint() {
    if (!ready) return;
    map.getSource(SOURCE).setData(rides);
    map.setPaintProperty(LINE, "line-opacity", opacity());
    map.setFilter(SELECTED, ["==", ["get", "id"], selectedId || ""]);
  }

  function rideAt(point) {
    const pad = 10;
    const hits = map.queryRenderedFeatures(
      [[point.x - pad, point.y - pad], [point.x + pad, point.y + pad]],
      { layers: [SELECTED, LINE] },
    );
    return hits.length ? hits[0].properties : null;
  }

  // Light follows the device's clock: dawn, day, dusk, night.
  function lightNow() {
    const h = new Date().getHours() + new Date().getMinutes() / 60;
    if (h >= 6 && h < 8) return "dawn";
    if (h >= 8 && h < 18.5) return "day";
    if (h >= 18.5 && h < 21) return "dusk";
    return "night";
  }

  function basemapConfig() {
    const config = {
      lightPreset: lightNow(),
      showPlaceLabels: true, showRoadLabels: false, showTransitLabels: false,
      showPointOfInterestLabels: false, showPedestrianRoads: false,
      showAdminBoundaries: true, colorAdminBoundaries: "hsla(0, 0%, 45%, 0.45)",
    };
    if (look === "satellite") return { ...config, showRoadsAndTransit: false };
    return {
      ...config, theme: LOOKS[look].theme,
      // Standard has no switch for road lines: draw them in no colour.
      colorRoads: NONE, colorTrunks: NONE, colorMotorways: NONE,
      showLandmarkIcons: false, show3dObjects: false,
    };
  }

  function applyConfig() {
    if (!ready) return;
    for (const [key, value] of Object.entries(basemapConfig())) {
      try { map.setConfigProperty("basemap", key, value); } catch (e) {}
    }
  }

  // The zoom at which the globe fills about 80% of the free space, so a phone's strip under the
  // panel shows the whole world too. Mapbox draws the globe 512·2^z/π px across, divided by the
  // cosine of the centre's latitude.
  function worldZoom(lat = 30) {
    const box = map.getContainer();
    const free = Math.min(box.clientWidth - inset.left, box.clientHeight - inset.top - inset.bottom);
    const across = (0.8 * free * Math.cos((lat * Math.PI) / 180) * Math.PI) / 512;
    return Math.max(0, Math.min(2.2, Math.log2(across)));
  }

  function padding() {
    return { top: inset.top, left: inset.left, right: 0, bottom: inset.bottom };
  }

  window.RideMap = {
    create(container, token, { onRide, onEmpty, initialLook }) {
      mapboxgl.accessToken = token;
      look = LOOKS[initialLook] ? initialLook : "monotone";
      map = new mapboxgl.Map({
        container, style: LOOKS[look].style, projection: "globe",
        bounds: EUROPE, minZoom: 0, maxZoom: 18,
        config: { basemap: basemapConfig() },
      });
      map.addControl(new mapboxgl.NavigationControl(), "bottom-right");
      map.on("style.load", () => {
        addLayers();
        ready = true;
        applyConfig();
        paint();
        container.querySelector(".map-wait")?.remove();
      });
      map.on("mousemove", (e) => {
        if (ready) map.getCanvas().style.cursor = rideAt(e.point) ? "pointer" : "";
      });
      map.on("click", (e) => {
        if (!ready) return;
        const ride = rideAt(e.point);
        ride ? onRide(ride) : onEmpty();
      });
      setInterval(applyConfig, 10 * 60 * 1000);
    },
    setRides(collection) { rides = withGlobeScale(collection); paint(); },
    setTravel(id) {
      travelId = id || null;
      paint();
      for (const c of covers) {
        c.el.classList.toggle("faded", Boolean(travelId) && c.id !== travelId);
        c.el.classList.toggle("chosen", c.id === travelId);
        c.marker.getElement().style.zIndex = c.id === travelId ? 2 : "";
      }
    },

    // One photo per travel on the map: [{id, lngLat, src}]; a click calls onPick(id).
    setCovers(list, onPick) {
      if (!map) return;
      covers.forEach((c) => c.marker.remove());
      covers = (list || []).filter((c) => c.lngLat && c.src).map((c) => {
        // Mapbox sets the pin's own transform and opacity: the look lives on the button inside.
        const pin = document.createElement("div");
        const el = document.createElement("button");
        el.type = "button";
        el.className = "cover";
        el.setAttribute("aria-label", c.title || "Travel");
        el.title = c.title || "";
        const img = document.createElement("img");
        img.alt = "";
        img.src = c.src;
        img.onerror = () => marker.remove();
        el.append(img);
        pin.append(el);
        el.onclick = (e) => { e.stopPropagation(); onPick(c.id); };
        const marker = new mapboxgl.Marker({ element: pin }).setLngLat(c.lngLat).addTo(map);
        return { id: c.id, el, marker };
      });
    },

    // The spot under the elevation chart's cursor, or null.
    setPoint(lngLat) {
      if (!map) return;
      if (!lngLat) { point?.remove(); point = null; return; }
      if (!point) {
        const el = document.createElement("div");
        el.className = "track-point";
        point = new mapboxgl.Marker({ element: el });
      }
      point.setLngLat(lngLat).addTo(map);
    },
    select(id) { selectedId = id || null; paint(); },

    setLook(next) {
      if (!LOOKS[next] || next === look) return;
      const sameStyle = LOOKS[next].style === LOOKS[look].style;
      look = next;
      if (sameStyle) return applyConfig();
      ready = false;
      map.setStyle(LOOKS[look].style, { config: { basemap: basemapConfig() } });
    },

    // The part of the screen the side panel covers ({top} on phones, {left} on laptops): the
    // camera slides so its centre stays in the middle of what is left.
    setInset(next, animate = true) {
      inset = { top: next.top || 0, left: next.left || 0, bottom: next.bottom || 0 };
      if (!map) return;
      if (animate) map.easeTo({ padding: padding(), duration: 450, easing: (t) => 1 - Math.pow(1 - t, 3) });
      else map.setPadding(padding());
    },

    // bounds: [minLng, minLat, maxLng, maxLat]; null: Europe, the default view.
    fit(bounds) {
      if (!map) return;
      bounds = bounds || EUROPE;
      const pad = { top: inset.top + 70, bottom: inset.bottom + 50, right: 70, left: inset.left + 60 };
      const box = [[bounds?.[0], bounds?.[1]], [bounds?.[2], bounds?.[3]]];
      const camera = bounds && map.cameraForBounds(box, { padding: pad, maxZoom: 13 });
      // Rides across much of the world: the whole globe in the free space, centred on them.
      const center = bounds ? [(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2] : [10, 30];
      if (!camera || camera.zoom < worldZoom(center[1]) + 1) {
        map.easeTo({ center, zoom: worldZoom(center[1]), padding: padding(), duration: 900 });
        return;
      }
      map.fitBounds(box, { padding: pad, maxZoom: 13, duration: 900 });
    },
  };
})();
