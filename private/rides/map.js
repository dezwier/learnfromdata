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
  const STYLES = {
    standard: "mapbox://styles/mapbox/standard",
    satellite: "mapbox://styles/mapbox/standard-satellite",
  };
  const color = ["coalesce", ["get", "route_color"], DEFAULT_COLOR];
  // Wider as you zoom in, so a route stays readable over streets.
  const width = (base) => ["interpolate", ["linear"], ["zoom"], 2, base, 9, base * 1.35, 14, base * 1.8];

  let map = null;
  let ready = false;
  let rides = { type: "FeatureCollection", features: [] };
  let travelId = null;
  let selectedId = null;
  let inset = { top: 0, left: 0 };
  let options = {};
  let style = null;

  const siteDark = () => document.documentElement.dataset.theme === "dark";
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
    map.addLayer(line(LINE, 4.5, 0.45, { "line-opacity": opacity() }));
    map.addLayer({ ...line(SELECTED, 8.5, 0.6, { "line-opacity": 1 }), filter: ["==", ["get", "id"], ""] });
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

  // ---- map options (settings.js): light, theme, labels, 3D, projection, style ----
  function basemapConfig() {
    const light = options.light && options.light !== "auto" ? options.light : siteDark() ? "night" : "day";
    return {
      lightPreset: light,
      theme: options.theme || "default",
      showPlaceLabels: options.placeLabels !== false,
      showRoadLabels: options.roadLabels !== false,
      showPointOfInterestLabels: options.poiLabels === true,
      showTransitLabels: options.transitLabels === true,
      show3dObjects: options.objects3d !== false,
    };
  }

  function applyConfig() {
    // Not isStyleLoaded(): that is false while tiles load, which would drop a quick second change.
    if (!ready) return;
    for (const [key, value] of Object.entries(basemapConfig())) {
      try { map.setConfigProperty("basemap", key, value); } catch (e) {}
    }
    map.setProjection(options.projection === "mercator" ? "mercator" : "globe");
  }

  // The zoom at which the globe fills about 80% of the free space, so a phone's strip under the
  // panel shows the whole world too. Mapbox draws the globe 512·2^z/π px across, divided by the
  // cosine of the centre's latitude.
  function worldZoom(lat = 30) {
    const box = map.getContainer();
    const free = Math.min(box.clientWidth - inset.left, box.clientHeight - inset.top);
    const across = (0.8 * free * Math.cos((lat * Math.PI) / 180) * Math.PI) / 512;
    return Math.max(0, Math.min(2.2, Math.log2(across)));
  }

  function padding() {
    return { top: inset.top, left: inset.left, right: 0, bottom: 0 };
  }

  window.RideMap = {
    create(container, token, { onRide, onEmpty, initial }) {
      mapboxgl.accessToken = token;
      options = initial || {};
      style = options.style === "satellite" ? "satellite" : "standard";
      map = new mapboxgl.Map({
        container, style: STYLES[style],
        center: [10, 30], zoom: 1.6, minZoom: 0, maxZoom: 18,
        projection: options.projection === "mercator" ? "mercator" : "globe",
        config: { basemap: basemapConfig() },
      });
      map.setPadding(padding());
      map.setZoom(worldZoom());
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
      window.addEventListener("lfd-theme", applyConfig);
    },
    setRides(collection) { rides = collection; paint(); },
    setTravel(id) { travelId = id || null; paint(); },
    select(id) { selectedId = id || null; paint(); },

    setOptions(next) {
      options = { ...next };
      const wanted = options.style === "satellite" ? "satellite" : "standard";
      if (wanted !== style) {
        style = wanted;
        ready = false;
        map.setStyle(STYLES[style], { config: { basemap: basemapConfig() } });
      } else {
        applyConfig();
      }
    },

    // The part of the screen the side panel covers ({top} on phones, {left} on laptops): the
    // camera slides so its centre stays in the middle of what is left.
    setInset(next, animate = true) {
      inset = { top: next.top || 0, left: next.left || 0 };
      if (!map) return;
      if (animate) map.easeTo({ padding: padding(), duration: 450, easing: (t) => 1 - Math.pow(1 - t, 3) });
      else map.setPadding(padding());
    },

    // bounds: [minLng, minLat, maxLng, maxLat]; null: the whole world.
    fit(bounds) {
      if (!map) return;
      const pad = { top: inset.top + 70, bottom: 90, right: 70, left: inset.left + 60 };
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
