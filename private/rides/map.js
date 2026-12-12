// The map: Mapbox GL JS, styled like the Cycle Travels phone app (its lib/features/map/
// ride_line_style.dart): each ride in its travel's colour with a pale hairline, the chosen one
// twice as wide; the other travels fade while one is chosen.
(function () {
  const SOURCE = "rides";
  const LINE = "rides-line";
  const SELECTED = "rides-line-selected";
  const DEFAULT_COLOR = "#5E8B73";
  const BORDER = "#F2F7F4";
  const color = ["coalesce", ["get", "route_color"], DEFAULT_COLOR];

  let map = null;
  let ready = false;
  let rides = { type: "FeatureCollection", features: [] };
  let travelId = null;
  let selectedId = null;

  const dark = () => document.documentElement.dataset.theme === "dark";
  const opacity = () => (travelId ? ["case", ["==", ["get", "story_id"], travelId], 0.92, 0.22] : 0.92);

  function addLayers() {
    map.addSource(SOURCE, { type: "geojson", data: rides, tolerance: 0.05 });
    const line = (id, width, border, extra) => ({
      id, type: "line", source: SOURCE, slot: "top",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": color, "line-width": width, "line-border-width": border,
        "line-border-color": BORDER, "line-emissive-strength": 1, ...extra,
      },
    });
    map.addLayer(line(LINE, 3.5, 0.35, { "line-opacity": opacity() }));
    map.addLayer({ ...line(SELECTED, 7, 0.5, { "line-opacity": 1 }), filter: ["==", ["get", "id"], ""] });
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

  function lightPreset() {
    try { map.setConfigProperty("basemap", "lightPreset", dark() ? "night" : "day"); } catch (e) {}
  }

  window.RideMap = {
    create(container, token, { onRide, onEmpty }) {
      mapboxgl.accessToken = token;
      map = new mapboxgl.Map({
        container, style: "mapbox://styles/mapbox/standard",
        center: [4.0, 51.0], zoom: 3, minZoom: 1.5, maxZoom: 18,
        config: { basemap: { lightPreset: dark() ? "night" : "day" } },
      });
      map.addControl(new mapboxgl.NavigationControl(), "bottom-right");
      map.on("style.load", () => {
        addLayers();
        ready = true;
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
      window.addEventListener("lfd-theme", lightPreset);
    },
    setRides(collection) { rides = collection; paint(); },
    setTravel(id) { travelId = id || null; paint(); },
    select(id) { selectedId = id || null; paint(); },
    // bounds: [minLng, minLat, maxLng, maxLat]; left: pixels the side panel covers.
    fit(bounds, left) {
      if (!map || !bounds) return;
      map.fitBounds([[bounds[0], bounds[1]], [bounds[2], bounds[3]]], {
        padding: { top: 70, bottom: 90, right: 70, left: left + 50 }, maxZoom: 13, duration: 900,
      });
    },
  };
})();
