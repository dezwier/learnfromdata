// Map options: style, light, colours, labels, 3D and globe, in a small panel behind the ⚙ button.
// Kept in this browser (localStorage); RideMap.setOptions applies them.
(function () {
  const KEY = "ride-map-options";
  const DEFAULTS = {
    style: "standard", light: "auto", theme: "default", projection: "globe",
    placeLabels: true, roadLabels: true, poiLabels: false, transitLabels: false, objects3d: true,
  };

  const CHOICES = [
    { key: "style", label: "Map", options: [["standard", "Streets"], ["satellite", "Satellite"]] },
    { key: "light", label: "Light", options: [["auto", "Site"], ["day", "Day"], ["dawn", "Dawn"], ["dusk", "Dusk"], ["night", "Night"]] },
    { key: "theme", label: "Colours", options: [["default", "Full"], ["faded", "Faded"], ["monochrome", "Grey"]], only: "standard" },
    { key: "projection", label: "Shape", options: [["globe", "Globe"], ["mercator", "Flat"]] },
  ];
  const SWITCHES = [
    ["placeLabels", "Place names"],
    ["roadLabels", "Road names"],
    ["poiLabels", "Points of interest"],
    ["transitLabels", "Transit"],
    ["objects3d", "3D buildings and trees"],
  ];

  function load() {
    try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) || "{}") }; } catch (e) { return { ...DEFAULTS }; }
  }

  let options = load();

  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(options)); } catch (e) {}
  }

  function render(panel, onChange) {
    panel.innerHTML = "";
    const head = document.createElement("div");
    head.className = "settings-head";
    head.innerHTML = '<h2>Map</h2><button type="button" class="link" data-reset>Reset</button>';
    panel.append(head);
    for (const choice of CHOICES) {
      if (choice.only && options.style !== choice.only) continue;
      const row = document.createElement("div");
      row.className = "setting";
      row.innerHTML = `<span>${choice.label}</span><div class="seg"></div>`;
      const seg = row.querySelector(".seg");
      for (const [value, label] of choice.options) {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = label;
        b.classList.toggle("active", options[choice.key] === value);
        b.onclick = () => set(choice.key, value);
        seg.append(b);
      }
      panel.append(row);
    }
    for (const [key, label] of SWITCHES) {
      const row = document.createElement("label");
      row.className = "setting switch";
      row.innerHTML = `<span></span><input type="checkbox">`;
      row.querySelector("span").textContent = label;
      const box = row.querySelector("input");
      box.checked = options[key];
      box.onchange = () => set(key, box.checked);
      panel.append(row);
    }
    head.querySelector("[data-reset]").onclick = () => {
      options = { ...DEFAULTS };
      changed();
    };

    function set(key, value) {
      options[key] = value;
      changed();
    }
    function changed() {
      save();
      onChange({ ...options });
      render(panel, onChange);
    }
  }

  window.MapSettings = {
    get: () => ({ ...options }),
    // button toggles panel; onChange gets every new set of options.
    attach(button, panel, onChange) {
      render(panel, onChange);
      button.onclick = (e) => {
        e.stopPropagation();
        panel.hidden = !panel.hidden;
        button.classList.toggle("active", !panel.hidden);
      };
      document.addEventListener("click", (e) => {
        // composedPath: a choice re-renders the panel, so its button is gone by now.
        const path = e.composedPath();
        if (!panel.hidden && !path.includes(panel) && !path.includes(button)) {
          panel.hidden = true;
          button.classList.remove("active");
        }
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") { panel.hidden = true; button.classList.remove("active"); }
      });
    },
  };
})();
