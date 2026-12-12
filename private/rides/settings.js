// The map's look: Monotone (default), Colour or Satellite, a segmented control beside Log in.
// Kept in this browser (localStorage); RideMap.setLook applies it.
(function () {
  const KEY = "ride-map-look";
  const LOOKS = [["monotone", "Monotone"], ["colour", "Colour"], ["satellite", "Satellite"]];

  function load() {
    try {
      const saved = localStorage.getItem(KEY);
      return LOOKS.some(([id]) => id === saved) ? saved : "monotone";
    } catch (e) { return "monotone"; }
  }

  let look = load();

  window.MapSettings = {
    get: () => look,
    // container: an empty .seg element; onChange gets the chosen look.
    attach(container, onChange) {
      container.innerHTML = "";
      for (const [id, label] of LOOKS) {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = label;
        b.classList.toggle("active", id === look);
        b.onclick = () => {
          if (id === look) return;
          look = id;
          try { localStorage.setItem(KEY, id); } catch (e) {}
          for (const other of container.children) other.classList.toggle("active", other === b);
          onChange(id);
        };
        container.append(b);
      }
    },
  };
})();
