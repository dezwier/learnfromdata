// Phones: the top bar steps aside while you scroll down and comes back when you scroll up, on
// every page: the page itself, or an app in a frame (all frames are on this origin, so their
// scrolling is seen here too, whatever element scrolls in them).
//
// A scroll keeps its momentum: nothing is resized while it runs. On a full-screen page (fill) the
// bar and the frame slide together (transforms). Then:
// - an app that says it can (a first {type: "lfd-chrome"} message, Accounting) gets a frame the
//   whole screen tall for good, and is told the bar's height and state ({type: "lfd-chrome-h"})
//   to keep its own bottom in sight while the bar covers the frame's top;
// - any other frame is made the whole screen tall as soon as a finger touches it (before a scroll
//   starts, so no momentum is cut), the bar then covering nothing but its bottom edge, and is
//   fitted back to the room left once the finger is off and the scroll has come to rest. So no
//   empty strip shows below it while the bar slides away.

const NARROW = "(max-width: 900px)";
const QUIET_MS = 180; // no scroll for this long: the scroll (and its momentum) is over

export function topBar(): void {
  const root = document.documentElement;
  const header = document.querySelector<HTMLElement>(".site-header");
  if (!header) return;
  const narrow = matchMedia(NARROW);
  const main = document.querySelector<HTMLElement>(".fill-main");
  const frames = () => [...document.querySelectorAll<HTMLIFrameElement>(".fill-main iframe")];
  const sliders = new Set<Window>(); // frames whose app keeps its own bottom in sight
  let hidden = false;
  let settle = 0;
  let touching = false;

  const barHeight = () => header.offsetHeight;
  const setHeight = () => root.style.setProperty("--header-h", `${barHeight()}px`);
  setHeight();

  const tell = () => {
    for (const w of sliders) w.postMessage({ type: "lfd-chrome-h", height: barHeight(), hidden }, location.origin);
  };
  // The room a fill frame leaves for the bar: changed only when no scroll is running.
  const room = (full: boolean) => root.style.setProperty("--bar-room", full ? "0px" : "var(--header-h, 4.3rem)");
  const fit = () => (touching ? later() : room(hidden));
  const later = () => {
    clearTimeout(settle);
    settle = window.setTimeout(fit, QUIET_MS);
  };

  const set = (on: boolean) => {
    if (on && header.querySelector('[aria-expanded="true"]')) on = false; // the menu is open
    if (on === hidden) return;
    hidden = on;
    root.classList.toggle("chrome-hidden", on);
    tell();
  };

  // One rule for every scroller: down hides, up (or near the top) shows; small moves add up.
  const last = new WeakMap<object, number>();
  const onScroll = (el: Element) => {
    if (main) later();
    const y = el.scrollTop;
    const dy = y - (last.get(el) ?? 0); // a scroller not seen yet started at the top
    if (!narrow.matches || y <= barHeight()) set(false);
    // At the bottom, a frame that grows pulls scrollTop back: that is no scroll up.
    else if (dy < 0 && y + el.clientHeight >= el.scrollHeight - 2) {}
    else if (dy > 8) set(true);
    else if (dy < -8) set(false);
    else return;
    last.set(el, y);
  };
  const listen = (doc: Document, framed = false) => {
    if (framed && main) {
      doc.addEventListener("touchstart", () => {
        touching = true;
        if (narrow.matches) room(true);
        later();
      }, { capture: true, passive: true });
      const up = () => {
        touching = false;
        later();
      };
      doc.addEventListener("touchend", up, { capture: true, passive: true });
      doc.addEventListener("touchcancel", up, { capture: true, passive: true });
    }
    doc.addEventListener(
      "scroll",
      (e) => {
        const t = e.target;
        onScroll(t instanceof Element ? t : (doc.scrollingElement ?? doc.documentElement));
      },
      { capture: true, passive: true },
    );
  };

  listen(document);
  const watchFrame = (frame: HTMLIFrameElement) => {
    try {
      const doc = frame.contentDocument; // null or a throw for a frame on another origin
      if (doc && doc.URL !== "about:blank") listen(doc, true);
    } catch {
      /* not ours to watch */
    }
  };
  for (const frame of frames()) {
    frame.addEventListener("load", () => watchFrame(frame));
    watchFrame(frame);
  }

  window.addEventListener("message", (e) => {
    if (e.origin !== location.origin || e.data?.type !== "lfd-chrome" || !e.source) return;
    if (!frames().some((f) => f.contentWindow === e.source)) return;
    const w = e.source as Window;
    if (!sliders.has(w)) {
      sliders.add(w);
      main?.setAttribute("data-slides", "");
    }
    tell();
  });

  window.addEventListener("resize", () => {
    setHeight();
    if (!narrow.matches) set(false);
    fit();
    tell();
  });
  fit();
}
