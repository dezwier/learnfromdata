// Parses an export off the page's main thread, so the page stays responsive.
importScripts("health-core.js");

onmessage = async (e) => {
  let last = 0;
  try {
    const data = await self.HealthCore.parse(e.data, (f, n) => {
      const now = Date.now();
      if (now - last < 150 && f < 1) return;
      last = now;
      postMessage({ type: "progress", f, n });
    });
    postMessage({ type: "done", data });
  } catch (err) {
    postMessage({ type: "error", message: (err && err.message) || String(err) });
  }
};
