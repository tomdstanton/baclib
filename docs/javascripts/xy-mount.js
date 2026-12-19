(() => {
  const views = new Map();
  let lastScheme = null;

  function decodeBase64(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) {
      bytes[i] = bin.charCodeAt(i);
    }
    return bytes.buffer;
  }

  function destroyView(el, view) {
    try {
      view.destroy();
    } catch (_) {
      // Ignore teardown errors when DOM node was already removed.
    }
    views.delete(el);
  }

  function syncCharts() {
    for (const [el, view] of views) {
      if (!el.isConnected) {
        destroyView(el, view);
      }
    }
    if (!window.xy || typeof window.xy.renderStandalone !== "function") {
      return;
    }
    for (const el of document.querySelectorAll(".baclib-xy-chart[data-xy-spec]")) {
      if (views.has(el)) {
        continue;
      }
      const spec = JSON.parse(el.getAttribute("data-xy-spec") || "{}");
      const blob = decodeBase64(el.getAttribute("data-xy-blob") || "");
      views.set(el, window.xy.renderStandalone(el, spec, blob));
    }
  }

  function remountCharts() {
    for (const [el, view] of Array.from(views.entries())) {
      destroyView(el, view);
      if (el.isConnected) {
        el.replaceChildren();
      }
    }
    syncCharts();
  }

  function observeTheme() {
    if (!document.body || typeof MutationObserver === "undefined") {
      return;
    }
    lastScheme = document.body.getAttribute("data-md-color-scheme");
    const observer = new MutationObserver(() => {
      const nextScheme = document.body.getAttribute("data-md-color-scheme");
      if (nextScheme !== lastScheme) {
        lastScheme = nextScheme;
        remountCharts();
      }
    });
    observer.observe(document.body, {
      attributes: true,
      attributeFilter: ["data-md-color-scheme"],
    });
  }

  window.__baclibSyncXyCharts = syncCharts;
  syncCharts();
  if (document.body) {
    observeTheme();
  } else {
    document.addEventListener("DOMContentLoaded", () => {
      observeTheme();
      syncCharts();
    });
  }
  if (typeof document$ !== "undefined") {
    document$.subscribe(syncCharts);
  }
})();
