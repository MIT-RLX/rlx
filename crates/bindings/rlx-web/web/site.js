// RLX - versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Theme (system / light / dark, shared with the project site through the same
// localStorage key) and, when the page is served inside the site under
// demos/app/, the site's top bar. Loaded as a classic script in <head> so a
// stored theme applies before first paint. Standalone (`just serve-web`, the
// tab-cluster Space) pages get only the theme switch.

(function () {
  const KEY = "rlx-theme";
  const root = document.documentElement;
  const dark = matchMedia("(prefers-color-scheme: dark)");
  let probe;

  function stored() {
    try {
      const t = localStorage.getItem(KEY);
      return t === "light" || t === "dark" ? t : "system";
    } catch {
      return "system";
    }
  }

  function apply(t) {
    if (t === "system") delete root.dataset.theme;
    else root.dataset.theme = t;
  }

  apply(stored());

  /** The theme actually shown; canvas drawing code reads colors after this. */
  window.rlxTheme = {
    resolved: () => root.dataset.theme || (dark.matches ? "dark" : "light"),
    /**
     * A theme color custom property as a concrete `rgb(…)` canvas can use,
     * e.g. `color("--fg-muted")`. Custom properties are not computed values,
     * so `light-dark()` is resolved through an element's `color`.
     */
    color(name) {
      probe ??= Object.assign(document.createElement("i"), { hidden: true });
      if (!probe.isConnected) root.append(probe);
      probe.style.color = `var(${name})`;
      return getComputedStyle(probe).color;
    },
  };

  const ICONS = {
    system: "M3 4h18v12H3zM8 20h8M12 16v4",
    light:
      "M12 7a5 5 0 1 0 0 10a5 5 0 1 0 0-10zM12 1v2M12 21v2M4.2 4.2l1.4 1.4M18.4 18.4l1.4 1.4M1 12h2M21 12h2M4.2 19.8l1.4-1.4M18.4 5.6l1.4-1.4",
    dark: "M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z",
  };

  function themeSwitch() {
    const group = document.createElement("div");
    group.className = "theme-switch";
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", "Theme");
    for (const t of ["system", "light", "dark"]) {
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.theme = t;
      b.title = b.ariaLabel = t[0].toUpperCase() + t.slice(1) + " theme";
      b.innerHTML =
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
        `<path d="${ICONS[t]}"/></svg>`;
      b.addEventListener("click", () => {
        try {
          if (t === "system") localStorage.removeItem(KEY);
          else localStorage.setItem(KEY, t);
        } catch {}
        apply(t);
        sync();
      });
      group.append(b);
    }
    function sync() {
      const current = stored();
      for (const b of group.children) b.ariaPressed = String(b.dataset.theme === current);
      window.dispatchEvent(new Event("rlx-theme"));
    }
    dark.addEventListener("change", () => window.dispatchEvent(new Event("rlx-theme")));
    sync();
    return group;
  }

  function siteBar(siteRoot) {
    const bar = document.createElement("header");
    bar.className = "rlx-bar";
    bar.innerHTML =
      `<a class="brand" href="${siteRoot}">RLX</a>` +
      '<div class="end"><nav>' +
      `<a href="${siteRoot}docs/">Docs</a>` +
      `<a href="${siteRoot}demos/" aria-current="page">Demos</a>` +
      '<a href="https://docs.rs/rlx" title="API reference on docs.rs">API</a>' +
      '<a href="https://arxiv.org/abs/2609.37916">Paper</a>' +
      '<a href="https://github.com/MIT-RLX/rlx">GitHub</a>' +
      "</nav></div>";
    bar.querySelector(".end").append(themeSwitch());
    return bar;
  }

  document.addEventListener("DOMContentLoaded", () => {
    const at = location.pathname.indexOf("/demos/app/");
    if (at >= 0) {
      document.body.prepend(siteBar(location.pathname.slice(0, at) + "/"));
    } else {
      const float = document.createElement("div");
      float.className = "rlx-float";
      float.append(themeSwitch());
      document.body.append(float);
    }
  });
})();
