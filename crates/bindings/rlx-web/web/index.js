// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Page side of the forward/backward demo. The wasm and every computation run
// in index-worker.js, so the page stays responsive while the bundle compiles
// and the backends run; this only shows what the worker reports.

const $ = (id) => document.getElementById(id);

const worker = new Worker(new URL("./index-worker.js", import.meta.url), { type: "module" });
worker.onmessage = ({ data: { id, text, cls } }) => {
  const el = $(id);
  if (!el) return;
  el.textContent = text;
  if (cls) el.className = "v " + cls;
};
worker.onerror = (e) => {
  const el = $("status");
  el.textContent = "failed: " + (e.message || "worker error");
  el.className = "v err";
};
