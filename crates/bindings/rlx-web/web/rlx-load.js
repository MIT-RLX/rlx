// RLX - versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Loads the wasm bundle in a page or a Web Worker: the SIMD build
// (`pkg-simd/`, `build.py --simd-variant`) where the browser has wasm SIMD,
// else the plain one (`pkg/`). Also starts the GPU backends in the order the
// demos use them: WebGL2 at once (it needs no setup), WebGPU in the
// background, so nothing waits on a slow or missing WebGPU adapter.

// A module using one SIMD instruction (i8x16.popcnt); `validate` answers
// without compiling anything. Safari has had wasm SIMD since 16.4.
const SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15,
  253, 98, 11,
]);

/** Whether this browser runs wasm SIMD (simd128). */
export const simd = typeof WebAssembly === "object" && WebAssembly.validate(SIMD_PROBE);

/**
 * Import and initialize the bundle. Resolves to the wasm-bindgen module with
 * `simd` (which build loaded) added. The literal import paths are what
 * `tools/build_site.py` follows to ship both builds.
 */
export async function loadRlx() {
  let mod = null;
  let usedSimd = false;
  if (simd) {
    try {
      mod = await import("./pkg-simd/rlx_web.js");
      await mod.default();
      usedSimd = true;
    } catch {
      // No SIMD build deployed (a plain `build.py` run): the plain one works everywhere.
      mod = null;
    }
  }
  if (!mod) {
    mod = await import("./pkg/rlx_web.js");
    await mod.default();
  }
  return Object.assign(Object.create(null), mod, { simd: usedSimd });
}

let webgl2 = null;

/**
 * WebGL2 in this context: a page canvas or, in a worker, an OffscreenCanvas.
 * Probed once and the probe's context given back at once: a browser keeps only
 * so many live (16; fewer in a worker) and drops the oldest past that, which
 * could be the one rlx-webgl is running on.
 */
export function webgl2Available() {
  if (webgl2 !== null) return webgl2;
  let gl = null;
  try {
    gl = typeof OffscreenCanvas !== "undefined"
      ? new OffscreenCanvas(1, 1).getContext("webgl2")
      : typeof document !== "undefined" ? document.createElement("canvas").getContext("webgl2") : null;
  } catch {
    gl = null;
  }
  webgl2 = !!gl;
  gl?.getExtension("WEBGL_lose_context")?.loseContext();
  return webgl2;
}

/**
 * Start WebGPU in the background. The promise resolves to true once an adapter
 * and device are up, false when the bundle lacks WebGPU, the browser has none,
 * or setup did not finish within `timeoutMs` (it may still finish later; the
 * bundle then has WebGPU for anything that asks again).
 */
export function startWebgpu(rlx, timeoutMs = 8000) {
  if (typeof rlx.init_webgpu !== "function") return Promise.resolve(false);
  if (typeof navigator === "undefined" || !navigator.gpu) return Promise.resolve(false);
  const init = rlx.init_webgpu().then(
    (ok) => !!ok,
    () => false,
  );
  const timeout = new Promise((r) => setTimeout(() => r(false), timeoutMs));
  return Promise.race([init, timeout]);
}
