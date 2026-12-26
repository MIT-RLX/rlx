// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// The vision benchmark's work, off the page's main thread: model setup and the
// training loops on CPU, then WebGL2, then WebGPU (set up in the background
// from the start). The page (vision-bench.js) draws what this reports:
//
//   → { t: "run", slug, steps, mode }        mode: "all" | "cpu-gpu" | "cpu"
//   ← { t: "ready", models, pref, feats, simd }
//   ← { t: "feats", feats }                    once WebGPU's setup settles
//   ← { t: "progress", phase, fraction, meta }
//   ← { t: "log", line }
//   ← { t: "series", chart, name, key, ys }    chart: "loss" | "sps"
//   ← { t: "row", cells }
//   ← { t: "done", ok, status }

import { loadRlx, startWebgpu, webgl2Available } from "./rlx-load.js";

const post = (m) => self.postMessage(m);
const maxDiff = (a, b) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};

let rlx = null;
let webgpuReady = null; // Promise<boolean>
let webgpuOk = null; // settled value, once known

function features() {
  const gpu = typeof rlx.init_webgpu !== "function"
    ? "webgpu✗"
    : webgpuOk === null ? "webgpu (starting…)" : webgpuOk ? "webgpu✓" : "webgpu (no adapter)";
  const gl = typeof rlx.mlp_forward_webgl !== "function"
    ? "webgl✗"
    : webgl2Available() ? "webgl✓" : "webgl (unavailable here)";
  return [gl, gpu, "cpu✓"].join(", ");
}

// One model's training run on one backend, streaming the curves.
async function train(model, backend, x, label, params, steps, lr, span) {
  let p = params;
  const losses = [];
  const spsHist = [];
  const t0 = performance.now();
  const reportEvery = steps > 80 ? 5 : steps > 40 ? 2 : 1;
  const name = { cpu: "CPU", webgl: "WebGL", webgpu: "WebGPU" }[backend];

  for (let i = 0; i < steps; i++) {
    let out;
    if (backend === "cpu") out = model.train_step_cpu(x, label, p, lr);
    else if (backend === "webgl") out = model.train_step_webgl(x, label, p, lr);
    else out = await model.train_step_webgpu(Array.from(x), label, Array.from(p), lr);
    const loss = out[0];
    p = new Float32Array(out.subarray(1));
    losses.push(loss);

    const done = i + 1;
    if (done === 1 || done === steps || done % reportEvery === 0) {
      const sps = done / Math.max((performance.now() - t0) / 1000, 1e-6);
      spsHist.push(sps);
      post({ t: "series", chart: "loss", name: backend, key: backend, ys: losses });
      post({ t: "series", chart: "sps", name: "sps", key: "sps", ys: spsHist });
      post({
        t: "progress",
        phase: `${name} training (${done}/${steps})…`,
        fraction: span[0] + (span[1] - span[0]) * (done / steps),
        meta: `loss=${loss.toFixed(6)} · Δ=${(loss - losses[0]).toFixed(6)} · ${sps.toFixed(1)}/s`,
      });
      if (backend !== "webgl" && (done === 1 || done === steps || done % 10 === 0)) {
        post({ t: "log", line: `  [${backend}] step ${done}/${steps}  loss=${loss.toFixed(6)}  (${sps.toFixed(1)}/s)` });
      }
    }
  }
  const sps = steps / Math.max((performance.now() - t0) / 1000, 1e-6);
  return { initialLoss: losses[0], finalLoss: losses[losses.length - 1], stepsPerSec: sps, losses };
}

const benchCell = (b) =>
  `${b.initialLoss.toFixed(4)} → ${b.finalLoss.toFixed(4)} @ ${b.stepsPerSec.toFixed(1)}/s`;

async function run({ slug, steps, mode }) {
  const seed = 42;
  const lr = 0.01;
  const model = new rlx.VisionBench(slug);
  const info = model.info();
  post({ t: "log", line: info.title });
  post({ t: "log", line: `input=${info.input_len} · params=${info.param_flat_len} · classes=${info.num_classes}` });

  post({ t: "progress", phase: "Initializing…", fraction: 0.02, meta: `seed=${seed}` });
  const params0 = new Float32Array(model.init_params(seed));
  const raw = model.synthetic_batch(seed);
  const label = raw[raw.length - 1];
  const x = new Float32Array(raw.subarray(0, raw.length - 1));

  post({ t: "progress", phase: "CPU forward…", fraction: 0.06, meta: "compile + run" });
  const tFwd = performance.now();
  const cpuLogits = new Float32Array(model.forward_cpu(x, params0));
  post({ t: "log", line: `CPU forward ${(performance.now() - tFwd).toFixed(1)} ms` });

  const cpu = await train(model, "cpu", x, label, params0, steps, lr, [0.1, 0.45]);
  post({
    t: "row",
    cells: [
      "cpu",
      `logits[0..2]=[${[...cpuLogits.slice(0, 3)].map((v) => v.toFixed(4)).join(", ")}]`,
      cpu.losses[0].toFixed(6),
      benchCell(cpu),
    ],
  });

  // WebGL2 first: it needs no setup, and runs where WebGPU does not.
  if (mode === "all") {
    if (typeof model.forward_webgl !== "function") {
      post({ t: "row", cells: ["webgl", "not built (rebuild with --webgl / --all)", "—", "—"] });
    } else if (!webgl2Available()) {
      post({ t: "row", cells: ["webgl", "unavailable (no WebGL2 in workers here)", "—", "—"] });
    } else {
      try {
        post({ t: "progress", phase: "WebGL forward…", fraction: 0.48, meta: "" });
        const glLogits = new Float32Array(model.forward_webgl(x, params0));
        const d = maxDiff(glLogits, cpuLogits).toExponential(2);
        post({ t: "log", line: `WebGL forward · max|Δ|=${d}` });
        let trainCell = "forward only";
        let bench = "—";
        if (info.webgl_train) {
          const gl = await train(model, "webgl", x, label, params0, steps, lr, [0.5, 0.72]);
          trainCell = gl.losses[0].toFixed(6);
          bench = benchCell(gl);
        }
        post({ t: "row", cells: ["webgl", `max|Δ|=${d}`, trainCell, bench] });
      } catch (e) {
        post({ t: "row", cells: ["webgl", String(e), "—", "—"] });
        post({ t: "log", line: `WebGL: ${e}` });
      }
    }
  }

  if (mode !== "cpu") {
    post({ t: "progress", phase: "Waiting for WebGPU…", fraction: 0.75, meta: "" });
    if (typeof rlx.init_webgpu !== "function") {
      post({ t: "row", cells: ["webgpu", "not built (rebuild with --webgpu / --all)", "—", "—"] });
    } else if (!(await webgpuReady)) {
      post({ t: "row", cells: ["webgpu", "no adapter", "—", "—"] });
      post({ t: "log", line: "WebGPU: no adapter" });
    } else {
      try {
        post({ t: "progress", phase: "WebGPU forward…", fraction: 0.77, meta: "async" });
        const t0 = performance.now();
        const gpuLogits = new Float32Array(await model.forward_webgpu(Array.from(x), Array.from(params0)));
        const ms = (performance.now() - t0).toFixed(1);
        const d = maxDiff(gpuLogits, cpuLogits).toExponential(2);
        post({ t: "log", line: `WebGPU forward ${ms} ms · max|Δ|=${d}` });
        const gpu = await train(model, "webgpu", x, label, params0, steps, lr, [0.8, 0.98]);
        post({ t: "row", cells: ["webgpu", `max|Δ|=${d} (${ms} ms)`, gpu.losses[0].toFixed(6), benchCell(gpu)] });
      } catch (e) {
        post({ t: "row", cells: ["webgpu", "—", String(e), "—"] });
        post({ t: "log", line: `WebGPU: ${e}` });
      }
    }
  }
  model.free?.();
  post({ t: "progress", phase: "Done", fraction: 1, meta: "all selected backends finished" });
}

self.onmessage = async ({ data }) => {
  if (data.t !== "run") return;
  try {
    await run(data);
    post({ t: "done", ok: true, status: "bench complete" });
  } catch (e) {
    post({ t: "log", line: `ERROR: ${e}` });
    post({ t: "done", ok: false, status: "error: " + e });
  }
};

async function main() {
  const t0 = performance.now();
  rlx = await loadRlx();
  webgpuReady = startWebgpu(rlx).then((ok) => {
    webgpuOk = ok;
    post({ t: "feats", feats: features() });
    return ok;
  });
  const models = rlx.list_vision_models().map((slug) => ({ slug, title: rlx.vision_model_info(slug).title }));
  post({
    t: "ready",
    models,
    pref: rlx.preferred_backend(),
    feats: features(),
    simd: rlx.simd,
    ms: Math.round(performance.now() - t0),
  });
}

main().catch((e) => post({ t: "done", ok: false, status: "error: " + e }));
