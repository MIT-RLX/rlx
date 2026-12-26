// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// The forward/backward demo's work, off the page's main thread: forward +
// backward on CPU, the transformer, WebGL2, then WebGPU once its background
// setup finishes. Each result is posted the moment it is ready as
// `{ id, text, cls? }` for the element with that id; index.js only displays.

import { loadRlx, startWebgpu, webgl2Available } from "./rlx-load.js";

const post = (id, text, cls) => self.postMessage({ id, text, cls });
const fmt = (a, n = 4) => "[" + Array.from(a).map((v) => v.toFixed(n)).join(", ") + "]";
const maxDiff = (a, b) => Array.from(a).reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);

// Small MLP: in=3, hidden=4, out=2, batch=1.
const D = { in: 3, hid: 4, out: 2 };
const x = new Float32Array([0.4, -0.2, 0.9]);
const target = new Float32Array([1.0, -0.5]);
const mk = (n, f) => Float32Array.from({ length: n }, (_, i) => f(i));
const w1 = mk(D.in * D.hid, (i) => 0.1 * (i % 5) - 0.2);
const b1 = new Float32Array(D.hid);
const w2 = mk(D.hid * D.out, (i) => 0.05 * i - 0.1);
const b2 = new Float32Array(D.out);

// CPU reference results, used to check the GPU backends agree.
let cpuY = null;
let cpuG = null;

function runCpu(rlx) {
  cpuY = rlx.mlp_forward(x, D.in, D.hid, D.out, w1, b1, w2, b2);
  post("cpu-fwd", `x = ${fmt(x)}\ny = relu(x·W1+b1)·W2+b2 = ${fmt(cpuY)}`);

  cpuG = rlx.mlp_grads(x, target, D.in, D.hid, D.out, w1, b1, w2, b2);
  const gW1 = cpuG.slice(1, 1 + D.in * D.hid);
  post(
    "cpu-bwd",
    `target = ${fmt(target)}\nloss   = ${cpuG[0].toFixed(6)}\n∂loss/∂W1 = ${fmt(gW1)}\n(+ ∂b1, ∂W2, ∂b2)`,
  );

  let [tw1, tb1, tw2, tb2] = [w1, b1, w2, b2];
  const l0 = rlx.mlp_loss(x, target, D.in, D.hid, D.out, tw1, tb1, tw2, tb2);
  for (let s = 0; s < 100; s++) {
    const up = rlx.mlp_train_step(x, target, D.in, D.hid, D.out, tw1, tb1, tw2, tb2, 0.05);
    tw1 = up.slice(0, D.in * D.hid);
    tb1 = up.slice(D.in * D.hid, D.in * D.hid + D.hid);
    tw2 = up.slice(D.in * D.hid + D.hid, D.in * D.hid + D.hid + D.hid * D.out);
    tb2 = up.slice(up.length - D.out);
  }
  const l1 = rlx.mlp_loss(x, target, D.in, D.hid, D.out, tw1, tb1, tw2, tb2);
  post("cpu-train", `loss: ${l0.toFixed(6)}  →  ${l1.toFixed(6)}  (100 SGD steps, lr=0.05)`);
}

function gpuReport(label, y, g, ms) {
  return (
    `forward  y = ${fmt(y)}\n` +
    `         max|${label}−cpu| = ${maxDiff(y, cpuY).toExponential(2)}\n` +
    `backward loss = ${g[0].toFixed(6)}\n` +
    `         max|${label}−cpu grads| = ${maxDiff(g, cpuG).toExponential(2)}\n` +
    `time = ${ms} ms`
  );
}

function runTransformer(rlx) {
  // A real decoder-only transformer (RMSNorm + RoPE + causal MHA + SwiGLU)
  // with deterministic synthesized weights — runs end-to-end on the CPU path.
  const cfg = { vocab: 64, dim: 64, layers: 2, heads: 4, headDim: 16, ffn: 128, seed: 1 };
  const tokens = new Float32Array([5, 9, 2, 7, 1, 8, 3]);
  const t0 = performance.now();
  const logits = rlx.transformer_next_logits(
    tokens, cfg.vocab, cfg.dim, cfg.layers, cfg.heads, cfg.headDim, cfg.ffn, cfg.seed,
  );
  const ms = (performance.now() - t0).toFixed(2);
  let arg = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[arg]) arg = i;
  post(
    "tf",
    `config: dim=${cfg.dim}, layers=${cfg.layers}, heads=${cfg.heads}, head_dim=${cfg.headDim}, vocab=${cfg.vocab}\n` +
      `input tokens (${tokens.length}) = [${Array.from(tokens)}]\n` +
      `next-token logits (${logits.length}) = ${fmt(logits.slice(0, 8))} …\n` +
      `greedy next token = ${arg}   (forward ${ms} ms)`,
  );
}

function runWebgl(rlx) {
  if (typeof rlx.mlp_forward_webgl !== "function") {
    post("webgl", "not built (add --webgl)", "warn");
    post("glout", "—");
    return;
  }
  if (!webgl2Available()) {
    post("webgl", "unavailable (no WebGL2 in workers here)", "warn");
    post("glout", "—");
    return;
  }
  try {
    const t0 = performance.now();
    const y = rlx.mlp_forward_webgl(x, D.in, D.hid, D.out, w1, b1, w2, b2);
    const g = rlx.mlp_grads_webgl(x, target, D.in, D.hid, D.out, w1, b1, w2, b2);
    post("webgl", "available", "ok");
    post("glout", gpuReport("gl", y, g, (performance.now() - t0).toFixed(2)));
  } catch (e) {
    post("webgl", "error: " + e, "err");
    post("glout", String(e));
  }
}

async function runWebgpu(rlx, ready) {
  if (typeof rlx.init_webgpu !== "function") {
    post("webgpu", "not built (add --webgpu)", "warn");
    post("gpu", "—");
    return;
  }
  if (!(await ready)) {
    post("webgpu", "no adapter (browser lacks WebGPU?)", "warn");
    post("gpu", "—");
    return;
  }
  post("webgpu", "available", "ok");
  try {
    const t0 = performance.now();
    const y = await rlx.mlp_forward_gpu(x, D.in, D.hid, D.out, w1, b1, w2, b2);
    const g = await rlx.mlp_grads_gpu(x, target, D.in, D.hid, D.out, w1, b1, w2, b2);
    post("gpu", gpuReport("gpu", y, g, (performance.now() - t0).toFixed(2)));
  } catch (e) {
    post("webgpu", "error: " + e, "err");
    post("gpu", String(e));
  }
}

async function main() {
  const t0 = performance.now();
  const rlx = await loadRlx();
  post("status", `wasm loaded in ${(performance.now() - t0).toFixed(0)} ms${rlx.simd ? " (SIMD)" : ""}`, "ok");
  post("backend", rlx.backend());
  // WebGPU sets up while the CPU and WebGL2 sections run.
  const webgpu = startWebgpu(rlx);
  runCpu(rlx);
  runTransformer(rlx);
  runWebgl(rlx);
  await runWebgpu(rlx, webgpu);
}

main().catch((e) => {
  post("status", "failed: " + e, "err");
  console.error(e);
});
