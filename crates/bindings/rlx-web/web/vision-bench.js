// RLX vision benchmark — live charts + multi-backend training (CPU / WebGL /
// WebGPU). The wasm and the training run in vision-worker.js; this page draws
// the charts and table from what the worker reports, so it stays responsive.


const $ = (id) => document.getElementById(id);
// Series and chart colors are theme custom properties (site.css + the page's
// :root), resolved at draw time so a theme switch recolors the charts.
const COLOR_VARS = {
  cpu: "--cpu",
  webgpu: "--webgpu",
  webgl: "--webgl",
  sps: "--sps",
  grid: "--border",
  text: "--fg-muted",
};
const color = (key) => window.rlxTheme.color(COLOR_VARS[key] ?? COLOR_VARS.cpu);

/** Lightweight multi-series line chart (no external deps). */
class LineChart {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.series = new Map(); // name -> { color: COLOR_VARS key, ys: number[] }
    window.addEventListener("rlx-theme", () => this.draw());
  }

  clear() {
    this.series.clear();
    this.draw();
  }

  setSeries(name, color, ys) {
    this.series.set(name, { color, ys: ys.slice() });
    this.draw();
  }

  append(name, color, y) {
    const s = this.series.get(name) || { color, ys: [] };
    s.color = color;
    s.ys.push(y);
    this.series.set(name, s);
    this.draw();
  }

  draw() {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const pad = { l: 44, r: 12, t: 10, b: 22 };
    ctx.clearRect(0, 0, w, h);

    const all = [];
    for (const s of this.series.values()) all.push(...s.ys);
    if (!all.length) {
      ctx.fillStyle = color("text");
      ctx.font = "12px ui-monospace, monospace";
      ctx.fillText("waiting for steps…", pad.l, h / 2);
      return;
    }

    let ymin = Math.min(...all);
    let ymax = Math.max(...all);
    if (ymin === ymax) {
      ymin -= 1;
      ymax += 1;
    }
    const padY = (ymax - ymin) * 0.08;
    ymin -= padY;
    ymax += padY;
    const xmax = Math.max(1, ...[...this.series.values()].map((s) => s.ys.length - 1));

    const xOf = (i) => pad.l + (i / xmax) * (w - pad.l - pad.r);
    const yOf = (v) => pad.t + (1 - (v - ymin) / (ymax - ymin)) * (h - pad.t - pad.b);

    // grid
    ctx.strokeStyle = color("grid");
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const y = pad.t + ((h - pad.t - pad.b) * g) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
    }

    // axes labels
    ctx.fillStyle = color("text");
    ctx.font = "11px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.fillText(ymax.toFixed(3), pad.l - 6, pad.t + 10);
    ctx.fillText(ymin.toFixed(3), pad.l - 6, h - pad.b);
    ctx.textAlign = "left";
    ctx.fillText("0", pad.l, h - 6);
    ctx.textAlign = "right";
    ctx.fillText(String(xmax), w - pad.r, h - 6);

    for (const [, s] of this.series) {
      if (s.ys.length < 1) continue;
      ctx.strokeStyle = color(s.color);
      ctx.lineWidth = 2;
      ctx.beginPath();
      s.ys.forEach((v, i) => {
        const x = xOf(i);
        const y = yOf(v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      // last point
      const li = s.ys.length - 1;
      ctx.fillStyle = color(s.color);
      ctx.beginPath();
      ctx.arc(xOf(li), yOf(s.ys[li]), 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function setProgress(phase, fraction, meta) {
  $("progress-panel").hidden = false;
  $("phase").textContent = phase;
  $("bar").style.width = `${Math.max(0, Math.min(100, fraction * 100)).toFixed(1)}%`;
  $("progress-meta").textContent = meta || "—";
}

function appendLog(line) {
  const el = $("log");
  if (el.textContent === "—" || el.textContent === "") el.textContent = line;
  else el.textContent += "\n" + line;
  el.scrollTop = el.scrollHeight;
}

function row(backend, fwd, train, bench) {
  const tr = document.createElement("tr");
  tr.innerHTML = `<td>${backend}</td><td>${fwd}</td><td>${train}</td><td>${bench}</td>`;
  $("rows").appendChild(tr);
}

function main() {
  const lossChart = new LineChart($("loss-chart"));
  const spsChart = new LineChart($("sps-chart"));
  const charts = { loss: lossChart, sps: spsChart };
  const status = (text, cls) => {
    $("status").textContent = text;
    $("status").className = cls;
  };

  const worker = new Worker(new URL("./vision-worker.js", import.meta.url), { type: "module" });
  worker.onerror = (e) => status("error: " + (e.message || "worker failed"), "err");
  worker.onmessage = ({ data: m }) => {
    switch (m.t) {
      case "ready": {
        status(`wasm ready in ${m.ms} ms${m.simd ? " (SIMD)" : ""}`, "ok");
        $("pref").textContent = m.pref;
        $("gpu-feat").textContent = m.feats;
        const select = $("model");
        for (const { slug, title } of m.models) {
          const opt = document.createElement("option");
          opt.value = slug;
          opt.textContent = `${slug} — ${title}`;
          select.appendChild(opt);
        }
        $("run").disabled = false;
        break;
      }
      case "feats":
        $("gpu-feat").textContent = m.feats;
        break;
      case "progress":
        setProgress(m.phase, m.fraction, m.meta);
        break;
      case "log":
        appendLog(m.line);
        break;
      case "series":
        charts[m.chart].setSeries(m.name, m.key, m.ys);
        break;
      case "row":
        row(...m.cells);
        break;
      case "done":
        status(m.status, m.ok ? "ok" : "err");
        if (!m.ok) setProgress("Failed", 0, m.status);
        $("run").disabled = false;
        break;
    }
  };

  $("run").disabled = true;
  $("run").addEventListener("click", () => {
    $("run").disabled = true;
    $("rows").innerHTML = "";
    $("log").textContent = "—";
    lossChart.clear();
    spsChart.clear();
    status("running…", "");
    worker.postMessage({
      t: "run",
      slug: $("model").value,
      steps: Number($("steps").value) || 40,
      mode: $("train-backends").value,
    });
  });
}

main();
