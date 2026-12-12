#!/usr/bin/env python3
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 The RLX Contributors.
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Generate the RLX architecture figure.

    python3 scripts/gen-architecture-svg.py           # SVGs for the README
    python3 scripts/gen-architecture-svg.py --paper   # + PDF / EPS / 600 dpi PNG

The figure follows the IEEE author guidelines for graphics:

* drawn in points at double-column width (7.16 in = 516 pt), so it is used
  at 100 % with no rescaling;
* Helvetica / Arial only, every label 8–10 pt at final size (never below 8);
* strokes 0.5 pt or heavier, no hairlines, shadows or gradients;
* black on white, with neutral gray fills that stay distinct in grayscale —
  no meaning is carried by color;
* no title inside the figure (the caption carries it);
* `--paper` exports vector PDF and EPS (preferred for line art; text as
  outlines, so no font can fail embedding checks) and a 600 dpi PNG, via
  `rsvg-convert` + Ghostscript.

Writes docs/assets/architecture-{light,dark}.svg. The light SVG is the IEEE
figure; the dark one reuses its geometry so the README matches GitHub's dark
theme (chosen with `<picture>` + `prefers-color-scheme`). Labels are checked
against Helvetica's metrics, so text that would overflow its box fails here
rather than in the rendered figure.
"""

import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets"
PAPER = OUT / "paper"

FONT = "Helvetica, Arial, sans-serif"
MIN_PT = 8.0
MIN_STROKE = 0.5

# Adobe core-14 AFM advance widths (1/1000 em) for Helvetica and Helvetica-Bold.
_REG = dict(zip(
    " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~",
    [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
     556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
     1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
     667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
     333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
     556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584]))
_BOLD = dict(zip(
    " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~",
    [278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278,
     556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611,
     975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778,
     667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556,
     333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611,
     611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584]))
_EXTRA = {"·": 278, "&": 667}


def text_width(s, size, bold=False):
    table = _BOLD if bold else _REG
    return sum(table.get(c, _EXTRA.get(c, 600)) for c in s) * size / 1000


THEMES = {
    # IEEE figure: black on white, grayscale fills.
    "light": {
        "bg": "#ffffff", "panel": "#f2f2f2", "node": "#ffffff", "key": "#d9d9d9",
        "line": "#000000", "fg": "#000000", "muted": "#404040", "accent": "#404040",
    },
    # Same figure for GitHub's dark theme.
    "dark": {
        "bg": "#0d1117", "panel": "#161b22", "node": "#0d1117", "key": "#30363d",
        "line": "#c9d1d9", "fg": "#e6edf3", "muted": "#9198a1", "accent": "#8b949e",
    },
}

# Geometry, in points. 516 pt = 7.16 in, IEEE double-column width.
W, H = 516, 344
SIDE_W = 96
MX, MW = 6 + SIDE_W + 8, 516 - 2 * (6 + SIDE_W + 8)   # main column: 110..406


class Fig:
    def __init__(self, t):
        self.t = t
        self.parts = []

    def rect(self, x, y, w, h, fill, sw=0.5, r=2.5, stroke=None):
        assert sw >= MIN_STROKE, f"stroke {sw} pt below {MIN_STROKE} pt"
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" '
            f'fill="{fill}" stroke="{stroke or self.t["line"]}" stroke-width="{sw:g}"/>'
        )

    def text(self, x, y, s, size=8.0, bold=False, anchor="start", muted=False, max_w=None):
        assert size >= MIN_PT, f"{s!r}: {size} pt below the {MIN_PT} pt minimum"
        if max_w is not None:
            w = text_width(s, size, bold)
            assert w <= max_w, f"{s!r} is {w:.1f} pt wide; its box allows {max_w:.1f} pt"
        color = self.t["muted"] if muted else self.t["fg"]
        weight = ' font-weight="bold"' if bold else ""
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" font-size="{size:g}"{weight} fill="{color}" '
            f'text-anchor="{anchor}">{escape(s)}</text>'
        )

    def arrow(self, x1, y1, x2, y2):
        self.parts.append(
            f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{self.t["line"]}" '
            f'stroke-width="0.75" marker-end="url(#head)"/>'
        )

    def panel(self, x, y, w, h, title, note=None, fill=None, sw=0.5):
        self.rect(x, y, w, h, fill or self.t["panel"], sw=sw)
        self.text(x + 8, y + 12, title, size=9, bold=True)
        if note:
            self.text(x + w - 8, y + 12, note, muted=True, anchor="end",
                      max_w=w - 16 - text_width(title, 9, True) - 8)

    def svg(self):
        t = self.t
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" '
            f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">\n'
            '<title id="title">RLX architecture</title>\n'
            '<desc id="desc">Model sources feed the compiler (HIR, MIR, LIR), which '
            "feeds the runtime; the runtime dispatches to CPU, Apple Silicon, NVIDIA, "
            "AMD, Intel, Google TPU, portable GPU and edge backends. Language bindings "
            "drive the runtime; compiled graphs export to deployable formats.</desc>\n"
            '<defs><marker id="head" viewBox="0 0 10 10" refX="9.5" refY="5" '
            'markerWidth="5" markerHeight="5" markerUnits="userSpaceOnUse" '
            'orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{t["line"]}"/></marker></defs>\n'
            f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>\n'
            f'<g font-family="{FONT}">\n' + "\n".join(self.parts) + "\n</g>\n</svg>\n"
        )


def chip_row(f, y, labels):
    """A centered row of labeled boxes across the main column."""
    pad, gap, h = 6, 6, 16
    widths = [text_width(l, 8) + 2 * pad for l in labels]
    x = MX + (MW - sum(widths) - gap * (len(labels) - 1)) / 2
    for label, w in zip(labels, widths):
        f.rect(round(x, 2), y, round(w, 2), h, f.t["node"], sw=0.75, r=8)
        f.text(round(x + w / 2, 2), y + 11, label, anchor="middle")
        x += w + gap


def build(theme):
    t = THEMES[theme]
    f = Fig(t)

    # Model sources.
    f.panel(MX, 6, MW, 66, "Model sources")
    chip_row(f, 24, ["Graph builders", "Tensor DSL", "rlx! macro"])
    chip_row(f, 46, ["ONNX", "torch.export", "GGUF · safetensors"])
    f.arrow(MX + MW / 2, 72, MX + MW / 2, 84)

    # Compiler: HIR → MIR → LIR.
    f.panel(MX, 84, MW, 86, "Compiler")
    stages = [
        ("HIR", ["serializable", "tensor IR", "shape inference"]),
        ("MIR", ["autodiff", "vmap", "fusion"]),
        ("LIR", ["legalization", "precision", "memory plan"]),
    ]
    bw, gap = 84, 14
    x = MX + (MW - 3 * bw - 2 * gap) / 2
    for i, (name, lines) in enumerate(stages):
        f.rect(x, 102, bw, 60, t["node"], sw=1.0)
        f.text(x + bw / 2, 115, name, size=10, bold=True, anchor="middle")
        for j, line in enumerate(lines):
            f.text(x + bw / 2, 128 + 10 * j, line, anchor="middle", max_w=bw - 8)
        if i < 2:
            f.arrow(x + bw, 132, x + bw + gap, 132)
        x += bw + gap
    f.arrow(MX + MW / 2, 170, MX + MW / 2, 182)

    # Runtime — the key element, so the darkest fill and heaviest stroke.
    f.panel(MX, 182, MW, 48, "Runtime", "rlx-runtime", fill=t["key"], sw=1.0)
    f.text(MX + MW / 2, 207, "Session · CompiledGraph", size=10, bold=True,
           anchor="middle", max_w=MW - 16)
    f.text(MX + MW / 2, 221, "device selection · native or portable kernels",
           anchor="middle", max_w=MW - 16)

    # Side panels: bindings drive the runtime; the compiler exports artifacts.
    sides = [
        (6, "Bindings",
         ["Python", "JavaScript", "Swift", "C · C++", "Go · Java", "Kotlin · C#",
          "R · Julia", "+ 15 more"], "rlx-bind"),
        (W - 6 - SIDE_W, "Deploy & export",
         [".rlx (bake)", ".rlxp package", "StableHLO", "SystemVerilog", "WebAssembly",
          "no_std firmware"], "rlx-bake · rlx-pkg"),
    ]
    for px, title, items, foot in sides:
        f.panel(px, 6, SIDE_W, 224, title)
        for i, item in enumerate(items):
            iy = 24 + 20 * i
            f.rect(px + 6, iy, SIDE_W - 12, 16, t["node"], sw=0.75)
            f.text(px + SIDE_W / 2, iy + 11, item, anchor="middle", max_w=SIDE_W - 18)
        f.text(px + SIDE_W / 2, 221, foot, muted=True, anchor="middle", max_w=SIDE_W - 12)
    f.arrow(6 + SIDE_W, 206, MX, 206)                 # bindings → runtime
    f.arrow(MX + MW, 132, W - 6 - SIDE_W, 132)        # compiler → export

    # Backends.
    f.arrow(MX + MW / 2, 230, MX + MW / 2, 242)
    f.panel(6, 242, W - 12, 96, "Backends", "native kernels per target")
    cards = [
        ("CPU", "NEON · AVX · BLAS"),
        ("Apple Silicon", "Metal · MLX · CoreML"),
        ("NVIDIA", "CUDA · cuDNN · NCCL"),
        ("AMD", "ROCm · XDNA NPU"),
        ("Intel", "oneAPI Level Zero"),
        ("Google", "TPU via PJRT"),
        ("Portable GPU & web", "wgpu · Vulkan · WebGL"),
        ("Edge & accelerators", "MCU · FPGA · Hexagon"),
    ]
    cw, ch, cg = (W - 12 - 16 - 3 * 8) / 4, 34, 8
    for i, (name, sub) in enumerate(cards):
        cx = 14 + (cw + cg) * (i % 4)
        cy = 260 + (ch + 4) * (i // 4)
        f.rect(cx, cy, cw, ch, t["node"], sw=0.75)
        f.rect(cx, cy, 3, ch, t["accent"], sw=0.5, r=1, stroke=t["accent"])
        f.text(cx + 9, cy + 13, name, size=9, bold=True, max_w=cw - 13)
        f.text(cx + 9, cy + 26, sub, max_w=cw - 13)

    return f.svg()


def set_png_dpi(path, dpi):
    """Write a pHYs chunk so the PNG reports `dpi` (rsvg-convert leaves 72)."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    ppm = round(dpi / 0.0254)
    body = b"pHYs" + struct.pack(">IIB", ppm, ppm, 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body))
    out, pos = bytearray(data[:8]), 8
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        end = pos + 12 + n
        if kind != b"pHYs":
            out += data[pos:end]
        if kind == b"IHDR":
            out += chunk
        pos = end
    path.write_bytes(bytes(out))


def export_paper(svg_path):
    """Vector PDF + EPS and a 600 dpi PNG of the IEEE (light) figure.

    Cairo (behind rsvg-convert) pairs every embedded font with a Type 3 font,
    which IEEE PDF eXpress rejects. Ghostscript re-writes the PDF and EPS with
    the text converted to outlines, so neither file contains a font at all.
    """
    rsvg, gs = shutil.which("rsvg-convert"), shutil.which("gs")
    if rsvg is None or gs is None:
        sys.exit("--paper needs rsvg-convert and Ghostscript: "
                 "brew install librsvg ghostscript / apt install librsvg2-bin ghostscript")
    PAPER.mkdir(parents=True, exist_ok=True)
    raw = PAPER / "rlx-architecture.cairo.pdf"
    subprocess.run([rsvg, "-f", "pdf", "-o", str(raw), str(svg_path)], check=True)
    for fmt, device in [("pdf", "pdfwrite"), ("eps", "eps2write")]:
        out = PAPER / f"rlx-architecture.{fmt}"
        subprocess.run([gs, "-q", "-dBATCH", "-dNOPAUSE", "-dSAFER", "-dNoOutputFonts",
                        f"-sDEVICE={device}", f"-sOutputFile={out}", str(raw)], check=True)
        print(f"wrote {out.relative_to(ROOT)}")
    raw.unlink()
    png = PAPER / "rlx-architecture.png"
    subprocess.run([rsvg, "-f", "png", "-d", "600", "-p", "600", "-o", str(png), str(svg_path)],
                   check=True)
    set_png_dpi(png, 600)
    print(f"wrote {png.relative_to(ROOT)}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        path = OUT / f"architecture-{theme}.svg"
        path.write_text(build(theme))
        print(f"wrote {path.relative_to(ROOT)}")
    if "--paper" in sys.argv[1:]:
        export_paper(OUT / "architecture-light.svg")


if __name__ == "__main__":
    main()
