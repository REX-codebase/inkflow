<div align="center">

<img src="assets/hero-live.gif" alt="InkFlow — live animated whiteboard banner rendered directly by IncrementalWhiteboardScene" width="100%"/>

<br/>

<sub>Every animation in this README is rendered frame-by-frame by InkFlow's own engine — zero hand-authored SVG tricks. Regenerate the hero above with <code>python examples/hero_showcase.py</code>.</sub>

</div>

<br/>

**InkFlow** is a stroke-by-stroke hand-drawn whiteboard, MathJax, and organic chemistry animation engine with a **built-in standalone C11 Tile+SDF native renderer** (`5,000+ fps @ 1080p`) and automatic PyCairo fallback.

Standard LaTeX-to-SVG tools give you glyph *outlines*—great for static slides, awful for handwriting animation. InkFlow ships a single-stroke vector font (mixed-case, digits, Greek, calculus, and chemistry symbols), a lightweight recursive-descent MathJax/chemistry layout parser, a strictly sequential single-pen scheduler, and a self-compiling zero-dependency C11 software rasterizer (`inkflow_core.c`) that builds automatically on first import when a C compiler is present—rendering 1080p frames at **5,000+ fps** (~9× faster than PyCairo) with sub-pixel parity.

## v0.7.0: documents become explainable videos

InkFlow 0.7.0 adds a source-to-video layer for webpages, HTML, PDFs, and screenshots. The ingestion helpers render a document and retain word-level `TextSpan` boxes, so `TextSpanIndex` can find exact, wrapped, substring, or fuzzy phrase matches without hand-measured coordinates.

`WebpageCanvas` turns those spans into 16:9 split-screen STEM explainers or 9:16 vertical videos. It supports highlights, circles, underlines, strikes, replacement text, margin MathJax, sticky notes, doodles, camera zooms, and optional voiceover. `RoastCanvas` provides the comedy preset with stamps, rage scribbles, procedural SFX, and frame-locked roast beats.

```python
from inkflow import RoastCanvas

roast = RoastCanvas.from_url("https://example.com", aspect="9:16", sfx="auto")
roast.rage_scribble("neuralese", replacement="just matrix floats", zoom=1.25)
roast.stamp("COOKED", shake=True)
roast.render_mp4("roast.mp4", fps=30, voiceover="voiceover.wav")
```

The same workflows are available from the CLI with `inkflow annotate SOURCE --script study.json` and `inkflow roast SOURCE --script roast.json`. See [`CHANGELOG.md`](CHANGELOG.md) and the [v0.7.0 release](https://github.com/REX-codebase/inkflow/releases/tag/v0.7.0) for the complete feature list.

---

## Live Python Demos

Every GIF below was produced directly by `IncrementalWhiteboardScene.render_gif()` from the script next to it.

### 1. Organic Chemistry Mechanisms & Named Anchors

Use `\anchor{id}{...}` inside an equation to capture exact pixel bounding boxes, then attach `lone_pair_strokes` and `curved_arrow_strokes` directly to those atoms—no manual pixel guessing.

<table>
  <tr>
    <td width="52%" valign="top">

```python
from inkflow import (
    INK, CRIMSON, ROYAL, TEAL, HL_YELLOW, HL_GREEN,
    create_notebook_paper_native, build_mathjax_strokes,
    curved_arrow_strokes, lone_pair_strokes,
    hand_underline_strokes, schedule_sequential,
    IncrementalWhiteboardScene,
)

paper = create_notebook_paper_native(800, 450, ruled=True)

eq, eq_w, anchors = build_mathjax_strokes(
    r"\anchor{base}{OH^-} + \anchor{ah}{H}-CH_2-C\updouble{O}-H"
    r" \xrightleftharpoons{H_2O} \boxed{CH_2^--CHO}",
    x=118, y=206, size=26, color=INK,
)
lp = lone_pair_strokes(
    anchors["base"].cx - 8, anchors["base"].top - 6, color=CRIMSON
)
arrow = curved_arrow_strokes(
    (anchors["base"].cx, anchors["base"].top - 10),
    (anchors["ah"].cx, anchors["ah"].top - 10),
    bend=-0.45, color=CRIMSON,
)

scene = IncrementalWhiteboardScene(paper, schedule_sequential([
    ("hl", (112, 221, eq_w + 14, 38, HL_YELLOW, 5), 0.8),
    ("strokes", eq, 3.6),
    ("strokes", lp, 0.35),
    ("strokes", arrow, 0.85),
]))
scene.render_gif("assets/demo-aldol.gif", fps=16, duration_s=4.8)
```

<sub>Full script: [`examples/aldol_mechanism.py`](examples/aldol_mechanism.py)</sub>

  </td>
    <td width="48%" align="center" valign="middle">
      <img src="assets/demo-aldol.gif" alt="Aldol Condensation mechanism rendered by InkFlow" width="100%"/>
    </td>
  </tr>
</table>

### 2. Physics, Integrals & Hand-Sketched Aromatic Rings

Combine fractions (`\frac`), integrals (`\int_{0}^{\infty}`), Greek symbols, and `hand_polygon_ring_strokes` with exterior Kekulé resonance arrows on the same single-pen timeline.

<table>
  <tr>
    <td width="52%" valign="top">

```python
from inkflow import (
    INK, CRIMSON, PURPLE, TEAL, HL_BLUE, HL_PINK,
    create_notebook_paper_native, build_mathjax_strokes,
    curved_arrow_strokes, hand_polygon_ring_strokes,
    schedule_sequential, IncrementalWhiteboardScene,
)

paper = create_notebook_paper_native(800, 450, ruled=True)

eq1, w1, _ = build_mathjax_strokes(
    r"\Delta E \cdot \Delta t \ge \frac{h}{4\pi}",
    x=122, y=154, size=28, color=INK,
)
eq2, w2, _ = build_mathjax_strokes(
    r"\int_{0}^{\infty} e^{-x}\,dx = \boxed{1}",
    x=122, y=288, size=28, color=INK,
)
ring, verts = hand_polygon_ring_strokes(
    cx=610, cy=232, radius=72, sides=6,
    double_edges=[0, 2, 4], color=INK,
)

scene = IncrementalWhiteboardScene(paper, schedule_sequential([
    ("hl", (116, 170, w1 + 14, 42, HL_BLUE, 3), 0.6),
    ("strokes", eq1, 2.0),
    ("hl", (116, 304, w2 + 14, 42, HL_PINK, 6), 0.6),
    ("strokes", eq2, 2.0),
    ("strokes", ring, 1.5),
]))
scene.render_gif("assets/demo-calculus-rings.gif", fps=16, duration_s=4.6)
```

<sub>Full script: [`examples/calculus_and_rings.py`](examples/calculus_and_rings.py)</sub>

  </td>
    <td width="48%" align="center" valign="middle">
      <img src="assets/demo-calculus-rings.gif" alt="Physics, calculus, and benzene ring demo rendered by InkFlow" width="100%"/>
    </td>
  </tr>
</table>

---

## Native C11 Tile+SDF Renderer

```text
MathJax / Text / Geometry
        │
        ▼
  inkflow.mathjax & glyphs   ──► Catmull-Rom splines + deterministic hand wobble
        │                        + PackedStrokeBatch (flat SoA float32/uint32 buffers)
        ▼
  schedule_sequential()      ──► Guarantees t1[i] <= t0[i+1] <= t_end (zero ghost ink)
        │
        ▼
  inkflow_core.c (C11)       ──► 64x64 dirty-tile restorer (<100 KB/frame vs 8.3 MB/frame)
        │                        + Analytic tapered-capsule SDF w/ max-coverage union (zero joint beads)
        │                        + Multiply-blended chisel highlighter + row-span pre-baked nib blitter
        ▼
  BGRA NumPy frames  │  .render_png()  │  .render_gif()  │  .render_mp4() (direct ffmpeg pipe)
```

`IncrementalWhiteboardScene(..., backend="auto")` automatically compiles `src/inkflow/_native/inkflow_core.c` on first import (`gcc`, `clang`, `cc`, or MSVC `cl`) and falls back cleanly to PyCairo (`backend="cairo"`) if no compiler is installed.

### Benchmarks, Proofs & Verification

Run `python examples/verify_native_proof.py` or `python examples/benchmark.py` to reproduce every number below:

| Stage (1920 × 1080) | PyCairo Backend | Native C11 (`inkflow_core`) | Speedup |
| :--- | :--- | :--- | :--- |
| Rag-paper + scaled notebook ruling | `328–353 ms` | **`17.9–18.9 ms`** | **17–19× faster** |
| 300-frame animation (`examples/benchmark.py`) | `575–589 fps` (`1.70–1.74 ms/f`) | **`5,278–5,496 fps` (`0.18–0.19 ms/f`)** | **9.2–9.3× faster** |

- **Sub-pixel parity vs. PyCairo**: `mean_abs_diff = 0.072 / 255` at mid-frame (`t=0.55`, active fountain pen nib) and `0.086 / 255` at end-frame (`t=1.0`), `p99 = 1.0`.
- **Memory safety (C11)**: Compiles cleanly with `-std=c11 -O3 -Wall -Wextra -Werror -Wpedantic` and passes AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`) with zero leaks, UB, or out-of-bounds accesses.
- **Bit-exact backwards seek**: Seeking `render_frame(0.95)` → `render_frame(0.55)` produces a bit-for-bit identical frame to a fresh `render_frame(0.55)`.
- **Fresh-clone auto-build**: Verified from a clean `git clone` with zero precompiled binaries — first import compiles `libinkflow_core.so` (`28 KB`) automatically and passes `17/17` unit tests.

<div align="center">
  <img src="docs/native-parity-proof.png" alt="Native C11 Tile+SDF 1080p mid-frame proof with fountain pen nib, highlighter, chemistry, and physics" width="92%"/>
  <br/>
  <sub>Rendered directly by <code>NativeWhiteboardScene</code> via <code>python examples/verify_native_proof.py</code> (mid-frame <code>t=0.55</code>, <code>mean_abs_diff = 0.072/255</code> vs. PyCairo).</sub>
</div>

---

## Supported MathJax & Chemistry Syntax

| Construct | Example | Notes |
| :--- | :--- | :--- |
| Subscripts & superscripts | `CH_3`, `OH^-`, `CH_2^-`, `\delta^+` | Stacked sub+super supported on the same atom |
| Fractions | `\frac{h}{4\pi}` | Auto-centered numerator, wobbled bar, denominator |
| Vertical chemical bonds | `C\updouble{O}`, `C\downbond{H}` | Attaches cleanly above/below previous atom with zero x-advance |
| Reaction & equilibrium arrows | `\xrightarrow[\Delta]{dil.\,NaOH}`, `\xrightleftharpoons{H_2O}` | Auto-stretches to fit labels above and below |
| Inline colors & boxes | `\color{royal}{...}`, `\boxed{CH_2^--CHO}` | `ink`, `crimson`, `royal`, `teal`, `gold`, `orange`, `sepia`, `purple` |
| Named anchors | `\anchor{base}{OH^-}` | Returns `Anchor(cx, cy, left, top, right, bottom)` for curved arrows & lone pairs |
| Roots & multi-line | `\sqrt{a^2 + b^2}`, `a = 1 \\ b = 2` | Auto-sized radical overbar, smart `\boxed{\frac{a}{b}}` vertical bounds |
| Symbols & Greek | `\alpha`, `\beta`, `\delta`, `\Delta`, `\theta`, `\lambda`, `\mu`, `\pi`, `\sigma`, `\phi`, `\omega`, `\Omega`, `\sum`, `\prod`, `\partial`, `\nabla`, `\pm`, `\neq`, `\int`, `\infty`, `\_`, `\{`, `\}` | Single-stroke native glyphs |

---

## Architecture

```text
src/inkflow/
├── _native/
│   └── inkflow_core.c # Zero-dep C11 SDF capsule, 64x64 dirty-tile restorer, highlighter, nib blitter & paper shader
├── native_backend.py  # Auto-compiler, PackedStrokeBatch (SoA), nib sprite cache, NativeWhiteboardScene
├── palette.py         # Ink & multiply-blended highlighter color constants
├── geometry.py        # Catmull-Rom splines, wobble, arrows, rings, boxes, lone pairs
├── glyphs.py          # Single-stroke vector font + build_handwriting_strokes()
├── mathjax.py         # Recursive-descent MathJax/chemistry parser & exact measurer
├── surface.py         # PyCairo rag paper, chisel highlighter, calligraphic brush, nibs, TracedWatercolorArt
├── scene.py           # schedule_sequential() + IncrementalWhiteboardScene (auto native/cairo, frame/GIF/MP4/audio/pan)
├── cli.py             # `inkflow render`, `benchmark`, `annotate` & `roast` CLI
├── ingest.py          # HTML, URL, PDF & image ingestion + TextSpanIndex
├── webpage.py         # WebpageCanvas and RoastCanvas timeline engine
├── doodles.py         # Reaction doodles, stamps, sticky notes & verdicts
├── roast_audio.py     # Procedural SFX and frame-locked RoastAudioTrack
└── sketch_core.py     # Backwards-compatible re-export shim
```

---

## Quickstart, Demos & Tests

```bash
pip install Inkflowpy
```

Or install from source:

```bash
git clone https://github.com/REX-codebase/inkflow.git
cd inkflow
pip install -e ".[dev]"
```

Render any equation straight from the terminal:

```bash
inkflow render '\boxed{\frac{\partial \phi}{\partial t} = \nabla^2 \phi}' -o wave.gif --highlight
inkflow benchmark
```

Run the full verification suite, benchmarks, proofs, and live Python demos:

```bash
# Unit tests (17/17 covering v0.7 ingestion, canvases, doodles, SFX, MathJax, native parity & backwards seek)
python -m pytest -q

# Reproducible Cairo vs. Native C11 benchmark + pixel-parity + backwards-seek proof
python examples/verify_native_proof.py
python examples/benchmark.py

# Regenerate all README animated demos
python examples/hero_showcase.py
python examples/aldol_mechanism.py
python examples/calculus_and_rings.py
```

---

## Documentation

| Audience | Document | What's Inside |
| :--- | :--- | :--- |
| **Humans** | [`docs/HUMAN_GUIDE.md`](docs/HUMAN_GUIDE.md) | Single-stroke mental model, step-by-step tutorials, anchors, scrollable narrated MP4s, and baking internals |
| **Renderer Internals** | [`docs/FAST_RENDERER_SPEC.md`](docs/FAST_RENDERER_SPEC.md) | Architecture spec for the C11 Tile+SDF rasterizer, 64×64 dirty-bitmask layout, and nib sprite cache |
| **AI Agent Skill** | [`SKILL.md`](SKILL.md) | Installable director-grade skill: 4-phase storyboard workflow, audio-first sync, zero-collision layout, and mandatory visual QA |
| **AI Agents** | [`AGENTS.md`](AGENTS.md) | Root operational contract, verification commands, and non-negotiable invariants |
| **AI Agents** | [`docs/AGENT_PLAYBOOK.md`](docs/AGENT_PLAYBOOK.md) | Exact API signatures, supported vs. unsupported LaTeX table, deterministic layout formulas, and copy-paste blueprints |
| **Release history** | [`CHANGELOG.md`](CHANGELOG.md) | Version history and v0.7.0 feature notes |
| **LLMs / Indexers** | [`llms.txt`](llms.txt) | Machine-readable repository index |

---

<div align="center">
  <sub>Built by <a href="https://github.com/REX-codebase">Agrim Sharma (REX-codebase)</a> · MIT License</sub>
</div>
