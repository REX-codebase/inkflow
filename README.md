<div align="center">

<img src="assets/hero-live.gif" alt="InkFlow — live animated whiteboard banner rendered directly by IncrementalWhiteboardScene" width="100%"/>

<br/>

<sub>Every animation in this README is rendered frame-by-frame by InkFlow's own Python/Cairo engine — zero hand-authored SVG tricks. Regenerate the hero above with <code>python examples/hero_showcase.py</code>.</sub>

</div>

<br/>

**InkFlow** is a stroke-by-stroke hand-drawn whiteboard, MathJax, and organic chemistry animation engine built in Python on top of Cairo and NumPy.

Standard LaTeX-to-SVG tools give you glyph *outlines*—great for static slides, awful for handwriting animation. InkFlow ships a single-stroke vector font (mixed-case, digits, Greek, calculus, and chemistry symbols), a lightweight recursive-descent MathJax/chemistry layout parser, a strictly sequential single-pen scheduler, and an incremental Cairo baker that renders 1080p frames at **500+ fps** in pure Python.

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
    create_notebook_paper_surface, build_mathjax_strokes,
    curved_arrow_strokes, lone_pair_strokes,
    hand_underline_strokes, schedule_sequential,
    IncrementalWhiteboardScene,
)

_, paper = create_notebook_paper_surface(800, 450, ruled=True)

eq, eq_w, anchors = build_mathjax_strokes(
    r"\anchor{base}{OH^-} + \anchor{ah}{H}-CH_2-C\updouble{O}-H"
    r" \xrightleftharpoons{H_2O} \boxed{CH_2^--CHO}",
    x=118, y=206, size=26, color=INK,
)
lp = lone_pair_strokes(
    anchors["base"][0] - 8, anchors["base"][3] - 6, color=CRIMSON
)
arrow = curved_arrow_strokes(
    (anchors["base"][0], anchors["base"][3] - 10),
    (anchors["ah"][0], anchors["ah"][3] - 10),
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
    create_notebook_paper_surface, build_mathjax_strokes,
    curved_arrow_strokes, hand_polygon_ring_strokes,
    schedule_sequential, IncrementalWhiteboardScene,
)

_, paper = create_notebook_paper_surface(800, 450, ruled=True)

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

## How It Works Under the Hood

```text
MathJax / Text / Geometry
        │
        ▼
  inkflow.mathjax & glyphs   ──► Catmull-Rom splines + deterministic hand wobble
        │                        + exact shared-metric width measurement
        ▼
  schedule_sequential()      ──► Guarantees t1[i] <= t0[i+1] <= t_end (zero ghost ink)
        │
        ▼
  IncrementalWhiteboardScene ──► Completed items baked once onto persistent Cairo surface;
        │                        per-frame memcpy + active stroke + shaded nib overlay
        ▼
  BGRA NumPy frames  │  .render_gif()  │  .render_mp4() (direct ffmpeg pipe)
```

### Measured 1080p Performance

Run `python examples/benchmark.py` yourself to reproduce:

| Stage | Resolution | Measured Time |
| :--- | :--- | :--- |
| Procedural rag-paper + notebook ruling | 1920 × 1080 | **360 ms** (one-time) |
| 300 frames of incremental Cairo baking | 1920 × 1080 | **0.55 s** (**1.84 ms/frame · ~542 fps**) |

Seeking backwards (`render_frame(1.0)` → `render_frame(0.0)`) automatically resets the baked buffer cleanly, and `render_mp4()` streams raw BGRA frames directly into `ffmpeg` over `stdin` with zero temporary PNG files on disk.

---

## Supported MathJax & Chemistry Syntax

| Construct | Example | Notes |
| :--- | :--- | :--- |
| Subscripts & superscripts | `CH_3`, `OH^-`, `CH_2^-`, `\delta^+` | Stacked sub+super supported on the same atom |
| Fractions | `\frac{h}{4\pi}` | Auto-centered numerator, wobbled bar, denominator |
| Vertical chemical bonds | `C\updouble{O}`, `C\downbond{H}` | Attaches cleanly above/below previous atom with zero x-advance |
| Reaction & equilibrium arrows | `\xrightarrow[\Delta]{dil.\,NaOH}`, `\xrightleftharpoons{H_2O}` | Auto-stretches to fit labels above and below |
| Inline colors & boxes | `\color{royal}{...}`, `\boxed{CH_2^--CHO}` | `ink`, `crimson`, `royal`, `teal`, `gold`, `orange`, `sepia`, `purple` |
| Named anchors | `\anchor{base}{OH^-}` | Returns `(cx, cy, x0, y0, x1, y1)` for curved arrows & lone pairs |
| Roots & multi-line | `\sqrt{a^2 + b^2}`, `a = 1 \\ b = 2` | Auto-sized radical overbar, smart `\boxed{\frac{a}{b}}` vertical bounds |
| Symbols & Greek | `\alpha`, `\beta`, `\delta`, `\Delta`, `\theta`, `\lambda`, `\mu`, `\pi`, `\sigma`, `\phi`, `\omega`, `\Omega`, `\sum`, `\prod`, `\partial`, `\nabla`, `\pm`, `\neq`, `\int`, `\infty`, `\_`, `\{`, `\}` | Single-stroke native glyphs |

---

## Architecture

```text
src/inkflow/
├── palette.py     # Ink & multiply-blended highlighter color constants
├── geometry.py    # Catmull-Rom splines, wobble, arrows, rings, boxes, lone pairs
├── glyphs.py      # Single-stroke vector font + build_handwriting_strokes()
├── mathjax.py     # Recursive-descent MathJax/chemistry parser & exact measurer
├── surface.py     # Rag paper, chisel highlighter, calligraphic brush, nibs, TracedWatercolorArt
├── scene.py       # schedule_sequential() + IncrementalWhiteboardScene (frame/GIF/MP4/audio/pan)
├── cli.py         # `inkflow render` & `inkflow benchmark` CLI
└── sketch_core.py # Backwards-compatible re-export shim
```

---

## Quickstart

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

Or run the included Python demos and test suite:

```bash
python examples/hero_showcase.py
python examples/aldol_mechanism.py
python examples/calculus_and_rings.py
python examples/benchmark.py
python -m unittest discover -s tests -v
```

---

## Documentation

| Audience | Document | What's Inside |
| :--- | :--- | :--- |
| **Humans** | [`docs/HUMAN_GUIDE.md`](docs/HUMAN_GUIDE.md) | Single-stroke mental model, step-by-step tutorials, anchors, scrollable narrated MP4s, and Cairo baking internals |
| **AI Agent Skill** | [`SKILL.md`](SKILL.md) | Installable director-grade skill: 4-phase storyboard workflow, audio-first sync, zero-collision layout, and mandatory visual QA |
| **AI Agents** | [`AGENTS.md`](AGENTS.md) | Root operational contract, verification commands, and non-negotiable invariants |
| **AI Agents** | [`docs/AGENT_PLAYBOOK.md`](docs/AGENT_PLAYBOOK.md) | Exact API signatures, supported vs. unsupported LaTeX table, deterministic layout formulas, and copy-paste blueprints |
| **LLMs / Indexers** | [`llms.txt`](llms.txt) | Machine-readable repository index |

---

## What's Next

- **Expanded MathJax parser**: matrices, alignment environments (`&`), and arbitrary-index roots (`\sqrt[n]{x}`).
- **Declarative scene script (YAML/Markdown DSL)**: author multi-beat explainer videos synced to voiceover timestamps without boilerplate Python.
- **Custom single-stroke fonts**: load Hershey / SVG single-line fonts alongside the built-in editorial nib font.

---

<div align="center">
  <sub>Built by <a href="https://github.com/REX-codebase">Agrim Sharma (REX-codebase)</a> · MIT License</sub>
</div>
