<div align="center">

<img src="assets/hero-banner.svg" alt="InkFlow — Stroke-by-stroke hand-drawn MathJax, chemistry &amp; whiteboard engine" width="100%"/>

<br/><br/>

<p align="center">
  <img src="https://img.shields.io/badge/v0.1.0-f5f1e6?style=for-the-badge&labelColor=f5f1e6&color=f5f1e6" alt="v0.1.0" height="26"/>
  <img src="https://img.shields.io/badge/Python-3.10+-2b2f36?style=for-the-badge&logo=python&logoColor=f5f1e6" alt="Python 3.10+" height="26"/>
  <img src="https://img.shields.io/badge/License-MIT-a9343a?style=for-the-badge" alt="MIT License" height="26"/>
  <img src="https://img.shields.io/badge/Zero_Ghost_Ink-d6a644?style=for-the-badge&labelColor=d6a644" alt="Zero Ghost Ink" height="26"/>
  <img src="https://img.shields.io/badge/Cairo-Incremental_Baking-2ea043?style=for-the-badge" alt="Incremental Cairo" height="26"/>
</p>

</div>

<br/>

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="assets/card-mathjax.svg" alt="MathJax &amp; Chem" width="100%"/>
    </td>
    <td width="50%" align="center">
      <img src="assets/card-timeline.svg" alt="Single-Pen Timeline" width="100%"/>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/card-baking.svg" alt="Incremental Baking" width="100%"/>
    </td>
    <td width="50%" align="center">
      <img src="assets/card-paper.svg" alt="Rag Paper &amp; Wash" width="100%"/>
    </td>
  </tr>
</table>

<br/>

## Code → Living Paper

<table>
  <tr>
    <td width="50%" valign="middle">

```python
from inkflow import (
    INK, CRIMSON, ROYAL, HL_YELLOW,
    create_notebook_paper_surface,
    build_mathjax_strokes,
    curved_arrow_strokes,
    schedule_sequential,
    IncrementalWhiteboardScene,
)

_, paper = create_notebook_paper_surface(960, 540, ruled=True)

eq, w, anchors = build_mathjax_strokes(
    r"\anchor{base}{OH^-} + \anchor{ah}{H}-CH_2-C\updouble{O}-H"
    r" \xrightleftharpoons{H_2O} \boxed{CH_2^--CHO}",
    x=120, y=260, size=30, color=INK,
)
arrow = curved_arrow_strokes(
    (anchors["base"][0], anchors["base"][3] - 10),
    (anchors["ah"][0], anchors["ah"][3] - 10),
    bend=-0.45, color=CRIMSON,
)

items = schedule_sequential([
    ("hl", (114, 279, w + 14, 42, HL_YELLOW, 5), 0.9),
    ("strokes", eq, 4.2),
    ("strokes", arrow, 1.0),
])

scene = IncrementalWhiteboardScene(paper, items, W=960, H=540)
frame_bgra, is_drawing = scene.render_frame(0.65)
```

  </td>
    <td width="50%" align="center" valign="middle">
      <img src="assets/demo-aldol.svg" alt="Live InkFlow Aldol Condensation render" width="100%"/>
      <br/>
      <sub><i>Rendered directly by <code>InkFlow</code> (<code>IncrementalWhiteboardScene</code>)</i></sub>
    </td>
  </tr>
</table>

<br/>

## Quickstart

```bash
git clone https://github.com/REX-codebase/inkflow.git
cd inkflow
pip install -e ".[dev]"
```

Run the included organic chemistry preview script or the test suite:

```bash
python examples/aldol_mechanism.py
pytest
```

## Why InkFlow?

| Capability | Details |
| :--- | :--- |
| **Handwritten MathJax & Chem** | Native single-stroke rendering for subscripts (`CH_3`), superscripts (`OH^-`, `\delta^+`), fractions (`\frac{a}{b}`), Greek letters, equilibrium arrows (`\xrightleftharpoons`), vertical bonds (`\updouble{O}`), boxed formulas, and named `\anchor{id}{...}` hooks for curved electron-pushing arrows. |
| **Strict Single-Pen Continuity** | `schedule_sequential` guarantees `t1[i] <= t0[i+1]` across every item—zero ghost ink appearing in mid-air. |
| **Incremental Cairo Baking** | `IncrementalWhiteboardScene` bakes completed strokes once onto a persistent Cairo surface and only rasterizes the active stroke per frame, keeping 10-minute 1080p renders fast. |
| **Tactile Rag-Paper & Nib Tools** | Procedural warm rag-paper grain (`#F4F1E8`) with notebook ruling, variable-pressure calligraphic brush strokes, multiply-blended chisel highlighters, and `TracedWatercolorArt` contour separation. |

<br/>

## Roadmap

<div align="center">
  <img src="assets/roadmap.svg" alt="InkFlow Roadmap: v0.1 Engine -> v0.2 Markdown DSL -> v0.3 Stroke Fonts -> v0.4 Rust Core" width="100%"/>
</div>

<br/>

<div align="center">
  <sub>Built by <a href="https://github.com/REX-codebase">Agrim Sharma (REX-codebase)</a> · MIT License</sub>
</div>
