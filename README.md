# InkFlow

**Stroke-by-stroke hand-drawn whiteboard & sketchbook animation engine for MathJax, organic chemistry, and technical explainers.**

InkFlow renders warm, tactile fountain-pen-on-rag-paper 1080p animations where every equation, chemical structure, curved electron-pushing arrow, highlight, and margin note is drawn sequentially by an animated nib—backed by an incremental Cairo baking pipeline built for fast long-form renders.

## Why InkFlow?

Tools like Manim excel at 3D linear algebra and geometric vector morphs, but struggle when you want the clarity and warmth of a real notebook teaching session:

- **Handwritten MathJax & Chemistry Parser**: Native stroke-by-stroke rendering for subscripts (`CH_3`), superscripts (`OH^-`, `\delta^+`), fractions (`\frac{a}{b}`), Greek letters, equilibrium arrows (`\xrightleftharpoons[below]{above}`), vertical single/double chemical bonds (`\upbond{H}`, `\updouble{O}`), inline color spans, boxed rules, and named anchors (`\anchor{id}{...}`) for curved electron-pushing arrows.
- **Strict Single-Pen Sequential Scheduling**: `schedule_sequential` guarantees `t1[i] <= t0[i+1]` across every item in a scene—zero ghost ink appearing in mid-air.
- **Incremental Canvas Baking**: `IncrementalWhiteboardScene` bakes completed strokes once onto a persistent Cairo surface and only rasterizes the single active stroke per frame, keeping 10-minute 1080p 30fps renders fast.
- **Tactile Paper & Tool Rendering**: Procedural warm rag-paper grain (`#F4F1E8`) with optional notebook ruling, variable-pressure calligraphic ink strokes, multiply-blended rough-edged chisel highlighters, and traced watercolor art separation (`TracedWatercolorArt`).

## Quickstart

```bash
pip install -e .
```

### Minimal Scene Example

```python
from inkflow import (
    INK, CRIMSON, ROYAL, HL_YELLOW,
    create_notebook_paper_surface,
    build_mathjax_strokes,
    measure_mathjax_width,
    schedule_sequential,
    IncrementalWhiteboardScene,
)

_, paper_buf = create_notebook_paper_surface(1920, 1080, ruled=True)

eq_strokes, eq_w, anchors = build_mathjax_strokes(
    r"CH_3-C\updouble{O}-H \xrightarrow[\Delta]{dil.\,NaOH} CH_3-CH=CH-CHO",
    x=180, y=360, size=38, color=INK,
)

items = schedule_sequential([
    ("hl", (175, 382, eq_w + 16, 48, HL_YELLOW, 7), 1.0),
    ("strokes", eq_strokes, 4.0),
])

scene = IncrementalWhiteboardScene(paper_buf, items)
frame_bgra, is_drawing = scene.render_frame(0.5)
```

See `examples/aldol_mechanism.py` for a full runnable scene preview script.

## Running Tests

```bash
pytest
```

## Roadmap

- [ ] **v0.2 — Declarative Script DSL**: Write Markdown + LaTeX beat scripts instead of Python scene code.
- [ ] **v0.3 — Universal Stroke Fonts & Auto-Layout**: Hershey/single-line vector font pipeline (including Devanagari/Unicode) and collision-free layout/camera panning.
- [ ] **v0.4 — Native Rust Core**: Port the incremental rasterizer to Rust (`tiny-skia` / `wgpu`) for a zero-dependency, near-instant CLI binary.

## License

MIT
