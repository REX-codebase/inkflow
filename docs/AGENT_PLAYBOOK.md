# InkFlow Agent Playbook

Deterministic technical reference for AI agents generating InkFlow scenes, modifying the engine, or debugging layout/rendering issues. Every signature, default, and constraint below is verified against `inkflow v0.7.0`.

---

## 1. Exact Public API Signatures

### Colors (`inkflow.palette`)
- **Ink RGB tuples** (`float` in `[0, 1]`): `INK`, `CRIMSON`, `ROYAL`, `GOLD`, `TEAL`, `ORANGE`, `SEPIA`, `PURPLE`
- **`COLOR_MAP`**: keys `"ink"`, `"black"`, `"crimson"`, `"red"`, `"royal"`, `"blue"`, `"gold"`, `"teal"`, `"green"`, `"orange"`, `"sepia"`, `"purple"`
- **Highlighter RGB tuples**: `HL_YELLOW`, `HL_BLUE`, `HL_PINK`, `HL_GREEN`

### Paper Surface (`inkflow.surface`)
```python
create_notebook_paper_surface(
    W: int = 1920,
    H: int = 1080,
    ruled: bool = True,
    seed: int = 42,
    margin_x: int | None = None,      # default: max(24, round(92 * H / 1080))
    rule_spacing: int | None = None,  # default: max(18, round(52 * H / 1080))
    top_margin: int | None = None,    # default: max(24, round(138 * H / 1080))
) -> tuple[cairo.ImageSurface, np.ndarray]  # paper_buf is (H, W, 4) uint8 BGRA
```

### MathJax & Handwriting (`inkflow.mathjax`, `inkflow.glyphs`)
```python
class Anchor(NamedTuple):
    cx: float; cy: float; x0: float; y0: float; x1: float; y1: float
    # Properties: .left, .right, .top, .bottom, .width, .height

class BBox(NamedTuple):
    width: float; top: float; bottom: float
    # Properties: .height ; Method: .y_mid(y: float) -> float

measure_mathjax_bbox(expr: str, size: float = 32) -> BBox
measure_mathjax_width(expr: str, size: float = 32) -> float
measure_line_width(line: str, size: float = 28) -> float

build_mathjax_strokes(
    expr: str,
    x: float,
    y: float,
    size: float = 32,
    color: Color = INK,
    width: float = 2.4,
    slant: float = -0.08,
    seed: int = 10,
    anchors: dict[str, Anchor] | None = None,
) -> tuple[list[dict], float, dict[str, Anchor]]  # (strokes, total_width, anchors)

build_handwriting_strokes(
    text: str,
    x: float,
    y: float,
    size: float = 28,
    slant: float = -0.09,
    line_height: float = 1.42,
    seed: int = 10,
    angle_deg: float = 0.0,
    color: Color = INK,
    width: float = 2.4,
    as_dicts: bool = True,
) -> list[dict]  # or list[list[tuple[float, float]]] when as_dicts=False
```

### Geometry Helpers (`inkflow.geometry`)
```python
curved_arrow_strokes(p0, p1, bend=0.28, head_size=14, color=CRIMSON, width=2.4, seed=1) -> list[dict]
lone_pair_strokes(cx, cy, vertical=False, spacing=9.0, color=CRIMSON, width=3.8) -> list[dict]
hand_box_strokes(x0, y0, x1, y1, color=INK, width=2.3, seed=1) -> list[dict]
hand_underline_strokes(x0, x1, y, double=False, color=CRIMSON, width=2.8, seed=1) -> list[dict]
hand_line_stroke(p0, p1, color=INK, width=2.2, seed=1) -> list[dict]
hand_polygon_ring_strokes(
    cx, cy, radius, sides=5, start_angle_deg=-90, double_edges=None,
    color=INK, width=2.6, seed=1,
) -> tuple[list[dict], list[tuple[float, float]]]  # (strokes, verts)
```

### Traced Watercolor Artwork (`inkflow.surface`)
```python
TracedWatercolorArt(
    img_path: str | Path,
    doc_cx: float,
    doc_cy: float,
    size: int = 470,                   # scales longest side to `size`, preserves aspect ratio
    crop_watermark_corner: bool = False,
)
# Attributes: .w, .h, .x0, .y0 ; Methods: .reset(), .draw(ctx, progress, offset_y=0.0, ...)
```

### Scheduler & Scene Renderer (`inkflow.scene`)
```python
schedule_sequential(
    items: list[tuple[str, Any, float]],  # (kind, payload, relative_weight)
    t_start: float = 0.01,
    t_end: float = 0.96,
    gap: float = 0.004,
) -> list[tuple[str, Any, float, float]]
```

**Valid `kind` values and their exact `payload` shapes:**
- `"strokes"` → `list[dict]` (from `build_mathjax_strokes`, `build_handwriting_strokes`, `curved_arrow_strokes`, etc.)
- `"hl"` → 6-tuple `(x0: float, y_mid: float, width: float, height: float, color: Color, seed: int)`
- `"art"` → `TracedWatercolorArt` instance

```python
IncrementalWhiteboardScene(
    paper_buf: np.ndarray,                 # MUST be (H, W, 4) uint8 BGRA
    scheduled_items: list[ScheduledItem],
    W: int | None = None,
    H: int | None = None,
    viewport_h: int | None = None,         # set < H for scrollable vertical camera
)
scene.reset() -> None
scene.render_frame(norm_t: float, offset_y: float = 0.0) -> tuple[np.ndarray, bool]
scene.render_png(out_path, norm_t: float = 1.0, offset_y: float = 0.0) -> Path
scene.render_gif(out_path, fps=20, duration_s=4.0, hold_end_s=1.2, colors=128, offset_y_fn=None) -> Path
scene.render_mp4(out_path, fps=30, duration_s=5.0, hold_end_s=1.0, crf=18, audio_path=None, offset_y_fn=None) -> Path
```

---

## 2. v0.7.0 Document and Video APIs

### Ingestion and phrase lookup
```python
@dataclass(frozen=True)
class TextSpan:
    text: str; x0: float; y0: float; x1: float; y1: float
    # Properties: .cx, .cy, .width, .height

class TextSpanIndex:
    def offset(self, dx: float = 0.0, dy: float = 0.0) -> "TextSpanIndex": ...
    def find_phrase(self, phrase: str, occurrence: int = 1, min_fuzzy: float = 0.72) -> list[tuple[float, float, float, float]]: ...

ingest_html(html, stage_w=1260, max_height=4200, use_browser=True) -> tuple[np.ndarray, TextSpanIndex]
ingest_url(url, stage_w=1260, max_height=4200, timeout_ms=25000) -> tuple[np.ndarray, TextSpanIndex]
ingest_pdf(pdf_path, stage_w=1260, pages=None, page_gap=20) -> tuple[np.ndarray, TextSpanIndex]
ingest_image(img_path, stage_w=1260, ocr=True) -> tuple[np.ndarray, TextSpanIndex]
```

HTML and live URLs produce a document stage plus word boxes. PDF extraction uses the text layer. Image extraction optionally uses Tesseract OCR. All stages use BGRA arrays and phrase coordinates in stage pixels.

### Webpage and roast canvases
```python
WebpageCanvas.from_html(html, url_label="https://example.com", aspect="16:9", use_browser=True)
WebpageCanvas.from_url(url, aspect="16:9", timeout_ms=25000)
WebpageCanvas.from_pdf(pdf_path, pages=None, aspect="16:9")
WebpageCanvas.from_image(img_path, aspect="16:9", ocr=True)

canvas.highlight(phrase, color=HL_YELLOW, note=None, occurrence=1, zoom=1.0, pause_s=0.0)
canvas.circle(phrase, color=CRIMSON, note=None, occurrence=1, zoom=1.0, pause_s=0.0)
canvas.strike(phrase, replacement=None, color=CRIMSON, note=None, occurrence=1, zoom=1.0, pause_s=0.0)
canvas.rage_scribble(phrase, replacement=None, color=CRIMSON, note=None, occurrence=1, zoom=1.0, pause_s=0.0)
canvas.margin_math(phrase, math_expr, color=ROYAL, boxed=True, occurrence=1)
canvas.doodle(kind, target_phrase=None, level=0.96, label=None, text=None)
canvas.stamp(text, target_phrase=None, color=CRIMSON, shake=False)
canvas.render_mp4(path, fps=30, hold_end_s=0.9, crf=18, speed=1.0, voiceover=None)
```

`RoastCanvas` subclasses `WebpageCanvas` and enables procedural SFX by default. Use `apply_script(beats)` for JSON-compatible actions in the `annotate` and `roast` CLI commands. Valid source types are URLs, HTML files, PDFs, and images.

---

## 3. Strict Supported vs. Unsupported LaTeX Grammar

### Supported Structural Commands
- Scripts: `_`, `^` (single char, `\cmd`, or `{...}`; adjacent `_` and `^` stack vertically)
- Fractions: `\frac{num}{den}`
- Square roots: `\sqrt{body}` (no `[n]` optional root index)
- Vertical chemical bonds: `\upbond{X}`, `\downbond{X}`, `\updouble{X}`, `\downdouble{X}`
- Reaction arrows: `\xrightarrow[below]{above}`, `\xrightleftharpoons[below]{above}`
- Styling & hooks: `\color{name}{body}`, `\boxed{body}`, `\anchor{id}{body}`, `\text{body}`
- Whitespace & line breaks: `\\`, `\,`, `\;`, `\ `, `\!`, `\quad`, `\qquad`, `\left`, `\right` (no-op delimiters)
- Escaped literals: `\_`, `\{`, `\}`, `\%`

### Supported Symbol Commands (`LATEX_SYMBOLS`)
`\alpha`, `\beta`, `\delta`, `\Delta`, `\theta`, `\lambda`, `\mu`, `\pi`, `\sigma`, `\phi`, `\omega`, `\Omega`, `\sum`, `\Sigma`, `\prod`, `\Pi`, `\partial`, `\nabla`, `\pm`, `\neq`, `\ne`, `\infty`, `\int`, `\approx`, `\equiv`, `\times`, `\cdot`, `\circ`, `\deg`, `\ominus`, `\oplus`, `\checkmark`, `\xmark`, `\to`, `\rightarrow`, `\leftrightarrow`, `\longleftrightarrow`, `\rightleftharpoons`, `\ge`, `\geq`, `\le`, `\leq`, `\implies`, `\Rightarrow`, `\uparrow`, `\downarrow`, `\bullet`

### Unsupported Commands (DO NOT EMIT)
| Unsupported LaTeX | Why it fails | Safe InkFlow Workaround |
| :--- | :--- | :--- |
| `\begin{align}`, `\matrix`, `\cases` | Spells out literal letters `beginalign` | Use `\\` line breaks or separate `build_mathjax_strokes()` calls at explicit `(x, y)` |
| `\vec{v}`, `\hat{x}`, `\bar{x}`, `\dot{x}` | Spells out `vec`, `hat`, etc. | Use bold/color `\color{royal}{v}` or `hand_line_stroke()` above an `\anchor` |
| `\mathbb{R}`, `\mathcal{L}`, `\mathrm{d}` | Spells out `mathbb`, etc. | Use plain `R`, `L`, `d` or `\text{...}` |
| `\sin`, `\cos`, `\ln`, `\lim` | Actually works because unknown commands emit their letters! | Safe as `\text{sin}` or plain `sin(x)` (prefer plain text so intent is explicit) |
| `\sqrt[3]{x}` | `[3]` is not parsed as root index | Write `x^{1/3}` or place a small `3` manually |
| `\gamma`, `\epsilon`, `\rho`, `\tau`, `\psi` | Not in `GLYPHS` yet | Spell out (`gamma`, `tau`) or add glyph to `src/inkflow/glyphs.py` first |

---

## 4. Deterministic Layout Formulas

Never eyeball coordinates. Use these exact formulas:

1. **Safe left margin (past the red notebook rule)**:
   ```python
   margin_x = max(24, int(round(92 * H / 1080.0)))
   content_x = margin_x + max(20, int(round(28 * H / 1080.0)))
   ```
2. **Horizontal & vertical centering of any MathJax expression**:
   ```python
   bb = measure_mathjax_bbox(expr, size)
   x = (W - bb.width) * 0.5
   y = (H - bb.height) * 0.5 - bb.top
   ```
3. **Exact highlighter bar behind any MathJax expression**:
   ```python
   hl_item = ("hl", (x - 8, bb.y_mid(y), bb.width + 16, bb.height + 12, HL_YELLOW, 5), 0.7)
   ```
4. **Ensuring an expression fits inside canvas width `W`**:
   ```python
   max_w = W - content_x - 30
   w = measure_mathjax_width(expr, size)
   if w > max_w:
       size = size * (max_w / w)
   ```
5. **Curved arrow bend direction**:
   - Left-to-right (`x0 < x1`): `bend < 0` arches **above**; `bend > 0` arches **below**.
   - Right-to-left (`x0 > x1`): `bend > 0` arches **above**; `bend < 0` arches **below**.
   - Typical clean magnitude: `0.35` to `0.50`.
6. **Relative weights for `schedule_sequential`**:
   - Heuristic: `weight ≈ max(0.4, len(strokes) / 25.0)` for text/equations, `0.6–0.9` for highlighters, `0.5–0.9` for curved arrows, `3.0–5.0` for `TracedWatercolorArt`.

---

## 5. Copy-Paste Blueprints

### Blueprint A: Auto-Fitted Single-Beat GIF
```python
from inkflow import (
    INK, ROYAL, CRIMSON, HL_YELLOW,
    create_notebook_paper_surface, build_mathjax_strokes,
    measure_mathjax_bbox, hand_underline_strokes,
    schedule_sequential, IncrementalWhiteboardScene,
)

W, H = 800, 450
_, paper = create_notebook_paper_surface(W, H, ruled=True)

title_expr = r"\color{royal}{Maxwell's\ Wave\ Equation}"
t_bb = measure_mathjax_bbox(title_expr, size=28)
title, tw, _ = build_mathjax_strokes(title_expr, x=116, y=48, size=28, color=ROYAL)
ul = hand_underline_strokes(116, 116 + tw, 48 + t_bb.bottom + 8, double=True, color=CRIMSON)

eq_expr = r"\boxed{\frac{\partial^2 E}{\partial t^2} = c^2 \nabla^2 E}"
bb = measure_mathjax_bbox(eq_expr, size=34)
ex = max(116.0, (W - bb.width) * 0.5)
ey = 210.0 - bb.top
eq, _, _ = build_mathjax_strokes(eq_expr, x=ex, y=ey, size=34, color=INK)

scene = IncrementalWhiteboardScene(paper, schedule_sequential([
    ("strokes", title, 1.5),
    ("strokes", ul, 0.5),
    ("hl", (ex - 10, bb.y_mid(ey), bb.width + 20, bb.height + 14, HL_YELLOW, 5), 0.7),
    ("strokes", eq, 3.0),
]))
scene.render_gif("maxwell.gif", fps=18, duration_s=4.0, hold_end_s=1.8)
```

### Blueprint B: Scrollable 1080p Narrated MP4
```python
_, paper = create_notebook_paper_surface(1920, 2160, ruled=True)
scene = IncrementalWhiteboardScene(paper, scheduled_items, viewport_h=1080)

def pan(t: float) -> float:
    u = max(0.0, min(1.0, (t - 0.30) / 0.60))
    return (u * u * (3 - 2 * u)) * (2160 - 1080)

scene.render_mp4("lesson.mp4", fps=30, duration_s=15.0, hold_end_s=2.0, audio_path="vo.wav", offset_y_fn=pan)
```

---

## 6. Self-Verification Loop for Agents

Before returning a generated script or media artifact to the user, run this 4-step check:

1. **Syntax & unit check**: Run the script and confirm exit code `0`.
2. **Overflow check**: Assert `x + measure_mathjax_width(expr, size) < W - 20` and `y + bb.top > 10` and `y + bb.bottom < H - 10` for every equation.
3. **Visual frame check**: Render `scene.render_png("/tmp/mid.png", 0.5)` and `scene.render_png("/tmp/end.png", 1.0)` and visually inspect both images to catch overlapping labels, clipped arrows, or crowded margins.
4. **Asset size check**: For GitHub README GIFs, target `<= 800 KB` (use `W=800, H=450`, `fps=16`, `colors=96`).
