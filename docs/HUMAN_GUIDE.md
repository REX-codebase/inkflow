# InkFlow Human Guide

A deep, practical guide for developers, educators, and technical animators building hand-drawn whiteboard explainers, chemistry mechanisms, and math videos with **InkFlow**.

---

## 1. The Mental Model

Most programmatic math animation tools (like LaTeX → SVG pipelines) convert text into **closed outline paths**. If you animate an outline path with `stroke-dashoffset`, the pen awkwardly traces the hollow border of each letter like a laser cutter instead of writing it.

InkFlow takes a different approach:

1. **Single-stroke vector font (`inkflow.glyphs`)**: Every uppercase letter, lowercase letter, digit, Greek symbol, and math/chemistry operator is defined as an ordered list of natural pen trajectories—downstrokes, loops, crossbars, dots.
2. **Organic smoothing (`inkflow.geometry`)**: Control points are interpolated through a Catmull-Rom spline (`catmull_rom_chain`) and perturbed with deterministic hash noise (`add_hand_wobble`) tapered at stroke endpoints so lines connect cleanly without mechanical stiffness.
3. **Recursive-descent MathJax layout (`inkflow.mathjax`)**: Expressions like `\anchor{base}{OH^-} + \anchor{ah}{H}-CH_2-C\updouble{O}-H` are parsed into an AST and laid out with shared layout metrics (`_LAYOUT`), so `measure_mathjax_bbox()` and `build_mathjax_strokes()` agree to floating-point precision.
4. **Strict single-pen timeline (`schedule_sequential`)**: Every drawable item (strokes, highlighter sweep, traced artwork) gets a strictly non-overlapping time window `[t0, t1]` where `t1[i] <= t0[i + 1] <= t_end`. Only one tool touches the page at any instant—zero ghost ink appearing in mid-air.
5. **Incremental Cairo baking (`IncrementalWhiteboardScene`)**: Completed items are rasterized **once** onto a persistent BGRA Cairo surface (`baked_buf`). Each frame is a fast `np.copyto` of `baked_buf` plus only the single active stroke (composited through a tight-clipped `push_group()` to prevent translucent round-cap joint dots) and the shaded fountain pen or chisel highlighter nib.

---

## 2. Coordinate System & Memory Layout

- **Origin**: Top-left `(0, 0)`, with `+x` right and `+y` down.
- **Font `y` coordinate**: The `y` passed to `build_mathjax_strokes(expr, x, y, size)` is the **cap-top** of a normal character (`0.0` to `1.0 * size` is the nominal character height). Superscripts, fractions, `\sqrt`, and `\updouble` extend *above* `y` (`bbox.top < 0`), while subscripts, descenders, fractions, and `\downbond` extend *below* `y + size` (`bbox.bottom > size`).
- **Color tuples**: Ink and highlighter colors are normalized RGB floats in `[0.0, 1.0]`, e.g. `INK = (0.11, 0.11, 0.13)`.
- **Pixel buffers**: `create_notebook_paper_surface(W, H)` returns `(cairo_surface, paper_buf)` where `paper_buf` is a contiguous `np.uint8` array of shape `(H, W, 4)` in **BGRA** channel order (Cairo's native little-endian `FORMAT_ARGB32`).
  - When writing with OpenCV (`cv2.imwrite`), slice `frame[:, :, :3]` (BGR).
  - When converting to Pillow (`Image.fromarray`), swap channels `frame[:, :, [2, 1, 0]]` (RGB).

---

## 3. Step-by-Step Walkthrough

### 3.1 Your First Animated Equation

```python
from inkflow import (
    INK, HL_YELLOW,
    create_notebook_paper_surface,
    build_mathjax_strokes,
    measure_mathjax_bbox,
    schedule_sequential,
    IncrementalWhiteboardScene,
)

W, H = 800, 450
_, paper = create_notebook_paper_surface(W, H, ruled=True)

expr = r"\boxed{\frac{\partial \phi}{\partial t} = \nabla^2 \phi}"
bb = measure_mathjax_bbox(expr, size=34)

# Center both horizontally and vertically using exact BBox extents
x = (W - bb.width) * 0.5
y = (H - bb.height) * 0.5 - bb.top

strokes, _, _ = build_mathjax_strokes(expr, x=x, y=y, size=34, color=INK, width=2.5)

items = schedule_sequential([
    ("hl", (x - 10, bb.y_mid(y), bb.width + 20, bb.height + 14, HL_YELLOW, 5), 0.8),
    ("strokes", strokes, 3.2),
])

scene = IncrementalWhiteboardScene(paper, items)
scene.render_gif("wave_eq.gif", fps=18, duration_s=3.5, hold_end_s=1.5)
```

Notice how `measure_mathjax_bbox()` eliminates every magic number:
- `bb.y_mid(y)` places the highlighter strip dead-center vertically—even for tall fractions or `\updouble{O}`.
- `bb.height + 14` sizes the highlighter height cleanly with padding.

### 3.2 Organic Chemistry Mechanisms with Named Anchors

Wrap any sub-expression in `\anchor{name}{...}`. `build_mathjax_strokes()` returns a dictionary of `Anchor` NamedTuples (`cx, cy, x0, y0, x1, y1`) with readable properties `.left`, `.right`, `.top`, `.bottom`, `.width`, `.height`.

```python
eq, eq_w, anchors = build_mathjax_strokes(
    r"\anchor{nuc}{OH^-} + \anchor{h}{H}-CH_2-C\updouble{O}-H"
    r" \xrightleftharpoons{H_2O} \boxed{CH_2^--CHO}",
    x=118, y=210, size=26, color=INK,
)

# Attach lone pair & curved electron-pushing arrow directly to anchor bounds
lp = lone_pair_strokes(anchors["nuc"].cx - 8, anchors["nuc"].top - 6, color=CRIMSON)
push = curved_arrow_strokes(
    (anchors["nuc"].cx, anchors["nuc"].top - 10),
    (anchors["h"].cx, anchors["h"].top - 10),
    bend=-0.45,  # negative arches upward when going left-to-right
    color=CRIMSON,
)
```

**Tip on `bend` sign**: For a left-to-right arrow (`p0.x < p1.x`), negative `bend` (e.g. `-0.40`) arches **upward** above the atoms; positive `bend` arches **downward**. For a right-to-left arrow, the sign flips.

### 3.3 Hand-Sketched Rings & Kekulé Resonance Arrows

`hand_polygon_ring_strokes(cx, cy, radius, sides=6, double_edges=[0, 2, 4])` returns `(strokes, verts)`. You can compute exterior midpoints from `verts` to curve resonance arrows around the outside of a benzene ring:

```python
ring, verts = hand_polygon_ring_strokes(
    cx=600, cy=230, radius=72, sides=6, start_angle_deg=-90, double_edges=[0, 2, 4]
)
```

### 3.4 Scrollable Tall Canvas & Narrated MP4 Export

For multi-step derivations or long-form explainers, allocate a tall notebook page (e.g. `1920 × 2400`), set `viewport_h=1080`, and pass an `offset_y_fn(norm_t)` camera curve to `render_mp4()` along with an optional voiceover `audio_path`:

```python
_, tall_paper = create_notebook_paper_surface(1920, 2400, ruled=True)
scene = IncrementalWhiteboardScene(tall_paper, scheduled, viewport_h=1080)

def camera_pan(t):
    # Smoothly pan down from y=0 to y=1320 between t=0.25 and t=0.90
    u = max(0.0, min(1.0, (t - 0.25) / 0.65))
    smooth = u * u * (3 - 2 * u)  # smoothstep
    return smooth * (2400 - 1080)

scene.render_mp4(
    "derivation.mp4",
    fps=30,
    duration_s=18.0,
    hold_end_s=2.0,
    audio_path="narration.wav",
    offset_y_fn=camera_pan,
)
```

`render_mp4()` pipes raw BGRA bytes directly into `ffmpeg` over `stdin` (no intermediate PNG files on disk) and muxes the audio track in a single pass.

### 3.5 Tracing External Illustrations (`TracedWatercolorArt`)

`TracedWatercolorArt` takes any ink-and-watercolor (or black-on-white sketch) image, extracts dark ink contours via OpenCV, chains them with a nearest-neighbor pen path so the fountain pen traces the linework first (`progress ∈ [0.0, 0.82)`), and then washes in the color diagonally (`progress ∈ [0.82, 1.0]`).

```python
art = TracedWatercolorArt("flask_sketch.png", doc_cx=1450, doc_cy=540, size=420)
items = schedule_sequential([
    ("art", art, 4.0),
    ("strokes", caption_strokes, 1.5),
])
```

Aspect ratio is preserved automatically (longest side scales to `size`).

### 3.6 Annotating webpages, PDFs, and screenshots in v0.7.0

InkFlow 0.7.0 can turn an external document into a phrase-addressable animation. The ingestion layer returns a BGRA document stage and a `TextSpanIndex`. The index keeps word boxes and resolves exact phrases, wrapped phrases, substrings, and close matches.

```python
from inkflow import WebpageCanvas, ingest_pdf

stage, spans = ingest_pdf("paper.pdf", stage_w=1260, pages=[0, 1])
canvas = WebpageCanvas(stage, spans, url_label="paper.pdf", aspect="16:9")
canvas.highlight("energy conservation", note="Check the boundary condition", zoom=1.12)
canvas.margin_math("energy conservation", r"E = mc^2", boxed=True)
canvas.render_mp4("annotated.mp4", fps=30, voiceover="lesson.wav")
```

Use `ingest_html()` for an HTML string, `ingest_url()` for a live page, and `ingest_image()` for a screenshot. Browser rendering is preferred for HTML and URLs. HTML has a PIL fallback when Playwright is unavailable. PDF ingestion uses the PDF text layer; image ingestion can use Tesseract OCR when installed.

`WebpageCanvas` supports `aspect="16:9"` for a browser/document stage beside a ruled note margin and `aspect="9:16"` for a vertical browser stage above a torn-paper note pad. `RoastCanvas` is the comedy preset. It enables procedural SFX by default and adds `rage_scribble()`, `doodle()`, `stamp()`, shake, and roast-oriented beat composition.

The CLI accepts JSON beat scripts. A study script can use actions such as `highlight`, `circle`, `underline`, `strike`, `math`, `sticky_note`, `doodle`, and `stamp`. The commands are:

```bash
inkflow annotate paper.pdf --script study.json -o annotated.mp4
inkflow roast https://example.com --script roast.json --aspect 9:16 -o roast.mp4
```

The v0.7.0 showcase in [`examples/roast_microsoft_demo.py`](../examples/roast_microsoft_demo.py) demonstrates ingestion, phrase targeting, vertical layout, doodles, stamps, SFX, zoom, shake, and voiceover-ready MP4 output.

---

## 4. MathJax & Chemistry Syntax Reference

| Feature | Syntax | Notes |
| :--- | :--- | :--- |
| Subscripts & superscripts | `H_2O`, `OH^-`, `CH_2^-`, `x_i^2` | Adjacent `_` and `^` stack vertically on the same x-position |
| Fractions | `\frac{num}{den}` | Auto-centered numerator, wobbled bar, denominator |
| Square roots | `\sqrt{a^2 + b^2}` | Single-stroke radical + overbar sized to body `BBox` |
| Vertical chemical bonds | `\upbond{H}`, `\downbond{OH}`, `\updouble{O}`, `\downdouble{O}` | Attaches to previous atom; adjacent wide bonds auto-nudge to avoid overlap |
| Reaction arrows | `\xrightarrow[below]{above}`, `\xrightleftharpoons[below]{above}` | Stretches to fit labels above and below |
| Inline colors | `\color{royal}{...}` | `ink`, `black`, `crimson`, `red`, `royal`, `blue`, `gold`, `teal`, `green`, `orange`, `sepia`, `purple` |
| Smart boxes | `\boxed{...}` | Uses full vertical `BBox`—wraps fractions and vertical bonds cleanly |
| Named anchors | `\anchor{id}{...}` | Captures `Anchor(cx, cy, x0, y0, x1, y1)` |
| Line breaks & spacing | `\\`, `\,`, `\;`, `\ `, `\!`, `\quad`, `\qquad` | `\\` advances `y` by `1.65 * size` |
| Escaped literals | `\_`, `\{`, `\}`, `\%` | Renders literal `_`, `{`, `}`, `%` |
| Greek & math symbols | `\alpha`, `\beta`, `\delta`, `\Delta`, `\theta`, `\lambda`, `\mu`, `\pi`, `\sigma`, `\phi`, `\omega`, `\Omega`, `\sum`, `\Sigma`, `\prod`, `\Pi`, `\partial`, `\nabla`, `\pm`, `\neq`, `\int`, `\infty`, `\approx`, `\equiv`, `\times`, `\cdot`, `\deg`, `\ominus`, `\oplus`, `\checkmark`, `\xmark`, `\to`, `\rightarrow`, `\leftrightarrow`, `\rightleftharpoons`, `\ge`, `\le`, `\implies`, `\uparrow`, `\downarrow`, `\bullet` | Single-stroke native glyphs |

---

## 5. Architecture & Performance Internals

### Why Incremental Baking Hits 500+ FPS at 1080p
- **Paper generation** (`create_notebook_paper_surface`) runs **once** (~320 ms at 1080p).
- **Baking** happens **once per completed item** onto `self.baked_buf`.
- **Per-frame cost** is a single `np.copyto(frame_buf, baked_buf)` (~0.6 ms at 1080p) plus rasterizing *only* the one active item and its nib.
- **Overlap-free brush compositing**: `draw_brush_strokes_progressive` computes the tight bounding box of the strokes being drawn, clips the Cairo context to that tiny rectangle, and calls `ctx.push_group()` once—drawing every variable-width segment at opaque `1.0` alpha and compositing the group once at `0.95` alpha. This prevents darker dots at Catmull-Rom segment joints without allocating a full-screen offscreen surface per stroke.
- **Backwards seeking**: Calling `render_frame(t)` with `t < _last_t` automatically calls `self.reset()` and re-bakes up to `t`. Linear forward playback never triggers a reset.

### CLI Quick Reference

```bash
# Render an animated GIF
inkflow render '\boxed{\frac{\partial \phi}{\partial t} = \nabla^2 \phi}' -o wave.gif --highlight

# Render a static PNG or narrated MP4
inkflow render '\sqrt{a^2 + b^2} = c \pm \theta' -o pythagoras.png --color royal
inkflow render 'E = mc^2' -o einstein.mp4 --fps 30 --duration 4.0 --audio voice.wav

# Measure local 1080p throughput
inkflow benchmark
```
