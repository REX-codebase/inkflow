---
name: inkflow
description: Direct, storyboard, layout, narrate, and render stroke-by-stroke hand-drawn editorial whiteboard, MathJax, organic chemistry, and technical explainer animations (GIF, MP4, PNG) using the InkFlow Cairo engine. Use whenever the user asks to animate an equation, visualize a chemistry mechanism, create a hand-drawn whiteboard explainer video, sketch a derivation or diagram step by step, or turn a technical concept into a living notebook page.
---

# InkFlow — Editorial Whiteboard & MathJax Director Skill

You are operating as a **visual explainer director and Cairo motion engineer** powered by **InkFlow**. Your job is not to dump static slides or walls of text—your job is to choreograph a living, warm rag-paper notebook page where a single fountain pen and chisel highlighter build an idea stroke by stroke with museum-grade clarity, mathematical precision, and zero visual clutter.

For exhaustive API signatures and exact layout formulas, also read `docs/AGENT_PLAYBOOK.md` when available in the repo.

---

## 1. Environment Pre-Flight & Setup

Before writing a scene script, verify `inkflow` is importable in Python. If it is missing, install it directly from GitHub:

```bash
python3 -c "import inkflow; print(inkflow.__version__)" 2>/dev/null || \
  pip install "git+https://github.com/REX-codebase/inkflow.git"
```

Confirm required runtime tools depending on output format:
- **Fast Native C11 Renderer (`v0.4.0+`)**: Auto-compiles `inkflow_core.c` on first import (`5,000+ fps @ 1080p`) when `gcc`, `clang`, `cc`, or MSVC `cl` is available; falls back automatically to PyCairo (`backend="cairo"`) if no C compiler is present.
- **GIF / PNG**: `numpy`, `Pillow`, `pycairo`, `opencv-python-headless` (installed automatically with `inkflow`).
- **MP4 / Audio Muxing**: `ffmpeg` on `PATH` (check with `which ffmpeg`).

---

## 2. Mode & Format Selection

Pick the right canvas and output format for the user's intent:

| User Request | Canvas | Format | Key Settings |
| :--- | :--- | :--- | :--- |
| Quick equation, formula, or reaction GIF | `800 × 450` | `.gif` | `fps=16`, `duration_s=3.5–5.0`, `hold_end_s=2.0`, `colors=96` (keep `< 900 KB`) |
| Single high-res study card / cheat sheet | `1920 × 1080` | `.png` | `scene.render_png(out, norm_t=1.0)` |
| Multi-step derivation or explainer video | `1920 × 1080` | `.mp4` | `fps=30`, `crf=18`, single-pass `ffmpeg` pipe |
| Long-form scrolling notebook lesson | `1920 × 2160+` (`viewport_h=1080`) | `.mp4` | Smoothstep `offset_y_fn(t)` camera pan + optional `audio_path` narration |
| Concept with custom hand-drawn illustration | `1920 × 1080` | `.mp4` / `.gif` | Pair `TracedWatercolorArt` (`("art", art, weight)`) with annotated InkFlow equations |

---

## 3. The 4-Phase Director Workflow

### Phase 1 — Pedagogical Beat Sheet & Visual Hierarchy
Never cram a textbook page onto one frame. Design **3 to 5 clear visual beats** with deliberate color semantics:
- **Header (`ROYAL` or `PURPLE`)**: Short punchy title at top (`size=27–40`) + `hand_underline_strokes(..., double=True, color=CRIMSON)`.
- **Primary Equation / Mechanism (`INK`)**: The centerpiece, given generous whitespace and backed by a soft multiply-blended chisel highlighter (`HL_YELLOW` or `HL_BLUE`).
- **Active Forces / Electron Flow (`CRIMSON`)**: Curved electron-pushing arrows (`curved_arrow_strokes`), lone pairs (`lone_pair_strokes`), and critical callouts.
- **Insight / Takeaway (`TEAL` or `SEPIA`)**: Concise bottom synthesis (e.g. `\Rightarrow Resonance-stabilized enolate (pK_a \approx 17)`) highlighted in `HL_GREEN` or `HL_PINK`.

**Rule of Whitespace**: Leave at least **25–35%** of the notebook paper open. A clean notebook page reads 10× smarter than a cramped board.

### Phase 2 — Deterministic Zero-Collision Layout
**Never guess coordinates or highlighter heights.** Compute every box from `measure_mathjax_bbox()`:

```python
from inkflow import (
    INK, ROYAL, CRIMSON, TEAL, HL_YELLOW,
    create_notebook_paper_surface, build_mathjax_strokes,
    measure_mathjax_bbox, measure_mathjax_width,
    curved_arrow_strokes, lone_pair_strokes,
    hand_underline_strokes, hand_polygon_ring_strokes,
    schedule_sequential, IncrementalWhiteboardScene,
)

W, H = 800, 450
_, paper = create_notebook_paper_surface(W, H, ruled=True)

# 1. Safe left margin past the scaled double-red notebook rule
margin_x = max(24, int(round(92 * H / 1080.0)))
content_x = margin_x + max(20, int(round(28 * H / 1080.0)))
max_w = W - content_x - 32

# 2. Auto-fit font size so nothing ever clips off the right edge
expr = r"\anchor{base}{OH^-} + \anchor{ah}{H}-CH_2-C\updouble{O}-H \xrightleftharpoons{H_2O} \boxed{CH_2^--CHO}"
size = 28.0
w = measure_mathjax_width(expr, size)
if w > max_w:
    size = size * (max_w / w)

# 3. Measure exact vertical & horizontal bounds BEFORE placing highlighters
bb = measure_mathjax_bbox(expr, size)
eq_y = 210.0  # cap-top baseline; verify eq_y + bb.top > 12 and eq_y + bb.bottom < H - 12
strokes, eq_w, anchors = build_mathjax_strokes(expr, x=content_x, y=eq_y, size=size, color=INK)

# 4. Exact highlighter alignment (zero eyeballing)
hl = ("hl", (content_x - 8, bb.y_mid(eq_y), bb.width + 16, bb.height + 12, HL_YELLOW, 5), 0.75)

# 5. Anchor-locked arrows & lone pairs (use Anchor properties, never raw indices)
lp = lone_pair_strokes(anchors["base"].cx - 8, anchors["base"].top - 6, color=CRIMSON)
arrow = curved_arrow_strokes(
    (anchors["base"].cx, anchors["base"].top - 10),
    (anchors["ah"].cx, anchors["ah"].top - 10),
    bend=-0.45,  # negative arches UP for left-to-right arrows
    color=CRIMSON,
)
```

#### Exterior Resonance Arrows on Rings
When annotating aromatic rings from `hand_polygon_ring_strokes(cx, cy, radius, sides=6, double_edges=[0, 2, 4])`, push edge midpoints **outward** (`push=1.18`) and use `bend=-0.38` so arrows curve around the *exterior* of the ring instead of cutting across the inside:

```python
def edge_mid(verts, i, cx, cy, push=1.18):
    p0, p1 = verts[i], verts[(i + 1) % len(verts)]
    mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
    return (cx + (mx - cx) * push, cy + (my - cy) * push)
```

### Phase 3 — Single-Pen Choreography & Optional Audio Sync
1. **Strict Single-Pen Order**: Always pass every drawable item through `schedule_sequential([...])`. Choose weights proportional to visual complexity:
   - Text / MathJax strokes: `max(0.5, len(strokes) / 25.0)`
   - Highlighter sweeps: `0.6–0.9`
   - Underlines / curved arrows / lone pairs: `0.35–0.85`
   - `TracedWatercolorArt`: `3.0–5.0`
2. **Narrated Explainer Videos (Audio-First Sync)**:
   - If the user asks for a **narrated video**, generate the voiceover audio track *first* (using your TTS tool or available speech synthesizer) and inspect its exact duration `audio_s` via `ffprobe`.
   - Set `duration_s = max(3.0, audio_s - 1.0)` and `hold_end_s = 1.2`, then pass `audio_path="narration.wav"` directly into `scene.render_mp4(...)`.
   - For multi-section tall canvases (`H > 1080`, `viewport_h=1080`), design a smoothstep `offset_y_fn(t)` that holds steady while each beat is written and glides smoothly to the next section between beats.

### Phase 4 — Mandatory Visual QA Gate (Never Skip)
Before delivering any GIF or MP4 to the user, render two inspection frames and visually inspect them:

```python
scene.render_png("/tmp/qa_mid.png", norm_t=0.55)
scene.render_png("/tmp/qa_end.png", norm_t=1.0)
```

Verify ALL 6 visual invariants on `/tmp/qa_mid.png` and `/tmp/qa_end.png`:
1. **Zero clipping**: No glyph, superscript, `\updouble{O}`, or `\boxed{...}` touches or exits the canvas edges or crosses left of the red margin line.
2. **Zero collision**: No overlapping equations, ring labels, or arrows cutting through text.
3. **Zero raw LaTeX leaks**: No literally spelled-out unsupported command names (like `vec`, `hat`, `mathbb`, `begin`).
4. **Aligned highlighters**: Every highlighter bar cleanly frames its target expression vertically and horizontally.
5. **Natural pen & arrow direction**: Curved arrows arch cleanly above/below atoms without intersecting characters; mid-frame shows the fountain pen or chisel nib actively drawing without ghost ink.
6. **Clean file size & playback**: Final GIF/MP4 exists, is non-empty, and has smooth pacing.

If any invariant fails, adjust coordinates/sizing, re-render, and re-verify before responding.

---

## 4. Strict LaTeX Grammar Guardrails

**Always use raw Python strings (`r"..."`)** for MathJax expressions so `\frac`, `\theta`, `\nabla`, `\beta`, and `\right` are never interpreted as Python escape sequences.

- **Supported constructs**: `_`, `^` (stackable), `\frac{num}{den}`, `\sqrt{body}`, `\upbond{X}`, `\downbond{X}`, `\updouble{X}`, `\downdouble{X}`, `\xrightarrow[below]{above}`, `\xrightleftharpoons[below]{above}`, `\color{name}{body}`, `\boxed{body}`, `\anchor{id}{body}`, `\text{body}`, `\\` (line break), `\,`, `\;`, `\ `, `\!`, `\quad`, `\qquad`, `\_`, `\{`, `\}`, `\%`.
- **Supported symbols**: `\alpha`, `\beta`, `\delta`, `\Delta`, `\theta`, `\lambda`, `\mu`, `\pi`, `\sigma`, `\phi`, `\omega`, `\Omega`, `\sum`, `\Sigma`, `\prod`, `\Pi`, `\partial`, `\nabla`, `\pm`, `\neq`, `\ne`, `\infty`, `\int`, `\approx`, `\equiv`, `\times`, `\cdot`, `\circ`, `\deg`, `\ominus`, `\oplus`, `\checkmark`, `\xmark`, `\to`, `\rightarrow`, `\leftrightarrow`, `\longleftrightarrow`, `\rightleftharpoons`, `\ge`, `\geq`, `\le`, `\leq`, `\implies`, `\Rightarrow`, `\uparrow`, `\downarrow`, `\bullet`.
- **Supported `\color{...}` names**: `ink`, `black`, `crimson`, `red`, `royal`, `blue`, `gold`, `teal`, `green`, `orange`, `sepia`, `purple`.
- **DO NOT EMIT** (will spell out literal letters): `\begin{...}`, `\matrix`, `\cases`, `\vec`, `\hat`, `\bar`, `\dot`, `\mathbb`, `\mathcal`, `\sqrt[n]{...}` (only `\sqrt{...}` is supported). Use `\\`, separate positioned `build_mathjax_strokes()` calls, or `hand_line_stroke()` above an `\anchor` instead.

---

## 5. Fast CLI One-Liner (When a Single Equation Is Enough)

For a single quick equation or formula, you can skip writing a Python script and invoke the built-in CLI directly:

```bash
inkflow render '\boxed{\frac{\partial \phi}{\partial t} = \nabla^2 \phi}' -o wave.gif --highlight
inkflow render '\sqrt{a^2 + b^2} = c \pm \theta' -o eq.mp4 --fps 30 --duration 4.0 --audio vo.wav
```
