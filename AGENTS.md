# AGENTS.md — Operational Contract for AI Coding Agents

This repository (`inkflow`) is a stroke-by-stroke whiteboard, MathJax, and chemistry animation engine with a built-in standalone C11 Tile+SDF native renderer (`5,000+ fps @ 1080p`) and automatic PyCairo fallback. Read this file before editing code or generating InkFlow scenes.

## Repository Map

```text
src/inkflow/
├── _native/
│   └── inkflow_core.c # Zero-dep C11 SDF capsule, 64x64 dirty-tile restorer, highlighter, nib blitter & paper shader
├── native_backend.py  # Auto-compiler, PackedStrokeBatch (SoA), nib sprite cache, NativeWhiteboardScene
├── palette.py         # Color constants (INK, CRIMSON, ROYAL, ..., HL_YELLOW, ...)
├── geometry.py        # Catmull-Rom splines, wobble, arrows, rings, boxes, lone pairs
├── glyphs.py          # Single-stroke vector font (GLYPHS, LATEX_SYMBOLS, build_handwriting_strokes)
├── mathjax.py         # Recursive-descent MathJax parser, Anchor, BBox, measure_mathjax_bbox, build_mathjax_strokes
├── surface.py         # create_notebook_paper_surface, highlighters, calligraphic brush, nibs, TracedWatercolorArt
├── scene.py           # schedule_sequential, IncrementalWhiteboardScene (auto native/cairo, frame/PNG/GIF/MP4/pan/audio)
├── cli.py             # `inkflow render`, `benchmark`, `annotate` and `roast` CLI
├── ingest.py          # HTML, URL, PDF and image ingestion + TextSpanIndex
├── webpage.py         # WebpageCanvas and RoastCanvas document timelines
├── doodles.py         # Doodles, stamps, sticky notes and verdict marks
├── roast_audio.py     # Procedural SFX and frame-locked audio tracks
└── sketch_core.py     # Backwards-compatible re-export shim (do not add new logic here)
```

For full exact API signatures, supported vs. unsupported LaTeX grammar, deterministic layout formulas, and copy-pasteable templates, read [`docs/AGENT_PLAYBOOK.md`](docs/AGENT_PLAYBOOK.md). For native C11 renderer architecture, read [`docs/FAST_RENDERER_SPEC.md`](docs/FAST_RENDERER_SPEC.md).

## Commands

```bash
# Run unit test suite (must pass 100% before finishing)
PYTHONPATH=src python3 -m pytest -q

# Run CLI smoke test
PYTHONPATH=src python3 -m inkflow.cli render '\sqrt{a^2 + b^2} = c' -o /tmp/smoke.png --highlight

# Run Cairo vs. Native C11 1080p benchmark & pixel-parity proof
PYTHONPATH=src python3 examples/benchmark.py
PYTHONPATH=src python3 examples/verify_native_proof.py

# v0.7.0 document workflow examples (replace sources/scripts with real files)
PYTHONPATH=src python3 -m inkflow.cli annotate paper.pdf --script study.json -o annotated.mp4
PYTHONPATH=src python3 -m inkflow.cli roast https://example.com --script roast.json --aspect 9:16 -o roast.mp4
```

## Non-Negotiable Rules for Agents

1. **Never guess highlighter positions or box heights**: Always call `bb = measure_mathjax_bbox(expr, size)` and use `bb.width`, `bb.height`, and `bb.y_mid(y)`.
2. **Use `Anchor` attributes, not magic tuple indices**: Access `anchors["id"].cx`, `.cy`, `.top`, `.bottom`, `.left`, `.right` instead of `anchors["id"][3]`.
3. **Never emit unsupported LaTeX commands**: Unknown `\commands` render literally as plain letters. Check the supported symbol/command table in `docs/AGENT_PLAYBOOK.md` before writing expressions. Do **not** use `\begin{...}`, `\matrix`, `\vec`, `\hat`, `\bar`, `\mathbb`, `\mathcal`, `\text{...}` with unsupported macros, or `\sqrt[n]{...}` (only `\sqrt{...}` is supported).
4. **Always use raw Python strings (`r"..."`)** for MathJax expressions so `\frac`, `\theta`, `\nabla`, `\beta`, `\right` aren't eaten as Python escape sequences (`\f`, `\t`, `\n`, `\b`, `\r`).
5. **Preserve strict single-pen scheduling**: Always pass items through `schedule_sequential([...])`. Never manually overlap `[t0, t1]` intervals.
6. **Respect BGRA buffer invariants**: `IncrementalWhiteboardScene` requires a `(H, W, 4)` `uint8` BGRA array from `create_notebook_paper_native()` or `create_notebook_paper_surface()`. Slice `[:, :, :3]` for OpenCV BGR and `[:, :, [2, 1, 0]]` for Pillow RGB.
7. **Visually verify generated scenes**: Whenever generating a new animation or demo, render both `norm_t = 0.5` and `norm_t = 1.0` PNGs and inspect them to confirm zero text overlap, zero margin clipping, and readable arrow bends.
8. **Do not regress 1080p baking speed or C11 safety**: Never put `ctx.push_group()` inside a per-stroke or per-segment loop without tight bounding-box clipping, and keep `inkflow_core.c` clean under `-std=c11 -O3 -Wall -Wextra -Werror -Wpedantic` + ASan/UBSan. Run `examples/verify_native_proof.py` after any change to `inkflow_core.c`, `native_backend.py`, `surface.py`, or `scene.py`.
