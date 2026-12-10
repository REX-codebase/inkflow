# Changelog

All notable InkFlow changes are documented here.

## [0.7.0] — 2026-12-10

InkFlow 0.7.0 adds a document-to-video workflow for STEM annotations and comedy roasts. The release keeps the v0.6 coordinate-free notebook and storyboard APIs and layers source ingestion, phrase targeting, camera beats, doodles, and procedural audio on top.

### Document ingestion and phrase indexing

- Added `ingest_html()` with a Playwright browser path and a PIL fallback.
- Added `ingest_url()` for live webpage capture with browser chrome and word boxes.
- Added `ingest_pdf()` for multi-page PDF rendering and PDF text-layer bounding boxes.
- Added `ingest_image()` for screenshot loading with optional Tesseract OCR boxes.
- Added `TextSpan` and `TextSpanIndex` for exact, substring, multi-line, and fuzzy phrase lookup.

### STEM annotation and roast canvases

- Added `WebpageCanvas` for 16:9 split-screen explainers and 9:16 vertical layouts.
- Added browser/document stages, ruled margin notes, highlights, circles, underlines, strikes, replacement text, boxed MathJax notes, sticky notes, and camera zoom beats.
- Added `RoastCanvas`, a comedy-first `WebpageCanvas` preset with procedural SFX enabled by default.
- Added JSON beat scripts for the `inkflow annotate` and `inkflow roast` commands.
- Added MP4, GIF, and PNG rendering for annotation and roast timelines, with optional voiceover muxing.

### Doodles and audio

- Added single-stroke reaction primitives: circles, rage scribbles, braces, arrows, stamps, sticky notes, verdict marks, and named doodle presets.
- Added procedural, zero-copyright SFX: Vine thud, stamp slam, rage scratch, highlight swish, and BS alarm.
- Added `RoastAudioTrack` for frame-locked SFX events and WAV rendering.

### CLI and examples

- Added `inkflow annotate SOURCE --script study.json`.
- Added `inkflow roast SOURCE --script roast.json`.
- Added `examples/roast_microsoft_demo.py` as a complete v0.7.0 showcase.

### Verification

- The full test suite passes with 17 tests.
- The package builds as `inkflowpy-0.7.0` source and wheel distributions.
- GitHub Actions publishes the release through PyPI Trusted Publishing with OIDC.

[0.7.0]: https://github.com/REX-codebase/inkflow/releases/tag/v0.7.0
