"""Reproducible verification & proof suite for InkFlow's Native C11 Tile+SDF renderer.

Verifies:
  1. Native C11 auto-compile & availability (`native_available()`)
  2. 1080p rag-paper shader speedup (Cairo/NumPy vs. Native C11)
  3. 300-frame 1080p rendering speedup (Cairo vs. Native C11)
  4. Sub-pixel parity vs. PyCairo at mid-frame (active nib) and end-frame
  5. Bit-exact backwards seek reset (`t=0.95 -> t=0.55`)
  6. Exports `docs/native-parity-proof.png` as visual proof
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from inkflow import (
    CRIMSON,
    HL_YELLOW,
    INK,
    ROYAL,
    IncrementalWhiteboardScene,
    NativeWhiteboardScene,
    build_mathjax_strokes,
    create_notebook_paper_native,
    create_notebook_paper_surface,
    curved_arrow_strokes,
    native_available,
    schedule_sequential,
)


def main() -> None:
    assert native_available(), "Native C11 backend is unavailable (C compiler not found)."

    W, H = 1920, 1080
    n_frames = 300

    # 1. Rag-paper benchmark
    t0 = time.perf_counter()
    _, paper_cairo = create_notebook_paper_surface(W, H, ruled=True, seed=42)
    ms_paper_cairo = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    paper_native = create_notebook_paper_native(W, H, ruled=True, seed=42)
    ms_paper_native = (time.perf_counter() - t0) * 1000.0

    # Shared realistic 1080p chemistry + physics scene
    title, _, _ = build_mathjax_strokes(
        r"\color{royal}{InkFlow\ v0.4\ Native\ C11\ Renderer\ Proof}", x=140, y=80, size=38, color=ROYAL
    )
    eq, eq_w, anchors = build_mathjax_strokes(
        r"\anchor{a}{OH^-} + \anchor{b}{H}-CH_2-C\updouble{O}-H \xrightleftharpoons{H_2O} \boxed{CH_2^--CHO}",
        x=140, y=280, size=36, color=INK,
    )
    arr = curved_arrow_strokes(
        (anchors["a"].cx, anchors["a"].top - 12),
        (anchors["b"].cx, anchors["b"].top - 12),
        bend=-0.45,
        color=CRIMSON,
    )
    eq2, _, _ = build_mathjax_strokes(
        r"\Delta E \cdot \Delta t \ge \frac{h}{4\pi} \qquad \int_{0}^{\infty} e^{-x}\,dx = 1",
        x=140, y=520, size=36, color=INK,
    )

    items = schedule_sequential([
        ("strokes", title, 1.5),
        ("hl", (134, 300, eq_w + 16, 48, HL_YELLOW, 5), 0.7),
        ("strokes", eq, 3.0),
        ("strokes", arr, 0.8),
        ("strokes", eq2, 2.5),
    ])

    # 2. 300-frame 1080p throughput benchmark
    sc_cairo = IncrementalWhiteboardScene(paper_cairo, items, W=W, H=H, backend="cairo")
    t0 = time.perf_counter()
    for i in range(n_frames):
        sc_cairo.render_frame(i / (n_frames - 1))
    el_cairo = time.perf_counter() - t0
    fps_cairo = n_frames / el_cairo

    sc_native = IncrementalWhiteboardScene(paper_native, items, W=W, H=H, backend="native")
    t0 = time.perf_counter()
    for i in range(n_frames):
        sc_native.render_frame(i / (n_frames - 1))
    el_native = time.perf_counter() - t0
    fps_native = n_frames / el_native

    # 3. Pixel parity on identical paper buffer
    sc_c_par = IncrementalWhiteboardScene(paper_cairo, items, W=W, H=H, backend="cairo")
    sc_n_par = IncrementalWhiteboardScene(paper_cairo, items, W=W, H=H, backend="native")

    parity = {}
    for label, t in (("mid", 0.55), ("end", 1.0)):
        fc, dc = sc_c_par.render_frame(t)
        fn, dn = sc_n_par.render_frame(t)
        assert dc == dn, f"Active-pen mismatch at t={t}: cairo={dc} native={dn}"
        diff = np.abs(fc[:, :, :3].astype(np.float32) - fn[:, :, :3].astype(np.float32))
        mean_d = float(diff.mean())
        p99_d = float(np.percentile(diff, 99))
        assert mean_d < 1.0, f"Pixel parity drift too high at t={t}: {mean_d:.3f}"
        parity[label] = (mean_d, p99_d)

    # 4. Bit-exact backwards seek proof
    sc_seek = NativeWhiteboardScene(paper_cairo, items, W=W, H=H)
    f_fresh = sc_seek.render_frame(0.55)[0].copy()
    sc_seek.render_frame(0.95)
    f_back = sc_seek.render_frame(0.55)[0].copy()
    assert np.array_equal(f_fresh, f_back), "Backwards seek was not bit-exact!"

    # 5. Export lightweight 720p visual proof PNG from the 1080p native render
    from PIL import Image
    out_png = Path("docs/native-parity-proof.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    bgra_mid, _ = sc_n_par.render_frame(0.55)
    rgb_mid = bgra_mid[:, :, [2, 1, 0]]
    Image.fromarray(rgb_mid, mode="RGB").resize((1280, 720), Image.Resampling.LANCZOS).save(
        str(out_png), optimize=True
    )

    print("=== InkFlow v0.4 Native C11 Renderer Proof ===")
    print(f"Paper 1080p : Cairo={ms_paper_cairo:.1f} ms | Native={ms_paper_native:.1f} ms ({ms_paper_cairo / ms_paper_native:.1f}x faster)")
    print(f"Render 1080p: Cairo={fps_cairo:.1f} fps ({el_cairo / n_frames * 1000:.2f} ms/f) | Native={fps_native:.1f} fps ({el_native / n_frames * 1000:.2f} ms/f) ({fps_native / fps_cairo:.1f}x faster)")
    print(f"Parity mid  : mean_abs_diff={parity['mid'][0]:.3f}/255, p99={parity['mid'][1]:.1f}")
    print(f"Parity end  : mean_abs_diff={parity['end'][0]:.3f}/255, p99={parity['end'][1]:.1f}")
    print("Backwards seek: BIT-EXACT PASS")
    print(f"Visual proof  : {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
