"""Reproducible 1080p incremental Cairo baking benchmark."""

import time
from inkflow import (
    INK,
    ROYAL,
    CRIMSON,
    HL_YELLOW,
    create_notebook_paper_surface,
    build_mathjax_strokes,
    curved_arrow_strokes,
    schedule_sequential,
    IncrementalWhiteboardScene,
)


def main():
    W, H = 1920, 1080
    n_frames = 300  # 10 seconds at 30 fps

    t0 = time.perf_counter()
    _, paper = create_notebook_paper_surface(W, H, ruled=True)
    t_paper = (time.perf_counter() - t0) * 1000

    title, _, _ = build_mathjax_strokes(r"\color{royal}{Benchmark:\ 1080p\ Incremental\ Baking}", x=140, y=80, size=38, color=ROYAL)
    eq, eq_w, anchors = build_mathjax_strokes(
        r"\anchor{a}{OH^-} + \anchor{b}{H}-CH_2-C\updouble{O}-H \xrightleftharpoons{H_2O} \boxed{CH_2^--CHO}",
        x=140, y=280, size=36, color=INK,
    )
    arr = curved_arrow_strokes((anchors["a"][0], anchors["a"][3] - 12), (anchors["b"][0], anchors["b"][3] - 12), bend=-0.45, color=CRIMSON)
    eq2, _, _ = build_mathjax_strokes(r"\Delta E \cdot \Delta t \ge \frac{h}{4\pi} \qquad \int_{0}^{\infty} e^{-x}\,dx = 1", x=140, y=520, size=36, color=INK)

    items = schedule_sequential([
        ("strokes", title, 1.5),
        ("hl", (134, 300, eq_w + 16, 48, HL_YELLOW, 5), 0.7),
        ("strokes", eq, 3.0),
        ("strokes", arr, 0.8),
        ("strokes", eq2, 2.5),
    ])

    scene = IncrementalWhiteboardScene(paper, items, W=W, H=H)
    t_start = time.perf_counter()
    for i in range(n_frames):
        scene.render_frame(i / (n_frames - 1))
    elapsed = time.perf_counter() - t_start

    print(f"Paper generation (1920x1080): {t_paper:.1f} ms")
    print(f"Rendered {n_frames} frames @ 1920x1080 in {elapsed:.2f} s ({elapsed / n_frames * 1000:.2f} ms/frame, {n_frames / elapsed:.1f} fps)")


if __name__ == "__main__":
    main()
