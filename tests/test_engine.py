import numpy as np
from inkflow import (
    INK,
    CRIMSON,
    HL_YELLOW,
    build_mathjax_strokes,
    measure_mathjax_width,
    schedule_sequential,
    create_notebook_paper_surface,
    IncrementalWhiteboardScene,
)


def test_mathjax_parse_and_anchors():
    expr = r"\anchor{c1}{CH_3}-C\updouble{O}^{\delta+}-H \xrightarrow[\Delta]{dil.\,NaOH} \frac{1}{2}"
    strokes, width, anchors = build_mathjax_strokes(expr, x=100, y=200, size=32)
    assert len(strokes) > 10
    assert width > 0
    assert abs(width - measure_mathjax_width(expr, size=32)) < 25.0
    assert "c1" in anchors


def test_schedule_sequential_non_overlapping():
    items = [
        ("strokes", [], 1.0),
        ("hl", (0, 0, 10, 10, HL_YELLOW, 1), 0.5),
        ("strokes", [], 2.0),
    ]
    scheduled = schedule_sequential(items, t_start=0.02, t_end=0.95, gap=0.005)
    assert len(scheduled) == 3
    for i in range(len(scheduled) - 1):
        assert scheduled[i][3] <= scheduled[i + 1][2] + 1e-9


def test_incremental_scene_renders_frames():
    _, paper = create_notebook_paper_surface(320, 180, ruled=True)
    strokes, _, _ = build_mathjax_strokes(r"\color{crimson}{E = mc^2}", x=20, y=60, size=24, color=INK)
    scheduled = schedule_sequential([("strokes", strokes, 2.0)])
    scene = IncrementalWhiteboardScene(paper, scheduled, W=320, H=180)

    mid_frame, drawing = scene.render_frame(0.5)
    end_frame, done_drawing = scene.render_frame(1.0)

    assert mid_frame.shape == (180, 320, 4)
    assert drawing is True
    assert done_drawing is False
    assert not np.array_equal(paper, end_frame)
