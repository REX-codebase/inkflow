"""Render the live animated InkFlow hero banner directly via IncrementalWhiteboardScene."""

import argparse
from pathlib import Path
from inkflow import (
    INK,
    CRIMSON,
    ROYAL,
    TEAL,
    SEPIA,
    HL_YELLOW,
    HL_BLUE,
    create_notebook_paper_surface,
    build_handwriting_strokes,
    build_mathjax_strokes,
    curved_arrow_strokes,
    hand_underline_strokes,
    hand_polygon_ring_strokes,
    lone_pair_strokes,
    schedule_sequential,
    IncrementalWhiteboardScene,
)


def build_scene(W=880, H=320):
    _, paper = create_notebook_paper_surface(W, H, ruled=True, seed=42)

    title, title_w, _ = build_mathjax_strokes(
        r"\color{royal}{InkFlow}", x=122, y=38, size=62, color=ROYAL, width=3.6, seed=7
    )
    title_ul = hand_underline_strokes(122, 122 + title_w + 8, 114, double=True, color=CRIMSON, width=2.6)

    tagline = build_handwriting_strokes(
        "Single-pen Cairo whiteboard & MathJax engine",
        x=124,
        y=142,
        size=22,
        color=SEPIA,
        width=2.0,
        seed=11,
    )

    eq, eq_w, anchors = build_mathjax_strokes(
        r"\anchor{o}{OH^-} + \anchor{h}{H}-CH_2-CHO \xrightleftharpoons{H_2O} \boxed{CH_2^--CHO}",
        x=124,
        y=232,
        size=24,
        color=INK,
        width=2.1,
        seed=19,
    )
    eq_arrow = curved_arrow_strokes(
        (anchors["o"][0], anchors["o"][3] - 6),
        (anchors["h"][0], anchors["h"][3] - 6),
        bend=-0.42,
        head_size=10,
        color=CRIMSON,
        width=2.1,
    )

    ring, verts = hand_polygon_ring_strokes(
        cx=766, cy=108, radius=52, sides=6, start_angle_deg=-90, double_edges=[0, 2, 4], color=INK, width=2.4, seed=5
    )
    lp = lone_pair_strokes(verts[0][0], verts[0][1] - 13, vertical=False, spacing=8.0, color=CRIMSON, width=3.4)
    ring_label, rl_w, _ = build_mathjax_strokes(
        r"\color{teal}{6\pi\ e^-}", x=732, y=184, size=22, color=TEAL, width=2.0, seed=23
    )

    items = schedule_sequential(
        [
            ("strokes", title, 1.4),
            ("strokes", title_ul, 0.55),
            ("strokes", tagline, 1.8),
            ("hl", (118, 247, eq_w + 14, 34, HL_YELLOW, 5), 0.7),
            ("strokes", eq, 2.5),
            ("strokes", eq_arrow, 0.65),
            ("strokes", ring, 1.2),
            ("strokes", lp, 0.25),
            ("hl", (728, 197, rl_w + 10, 24, HL_BLUE, 9), 0.4),
            ("strokes", ring_label, 0.65),
        ],
        t_start=0.02,
        t_end=0.97,
        gap=0.008,
    )
    return IncrementalWhiteboardScene(paper, items, W=W, H=H)


def main():
    parser = argparse.ArgumentParser(description="Render the live InkFlow hero banner GIF.")
    parser.add_argument("--out", default="assets/hero-live.gif", help="Output GIF path")
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--duration", type=float, default=4.5)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene = build_scene()
    scene.render_gif(out_path, fps=args.fps, duration_s=args.duration, hold_end_s=2.0, colors=96)
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
