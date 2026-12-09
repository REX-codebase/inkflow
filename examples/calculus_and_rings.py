"""Example: Render physics/calculus equations alongside hand-sketched aromatic rings."""

import argparse
from pathlib import Path
from inkflow import (
    INK,
    CRIMSON,
    ROYAL,
    TEAL,
    PURPLE,
    HL_BLUE,
    HL_PINK,
    create_notebook_paper_surface,
    build_mathjax_strokes,
    curved_arrow_strokes,
    hand_underline_strokes,
    hand_polygon_ring_strokes,
    schedule_sequential,
    IncrementalWhiteboardScene,
)


def _edge_mid(verts, i, cx, cy, push=1.18):
    p0, p1 = verts[i], verts[(i + 1) % len(verts)]
    mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
    return (cx + (mx - cx) * push, cy + (my - cy) * push)


def build_scene(W=800, H=450):
    _, paper = create_notebook_paper_surface(W, H, ruled=True, seed=7)

    hdr, hdr_w, _ = build_mathjax_strokes(
        r"\color{purple}{PHYSICS,\ CALCULUS\ \&\ RINGS}", x=116, y=44, size=27, color=PURPLE, width=2.4
    )
    hdr_ul = hand_underline_strokes(116, 116 + hdr_w, 82, double=True, color=ROYAL, width=2.2)

    eq1, eq1_w, _ = build_mathjax_strokes(
        r"\Delta E \cdot \Delta t \ge \frac{h}{4\pi}",
        x=122,
        y=154,
        size=28,
        color=INK,
        width=2.3,
    )

    eq2, eq2_w, _ = build_mathjax_strokes(
        r"\int_{0}^{\infty} e^{-x}\,dx = \boxed{1}",
        x=122,
        y=288,
        size=28,
        color=INK,
        width=2.3,
    )

    cx, cy = 610, 232
    ring, verts = hand_polygon_ring_strokes(
        cx=cx, cy=cy, radius=72, sides=6, start_angle_deg=-90, double_edges=[0, 2, 4], color=INK, width=2.6, seed=3
    )
    # Exterior Kekule resonance arrows curving cleanly outside the ring
    arc1 = curved_arrow_strokes(_edge_mid(verts, 0, cx, cy), _edge_mid(verts, 1, cx, cy), bend=-0.38, head_size=9, color=CRIMSON, width=2.0, seed=4)
    arc2 = curved_arrow_strokes(_edge_mid(verts, 2, cx, cy), _edge_mid(verts, 3, cx, cy), bend=-0.38, head_size=9, color=CRIMSON, width=2.0, seed=9)
    arc3 = curved_arrow_strokes(_edge_mid(verts, 4, cx, cy), _edge_mid(verts, 5, cx, cy), bend=-0.38, head_size=9, color=CRIMSON, width=2.0, seed=13)

    tag, _, _ = build_mathjax_strokes(
        r"\color{teal}{4n + 2\ \pi\ electrons}", x=508, y=350, size=21, color=TEAL, width=2.0
    )

    scheduled = schedule_sequential(
        [
            ("strokes", hdr, 1.5),
            ("strokes", hdr_ul, 0.5),
            ("hl", (116, 170, eq1_w + 14, 42, HL_BLUE, 3), 0.6),
            ("strokes", eq1, 2.0),
            ("hl", (116, 304, eq2_w + 14, 42, HL_PINK, 6), 0.6),
            ("strokes", eq2, 2.0),
            ("strokes", ring, 1.5),
            ("strokes", arc1, 0.45),
            ("strokes", arc2, 0.45),
            ("strokes", arc3, 0.45),
            ("strokes", tag, 1.4),
        ],
        t_start=0.02,
        t_end=0.97,
        gap=0.008,
    )
    return IncrementalWhiteboardScene(paper, scheduled, W=W, H=H)


def main():
    parser = argparse.ArgumentParser(description="Render calculus & aromatic ring InkFlow demo.")
    parser.add_argument("--gif", default="assets/demo-calculus-rings.gif", help="Output animated GIF path")
    args = parser.parse_args()

    out = Path(args.gif)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene = build_scene()
    scene.render_gif(out, fps=16, duration_s=4.6, hold_end_s=2.0, colors=96)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
