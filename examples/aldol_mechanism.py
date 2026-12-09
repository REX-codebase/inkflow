"""Example: Render a full Aldol Condensation mechanism beat as an animated GIF and/or PNGs."""

import argparse
from pathlib import Path
import cv2
from inkflow import (
    INK,
    CRIMSON,
    ROYAL,
    TEAL,
    HL_YELLOW,
    HL_GREEN,
    create_notebook_paper_surface,
    build_mathjax_strokes,
    curved_arrow_strokes,
    lone_pair_strokes,
    hand_underline_strokes,
    schedule_sequential,
    IncrementalWhiteboardScene,
)


def build_scene(W=800, H=450):
    _, paper_buf = create_notebook_paper_surface(W, H, ruled=True, seed=42)

    title_strokes, title_w, _ = build_mathjax_strokes(
        r"\color{royal}{ALDOL\ CONDENSATION:\ \alpha-Hydrogen\ Attack}",
        x=114,
        y=46,
        size=27,
        color=ROYAL,
        width=2.4,
    )
    underline = hand_underline_strokes(114, 114 + title_w, 84, double=True, color=CRIMSON, width=2.2)

    eq_strokes, eq_w, anchors = build_mathjax_strokes(
        r"\anchor{base}{OH^-} + \anchor{ah}{H}-CH_2-C\updouble{O}-H \xrightleftharpoons{H_2O} \boxed{CH_2^--CHO}",
        x=118,
        y=206,
        size=26,
        color=INK,
        width=2.3,
    )

    lp = lone_pair_strokes(anchors["base"][0] - 8, anchors["base"][3] - 6, spacing=7.5, color=CRIMSON, width=3.2)
    arrow = curved_arrow_strokes(
        (anchors["base"][0], anchors["base"][3] - 10),
        (anchors["ah"][0], anchors["ah"][3] - 10),
        bend=-0.45,
        head_size=11,
        color=CRIMSON,
        width=2.2,
    )

    note_strokes, note_w, _ = build_mathjax_strokes(
        r"\color{teal}{\Rightarrow\ Resonance-stabilized\ enolate\ (pK_a \approx 17)}",
        x=118,
        y=332,
        size=22,
        color=TEAL,
        width=2.0,
    )

    scheduled = schedule_sequential(
        [
            ("strokes", title_strokes, 2.0),
            ("strokes", underline, 0.6),
            ("hl", (112, 221, eq_w + 14, 38, HL_YELLOW, 5), 0.8),
            ("strokes", eq_strokes, 3.6),
            ("strokes", lp, 0.35),
            ("strokes", arrow, 0.85),
            ("hl", (112, 345, note_w + 12, 28, HL_GREEN, 8), 0.7),
            ("strokes", note_strokes, 2.2),
        ],
        t_start=0.02,
        t_end=0.97,
        gap=0.008,
    )
    return IncrementalWhiteboardScene(paper_buf, scheduled, W=W, H=H)


def main():
    parser = argparse.ArgumentParser(description="Render an InkFlow Aldol Condensation demo.")
    parser.add_argument("--gif", default="assets/demo-aldol.gif", help="Output animated GIF path")
    parser.add_argument("--png-prefix", default="", help="Optional prefix for mid/end PNG previews")
    args = parser.parse_args()

    scene = build_scene()
    if args.gif:
        out = Path(args.gif)
        out.parent.mkdir(parents=True, exist_ok=True)
        scene.render_gif(out, fps=16, duration_s=4.8, hold_end_s=2.0, colors=96)
        print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")

    if args.png_prefix:
        for label, t in [("mid", 0.55), ("end", 1.0)]:
            frame_bgra, _ = scene.render_frame(t)
            out_path = f"{args.png_prefix}_{label}.png"
            cv2.imwrite(out_path, frame_bgra[:, :, :3])
            print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
