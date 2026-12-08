"""Example: Render mid-draw and completed preview frames of an Aldol Condensation beat."""

import argparse
import cv2
from inkflow import (
    INK,
    CRIMSON,
    ROYAL,
    HL_YELLOW,
    create_notebook_paper_surface,
    build_mathjax_strokes,
    curved_arrow_strokes,
    hand_underline_strokes,
    schedule_sequential,
    IncrementalWhiteboardScene,
)


def main():
    parser = argparse.ArgumentParser(description="Render an InkFlow Aldol Condensation preview.")
    parser.add_argument("--out-prefix", default="aldol_preview", help="Output PNG prefix")
    args = parser.parse_args()

    _, paper_buf = create_notebook_paper_surface(1920, 1080, ruled=True)

    title_strokes, title_w, _ = build_mathjax_strokes(
        r"\color{royal}{ALDOL\ CONDENSATION:\ \alpha-Hydrogen\ Attack}",
        x=140,
        y=82,
        size=40,
        color=ROYAL,
        width=2.8,
    )
    underline = hand_underline_strokes(140, 140 + title_w, 136, double=True, color=CRIMSON)

    eq_strokes, eq_w, anchors = build_mathjax_strokes(
        r"\anchor{base}{OH^-} + \anchor{ah}{H}-CH_2-C\updouble{O}-H \xrightleftharpoons{H_2O} \boxed{CH_2^--CHO}",
        x=160,
        y=380,
        size=38,
        color=INK,
        width=2.6,
    )

    arrow = curved_arrow_strokes(
        (anchors["base"][0], anchors["base"][3] - 12),
        (anchors["ah"][0], anchors["ah"][3] - 12),
        bend=-0.45,
        color=CRIMSON,
    )

    scheduled = schedule_sequential(
        [
            ("strokes", title_strokes, 2.5),
            ("strokes", underline, 0.8),
            ("hl", (152, 404, eq_w + 18, 52, HL_YELLOW, 5), 1.0),
            ("strokes", eq_strokes, 4.5),
            ("strokes", arrow, 1.2),
        ]
    )

    scene = IncrementalWhiteboardScene(paper_buf, scheduled)
    for label, t in [("mid", 0.55), ("end", 1.0)]:
        frame_bgra, _ = scene.render_frame(t)
        out_path = f"{args.out_prefix}_{label}.png"
        cv2.imwrite(out_path, frame_bgra[:, :, :3])
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
