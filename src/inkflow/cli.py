"""Command-line interface for InkFlow."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional, Sequence

from .palette import COLOR_MAP, HL_YELLOW, INK
from .mathjax import build_mathjax_strokes, measure_mathjax_bbox
from .surface import create_notebook_paper_surface
from .scene import IncrementalWhiteboardScene, schedule_sequential


def _cmd_render(args: argparse.Namespace) -> int:
    color = COLOR_MAP.get(args.color.lower(), INK)
    W, H = args.width, args.height
    _, paper = create_notebook_paper_surface(W, H, ruled=not args.plain)

    bb = measure_mathjax_bbox(args.expr, size=args.size)
    x = max(20.0, (W - bb.width) * 0.5)
    y = max(20.0 - bb.top, (H - bb.height) * 0.5 - bb.top)
    strokes, _, _ = build_mathjax_strokes(args.expr, x=x, y=y, size=args.size, color=color, width=args.stroke_width)

    raw_items = []
    if args.highlight:
        raw_items.append(("hl", (x - 8, bb.y_mid(y), bb.width + 16, max(28, bb.height + 12), HL_YELLOW, 5), 0.7))
    raw_items.append(("strokes", strokes, 3.0))

    scene = IncrementalWhiteboardScene(paper, schedule_sequential(raw_items), W=W, H=H)
    out = Path(args.output)
    ext = out.suffix.lower()
    if ext == ".png":
        scene.render_png(out, norm_t=1.0)
    elif ext == ".mp4":
        scene.render_mp4(out, fps=args.fps, duration_s=args.duration, hold_end_s=args.hold, audio_path=args.audio)
    else:
        scene.render_gif(out, fps=args.fps, duration_s=args.duration, hold_end_s=args.hold)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    W, H = args.width, args.height
    n_frames = args.frames
    t0 = time.perf_counter()
    _, paper = create_notebook_paper_surface(W, H, ruled=True)
    t_paper = (time.perf_counter() - t0) * 1000

    eq, eq_w, _ = build_mathjax_strokes(
        r"\Delta E \cdot \Delta t \ge \frac{h}{4\pi} \qquad \sqrt{a^2 + b^2} = c",
        x=140,
        y=H * 0.45,
        size=36,
        color=INK,
    )
    scene = IncrementalWhiteboardScene(
        paper,
        schedule_sequential([("hl", (134, H * 0.45 + 16, eq_w + 16, 48, HL_YELLOW, 5), 0.7), ("strokes", eq, 3.0)]),
        W=W,
        H=H,
    )
    t_start = time.perf_counter()
    for i in range(n_frames):
        scene.render_frame(i / max(1, n_frames - 1))
    elapsed = time.perf_counter() - t_start
    print(f"Paper ({W}x{H}): {t_paper:.1f} ms")
    print(f"Rendered {n_frames} frames @ {W}x{H} in {elapsed:.2f} s ({elapsed / n_frames * 1000:.2f} ms/frame, {n_frames / elapsed:.1f} fps)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="inkflow", description="InkFlow handwritten whiteboard & MathJax CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_render = sub.add_parser("render", help="Render a MathJax/chemistry expression to GIF, MP4, or PNG.")
    p_render.add_argument("expr", help="MathJax expression, e.g. 'E = mc^2' or '\\frac{h}{4\\pi}'")
    p_render.add_argument("-o", "--output", default="inkflow_out.gif", help="Output path (.gif, .mp4, or .png)")
    p_render.add_argument("--width", type=int, default=800)
    p_render.add_argument("--height", type=int, default=450)
    p_render.add_argument("--size", type=float, default=34.0)
    p_render.add_argument("--stroke-width", type=float, default=2.5)
    p_render.add_argument("--color", default="ink", choices=sorted(COLOR_MAP.keys()))
    p_render.add_argument("--highlight", action="store_true", help="Sweep a yellow highlighter behind the expression")
    p_render.add_argument("--plain", action="store_true", help="Disable notebook ruling lines")
    p_render.add_argument("--fps", type=int, default=18)
    p_render.add_argument("--duration", type=float, default=3.0)
    p_render.add_argument("--hold", type=float, default=1.2)
    p_render.add_argument("--audio", default=None, help="Optional audio track to mux when outputting .mp4")
    p_render.set_defaults(func=_cmd_render)

    p_bench = sub.add_parser("benchmark", help="Run an incremental Cairo baking throughput benchmark.")
    p_bench.add_argument("--width", type=int, default=1920)
    p_bench.add_argument("--height", type=int, default=1080)
    p_bench.add_argument("--frames", type=int, default=300)
    p_bench.set_defaults(func=_cmd_benchmark)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
