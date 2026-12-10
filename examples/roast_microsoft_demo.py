"""InkFlow v0.7.0 RoastCanvas showcase: roasting Microsoft's Dec 8, 2026 AI safety blog post."""

from __future__ import annotations

import time
from pathlib import Path

from inkflow import (
    CRIMSON,
    HL_BLUE,
    HL_PINK,
    HL_YELLOW,
    INK,
    ROYAL,
    TEAL,
)
from inkflow.webpage import RoastCanvas


def main() -> None:
    # Source: Microsoft's "Our approach to AI safety" blog (public)
    url = "https://blogs.microsoft.com/on-the-issues/2026/12/08/our-approach-to-ai-safety/"
    canvas = RoastCanvas.from_url(url, aspect="16:9", sfx="auto")

    beats = [
        {
            "t": 0.0,
            "action": "highlight",
            "text": "AI safety",
            "color": HL_YELLOW,
            "duration": 1.2,
        },
        {
            "t": 1.5,
            "action": "underline",
            "text": "responsible AI",
            "color": CRIMSON,
            "duration": 0.9,
        },
        {
            "t": 2.8,
            "action": "box",
            "text": "red teaming",
            "color": ROYAL,
            "duration": 1.0,
        },
        {
            "t": 4.0,
            "action": "arrow",
            "from_text": "principles",
            "to_text": "practice",
            "color": TEAL,
            "duration": 1.1,
        },
        {
            "t": 5.5,
            "action": "scribble",
            "text": "buzzword",
            "color": HL_PINK,
            "duration": 0.8,
        },
        {
            "t": 6.8,
            "action": "caption",
            "text": "nice principles. now show the receipts.",
            "color": INK,
            "duration": 2.0,
        },
    ]

    canvas.apply_script(beats)
    out = Path("/tmp/microsoft_roast.gif")
    canvas.render_gif(out, fps=12, duration_s=9.0, hold_end_s=1.5)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
