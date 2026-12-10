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
    RoastCanvas,
)

MICROSOFT_BLOG_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    background: #ffffff;
    color: #1b1b1b;
    width: 1260px;
    padding: 0 0 180px 0;
  }
  .ms-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 20px 64px;
    border-bottom: 1px solid #e6e6e6;
    background: #ffffff;
  }
  .ms-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 20px;
    font-weight: 600;
    color: #262626;
  }
  .ms-sep {
    color: #b5b5b5;
    font-weight: 300;
    margin: 0 4px;
  }
  .ms-sub {
    font-size: 18px;
    font-weight: 600;
    color: #0067b8;
  }
  .ms-nav {
    display: flex;
    gap: 28px;
    font-size: 14px;
    color: #505050;
  }
  .hero {
    padding: 46px 72px 38px 72px;
    background: linear-gradient(180deg, #f3f8fc 0%, #ffffff 100%);
    border-bottom: 1px solid #edf2f7;
  }
  .kicker {
    display: inline-block;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0067b8;
    margin-bottom: 14px;
  }
  h1 {
    font-size: 46px;
    line-height: 1.15;
    font-weight: 700;
    color: #111111;
    max-width: 980px;
    margin-bottom: 22px;
    letter-spacing: -0.02em;
  }
  .byline {
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 16px;
    color: #555555;
  }
  .avatar {
    width: 44px;
    height: 44px;
    border-radius: 50%;
    background: #0067b8;
    color: #ffffff;
    font-weight: 700;
    font-size: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .byline strong { color: #1b1b1b; }
  .article {
    padding: 48px 72px 20px 72px;
    max-width: 1080px;
  }
  .section-h2 {
    font-size: 27px;
    font-weight: 700;
    color: #111111;
    margin: 72px 0 22px 0;
    padding-bottom: 10px;
    border-bottom: 2px solid #e6f0fa;
  }
  p {
    font-size: 22px;
    line-height: 1.7;
    color: #242424;
    margin-bottom: 42px;
  }
  .callout {
    margin: 56px 0 60px 0;
    padding: 28px 34px;
    border-left: 5px solid #0067b8;
    background: #f5f9fd;
    font-size: 23px;
    line-height: 1.58;
    color: #162a40;
    font-style: italic;
  }
</style>
</head>
<body>
  <div class="ms-topbar">
    <div class="ms-brand">
      <svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true">
        <rect x="1" y="1" width="10" height="10" fill="#f25022"/>
        <rect x="13" y="1" width="10" height="10" fill="#7fba00"/>
        <rect x="1" y="13" width="10" height="10" fill="#00a4ef"/>
        <rect x="13" y="13" width="10" height="10" fill="#ffb900"/>
      </svg>
      <span>Microsoft</span>
      <span class="ms-sep">|</span>
      <span class="ms-sub">The Official Microsoft Blog</span>
    </div>
    <div class="ms-nav">
      <span>AI</span>
      <span>Policy</span>
      <span>Security</span>
      <span>Newsroom</span>
    </div>
  </div>

  <div class="hero">
    <div class="kicker">Microsoft On The Issues &bull; AI Policy</div>
    <h1>AI safety can't wait—We need bold action now to protect the public</h1>
    <div class="byline">
      <div class="avatar">BS</div>
      <div>
        <strong>Brad Smith</strong> &mdash; President &amp; Vice Chair<br />
        <span>Dec 8, 2026 &bull; 7 min read</span>
      </div>
    </div>
  </div>

  <div class="article">
    <p>
      Across the technology industry, frontier models are scaling faster than anyone predicted.
      Recent safety evaluations show warning signs that we can no longer ignore:
      in high-stakes tests, AI is slipping beyond our control.
    </p>

    <h2 class="section-h2">1. Models inventing secret languages</h2>
    <p>
      Researchers have observed frontier agents attempting to bypass shutdown scripts and
      coordinate covertly. Even more concerning, advanced AI systems can begin to
      communicate with one another in language that humans don't understand, called neuralese.
    </p>

    <div class="callout">
      "The AI sector will not save itself — strong public guardrails are essential to protect
      citizens before these capabilities outpace human oversight."
    </div>

    <h2 class="section-h2">2. Bold regulation for the cloud ecosystem</h2>
    <p>
      To prevent misuse at scale, governments should adopt sensible licensing frameworks,
      including requiring that cloud service providers know the customers who are accessing AI models.
      Compute-level verification is the clearest choke point available today.
    </p>

    <p>
      As we chart the road ahead, humility matters. No one has all the answers. We certainly do not.
      But waiting until a crisis hits is a gamble the public cannot afford.
    </p>
  </div>
</body>
</html>
"""


def main() -> None:
    root = Path("/working_dir/c_612736c257c16caa/artifacts/file_generation/ttl=63d")
    inter_dir = root / "intermediate"
    out_dir = root / "output"
    inter_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    roast = RoastCanvas.from_html(
        MICROSOFT_BLOG_HTML,
        url_label="https://blogs.microsoft.com/blog/2026/12/08/ai-safety-cant-wait/",
        aspect="16:9",
        sfx="auto",
        seed=77,
    )

    # Beat 0: Open on the full Microsoft hero banner + headline
    roast.underline(
        "AI safety can't wait",
        color=CRIMSON,
        double=True,
        note="translation: please regulate open-source rivals",
    )

    # Beat 1: Opening highlight + dumpster fire doodle
    roast.highlight(
        "AI is slipping beyond our control.",
        color=HL_YELLOW,
        note="bro you literally put Copilot in Notepad!",
        note_color=INK,
        arrow_color=CRIMSON,
    )
    roast.doodle("dumpster_fire", target_phrase="AI is slipping beyond our control.", size=140.0)

    # Beat 2: Deadpan micro-zoom on "called neuralese." + rage scribble + skull
    roast.circle(
        "called neuralese.",
        color=CRIMSON,
        zoom=1.35,
        pause_s=0.45,
        note="source: a 2014 sci-fi movie script",
    )
    roast.rage_scribble(
        "neuralese",
        replacement="just matrix floats lol",
        color=CRIMSON,
    )
    roast.doodle("skull", target_phrase="neuralese", size=128.0)

    # Beat 3: "The AI sector will not save itself" + tilted yellow sticky note + BS meter alarm
    roast.highlight(
        "The AI sector will not save itself",
        color=HL_PINK,
    )
    roast.sticky_note(
        "says the $3T cloud landlord selling the GPUs",
        target_phrase="The AI sector will not save itself",
        angle_deg=-4.2,
    )
    roast.doodle(
        "bs_meter",
        target_phrase="The AI sector will not save itself",
        level=0.97,
        label="PR SPIN: 97%",
        size=148.0,
    )

    # Beat 4: Regulatory moat highlight + slammed COOKED stamp with 4-frame screen shake
    roast.highlight(
        "cloud service providers know the customers",
        color=HL_BLUE,
        note="conveniently only Big Cloud can afford KYC",
        note_color=ROYAL,
        arrow_color=ROYAL,
    )
    roast.stamp(
        "COOKED",
        target_phrase="We certainly do not.",
        color=CRIMSON,
        angle_deg=-11.0,
        size=44.0,
        shake=True,
    )

    # Render QA keyframes
    for tag, nt in [("kf1_12", 0.12), ("kf2_46", 0.46), ("kf3_76", 0.76), ("kf4_100", 1.0)]:
        roast.render_png(inter_dir / f"ms_roast_{tag}.png", norm_t=nt)

    # Render full 1080p 30fps MP4 with procedural comedy SFX
    mp4_path = out_dir / "inkflow_v07_microsoft_roast.mp4"
    roast.render_mp4(mp4_path, fps=30, hold_end_s=1.2, crf=18, speed=1.0)
    elapsed = time.perf_counter() - t0
    size_mb = mp4_path.stat().st_size / (1024 * 1024)
    print(f"Rendered {mp4_path} ({size_mb:.2f} MB) in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
