"""InkFlow v0.6.0 Showcase — Zero-Coordinate NotebookCanvas + Complex LaTeX + Storyboard."""

from __future__ import annotations

import math
import time
from pathlib import Path

from inkflow import (
    CRIMSON,
    HL_BLUE,
    HL_GREEN,
    HL_PINK,
    HL_YELLOW,
    INK,
    ROYAL,
    SEPIA,
    TEAL,
    Camera25D,
    NotebookCanvas,
    Storyboard,
    Transition,
    cube_mesh,
    horizon_surface_items,
    polyhedron_items,
)


def build_showcase() -> tuple[NotebookCanvas, NotebookCanvas, Storyboard]:
    # ------------------------------------------------------------------
    # Scene 1: 2-Page Auto-Flowing NotebookCanvas with Automatic Pan
    # ------------------------------------------------------------------
    nb1 = NotebookCanvas(width=1920, height=1080, ruled=True, seed=42)

    nb1.title("InkFlow v0.6 — Zero-Coordinate LaTeX Engine", size=46, double_underline=True, gap=22)
    nb1.text(
        "Auto-flowing cursor, auto-centered highlighters, and 100% hand-drawn single-stroke glyphs:",
        size=25,
        color=SEPIA,
        gap=28,
    )

    eq1 = nb1.math(
        r"\nabla \times \vec{E} = -\frac{\partial \vec{B}}{\partial t}, \quad "
        r"i\hbar \left( \frac{\partial \psi}{\partial t} \right) = \hat{H}\Psi",
        size=38,
        color=ROYAL,
        highlight=HL_YELLOW,
        gap=44,
    )

    with nb1.columns(2, gap=64) as (c1, c2):
        c1.text("Accents, Overbars & Nth Roots:", size=25, color=CRIMSON, gap=22)
        c1.math(
            r"\hat{i} \times \hat{j} = \hat{k}, \quad \bar{x} + \overline{z_1 + z_2}",
            size=32,
            color=INK,
            gap=28,
        )
        c1.math(
            r"\dot{q} + \ddot{q} = \mathbf{F}, \quad \sqrt[3]{x^2 + 1}",
            size=32,
            color=INK,
            highlight=HL_BLUE,
            gap=24,
        )

        c2.text("Hand-Drawn 2D Matrices:", size=25, color=TEAL, gap=22)
        mat_box = c2.math(
            r"R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}",
            size=32,
            color=INK,
            gap=24,
        )

    nb1.arrow(eq1.right_pt, mat_box.top_pt, bend=0.22, color=CRIMSON, label=r"\text{auto-anchor}", label_size=22)

    # Automatic Page 2 with piecewise smoothstep camera pan
    nb1.page_break(pan_duration_s=0.85)
    nb1.title("Page 2 — Auto-Pan & Expanded Symbol Table", size=44, underline=True, gap=24)
    nb1.text(
        "Automatic tall rag-paper allocation + smoothstep camera glide across page breaks:",
        size=25,
        color=SEPIA,
        gap=32,
    )
    nb1.math(
        r"\forall x \in A \subset B, \quad \exists y \notin C : \; A \cup B \cap C \propto \varepsilon",
        size=34,
        color=INK,
        highlight=HL_GREEN,
        gap=38,
    )
    nb1.math(
        r"M = \begin{bmatrix} \Gamma & \Lambda & \Phi \\ \gamma & \rho & \tau \end{bmatrix}, \quad "
        r"\alpha \ll \beta \gg \gamma, \quad \frac{a}{b} \equiv a \div b",
        size=34,
        color=ROYAL,
        highlight=HL_PINK,
        gap=44,
    )
    nb1.math(
        r"\boxed{\left\{ \left| \frac{\partial \Phi}{\partial \tau} \right| \le \hbar \omega \right\}}",
        size=40,
        color=CRIMSON,
        align="center",
        gap=24,
    )

    # ------------------------------------------------------------------
    # Scene 2: Tactile 2.5D Paper Illusions inside NotebookCanvas Columns
    # ------------------------------------------------------------------
    nb2 = NotebookCanvas(width=1920, height=1080, ruled=True, seed=108)
    nb2.title("Scene 2 — Storyboard + Tactile 2.5D Paper Illusions", size=44, double_underline=True, gap=22)
    nb2.text(
        "Heterogeneous scenes stitched zero-copy with PAPER_SLIDE into a single ffmpeg BGRA pipe:",
        size=25,
        color=SEPIA,
        gap=28,
    )

    with nb2.columns(2, gap=56) as (c1, c2):
        c1.text("Codex Isometric Cube (opaque faces)", size=24, color=ROYAL, align="center", gap=10)
        c1.paper3d(
            lambda cx, cy, bw, bh: polyhedron_items(
                *cube_mesh(),
                Camera25D(cx=cx, cy=cy + 10, scale=145.0, yaw_deg=36.0, pitch_deg=26.0),
                ink_color=ROYAL,
                opaque_faces=True,
                seed=11,
            ),
            height=470,
            gap=14,
        )
        c1.math(r"V - E + F = 2", size=32, color=ROYAL, align="center", highlight=HL_YELLOW, gap=12)

        c2.text("Floating-Horizon Surface", size=24, color=TEAL, align="center", gap=10)
        c2.paper3d(
            lambda cx, cy, bw, bh: horizon_surface_items(
                lambda x, y: 0.72 * math.cos(math.hypot(x, y) * 1.45) * math.exp(-0.22 * (x * x + y * y)),
                Camera25D(cx=cx, cy=cy + 36, scale=125.0, yaw_deg=-34.0, pitch_deg=28.0),
                x_range=(-2.2, 2.2),
                y_range=(-2.2, 2.2),
                n_slices=20,
                n_samples=52,
                ink_color=TEAL,
                seed=27,
            ),
            height=470,
            gap=14,
        )
        c2.math(r"z = \cos(r) \cdot e^{-0.22 r^2}", size=30, color=TEAL, align="center", highlight=HL_BLUE, gap=12)

    story = Storyboard(
        [
            nb1,
            Transition.PAPER_SLIDE(duration_s=0.65, direction="left"),
            nb2,
        ],
        width=1920,
        height=1080,
        fps=30,
    )
    story.entries[0].glyph_px_per_sec = 900.0
    story.entries[0].hold_end_s = 0.8
    story.entries[1].glyph_px_per_sec = 950.0
    story.entries[1].hold_end_s = 1.2
    return nb1, nb2, story


def main() -> None:
    out_dir = Path("/working_dir/c_612736c257c16caa/artifacts/file_generation/ttl=63d/output")
    tmp_dir = Path("/working_dir/c_612736c257c16caa/artifacts/file_generation/ttl=63d/intermediate")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    nb1, nb2, story = build_showcase()

    # Export keyframe PNGs for visual QA
    nb1.render_png(tmp_dir / "v06_s1_page1.png", norm_t=1.0, page=0)
    nb1.render_png(tmp_dir / "v06_s1_page2.png", norm_t=1.0, page=1)
    nb2.render_png(tmp_dir / "v06_s2_paper3d.png", norm_t=1.0, page=0)

    mp4_path = out_dir / "inkflow_v06_showcase.mp4"
    t0 = time.perf_counter()
    story.render_mp4(mp4_path, fps=30, crf=18)
    dt = time.perf_counter() - t0
    size_mb = mp4_path.stat().st_size / (1024 * 1024)
    print(f"Rendered {mp4_path} ({size_mb:.2f} MB) in {dt:.2f}s")


if __name__ == "__main__":
    main()
