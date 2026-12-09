"""InkFlow v0.5 — 2.5D Paper-Illusion Engine 1080p Scrolling Showcase (MP4).

Demonstrates all 6 tactile 2D-paper-illusion-of-3D techniques rendered stroke-by-stroke
by the standalone C11 Tile+SDF native renderer (zero OpenGL void):
  Page 1: Codex Cross-Hatched Cube + Compass Turntable | Floating-Horizon Wave | 3D Cyclohexane Chair
  Page 2: Layered Vellum Slices | Origami Pop-Up Vector Basis | Recessed Cutout Gravity Aperture
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from inkflow import (
    CRIMSON,
    HL_BLUE,
    HL_GREEN,
    HL_YELLOW,
    INK,
    ROYAL,
    TEAL,
    Camera25D,
    IncrementalWhiteboardScene,
    build_mathjax_strokes,
    compass_turntable_strokes,
    create_notebook_paper_native,
    cube_mesh,
    cyclohexane_chair_atoms_bonds,
    depth_aperture_items,
    hand_underline_strokes,
    horizon_surface_items,
    measure_mathjax_bbox,
    origami_popup_basis_items,
    polyhedron_items,
    schedule_by_speed,
    vellum_slice_items,
    wedge_dash_molecule_items,
)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def build_showcase_scene(W: int = 1920, H: int = 2160):
    paper = create_notebook_paper_native(W, H, ruled=True, seed=42)

    # --- PAGE 1 (y: 0 .. 1080) ---
    t1, t1_w, _ = build_mathjax_strokes(
        r"\color{royal}{InkFlow\ 2.5D:\ Paper-Illusion\ Engine}", x=140, y=72, size=42, color=ROYAL
    )
    t1_ul = hand_underline_strokes(140, 140 + t1_w, 126, color=CRIMSON, double=True)

    # Panel 1A: Codex Cube on Compass Turntable (left)
    lbl_1a, _, _ = build_mathjax_strokes(r"\color{ink}{1.\ Codex\ Cube\ \&\ Hatching}", x=150, y=195, size=24, color=INK)
    cam_cube = Camera25D(cx=385, cy=560, scale=132, yaw_deg=34, pitch_deg=24)
    verts, faces = cube_mesh(0.88)
    turn_strokes = compass_turntable_strokes(385, 705, rx=185, ry=64, seed=3)
    cube_items = polyhedron_items(verts, faces, cam_cube, wash_color=HL_YELLOW, seed=5)
    cap_1a, _, _ = build_mathjax_strokes(r"\color{sepia}{w(z)\ +\ dashed\ back-edges}", x=190, y=855, size=20, color=INK)

    # Panel 1B: Floating-Horizon 3D Wave Surface (center)
    lbl_1b, _, _ = build_mathjax_strokes(r"\color{ink}{2.\ Floating-Horizon\ Surface}", x=760, y=195, size=24, color=INK)
    cam_surf = Camera25D(cx=985, cy=555, scale=96, yaw_deg=26, pitch_deg=28)
    surf_items = horizon_surface_items(
        lambda x, y: 1.15 * math.sin(math.hypot(x, y) * 1.55) * math.exp(-0.16 * (x * x + y * y)),
        cam_surf,
        x_range=(-2.2, 2.2),
        y_range=(-2.2, 2.2),
        n_slices=16,
        n_samples=40,
        seed=11,
    )
    cap_1b, _, _ = build_mathjax_strokes(r"z = \frac{\sin(r)}{r}\,e^{-0.16 r^2}", x=835, y=848, size=23, color=TEAL)

    # Panel 1C: 3D Cyclohexane Chair Wedge-Dash + Paper Halos (right)
    lbl_1c, _, _ = build_mathjax_strokes(r"\color{ink}{3.\ Wedge-Dash\ \&\ Halos}", x=1365, y=195, size=24, color=INK)
    cam_mol = Camera25D(cx=1575, cy=555, scale=135, yaw_deg=22, pitch_deg=20)
    atoms, bonds = cyclohexane_chair_atoms_bonds()
    mol_items = wedge_dash_molecule_items(atoms, bonds, cam_mol, halo_px=5.5, seed=19)
    cap_1c, _, _ = build_mathjax_strokes(r"\color{royal}{Chair\ C_6H_{12}\ (paper\ knockout)}", x=1360, y=855, size=20, color=ROYAL)

    # --- PAGE 2 (y: 1080 .. 2160) ---
    y2 = 1080
    t2, t2_w, _ = build_mathjax_strokes(
        r"\color{royal}{Paper\ Engineering:\ Vellum,\ Origami\ \&\ Apertures}", x=140, y=y2 + 72, size=40, color=ROYAL
    )
    t2_ul = hand_underline_strokes(140, 140 + t2_w, y2 + 126, color=CRIMSON, double=True)

    # Panel 2A: Layered Vellum Tracing-Paper Slices (left)
    lbl_2a, _, _ = build_mathjax_strokes(r"\color{ink}{4.\ Layered\ Vellum\ Slices}", x=155, y=y2 + 195, size=24, color=INK)
    cam_vel = Camera25D(cx=385, cy=y2 + 575, scale=125, yaw_deg=38, pitch_deg=26)
    vel_items = vellum_slice_items(cam_vel, z_levels=(-1.05, 0.0, 1.05), half_size=1.22, seed=23)
    cap_2a, _, _ = build_mathjax_strokes(r"\color{royal}{z = -1,\,0,\,+1\ alignment\ pins}", x=190, y=y2 + 865, size=20, color=ROYAL)

    # Panel 2B: Origami Pop-Up Vector Basis (center)
    lbl_2b, _, _ = build_mathjax_strokes(r"\color{ink}{5.\ Origami\ Pop-Up\ Basis}", x=775, y=y2 + 195, size=24, color=INK)
    ori_items = origami_popup_basis_items(985, y2 + 640, size=185, fold_deg=68.0, seed=29)
    cap_2b, _, _ = build_mathjax_strokes(r"\color{teal}{e_3 = e_1 \times e_2\ (hinged\ crease)}", x=825, y=y2 + 865, size=21, color=TEAL)

    # Panel 2C: Recessed Cutout Depth Aperture (right)
    lbl_2c, _, _ = build_mathjax_strokes(r"\color{ink}{6.\ Cutout\ Depth\ Aperture}", x=1365, y=y2 + 195, size=24, color=INK)
    apt_items = depth_aperture_items(1575, y2 + 565, rx=195, ry=128, depth_px=36.0, seed=37)
    cap_2c, _, _ = build_mathjax_strokes(r"\color{crimson}{Recessed\ complex\ pole\ sink}", x=1380, y=y2 + 865, size=20, color=CRIMSON)

    page1_items = (
        [("strokes", t1, 1.2), ("strokes", t1_ul, 0.35)]
        + [("strokes", lbl_1a, 0.5), ("strokes", turn_strokes, 0.8)]
        + cube_items
        + [("strokes", cap_1a, 0.45)]
        + [("strokes", lbl_1b, 0.5)]
        + surf_items
        + [("strokes", cap_1b, 0.5)]
        + [("strokes", lbl_1c, 0.5)]
        + mol_items
        + [("strokes", cap_1c, 0.45)]
    )

    page2_items = (
        [("strokes", t2, 1.2), ("strokes", t2_ul, 0.35)]
        + [("strokes", lbl_2a, 0.5)]
        + vel_items
        + [("strokes", cap_2a, 0.45)]
        + [("strokes", lbl_2b, 0.5)]
        + ori_items
        + [("strokes", cap_2b, 0.45)]
        + [("strokes", lbl_2c, 0.5)]
        + apt_items
        + [("strokes", cap_2c, 0.45)]
    )

    s1, d1 = schedule_by_speed(page1_items, glyph_px_per_sec=1200.0, poly_sec=0.14, gap_sec=0.04, t_start=0.01, t_end=0.48)
    s2, d2 = schedule_by_speed(page2_items, glyph_px_per_sec=1200.0, poly_sec=0.14, gap_sec=0.04, t_start=0.53, t_end=0.97)
    total_s = max(16.0, min(28.0, (d1 + d2) * 0.5))
    return IncrementalWhiteboardScene(paper, s1 + s2, W=W, H=H, viewport_h=1080, backend="native"), total_s


def main() -> None:
    out_mp4 = Path("/working_dir/c_612736c257c16caa/artifacts/file_generation/ttl=63d/output/inkflow_paper3d_showcase.mp4")
    t0 = time.perf_counter()
    scene, total_s = build_showcase_scene()

    # Smooth camera glide from Page 1 (y=0) to Page 2 (y=1080) between t=0.47 and t=0.53
    offset_fn = lambda t: 1080.0 * smoothstep(0.48, 0.53, t)

    # Save visual QA keyframes first
    scene.render_png("/tmp/paper3d_qa_page1.png", norm_t=0.48, offset_y=0.0)
    scene.render_png("/tmp/paper3d_qa_page2.png", norm_t=1.0, offset_y=1080.0)

    # Render full 1080p 30fps MP4 (12s draw + 1.5s hold)
    scene.render_mp4(
        out_mp4,
        fps=30,
        duration_s=total_s,
        speed=1.0,
        hold_end_s=1.5,
        crf=19,
        offset_y_fn=offset_fn,
    )
    dt = time.perf_counter() - t0
    print(f"Duration={total_s:.1f}s | Rendered {out_mp4} ({out_mp4.stat().st_size / 1024:.1f} KB) in {dt:.2f} s using backend={scene.backend}")


if __name__ == "__main__":
    main()
