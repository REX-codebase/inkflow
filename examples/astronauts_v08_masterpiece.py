"""InkFlow v0.8.0 4-minute narrated masterpiece remake of 'Why Astronauts Float (It's Not Zero Gravity!)'."""

from __future__ import annotations

import math
import time
import wave
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

from inkflow import (
    CRIMSON,
    GOLD,
    HL_BLUE,
    HL_GREEN,
    HL_PINK,
    HL_YELLOW,
    INK,
    ROYAL,
    SEPIA,
    TEAL,
    Camera25D,
    IncrementalWhiteboardScene,
    Storyboard,
    Transition,
    add_hand_wobble,
    build_actor_items,
    build_handwriting_strokes,
    build_mathjax_strokes,
    build_sticky_note_items,
    compass_turntable_strokes,
    create_notebook_paper_native,
    curved_arrow_strokes,
    depth_aperture_items,
    fast_pass_mesh_items,
    hand_box_strokes,
    hand_line_stroke,
    hand_underline_strokes,
    horizon_surface_items,
    measure_line_width,
    measure_mathjax_bbox,
    schedule_sequential,
)

W, H = 1920, 1080


def _wav_dur(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(max(1, wf.getframerate()))


def _header(title: str, subtitle: str, seed: int = 1) -> List[Tuple[str, Any, float]]:
    """Guaranteed uncropped full-width header inside safe margins (y=46..135)."""
    st = build_handwriting_strokes(title, x=96.0, y=46.0, size=48.0, color=ROYAL, width=3.4, seed=seed)
    tw = measure_line_width(title, size=48.0)
    st.extend(hand_underline_strokes(96.0, 96.0 + tw, 102.0, color=ROYAL, width=2.6, double=True, seed=seed + 1))
    st.extend(build_handwriting_strokes(subtitle, x=96.0, y=114.0, size=24.0, color=SEPIA, width=2.0, seed=seed + 2))
    return [("strokes", st, 4.0)]


def _padded_math(expr: str, x: float, y: float, size: float, hl_color: Tuple[float, float, float], ink_color=INK, seed: int = 10) -> List[Tuple[str, Any, float]]:
    """Auto-padded MathJax equation with generous highlight box (fixes cramped fractions)."""
    bb = measure_mathjax_bbox(expr, size=size)
    st, _, _ = build_mathjax_strokes(expr, x=x, y=y, size=size, color=ink_color, width=max(2.2, size * 0.082), seed=seed)
    pad_x, pad_y = 18.0, 14.0
    hl = (x - pad_x, bb.y_mid(y), bb.width + 2.0 * pad_x, bb.height + 2.0 * pad_y, hl_color, seed)
    return [("hl", hl, 1.8), ("strokes", st, 5.5)]


def _text_block(lines: List[str], x: float, y: float, size: float = 27.0, color=INK, line_gap: float = 40.0, seed: int = 20) -> Tuple[str, Any, float]:
    st = []
    for i, ln in enumerate(lines):
        st.extend(build_handwriting_strokes(ln, x=x, y=y + i * line_gap, size=size, color=color, width=max(2.0, size * 0.08), seed=seed + i * 7))
    return ("strokes", st, max(2.5, len(lines) * 2.2))


def build_scene_1() -> List[Tuple[str, Any, float]]:
    """Scene 1 (~59s): The Zero-Gravity Myth vs 89% Reality."""
    items: List[Tuple[str, Any, float]] = []
    items.extend(_header("1. Why Astronauts Float (It's Not Zero Gravity!)", "Earth's gravity doesn't turn off in space — let's check the numbers.", seed=10))

    # Myth vs Reality
    items.append(_text_block(["X  Myth: Space has zero gravity."], x=104.0, y=195.0, size=31.0, color=CRIMSON, seed=20))
    items.append(_text_block(["-> Reality: Gravity at the ISS (400 km up) is STILL 89%!"], x=104.0, y=248.0, size=31.0, color=TEAL, seed=30))

    # Surface gravity equation (auto-padded)
    items.append(_text_block(["At Earth's surface (R = 6,371 km):"], x=104.0, y=335.0, size=27.0, color=INK, seed=40))
    items.extend(_padded_math(r"g_0 = \frac{GM}{R^2} \approx 9.8\text{ m/s}^2", x=126.0, y=405.0, size=38.0, hl_color=HL_BLUE, seed=45))

    # ISS gravity equation (auto-padded)
    items.append(_text_block(["At ISS orbit (h = 400 km, only 6% farther):"], x=104.0, y=540.0, size=27.0, color=INK, seed=50))
    items.extend(_padded_math(r"g_{\text{ISS}} = \frac{GM}{(R+h)^2} \approx 8.7\text{ m/s}^2 \;\; (89\%\;g_0)", x=126.0, y=610.0, size=36.0, hl_color=HL_PINK, seed=55))

    # Right-side visual: Earth scale arc + ISS tiny altitude + Confused StoryCast actor!
    cx, cy, r_earth = 1430.0, 620.0, 220.0
    ang = np.linspace(0.0, 2.0 * math.pi, 48)
    earth_pts = [(float(cx + r_earth * math.cos(a)), float(cy + r_earth * math.sin(a))) for a in ang]
    iss_r = r_earth * 1.12
    iss_orbit = [(float(cx + iss_r * math.cos(a)), float(cy + iss_r * math.sin(a))) for a in ang]
    items.append(("poly", {"pts": earth_pts, "color": (0.76, 0.88, 0.96), "alpha": 0.85, "mode": "alpha_over"}, 1.5))
    diag_st = [
        {"pts": add_hand_wobble(earth_pts + [earth_pts[0]], amp=1.3, seed=61), "color": ROYAL, "width": 3.0},
        {"pts": add_hand_wobble(iss_orbit + [iss_orbit[0]], amp=1.0, seed=62), "color": CRIMSON, "width": 2.2},
        {"pts": [(cx, cy), (cx + r_earth, cy)], "color": SEPIA, "width": 2.2},
    ]
    diag_st.extend(build_handwriting_strokes("Earth", x=cx - 42.0, y=cy + 20.0, size=30.0, color=ROYAL, width=2.4, seed=63))
    diag_st.extend(build_handwriting_strokes("R = 6,371 km", x=cx + 26.0, y=cy - 34.0, size=22.0, color=SEPIA, width=1.9, seed=64))
    diag_st.extend(build_handwriting_strokes("ISS (h = 400 km)", x=cx - 95.0, y=cy - iss_r - 36.0, size=25.0, color=CRIMSON, width=2.2, seed=65))
    items.append(("strokes", diag_st, 6.0))

    # Confused StoryCast actor reacting to 89% gravity!
    for k, p in build_actor_items("confused", cx=1260.0, cy=275.0, size=145.0, speech="Wait... 89% gravity?!", seed=77):
        items.append((k, p, 3.5 if k == "strokes" else 0.8))

    # Bottom teaser question
    items.append(_text_block(["So if Earth still pulls at 89% strength...", "Why do astronauts float effortlessly?"], x=104.0, y=795.0, size=31.0, color=ROYAL, line_gap=44.0, seed=85))
    return items


def build_scene_2() -> List[Tuple[str, Any, float]]:
    """Scene 2 (~62s): Newton's Cannonball & Falling Around Earth."""
    items: List[Tuple[str, Any, float]] = []
    items.extend(_header("2. Newton's Cannonball: Falling Forever", "Fire sideways fast enough, and the ground curves away beneath you.", seed=110))

    # Left-side large Newton's Cannonball diagram
    cx, cy, r_e = 540.0, 610.0, 215.0
    ang = np.linspace(0.0, 2.0 * math.pi, 52)
    earth_pts = [(float(cx + r_e * math.cos(a)), float(cy + r_e * math.sin(a))) for a in ang]
    items.append(("poly", {"pts": earth_pts, "color": (0.76, 0.88, 0.96), "alpha": 0.88, "mode": "alpha_over"}, 1.8))

    # Mountain peak at top of Earth
    peak = [(cx - 24.0, cy - r_e + 4.0), (cx, cy - r_e - 42.0), (cx + 24.0, cy - r_e + 4.0)]
    base_st = [
        {"pts": add_hand_wobble(earth_pts + [earth_pts[0]], amp=1.4, seed=120), "color": ROYAL, "width": 3.0},
        {"pts": peak, "color": SEPIA, "width": 3.0},
    ]
    base_st.extend(build_handwriting_strokes("Earth", x=cx - 42.0, y=cy - 14.0, size=32.0, color=ROYAL, width=2.5, seed=121))
    items.append(("strokes", base_st, 4.5))

    # Path A: Too slow (crashes into Earth)
    t_a = np.linspace(0.0, 1.0, 24)
    path_a = [(float(cx + 150.0 * t), float(cy - r_e - 42.0 + 135.0 * t * t)) for t in t_a]
    st_a = [{"pts": add_hand_wobble(path_a, amp=1.0, seed=122), "color": CRIMSON, "width": 2.8}]
    st_a.extend(build_handwriting_strokes("too slow -> crash", x=cx + 158.0, y=cy - r_e + 62.0, size=24.0, color=CRIMSON, width=2.0, seed=123))
    items.append(("strokes", st_a, 4.5))

    # Path B: Just right (circular orbit!)
    r_orb = r_e + 42.0
    ang_b = np.linspace(-math.pi / 2.0, 1.5 * math.pi, 64)
    path_b = [(float(cx + r_orb * math.cos(a)), float(cy + r_orb * math.sin(a))) for a in ang_b]
    st_b = [{"pts": add_hand_wobble(path_b, amp=1.1, seed=124), "color": TEAL, "width": 3.4}]
    st_b.extend(build_handwriting_strokes("circular orbit (falls forever!)", x=cx - 175.0, y=cy + r_orb + 26.0, size=25.0, color=TEAL, width=2.2, seed=125))
    items.append(("strokes", st_b, 6.0))

    # Right column: Orbital velocity math + Earth curvature intuition + Sticky Note!
    items.append(_text_block(["Exact sideways speed to match Earth's curve:"], x=1020.0, y=225.0, size=28.0, color=INK, seed=130))
    items.extend(_padded_math(r"v_{\text{orb}} = \sqrt{\frac{GM}{r}} \approx 7.66\text{ km/s}", x=1045.0, y=300.0, size=40.0, hl_color=HL_YELLOW, seed=135))
    items.append(_text_block(["That's ~27,600 km/h — Mach 22!"], x=1045.0, y=418.0, size=26.0, color=SEPIA, seed=138))

    items.append(_text_block([
        "Earth's Curve Geometry:",
        "• Every 8 km forward, Earth curves down 5 m",
        "• Gravity pulls the ISS down 5 m in that time",
        "-> It keeps falling, and keeps missing Earth!",
    ], x=1020.0, y=500.0, size=27.0, color=INK, line_gap=42.0, seed=140))

    # Tilted yellow sticky note punchline
    for k, p in build_sticky_note_items(
        "Orbit = falling sideways so fast you keep missing the planet!",
        cx=1380.0,
        cy=835.0,
        width=470.0,
        angle_deg=-2.5,
        text_size=24.0,
        seed=150,
    ):
        items.append((k, p, 4.5 if k == "strokes" else 1.2))
    return items


def build_scene_3() -> List[Tuple[str, Any, float]]:
    """Scene 3 (~61s): 2.5D Recessed Gravity Well (with Fast-Pass Paper3D!) + 3 Launch Thresholds."""
    items: List[Tuple[str, Any, float]] = []
    items.extend(_header("3. Cutting a Gravity Well Into the Paper", "Earth's mass bends gravitational potential into a funnel — speed sets your fate.", seed=210))

    # Left side: 2.5D Recessed Gravity Funnel with SPEC-04 Fast-Pass mesh acceleration!
    raw_well = depth_aperture_items(540.0, 535.0, rx=225.0, ry=135.0, depth_px=42.0, seed=215)
    items.extend(fast_pass_mesh_items(raw_well, mesh_speedup=4.0))
    turntable = compass_turntable_strokes(540.0, 565.0, rx=320.0, ry=118.0, seed=218)
    items.append(("strokes", turntable, 2.5))
    items.extend(_padded_math(r"\Phi(r) = -\frac{GM}{r}", x=420.0, y=835.0, size=36.0, hl_color=HL_YELLOW, seed=222))

    # Right column: Three Launch Speed Thresholds with clean breathing room
    items.append(_text_block(["Three Launch Speed Thresholds:"], x=1040.0, y=200.0, size=32.0, color=ROYAL, seed=230))

    items.append(_text_block(["1. Sub-Orbital Crash"], x=1040.0, y=275.0, size=29.0, color=CRIMSON, seed=232))
    items.extend(_padded_math(r"v < v_{\text{orb}} \Rightarrow \text{spirals into Earth}", x=1065.0, y=332.0, size=29.0, hl_color=HL_PINK, ink_color=CRIMSON, seed=234))

    items.append(_text_block(["2. Circular Orbit (Permanent Free-Fall)"], x=1040.0, y=455.0, size=29.0, color=TEAL, seed=236))
    items.extend(_padded_math(r"v = v_{\text{orb}} = \sqrt{\frac{GM}{r}} \approx 7.66\text{ km/s}", x=1065.0, y=518.0, size=30.0, hl_color=HL_GREEN, ink_color=TEAL, seed=238))
    items.append(_text_block(["Rides a constant-depth contour around the well."], x=1065.0, y=612.0, size=24.0, color=SEPIA, seed=240))

    items.append(_text_block(["3. Escape Velocity"], x=1040.0, y=695.0, size=29.0, color=ROYAL, seed=242))
    items.extend(_padded_math(r"v_{\text{esc}} = \sqrt{2}\,v_{\text{orb}} \approx 11.2\text{ km/s}", x=1065.0, y=755.0, size=31.0, hl_color=HL_BLUE, ink_color=ROYAL, seed=244))
    items.append(_text_block(["Kinetic energy overcomes the entire well (E >= 0)."], x=1065.0, y=840.0, size=24.0, color=SEPIA, seed=246))
    return items


def build_scene_4() -> List[Tuple[str, Any, float]]:
    """Scene 4 (~59s): Why Orbits Stay Trapped — Effective Potential Valley + Eureka Finale."""
    items: List[Tuple[str, Any, float]] = []
    items.extend(_header("4. Why Orbits Stay Trapped (The Stable Valley)", "Gravity pulls inward, angular momentum pushes outward — locking a stable valley.", seed=310))

    # Effective potential formula (generous padding)
    items.extend(_padded_math(r"U_{\text{eff}}(r) = -\frac{GMm}{r} + \frac{L^2}{2mr^2}", x=120.0, y=215.0, size=36.0, hl_color=HL_YELLOW, seed=315))

    # Left side: 2.5D Floating Horizon Surface with Fast-Pass Paper3D!
    cam = Camera25D(cx=540.0, cy=615.0, scale=145.0, yaw_deg=36.0, pitch_deg=24.0)

    def _u_eff(x: float, z: float) -> float:
        r = max(0.38, (x + 2.2) * 0.55)
        l_term = 0.52 * (1.0 + 0.18 * z)
        return max(-1.3, min(1.85, -1.6 / r + l_term / (r * r)))

    raw_surf = horizon_surface_items(_u_eff, cam, seed=320)
    items.extend(fast_pass_mesh_items(raw_surf, mesh_speedup=4.0))

    ann_st = []
    ann_st.extend(build_handwriting_strokes("centrifugal wall", x=215.0, y=385.0, size=24.0, color=CRIMSON, width=2.0, seed=322))
    ann_st.extend(build_handwriting_strokes("stable valley (r0)", x=455.0, y=478.0, size=25.0, color=TEAL, width=2.2, seed=324))
    ann_st.extend(curved_arrow_strokes((535.0, 512.0), (492.0, 635.0), bend=0.22, color=TEAL, width=2.6, seed=325))
    items.append(("strokes", ann_st, 4.0))

    # Right column: Two Competing Terms + Stable Minimum + Eureka Actor
    items.append(_text_block(["Two Competing Forces:"], x=1040.0, y=205.0, size=31.0, color=ROYAL, seed=330))
    items.extend(_padded_math(r"-\frac{GMm}{r} \;\; \text{(inward gravity pull)}", x=1065.0, y=280.0, size=29.0, hl_color=HL_BLUE, ink_color=ROYAL, seed=332))
    items.extend(_padded_math(r"+\frac{L^2}{2mr^2} \;\; \text{(centrifugal barrier)}", x=1065.0, y=395.0, size=29.0, hl_color=HL_PINK, ink_color=CRIMSON, seed=334))

    items.append(_text_block(["Stable Circular Orbit Minimum:"], x=1040.0, y=520.0, size=29.0, color=TEAL, seed=336))
    items.extend(_padded_math(r"\frac{dU_{\text{eff}}}{dr} = 0 \;\Rightarrow\; r_0 = \frac{L^2}{GMm^2}", x=1065.0, y=590.0, size=32.0, hl_color=HL_GREEN, ink_color=TEAL, seed=338))

    # Eureka actor celebrating the punchline!
    for k, p in build_actor_items("eureka", cx=1210.0, cy=815.0, size=145.0, speech="Ship & crew fall together!", seed=345):
        items.append((k, p, 4.0 if k == "strokes" else 0.8))

    # Clean bottom takeaway banner
    take_txt = "Takeaway: Not zero gravity — permanent, effortless free-fall!"
    tw = measure_line_width(take_txt, size=29.0)
    tx = 110.0
    ty = 930.0
    items.append(("hl", (tx - 16.0, ty + 14.0, tw + 32.0, 50.0, HL_GREEN, 355), 1.6))
    items.append(("strokes", build_handwriting_strokes(take_txt, x=tx, y=ty, size=29.0, color=INK, width=2.4, seed=356), 4.0))
    return items


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Render the 4-minute InkFlow v0.8.0 astronaut explainer.")
    parser.add_argument("--audio-dir", type=Path, default=None, help="Directory with scene_01..04.wav narration clips.")
    parser.add_argument("--out", type=Path, default=Path("output/inkflow_v08_why_astronauts_float_4min.mp4"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    paper = create_notebook_paper_native(W, H, seed=42)

    builders = [
        ("Scene1_Myth", build_scene_1(), "scene_01_rex.wav"),
        ("Scene2_Cannon", build_scene_2(), "scene_02_rex.wav"),
        ("Scene3_Well", build_scene_3(), "scene_03_rex.wav"),
        ("Scene4_Valley", build_scene_4(), "scene_04_rex.wav"),
    ]

    board = Storyboard(width=W, height=H, fps=30)
    total_audio_s = 0.0
    for idx, (name, raw_items, wav_name) in enumerate(builders):
        wav_path = (args.audio_dir / wav_name) if args.audio_dir else None
        has_audio = wav_path is not None and wav_path.exists()
        dur_s = _wav_dur(wav_path) if has_audio else 60.0
        total_audio_s += dur_s
        sched = schedule_sequential(raw_items, t_start=0.02, t_end=0.88)
        scene = IncrementalWhiteboardScene(paper, sched, W=W, H=H, backend="auto")
        board.add(
            scene,
            duration_s=dur_s,
            hold_end_s=0.6,
            audio_path=wav_path if has_audio else None,
            transition=Transition.PAPER_SLIDE(0.65) if idx < len(builders) - 1 else None,
        )

    board.render_mp4(args.out, crf=20)
    elapsed = time.perf_counter() - t0
    print(f"Rendered {args.out} ({args.out.stat().st_size / (1024*1024):.2f} MB, audio={total_audio_s:.1f}s) in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
