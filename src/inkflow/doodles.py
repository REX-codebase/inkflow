"""Single-stroke hand-drawn reaction doodles, distressed ink stamps, and roast/STEM primitives (v0.7.0)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from .geometry import _circle_pts, add_hand_wobble, catmull_rom_chain, hand_line_stroke
from .glyphs import build_handwriting_strokes, measure_line_width
from .palette import CRIMSON, GOLD, HL_YELLOW, INK, ORANGE, ROYAL, TEAL

Color = Tuple[float, float, float]
Point = Tuple[float, float]
StrokeDict = Dict[str, Any]
RawItem = Tuple[str, Any]


def _rot_pts(pts: List[Point], cx: float, cy: float, angle_deg: float) -> List[Point]:
    if abs(angle_deg) < 1e-6:
        return pts
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    out: List[Point] = []
    for px, py in pts:
        dx, dy = px - cx, py - cy
        out.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
    return out


def _arc_pts(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    a0_deg: float,
    a1_deg: float,
    steps: int = 18,
) -> List[Point]:
    out: List[Point] = []
    for k in range(steps + 1):
        a = math.radians(a0_deg + (a1_deg - a0_deg) * (k / steps))
        out.append((cx + math.cos(a) * rx, cy + math.sin(a) * ry))
    return out


def build_circle_loop_strokes(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: Color = CRIMSON,
    width: float = 3.0,
    seed: int = 11,
) -> List[StrokeDict]:
    """Hand-drawn single-stroke oval loop around a phrase bounding box with organic overlap."""
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    rx = max(18.0, 0.5 * (x1 - x0) + 14.0)
    ry = max(14.0, 0.5 * (y1 - y0) + 10.0)
    pts: List[Point] = []
    steps = 36
    # Slightly over-rotate past 360 deg like a quick hand-drawn loop
    for k in range(steps + 1):
        frac = k / steps
        ang = -0.35 + frac * (2.0 * math.pi + 0.42)
        spiral = 1.0 + 0.04 * (frac - 0.5)
        pts.append((cx + math.cos(ang) * rx * spiral, cy + math.sin(ang) * ry * spiral))
    return [{"pts": add_hand_wobble(pts, 1.3, seed), "color": color, "width": width}]


def build_rage_scribble_strokes(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: Color = CRIMSON,
    width: float = 3.2,
    passes: int = 3,
    seed: int = 23,
) -> List[StrokeDict]:
    """Frantic high-energy multi-pass crimson zig-zag cross-out across a roasted claim."""
    h = max(14.0, y1 - y0)
    w = max(24.0, x1 - x0)
    cy = 0.5 * (y0 + y1)
    strokes: List[StrokeDict] = []

    # Main rapid zig-zag scratch across the text
    n_zigs = max(8, int(w / 16.0))
    zig_pts: List[Point] = []
    for k in range(n_zigs + 1):
        frac = k / n_zigs
        px = x0 - 6.0 + (w + 12.0) * frac
        sign = -1.0 if (k % 2 == 0) else 1.0
        amp = h * (0.34 + 0.14 * math.sin(k * 1.9 + seed))
        zig_pts.append((px, cy + sign * amp))
    strokes.append({"pts": add_hand_wobble(zig_pts, 1.8, seed), "color": color, "width": width})

    # Additional angry horizontal slash passes
    for p_idx in range(1, max(1, passes)):
        y_off = (-0.18 if p_idx % 2 == 1 else 0.18) * h
        p0 = (x0 - 8.0, cy + y_off) if p_idx % 2 == 1 else (x1 + 8.0, cy + y_off)
        p1 = (x1 + 8.0, cy - y_off * 0.6) if p_idx % 2 == 1 else (x0 - 8.0, cy - y_off * 0.6)
        pts = [(p0[0] + (p1[0] - p0[0]) * k / 12, p0[1] + (p1[1] - p0[1]) * k / 12) for k in range(13)]
        strokes.append({"pts": add_hand_wobble(pts, 2.2, seed + p_idx * 19), "color": color, "width": width * 0.92})

    return strokes


def build_curly_brace_strokes(
    x: float,
    y0: float,
    y1: float,
    side: str = "right",
    color: Color = INK,
    width: float = 2.6,
    seed: int = 31,
) -> List[StrokeDict]:
    """Hand-drawn curly margin brace spanning [y0, y1] pointing right or left."""
    h = max(32.0, y1 - y0)
    ym = 0.5 * (y0 + y1)
    sgn = 1.0 if side == "right" else -1.0
    bw = min(22.0, max(12.0, h * 0.12))
    ctrl = [
        (x, y0),
        (x + sgn * bw * 0.55, y0 + h * 0.06),
        (x + sgn * bw * 0.52, ym - h * 0.09),
        (x + sgn * bw * 1.15, ym),
        (x + sgn * bw * 0.52, ym + h * 0.09),
        (x + sgn * bw * 0.55, y1 - h * 0.06),
        (x, y1),
    ]
    pts = catmull_rom_chain(ctrl, 5)
    return [{"pts": add_hand_wobble(pts, 0.55, seed), "color": color, "width": width}]


def build_stamp_strokes(
    label: str,
    cx: float,
    cy: float,
    angle_deg: float = -12.0,
    color: Color = CRIMSON,
    size: float = 34.0,
    splatter: bool = True,
    seed: int = 77,
) -> List[StrokeDict]:
    """Distressed hand-drawn double-border tilted rubber ink stamp (e.g. CAP, COOKED, COPE)."""
    text_u = label.upper()
    tw = measure_line_width(text_u, size=size)
    pad_x = max(18.0, size * 0.58)
    pad_y = max(12.0, size * 0.36)
    hw = tw * 0.5 + pad_x
    hh = size * 0.5 + pad_y

    strokes: List[StrokeDict] = []

    # Outer and inner double-border stamp frame
    for border_idx, (inset, bw) in enumerate([(0.0, 3.6), (6.0, 1.9)]):
        bx0, by0 = cx - hw + inset, cy - hh + inset
        bx1, by1 = cx + hw - inset, cy + hh - inset
        corners = [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1), (bx0, by0)]
        for ei, (p0, p1) in enumerate(zip(corners[:-1], corners[1:])):
            raw = [(p0[0] + (p1[0] - p0[0]) * k / 10, p0[1] + (p1[1] - p0[1]) * k / 10) for k in range(11)]
            rot = _rot_pts(raw, cx, cy, angle_deg)
            strokes.append({"pts": add_hand_wobble(rot, 0.7, seed + border_idx * 17 + ei), "color": color, "width": bw})

    # Bold centered uppercase stamp lettering rotated to match frame
    raw_letters = build_handwriting_strokes(
        text_u,
        x=cx - tw * 0.5,
        y=cy - size * 0.5,
        size=size,
        slant=0.0,
        seed=seed + 5,
        color=color,
        width=max(2.6, size * 0.105),
        as_dicts=True,
    )
    for st in raw_letters:
        strokes.append({"pts": _rot_pts(st["pts"], cx, cy, angle_deg), "color": color, "width": st["width"]})

    # Radiating impact ink splatter ticks around the stamp corners
    if splatter:
        for k in range(8):
            ang = math.radians(k * 45.0 + 18.0 + (seed % 17))
            r0 = math.hypot(hw, hh) * 0.98
            r1 = r0 + 10.0 + (k % 3) * 7.0
            p0 = (cx + math.cos(ang) * r0, cy + math.sin(ang) * r0)
            p1 = (cx + math.cos(ang) * r1, cy + math.sin(ang) * r1)
            strokes.append({"pts": [p0, p1], "color": color, "width": 2.0})

    return strokes


def build_sticky_note_items(
    text: str,
    cx: float,
    cy: float,
    width: float = 260.0,
    angle_deg: float = -4.0,
    ink_color: Color = INK,
    paper_color: Color = (0.99, 0.93, 0.55),
    text_size: float = 22.0,
    seed: int = 41,
) -> List[RawItem]:
    """Tilted yellow hand-drawn sticky note (multiply wash + outline + handwritten lines)."""
    words = text.split()
    lines: List[str] = []
    cur = ""
    max_tw = width - 34.0
    for w in words:
        cand = w if not cur else f"{cur} {w}"
        if cur and measure_line_width(cand, size=text_size) > max_tw:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    if not lines:
        lines = [""]

    line_h = text_size * 1.36
    h = max(92.0, len(lines) * line_h + 34.0)
    hw, hh = width * 0.5, h * 0.5
    fold = 18.0

    # Folded-corner polygon fill (multiply blend onto rag paper)
    poly_pts = _rot_pts(
        [
            (cx - hw, cy - hh),
            (cx + hw, cy - hh),
            (cx + hw, cy + hh - fold),
            (cx + hw - fold, cy + hh),
            (cx - hw, cy + hh),
        ],
        cx,
        cy,
        angle_deg,
    )
    # 1. Hand-drawn border + folded corner crease (drawn BEFORE paper wash)
    border_strokes: List[StrokeDict] = []
    loop = poly_pts + [poly_pts[0]]
    for ei, (p0, p1) in enumerate(zip(loop[:-1], loop[1:])):
        seg = [(p0[0] + (p1[0] - p0[0]) * k / 8, p0[1] + (p1[1] - p0[1]) * k / 8) for k in range(9)]
        border_strokes.append(
            {"pts": add_hand_wobble(seg, 0.55, seed + ei), "color": (0.45, 0.38, 0.16), "width": 1.8, "role": "outline"}
        )
    crease = _rot_pts(
        [(cx + hw - fold, cy + hh), (cx + hw - fold, cy + hh - fold), (cx + hw, cy + hh - fold)],
        cx,
        cy,
        angle_deg,
    )
    border_strokes.append(
        {"pts": add_hand_wobble(crease, 0.4, seed + 9), "color": (0.45, 0.38, 0.16), "width": 1.5, "role": "outline"}
    )

    items: List[RawItem] = [
        ("strokes", border_strokes),
        # 2. Tinted paper multiply wash swept inside the border
        ("poly", {"pts": poly_pts, "color": paper_color, "alpha": 0.92, "mode": "multiply", "role": "wash"}),
    ]

    # 3. Handwritten note lines inside the sticky note (separate text stage)
    text_strokes: List[StrokeDict] = []
    y_start = cy - 0.5 * (len(lines) * line_h) + 4.0
    for li, ln in enumerate(lines):
        lw = measure_line_width(ln, size=text_size)
        lx = cx - lw * 0.5
        ly = y_start + li * line_h
        st_list = build_handwriting_strokes(
            ln, x=lx, y=ly, size=text_size, color=ink_color, width=max(1.8, text_size * 0.085), seed=seed + 20 + li * 7
        )
        for st in st_list:
            text_strokes.append(
                {"pts": _rot_pts(st["pts"], cx, cy, angle_deg), "color": ink_color, "width": st["width"], "role": "text"}
            )

    if text_strokes:
        items.append(("strokes", text_strokes))
    return items


def build_doodle_strokes(
    kind: str,
    cx: float,
    cy: float,
    size: float = 120.0,
    color: Color = INK,
    accent: Color = CRIMSON,
    width: float = 2.6,
    level: float = 0.96,
    label: Optional[str] = None,
    text: Optional[str] = None,
    seed: int = 55,
) -> List[StrokeDict]:
    """Build single-stroke hand-drawn reaction doodles for the Roast Engine (Spec 04).

    Supported ``kind`` values:
        ``"skull"``, ``"dumpster_fire"``, ``"clown"``, ``"bs_meter"``,
        ``"speech_bubble"``, ``"eyeroll"``.
    """
    k = kind.strip().lower()
    r = size * 0.5
    strokes: List[StrokeDict] = []

    if k == "skull":
        # Cranium dome + cheekbones + jaw
        cranium = _arc_pts(cx, cy - r * 0.16, r * 0.66, r * 0.62, 165, 375, 22)
        jaw = [
            cranium[-1],
            (cx + r * 0.44, cy + r * 0.36),
            (cx + r * 0.38, cy + r * 0.72),
            (cx - r * 0.38, cy + r * 0.72),
            (cx - r * 0.44, cy + r * 0.36),
            cranium[0],
        ]
        strokes.append({"pts": add_hand_wobble(cranium + jaw[1:], 0.85, seed), "color": color, "width": width})
        # Hollow deadpan eyes
        for side in (-1.0, 1.0):
            eye = _circle_pts(cx + side * r * 0.26, cy - r * 0.06, r * 0.16, 14)
            strokes.append({"pts": add_hand_wobble(eye, 0.5, seed + int(side * 3)), "color": color, "width": width})
            # Cross pupil
            strokes.append({"pts": [(cx + side * r * 0.26 - r * 0.07, cy - r * 0.06 - r * 0.07), (cx + side * r * 0.26 + r * 0.07, cy - r * 0.06 + r * 0.07)], "color": accent, "width": width * 0.85})
            strokes.append({"pts": [(cx + side * r * 0.26 + r * 0.07, cy - r * 0.06 - r * 0.07), (cx + side * r * 0.26 - r * 0.07, cy - r * 0.06 + r * 0.07)], "color": accent, "width": width * 0.85})
        # Nose cavity
        nose = [(cx, cy + r * 0.10), (cx - r * 0.08, cy + r * 0.28), (cx + r * 0.08, cy + r * 0.28), (cx, cy + r * 0.10)]
        strokes.append({"pts": add_hand_wobble(nose, 0.3, seed + 9), "color": color, "width": width * 0.85})
        # Gritting teeth line + vertical tooth ticks
        strokes.append({"pts": add_hand_wobble([(cx - r * 0.30, cy + r * 0.52), (cx + r * 0.30, cy + r * 0.52)], 0.35, seed + 12), "color": color, "width": width * 0.8})
        for tx in (-0.18, -0.06, 0.06, 0.18):
            strokes.append({"pts": [(cx + tx * r, cy + r * 0.42), (cx + tx * r, cy + r * 0.64)], "color": color, "width": width * 0.75})

    elif k == "dumpster_fire":
        # Tilted metal dumpster body
        bin_pts = [
            (cx - r * 0.72, cy - r * 0.04),
            (cx + r * 0.72, cy - r * 0.04),
            (cx + r * 0.58, cy + r * 0.74),
            (cx - r * 0.58, cy + r * 0.74),
            (cx - r * 0.72, cy - r * 0.04),
        ]
        strokes.append({"pts": add_hand_wobble(bin_pts, 0.9, seed), "color": color, "width": width})
        # Rim lip & vertical ribs
        strokes.append({"pts": add_hand_wobble([(cx - r * 0.82, cy - r * 0.04), (cx + r * 0.82, cy - r * 0.04)], 0.5, seed + 2), "color": color, "width": width * 1.15})
        for rx in (-0.30, 0.0, 0.30):
            strokes.append({"pts": add_hand_wobble([(cx + rx * r, cy + r * 0.08), (cx + rx * r * 0.86, cy + r * 0.64)], 0.4, seed + 5), "color": color, "width": width * 0.75})
        # Raging crimson & orange flames erupting out of the top
        outer_flame = catmull_rom_chain(
            [
                (cx - r * 0.52, cy - r * 0.06),
                (cx - r * 0.60, cy - r * 0.48),
                (cx - r * 0.30, cy - r * 0.36),
                (cx - r * 0.12, cy - r * 0.96),
                (cx + r * 0.14, cy - r * 0.46),
                (cx + r * 0.38, cy - r * 0.82),
                (cx + r * 0.58, cy - r * 0.38),
                (cx + r * 0.52, cy - r * 0.06),
            ],
            4,
        )
        strokes.append({"pts": add_hand_wobble(outer_flame, 0.7, seed + 11), "color": accent, "width": width * 1.05})
        inner_flame = catmull_rom_chain(
            [
                (cx - r * 0.26, cy - r * 0.08),
                (cx - r * 0.18, cy - r * 0.46),
                (cx + r * 0.02, cy - r * 0.26),
                (cx + r * 0.18, cy - r * 0.54),
                (cx + r * 0.28, cy - r * 0.08),
            ],
            4,
        )
        strokes.append({"pts": add_hand_wobble(inner_flame, 0.5, seed + 15), "color": ORANGE, "width": width * 0.9})

    elif k == "clown":
        # Round face + big crimson nose + wide grin + ruffled collar + side puffs
        face = _circle_pts(cx, cy - r * 0.06, r * 0.54, 24)
        strokes.append({"pts": add_hand_wobble(face, 0.75, seed), "color": color, "width": width})
        nose = _circle_pts(cx, cy - r * 0.02, r * 0.16, 14)
        strokes.append({"pts": add_hand_wobble(nose, 0.4, seed + 3), "color": accent, "width": width * 1.25})
        # Arched eyes
        for side in (-1.0, 1.0):
            eye = _arc_pts(cx + side * r * 0.22, cy - r * 0.22, r * 0.10, r * 0.10, 190, 350, 10)
            strokes.append({"pts": add_hand_wobble(eye, 0.3, seed + int(side * 4)), "color": color, "width": width})
        # Exaggerated grin
        grin = _arc_pts(cx, cy + r * 0.06, r * 0.32, r * 0.24, 15, 165, 14)
        strokes.append({"pts": add_hand_wobble(grin, 0.45, seed + 8), "color": accent, "width": width * 1.05})
        # Curly side hair puffs
        for side in (-1.0, 1.0):
            puff = _arc_pts(cx + side * r * 0.62, cy - r * 0.14, r * 0.22, r * 0.28, -80 if side > 0 else 100, 80 if side > 0 else 260, 14)
            strokes.append({"pts": add_hand_wobble(puff, 0.9, seed + int(side * 11)), "color": ROYAL, "width": width})
        # Ruffled collar waves
        collar = catmull_rom_chain(
            [
                (cx - r * 0.64, cy + r * 0.56),
                (cx - r * 0.40, cy + r * 0.76),
                (cx - r * 0.16, cy + r * 0.56),
                (cx + r * 0.0, cy + r * 0.80),
                (cx + r * 0.16, cy + r * 0.56),
                (cx + r * 0.40, cy + r * 0.76),
                (cx + r * 0.64, cy + r * 0.56),
            ],
            4,
        )
        strokes.append({"pts": add_hand_wobble(collar, 0.5, seed + 19), "color": color, "width": width * 0.9})

    elif k == "bs_meter":
        # Semicircular dial gauge with redline zone + slammed needle
        dial_y = cy + r * 0.26
        rad = r * 0.88
        arc = _arc_pts(cx, dial_y, rad, rad, 180, 360, 24)
        strokes.append({"pts": add_hand_wobble(arc, 0.7, seed), "color": color, "width": width * 1.1})
        # Baseline bar
        strokes.append({"pts": add_hand_wobble([(cx - rad * 1.04, dial_y), (cx + rad * 1.04, dial_y)], 0.5, seed + 2), "color": color, "width": width})
        # Redline arc (75%..100%)
        red_arc = _arc_pts(cx, dial_y, rad * 0.90, rad * 0.90, 315, 360, 10)
        strokes.append({"pts": add_hand_wobble(red_arc, 0.45, seed + 4), "color": accent, "width": width * 1.8})
        # Tick marks
        for ti in range(9):
            ang = math.radians(180.0 + ti * 22.5)
            p0 = (cx + math.cos(ang) * rad * 0.78, dial_y + math.sin(ang) * rad * 0.78)
            p1 = (cx + math.cos(ang) * rad * 0.98, dial_y + math.sin(ang) * rad * 0.98)
            tcol = accent if ti >= 6 else color
            strokes.append({"pts": [p0, p1], "color": tcol, "width": width * 0.8})
        # Slammed needle pointing to `level` (0.0 -> left, 1.0 -> right, >1.0 -> bent past redline!)
        lv = max(0.0, min(1.08, float(level)))
        n_ang = math.radians(180.0 + lv * 180.0)
        tip = (cx + math.cos(n_ang) * rad * 0.86, dial_y + math.sin(n_ang) * rad * 0.86)
        strokes.append({"pts": add_hand_wobble([(cx, dial_y), tip], 0.4, seed + 9), "color": accent, "width": width * 1.45})
        # Hub dot
        strokes.append({"pts": _circle_pts(cx, dial_y, r * 0.10, 10), "color": color, "width": width})
        # Label below gauge
        lbl = label if label is not None else f"BS METER: {int(round(lv * 100))}%"
        lsz = max(16.0, size * 0.16)
        lw = measure_line_width(lbl, size=lsz)
        strokes.extend(
            build_handwriting_strokes(
                lbl, x=cx - lw * 0.5, y=dial_y + r * 0.18, size=lsz, color=accent, width=max(1.8, lsz * 0.095), seed=seed + 13
            )
        )

    elif k == "eyeroll":
        # Two big cartoon eyes with pupils rolled straight to the top + flat unimpressed brows
        for side in (-1.0, 1.0):
            ex = cx + side * r * 0.44
            ey = cy + r * 0.06
            eye = _circle_pts(ex, ey, r * 0.34, 18)
            strokes.append({"pts": add_hand_wobble(eye, 0.55, seed + int(side * 3)), "color": color, "width": width})
            # Pupil rolled way up
            pupil = _circle_pts(ex + r * 0.04, ey - r * 0.18, r * 0.10, 10)
            strokes.append({"pts": add_hand_wobble(pupil, 0.3, seed + int(side * 7)), "color": color, "width": width * 1.4})
            # Flat unimpressed brow
            brow = [(ex - r * 0.34, ey - r * 0.46), (ex + r * 0.34, ey - r * 0.42)]
            strokes.append({"pts": add_hand_wobble(brow, 0.45, seed + int(side * 11)), "color": color, "width": width * 1.1})

    elif k == "speech_bubble":
        msg = text or label or "it's just a wrapper!"
        tsz = max(18.0, size * 0.19)
        tw = measure_line_width(msg, size=tsz)
        rx = max(r * 0.85, tw * 0.5 + 26.0)
        ry = max(r * 0.46, tsz * 1.15)
        # Oval bubble with bottom-left tail
        arc = _arc_pts(cx, cy, rx, ry, -210, 125, 28)
        tail = [
            arc[-1],
            (cx - rx * 0.78, cy + ry * 1.38),
            (cx - rx * 0.36, cy + ry * 0.92),
            arc[0],
        ]
        strokes.append({"pts": add_hand_wobble(arc + tail[1:], 0.8, seed), "color": color, "width": width})
        strokes.extend(
            build_handwriting_strokes(
                msg, x=cx - tw * 0.5, y=cy - tsz * 0.5, size=tsz, color=accent, width=max(1.8, tsz * 0.088), seed=seed + 9
            )
        )
    else:
        raise ValueError(f"Unknown doodle kind {kind!r}; expected skull, dumpster_fire, clown, bs_meter, eyeroll, or speech_bubble")

    return strokes


def build_verdict_strokes(
    passed: bool,
    cx: float,
    cy: float,
    label: Optional[str] = None,
    size: float = 34.0,
    seed: int = 89,
) -> List[StrokeDict]:
    """Hand-drawn checkmark or cross-mark verdict with optional bold label."""
    col = TEAL if passed else CRIMSON
    r = size * 0.55
    strokes: List[StrokeDict] = []
    if passed:
        pts = [(cx - r * 0.7, cy), (cx - r * 0.15, cy + r * 0.62), (cx + r * 0.85, cy - r * 0.72)]
        strokes.append({"pts": add_hand_wobble(pts, 0.5, seed), "color": col, "width": 4.2})
    else:
        strokes.append({"pts": add_hand_wobble([(cx - r * 0.65, cy - r * 0.65), (cx + r * 0.65, cy + r * 0.65)], 0.5, seed), "color": col, "width": 4.2})
        strokes.append({"pts": add_hand_wobble([(cx + r * 0.65, cy - r * 0.65), (cx - r * 0.65, cy + r * 0.65)], 0.5, seed + 5), "color": col, "width": 4.2})
    if label:
        strokes.extend(
            build_handwriting_strokes(
                label, x=cx + r + 14.0, y=cy - size * 0.5, size=size, color=col, width=max(2.4, size * 0.095), seed=seed + 11
            )
        )
    return strokes
