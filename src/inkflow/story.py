"""Non-STEM StoryCanvas, StoryCast sketch actors, Evidence Board primitives, and Active Focus Camera (InkFlow v0.8.0, SPEC-03)."""

from __future__ import annotations

import contextlib
import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from ._ffmpeg import build_ffmpeg_command, validate_local_output_path
from .doodles import build_doodle_strokes, build_stamp_strokes, build_sticky_note_items
from .geometry import add_hand_wobble, curved_arrow_strokes, hand_box_strokes, hand_line_stroke, hand_underline_strokes
from .glyphs import build_handwriting_strokes, measure_line_width
from .layout import _smoothstep, _wrap_text_lines
from .palette import CRIMSON, HL_BLUE, HL_GREEN, HL_PINK, HL_YELLOW, INK, ROYAL, SEPIA, TEAL
from .native_backend import create_notebook_paper_native, native_available
from .surface import create_notebook_paper_surface
from .papermap import PaperMap3D, build_arc_3d_items, build_map_pin_items, build_popup_landmark_items
from .scene import (
    IncrementalWhiteboardScene,
    _ROLE_SPEED_MULT,
    _extract_item_role_and_speed,
    _poly_item_duration,
    _strokes_total_px,
)
from .voice import (
    VoiceProfile,
    VoiceSegment,
    VoiceService,
    VoiceTrack,
    VoiceoverTracker,
    resolve_voice_service,
)
from .webpage import _apply_zoom_and_shake

Color = Tuple[float, float, float]
Point = Tuple[float, float]
RawItem = Tuple[str, Any]

def _norm_items(raw_items: List[RawItem]) -> List[RawItem]:
    out: List[RawItem] = []
    for kind, payload in raw_items:
        if kind == "poly" and isinstance(payload, tuple):
            pts, col, alpha = payload[0], payload[1], payload[2]
            mode = payload[3] if len(payload) > 3 else "multiply"
            out.append(("poly", {"pts": pts, "color": col, "alpha": float(alpha), "mode": mode, "role": "wash"}))
        elif kind == "strokes":
            sts = []
            for st in payload:
                if isinstance(st, dict):
                    sts.append(st)
                else:
                    sts.append({"pts": st[0], "color": st[1], "width": float(st[2])})
            if sts:
                out.append(("strokes", sts))
        else:
            out.append((kind, payload))
    return out


def _tag_strokes(strokes: Sequence[Any], role: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for st in strokes:
        if isinstance(st, dict):
            d = dict(st)
            d.setdefault("role", role)
            out.append(d)
        else:
            out.append({"pts": st[0], "color": st[1], "width": float(st[2]), "role": role})
    return out



# =====================================================================
# StoryCast: Expressive Minimalist Hand-Drawn Actors (SPEC-03 Col 1)
# =====================================================================
def build_actor_items(
    pose: str = "confused",
    cx: float = 400.0,
    cy: float = 500.0,
    size: float = 150.0,
    speech: Optional[str] = None,
    prop: Optional[str] = None,
    color: Color = INK,
    accent: Color = CRIMSON,
    seed: int = 42,
) -> List[RawItem]:
    """Build a charming Wait-But-Why / Oversimplified-style hand-drawn sketch actor with pose, prop & speech bubble."""
    p = pose.lower().strip()
    s = float(size)
    r_head = 0.20 * s
    head_cy = cy - 0.30 * s
    body_top = head_cy + r_head
    body_bot = cy + 0.16 * s
    foot_y = cy + 0.44 * s

    items: List[RawItem] = []
    # Soft parchment head & torso geometry
    ang = np.linspace(0.0, 2.0 * math.pi, 24)
    head_pts = [(float(cx + r_head * math.cos(a)), float(head_cy + r_head * math.sin(a))) for a in ang]
    torso_pts = [
        (cx - 0.14 * s, body_top + 0.02 * s),
        (cx + 0.14 * s, body_top + 0.02 * s),
        (cx + 0.16 * s, body_bot),
        (cx - 0.16 * s, body_bot),
    ]

    # 1. Structural body outline (head, torso, legs)
    outline_strokes: List[Any] = [
        (add_hand_wobble(head_pts + [head_pts[0]], amp=1.0, seed=seed), color, 2.8),
        (add_hand_wobble(torso_pts + [torso_pts[0]], amp=1.0, seed=seed + 1), color, 2.6),
        # Legs
        ([(cx - 0.07 * s, body_bot), (cx - 0.10 * s, foot_y), (cx - 0.16 * s, foot_y)], color, 2.8),
        ([(cx + 0.07 * s, body_bot), (cx + 0.10 * s, foot_y), (cx + 0.16 * s, foot_y)], color, 2.8),
    ]
    items.append(("strokes", _tag_strokes(outline_strokes, "outline")))

    # 2. Multiply washes for head & torso (swept after outlines)
    items.append(("poly", (head_pts, (0.99, 0.98, 0.95), 0.95, "multiply")))
    items.append(("poly", (torso_pts, (0.96, 0.95, 0.91), 0.92, "multiply")))

    # 3. Eyes, brows, mouth & arms per pose (detail stage)
    detail_strokes: List[Any] = []
    prop_items: List[RawItem] = []
    ey = head_cy - 0.03 * s
    ex_off = 0.07 * s
    if p == "panicking":
        # Wide O eyes, screaming mouth, arms thrown up, sweat drops
        for sign in (-1, 1):
            ec = [(float(cx + sign * ex_off + 0.03 * s * math.cos(a)), float(ey + 0.03 * s * math.sin(a))) for a in np.linspace(0, 6.28, 12)]
            detail_strokes.append((ec, color, 2.0))
        mouth = [(float(cx + 0.045 * s * math.cos(a)), float(head_cy + 0.08 * s + 0.055 * s * math.sin(a))) for a in np.linspace(0, 6.28, 14)]
        detail_strokes.append((mouth, accent, 2.3))
        detail_strokes.append(([(cx - 0.14 * s, body_top + 0.05 * s), (cx - 0.34 * s, head_cy - 0.12 * s)], color, 2.6))
        detail_strokes.append(([(cx + 0.14 * s, body_top + 0.05 * s), (cx + 0.34 * s, head_cy - 0.12 * s)], color, 2.6))
        # Motion/sweat ticks
        detail_strokes.append(([(cx - 0.28 * s, head_cy - 0.20 * s), (cx - 0.34 * s, head_cy - 0.26 * s)], ROYAL, 2.0))
        detail_strokes.append(([(cx + 0.28 * s, head_cy - 0.20 * s), (cx + 0.34 * s, head_cy - 0.26 * s)], ROYAL, 2.0))
    elif p == "scheming":
        # V-shaped furrowed brows, sly grin, rubbing hands
        detail_strokes.append(([(cx - 0.11 * s, ey - 0.04 * s), (cx - 0.03 * s, ey - 0.01 * s)], color, 2.4))
        detail_strokes.append(([(cx + 0.11 * s, ey - 0.04 * s), (cx + 0.03 * s, ey - 0.01 * s)], color, 2.4))
        detail_strokes.append(([(cx - ex_off - 2, ey + 2), (cx - ex_off + 2, ey + 2)], color, 3.8))
        detail_strokes.append(([(cx + ex_off - 2, ey + 2), (cx + ex_off + 2, ey + 2)], color, 3.8))
        grin = [(cx - 0.08 * s, head_cy + 0.07 * s), (cx, head_cy + 0.11 * s), (cx + 0.09 * s, head_cy + 0.05 * s)]
        detail_strokes.append((grin, accent, 2.4))
        detail_strokes.append(([(cx - 0.14 * s, body_top + 0.06 * s), (cx - 0.02 * s, body_top + 0.16 * s)], color, 2.6))
        detail_strokes.append(([(cx + 0.14 * s, body_top + 0.06 * s), (cx + 0.02 * s, body_top + 0.16 * s)], color, 2.6))
    elif p == "laughing":
        # Happy ^_^ eyes, big D-shaped laugh mouth, leaning back
        for sign in (-1, 1):
            arc = [(cx + sign * ex_off - 0.035 * s, ey + 0.01 * s), (cx + sign * ex_off, ey - 0.03 * s), (cx + sign * ex_off + 0.035 * s, ey + 0.01 * s)]
            detail_strokes.append((arc, color, 2.4))
        m_pts = [(cx - 0.09 * s, head_cy + 0.05 * s), (cx + 0.09 * s, head_cy + 0.05 * s), (cx + 0.06 * s, head_cy + 0.13 * s), (cx - 0.06 * s, head_cy + 0.13 * s), (cx - 0.09 * s, head_cy + 0.05 * s)]
        detail_strokes.append((m_pts, accent, 2.3))
        detail_strokes.append(([(cx - 0.14 * s, body_top + 0.06 * s), (cx - 0.24 * s, body_top + 0.20 * s), (cx - 0.10 * s, body_top + 0.24 * s)], color, 2.6))
        detail_strokes.append(([(cx + 0.14 * s, body_top + 0.06 * s), (cx + 0.24 * s, body_top + 0.20 * s), (cx + 0.10 * s, body_top + 0.24 * s)], color, 2.6))
    elif p == "smug":
        # Half-lidded eyes, side smirk, hand on hip
        for sign in (-1, 1):
            detail_strokes.append(([(cx + sign * ex_off - 0.04 * s, ey), (cx + sign * ex_off + 0.04 * s, ey)], color, 2.4))
            detail_strokes.append(([(cx + sign * ex_off, ey + 0.02 * s), (cx + sign * ex_off + 1.5, ey + 0.02 * s)], color, 3.6))
        detail_strokes.append(([(cx - 0.05 * s, head_cy + 0.09 * s), (cx + 0.08 * s, head_cy + 0.05 * s)], color, 2.4))
        detail_strokes.append(([(cx - 0.14 * s, body_top + 0.05 * s), (cx - 0.26 * s, body_top + 0.16 * s), (cx - 0.14 * s, body_bot - 0.02 * s)], color, 2.6))
        detail_strokes.append(([(cx + 0.14 * s, body_top + 0.05 * s), (cx + 0.24 * s, body_bot - 0.04 * s)], color, 2.6))
    elif p == "eureka":
        # Bright eyes, smiling, pointing finger up + lightbulb above head
        detail_strokes.append(([(cx - ex_off, ey), (cx - ex_off + 1.5, ey)], color, 4.0))
        detail_strokes.append(([(cx + ex_off, ey), (cx + ex_off + 1.5, ey)], color, 4.0))
        detail_strokes.append(([(cx - 0.06 * s, head_cy + 0.07 * s), (cx, head_cy + 0.11 * s), (cx + 0.06 * s, head_cy + 0.07 * s)], color, 2.4))
        detail_strokes.append(([(cx + 0.14 * s, body_top + 0.06 * s), (cx + 0.28 * s, head_cy - 0.06 * s)], color, 2.6))
        detail_strokes.append(([(cx - 0.14 * s, body_top + 0.06 * s), (cx - 0.22 * s, body_bot - 0.04 * s)], color, 2.6))
        # Tiny glowing bulb above head (outline -> wash)
        by = head_cy - r_head - 0.16 * s
        bulb = [(float(cx + 0.065 * s * math.cos(a)), float(by + 0.065 * s * math.sin(a))) for a in np.linspace(0, 6.28, 16)]
        bulb_strokes: List[Any] = [(bulb, color, 2.0)]
        for k in range(5):
            ra = -math.pi * 0.85 + k * (math.pi * 0.425)
            bulb_strokes.append(([(cx + 0.09 * s * math.cos(ra), by + 0.09 * s * math.sin(ra)), (cx + 0.14 * s * math.cos(ra), by + 0.14 * s * math.sin(ra))], accent, 1.8))
        prop_items.append(("strokes", _tag_strokes(bulb_strokes, "detail")))
        prop_items.append(("poly", (bulb, (0.99, 0.88, 0.30), 0.90, "multiply")))
    else:
        # Default: confused (tilted eyebrows, squiggle mouth, scratching head + "?" above)
        detail_strokes.append(([(cx - ex_off, ey), (cx - ex_off + 1.5, ey)], color, 3.8))
        detail_strokes.append(([(cx + ex_off, ey), (cx + ex_off + 1.5, ey)], color, 3.8))
        detail_strokes.append(([(cx - 0.06 * s, head_cy + 0.09 * s), (cx, head_cy + 0.07 * s), (cx + 0.06 * s, head_cy + 0.10 * s)], color, 2.2))
        detail_strokes.append(([(cx - 0.14 * s, body_top + 0.06 * s), (cx - 0.26 * s, head_cy + 0.02 * s), (cx - 0.18 * s, head_cy - 0.10 * s)], color, 2.6))
        detail_strokes.append(([(cx + 0.14 * s, body_top + 0.06 * s), (cx + 0.22 * s, body_bot - 0.04 * s)], color, 2.6))
        detail_strokes.extend(build_handwriting_strokes("?", x=cx + 0.14 * s, y=head_cy - r_head - 0.22 * s, size=28.0, color=accent, width=2.4, seed=seed + 5))

    if detail_strokes:
        items.append(("strokes", _tag_strokes(detail_strokes, "detail")))
    items.extend(prop_items)

    # 4. Optional tiny crown prop (outline -> multiply wash)
    if prop and prop.lower() == "crown":
        cy_c = head_cy - r_head + 2.0
        crown = [
            (cx - 0.12 * s, cy_c), (cx - 0.14 * s, cy_c - 0.12 * s), (cx - 0.05 * s, cy_c - 0.06 * s),
            (cx, cy_c - 0.15 * s), (cx + 0.05 * s, cy_c - 0.06 * s), (cx + 0.14 * s, cy_c - 0.12 * s),
            (cx + 0.12 * s, cy_c),
        ]
        items.append(("strokes", _tag_strokes([(crown + [crown[0]], color, 2.0)], "detail")))
        items.append(("poly", (crown, (0.96, 0.78, 0.22), 0.94, "multiply")))

    # 5. Optional comic speech bubble (separate text stage)
    if speech:
        b_size = 136.0
        tsz = max(18.0, b_size * 0.19)
        tw = measure_line_width(speech, size=tsz)
        rx = max((b_size * 0.5) * 0.85, tw * 0.5 + 26.0)
        ry = max((b_size * 0.5) * 0.46, tsz * 1.15)
        speech_strokes = build_doodle_strokes(
            "speech_bubble",
            cx=cx + 0.42 * s + rx,
            cy=head_cy - 0.08 * s - ry * 1.15,
            size=b_size,
            color=color,
            accent=accent,
            text=speech,
            seed=seed + 19,
        )
        if speech_strokes:
            items.append(("strokes", _tag_strokes(speech_strokes, "text")))

    return _norm_items(items)


# =====================================================================
# Evidence Board Primitives (SPEC-03 Col 2)
# =====================================================================
def build_timeline_items(
    milestones: Sequence[Tuple[str, str]],
    x0: float = 140.0,
    x1: float = 1780.0,
    y: float = 540.0,
    color: Color = INK,
    accent: Color = CRIMSON,
    seed: int = 42,
) -> List[RawItem]:
    """Build a horizontal hand-drawn history timeline with pennant year flags and descriptions."""
    items: List[RawItem] = []
    # 1. Main timeline axis + arrowhead
    axis_strokes: List[Any] = [
        hand_line_stroke((x0, y), (x1, y), color=color, width=3.2, seed=seed)[0],
        ([(x1 - 14.0, y - 9.0), (x1, y), (x1 - 14.0, y + 9.0)], color, 3.0),
    ]
    items.append(("strokes", _tag_strokes(axis_strokes, "outline")))

    # 2. Flag poles + pennant outlines, 3. pennant washes, 4. handwritten labels
    flag_strokes: List[Any] = []
    pennant_washes: List[Dict[str, Any]] = []
    label_strokes: List[Any] = []
    n = max(1, len(milestones))
    for i, (year, desc) in enumerate(milestones):
        frac = 0.12 + 0.76 * (i / max(1, n - 1)) if n > 1 else 0.5
        mx = x0 + (x1 - x0) * frac
        pole_top = y - 64.0
        flag_strokes.append(([(mx, y + 10.0), (mx, pole_top)], color, 2.6))
        pennant = [(mx, pole_top), (mx + 96.0, pole_top), (mx + 82.0, pole_top + 19.0), (mx + 96.0, pole_top + 38.0), (mx, pole_top + 38.0)]
        flag_strokes.append((add_hand_wobble(pennant + [pennant[0]], amp=1.0, seed=seed + i * 7), accent, 2.2))
        pennant_washes.append({"pts": pennant, "color": (0.98, 0.90, 0.66), "alpha": 0.92, "mode": "multiply", "role": "wash"})
        label_strokes.extend(build_handwriting_strokes(str(year), x=mx + 10.0, y=pole_top + 6.0, size=24.0, color=INK, width=2.2, seed=seed + i * 11))
        # Description below line
        lines = _wrap_text_lines(desc, size=22.0, max_w=min(280.0, (x1 - x0) / max(1, n) - 24.0))
        for li, ln in enumerate(lines):
            lw = measure_line_width(ln, size=22.0)
            label_strokes.extend(build_handwriting_strokes(ln, x=mx - 0.5 * lw, y=y + 24.0 + li * 30.0, size=22.0, color=color, width=1.9, seed=seed + i * 19 + li))

    if flag_strokes:
        items.append(("strokes", _tag_strokes(flag_strokes, "outline")))
    if pennant_washes:
        items.append(("poly", pennant_washes))
    if label_strokes:
        items.append(("strokes", _tag_strokes(label_strokes, "text")))
    return _norm_items(items)


def build_balance_scale_items(
    left_label: str,
    right_label: str,
    tilt_deg: float = -8.0,
    cx: float = 960.0,
    cy: float = 540.0,
    scale: float = 190.0,
    color: Color = INK,
    accent: Color = CRIMSON,
    seed: int = 42,
) -> List[RawItem]:
    """Build a hand-drawn tilted balance scale for debates, economics, and pros/cons."""
    s = float(scale)
    th = math.radians(tilt_deg)
    piv = (cx, cy - 0.42 * s)
    arm = 0.85 * s
    lp = (piv[0] - arm * math.cos(th), piv[1] - arm * math.sin(th))
    rp = (piv[0] + arm * math.cos(th), piv[1] + arm * math.sin(th))
    pan_drop = 0.48 * s

    base_poly = [(cx - 0.42 * s, cy + 0.56 * s), (cx + 0.42 * s, cy + 0.56 * s), (cx + 0.30 * s, cy + 0.42 * s), (cx - 0.30 * s, cy + 0.42 * s)]
    outline_strokes: List[Any] = [
        (add_hand_wobble(base_poly + [base_poly[0]], amp=1.0, seed=seed), color, 2.6),
        ([(cx, cy + 0.42 * s), piv], color, 3.6),
        (add_hand_wobble([lp, rp], amp=1.2, seed=seed + 1), color, 3.2),
    ]
    wash_polys: List[Dict[str, Any]] = [
        {"pts": base_poly, "color": (0.76, 0.62, 0.46), "alpha": 0.90, "mode": "multiply", "role": "wash"},
    ]
    label_strokes: List[Any] = []
    for (px, py), lbl in [(lp, left_label), (rp, right_label)]:
        py_pan = py + pan_drop
        pan = [(px - 0.28 * s, py_pan), (px + 0.28 * s, py_pan), (px + 0.20 * s, py_pan + 0.11 * s), (px - 0.20 * s, py_pan + 0.11 * s)]
        outline_strokes.extend([
            ([(px, py), (px - 0.24 * s, py_pan)], SEPIA, 1.8),
            ([(px, py), (px + 0.24 * s, py_pan)], SEPIA, 1.8),
            (add_hand_wobble(pan + [pan[0]], amp=1.0, seed=seed + 3), color, 2.4),
        ])
        wash_polys.append({"pts": pan, "color": (0.94, 0.86, 0.66), "alpha": 0.92, "mode": "multiply", "role": "wash"})
        lw = measure_line_width(lbl, size=24.0)
        label_strokes.extend(build_handwriting_strokes(lbl, x=px - 0.5 * lw, y=py_pan - 34.0, size=24.0, color=accent, width=2.2, seed=seed + 5))

    items: List[RawItem] = [
        ("strokes", _tag_strokes(outline_strokes, "outline")),
        ("poly", wash_polys),
    ]
    if label_strokes:
        items.append(("strokes", _tag_strokes(label_strokes, "text")))
    return _norm_items(items)


def build_wax_treaty_items(
    title: str,
    subtitle: str = "",
    cx: float = 1420.0,
    cy: float = 640.0,
    width: float = 280.0,
    angle_deg: float = -4.0,
    seed: int = 42,
) -> List[RawItem]:
    """Build a parchment treaty/scroll with a crimson wax seal."""
    w = float(width)
    h = w * 0.72
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)

    def _rot(lx: float, ly: float) -> Point:
        return (cx + lx * c - ly * s, cy + lx * s + ly * c)

    corners = [_rot(-w / 2, -h / 2), _rot(w / 2, -h / 2), _rot(w / 2, h / 2), _rot(-w / 2, h / 2)]
    sh = [(x + 8.0, y + 10.0) for x, y in corners]
    seal_c = _rot(w * 0.22, h * 0.22)
    seal_pts = [(float(seal_c[0] + 22.0 * math.cos(a)), float(seal_c[1] + 22.0 * math.sin(a))) for a in np.linspace(0, 6.28, 18)]

    outline_strokes: List[Any] = [
        (add_hand_wobble(corners + [corners[0]], amp=1.6, seed=seed), SEPIA, 2.4),
        (seal_pts + [seal_pts[0]], INK, 1.8),
    ]
    text_strokes: List[Any] = []
    lw = measure_line_width(title, size=24.0)
    text_strokes.extend(build_handwriting_strokes(title, x=cx - 0.5 * lw, y=cy - h * 0.34, size=24.0, color=INK, width=2.2, seed=seed + 1))
    if subtitle:
        sw = measure_line_width(subtitle, size=19.0)
        text_strokes.extend(build_handwriting_strokes(subtitle, x=cx - 0.5 * sw, y=cy - h * 0.12, size=19.0, color=CRIMSON, width=1.9, seed=seed + 2))
    for k in range(3):
        ly = h * (0.08 + k * 0.11)
        text_strokes.append(([_rot(-w * 0.38, ly), _rot(w * 0.04, ly)], SEPIA, 1.6))

    items: List[RawItem] = [
        ("strokes", _tag_strokes(outline_strokes, "outline")),
        ("poly", (sh, (0.16, 0.14, 0.12), 0.16, "multiply")),
        ("poly", (corners, (0.96, 0.91, 0.78), 0.96, "multiply")),
        ("poly", (seal_pts, CRIMSON, 0.94, "multiply")),
    ]
    if text_strokes:
        items.append(("strokes", _tag_strokes(text_strokes, "text")))
    return _norm_items(items)


# =====================================================================
# StoryCanvas: Active Focus Camera + Voiceover-Synced Non-STEM Engine
# =====================================================================
@dataclass
class _StoryBeat:
    focus_cx: float
    focus_cy: float
    zoom: float = 1.0
    items: List[Tuple[str, Any, float]] = field(default_factory=list)  # (kind, payload, draw_dur_s)
    hold_s: float = 0.0
    voice_seg: Optional[VoiceSegment] = None


class StoryCanvas:
    """Non-STEM visual storytelling sketchbook canvas with 2.5D maps, pop-ups, actors, Active Focus Camera, and voiceover sync."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        voice: Optional[Union[str, VoiceService, VoiceProfile]] = None,
        ruled: bool = True,
        active_camera: bool = True,
        seed: int = 42,
        backend: str = "auto",
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.ruled = ruled
        self.active_camera = active_camera
        self.seed = int(seed)
        self.backend = backend
        self._seed_ctr = seed * 100 + 13
        self.voice_service = resolve_voice_service(voice)
        self._voice_tmp = Path(tempfile.mkdtemp(prefix="inkflow_voice_"))
        self._voice_idx = 0
        self._active_voice_beat: Optional[_StoryBeat] = None
        self._beats: List[_StoryBeat] = []
        self._maps: Dict[str, PaperMap3D] = {}
        self._paper_bg: Optional[np.ndarray] = None

    def _next_seed(self) -> int:
        self._seed_ctr += 17
        return self._seed_ctr

    def _push_items(self, items: Sequence[Tuple[Any, ...]], focus: Point, zoom: float = 1.0, speed_px: float = 520.0, hold_s: float = 0.0) -> None:
        timed: List[Tuple[str, Any, float]] = []
        for entry in items:
            kind, payload = entry[0], entry[1]
            role, speed_mult = _extract_item_role_and_speed(entry)
            if kind == "strokes":
                eff_mult = speed_mult if (speed_mult is not None and speed_mult > 0.0) else _ROLE_SPEED_MULT.get(role or "", 1.0)
                raw_dur = _strokes_total_px(payload) / (speed_px * eff_mult)
                if role == "hatch":
                    cap_s = 2.4 * (520.0 / speed_px)
                    dur = max(0.12, (cap_s * raw_dur) / (cap_s + raw_dur))
                else:
                    dur = max(0.16, raw_dur)
            elif kind == "poly":
                dur = _poly_item_duration(payload, poly_sec=0.16, hl_px_per_sec=max(400.0, speed_px * 1.5), speed_mult=speed_mult)
            else:
                dur = 0.22
            timed.append((kind, payload, dur))
        if self._active_voice_beat is not None:
            self._active_voice_beat.items.extend(timed)
            self._active_voice_beat.focus_cx = focus[0]
            self._active_voice_beat.focus_cy = focus[1]
            if zoom != 1.0:
                self._active_voice_beat.zoom = zoom
        else:
            self._beats.append(_StoryBeat(focus_cx=focus[0], focus_cy=focus[1], zoom=zoom, items=timed, hold_s=hold_s))

    @contextlib.contextmanager
    def voiceover(
        self,
        text: str,
        mood: str = "explainer",
        audio_file: Optional[Union[str, Path]] = None,
        focus: Optional[Point] = None,
        zoom: float = 1.0,
    ) -> Iterator[VoiceoverTracker]:
        """Manim-style voiceover block: auto-stretches drawn items inside the block to match spoken duration."""
        self._voice_idx += 1
        out_wav = self._voice_tmp / f"seg_{self._voice_idx:03d}.wav"
        seg = self.voice_service.synthesize(text, out_wav=out_wav, mood=mood, audio_file=audio_file)
        beat = _StoryBeat(
            focus_cx=focus[0] if focus else self.width * 0.5,
            focus_cy=focus[1] if focus else self.height * 0.5,
            zoom=zoom,
            voice_seg=seg,
        )
        prev = self._active_voice_beat
        self._active_voice_beat = beat
        tracker = VoiceoverTracker(seg)
        try:
            yield tracker
        finally:
            self._active_voice_beat = prev
            self._beats.append(beat)

    # ------------------------------------------------------------------
    # High-Level Non-STEM Visual Primitives
    # ------------------------------------------------------------------
    def title(self, text: str, subtitle: Optional[str] = None, y: float = 54.0, color: Color = ROYAL) -> None:
        sd = self._next_seed()
        x0 = 110.0
        st = build_handwriting_strokes(text, x=x0, y=y, size=48.0, color=color, width=3.4, seed=sd)
        tw = measure_line_width(text, size=48.0)
        st.extend(hand_underline_strokes(x0, x0 + tw, y + 54.0, color=CRIMSON, width=2.8, double=True, seed=sd + 1))
        if subtitle:
            st.extend(build_handwriting_strokes(subtitle, x=x0, y=y + 68.0, size=24.0, color=SEPIA, width=2.0, seed=sd + 2))
        self._push_items([("strokes", st)], focus=(x0 + tw * 0.45, y + 40.0), zoom=1.0, speed_px=620.0)

    def map3d(
        self,
        region: str = "india",
        cx: float = 580.0,
        cy: float = 570.0,
        scale: float = 340.0,
        zoom: float = 1.18,
        **kwargs: Any,
    ) -> PaperMap3D:
        pm = PaperMap3D(region=region, cx=cx, cy=cy, scale=scale, seed=self._next_seed(), **kwargs)
        self._maps[region.lower()] = pm
        self._push_items(pm.build_items(), focus=(cx, cy), zoom=zoom, speed_px=720.0)
        return pm

    def map_pin(self, region: str, city: str, label: Optional[str] = None, color: Color = CRIMSON, zoom: float = 1.28) -> Point:
        pm = self._maps.get(region.lower())
        pt = pm.city_point(city) if pm else (600.0, 540.0)
        self._push_items(build_map_pin_items(pt[0], pt[1], label=label or city.title(), color=color, seed=self._next_seed()), focus=pt, zoom=zoom)
        return pt

    def arc_3d(
        self,
        region: str,
        city_a: str,
        city_b: str,
        apex_h: float = 120.0,
        color: Color = CRIMSON,
        zoom: float = 1.20,
    ) -> None:
        pm = self._maps.get(region.lower())
        p0 = pm.city_point(city_a) if pm else (420.0, 540.0)
        p1 = pm.city_point(city_b) if pm else (760.0, 480.0)
        mid = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]) - apex_h * 0.35)
        self._push_items(build_arc_3d_items(p0, p1, apex_h=apex_h, color=color, seed=self._next_seed()), focus=mid, zoom=zoom, speed_px=640.0)

    def popup(
        self,
        kind: str,
        cx: float,
        cy: float,
        scale: float = 155.0,
        label: Optional[str] = None,
        zoom: float = 1.24,
    ) -> None:
        items = build_popup_landmark_items(kind, cx=cx, cy=cy, scale=scale, label=label, seed=self._next_seed())
        self._push_items(items, focus=(cx, cy), zoom=zoom, speed_px=620.0)

    def actor(
        self,
        pose: str,
        cx: float,
        cy: float,
        size: float = 155.0,
        speech: Optional[str] = None,
        prop: Optional[str] = None,
        zoom: float = 1.24,
    ) -> None:
        items = build_actor_items(pose=pose, cx=cx, cy=cy, size=size, speech=speech, prop=prop, seed=self._next_seed())
        self._push_items(items, focus=(cx + (40.0 if speech else 0.0), cy), zoom=zoom, speed_px=580.0)

    def timeline(self, milestones: Sequence[Tuple[str, str]], x0: float = 1040.0, x1: float = 1820.0, y: float = 310.0, zoom: float = 1.18) -> None:
        items = build_timeline_items(milestones, x0=x0, x1=x1, y=y, seed=self._next_seed())
        self._push_items(items, focus=(0.5 * (x0 + x1), y), zoom=zoom, speed_px=620.0)

    def balance_scale(self, left_label: str, right_label: str, tilt_deg: float = -8.0, cx: float = 1420.0, cy: float = 600.0, zoom: float = 1.22) -> None:
        items = build_balance_scale_items(left_label, right_label, tilt_deg=tilt_deg, cx=cx, cy=cy, seed=self._next_seed())
        self._push_items(items, focus=(cx, cy), zoom=zoom, speed_px=620.0)

    def wax_treaty(self, title: str, subtitle: str = "", cx: float = 1460.0, cy: float = 760.0, zoom: float = 1.22) -> None:
        items = build_wax_treaty_items(title, subtitle=subtitle, cx=cx, cy=cy, seed=self._next_seed())
        self._push_items(items, focus=(cx, cy), zoom=zoom, speed_px=580.0)

    def sticky_note(self, text: str, cx: float = 1460.0, cy: float = 520.0, angle_deg: float = -4.0, zoom: float = 1.20) -> None:
        items = build_sticky_note_items(text, cx=cx, cy=cy, width=320.0, angle_deg=angle_deg, seed=self._next_seed())
        self._push_items(items, focus=(cx, cy), zoom=zoom, speed_px=540.0)

    def stamp(self, label: str, cx: float = 1480.0, cy: float = 890.0, angle_deg: float = -10.0, color: Color = CRIMSON, zoom: float = 1.0) -> None:
        st = build_stamp_strokes(label, cx=cx, cy=cy, angle_deg=angle_deg, color=color, size=40.0, splatter=True, seed=self._next_seed())
        self._push_items([("strokes", st)], focus=(cx, cy), zoom=zoom, speed_px=950.0)

    def reveal_full(self, hold_s: float = 1.0) -> None:
        """Pull the Active Focus Camera smoothly back to 1.0x full-page reveal."""
        self._beats.append(_StoryBeat(focus_cx=self.width * 0.5, focus_cy=self.height * 0.5, zoom=1.0, hold_s=hold_s))

    # ------------------------------------------------------------------
    # Timeline Compilation & Rendering
    # ------------------------------------------------------------------
    def _compile_timeline(self) -> Dict[str, Any]:
        cur_t = 0.10
        abs_items: List[Tuple[str, Any, float, float]] = []
        cam_keys: List[Tuple[float, float, float, float, float, float, float, float]] = []  # (t0, t1, z0, fx0, fy0, z1, fx1, fy1)
        voice_track = VoiceTrack(sample_rate=24000)

        prev_z, prev_fx, prev_fy = 1.0, self.width * 0.5, self.height * 0.5

        for beat in self._beats:
            target_z = beat.zoom if self.active_camera else 1.0
            target_fx = beat.focus_cx if self.active_camera else self.width * 0.5
            target_fy = beat.focus_cy if self.active_camera else self.height * 0.5

            # Smooth 0.45s Active Focus Camera glide into this beat
            cam_keys.append((cur_t, cur_t + 0.45, prev_z, prev_fx, prev_fy, target_z, target_fx, target_fy))
            prev_z, prev_fx, prev_fy = target_z, target_fx, target_fy

            beat_t0 = cur_t
            raw_draw_s = sum(d for _, _, d in beat.items) + max(0, len(beat.items) - 1) * 0.05
            if beat.voice_seg is not None:
                voice_track.add(beat_t0, beat.voice_seg.wav_path)
                target_dur = max(beat.voice_seg.duration_s, 0.6)
                # Human-paced drawing: finish within ~72% of spoken beat so viewer's brain has ~28% breathing room
                draw_budget = min(max(raw_draw_s * 1.15, target_dur * 0.55), target_dur * 0.75)
                scale_t = draw_budget / raw_draw_s if raw_draw_s > 1e-6 else 1.0
                t_local = beat_t0 + 0.25
                for kind, payload, d in beat.items:
                    sd = max(0.20, d * scale_t)
                    abs_items.append((kind, payload, t_local, t_local + sd))
                    t_local += sd + 0.08
                cur_t = beat_t0 + target_dur + 0.55
            else:
                for kind, payload, d in beat.items:
                    abs_items.append((kind, payload, cur_t, cur_t + d))
                    cur_t += d + 0.05
                cur_t += max(0.10, beat.hold_s)

        total_dur = max(1.0, cur_t + 0.25)
        sched = [(k, p, t0 / total_dur, t1 / total_dur) for k, p, t0, t1 in abs_items]

        def cam_at(t_sec: float) -> Tuple[float, float, float]:
            if not cam_keys or not self.active_camera:
                return 1.0, self.width * 0.5, self.height * 0.5
            z, fx, fy = cam_keys[0][2], cam_keys[0][3], cam_keys[0][4]
            for t0, t1, z0, fx0, fy0, z1, fx1, fy1 in cam_keys:
                if t_sec < t0:
                    return z, fx, fy
                if t0 <= t_sec <= t1 and t1 > t0:
                    u = _smoothstep((t_sec - t0) / (t1 - t0))
                    return z0 + (z1 - z0) * u, fx0 + (fx1 - fx0) * u, fy0 + (fy1 - fy0) * u
                z, fx, fy = z1, fx1, fy1
            return z, fx, fy

        return {"total_dur": total_dur, "sched": sched, "cam_at": cam_at, "voice_track": voice_track}

    def _get_paper_bg(self) -> np.ndarray:
        if self._paper_bg is None:
            self._paper_bg = create_notebook_paper_native(self.width, self.height, seed=self.seed) if native_available() else np.frombuffer(create_notebook_paper_surface(self.width, self.height, seed=self.seed).get_data(), dtype=np.uint8).reshape(self.height, self.width, 4).copy()
        return self._paper_bg

    def iter_frames(self, fps: int = 30, hold_end_s: float = 0.9, speed: float = 1.0) -> Iterator[np.ndarray]:
        tl = self._compile_timeline()
        total_dur = tl["total_dur"]
        scene = IncrementalWhiteboardScene(self._get_paper_bg(), tl["sched"], W=self.width, H=self.height, backend=self.backend)
        n_anim = max(2, int(round((total_dur / speed) * fps)))
        n_hold = max(0, int(round(hold_end_s * fps)))
        last_frame: Optional[np.ndarray] = None
        for i in range(n_anim):
            norm_t = i / float(max(1, n_anim - 1))
            t_sec = norm_t * total_dur
            frame, _ = scene.render_frame(norm_t)
            z, fx, fy = tl["cam_at"](t_sec)
            frame = _apply_zoom_and_shake(frame, z, fx, fy, 0.0, 0.0)
            last_frame = frame
            yield frame
        if last_frame is not None:
            for _ in range(n_hold):
                yield last_frame

    def render_png(self, out_path: Union[str, Path], norm_t: float = 1.0) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tl = self._compile_timeline()
        scene = IncrementalWhiteboardScene(self._get_paper_bg(), tl["sched"], W=self.width, H=self.height, backend=self.backend)
        frame, _ = scene.render_frame(norm_t)
        z, fx, fy = tl["cam_at"](norm_t * tl["total_dur"])
        frame = _apply_zoom_and_shake(frame, z, fx, fy, 0.0, 0.0)
        cv2.imwrite(str(out), frame[:, :, :3])
        return out

    def render_mp4(self, out_path: Union[str, Path], fps: int = 30, hold_end_s: float = 0.9, crf: int = 18, speed: float = 1.0) -> Path:
        out = validate_local_output_path(out_path, label="output path")
        out.parent.mkdir(parents=True, exist_ok=True)
        tl = self._compile_timeline()
        total_video_s = tl["total_dur"] / speed + hold_end_s

        with tempfile.TemporaryDirectory() as tmp:
            audio_wav: Optional[Path] = None
            if tl["voice_track"].events:
                audio_wav = tl["voice_track"].render_wav(Path(tmp) / "story_voice.wav", total_duration_s=total_video_s + 0.5)

            inputs: List[Tuple[Sequence[str], Optional[Union[str, Path]]]] = [
                (
                    [
                        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgra",
                        "-s", f"{self.width}x{self.height}", "-r", str(fps),
                    ],
                    None,
                )
            ]
            if audio_wav is not None:
                inputs.append(([], audio_wav))
                output_args = ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-c:a", "aac", "-b:a", "192k", "-shortest"]
            else:
                output_args = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf)]

            cmd, out = build_ffmpeg_command(
                inputs=inputs,
                output_args=output_args,
                output_path=out,
                allow_pipe=True,
            )

            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            for frame in self.iter_frames(fps=fps, hold_end_s=hold_end_s, speed=speed):
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            if proc.stderr:
                proc.stderr.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr}")
        return out
