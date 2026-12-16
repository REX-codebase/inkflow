"""2.5D extruded cardstock country maps (PaperMap3D) & folding pop-up landmarks (PopUpStage) (InkFlow v0.8.0, SPEC-02)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import add_hand_wobble, hand_line_stroke
from .glyphs import build_handwriting_strokes, measure_line_width
from .palette import CRIMSON, INK, ROYAL, SEPIA, TEAL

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


# Normalized [-1, 1] x [-1, 1] stylized editorial outlines + key landmark coordinates
_REGION_POLYGONS: Dict[str, List[Point]] = {
    "india": [
        (-0.20, -0.95), (-0.02, -0.98), (0.14, -0.86), (0.12, -0.72),
        (0.24, -0.60), (0.48, -0.46), (0.72, -0.44), (0.92, -0.52),
        (0.98, -0.36), (0.84, -0.22), (0.68, -0.26), (0.58, -0.10),
        (0.46, 0.04), (0.30, 0.24), (0.14, 0.46), (0.04, 0.72),
        (-0.08, 0.96), (-0.20, 0.84), (-0.30, 0.56), (-0.42, 0.28),
        (-0.52, 0.06), (-0.72, 0.02), (-0.82, -0.14), (-0.64, -0.24),
        (-0.74, -0.38), (-0.54, -0.56), (-0.36, -0.70), (-0.34, -0.84),
    ],
    "europe": [
        (-0.88, 0.36), (-0.82, 0.08), (-0.64, -0.02), (-0.52, -0.22),
        (-0.34, -0.42), (-0.16, -0.78), (0.10, -0.92), (0.36, -0.82),
        (0.68, -0.64), (0.92, -0.32), (0.86, 0.14), (0.64, 0.34),
        (0.46, 0.56), (0.28, 0.46), (0.12, 0.68), (-0.02, 0.44),
        (-0.24, 0.38), (-0.42, 0.46), (-0.68, 0.58),
    ],
    "japan": [
        (0.46, -0.92), (0.68, -0.78), (0.52, -0.54), (0.38, -0.32),
        (0.28, 0.02), (0.10, 0.30), (-0.18, 0.52), (-0.56, 0.76),
        (-0.74, 0.68), (-0.48, 0.40), (-0.16, 0.16), (0.06, -0.14),
        (0.18, -0.48), (0.28, -0.78),
    ],
    "usa": [
        (-0.92, -0.44), (-0.40, -0.48), (0.18, -0.44), (0.56, -0.34),
        (0.92, -0.50), (0.96, -0.26), (0.78, 0.04), (0.68, 0.36),
        (0.62, 0.62), (0.48, 0.42), (0.16, 0.38), (-0.04, 0.58),
        (-0.24, 0.36), (-0.58, 0.34), (-0.84, 0.18), (-0.94, -0.12),
    ],
    "silk_road": [
        (-0.94, -0.38), (-0.52, -0.56), (-0.04, -0.62), (0.48, -0.58),
        (0.94, -0.42), (0.92, 0.12), (0.62, 0.46), (0.26, 0.56),
        (-0.08, 0.44), (-0.44, 0.32), (-0.82, 0.24),
    ],
}

_REGION_CITIES: Dict[str, Dict[str, Point]] = {
    "india": {
        "kashmir": (-0.08, -0.82),
        "delhi": (-0.10, -0.44),
        "jaipur": (-0.28, -0.34),
        "surat": (-0.50, -0.06),
        "mumbai": (-0.44, 0.12),
        "bengal": (0.42, -0.14),
        "kolkata": (0.44, -0.10),
        "calcutta": (0.44, -0.10),
        "plassey": (0.42, -0.18),
        "chennai": (0.08, 0.48),
        "kochi": (-0.18, 0.68),
    },
    "europe": {
        "london": (-0.52, -0.12),
        "paris": (-0.42, 0.08),
        "rome": (0.04, 0.44),
        "berlin": (-0.06, -0.12),
        "vienna": (0.12, 0.06),
        "constantinople": (0.54, 0.38),
    },
    "silk_road": {
        "venice": (-0.78, -0.10),
        "constantinople": (-0.56, -0.04),
        "baghdad": (-0.36, 0.16),
        "samarkand": (-0.06, -0.14),
        "delhi": (0.14, 0.28),
        "bengal": (0.36, 0.32),
        "xian": (0.64, -0.08),
        "canton": (0.72, 0.26),
    },
    "japan": {
        "tokyo": (0.18, 0.06),
        "kyoto": (-0.06, 0.22),
        "osaka": (-0.10, 0.28),
        "nagasaki": (-0.54, 0.62),
    },
    "usa": {
        "new_york": (0.76, -0.18),
        "washington": (0.68, -0.04),
        "chicago": (0.28, -0.18),
        "san_francisco": (-0.86, 0.02),
        "texas": (-0.06, 0.36),
    },
}


class PaperMap3D:
    """2.5D extruded cardstock map helper that projects normalized region coords into canvas pixels."""

    def __init__(
        self,
        region: str = "india",
        cx: float = 600.0,
        cy: float = 540.0,
        scale: float = 340.0,
        tilt_y: float = 0.78,
        extrude_px: float = 18.0,
        fill_color: Color = (0.94, 0.87, 0.72),
        edge_color: Color = (0.68, 0.57, 0.42),
        border_color: Color = INK,
        custom_polygon: Optional[Sequence[Point]] = None,
        custom_cities: Optional[Dict[str, Point]] = None,
        seed: int = 42,
    ) -> None:
        key = region.lower().strip()
        self.region = key
        self.cx = float(cx)
        self.cy = float(cy)
        self.scale = float(scale)
        self.tilt_y = float(tilt_y)
        self.extrude_px = float(extrude_px)
        self.fill_color = fill_color
        self.edge_color = edge_color
        self.border_color = border_color
        self.seed = int(seed)
        self.norm_poly = list(custom_polygon) if custom_polygon is not None else list(_REGION_POLYGONS.get(key, _REGION_POLYGONS["india"]))
        self.norm_cities = dict(custom_cities) if custom_cities is not None else dict(_REGION_CITIES.get(key, {}))

    def project(self, nx: float, ny: float) -> Point:
        """Project normalized map coordinates into tilted 2.5D cardstock surface pixels."""
        # Subtle isometric shear + vertical foreshortening
        px = self.cx + (nx + 0.10 * ny) * self.scale
        py = self.cy + ny * self.scale * self.tilt_y
        return (px, py)

    def city_point(self, name: str) -> Point:
        k = name.lower().strip().replace(" ", "_")
        if k in self.norm_cities:
            return self.project(*self.norm_cities[k])
        return (self.cx, self.cy)

    def build_items(self) -> List[RawItem]:
        """Return ordered InkFlow scene items: hand-inked border, multiply washes/shadow, and internal relief."""
        top_pts = [self.project(nx, ny) for nx, ny in self.norm_poly]
        ex = self.extrude_px * 0.45
        ey = self.extrude_px

        # Extruded cardstock thickness silhouette & cast shadow
        sh_pts = [(x + ex * 1.9, y + ey * 1.55) for x, y in top_pts]
        edge_pts = [(x + ex, y + ey) for x, y in top_pts]

        # 1. Hand-wobbled outer border stroke + extruded rim outline (drawn BEFORE washes)
        closed = top_pts + [top_pts[0]]
        border_wob = add_hand_wobble(closed, amp=1.4, seed=self.seed)
        edge_closed = edge_pts + [edge_pts[0]]
        rim_wob = add_hand_wobble(edge_closed, amp=1.0, seed=self.seed + 7)
        outline_strokes: List[Any] = [
            (rim_wob, SEPIA, 1.8),
            (border_wob, self.border_color, 2.8),
        ]

        items: List[RawItem] = [
            ("strokes", _tag_strokes(outline_strokes, "outline")),
            # 2. Multiply washes & cast shadow
            ("poly", (sh_pts, (0.18, 0.16, 0.14), 0.16, "multiply")),
            ("poly", (edge_pts, self.edge_color, 0.92, "multiply")),
            ("poly", (top_pts, self.fill_color, 0.95, "multiply")),
        ]

        # 3. Subtle internal relief lines (e.g. Himalayan ridge + Ganges for India)
        if self.region == "india":
            himalaya = [self.project(nx, ny) for nx, ny in [(-0.18, -0.78), (0.05, -0.68), (0.34, -0.50), (0.64, -0.44)]]
            ganges = [self.project(nx, ny) for nx, ny in [(-0.08, -0.46), (0.14, -0.34), (0.32, -0.22), (0.44, -0.10)]]
            relief_strokes: List[Any] = [
                (add_hand_wobble(himalaya, amp=2.2, seed=self.seed + 13), SEPIA, 2.2),
                (add_hand_wobble(ganges, amp=1.8, seed=self.seed + 19), TEAL, 1.8),
            ]
            items.append(("strokes", _tag_strokes(relief_strokes, "detail")))

        return _norm_items(items)


def build_arc_3d_items(
    p0: Point,
    p1: Point,
    apex_h: float = 120.0,
    color: Color = CRIMSON,
    width: float = 3.2,
    dashed: bool = True,
    seed: int = 42,
) -> List[RawItem]:
    """Build a 3D parabolic trade/flight arc curving above a PaperMap3D with ground shadow projection."""
    x0, y0 = p0
    x1, y1 = p1
    items: List[RawItem] = []

    # Ground shadow projection line (faint grey dashed)
    sh_strokes: List[Tuple[List[Point], Color, float]] = []
    n_sh = 10
    for i in range(0, n_sh, 2):
        u0, u1 = i / n_sh, min(1.0, (i + 0.65) / n_sh)
        a = (x0 + (x1 - x0) * u0, y0 + (y1 - y0) * u0)
        b = (x0 + (x1 - x0) * u1, y0 + (y1 - y0) * u1)
        sh_strokes.append(([a, b], (0.55, 0.53, 0.50), 1.6))
    items.append(("strokes", sh_strokes))

    # Elevated 3D parabolic curve
    ts = np.linspace(0.0, 1.0, 48)
    arc_pts = [
        (float(x0 + (x1 - x0) * t), float(y0 + (y1 - y0) * t - 4.0 * apex_h * t * (1.0 - t)))
        for t in ts
    ]
    arc_strokes: List[Tuple[List[Point], Color, float]] = []
    if dashed:
        dash_len = 5
        gap_len = 3
        idx = 0
        while idx < len(arc_pts) - 1:
            end = min(len(arc_pts), idx + dash_len)
            if end - idx >= 2:
                arc_strokes.append((arc_pts[idx:end], color, width))
            idx += dash_len + gap_len
    else:
        arc_strokes.append((add_hand_wobble(arc_pts, amp=1.0, seed=seed), color, width))

    # Arrowhead at destination
    dx = arc_pts[-1][0] - arc_pts[-4][0]
    dy = arc_pts[-1][1] - arc_pts[-4][1]
    ang = math.atan2(dy, dx)
    hl = 14.0
    p_end = arc_pts[-1]
    h1 = (p_end[0] - hl * math.cos(ang - 0.45), p_end[1] - hl * math.sin(ang - 0.45))
    h2 = (p_end[0] - hl * math.cos(ang + 0.45), p_end[1] - hl * math.sin(ang + 0.45))
    arc_strokes.append(([h1, p_end, h2], color, width))

    items.append(("strokes", arc_strokes))
    return _norm_items(items)


def build_map_pin_items(
    x: float,
    y: float,
    label: Optional[str] = None,
    color: Color = CRIMSON,
    label_color: Color = INK,
    seed: int = 42,
) -> List[RawItem]:
    """Build a tactile crimson enamel map pushpin with cast shadow and optional handwritten label."""
    # Pin needle goes up-right from (x, y) to head at (x + 8, y - 22)
    hx, hy = x + 7.0, y - 22.0
    r = 8.5
    ang = np.linspace(0.0, 2.0 * math.pi, 18)
    head_poly = [(float(hx + r * math.cos(a)), float(hy + r * math.sin(a))) for a in ang]
    sh_poly = [(x + 12.0, y + 4.0), (x + 22.0, y - 2.0), (x + 16.0, y + 7.0), (x, y + 2.0)]

    outline_strokes: List[Any] = [
        ([(x, y), (hx, hy)], (0.28, 0.28, 0.30), 2.4),
        (head_poly + [head_poly[0]], INK, 1.8),
    ]
    items: List[RawItem] = [
        ("strokes", _tag_strokes(outline_strokes, "outline")),
        ("poly", (sh_poly, (0.15, 0.14, 0.13), 0.22, "multiply")),
        ("poly", (head_poly, color, 0.96, "multiply")),
    ]
    if label:
        label_strokes = build_handwriting_strokes(label, x=x + 18.0, y=y - 26.0, size=23.0, color=label_color, width=2.0, seed=seed)
        if label_strokes:
            items.append(("strokes", _tag_strokes(label_strokes, "text")))
    return _norm_items(items)


def build_popup_landmark_items(
    kind: str,
    cx: float,
    cy: float,
    scale: float = 150.0,
    color: Color = INK,
    fill_color: Color = (0.97, 0.94, 0.87),
    accent: Color = CRIMSON,
    label: Optional[str] = None,
    seed: int = 42,
) -> List[RawItem]:
    """Build a 2.5D folding paper-cutout landmark (temple, ship, gavel, parliament, castle) on a page crease."""
    k = kind.lower().strip()
    s = float(scale)
    items: List[RawItem] = []

    # Base fold crease + angled shadow on paper
    crease_y = cy + 0.38 * s
    sh_poly = [
        (cx - 0.52 * s, crease_y),
        (cx + 0.52 * s, crease_y),
        (cx + 0.68 * s, crease_y + 0.22 * s),
        (cx - 0.34 * s, crease_y + 0.22 * s),
    ]
    outline_strokes: List[Any] = [
        # Fold crease score line
        (hand_line_stroke((cx - 0.68 * s, crease_y), (cx + 0.68 * s, crease_y), color=SEPIA, width=1.6, seed=seed)[0]),
    ]
    wash_items: List[RawItem] = [
        ("poly", (sh_poly, (0.16, 0.15, 0.14), 0.16, "multiply")),
    ]
    detail_strokes: List[Any] = []

    if k == "ship":
        # Classic East India trading sailing ship cutout
        hull = [
            (cx - 0.44 * s, crease_y - 0.14 * s),
            (cx + 0.46 * s, crease_y - 0.16 * s),
            (cx + 0.32 * s, crease_y),
            (cx - 0.32 * s, crease_y),
        ]
        sail1 = [
            (cx - 0.14 * s, crease_y - 0.18 * s),
            (cx - 0.22 * s, crease_y - 0.64 * s),
            (cx + 0.04 * s, crease_y - 0.58 * s),
            (cx + 0.02 * s, crease_y - 0.18 * s),
        ]
        sail2 = [
            (cx + 0.08 * s, crease_y - 0.18 * s),
            (cx + 0.08 * s, crease_y - 0.56 * s),
            (cx + 0.32 * s, crease_y - 0.48 * s),
            (cx + 0.26 * s, crease_y - 0.18 * s),
        ]
        outline_strokes.extend([
            (add_hand_wobble(hull + [hull[0]], amp=1.3, seed=seed + 1), color, 2.6),
            (add_hand_wobble(sail1 + [sail1[0]], amp=1.2, seed=seed + 2), color, 2.3),
            (add_hand_wobble(sail2 + [sail2[0]], amp=1.2, seed=seed + 3), color, 2.3),
        ])
        wash_items.extend([
            ("poly", (hull, (0.72, 0.56, 0.40), 0.88, "multiply")),
            ("poly", (sail1, fill_color, 0.94, "multiply")),
            ("poly", (sail2, fill_color, 0.94, "multiply")),
        ])
        detail_strokes.extend([
            ([(cx - 0.08 * s, crease_y - 0.16 * s), (cx - 0.08 * s, crease_y - 0.78 * s)], color, 2.6),
            ([(cx + 0.16 * s, crease_y - 0.16 * s), (cx + 0.16 * s, crease_y - 0.66 * s)], color, 2.4),
            # Red pennant flag
            ([(cx - 0.08 * s, crease_y - 0.78 * s), (cx + 0.10 * s, crease_y - 0.73 * s), (cx - 0.08 * s, crease_y - 0.68 * s)], accent, 2.4),
        ])
    elif k == "gavel":
        head = [
            (cx - 0.28 * s, crease_y - 0.58 * s),
            (cx + 0.10 * s, crease_y - 0.72 * s),
            (cx + 0.20 * s, crease_y - 0.48 * s),
            (cx - 0.18 * s, crease_y - 0.34 * s),
        ]
        block = [
            (cx - 0.36 * s, crease_y - 0.12 * s),
            (cx + 0.36 * s, crease_y - 0.12 * s),
            (cx + 0.40 * s, crease_y),
            (cx - 0.40 * s, crease_y),
        ]
        outline_strokes.extend([
            (add_hand_wobble(block + [block[0]], amp=1.0, seed=seed + 1), color, 2.6),
            (add_hand_wobble(head + [head[0]], amp=1.1, seed=seed + 2), color, 2.6),
            ([(cx + 0.02 * s, crease_y - 0.46 * s), (cx + 0.44 * s, crease_y - 0.16 * s)], color, 4.2),
        ])
        wash_items.extend([
            ("poly", (block, (0.76, 0.60, 0.44), 0.90, "multiply")),
            ("poly", (head, (0.64, 0.44, 0.30), 0.92, "multiply")),
        ])
    else:
        # Default: tiered ancient temple / monument silhouette
        tiers = [
            (-0.42, 0.0, -0.36, -0.22),
            (-0.32, -0.22, -0.26, -0.42),
            (-0.22, -0.42, -0.14, -0.60),
            (-0.12, -0.60, 0.0, -0.78),
        ]
        body_poly = [
            (cx - 0.42 * s, crease_y),
            (cx - 0.34 * s, crease_y - 0.24 * s),
            (cx - 0.24 * s, crease_y - 0.44 * s),
            (cx - 0.14 * s, crease_y - 0.62 * s),
            (cx, crease_y - 0.80 * s),
            (cx + 0.14 * s, crease_y - 0.62 * s),
            (cx + 0.24 * s, crease_y - 0.44 * s),
            (cx + 0.34 * s, crease_y - 0.24 * s),
            (cx + 0.42 * s, crease_y),
        ]
        outline_strokes.append((add_hand_wobble(body_poly + [body_poly[0]], amp=1.2, seed=seed + 1), color, 2.6))
        wash_items.append(("poly", (body_poly, fill_color, 0.94, "multiply")))
        for (_, y0, _, y1) in tiers[:3]:
            w_f = 0.34 + 0.25 * y1
            detail_strokes.append(([(cx - w_f * s, crease_y + y1 * s), (cx + w_f * s, crease_y + y1 * s)], SEPIA, 1.8))
        # Arched doorway
        door = [(cx - 0.10 * s, crease_y), (cx - 0.10 * s, crease_y - 0.18 * s), (cx, crease_y - 0.24 * s), (cx + 0.10 * s, crease_y - 0.18 * s), (cx + 0.10 * s, crease_y)]
        detail_strokes.append((door, accent, 2.4))

    items.append(("strokes", _tag_strokes(outline_strokes, "outline")))
    items.extend(wash_items)
    if detail_strokes:
        items.append(("strokes", _tag_strokes(detail_strokes, "detail")))

    if label:
        lw = measure_line_width(label, size=24.0)
        label_strokes = build_handwriting_strokes(label, x=cx - 0.5 * lw, y=crease_y + 18.0, size=24.0, color=color, width=2.1, seed=seed + 9)
        if label_strokes:
            items.append(("strokes", _tag_strokes(label_strokes, "text")))
    return _norm_items(items)
