"""Hand-drawn stroke geometry, splines, wobble, and chemistry/notebook primitives."""

import math
from .palette import INK, CRIMSON


def _hash_noise(i, seed=0):
    x = math.sin(i * 12.9898 + seed * 78.233) * 43758.5453
    return (x - math.floor(x)) * 2.0 - 1.0


def _grad_noise_1d(u, seed=0):
    """Deterministic C2-smooth 1D gradient (Perlin) noise normalized to [-1, 1]."""
    i0 = math.floor(u)
    i1 = i0 + 1
    f = u - i0
    fade = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    g0 = _hash_noise(i0, seed)
    g1 = _hash_noise(i1, seed)
    v0 = g0 * f
    v1 = g1 * (f - 1.0)
    return 2.0 * (v0 + (v1 - v0) * fade)


def catmull_rom_chain(pts, samples_per_seg=5):
    """Smooth a polyline with a Catmull-Rom spline."""
    if len(pts) < 3:
        return list(pts)
    ext = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(pts[-1])
    return out


def add_hand_wobble(pts, amp=0.45, seed=1, wavelength=18.0):
    """Apply deterministic arc-length smooth hand-tremor perturbation tapered at stroke ends."""
    n = len(pts)
    if n < 2 or amp <= 0:
        return list(pts)

    cum = [0.0]
    for i in range(1, n):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = cum[-1]
    if not math.isfinite(total) or total < 1e-6:
        return list(pts)

    inv_wl = 1.0 / max(1.0, float(wavelength))
    taper_frac = 0.20
    out = []
    for i, (x, y) in enumerate(pts):
        s = cum[i]
        u = s / total
        if u <= 0.0 or u >= 1.0:
            edge = 0.0
        elif u < taper_frac:
            edge = 0.5 * (1.0 - math.cos(math.pi * (u / taper_frac)))
        elif u > 1.0 - taper_frac:
            edge = 0.5 * (1.0 - math.cos(math.pi * ((1.0 - u) / taper_frac)))
        else:
            edge = 1.0

        u_noise = s * inv_wl
        out.append(
            (
                x + _grad_noise_1d(u_noise, seed) * amp * edge,
                y + _grad_noise_1d(u_noise, seed + 17) * amp * edge,
            )
        )
    return out


def stroke_length(pts):
    """Compute Euclidean arc length of a 2D polyline."""
    return sum(
        math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
        for i in range(1, len(pts))
    )


def _circle_pts(cx, cy, r, n=14):
    return [
        (cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n))
        for i in range(n + 1)
    ]


def curved_arrow_strokes(p0, p1, bend=0.28, head_size=14, color=CRIMSON, width=2.4, seed=1):
    """Build a hand-drawn curved quadratic arrow (ideal for electron-pushing mechanisms)."""
    x0, y0 = p0
    x1, y1 = p1
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy) + 1e-6
    ctrl = (mx - dy / dist * dist * bend, my + dx / dist * dist * bend)
    shaft = [
        (
            (1 - i / 20) ** 2 * x0 + 2 * (1 - i / 20) * (i / 20) * ctrl[0] + (i / 20) ** 2 * x1,
            (1 - i / 20) ** 2 * y0 + 2 * (1 - i / 20) * (i / 20) * ctrl[1] + (i / 20) ** 2 * y1,
        )
        for i in range(21)
    ]
    shaft = add_hand_wobble(shaft, 0.55, seed)
    ang = math.atan2(y1 - shaft[-3][1], x1 - shaft[-3][0])
    h1 = (x1 - head_size * math.cos(ang - 0.50), y1 - head_size * math.sin(ang - 0.50))
    h2 = (x1 - head_size * math.cos(ang + 0.50), y1 - head_size * math.sin(ang + 0.50))
    return [
        {"pts": shaft, "color": color, "width": width},
        {"pts": [h1, (x1, y1), h2], "color": color, "width": width},
    ]


def lone_pair_strokes(cx, cy, vertical=False, spacing=9.0, color=CRIMSON, width=3.8):
    """Draw two crisp ink dots representing a lone pair of electrons."""
    if vertical:
        p1, p2 = (cx, cy - spacing * 0.5), (cx, cy + spacing * 0.5)
    else:
        p1, p2 = (cx - spacing * 0.5, cy), (cx + spacing * 0.5, cy)
    return [
        {"pts": [p1, (p1[0] + 1.5, p1[1] + 0.5)], "color": color, "width": width},
        {"pts": [p2, (p2[0] + 1.5, p2[1] + 0.5)], "color": color, "width": width},
    ]


def hand_box_strokes(x0, y0, x1, y1, color=INK, width=2.3, seed=1):
    """Build four hand-wobbled box border strokes."""
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    out = []
    for k, (p0, p1) in enumerate(zip(corners[:-1], corners[1:])):
        pts = [
            (p0[0] + (p1[0] - p0[0]) * i / 12, p0[1] + (p1[1] - p0[1]) * i / 12)
            for i in range(13)
        ]
        out.append({"pts": add_hand_wobble(pts, 0.65, seed + k * 7), "color": color, "width": width})
    return out


def hand_underline_strokes(x0, x1, y, double=False, color=CRIMSON, width=2.8, seed=1):
    """Build a single or double slightly arched editorial underline."""
    res = []
    for k in range(2 if double else 1):
        yk = y + k * 6.0
        pts = [
            (
                x0 + (x1 - x0) * (i / 16),
                yk + math.sin((i / 16) * math.pi) * (-1.6 if k == 0 else 1.1),
            )
            for i in range(17)
        ]
        res.append({"pts": add_hand_wobble(pts, 0.7, seed + k * 13), "color": color, "width": width})
    return res


def hand_line_stroke(p0, p1, color=INK, width=2.2, seed=1):
    """Build a single hand-sketched line segment."""
    pts = [
        (p0[0] + (p1[0] - p0[0]) * i / 10, p0[1] + (p1[1] - p0[1]) * i / 10)
        for i in range(11)
    ]
    return [{"pts": add_hand_wobble(pts, 0.45, seed), "color": color, "width": width}]


def hand_polygon_ring_strokes(
    cx,
    cy,
    radius,
    sides=5,
    start_angle_deg=-90,
    double_edges=None,
    color=INK,
    width=2.6,
    seed=1,
):
    """Draw a hand-sketched organic ring (e.g., cyclopentenone or benzene) with optional inner double bonds."""
    double_edges = double_edges or []
    verts = []
    for i in range(sides):
        a = math.radians(start_angle_deg + i * (360.0 / sides))
        verts.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    strokes = []
    for i in range(sides):
        p0, p1 = verts[i], verts[(i + 1) % sides]
        pts = [
            (p0[0] + (p1[0] - p0[0]) * k / 10, p0[1] + (p1[1] - p0[1]) * k / 10)
            for k in range(11)
        ]
        strokes.append({"pts": add_hand_wobble(pts, 0.45, seed + i * 5), "color": color, "width": width})
        if i in double_edges:
            q0 = (
                p0[0] + (cx - p0[0]) * 0.18 + (p1[0] - p0[0]) * 0.12,
                p0[1] + (cy - p0[1]) * 0.18 + (p1[1] - p0[1]) * 0.12,
            )
            q1 = (
                p1[0] + (cx - p1[0]) * 0.18 - (p1[0] - p0[0]) * 0.12,
                p1[1] + (cy - p1[1]) * 0.18 - (p1[1] - p0[1]) * 0.12,
            )
            dpts = [
                (q0[0] + (q1[0] - q0[0]) * k / 8, q0[1] + (q1[1] - q0[1]) * k / 8)
                for k in range(9)
            ]
            strokes.append(
                {"pts": add_hand_wobble(dpts, 0.35, seed + i * 11 + 3), "color": color, "width": width * 0.9}
            )
    return strokes, verts
