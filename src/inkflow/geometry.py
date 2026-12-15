"""Hand-drawn stroke geometry, splines, wobble, and chemistry/notebook primitives."""

import math
import numpy as np
from .palette import INK, CRIMSON

_CATMULL_ROM_BASIS_CACHE: dict[int, np.ndarray] = {}


def _hash_noise(i, seed=0):
    x = math.sin(i * 12.9898 + seed * 78.233) * 43758.5453
    return (x - math.floor(x)) * 2.0 - 1.0


def _catmull_rom_basis(samples_per_seg: int) -> np.ndarray:
    basis = _CATMULL_ROM_BASIS_CACHE.get(samples_per_seg)
    if basis is None:
        if samples_per_seg <= 0:
            basis = np.empty((0, 4), dtype=np.float64)
        else:
            t = np.arange(samples_per_seg, dtype=np.float64) / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            basis = 0.5 * np.column_stack(
                (
                    -t + 2.0 * t2 - t3,
                    2.0 - 5.0 * t2 + 3.0 * t3,
                    t + 4.0 * t2 - 3.0 * t3,
                    -t2 + t3,
                )
            )
        _CATMULL_ROM_BASIS_CACHE[samples_per_seg] = basis
    return basis


def _catmull_rom_chain_np(pts, samples_per_seg: int = 5) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    n = len(arr)
    if n < 3:
        return arr.copy()
    ext = np.empty((n + 2, 2), dtype=np.float64)
    ext[0] = arr[0]
    ext[1:-1] = arr
    ext[-1] = arr[-1]
    ctrl = np.stack((ext[:-3], ext[1:-2], ext[2:-1], ext[3:]), axis=1)
    basis = _catmull_rom_basis(samples_per_seg)
    interp = (basis @ ctrl).reshape(-1, 2)
    out = np.empty((len(interp) + 1, 2), dtype=np.float64)
    out[:-1] = interp
    out[-1] = arr[-1]
    return out


def catmull_rom_chain(pts, samples_per_seg=5):
    """Smooth a polyline with a Catmull-Rom spline."""
    if len(pts) < 3:
        return list(pts)
    out = _catmull_rom_chain_np(pts, samples_per_seg)
    return list(zip(out[:, 0].tolist(), out[:, 1].tolist()))


def _wobble_edge_taper(n: int) -> np.ndarray:
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    if n <= 4:
        return np.full(n, 0.5, dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    return np.minimum(1.0, np.minimum(idx / 3.0, (n - 1 - idx) / 3.0))


def _apply_hand_wobble_batch(xs, ys, idx, edge, seeds, amp):
    """Vectorized hand-tremor perturbation over flat coordinate arrays."""
    vx = np.sin((idx * 1.37) * 12.9898 + seeds * 78.233) * 43758.5453
    vy = np.sin((idx * 1.91) * 12.9898 + (seeds + 17) * 78.233) * 43758.5453
    nx = ((vx - np.floor(vx)) * 2.0 - 1.0) * amp * edge
    ny = ((vy - np.floor(vy)) * 2.0 - 1.0) * amp * edge
    return xs + nx, ys + ny


def add_hand_wobble(pts, amp=0.45, seed=1):
    """Apply deterministic organic hand-tremor perturbation tapered at stroke ends."""
    n = len(pts)
    if n < 2 or amp <= 0:
        return list(pts)
    arr = np.asarray(pts, dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    edge = _wobble_edge_taper(n)
    out_x, out_y = _apply_hand_wobble_batch(arr[:, 0], arr[:, 1], idx, edge, seed, amp)
    return list(zip(out_x.tolist(), out_y.tolist()))


def stroke_length(pts):
    """Compute Euclidean arc length of a 2D polyline."""
    n = len(pts)
    if n < 2:
        return 0.0
    if n == 2:
        return math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    if isinstance(pts, np.ndarray):
        diffs = pts[1:] - pts[:-1]
        return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
    it = iter(pts)
    px, py = next(it)
    total = 0.0
    hypot = math.hypot
    for x, y in it:
        total += hypot(x - px, y - py)
        px, py = x, y
    return total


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
