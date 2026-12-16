"""Shared calligraphic stroke subdivision and per-vertex radius profile.

Used by both the Native C11 backend (``PackedStrokeBatch``) and the PyCairo
fallback (``draw_brush_strokes_progressive``) so both renderers produce
identical variable-width strokes with zero C11 ABI changes.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Point = Tuple[float, float]

# Fountain-pen nib edge orientation (~-35 deg in screen coordinates where +y is down):
# strokes moving perpendicular to the nib edge (down / down-right) are broad;
# strokes moving parallel to the nib edge (up-right) are thin hairlines.
_NIB_ANGLE_RAD = math.radians(-35.0)
_NIB_COS = math.cos(_NIB_ANGLE_RAD)
_NIB_SIN = math.sin(_NIB_ANGLE_RAD)


def subdivide_stroke(
    pts: Sequence[Sequence[float]],
    max_seg_len: float = 6.0,
) -> List[Point]:
    """Subdivide sparse 2-point or long straight strokes before width profiling.

    Preserves exact start and end coordinates and runs in O(N + L / max_seg_len).
    """
    n = len(pts)
    if n < 2:
        return [(float(p[0]), float(p[1])) for p in pts]

    max_seg = max(1.0, float(max_seg_len))
    out: List[Point] = [(float(pts[0][0]), float(pts[0][1]))]

    for i in range(n - 1):
        x0, y0 = float(pts[i][0]), float(pts[i][1])
        x1, y1 = float(pts[i + 1][0]), float(pts[i + 1][1])
        dx = x1 - x0
        dy = y1 - y0
        seg = math.hypot(dx, dy)
        if math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1) and math.isfinite(seg) and seg > 1e-5:
            if n == 2 and seg > 3.0:
                steps = min(512, max(6, int(math.ceil(seg / max_seg))))
            elif seg > max_seg:
                steps = min(512, int(math.ceil(seg / max_seg)))
            else:
                steps = 1
        else:
            steps = 1

        if steps > 1:
            inv_steps = 1.0 / steps
            for k in range(1, steps):
                t = k * inv_steps
                out.append((x0 + dx * t, y0 + dy * t))
        out.append((x1, y1))

    return out


def compute_stroke_profile(
    pts: Sequence[Sequence[float]],
    base_width: float,
    max_seg_len: float = 6.0,
) -> Tuple[List[Point], List[float], List[float], float]:
    """Subdivide a stroke and compute per-vertex calligraphic radii.

    Per-vertex width combines four deterministic factors:
      1. Entry and exit arc-length taper.
      2. Fountain-pen nib-angle orientation plus gentle downward pressure bias.
      3. Local discrete curvature ``kappa = turning_angle / local_arc_len`` (1/R on a circle).
      4. Curvature-coupled pen-speed factor (two-thirds power law: tighter curves slow the pen
         and deposit more ink).

    Returns ``(sub_pts, prefix_len, radii, eff_len)``.
    """
    sub_pts = subdivide_stroke(pts, max_seg_len=max_seg_len)
    m = len(sub_pts)
    bw = float(base_width)
    if m < 2:
        r_fallback = 0.5 * max(0.25, bw)
        return sub_pts, [0.0] * m, [r_fallback] * m, 1.0

    # Pass 1: segment vectors, lengths, unit tangents, and cumulative arc length
    seg_dx: List[float] = []
    seg_dy: List[float] = []
    seg_len: List[float] = []
    seg_tx: List[float] = []
    seg_ty: List[float] = []
    prefix_len: List[float] = [0.0]
    acc = 0.0

    for i in range(m - 1):
        dx = sub_pts[i + 1][0] - sub_pts[i][0]
        dy = sub_pts[i + 1][1] - sub_pts[i][1]
        seg = math.hypot(dx, dy)
        seg_dx.append(dx)
        seg_dy.append(dy)
        seg_len.append(seg)
        if math.isfinite(seg) and seg > 1e-6:
            inv = 1.0 / seg
            seg_tx.append(dx * inv)
            seg_ty.append(dy * inv)
        else:
            seg_tx.append(0.0)
            seg_ty.append(0.0)
        acc += seg if math.isfinite(seg) else 0.0
        prefix_len.append(acc)

    eff_len = acc if (math.isfinite(acc) and acc > 1.0) else 1.0

    # Pass 2: discrete curvature kappa[i] in 1/px at each vertex
    raw_kappa: List[float] = [0.0] * m
    if m >= 3:
        for i in range(1, m - 1):
            l0 = seg_len[i - 1]
            l1 = seg_len[i]
            ds = 0.5 * (l0 + l1)
            if l0 > 1e-6 and l1 > 1e-6 and ds > 1e-6:
                dot = seg_tx[i - 1] * seg_tx[i] + seg_ty[i - 1] * seg_ty[i]
                cross = abs(seg_tx[i - 1] * seg_ty[i] - seg_ty[i - 1] * seg_tx[i])
                dtheta = math.atan2(cross, dot)
                raw_kappa[i] = dtheta / ds
        raw_kappa[0] = raw_kappa[1]
        raw_kappa[m - 1] = raw_kappa[m - 2]

    # Light 3-point smoothing pass on curvature to prevent single-vertex spikes
    kappa: List[float] = list(raw_kappa)
    if m >= 4:
        for i in range(1, m - 1):
            kappa[i] = 0.25 * raw_kappa[i - 1] + 0.50 * raw_kappa[i] + 0.25 * raw_kappa[i + 1]
        kappa[0] = 0.75 * raw_kappa[0] + 0.25 * raw_kappa[1]
        kappa[m - 1] = 0.75 * raw_kappa[m - 1] + 0.25 * raw_kappa[m - 2]

    # Pass 3: per-vertex radius combining taper, nib angle, curvature, and pen speed
    taper_strength = min(1.0, acc / 12.0)
    radii: List[float] = []

    for i in range(m):
        # Smooth vertex unit tangent
        if i == 0:
            tx, ty = seg_tx[0], seg_ty[0]
        elif i == m - 1:
            tx, ty = seg_tx[m - 2], seg_ty[m - 2]
        else:
            tx = seg_tx[i - 1] + seg_tx[i]
            ty = seg_ty[i - 1] + seg_ty[i]
            tnorm = math.hypot(tx, ty)
            if tnorm > 1e-6:
                tx /= tnorm
                ty /= tnorm
            else:
                tx, ty = seg_tx[i], seg_ty[i]

        # 1. Entry & exit taper along normalized arc length u in [0, 1]
        u = min(1.0, max(0.0, prefix_len[i] / eff_len))
        s_val = math.sin(u * math.pi)
        taper_full = 0.64 + 0.42 * (s_val ** 0.40) if s_val > 0.0 else 0.64
        taper = 1.0 + taper_strength * (taper_full - 1.0)

        # 2. Nib-angle orientation + gentle downward pressure bias
        if abs(tx) + abs(ty) > 1e-6:
            nib_proj = abs(tx * _NIB_SIN - ty * _NIB_COS)
            down_bias = max(0.0, ty)
            nib_factor = 0.86 + 0.24 * nib_proj + 0.14 * down_bias
        else:
            nib_factor = 1.0

        # 3 & 4. Local discrete curvature & two-thirds power-law pen-speed factor
        ki = kappa[i]
        pen_speed = (1.0 + 18.0 * ki) ** (-1.0 / 3.0)
        curv_weight = 1.0 + 0.36 * (1.0 - pen_speed) + 0.18 * (ki / (ki + 0.05))

        w = bw * taper * nib_factor * curv_weight
        radii.append(0.5 * max(0.25, w))

    return sub_pts, prefix_len, radii, eff_len
