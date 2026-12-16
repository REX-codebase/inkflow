"""InkFlow 2.5D Paper-Illusion Engine (IF-25D-IMPL-01 / 02 / 03).

Creates tactile 3D depth illusions purely on flat 2D rag paper using InkFlow's
existing single-pen stroke pipeline plus the additive ``"poly"`` mask layer
(``paper_copy``, ``multiply``, ``alpha_over``) — zero OpenGL void, zero legacy
API breakage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .geometry import add_hand_wobble, catmull_rom_chain, curved_arrow_strokes, hand_line_stroke
from .palette import CRIMSON, GOLD, HL_BLUE, HL_YELLOW, INK, PURPLE, ROYAL, SEPIA, TEAL

Color = Tuple[float, float, float]
Point2D = Tuple[float, float]
Vec3 = Tuple[float, float, float]
SceneItemSpec = Tuple[str, Any, float]


def _dot3(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub3(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross3(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm3(v: Vec3) -> Vec3:
    m = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if m < 1e-9:
        return (0.0, 0.0, 1.0)
    return (v[0] / m, v[1] / m, v[2] / m)


@dataclass(frozen=True)
class Camera25D:
    """Orthographic / weak-perspective 3D-to-2D paper drafting camera."""

    cx: float
    cy: float
    scale: float = 120.0
    yaw_deg: float = 35.0
    pitch_deg: float = 26.0
    perspective: float = 0.0
    z_range: float = 2.0

    def rotate(self, x: float, y: float, z: float) -> Vec3:
        """Apply R(yaw, pitch) = R_x(pitch) * R_y(yaw) in right-handed space (+Y up, +Z toward viewer)."""
        ty = math.radians(self.yaw_deg)
        tp = math.radians(self.pitch_deg)
        cy, sy = math.cos(ty), math.sin(ty)
        cp, sp = math.cos(tp), math.sin(tp)

        # Rotate around Y (yaw)
        x1 = x * cy + z * sy
        y1 = y
        z1 = -x * sy + z * cy

        # Rotate around X (pitch)
        x2 = x1
        y2 = y1 * cp - z1 * sp
        z2 = y1 * sp + z1 * cp
        return (x2, y2, z2)

    def project(self, x: float, y: float, z: float) -> Tuple[float, float, float]:
        """Project 3D model point to canvas ``(u, v, z_depth)`` where larger z_depth is closer."""
        rx, ry, rz = self.rotate(x, y, z)
        persp = 1.0 / max(0.35, 1.0 - self.perspective * rz) if self.perspective > 0.0 else 1.0
        u = self.cx + rx * self.scale * persp
        v = self.cy - ry * self.scale * persp
        return (u, v, rz)

    def depth_width(self, z_depth: float, w_base: float = 2.4) -> float:
        """Depth-modulated ink weight: w(z) = w_base * clamp(1 + 0.35 * z_norm, 0.55, 1.45)."""
        z_norm = max(-1.0, min(1.0, z_depth / max(1e-4, self.z_range)))
        factor = max(0.55, min(1.45, 1.0 + 0.35 * z_norm))
        return w_base * factor


def dashed_stroke(
    p0: Point2D,
    p1: Point2D,
    dash: float = 8.0,
    gap: float = 6.0,
    color: Color = CRIMSON,
    width: float = 1.6,
    wobble: float = 0.25,
    seed: int = 1,
) -> List[Dict[str, Any]]:
    """Emit a hand-wobbled dashed construction stroke between ``p0`` and ``p1``."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return []
    ux, uy = dx / dist, dy / dist
    strokes: List[Dict[str, Any]] = []
    pos = 0.0
    idx = 0
    while pos < dist:
        end = min(dist, pos + dash)
        if end - pos >= 1.2:
            a = (p0[0] + ux * pos, p0[1] + uy * pos)
            b = (p0[0] + ux * end, p0[1] + uy * end)
            mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
            pts = add_hand_wobble([a, mid, b], amp=wobble, seed=seed + idx * 13)
            strokes.append({"pts": pts, "color": color, "width": width})
        pos += dash + gap
        idx += 1
    return strokes


def paper_knockout_poly(p0: Point2D, p1: Point2D, width: float = 8.0, trim: float = 4.0) -> Dict[str, Any]:
    """Create a ``paper_copy`` oriented quad around segment ``p0->p1`` for crisp crossing halos."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return {"pts": [], "mode": "paper_copy", "alpha": 1.0}
    ux, uy = dx / dist, dy / dist
    t = min(trim, dist * 0.25)
    ax, ay = p0[0] + ux * t, p0[1] + uy * t
    bx, by = p1[0] - ux * t, p1[1] - uy * t
    nx, ny = -uy * (width * 0.5), ux * (width * 0.5)
    return {
        "pts": [
            (ax + nx, ay + ny),
            (bx + nx, by + ny),
            (bx - nx, by - ny),
            (ax - nx, ay - ny),
        ],
        "mode": "paper_copy",
        "alpha": 1.0,
    }


def _clip_segment_to_convex_poly(
    p0: Point2D,
    p1: Point2D,
    poly: Sequence[Point2D],
) -> Optional[Tuple[Point2D, Point2D]]:
    """Cyrus-Beck / Sutherland-Hodgman line segment clip against a 2D convex polygon."""
    n = len(poly)
    if n < 3:
        return None
    # Determine polygon winding (signed area)
    area2 = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    sign = 1.0 if area2 >= 0.0 else -1.0

    t0, t1 = 0.0, 1.0
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    for i in range(n):
        ex0, ey0 = poly[i]
        ex1, ey1 = poly[(i + 1) % n]
        # Inward normal
        nx = -(ey1 - ey0) * sign
        ny = (ex1 - ex0) * sign
        num = nx * (p0[0] - ex0) + ny * (p0[1] - ey0)
        den = -(nx * dx + ny * dy)
        if abs(den) < 1e-9:
            if num < 0.0:
                return None
        else:
            t = num / den
            if den > 0.0:
                t1 = min(t1, t)
            else:
                t0 = max(t0, t)
            if t0 > t1:
                return None
    return (
        (p0[0] + dx * t0, p0[1] + dy * t0),
        (p0[0] + dx * t1, p0[1] + dy * t1),
    )


def hatch_polygon_strokes(
    poly: Sequence[Point2D],
    spacing_px: float = 7.0,
    angle_deg: float = 42.0,
    color: Color = INK,
    width: float = 1.15,
    cross: bool = False,
    seed: int = 10,
) -> List[Dict[str, Any]]:
    """Generate fountain-pen cross-hatching strokes clipped cleanly to a 2D convex face polygon."""
    if len(poly) < 3 or spacing_px <= 1.0:
        return []
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    max_r = max(math.hypot(p[0] - cx, p[1] - cy) for p in poly) + spacing_px

    angles = [angle_deg, angle_deg + 88.0] if cross else [angle_deg]
    strokes: List[Dict[str, Any]] = []
    idx = 0
    for a_deg in angles:
        rad = math.radians(a_deg)
        tx, ty = math.cos(rad), math.sin(rad)
        nx, ny = -ty, tx
        k_max = int(max_r / spacing_px) + 1
        for k in range(-k_max, k_max + 1):
            off = k * spacing_px
            ox, oy = cx + nx * off, cy + ny * off
            seg = _clip_segment_to_convex_poly(
                (ox - tx * max_r * 1.5, oy - ty * max_r * 1.5),
                (ox + tx * max_r * 1.5, oy + ty * max_r * 1.5),
                poly,
            )
            if seg is None:
                continue
            a, b = seg
            if math.hypot(b[0] - a[0], b[1] - a[1]) < 3.0:
                continue
            mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
            pts = add_hand_wobble([a, mid, b], amp=0.35, seed=seed + idx * 7)
            strokes.append({"pts": pts, "color": color, "width": width})
            idx += 1
    return strokes


# ============================================================================
# 1. CODEX PERSPECTIVE POLYHEDRA + HIDDEN BACK-EDGES + CROSS-HATCHING (SPEC 04)
# ============================================================================
def cube_mesh(half: float = 0.85) -> Tuple[List[Vec3], List[Tuple[int, int, int, int]]]:
    """Return unit-scaled cube vertices and outward-wound quad faces."""
    h = half
    verts: List[Vec3] = [
        (-h, -h, -h), (h, -h, -h), (h, h, -h), (-h, h, -h),
        (-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h),
    ]
    faces = [
        (4, 5, 6, 7),  # +Z front
        (1, 0, 3, 2),  # -Z back
        (5, 1, 2, 6),  # +X right
        (0, 4, 7, 3),  # -X left
        (7, 6, 2, 3),  # +Y top
        (0, 1, 5, 4),  # -Y bottom
    ]
    return verts, faces


def octahedron_mesh(radius: float = 1.15) -> Tuple[List[Vec3], List[Tuple[int, int, int]]]:
    """Return octahedron vertices and outward-wound triangular faces."""
    r = radius
    verts: List[Vec3] = [
        (0.0, r, 0.0), (r, 0.0, 0.0), (0.0, 0.0, r),
        (-r, 0.0, 0.0), (0.0, 0.0, -r), (0.0, -r, 0.0),
    ]
    faces = [
        (0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 1, 4),
        (5, 1, 2), (5, 2, 3), (5, 3, 4), (5, 4, 1),
    ]
    return verts, faces


def polyhedron_items(
    vertices: Sequence[Vec3],
    faces: Sequence[Sequence[int]],
    cam: Camera25D,
    ink_color: Color = INK,
    hidden_color: Color = CRIMSON,
    wash_color: Optional[Color] = HL_YELLOW,
    shadow_color: Color = (0.58, 0.60, 0.66),
    w_base: float = 2.6,
    hatch: bool = True,
    cast_shadow: bool = True,
    opaque_faces: bool = True,
    light_dir: Vec3 = (-0.55, 0.65, 0.52),
    seed: int = 1,
) -> List[SceneItemSpec]:
    """Compile a 3D polyhedron into InkFlow ``schedule_sequential()`` items.

    Emits:
      1. Optional invisible rag-paper occlusion mask (``MODE_PAPER_COPY``, ``animate=False``)
      2. Crimson dashed hidden back-edges (``role="outline"``)
      3. Depth-weighted solid front & bold ``1.35x`` silhouette ink edges (``role="outline"``)
      4. Translucent multiply watercolor face washes for lit front faces (``role="wash"``)
      5. Soft parallel cast shadow polygon on the ruled paper (``MODE_MULTIPLY``, ``role="wash"``)
      6. Clipped fountain-pen cross-hatching proportional to ``1 - dot(N, L)`` (``role="hatch"``)
    """
    L = _norm3(light_dir)
    proj = [cam.project(*v) for v in vertices]
    rot = [cam.rotate(*v) for v in vertices]

    # Classify face visibility via rotated face normal (+Z faces viewer)
    face_vis: List[bool] = []
    face_nl: List[float] = []
    for f in faces:
        a, b, c = rot[f[0]], rot[f[1]], rot[f[2]]
        n = _norm3(_cross3(_sub3(b, a), _sub3(c, a)))
        vis = n[2] > 0.0
        face_vis.append(vis)
        face_nl.append(max(0.0, min(1.0, _dot3(n, L))))

    # Build edge -> adjacent face indices
    edge_faces: Dict[Tuple[int, int], List[int]] = {}
    for fi, f in enumerate(faces):
        m = len(f)
        for k in range(m):
            u, v = f[k], f[(k + 1) % m]
            key = (u, v) if u < v else (v, u)
            edge_faces.setdefault(key, []).append(fi)

    items: List[SceneItemSpec] = []

    # 1. Opaque rag-paper occlusion mask on visible front faces (bakes cleanly without fake brush stroke)
    if opaque_faces:
        occ_polys = [
            {
                "pts": [(proj[idx][0], proj[idx][1]) for idx in f],
                "mode": "paper_copy",
                "alpha": 1.0,
                "animate": False,
                "role": "mask",
            }
            for fi, f in enumerate(faces)
            if face_vis[fi]
        ]
        if occ_polys:
            items.append(("poly", occ_polys, 0.05))

    # 2. Edge classification: hidden back edges vs front & silhouette edges (drawn BEFORE washes)
    back_strokes: List[Dict[str, Any]] = []
    front_strokes: List[Dict[str, Any]] = []
    for ei, ((u, v), flist) in enumerate(edge_faces.items()):
        p0 = (proj[u][0], proj[u][1])
        p1 = (proj[v][0], proj[v][1])
        z_mid = 0.5 * (proj[u][2] + proj[v][2])
        wz = cam.depth_width(z_mid, w_base)
        vis_flags = [face_vis[fi] for fi in flist]
        if any(vis_flags):
            is_sil = (len(vis_flags) >= 2) and (not all(vis_flags))
            w_eff = wz * (1.35 if is_sil else 1.0)
            for st in hand_line_stroke(p0, p1, color=ink_color, width=w_eff, seed=seed + ei * 5):
                st["role"] = "outline"
                front_strokes.append(st)
        else:
            for st in dashed_stroke(p0, p1, dash=8.0, gap=6.0, color=hidden_color, width=wz * 0.72, seed=seed + ei * 11):
                st["role"] = "outline"
                back_strokes.append(st)

    if back_strokes:
        items.append(("strokes", back_strokes, 0.85))
    if front_strokes:
        items.append(("strokes", front_strokes, 1.8))

    # 3. Translucent multiply watercolor washes on visible faces
    if wash_color is not None:
        wash_polys = []
        for fi, f in enumerate(faces):
            if not face_vis[fi]:
                continue
            pts2d = [(proj[idx][0], proj[idx][1]) for idx in f]
            shade = 0.22 + 0.32 * (1.0 - face_nl[fi])
            wash_polys.append({"pts": pts2d, "mode": "multiply", "color": wash_color, "alpha": shade, "role": "wash"})
        if wash_polys:
            items.append(("poly", wash_polys, 0.45))

    # 4. Grounded cast shadow (project vertices onto y_floor = min_y, offset right-down)
    if cast_shadow:
        min_y = min(v[1] for v in vertices)
        sh_pts = []
        for vx, vy, vz in vertices:
            dy = vy - min_y
            sx = vx + dy * 0.42
            sz = vz - dy * 0.25
            pu, pv, _ = cam.project(sx, min_y - 0.08, sz)
            sh_pts.append((pu, pv))
        # Convex hull (Monotone chain) for clean cast shadow polygon
        sh_pts = _convex_hull_2d(sh_pts)
        if len(sh_pts) >= 3:
            items.append(("poly", {"pts": sh_pts, "mode": "multiply", "color": shadow_color, "alpha": 0.22, "role": "wash"}, 0.35))

    # 5. Pen cross-hatching on shaded visible faces (brisk hatch role)
    if hatch:
        hatch_strokes: List[Dict[str, Any]] = []
        for fi, f in enumerate(faces):
            if not face_vis[fi]:
                continue
            darkness = 1.0 - face_nl[fi]
            if darkness < 0.22:
                continue
            pts2d = [(proj[idx][0], proj[idx][1]) for idx in f]
            spacing = 15.0 + (6.8 - 15.0) * darkness
            for st in hatch_polygon_strokes(
                pts2d,
                spacing_px=spacing,
                angle_deg=38.0 + (fi % 3) * 14.0,
                color=ink_color,
                width=1.1,
                cross=(darkness > 0.62),
                seed=seed + fi * 31,
            ):
                st["role"] = "hatch"
                hatch_strokes.append(st)
        if hatch_strokes:
            items.append(("strokes", hatch_strokes, 1.15))

    return items


def _convex_hull_2d(points: Sequence[Point2D]) -> List[Point2D]:
    pts = sorted(set(points))
    if len(pts) <= 2:
        return list(pts)

    def cross(o: Point2D, a: Point2D, b: Point2D) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Point2D] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Point2D] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def compass_turntable_strokes(
    cx: float,
    cy: float,
    rx: float = 160.0,
    ry: float = 68.0,
    color: Color = INK,
    accent: Color = CRIMSON,
    seed: int = 1,
) -> List[Dict[str, Any]]:
    """Hand-drawn circular protractor turntable inked flat onto the notebook page."""
    strokes: List[Dict[str, Any]] = []
    # Outer & inner ellipses
    for ring_idx, scale in enumerate((1.0, 0.84)):
        pts = [
            (cx + rx * scale * math.cos(2 * math.pi * i / 48), cy + ry * scale * math.sin(2 * math.pi * i / 48))
            for i in range(49)
        ]
        strokes.append({
            "pts": add_hand_wobble(pts, amp=0.5, seed=seed + ring_idx * 19),
            "color": color,
            "width": 1.8 if ring_idx == 0 else 1.2,
        })
    # Degree ticks every 15 degrees
    for deg in range(0, 360, 15):
        rad = math.radians(deg)
        inner = 0.78 if (deg % 45 == 0) else 0.86
        p0 = (cx + rx * inner * math.cos(rad), cy + ry * inner * math.sin(rad))
        p1 = (cx + rx * 1.0 * math.cos(rad), cy + ry * 1.0 * math.sin(rad))
        strokes.append({"pts": [p0, p1], "color": color, "width": 1.4 if deg % 45 == 0 else 0.9})
    # Curved crimson rotation indicator arrow along front rim
    p_start = (cx - rx * 0.45, cy + ry * 0.96)
    p_end = (cx + rx * 0.45, cy + ry * 0.96)
    strokes.extend(curved_arrow_strokes(p_start, p_end, bend=0.22, color=accent, width=2.2))
    return strokes


# ============================================================================
# 2. FLOATING-HORIZON SCANLINE RIBBONS (SPEC 05, COL 1)
# ============================================================================
def horizon_surface_items(
    fn: Callable[[float, float], float],
    cam: Camera25D,
    x_range: Tuple[float, float] = (-2.2, 2.2),
    y_range: Tuple[float, float] = (-2.2, 2.2),
    n_slices: int = 18,
    n_samples: int = 44,
    ink_color: Color = INK,
    accent_color: Color = TEAL,
    w_base: float = 2.0,
    seed: int = 1,
) -> List[SceneItemSpec]:
    """Render a 3D math surface ``z = fn(x, y)`` back-to-front using rag-paper occlusion masks."""
    x0, x1 = x_range
    y0, y1 = y_range
    # Compute base floor v for skirt closure
    _, base_v, _ = cam.project(0.0, -1.6, 0.0)
    y_base = base_v + cam.scale * 0.55

    # Order slices strictly back-to-front in camera depth
    ys = [y0 + (y1 - y0) * i / max(1, n_slices - 1) for i in range(n_slices)]
    ys.sort(key=lambda yv: cam.project(0.0, 0.0, yv)[2])

    items: List[SceneItemSpec] = []
    for si, yv in enumerate(ys):
        pts2d: List[Point2D] = []
        z_acc = 0.0
        for xi in range(n_samples):
            xv = x0 + (x1 - x0) * xi / max(1, n_samples - 1)
            zv = float(fn(xv, yv))
            pu, pv, pz = cam.project(xv, zv, yv)
            pts2d.append((pu, pv))
            z_acc += pz
        z_mid = z_acc / max(1, len(pts2d))
        skirt = list(pts2d) + [(pts2d[-1][0], y_base), (pts2d[0][0], y_base)]

        # Occlude rear valleys by copying genuine rag paper inside the lower skirt
        items.append(("poly", {"pts": skirt, "mode": "paper_copy", "alpha": 1.0}, 0.06))
        is_highlight_slice = (si == n_slices // 2)
        col = accent_color if is_highlight_slice else ink_color
        w = cam.depth_width(z_mid, w_base * (1.35 if is_highlight_slice else 1.0))
        crest = add_hand_wobble(pts2d, amp=0.35, seed=seed + si * 17)
        items.append(("strokes", [{"pts": crest, "color": col, "width": w}], 0.14))

    return items


# ============================================================================
# 3. 3D CHEMISTRY WEDGE-DASH & PAPER-HALO CROSSINGS (SPEC 05, COL 2)
# ============================================================================
def cyclohexane_chair_atoms_bonds() -> Tuple[List[Tuple[Vec3, str]], List[Tuple[int, int]]]:
    """Return 3D coordinates for a classic chair cyclohexane ring + key axial/equatorial hydrogens."""
    # 6 ring carbons alternating up/down around chair conformation
    r = 1.05
    h_puck = 0.24
    atoms: List[Tuple[Vec3, str]] = []
    for i in range(6):
        ang = math.radians(i * 60.0 + 15.0)
        y = h_puck if (i % 2 == 0) else -h_puck
        atoms.append(((r * math.cos(ang), y, r * math.sin(ang)), "C"))
    # Axial H on carbons 0, 2, 4 (up) and 1, 3, 5 (down)
    bonds: List[Tuple[int, int]] = [(i, (i + 1) % 6) for i in range(6)]
    for i in range(6):
        cx, cy, cz = atoms[i][0]
        dy = 0.72 if (i % 2 == 0) else -0.72
        h_idx = len(atoms)
        atoms.append(((cx, cy + dy, cz), "H"))
        bonds.append((i, h_idx))
    return atoms, bonds


def wedge_dash_molecule_items(
    atoms: Sequence[Tuple[Vec3, str]],
    bonds: Sequence[Tuple[int, int]],
    cam: Camera25D,
    ink_color: Color = INK,
    accent_color: Color = ROYAL,
    halo_px: float = 4.5,
    w_base: float = 2.6,
    seed: int = 1,
) -> List[SceneItemSpec]:
    """Compile a 3D molecule with solid wedges, tapered dashes, and paper-halo crossing gaps."""
    proj = [cam.project(*pos) for pos, _ in atoms]

    rot = [cam.rotate(*pos) for pos, _ in atoms]

    # Sort bonds back-to-front by z_mid; classify wedge/dash by true 3D Z-angle (dz / len3d)
    bond_records = []
    for bi, (a, b) in enumerate(bonds):
        pa, pb = proj[a], proj[b]
        ra, rb = rot[a], rot[b]
        len3d = max(1e-4, math.sqrt((rb[0] - ra[0]) ** 2 + (rb[1] - ra[1]) ** 2 + (rb[2] - ra[2]) ** 2))
        z_mid = 0.5 * (pa[2] + pb[2])
        dz_frac = (rb[2] - ra[2]) / len3d
        bond_records.append((z_mid, dz_frac, bi, a, b, (pa[0], pa[1]), (pb[0], pb[1])))
    bond_records.sort(key=lambda r: r[0])

    items: List[SceneItemSpec] = []
    for idx, (z_mid, dz_frac, bi, a, b, p0, p1) in enumerate(bond_records):
        wz = cam.depth_width(z_mid, w_base)
        # Emit automatic rag-paper crossing halo knockout under mid/foreground bonds
        if idx > 0:
            ko = paper_knockout_poly(p0, p1, width=wz + 2.0 * halo_px, trim=6.0)
            if ko["pts"]:
                items.append(("poly", ko, 0.04))

        if dz_frac > 0.42:
            # Solid ink triangle wedge coming toward viewer
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            dist = max(1.0, math.hypot(dx, dy))
            nx, ny = -dy / dist, dx / dist
            half_tip = wz * 1.9
            wedge = [p0, (p1[0] + nx * half_tip, p1[1] + ny * half_tip), (p1[0] - nx * half_tip, p1[1] - ny * half_tip)]
            items.append(("poly", {"pts": wedge, "mode": "alpha_over", "color": ink_color, "alpha": 0.94}, 0.14))
        elif dz_frac < -0.42:
            # Tapered receding hash dashes
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            dist = max(1.0, math.hypot(dx, dy))
            nx, ny = -dy / dist, dx / dist
            n_hash = max(4, int(dist / 9.0))
            hash_strokes = []
            for k in range(1, n_hash):
                t = k / n_hash
                mx, my = p0[0] + dx * t, p0[1] + dy * t
                hw = wz * (0.4 + 1.4 * t)
                hash_strokes.append({
                    "pts": [(mx - nx * hw, my - ny * hw), (mx + nx * hw, my + ny * hw)],
                    "color": ink_color,
                    "width": max(1.1, wz * 0.65),
                })
            items.append(("strokes", hash_strokes, 0.16))
        else:
            col = accent_color if atoms[b][1] == "H" else ink_color
            items.append(("strokes", hand_line_stroke(p0, p1, color=col, width=wz, seed=seed + bi * 7), 0.15))

    # Draw depth-scaled hand-sketched atom circles with paper-copy inner knockout (back-to-front)
    atom_order = sorted(range(len(atoms)), key=lambda i: proj[i][2])
    atom_polys: List[Dict[str, Any]] = []
    atom_strokes: List[Dict[str, Any]] = []
    for ai in atom_order:
        pu, pv, pz = proj[ai]
        elem = atoms[ai][1]
        rad = (7.5 if elem == "C" else 5.2) * max(0.7, min(1.3, 1.0 + 0.25 * (pz / max(1e-4, cam.z_range))))
        pts = [(pu + rad * math.cos(2 * math.pi * k / 18), pv + rad * math.sin(2 * math.pi * k / 18)) for k in range(18)]
        atom_polys.append({"pts": pts, "mode": "paper_copy", "alpha": 1.0})
        col = ink_color if elem == "C" else accent_color
        atom_strokes.append({"pts": add_hand_wobble(pts + [pts[0]], amp=0.3, seed=seed + ai * 29), "color": col, "width": 1.9})
    if atom_polys:
        items.append(("poly", atom_polys, 0.12))
    if atom_strokes:
        items.append(("strokes", atom_strokes, 0.7))

    return items


# ============================================================================
# 4. LAYERED VELLUM TRACING-PAPER SLICES (SPEC 05, COL 3 / IMPL SPEC 03)
# ============================================================================
def vellum_slice_items(
    cam: Camera25D,
    z_levels: Sequence[float] = (-0.9, 0.0, 0.9),
    half_size: float = 1.25,
    vellum_color: Color = (0.98, 0.97, 0.93),
    pin_color: Color = ROYAL,
    seed: int = 1,
) -> List[SceneItemSpec]:
    """Stack angled semi-transparent vellum sheets with curled corners, contours & alignment pins."""
    items: List[SceneItemSpec] = []
    corners_by_level: List[List[Point2D]] = []
    s = half_size

    for li, zv in enumerate(sorted(z_levels)):
        quad3d = [(-s, zv, -s), (s, zv, -s), (s, zv, s), (-s, zv, s)]
        quad2d = [(cam.project(*p)[0], cam.project(*p)[1]) for p in quad3d]
        corners_by_level.append(quad2d)

        # 1. Soft offset cast shadow
        shadow2d = [(x + 10.0, y + 14.0) for x, y in quad2d]
        items.append(("poly", {"pts": shadow2d, "mode": "multiply", "color": (0.55, 0.56, 0.62), "alpha": 0.16}, 0.12))

        # 2. Semi-opaque warm vellum sheet
        items.append(("poly", {"pts": quad2d, "mode": "alpha_over", "color": vellum_color, "alpha": 0.78}, 0.16))

        # 3. Ink border + curled bottom-right corner triangle
        border: List[Dict[str, Any]] = []
        for k in range(4):
            border.extend(hand_line_stroke(quad2d[k], quad2d[(k + 1) % 4], color=INK, width=1.6, seed=seed + li * 13 + k))
        # Concentric slice contour rings drawn on the vellum plane
        n_rings = 3 - (li % 2)
        for ri in range(n_rings):
            rad = s * (0.28 + 0.22 * ri) * (1.0 - 0.18 * li)
            ring_pts = [
                (cam.project(rad * math.cos(2 * math.pi * k / 28), zv, rad * math.sin(2 * math.pi * k / 28))[:2])
                for k in range(29)
            ]
            border.append({
                "pts": add_hand_wobble(ring_pts, amp=0.3, seed=seed + li * 41 + ri * 7),
                "color": TEAL if ri == 0 else INK,
                "width": 1.8 if ri == 0 else 1.2,
            })
        items.append(("strokes", border, 0.45))

    # 4. Royal-blue dashed vertical alignment pins connecting bottom to top slice
    if len(corners_by_level) >= 2:
        pins: List[Dict[str, Any]] = []
        bot, top = corners_by_level[0], corners_by_level[-1]
        for k in range(4):
            pins.extend(dashed_stroke(bot[k], top[k], dash=7.0, gap=6.0, color=pin_color, width=1.4, seed=seed + 90 + k))
        items.append(("strokes", pins, 0.35))

    return items


# ============================================================================
# 5. ORIGAMI POP-UP VECTOR BASIS (SPEC 06, COL 1 / IMPL SPEC 03)
# ============================================================================
def origami_popup_basis_items(
    origin_x: float,
    origin_y: float,
    size: float = 150.0,
    fold_deg: float = 65.0,
    seed: int = 1,
) -> List[SceneItemSpec]:
    """Lift a 3D orthogonal vector basis (i, j, k) + triangular paper flap off a flat crease line."""
    rad = math.radians(max(10.0, min(88.0, fold_deg)))
    lift = math.sin(rad) * size
    lean = math.cos(rad) * size * 0.45

    o = (origin_x, origin_y)
    # Hinged fold crease across the notebook page
    crease_a = (origin_x - size * 0.95, origin_y + size * 0.42)
    crease_b = (origin_x + size * 0.95, origin_y - size * 0.42)

    # Triangular lifted paper flap
    flap_base_l = (origin_x - size * 0.58, origin_y + size * 0.26)
    flap_base_r = (origin_x + size * 0.42, origin_y - size * 0.18)
    flap_apex = (origin_x - lean * 0.35, origin_y - lift * 0.92)

    # Cast shadow falling across the notebook rules underneath
    shadow = [
        flap_base_l,
        flap_base_r,
        (origin_x + size * 0.62, origin_y + size * 0.36),
    ]

    # Orthogonal basis tips
    i_tip = (origin_x + size * 0.78, origin_y + size * 0.32)
    j_tip = (origin_x + size * 0.68, origin_y - size * 0.38)
    k_tip = (origin_x - lean * 0.15, origin_y - lift)

    items: List[SceneItemSpec] = [
        ("poly", {"pts": shadow, "mode": "multiply", "color": (0.55, 0.57, 0.63), "alpha": 0.24}, 0.25),
        ("poly", {"pts": [flap_base_l, flap_base_r, flap_apex], "mode": "alpha_over", "color": (0.98, 0.97, 0.94), "alpha": 0.92}, 0.30),
        ("strokes", dashed_stroke(crease_a, crease_b, dash=10.0, gap=6.0, color=SEPIA, width=1.6, seed=seed), 0.35),
    ]

    flap_edges = (
        hand_line_stroke(flap_base_l, flap_apex, color=INK, width=2.2, seed=seed + 1)
        + hand_line_stroke(flap_base_r, flap_apex, color=INK, width=1.8, seed=seed + 2)
        + hand_line_stroke(flap_base_l, flap_base_r, color=INK, width=2.4, seed=seed + 3)
    )
    items.append(("strokes", flap_edges, 0.55))

    # Basis arrows: i-hat (CRIMSON), j-hat (ROYAL), k-hat (TEAL)
    basis_strokes = (
        curved_arrow_strokes(o, i_tip, bend=0.0, color=CRIMSON, width=3.0)
        + curved_arrow_strokes(o, j_tip, bend=0.0, color=ROYAL, width=3.0)
        + curved_arrow_strokes(o, k_tip, bend=0.0, color=TEAL, width=3.2)
    )
    items.append(("strokes", basis_strokes, 0.85))
    return items


# ============================================================================
# 6. RECESSED CUTOUT DEPTH APERTURE (SPEC 06, COL 2 / IMPL SPEC 03)
# ============================================================================
def depth_aperture_items(
    cx: float,
    cy: float,
    rx: float = 165.0,
    ry: float = 105.0,
    depth_px: float = 28.0,
    seed: int = 1,
) -> List[SceneItemSpec]:
    """Cut an isometric beveled drafting window into the rag paper revealing a sunken gravity funnel."""
    top = (cx, cy - ry)
    right = (cx + rx, cy)
    bot = (cx, cy + ry)
    left = (cx - rx, cy)
    outer = [top, right, bot, left]

    # Inner recessed floor shifted down by depth_px
    in_scale = 0.84
    itop = (cx, cy - ry * in_scale + depth_px * 0.5)
    iright = (cx + rx * in_scale, cy + depth_px * 0.35)
    ibot = (cx, cy + ry * in_scale + depth_px * 0.15)
    ileft = (cx - rx * in_scale, cy + depth_px * 0.35)

    items: List[SceneItemSpec] = [
        # 1. Darkened recessed paper fill
        ("poly", {"pts": outer, "mode": "multiply", "color": (0.85, 0.83, 0.78), "alpha": 0.90}, 0.25),
        # 2. Inner top-left beveled walls casting deeper shadow
        ("poly", [
            {"pts": [top, left, ileft, itop], "mode": "multiply", "color": (0.62, 0.60, 0.56), "alpha": 0.52},
            {"pts": [top, right, iright, itop], "mode": "multiply", "color": (0.72, 0.70, 0.66), "alpha": 0.38},
        ], 0.30),
    ]

    # 3. Sunken gravity-well / complex-pole funnel lines inside the aperture
    funnel_strokes: List[Dict[str, Any]] = []
    for ring_k in range(1, 5):
        frac = ring_k / 5.0
        drop = (1.0 - frac) ** 2 * depth_px * 1.85
        r_pts = [
            (
                cx + rx * 0.68 * frac * math.cos(2 * math.pi * i / 32),
                cy + depth_px * 0.25 + drop + ry * 0.62 * frac * math.sin(2 * math.pi * i / 32),
            )
            for i in range(33)
        ]
        funnel_strokes.append({
            "pts": add_hand_wobble(r_pts, amp=0.3, seed=seed + ring_k * 13),
            "color": TEAL if ring_k <= 2 else ROYAL,
            "width": 1.6 if ring_k <= 2 else 1.25,
        })
    # Radial field lines plunging into the central sink
    for k in range(8):
        ang = 2 * math.pi * k / 8.0
        pts = []
        for s_i in range(9):
            frac = 0.85 - 0.75 * (s_i / 8.0)
            drop = (1.0 - frac) ** 2 * depth_px * 1.9
            pts.append((
                cx + rx * 0.72 * frac * math.cos(ang),
                cy + depth_px * 0.25 + drop + ry * 0.64 * frac * math.sin(ang),
            ))
        funnel_strokes.append({"pts": catmull_rom_chain(pts, 4), "color": ROYAL, "width": 1.4})
    # Central crimson pole vector shooting up out of the sink
    funnel_strokes.extend(
        curved_arrow_strokes((cx, cy + depth_px * 1.9), (cx, cy - ry * 0.55), bend=0.0, color=CRIMSON, width=2.8)
    )
    items.append(("strokes", funnel_strokes, 1.1))

    # 4. Crisp charcoal cut-edge aperture outline
    rim: List[Dict[str, Any]] = []
    for k in range(4):
        rim.extend(hand_line_stroke(outer[k], outer[(k + 1) % 4], color=INK, width=2.6, seed=seed + 50 + k))
    rim.extend(hand_line_stroke(top, itop, color=INK, width=1.6, seed=seed + 60))
    items.append(("strokes", rim, 0.5))

    return items


def fast_pass_mesh_items(
    items: Sequence[SceneItemSpec],
    mesh_speedup: float = 4.0,
) -> List[SceneItemSpec]:
    """SPEC-04 Fast-Pass Paper3D mesh pacing: accelerates dense wireframe stroke sweeps (~4x)
    while preserving deliberate pen pacing on short callout labels and poly masks."""
    out: List[SceneItemSpec] = []
    factor = max(1.0, float(mesh_speedup))
    for kind, payload, weight in items:
        if kind == "strokes" and isinstance(payload, list) and len(payload) >= 12:
            out.append((kind, payload, max(0.18, float(weight) / factor)))
        else:
            out.append((kind, payload, float(weight)))
    return out
