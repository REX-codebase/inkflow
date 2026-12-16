"""Shared kinematic time table for human-like pen velocity and pen-lift transitions.

Compiles any stroke sequence into a deterministic, monotonic cumulative time
table shared identically by both the Native C11 backend and the PyCairo backend.

In ``"kinematic"`` mode:
- Per-segment traversal speed slows down in high-curvature bends/corners and
  eases in/out at each stroke's touchdown and liftoff.
- Consecutive strokes are separated by explicit pen-lift air-travel intervals
  whose duration scales with the Euclidean jump distance (clamped to prevent
  stalling on cross-page jumps).
- During pen lifts, ``is_drawing`` is ``False`` while the nib glides smoothly
  between the previous stroke's end and the next stroke's start.

In ``"linear"`` mode:
- Constant unit speed along arc length with zero pen-lift intervals, preserving
  exact backward compatibility with legacy constant-velocity playback.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .palette import INK

Color = Tuple[float, float, float]
Point = Tuple[float, float]

VALID_TIMING_MODES: Tuple[str, ...] = ("kinematic", "linear")


@dataclass(frozen=True, slots=True)
class KinematicProfile:
    """Tunable parameters for the shared handwriting kinematic model.

    Time is measured in equivalent-pixel units (1.0 unit = 1 px at nominal
    straight-line cruising speed ``v_nom = 1.0``), so dividing ``total_time``
    by ``glyph_px_per_sec`` directly yields wall-clock duration in seconds.
    """

    curv_gain: float = 75.0
    v_min: float = 0.20
    ease_frac: float = 0.20
    v_end: float = 0.30
    lift_base: float = 2.0
    lift_speed: float = 2.5
    lift_max: float = 60.0


DEFAULT_KINEMATIC_PROFILE = KinematicProfile()


@dataclass(slots=True)
class KinematicState:
    """Resolved playback state at a normalized progress ``p`` in ``[0, 1]``."""

    done_count: int
    active_stroke: int
    partial_limit: float
    is_drawing: bool
    is_lift: bool
    tip_x: Optional[float]
    tip_y: Optional[float]
    tip_color: Optional[Color]


def _validate_timing(timing: str) -> str:
    if timing not in VALID_TIMING_MODES:
        raise ValueError(f"timing must be one of {VALID_TIMING_MODES}, got {timing!r}")
    return timing


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = (x - edge0) / (edge1 - edge0)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


def _extract_stroke(s: Any) -> Tuple[Sequence[Point], Color]:
    if isinstance(s, dict):
        return s["pts"], s.get("color", INK)
    return s, INK


def _interp_point_at_arc_len(
    pts_x: Sequence[float],
    pts_y: Sequence[float],
    cum_s: Sequence[float],
    target_s: float,
) -> Tuple[float, float]:
    """Interpolate (x, y) along a stroke polyline at arc length ``target_s``."""
    n = len(pts_x)
    if n == 0:
        return (0.0, 0.0)
    if n == 1 or target_s <= 0.0:
        return (pts_x[0], pts_y[0])
    total_s = cum_s[-1]
    if target_s >= total_s or total_s <= 1e-9:
        return (pts_x[-1], pts_y[-1])

    idx = bisect_right(cum_s, target_s) - 1
    if idx < 0:
        idx = 0
    elif idx >= n - 1:
        return (pts_x[-1], pts_y[-1])

    s0 = cum_s[idx]
    s1 = cum_s[idx + 1]
    ds = s1 - s0
    if ds <= 1e-9:
        return (pts_x[idx + 1], pts_y[idx + 1])
    frac = (target_s - s0) / ds
    if frac < 0.0:
        frac = 0.0
    elif frac > 1.0:
        frac = 1.0
    return (
        pts_x[idx] + (pts_x[idx + 1] - pts_x[idx]) * frac,
        pts_y[idx] + (pts_y[idx + 1] - pts_y[idx]) * frac,
    )


class KinematicTimeline:
    """Compiled deterministic, monotonic cumulative time table for a stroke batch."""

    __slots__ = (
        "timing",
        "profile",
        "num_strokes",
        "total_time",
        "total_ink_time",
        "total_lift_time",
        "total_len",
        "stroke_t0",
        "stroke_t1",
        "stroke_len",
        "sample_t",
        "sample_s",
        "sample_off",
        "_stroke_t0_list",
        "_stroke_t1_list",
        "_stroke_sample_t",
        "_stroke_sample_s",
        "_stroke_pts_x",
        "_stroke_pts_y",
        "_stroke_cum_s",
        "_stroke_start_xy",
        "_stroke_end_xy",
        "_stroke_colors",
    )

    def __init__(
        self,
        timing: str,
        profile: KinematicProfile,
        stroke_t0: List[float],
        stroke_t1: List[float],
        stroke_len: List[float],
        stroke_sample_t: List[List[float]],
        stroke_sample_s: List[List[float]],
        stroke_pts_x: List[List[float]],
        stroke_pts_y: List[List[float]],
        stroke_cum_s: List[List[float]],
        stroke_start_xy: List[Tuple[float, float]],
        stroke_end_xy: List[Tuple[float, float]],
        stroke_colors: List[Color],
        total_time: float,
        total_ink_time: float,
        total_lift_time: float,
        total_len: float,
    ) -> None:
        self.timing = timing
        self.profile = profile
        self.num_strokes = len(stroke_t0)
        self.total_time = float(total_time)
        self.total_ink_time = float(total_ink_time)
        self.total_lift_time = float(total_lift_time)
        self.total_len = float(total_len)

        self.stroke_t0 = np.ascontiguousarray(stroke_t0, dtype=np.float64)
        self.stroke_t1 = np.ascontiguousarray(stroke_t1, dtype=np.float64)
        self.stroke_len = np.ascontiguousarray(stroke_len, dtype=np.float64)

        flat_t: List[float] = []
        flat_s: List[float] = []
        offs: List[int] = [0]
        for st, ss in zip(stroke_sample_t, stroke_sample_s):
            flat_t.extend(st)
            flat_s.extend(ss)
            offs.append(len(flat_t))
        self.sample_t = np.ascontiguousarray(flat_t, dtype=np.float64)
        self.sample_s = np.ascontiguousarray(flat_s, dtype=np.float64)
        self.sample_off = np.ascontiguousarray(offs, dtype=np.int32)

        # Pure Python lists for sub-microsecond scalar bisect_right in render_frame
        self._stroke_t0_list = stroke_t0
        self._stroke_t1_list = stroke_t1
        self._stroke_sample_t = stroke_sample_t
        self._stroke_sample_s = stroke_sample_s
        self._stroke_pts_x = stroke_pts_x
        self._stroke_pts_y = stroke_pts_y
        self._stroke_cum_s = stroke_cum_s
        self._stroke_start_xy = stroke_start_xy
        self._stroke_end_xy = stroke_end_xy
        self._stroke_colors = stroke_colors

    def resolve(self, p: float) -> KinematicState:
        """Resolve normalized progress ``p`` in ``[0, 1]`` into an in-stroke or in-lift state."""
        n = self.num_strokes
        if n == 0 or self.total_time <= 0.0 or p <= 0.0:
            return KinematicState(
                done_count=0,
                active_stroke=-1,
                partial_limit=0.0,
                is_drawing=False,
                is_lift=False,
                tip_x=None,
                tip_y=None,
                tip_color=None,
            )
        if p >= 1.0:
            return KinematicState(
                done_count=n,
                active_stroke=-1,
                partial_limit=0.0,
                is_drawing=False,
                is_lift=False,
                tip_x=None,
                tip_y=None,
                tip_color=None,
            )

        target_t = float(p) * self.total_time
        # Find largest stroke index s with stroke_t0[s] <= target_t
        s = bisect_right(self._stroke_t0_list, target_t) - 1
        if s < 0:
            s = 0
        elif s >= n:
            s = n - 1

        t0 = self._stroke_t0_list[s]
        t1 = self._stroke_t1_list[s]

        # Check whether target_t falls inside stroke s or in the pen-lift after stroke s
        if target_t < t1:
            # In-stroke state
            st = self._stroke_sample_t[s]
            ss = self._stroke_sample_s[s]
            k = bisect_right(st, target_t) - 1
            if k < 0:
                k = 0
            elif k >= len(st) - 1:
                k = len(st) - 2

            tk0 = st[k]
            tk1 = st[k + 1]
            dt = tk1 - tk0
            if dt <= 1e-12:
                partial_limit = ss[k + 1]
            else:
                frac = (target_t - tk0) / dt
                if frac < 0.0:
                    frac = 0.0
                elif frac > 1.0:
                    frac = 1.0
                partial_limit = ss[k] + (ss[k + 1] - ss[k]) * frac

            # In legacy linear mode, an exact boundary target_t == t0 (with s > 0)
            # had partial_limit == 0 and did not draw a partial stroke.
            if self.timing == "linear" and partial_limit <= 0.0 and s > 0:
                return KinematicState(
                    done_count=s,
                    active_stroke=-1,
                    partial_limit=0.0,
                    is_drawing=False,
                    is_lift=False,
                    tip_x=None,
                    tip_y=None,
                    tip_color=None,
                )

            tx, ty = _interp_point_at_arc_len(
                self._stroke_pts_x[s],
                self._stroke_pts_y[s],
                self._stroke_cum_s[s],
                partial_limit,
            )
            return KinematicState(
                done_count=s,
                active_stroke=s,
                partial_limit=float(partial_limit),
                is_drawing=True,
                is_lift=False,
                tip_x=tx,
                tip_y=ty,
                tip_color=self._stroke_colors[s],
            )

        # target_t >= t1: either in pen-lift between stroke s and s + 1, or finished
        done_count = s + 1
        if done_count >= n:
            return KinematicState(
                done_count=n,
                active_stroke=-1,
                partial_limit=0.0,
                is_drawing=False,
                is_lift=False,
                tip_x=None,
                tip_y=None,
                tip_color=None,
            )

        next_t0 = self._stroke_t0_list[done_count]
        lift_dur = next_t0 - t1
        if lift_dur > 1e-12:
            u = (target_t - t1) / lift_dur
            if u < 0.0:
                u = 0.0
            elif u > 1.0:
                u = 1.0
            su = u * u * (3.0 - 2.0 * u)
            x0, y0 = self._stroke_end_xy[s]
            x1, y1 = self._stroke_start_xy[done_count]
            return KinematicState(
                done_count=done_count,
                active_stroke=-1,
                partial_limit=0.0,
                is_drawing=False,
                is_lift=True,
                tip_x=x0 + (x1 - x0) * su,
                tip_y=y0 + (y1 - y0) * su,
                tip_color=self._stroke_colors[done_count],
            )

        # Zero-duration lift (linear mode boundary)
        return KinematicState(
            done_count=done_count,
            active_stroke=-1,
            partial_limit=0.0,
            is_drawing=False,
            is_lift=False,
            tip_x=None,
            tip_y=None,
            tip_color=None,
        )


def _compute_vertex_curvatures(
    pts_x: List[float],
    pts_y: List[float],
    seg_lens: List[float],
) -> List[float]:
    """Compute smoothed local turning curvature (rad/px) at each vertex."""
    n = len(pts_x)
    raw = [0.0] * n
    if n < 3:
        return raw

    for i in range(1, n - 1):
        ds0 = seg_lens[i - 1]
        ds1 = seg_lens[i]
        if ds0 < 1e-6 or ds1 < 1e-6:
            continue
        ux0 = (pts_x[i] - pts_x[i - 1]) / ds0
        uy0 = (pts_y[i] - pts_y[i - 1]) / ds0
        ux1 = (pts_x[i + 1] - pts_x[i]) / ds1
        uy1 = (pts_y[i + 1] - pts_y[i]) / ds1
        dot = ux0 * ux1 + uy0 * uy1
        if dot > 1.0:
            dot = 1.0
        elif dot < -1.0:
            dot = -1.0
        angle = math.acos(dot)
        avg_ds = 0.5 * (ds0 + ds1)
        raw[i] = angle / (avg_ds + 1e-6)

    raw[0] = raw[1] * 0.5
    raw[-1] = raw[-2] * 0.5

    # Light [0.25, 0.5, 0.25] smoothing dampens hand-wobble jitter while
    # spreading corner deceleration smoothly into approaching/leaving segments.
    smoothed = [0.0] * n
    smoothed[0] = 0.75 * raw[0] + 0.25 * raw[1]
    for i in range(1, n - 1):
        smoothed[i] = 0.25 * raw[i - 1] + 0.50 * raw[i] + 0.25 * raw[i + 1]
    smoothed[-1] = 0.25 * raw[-2] + 0.75 * raw[-1]
    return smoothed


def compile_stroke_kinematics(
    strokes: Sequence[Any],
    timing: str = "kinematic",
    profile: Optional[KinematicProfile] = None,
) -> KinematicTimeline:
    """Compile a stroke sequence into a deterministic :class:`KinematicTimeline`.

    Does not mutate caller-supplied stroke dictionaries or point lists.
    """
    _validate_timing(timing)
    prof = profile if profile is not None else DEFAULT_KINEMATIC_PROFILE

    stroke_t0: List[float] = []
    stroke_t1: List[float] = []
    stroke_len: List[float] = []
    stroke_sample_t: List[List[float]] = []
    stroke_sample_s: List[List[float]] = []
    stroke_pts_x: List[List[float]] = []
    stroke_pts_y: List[List[float]] = []
    stroke_cum_s: List[List[float]] = []
    stroke_start_xy: List[Tuple[float, float]] = []
    stroke_end_xy: List[Tuple[float, float]] = []
    stroke_colors: List[Color] = []

    cur_t = 0.0
    total_ink_time = 0.0
    total_lift_time = 0.0
    total_len = 0.0

    v_min = max(1e-3, float(prof.v_min))
    v_end = max(v_min, min(1.0, float(prof.v_end)))
    ease_frac = max(0.0, min(0.49, float(prof.ease_frac)))
    curv_gain = max(0.0, float(prof.curv_gain))
    lift_base = max(0.0, float(prof.lift_base))
    lift_speed = max(1e-3, float(prof.lift_speed))
    lift_max = max(lift_base, float(prof.lift_max))

    prev_end_xy: Optional[Tuple[float, float]] = None

    for s in strokes:
        pts, col = _extract_stroke(s)
        n = len(pts)
        if n < 2:
            continue

        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        seg_lens: List[float] = []
        cum_s: List[float] = [0.0]
        acc = 0.0
        for i in range(n - 1):
            seg = math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])
            if not math.isfinite(seg):
                seg = 0.0
            seg_lens.append(seg)
            acc += seg
            cum_s.append(acc)

        if not math.isfinite(acc):
            acc = 0.0
        eff_len = max(1.0, acc)
        start_xy = (xs[0], ys[0])
        end_xy = (xs[-1], ys[-1])

        # Insert explicit pen-lift interval before strokes after the first
        if prev_end_xy is not None and timing == "kinematic":
            jump_dist = math.hypot(start_xy[0] - prev_end_xy[0], start_xy[1] - prev_end_xy[1])
            if math.isfinite(jump_dist):
                dt_lift = min(lift_max, lift_base + jump_dist / lift_speed)
            else:
                dt_lift = lift_max
            cur_t += dt_lift
            total_lift_time += dt_lift

        t_start = cur_t

        if timing == "linear":
            if acc <= 1e-9:
                sample_s = [0.0, 0.0]
                sample_t = [t_start, t_start + eff_len]
                cur_t = t_start + eff_len
            else:
                scale = eff_len / acc
                sample_s = cum_s
                sample_t = [t_start + s_val * scale for s_val in cum_s]
                cur_t = t_start + eff_len
        else:
            if acc <= 1e-9:
                dt_zero = eff_len / max(v_min, v_end)
                sample_s = [0.0, 0.0]
                sample_t = [t_start, t_start + dt_zero]
                cur_t = t_start + dt_zero
            else:
                curv = _compute_vertex_curvatures(xs, ys, seg_lens)
                sample_s = [0.0]
                sample_t = [t_start]
                max_sub_len = max(10.0, acc * 0.08)

                for i in range(n - 1):
                    seg = seg_lens[i]
                    if seg <= 1e-9:
                        continue
                    k_seg = 0.5 * (curv[i] + curv[i + 1])
                    v_curv = 1.0 / (1.0 + curv_gain * k_seg)

                    # Subdivide long segments purely in the time table so even
                    # 2-point straight strokes receive smooth ease-in/ease-out.
                    n_sub = 1 if seg <= max_sub_len else min(32, int(math.ceil(seg / max_sub_len)))
                    sub_ds = seg / n_sub
                    s_base = cum_s[i]
                    for j in range(n_sub):
                        s_mid = s_base + (j + 0.5) * sub_ds
                        u = s_mid / acc
                        if ease_frac > 0.0:
                            e_in = _smoothstep(0.0, ease_frac, u)
                            e_out = _smoothstep(0.0, ease_frac, 1.0 - u)
                            env = v_end + (1.0 - v_end) * (e_in if e_in < e_out else e_out)
                        else:
                            env = 1.0
                        v = v_curv * env
                        if v < v_min:
                            v = v_min
                        cur_t += sub_ds / v
                        sample_s.append(s_base + (j + 1) * sub_ds)
                        sample_t.append(cur_t)

                # Ensure exact final arc length matches acc
                sample_s[-1] = acc

        t_end = cur_t
        total_ink_time += t_end - t_start
        total_len += eff_len

        stroke_t0.append(t_start)
        stroke_t1.append(t_end)
        stroke_len.append(eff_len)
        stroke_sample_t.append(sample_t)
        stroke_sample_s.append(sample_s)
        stroke_pts_x.append(xs)
        stroke_pts_y.append(ys)
        stroke_cum_s.append(cum_s)
        stroke_start_xy.append(start_xy)
        stroke_end_xy.append(end_xy)
        stroke_colors.append(col)
        prev_end_xy = end_xy

    return KinematicTimeline(
        timing=timing,
        profile=prof,
        stroke_t0=stroke_t0,
        stroke_t1=stroke_t1,
        stroke_len=stroke_len,
        stroke_sample_t=stroke_sample_t,
        stroke_sample_s=stroke_sample_s,
        stroke_pts_x=stroke_pts_x,
        stroke_pts_y=stroke_pts_y,
        stroke_cum_s=stroke_cum_s,
        stroke_start_xy=stroke_start_xy,
        stroke_end_xy=stroke_end_xy,
        stroke_colors=stroke_colors,
        total_time=cur_t,
        total_ink_time=total_ink_time,
        total_lift_time=total_lift_time,
        total_len=total_len,
    )
