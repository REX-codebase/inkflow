"""Single-pen sequential scheduler and incremental whiteboard scene renderer."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cairo
import cv2
import numpy as np

from ._ffmpeg import build_ffmpeg_command
from .geometry import stroke_length
from .native_backend import NativeWhiteboardScene, native_available
from .surface import (
    TracedWatercolorArt,
    draw_brush_strokes_progressive,
    draw_chisel_highlighter_nib,
    draw_fountain_pen_nib,
    draw_organic_highlighter_progressive,
)

ScheduledItem = Tuple[str, Any, float, float]


def schedule_sequential(
    items: Sequence[Tuple[str, Any, float]],
    t_start: float = 0.01,
    t_end: float = 0.96,
    gap: float = 0.004,
) -> List[ScheduledItem]:
    """Strictly non-overlapping single-pen scheduler: ``t1[i] <= t0[i+1]`` and ``t1[-1] <= t_end`` ALWAYS."""
    if not items:
        return []
    n = len(items)
    total_span = max(1e-4, t_end - t_start)
    max_total_gap = total_span * 0.30
    eff_gap = min(gap, max_total_gap / max(1, n - 1)) if n > 1 else 0.0
    avail = total_span - eff_gap * max(0, n - 1)
    total_w = sum(max(0.05, w) for _, _, w in items)
    cur = t_start
    out: List[ScheduledItem] = []
    for idx, (kind, payload, w) in enumerate(items):
        span = avail * (max(0.05, w) / total_w)
        end_t = t_end if idx == n - 1 else cur + span
        out.append((kind, payload, cur, end_t))
        cur = end_t + (eff_gap if idx < n - 1 else 0.0)
    return out


def _strokes_total_px(strokes: Sequence[Any]) -> float:
    total = 0.0
    for s in strokes:
        pts = s["pts"] if isinstance(s, dict) else s
        if len(pts) >= 2:
            total += max(1.0, stroke_length(pts))
    return total


def _polygon_area_px2(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += float(x0) * float(y1) - float(x1) * float(y0)
    return abs(acc) * 0.5


_ROLE_SPEED_MULT: Dict[str, float] = {
    "text": 1.0,
    "outline": 1.15,
    "detail": 1.35,
    "hatch": 3.8,
    "wash": 1.0,
    "mask": 1.0,
}


def _extract_item_role_and_speed(entry: Tuple[Any, ...]) -> Tuple[Optional[str], Optional[float]]:
    """Extract optional (role, speed_mult) from item tuple metadata or payload dicts."""
    role: Optional[str] = None
    speed_mult: Optional[float] = None

    meta: Any = None
    if len(entry) >= 4:
        meta = entry[3]
    elif len(entry) == 3 and isinstance(entry[2], (str, dict)):
        meta = entry[2]

    if isinstance(meta, str):
        role = meta.strip().lower()
    elif isinstance(meta, dict):
        if "role" in meta and meta["role"] is not None:
            role = str(meta["role"]).strip().lower()
        if "speed_mult" in meta and meta["speed_mult"] is not None:
            speed_mult = float(meta["speed_mult"])

    kind, payload = entry[0], entry[1]
    if role is None or speed_mult is None:
        if kind == "strokes" and payload:
            first = payload[0]
            if isinstance(first, dict):
                if role is None and first.get("role") is not None:
                    role = str(first["role"]).strip().lower()
                if speed_mult is None and first.get("speed_mult") is not None:
                    speed_mult = float(first["speed_mult"])
        elif kind == "poly":
            first = payload if isinstance(payload, dict) else (payload[0] if payload else None)
            if isinstance(first, dict):
                if role is None and first.get("role") is not None:
                    role = str(first["role"]).strip().lower()
                if speed_mult is None and first.get("speed_mult") is not None:
                    speed_mult = float(first["speed_mult"])

    return (role, speed_mult)


def _poly_item_duration(
    payload: Any,
    poly_sec: float = 0.18,
    hl_px_per_sec: float = 800.0,
    speed_mult: Optional[float] = None,
) -> float:
    raw_list = [payload] if isinstance(payload, dict) else list(payload)
    if not raw_list:
        return 0.02
    total_area = 0.0
    n_anim = 0
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        mode = item.get("mode", "alpha_over")
        animate = bool(item.get("animate", mode not in ("paper_copy", 0)))
        if animate:
            n_anim += 1
            total_area += _polygon_area_px2(item.get("pts", []))
    if n_anim == 0:
        return 0.02
    wash_px2_per_sec = 32000.0 * max(0.1, hl_px_per_sec / 800.0)
    if speed_mult is not None and speed_mult > 0.0:
        wash_px2_per_sec *= speed_mult
    base = max(0.04, poly_sec * 0.45) * n_anim
    dur = base + total_area / wash_px2_per_sec
    return max(0.06, min(1.8 * n_anim, dur))


def _poly_sweep_tip(
    pts: Sequence[Tuple[float, float]],
    p: float,
    ux: float,
    uy: float,
) -> Tuple[float, float]:
    s_vals = [float(x) * ux + float(y) * uy for x, y in pts]
    s_min = min(s_vals)
    s_max = max(s_vals)
    s_tip = max(s_min, min(s_max, s_min + p * (s_max - s_min)))
    px_perp, py_perp = -uy, ux
    n = len(pts)
    hit_count = 0
    min_perp = 1e30
    max_perp = -1e30
    min_ix = min_iy = max_ix = max_iy = 0.0
    for i in range(n):
        j = (i - 1) % n
        x0, y0 = float(pts[j][0]), float(pts[j][1])
        x1, y1 = float(pts[i][0]), float(pts[i][1])
        s0, s1 = s_vals[j], s_vals[i]
        if (s0 <= s_tip <= s1) or (s1 <= s_tip <= s0):
            ds = s1 - s0
            if abs(ds) > 1e-6:
                t = (s_tip - s0) / ds
                ix = x0 + t * (x1 - x0)
                iy = y0 + t * (y1 - y0)
            else:
                ix = 0.5 * (x0 + x1)
                iy = 0.5 * (y0 + y1)
            pv = ix * px_perp + iy * py_perp
            if hit_count == 0 or pv < min_perp:
                min_perp = pv
                min_ix, min_iy = ix, iy
            if hit_count == 0 or pv > max_perp:
                max_perp = pv
                max_ix, max_iy = ix, iy
            hit_count += 1
    if hit_count > 0:
        return (0.5 * (min_ix + max_ix), 0.5 * (min_iy + max_iy))
    best_i = min(range(n), key=lambda idx: abs(s_vals[idx] - s_tip))
    return (float(pts[best_i][0]), float(pts[best_i][1]))


def schedule_by_speed(
    items: Sequence[Tuple[Any, ...]],
    glyph_px_per_sec: float = 380.0,
    hl_px_per_sec: float = 800.0,
    poly_sec: float = 0.18,
    art_sec: float = 3.5,
    gap_sec: float = 0.06,
    t_start: float = 0.01,
    t_end: float = 0.96,
) -> Tuple[List[ScheduledItem], float]:
    """Schedule items by true physical pen speed (pixels/sec) so glyphs never rush.

    Accepts 2-tuples ``(kind, payload)``, 3-tuples ``(kind, payload, weight_or_meta)``,
    or 4-tuples ``(kind, payload, weight, meta)`` and returns
    ``(scheduled_items, recommended_duration_s)``. Optional role metadata
    (``"outline"``, ``"text"``, ``"detail"``, ``"hatch"``, ``"wash"``, ``"mask"``)
    or ``speed_mult`` adjusts per-stage pacing while polygon wash duration scales
    with polygon area.
    """
    if glyph_px_per_sec <= 0.0 or hl_px_per_sec <= 0.0:
        raise ValueError("glyph_px_per_sec and hl_px_per_sec must be > 0")
    if not items:
        return ([], 0.0)

    durations: List[Tuple[str, Any, float]] = []
    for entry in items:
        kind, payload = entry[0], entry[1]
        role, speed_mult = _extract_item_role_and_speed(entry)
        if kind == "strokes":
            px = _strokes_total_px(payload)
            eff_mult = speed_mult if (speed_mult is not None and speed_mult > 0.0) else _ROLE_SPEED_MULT.get(role or "", 1.0)
            raw_dur = px / (glyph_px_per_sec * eff_mult)
            if role == "hatch":
                cap_s = 2.8 * (380.0 / glyph_px_per_sec)
                dur = max(0.08, (cap_s * raw_dur) / (cap_s + raw_dur))
            else:
                dur = max(0.08, raw_dur)
        elif kind == "hl":
            w = float(payload[2]) if len(payload) >= 3 else 200.0
            eff_mult = speed_mult if (speed_mult is not None and speed_mult > 0.0) else 1.0
            dur = max(0.15, w / (hl_px_per_sec * eff_mult))
        elif kind == "poly":
            dur = _poly_item_duration(payload, poly_sec=poly_sec, hl_px_per_sec=hl_px_per_sec, speed_mult=speed_mult)
        elif kind == "art":
            dur = max(0.5, art_sec)
        else:
            dur = 0.25
        durations.append((kind, payload, dur))

    total_draw_s = sum(d for _, _, d in durations) + gap_sec * max(0, len(durations) - 1)
    span_frac = max(1e-4, t_end - t_start)
    total_s = total_draw_s / span_frac
    gap_norm = (gap_sec / total_s) if total_s > 1e-6 else 0.0
    sched = schedule_sequential(durations, t_start=t_start, t_end=t_end, gap=gap_norm)
    return (sched, total_s)


class IncrementalWhiteboardScene:
    """Renders strictly sequential items onto a persistent baked surface.

    Supports two backends via ``backend="auto" | "native" | "cairo"``:
    - ``"native"``: C11 SDF capsule + 64x64 dirty-tile software renderer (default when available)
    - ``"cairo"``: Incremental PyCairo baked-canvas renderer (universal fallback)

    Seeking backwards automatically resets the baked state cleanly. Optional
    ``viewport_h`` enables vertical camera panning across a tall scrollable
    canvas via ``offset_y``.
    """

    def __init__(
        self,
        paper_buf: np.ndarray,
        scheduled_items: Sequence[ScheduledItem],
        W: Optional[int] = None,
        H: Optional[int] = None,
        viewport_h: Optional[int] = None,
        backend: str = "auto",
    ) -> None:
        if backend not in ("auto", "native", "cairo"):
            raise ValueError(f"backend must be 'auto', 'native', or 'cairo', got {backend!r}")

        use_native = (backend == "native") or (backend == "auto" and native_available())
        self._native: Optional[NativeWhiteboardScene] = None

        if use_native:
            self._native = NativeWhiteboardScene(
                paper_buf=paper_buf,
                scheduled_items=scheduled_items,
                W=W,
                H=H,
                viewport_h=viewport_h,
            )
            self.backend = "native"
            self.W = self._native.W
            self.H = self._native.H
            self.viewport_h = self._native.viewport_h
            self.items = self._native.items
            self.baked_buf = self._native.baked_buf
            self.frame_buf = self._native.frame_buf
            return

        if not isinstance(paper_buf, np.ndarray) or paper_buf.ndim != 3 or paper_buf.shape[2] != 4:
            raise ValueError("paper_buf must be a 3D NumPy array with shape (H, W, 4) in BGRA format")
        if paper_buf.dtype != np.uint8:
            raise ValueError(f"paper_buf must have dtype uint8, got {paper_buf.dtype}")

        h_buf, w_buf = paper_buf.shape[:2]
        self.backend = "cairo"
        self.W = W if W is not None else w_buf
        self.H = H if H is not None else h_buf
        if self.W > w_buf or self.H > h_buf:
            raise ValueError(f"Requested ({self.W}x{self.H}) exceeds paper_buf ({w_buf}x{h_buf})")
        if viewport_h is not None and (viewport_h <= 0 or viewport_h > self.H):
            raise ValueError(f"viewport_h must be in (0, {self.H}], got {viewport_h}")
        self.viewport_h = viewport_h

        self.items = list(scheduled_items)
        self._paper_origin = np.ascontiguousarray(paper_buf[: self.H, : self.W, :])
        self._paper_surf = cairo.ImageSurface.create_for_data(
            self._paper_origin, cairo.FORMAT_ARGB32, self.W, self.H, self.W * 4
        )
        self.baked_buf = np.empty_like(self._paper_origin)
        self.baked_surf = cairo.ImageSurface.create_for_data(
            self.baked_buf, cairo.FORMAT_ARGB32, self.W, self.H, self.W * 4
        )
        self.baked_ctx = cairo.Context(self.baked_surf)
        self.frame_buf = np.empty_like(self._paper_origin)
        self.frame_surf = cairo.ImageSurface.create_for_data(
            self.frame_buf, cairo.FORMAT_ARGB32, self.W, self.H, self.W * 4
        )
        self.frame_ctx = cairo.Context(self.frame_surf)
        self.reset()

    @property
    def baked_up_to(self) -> int:
        if self._native is not None:
            return self._native.baked_up_to
        return self._baked_up_to

    @baked_up_to.setter
    def baked_up_to(self, value: int) -> None:
        if self._native is not None:
            self._native.baked_up_to = value
        else:
            self._baked_up_to = value

    def reset(self) -> None:
        """Restore the baked canvas to blank paper so the scene can be replayed or sought backwards."""
        if self._native is not None:
            self._native.reset()
            return
        np.copyto(self.baked_buf, self._paper_origin)
        self.baked_surf.mark_dirty()
        self._baked_up_to = 0
        self._last_t = -1.0
        for kind, payload, _, _ in self.items:
            if kind == "art" and isinstance(payload, TracedWatercolorArt):
                payload.reset()

    def _draw_item(self, ctx: cairo.Context, kind: str, payload: Any, p: float) -> Tuple[Optional[str], Any]:
        if kind == "strokes":
            return ("pen", draw_brush_strokes_progressive(ctx, payload, p))
        if kind == "hl":
            x0, y_mid, w, h, col, seed = payload
            return ("hl", draw_organic_highlighter_progressive(ctx, x0, y_mid, w, h, p, color=col, seed=seed))
        if kind == "poly":
            raw_list = [payload] if isinstance(payload, dict) else list(payload)
            n_poly = len(raw_list)
            if n_poly == 0 or p <= 0.0:
                return (None, None)
            scaled = p * n_poly if n_poly > 1 else p
            active_tip: Optional[Tuple[float, float, Tuple[float, float, float]]] = None
            for k, item in enumerate(raw_list):
                lp = p if n_poly == 1 else max(0.0, min(1.0, scaled - k))
                if lp <= 0.001:
                    break
                pts = item.get("pts", [])
                if len(pts) < 3:
                    continue
                mode = item.get("mode", "alpha_over")
                col_raw = item.get("color", (0.0, 0.0, 0.0))
                col = (float(col_raw[0]), float(col_raw[1]), float(col_raw[2]))
                base_alpha = float(item.get("alpha", 1.0))
                animate = bool(item.get("animate", mode not in ("paper_copy", 0)))
                rad = math.radians(float(item.get("sweep_angle", 22.0)))
                ux, uy = math.cos(rad), math.sin(rad)

                s_vals = [float(px) * ux + float(py) * uy for px, py in pts]
                s_min, s_max = min(s_vals), max(s_vals)
                span = s_max - s_min
                use_sweep = animate and lp < 0.999 and span >= 1e-3

                ctx.save()
                ctx.move_to(pts[0][0], pts[0][1])
                for px, py in pts[1:]:
                    ctx.line_to(px, py)
                ctx.close_path()

                if use_sweep:
                    feather = max(8.0, min(28.0, span * 0.14))
                    head = s_min + lp * (span + feather)
                    s0 = head - feather
                    grad = cairo.LinearGradient(ux * s0, uy * s0, ux * head, uy * head)
                    grad.set_extend(cairo.EXTEND_PAD)
                    if mode in ("paper_copy", 0):
                        grad.add_color_stop_rgba(0.0, 0.0, 0.0, 0.0, base_alpha)
                        grad.add_color_stop_rgba(1.0, 0.0, 0.0, 0.0, 0.0)
                        ctx.clip()
                        ctx.set_source_surface(self._paper_surf, 0, 0)
                        ctx.mask(grad)
                    elif mode in ("multiply", 1):
                        grad.add_color_stop_rgba(0.0, col[0], col[1], col[2], base_alpha)
                        grad.add_color_stop_rgba(1.0, col[0], col[1], col[2], 0.0)
                        ctx.set_operator(cairo.OPERATOR_MULTIPLY)
                        ctx.set_source(grad)
                        ctx.fill()
                    else:
                        grad.add_color_stop_rgba(0.0, col[0], col[1], col[2], base_alpha)
                        grad.add_color_stop_rgba(1.0, col[0], col[1], col[2], 0.0)
                        ctx.set_operator(cairo.OPERATOR_OVER)
                        ctx.set_source(grad)
                        ctx.fill()
                else:
                    if mode in ("paper_copy", 0):
                        ctx.clip()
                        ctx.set_source_surface(self._paper_surf, 0, 0)
                        ctx.paint_with_alpha(base_alpha)
                    elif mode in ("multiply", 1):
                        ctx.set_operator(cairo.OPERATOR_MULTIPLY)
                        ctx.set_source_rgba(col[0], col[1], col[2], base_alpha)
                        ctx.fill()
                    else:
                        ctx.set_operator(cairo.OPERATOR_OVER)
                        ctx.set_source_rgba(col[0], col[1], col[2], base_alpha)
                        ctx.fill()
                ctx.restore()

                if animate and lp < 1.0:
                    tx, ty = _poly_sweep_tip(pts, lp, ux, uy)
                    active_tip = (tx, ty, col)
            if active_tip is not None:
                return ("hl", active_tip)
            return (None, None)
        if kind == "art" and isinstance(payload, TracedWatercolorArt):
            return ("pen", payload.draw(ctx, p, view_top=0, view_bot=self.H))
        return (None, None)

    def render_frame(self, norm_t: float, offset_y: float = 0.0) -> Tuple[np.ndarray, bool]:
        """Render frame at normalized scene time ``norm_t`` in [0, 1].

        When ``viewport_h`` is set on the scene, returns the ``(viewport_h, W, 4)``
        cropped camera window starting at vertical scroll ``offset_y``.
        """
        if self._native is not None:
            return self._native.render_frame(norm_t, offset_y=offset_y)

        norm_t = max(0.0, min(1.0, float(norm_t)))
        if norm_t < self._last_t:
            self.reset()
        self._last_t = norm_t

        while self._baked_up_to < len(self.items) and norm_t >= self.items[self._baked_up_to][3]:
            kind, payload, t0, t1 = self.items[self._baked_up_to]
            self._draw_item(self.baked_ctx, kind, payload, 1.0)
            self._baked_up_to += 1

        np.copyto(self.frame_buf, self.baked_buf)
        self.frame_surf.mark_dirty()

        is_drawing = False
        if self._baked_up_to < len(self.items):
            kind, payload, t0, t1 = self.items[self._baked_up_to]
            if norm_t > t0:
                p = min(1.0, (norm_t - t0) / max(1e-5, t1 - t0))
                tool, tip = self._draw_item(self.frame_ctx, kind, payload, p)
                if tip is not None:
                    is_drawing = True
                    if tool == "pen":
                        draw_fountain_pen_nib(self.frame_ctx, tip[0], tip[1], color=tip[2])
                    elif tool == "hl":
                        draw_chisel_highlighter_nib(self.frame_ctx, tip[0], tip[1], color=tip[2])

        self.frame_surf.flush()
        if self.viewport_h is not None:
            y0 = int(round(max(0.0, min(float(self.H - self.viewport_h), offset_y))))
            return self.frame_buf[y0 : y0 + self.viewport_h, :, :], is_drawing
        return self.frame_buf, is_drawing

    def render_png(self, out_path: Union[str, Path], norm_t: float = 1.0, offset_y: float = 0.0) -> Path:
        """Render a single frame at ``norm_t`` directly to a PNG file."""
        if self._native is not None:
            return self._native.render_png(out_path, norm_t=norm_t, offset_y=offset_y)
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        bgra, _ = self.render_frame(norm_t, offset_y=offset_y)
        cv2.imwrite(str(out), bgra[:, :, :3])
        return out

    def render_gif(
        self,
        out_path: Union[str, Path],
        fps: int = 20,
        duration_s: float = 4.0,
        hold_end_s: float = 1.2,
        colors: int = 128,
        offset_y_fn: Optional[Callable[[float], float]] = None,
        speed: float = 1.0,
    ) -> Path:
        """Render the full animated whiteboard sequence directly to an optimized looping GIF."""
        if self._native is not None:
            return self._native.render_gif(
                out_path,
                fps=fps,
                duration_s=duration_s,
                hold_end_s=hold_end_s,
                colors=colors,
                offset_y_fn=offset_y_fn,
                speed=speed,
            )
        from ._gif import StreamingGifWriter, bgra_to_pil_rgb

        if speed <= 0.0:
            raise ValueError(f"speed must be > 0, got {speed}")

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n_frames = max(2, int(round(fps * (duration_s / speed))))
        frame_ms = 1000.0 / fps

        # Sample final frame once for the shared MEDIANCUT palette, then reset for streaming
        self.reset()
        end_oy = offset_y_fn(1.0) if offset_y_fn is not None else 0.0
        ref_bgra, _ = self.render_frame(1.0, offset_y=end_oy)
        ref_rgb = bgra_to_pil_rgb(ref_bgra)
        self.reset()

        with StreamingGifWriter(out, ref_rgb, colors=colors, loop=0) as writer:
            del ref_rgb
            for i in range(n_frames):
                t = i / (n_frames - 1)
                oy = offset_y_fn(t) if offset_y_fn is not None else 0.0
                bgra, _ = self.render_frame(t, offset_y=oy)
                dur_ms = (hold_end_s * 1000.0) if (i == n_frames - 1 and hold_end_s > 0) else frame_ms
                writer.add_bgra_frame(bgra, duration_ms=dur_ms)

        return out

    def render_mp4(
        self,
        out_path: Union[str, Path],
        fps: int = 30,
        duration_s: float = 5.0,
        hold_end_s: float = 1.0,
        crf: int = 18,
        audio_path: Optional[Union[str, Path]] = None,
        offset_y_fn: Optional[Callable[[float], float]] = None,
        speed: float = 1.0,
    ) -> Path:
        """Stream frames directly to ffmpeg to encode an H.264 MP4 (optionally muxing an audio track)."""
        if self._native is not None:
            return self._native.render_mp4(
                out_path,
                fps=fps,
                duration_s=duration_s,
                hold_end_s=hold_end_s,
                crf=crf,
                audio_path=audio_path,
                offset_y_fn=offset_y_fn,
                speed=speed,
            )
        out_h = self.viewport_h if self.viewport_h is not None else self.H
        if speed <= 0.0:
            raise ValueError(f"speed must be > 0, got {speed}")
        n_draw = max(2, int(round(fps * (duration_s / speed))))
        n_hold = max(0, int(round(fps * hold_end_s)))

        inputs: List[Tuple[Sequence[str], Optional[Union[str, Path]]]] = [
            (
                [
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-pix_fmt", "bgra",
                    "-s", f"{self.W}x{out_h}",
                    "-r", str(fps),
                ],
                None,
            )
        ]
        output_args = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf)]
        if audio_path is not None:
            inputs.append(([], audio_path))
            output_args.extend(["-c:a", "aac", "-shortest"])

        cmd, out = build_ffmpeg_command(
            inputs=inputs,
            output_args=output_args,
            output_path=out_path,
            allow_pipe=True,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        self.reset()

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        last_bytes = b""
        for i in range(n_draw):
            t = i / (n_draw - 1)
            oy = offset_y_fn(t) if offset_y_fn is not None else 0.0
            bgra, _ = self.render_frame(t, offset_y=oy)
            last_bytes = np.ascontiguousarray(bgra).tobytes()
            proc.stdin.write(last_bytes)
        for _ in range(n_hold):
            proc.stdin.write(last_bytes)
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr}")
        return out
