"""Single-pen sequential scheduler and incremental whiteboard scene renderer."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

import cairo
import cv2
import numpy as np

from ._ffmpeg import build_ffmpeg_command
from .geometry import stroke_length
from .native_backend import DEFAULT_DRY_WINDOW_T, NativeWhiteboardScene, native_available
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

    Accepts 2-tuples ``(kind, payload)`` or 3-tuples ``(kind, payload, _)`` and
    returns ``(scheduled_items, recommended_duration_s)``. Lower ``glyph_px_per_sec``
    (e.g. 220) gives slow, deliberate calligraphy; higher values (e.g. 700) give a
    brisk speed-sketch.
    """
    if glyph_px_per_sec <= 0.0 or hl_px_per_sec <= 0.0:
        raise ValueError("glyph_px_per_sec and hl_px_per_sec must be > 0")
    if not items:
        return ([], 0.0)

    durations: List[Tuple[str, Any, float]] = []
    for entry in items:
        kind, payload = entry[0], entry[1]
        if kind == "strokes":
            px = _strokes_total_px(payload)
            dur = max(0.08, px / glyph_px_per_sec)
        elif kind == "hl":
            w = float(payload[2]) if len(payload) >= 3 else 200.0
            dur = max(0.15, w / hl_px_per_sec)
        elif kind == "poly":
            dur = max(0.04, poly_sec)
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
        dry_window_t: float = DEFAULT_DRY_WINDOW_T,
    ) -> None:
        if backend not in ("auto", "native", "cairo"):
            raise ValueError(f"backend must be 'auto', 'native', or 'cairo', got {backend!r}")

        dry_window_f = float(dry_window_t)
        if not math.isfinite(dry_window_f) or dry_window_f < 0.0:
            raise ValueError(f"dry_window_t must be a finite number >= 0.0, got {dry_window_t!r}")

        use_native = (backend == "native") or (backend == "auto" and native_available())
        self._native: Optional[NativeWhiteboardScene] = None

        if use_native:
            self._native = NativeWhiteboardScene(
                paper_buf=paper_buf,
                scheduled_items=scheduled_items,
                W=W,
                H=H,
                viewport_h=viewport_h,
                dry_window_t=dry_window_f,
            )
            self.backend = "native"
            self.W = self._native.W
            self.H = self._native.H
            self.viewport_h = self._native.viewport_h
            self.dry_window_t = self._native.dry_window_t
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
        self.dry_window_t = dry_window_f

        self.items = list(scheduled_items)
        self._stroke_meta: List[Optional[Tuple[np.ndarray, float, np.ndarray]]] = []
        for kind, payload, t0, t1 in self.items:
            if kind == "strokes":
                lengths = [
                    max(1.0, stroke_length(s["pts"] if isinstance(s, dict) else s))
                    for s in payload
                ]
                n_s = len(lengths)
                cum = np.empty(n_s + 1, dtype=np.float64)
                cum[0] = 0.0
                acc_l = 0.0
                for si, sl in enumerate(lengths):
                    acc_l += sl
                    cum[si + 1] = acc_l
                if n_s > 0:
                    if math.isfinite(acc_l) and acc_l > 0.0 and np.all(np.isfinite(cum[1:])):
                        fracs = np.clip(cum[1:] / acc_l, 0.0, 1.0)
                    else:
                        fracs = np.linspace(1.0 / n_s, 1.0, n_s, dtype=np.float64)
                    dep_t = float(t0) + (float(t1) - float(t0)) * fracs
                    dep_t[-1] = float(t1)
                else:
                    dep_t = np.empty(0, dtype=np.float64)
                self._stroke_meta.append((cum, acc_l, dep_t))
            else:
                self._stroke_meta.append(None)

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
            self._baked_up_to = int(value)
            self._active_sub_baked = 0
            self._wet_up_to = self._baked_up_to

    @property
    def wet_up_to(self) -> int:
        if self._native is not None:
            return self._native.wet_up_to
        return self._wet_up_to

    def reset(self) -> None:
        """Restore the baked canvas to blank paper so the scene can be replayed or sought backwards."""
        if self._native is not None:
            self._native.reset()
            return
        np.copyto(self.baked_buf, self._paper_origin)
        self.baked_surf.mark_dirty()
        self._baked_up_to = 0
        self._active_sub_baked = 0
        self._wet_up_to = 0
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
            for k, item in enumerate(raw_list):
                lp = p if n_poly == 1 else max(0.0, min(1.0, scaled - k))
                if lp <= 0.001:
                    break
                pts = item.get("pts", [])
                if len(pts) < 3:
                    continue
                mode = item.get("mode", "alpha_over")
                col = item.get("color", (0.0, 0.0, 0.0))
                alpha = float(item.get("alpha", 1.0)) * lp
                ctx.save()
                ctx.move_to(pts[0][0], pts[0][1])
                for px, py in pts[1:]:
                    ctx.line_to(px, py)
                ctx.close_path()
                if mode in ("paper_copy", 0):
                    ctx.clip()
                    ctx.set_source_surface(self._paper_surf, 0, 0)
                    ctx.paint_with_alpha(alpha)
                elif mode in ("multiply", 1):
                    ctx.set_operator(cairo.OPERATOR_MULTIPLY)
                    ctx.set_source_rgba(col[0], col[1], col[2], alpha)
                    ctx.fill()
                else:
                    ctx.set_operator(cairo.OPERATOR_OVER)
                    ctx.set_source_rgba(col[0], col[1], col[2], alpha)
                    ctx.fill()
                ctx.restore()
            return (None, None)
        if kind == "art" and isinstance(payload, TracedWatercolorArt):
            return ("pen", payload.draw(ctx, p, view_top=0, view_bot=self.H))
        return (None, None)

    def render_frame(self, norm_t: float, offset_y: float = 0.0) -> Tuple[np.ndarray, bool]:
        """Render frame at normalized scene time ``norm_t`` (>= 0.0).

        When ``viewport_h`` is set on the scene, returns the ``(viewport_h, W, 4)``
        cropped camera window starting at vertical scroll ``offset_y``.
        """
        if self._native is not None:
            return self._native.render_frame(norm_t, offset_y=offset_y)

        norm_t = max(0.0, float(norm_t))
        if norm_t < self._last_t:
            self.reset()
        self._last_t = norm_t

        dry_window = self.dry_window_t
        dry_cutoff = norm_t - dry_window

        # 1. Permanently bake newly fully-dry items onto baked_surf in strict painter's order
        while self._baked_up_to < len(self.items):
            kind, payload, _, t1 = self.items[self._baked_up_to]
            item_dry = (t1 <= dry_cutoff) if kind == "strokes" else (t1 <= norm_t)
            if not item_dry:
                break
            if kind == "strokes":
                if self._active_sub_baked < len(payload):
                    draw_brush_strokes_progressive(
                        self.baked_ctx,
                        payload,
                        1.0,
                        age=1.0,
                        start_stroke=self._active_sub_baked,
                    )
            else:
                self._draw_item(self.baked_ctx, kind, payload, 1.0)
            self._baked_up_to += 1
            self._active_sub_baked = 0

        # 2. Sub-stroke dry bake for earliest unbaked "strokes" item before copying to frame_buf
        if self._baked_up_to < len(self.items):
            kind, payload, t0, t1 = self.items[self._baked_up_to]
            if kind == "strokes" and norm_t > t0:
                meta = self._stroke_meta[self._baked_up_to]
                assert meta is not None
                cum, total_len, dep_t = meta
                n_s = len(dep_t)
                if n_s > 0:
                    if norm_t >= t1:
                        done_count = n_s
                    else:
                        active_p = min(1.0, (norm_t - t0) / max(1e-5, t1 - t0))
                        target_len = active_p * total_len
                        done_count = int(np.searchsorted(cum, target_len, side="right")) - 1
                        done_count = max(0, min(n_s, done_count))
                    if dry_window <= 0.0:
                        dry_count = done_count
                    else:
                        dry_count = min(done_count, int(np.searchsorted(dep_t, dry_cutoff, side="right")))
                    if dry_count > self._active_sub_baked:
                        draw_brush_strokes_progressive(
                            self.baked_ctx,
                            payload,
                            1.0,
                            age=1.0,
                            start_stroke=self._active_sub_baked,
                            end_stroke=dry_count,
                        )
                        self._active_sub_baked = dry_count

        self.baked_surf.flush()
        np.copyto(self.frame_buf, self.baked_buf)
        self.frame_surf.mark_dirty()

        # 3. Render wet-window items and active partial item onto frame_ctx in painter's order
        is_drawing = False
        self._wet_up_to = self._baked_up_to
        idx = self._baked_up_to
        while idx < len(self.items):
            kind, payload, t0, t1 = self.items[idx]
            if norm_t <= t0:
                break
            self._wet_up_to = idx
            is_active_item = norm_t < t1
            p = 1.0 if not is_active_item else min(1.0, (norm_t - t0) / max(1e-5, t1 - t0))

            if kind == "strokes":
                start_s = self._active_sub_baked if idx == self._baked_up_to else 0
                if dry_window > 0.0:
                    meta = self._stroke_meta[idx]
                    assert meta is not None
                    _, _, dep_t = meta
                    ages = np.clip((norm_t - dep_t) / dry_window, 0.0, 1.0)
                    tip = draw_brush_strokes_progressive(
                        self.frame_ctx,
                        payload,
                        p,
                        age=0.0,
                        stroke_ages=ages,
                        start_stroke=start_s,
                    )
                else:
                    tip = draw_brush_strokes_progressive(
                        self.frame_ctx,
                        payload,
                        p,
                        age=1.0,
                        start_stroke=start_s,
                    )
                tool = "pen"
            else:
                tool, tip = self._draw_item(self.frame_ctx, kind, payload, p)

            if is_active_item and tip is not None:
                is_drawing = True
                if tool == "pen":
                    draw_fountain_pen_nib(self.frame_ctx, tip[0], tip[1], color=tip[2])
                elif tool == "hl":
                    draw_chisel_highlighter_nib(self.frame_ctx, tip[0], tip[1], color=tip[2])
            idx += 1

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
        dt = 1.0 / (n_draw - 1)
        end_oy = offset_y_fn(1.0) if offset_y_fn is not None else 0.0
        for i in range(n_draw):
            t = i * dt
            oy = offset_y_fn(t) if offset_y_fn is not None else 0.0
            bgra, _ = self.render_frame(t, offset_y=oy)
            last_bytes = np.ascontiguousarray(bgra).tobytes()
            proc.stdin.write(last_bytes)
        for j in range(n_hold):
            if self.dry_window_t > 0.0 and self._baked_up_to < len(self.items):
                t_hold = 1.0 + (j + 1) * dt
                bgra, _ = self.render_frame(t_hold, offset_y=end_oy)
                last_bytes = np.ascontiguousarray(bgra).tobytes()
            proc.stdin.write(last_bytes)
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr}")
        return out
