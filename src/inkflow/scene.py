"""Single-pen sequential scheduler and incremental whiteboard scene renderer."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

import cairo
import cv2
import numpy as np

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
            )
        from PIL import Image

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.reset()
        n_frames = max(2, int(round(fps * duration_s)))
        frame_ms = int(round(1000 / fps))
        pil_frames = []
        durations = []

        for i in range(n_frames):
            t = i / (n_frames - 1)
            oy = offset_y_fn(t) if offset_y_fn is not None else 0.0
            bgra, _ = self.render_frame(t, offset_y=oy)
            rgb = bgra[:, :, [2, 1, 0]]
            pil_frames.append(Image.fromarray(rgb, mode="RGB"))
            durations.append(frame_ms)

        if hold_end_s > 0:
            durations[-1] = int(round(hold_end_s * 1000))

        palette_img = pil_frames[-1].quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
        quantized = [f.quantize(palette=palette_img, dither=Image.Dither.NONE) for f in pil_frames]
        quantized[0].save(
            str(out),
            save_all=True,
            append_images=quantized[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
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
            )
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.reset()
        out_h = self.viewport_h if self.viewport_h is not None else self.H
        n_draw = max(2, int(round(fps * duration_s)))
        n_hold = max(0, int(round(fps * hold_end_s)))

        cmd = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgra",
            "-s", f"{self.W}x{out_h}",
            "-r", str(fps),
            "-i", "-",
        ]
        if audio_path is not None:
            cmd.extend(["-i", str(audio_path)])
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf)])
        if audio_path is not None:
            cmd.extend(["-c:a", "aac", "-shortest"])
        cmd.append(str(out))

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
