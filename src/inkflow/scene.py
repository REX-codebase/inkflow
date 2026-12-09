"""Single-pen sequential scheduler and incremental Cairo baked-canvas scene renderer."""

import subprocess
import cairo
import numpy as np

from .surface import (
    TracedWatercolorArt,
    draw_brush_strokes_progressive,
    draw_chisel_highlighter_nib,
    draw_fountain_pen_nib,
    draw_organic_highlighter_progressive,
)


def schedule_sequential(items, t_start=0.01, t_end=0.96, gap=0.004):
    """Strictly non-overlapping single-pen scheduler: ``t1[i] <= t0[i+1]`` and ``t1[-1] <= t_end`` ALWAYS."""
    if not items:
        return []
    n = len(items)
    total_span = max(1e-4, t_end - t_start)
    # Clamp gap so gaps never consume more than 30% of the total timeline or push items past t_end.
    max_total_gap = total_span * 0.30
    eff_gap = min(gap, max_total_gap / max(1, n - 1)) if n > 1 else 0.0
    avail = total_span - eff_gap * max(0, n - 1)
    total_w = sum(max(0.05, w) for _, _, w in items)
    cur = t_start
    out = []
    for idx, (kind, payload, w) in enumerate(items):
        span = avail * (max(0.05, w) / total_w)
        end_t = t_end if idx == n - 1 else cur + span
        out.append((kind, payload, cur, end_t))
        cur = end_t + (eff_gap if idx < n - 1 else 0.0)
    return out


class IncrementalWhiteboardScene:
    """Renders strictly sequential items onto a persistent baked Cairo surface.

    Completed items are baked once onto ``baked_surf`` and memcpy'd per frame; only the
    single active item and nib are rasterized live. Seeking backwards automatically
    resets the baked state cleanly.
    """

    def __init__(self, paper_buf, scheduled_items, W=None, H=None):
        h_buf, w_buf = paper_buf.shape[:2]
        self.W = W if W is not None else w_buf
        self.H = H if H is not None else h_buf
        self.items = scheduled_items
        self._paper_origin = paper_buf.copy()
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

    def reset(self):
        """Restore the baked canvas to blank paper so the scene can be replayed or sought backwards."""
        np.copyto(self.baked_buf, self._paper_origin)
        self.baked_surf.mark_dirty()
        self.baked_up_to = 0
        self._last_t = -1.0
        for kind, payload, _, _ in self.items:
            if kind == "art" and isinstance(payload, TracedWatercolorArt):
                payload.reset()

    def _draw_item(self, ctx, kind, payload, p):
        if kind == "strokes":
            return ("pen", draw_brush_strokes_progressive(ctx, payload, p))
        if kind == "hl":
            x0, y_mid, w, h, col, seed = payload
            return ("hl", draw_organic_highlighter_progressive(ctx, x0, y_mid, w, h, p, color=col, seed=seed))
        if kind == "art" and isinstance(payload, TracedWatercolorArt):
            return ("pen", payload.draw(ctx, p, view_top=0, view_bot=self.H))
        return (None, None)

    def render_frame(self, norm_t):
        """Render frame at normalized scene time ``norm_t`` in [0, 1]. Returns ``(frame_bgra, is_drawing)``."""
        norm_t = max(0.0, min(1.0, float(norm_t)))
        if norm_t < self._last_t:
            self.reset()
        self._last_t = norm_t

        while self.baked_up_to < len(self.items) and norm_t >= self.items[self.baked_up_to][3]:
            kind, payload, t0, t1 = self.items[self.baked_up_to]
            self._draw_item(self.baked_ctx, kind, payload, 1.0)
            self.baked_up_to += 1

        np.copyto(self.frame_buf, self.baked_buf)
        self.frame_surf.mark_dirty()

        is_drawing = False
        if self.baked_up_to < len(self.items):
            kind, payload, t0, t1 = self.items[self.baked_up_to]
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
        return self.frame_buf, is_drawing

    def render_gif(self, out_path, fps=20, duration_s=4.0, hold_end_s=1.2, colors=128):
        """Render the full animated whiteboard sequence directly to an optimized looping GIF."""
        from PIL import Image

        self.reset()
        n_frames = max(2, int(round(fps * duration_s)))
        frame_ms = int(round(1000 / fps))
        pil_frames = []
        durations = []

        for i in range(n_frames):
            t = i / (n_frames - 1)
            bgra, _ = self.render_frame(t)
            rgb = bgra[:, :, [2, 1, 0]]
            pil_frames.append(Image.fromarray(rgb, mode="RGB"))
            durations.append(frame_ms)

        if hold_end_s > 0:
            durations[-1] = int(round(hold_end_s * 1000))

        # Quantize against the completed final frame palette so ink & highlighter colors stay crisp.
        palette_img = pil_frames[-1].quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
        quantized = [f.quantize(palette=palette_img, dither=Image.Dither.NONE) for f in pil_frames]
        quantized[0].save(
            str(out_path),
            save_all=True,
            append_images=quantized[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        return out_path

    def render_mp4(self, out_path, fps=30, duration_s=5.0, hold_end_s=1.0, crf=18):
        """Stream frames directly to ffmpeg to encode an H.264 MP4 without temporary PNG files."""
        self.reset()
        n_draw = max(2, int(round(fps * duration_s)))
        n_hold = max(0, int(round(fps * hold_end_s)))
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgra",
            "-s", f"{self.W}x{self.H}",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", str(crf),
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        last_bytes = b""
        for i in range(n_draw):
            t = i / (n_draw - 1)
            bgra, _ = self.render_frame(t)
            last_bytes = bgra.tobytes()
            proc.stdin.write(last_bytes)
        for _ in range(n_hold):
            proc.stdin.write(last_bytes)
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr}")
        return out_path
