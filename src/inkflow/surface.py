"""Cairo surface helpers: rag paper, highlighters, calligraphic brush, nibs, and watercolor tracing."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple, Union

import cairo
import cv2
import numpy as np

from .palette import INK, HL_YELLOW
from .geometry import _hash_noise, stroke_length

Color = Tuple[float, float, float]
Point = Tuple[float, float]


def create_notebook_paper_surface(
    W: int = 1920,
    H: int = 1080,
    ruled: bool = True,
    seed: int = 42,
    margin_x: Optional[int] = None,
    rule_spacing: Optional[int] = None,
    top_margin: Optional[int] = None,
) -> Tuple[cairo.ImageSurface, np.ndarray]:
    """Warm rag-paper grain (#F4F1E8) with editorial vignette and resolution-scaled notebook ruling."""
    rng = np.random.default_rng(seed)
    base = np.zeros((H, W, 4), dtype=np.uint8)
    grain = rng.normal(0.0, 2.2, (H, W, 1))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / max(1.0, W * 0.5)
    ny = (yy - H * 0.5) / max(1.0, H * 0.5)
    vig = 1.0 - 0.055 * np.clip(nx * nx + ny * ny, 0.0, 2.0)

    base[:, :, 0] = np.clip((232.0 + grain[:, :, 0]) * vig, 0, 255).astype(np.uint8)
    base[:, :, 1] = np.clip((241.0 + grain[:, :, 0]) * vig, 0, 255).astype(np.uint8)
    base[:, :, 2] = np.clip((244.0 + grain[:, :, 0]) * vig, 0, 255).astype(np.uint8)
    base[:, :, 3] = 255

    surf = cairo.ImageSurface.create_for_data(base, cairo.FORMAT_ARGB32, W, H, W * 4)
    if ruled:
        scale = H / 1080.0
        mx = margin_x if margin_x is not None else max(24, int(round(92 * scale)))
        step = rule_spacing if rule_spacing is not None else max(18, int(round(52 * scale)))
        y0 = top_margin if top_margin is not None else max(24, int(round(138 * scale)))
        bot_pad = max(10, int(round(30 * scale)))
        m_gap = max(3, int(round(6 * scale)))

        ctx = cairo.Context(surf)
        ctx.set_source_rgba(0.35, 0.45, 0.62, 0.075)
        ctx.set_line_width(max(0.8, 1.0 * scale))
        for y in range(y0, H - bot_pad, step):
            ctx.move_to(0, y)
            ctx.line_to(W, y)
            ctx.stroke()
        ctx.set_source_rgba(0.80, 0.26, 0.26, 0.14)
        ctx.set_line_width(max(1.0, 1.6 * scale))
        ctx.move_to(mx, 0)
        ctx.line_to(mx, H)
        ctx.stroke()
        ctx.set_source_rgba(0.80, 0.26, 0.26, 0.09)
        ctx.move_to(mx + m_gap, 0)
        ctx.line_to(mx + m_gap, H)
        ctx.stroke()
    return surf, base


def draw_organic_highlighter_progressive(
    ctx: cairo.Context,
    x0: float,
    y_mid: float,
    width: float,
    height: float,
    progress: float,
    color: Color = HL_YELLOW,
    seed: int = 1,
    offset_y: float = 0.0,
) -> Optional[Tuple[float, float, Color]]:
    """Draw a rough-edged multiply-blended highlighter sweep up to ``progress`` in [0, 1].

    Note: ``y_mid`` is the vertical CENTER of the highlighter band (unlike ``y`` in
    ``build_mathjax_strokes`` / ``build_handwriting_strokes``, which is the cap-top).
    Use ``bbox.y_mid(y)`` from ``measure_mathjax_bbox()`` or ``NotebookCanvas.math(..., highlight=...)``.
    """
    p = max(0.0, min(1.0, progress))
    if p <= 0.001:
        return None
    ym = y_mid - offset_y
    cur_w = width * p
    steps = max(4, int(cur_w / 14))
    top_pts, bot_pts = [], []
    for i in range(steps + 1):
        frac = i / steps
        px = x0 + cur_w * frac
        wob_t = _hash_noise(i * 1.7, seed) * 2.0 + math.sin(frac * math.pi * 2.5 + seed) * 1.1
        wob_b = _hash_noise(i * 2.3, seed + 9) * 2.0 - math.sin(frac * math.pi * 2.1 + seed) * 1.1
        top_pts.append((px, ym - height * 0.5 + wob_t))
        bot_pts.append((px, ym + height * 0.5 + wob_b))

    ctx.save()
    ctx.set_operator(cairo.OPERATOR_MULTIPLY)
    r, g, b = color
    ctx.set_source_rgba(r, g, b, 0.68)
    ctx.move_to(*top_pts[0])
    for pt in top_pts[1:]:
        ctx.line_to(*pt)
    ctx.line_to(top_pts[-1][0] - height * 0.22, bot_pts[-1][1])
    for pt in reversed(bot_pts[:-1]):
        ctx.line_to(*pt)
    ctx.close_path()
    ctx.fill()
    ctx.restore()

    if p < 0.999:
        return (x0 + cur_w, ym, color)
    return None


def draw_chisel_highlighter_nib(ctx: cairo.Context, x: float, y: float, color: Color = HL_YELLOW) -> None:
    """Render an angled chisel-tip highlighter marker with soft drop shadow."""
    ctx.save()
    ctx.translate(x, y)
    ctx.save()
    ctx.translate(14, 18)
    ctx.rotate(-0.62)
    ctx.set_source_rgba(0.10, 0.08, 0.06, 0.14)
    ctx.rectangle(0, -14, 175, 28)
    ctx.fill()
    ctx.restore()

    ctx.rotate(-0.68)
    r, g, b = color
    ctx.set_source_rgb(r * 0.92, g * 0.92, b * 0.92)
    ctx.move_to(-4, -10)
    ctx.line_to(22, -12)
    ctx.line_to(22, 12)
    ctx.line_to(-8, 10)
    ctx.close_path()
    ctx.fill()
    ctx.set_source_rgba(0.2, 0.2, 0.2, 0.4)
    ctx.set_line_width(1.2)
    ctx.stroke()
    ctx.set_source_rgb(0.22, 0.22, 0.24)
    ctx.rectangle(22, -14, 24, 28)
    ctx.fill()

    grad = cairo.LinearGradient(46, -17, 46, 17)
    grad.add_color_stop_rgb(0.0, min(1.0, r + 0.18), min(1.0, g + 0.18), min(1.0, b + 0.18))
    grad.add_color_stop_rgb(0.5, r, g, b)
    grad.add_color_stop_rgb(1.0, r * 0.65, g * 0.65, b * 0.65)
    ctx.set_source(grad)
    ctx.rectangle(46, -17, 145, 34)
    ctx.fill()
    ctx.set_source_rgba(1, 1, 1, 0.35)
    ctx.rectangle(50, -12, 135, 5)
    ctx.fill()
    ctx.restore()


class TracedWatercolorArt:
    """Separates an ink-and-watercolor image into pen-traced ink contours + watercolor wash.

    Preserves the input image aspect ratio by scaling its longest side to ``size``.
    """

    def __init__(
        self,
        img_path: Union[str, Any],
        doc_cx: float,
        doc_cy: float,
        size: int = 470,
        crop_watermark_corner: bool = False,
    ) -> None:
        raw = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if raw is None:
            raise FileNotFoundError(f"Could not read image at {img_path!r}")
        sh, sw = raw.shape[:2]
        scale = size / max(1, max(sw, sh))
        self.w = max(1, int(round(sw * scale)))
        self.h = max(1, int(round(sh * scale)))
        self.size = size
        self.x0 = int(doc_cx - self.w / 2)
        self.y0 = int(doc_cy - self.h / 2)

        # Sample top-left patch safely regardless of image dimensions
        py0, py1 = min(sh - 1, int(sh * 0.02)), max(1, min(sh, max(2, int(sh * 0.12))))
        px0, px1 = min(sw - 1, int(sw * 0.02)), max(1, min(sw, max(2, int(sw * 0.12))))
        bg_bgr = np.median(raw[py0:py1, px0:px1].reshape(-1, 3), axis=0).astype(np.float32)
        if crop_watermark_corner:
            raw[int(sh * 0.86):, int(sw * 0.86):] = bg_bgr.astype(np.uint8)
        resized = cv2.resize(raw, (self.w, self.h), interpolation=cv2.INTER_AREA).astype(np.float32)
        norm = np.clip(resized / np.maximum(bg_bgr, 1.0) * 255.0, 0, 255).astype(np.uint8)
        norm[np.max(255 - norm, axis=2) < 14] = 255

        gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
        sat = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)[:, :, 1]
        ink_u8 = ((((gray < 145) & (sat < 130)) | (gray < 95)).astype(np.uint8)) * 255
        self.ink_bgr = np.full_like(norm, 255)
        ink_soft = cv2.dilate(ink_u8, np.ones((2, 2), np.uint8), iterations=1)
        self.ink_bgr[ink_soft > 0] = norm[ink_soft > 0]
        self.wash_bgr = norm.copy()
        self._ink_f32 = self.ink_bgr.astype(np.float32)
        self._wash_delta_f32 = self.wash_bgr.astype(np.float32) - self._ink_f32
        self._non_ink_mask = ink_soft == 0

        contours, _ = cv2.findContours(ink_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        raw_paths = []
        for c in contours:
            if len(c) < 5:
                continue
            pts = [(float(p[0][0]), float(p[0][1])) for p in cv2.approxPolyDP(c, 1.6, False)]
            if len(pts) >= 2 and stroke_length(pts) >= 5.0:
                raw_paths.append((stroke_length(pts), pts))
        raw_paths.sort(key=lambda item: -item[0])

        def chain_nearest(pool: List[List[Point]]) -> List[List[Point]]:
            res: List[List[Point]] = []
            if not pool:
                return res
            pool.sort(key=lambda p: p[0][1] * 0.8 + p[0][0] * 0.4)
            cur = pool.pop(0)
            res.append(cur)
            while pool:
                ex, ey = cur[-1]
                bi, bd, brev = 0, 1e18, False
                for idx, cand in enumerate(pool):
                    d0 = (cand[0][0] - ex) ** 2 + (cand[0][1] - ey) ** 2
                    d1 = (cand[-1][0] - ex) ** 2 + (cand[-1][1] - ey) ** 2
                    if d0 < bd:
                        bi, bd, brev = idx, d0, False
                    if d1 < bd:
                        bi, bd, brev = idx, d1, True
                nxt = pool.pop(bi)
                if brev:
                    nxt = list(reversed(nxt))
                res.append(nxt)
                cur = nxt
            return res

        self.paths = chain_nearest([p for _, p in raw_paths[:18]]) + chain_nearest([p for _, p in raw_paths[18:]])
        self.total_len = sum(max(1.0, stroke_length(p)) for p in self.paths) + 1e-6

        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        denom = max(1.0, self.w * 0.65 + self.h * 0.85)
        self.wash_order = np.clip((xx * 0.65 + yy * 0.85) / denom + 0.045 * np.sin(yy * 0.06), 0.0, 1.0)

        # Pre-sort non-ink, non-white wash pixels by wash_order for O(band) contiguous wash blending
        wash_active_mask = self._non_ink_mask & np.any(self.wash_bgr < 255, axis=2)
        wy, wx = np.nonzero(wash_active_mask)
        if wy.size > 0:
            ord_vals = self.wash_order[wy, wx]
            order = np.argsort(ord_vals, kind="mergesort")
            self._wash_y = np.ascontiguousarray(wy[order], dtype=np.int32)
            self._wash_x = np.ascontiguousarray(wx[order], dtype=np.int32)
            self._wash_ord_sorted = np.ascontiguousarray(ord_vals[order], dtype=np.float32)
            self._wash_bgr_sorted = np.ascontiguousarray(self.wash_bgr[self._wash_y, self._wash_x], dtype=np.uint8)
            self._wash_ink_f32_sorted = np.ascontiguousarray(
                self._ink_f32[self._wash_y, self._wash_x], dtype=np.float32
            )
            self._wash_delta_f32_sorted = np.ascontiguousarray(
                self._wash_delta_f32[self._wash_y, self._wash_x], dtype=np.float32
            )
            self._wash_flat_idx = np.ascontiguousarray(
                self._wash_y.astype(np.intp) * self.w + self._wash_x.astype(np.intp)
            )
        else:
            self._wash_y = np.empty(0, dtype=np.int32)
            self._wash_x = np.empty(0, dtype=np.int32)
            self._wash_ord_sorted = np.empty(0, dtype=np.float32)
            self._wash_bgr_sorted = np.empty((0, 3), dtype=np.uint8)
            self._wash_ink_f32_sorted = np.empty((0, 3), dtype=np.float32)
            self._wash_delta_f32_sorted = np.empty((0, 3), dtype=np.float32)
            self._wash_flat_idx = np.empty(0, dtype=np.intp)

        self._bgra = np.full((self.h, self.w, 4), 255, dtype=np.uint8)
        self._surf = cairo.ImageSurface.create_for_data(self._bgra, cairo.FORMAT_ARGB32, self.w, self.h, self.w * 4)
        self.reset()

    def reset(self) -> None:
        """Reset progressive ink reveal state so the artwork can be re-rendered or sought backwards."""
        self.reveal_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.drawn_len = 0.0
        self.cur_path_idx = 0
        self.cur_pt_idx = 0
        self.cur_seg_rem = 0.0
        self.last_tip: Optional[Point] = None
        self.finished_ink = False
        self._last_key: Optional[float] = None
        self._last_progress = -1.0
        self._wash_done_idx = 0
        self._native_wash_baked_idx = 0
        self._ink_bx0 = self.w
        self._ink_by0 = self.h
        self._ink_bx1 = 0
        self._ink_by1 = 0
        self._bgra.fill(255)
        self._surf.mark_dirty()

    def _advance_ink_to(
        self, target_len: float
    ) -> Tuple[Optional[Point], Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]:
        budget = target_len - self.drawn_len
        segs: List[Tuple[int, int, int, int]] = []
        min_x = self.w
        min_y = self.h
        max_x = -1
        max_y = -1
        while budget > 0 and self.cur_path_idx < len(self.paths):
            pts = self.paths[self.cur_path_idx]
            if self.cur_pt_idx >= len(pts) - 1:
                self.cur_path_idx += 1
                self.cur_pt_idx = 0
                self.cur_seg_rem = 0.0
                continue
            p0, p1 = pts[self.cur_pt_idx], pts[self.cur_pt_idx + 1]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            seg = math.hypot(dx, dy)
            if seg < 1e-4:
                self.cur_pt_idx += 1
                self.cur_seg_rem = 0.0
                continue
            rem = seg - self.cur_seg_rem
            sx, sy = p0[0] + dx * (self.cur_seg_rem / seg), p0[1] + dy * (self.cur_seg_rem / seg)
            if budget >= rem:
                ex, ey = p1[0], p1[1]
                self.drawn_len += rem
                budget -= rem
                self.cur_pt_idx += 1
                self.cur_seg_rem = 0.0
            else:
                frac = (self.cur_seg_rem + budget) / seg
                ex, ey = p0[0] + dx * frac, p0[1] + dy * frac
                self.drawn_len += budget
                self.cur_seg_rem += budget
                budget = 0.0
            ix0, iy0 = int(sx), int(sy)
            ix1, iy1 = int(ex), int(ey)
            segs.append((ix0, iy0, ix1, iy1))
            if ix0 < min_x:
                min_x = ix0
            if ix1 < min_x:
                min_x = ix1
            if iy0 < min_y:
                min_y = iy0
            if iy1 < min_y:
                min_y = iy1
            if ix0 > max_x:
                max_x = ix0
            if ix1 > max_x:
                max_x = ix1
            if iy0 > max_y:
                max_y = iy0
            if iy1 > max_y:
                max_y = iy1
            self.last_tip = (self.x0 + ex, self.y0 + ey)

        if not segs:
            return self.last_tip, None, None

        rx0 = max(0, min_x - 6)
        ry0 = max(0, min_y - 6)
        rx1 = min(self.w, max_x + 7)
        ry1 = min(self.h, max_y + 7)
        if rx0 >= rx1 or ry0 >= ry1:
            return self.last_tip, None, None

        prev_sub = self.reveal_mask[ry0:ry1, rx0:rx1].copy()
        for ix0, iy0, ix1, iy1 in segs:
            cv2.line(self.reveal_mask, (ix0, iy0), (ix1, iy1), 255, 10)
        new_sub = self.reveal_mask[ry0:ry1, rx0:rx1]
        delta_u8 = np.bitwise_and(new_sub, np.bitwise_not(prev_sub))
        return self.last_tip, (rx0, ry0, rx1, ry1), delta_u8

    def draw(
        self,
        ctx: cairo.Context,
        progress: float,
        offset_y: float = 0.0,
        view_top: float = 0,
        view_bot: float = 1080,
    ) -> Optional[Tuple[float, float, Color]]:
        if progress < self._last_progress:
            self.reset()
        self._last_progress = progress
        if progress <= 0.0:
            return None
        sy0 = self.y0 - offset_y
        if sy0 + self.h < view_top - 40 or sy0 > view_bot + 40:
            if progress >= 0.82 and not self.finished_ink:
                self.reveal_mask[:, :] = 255
                self.finished_ink = True
                self._bgra[:, :, 0:3] = self.ink_bgr
                self._bgra[:, :, 3] = 255
                self._surf.mark_dirty()
            return None
        active_tip = None
        if progress < 0.82:
            tip, dirty_rect, _ = self._advance_ink_to((progress / 0.82) * self.total_len)
            if tip is not None:
                active_tip = (tip[0], tip[1] - offset_y, INK)
            if dirty_rect is not None:
                rx0, ry0, rx1, ry1 = dirty_rect
                self._bgra[ry0:ry1, rx0:rx1, 0:3] = np.where(
                    (self.reveal_mask[ry0:ry1, rx0:rx1] > 0)[:, :, None],
                    self.ink_bgr[ry0:ry1, rx0:rx1],
                    255,
                )
                self._surf.mark_dirty_rectangle(rx0, ry0, rx1 - rx0, ry1 - ry0)
                if rx0 < self._ink_bx0:
                    self._ink_bx0 = rx0
                if ry0 < self._ink_by0:
                    self._ink_by0 = ry0
                if rx1 > self._ink_bx1:
                    self._ink_bx1 = rx1
                if ry1 > self._ink_by1:
                    self._ink_by1 = ry1
            if self._ink_bx0 < self._ink_bx1 and self._ink_by0 < self._ink_by1:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_MULTIPLY)
                ctx.set_source_surface(self._surf, self.x0, sy0)
                ctx.rectangle(
                    self.x0 + self._ink_bx0,
                    sy0 + self._ink_by0,
                    self._ink_bx1 - self._ink_bx0,
                    self._ink_by1 - self._ink_by0,
                )
                ctx.fill()
                ctx.restore()
            return active_tip
        else:
            if not self.finished_ink:
                self._advance_ink_to(self.total_len)
                self.reveal_mask[:, :] = 255
                self.finished_ink = True
                self._bgra[:, :, 0:3] = self.ink_bgr
                self._bgra[:, :, 3] = 255
                self._surf.mark_dirty()
            wash_p = min(1.0, (progress - 0.82) / 0.18)
            rkey = round(progress, 3)
            if rkey != self._last_key:
                self._last_key = rkey
                n_wash = int(self._wash_ord_sorted.size)
                if n_wash > 0:
                    flat_bgra = self._bgra.reshape(-1, 4)
                    if wash_p >= 1.0:
                        if self._wash_done_idx < n_wash:
                            s0 = self._wash_done_idx
                            flat_bgra[self._wash_flat_idx[s0:], :3] = self._wash_bgr_sorted[s0:]
                            xs = self._wash_x[s0:]
                            ys = self._wash_y[s0:]
                            rx0, ry0 = int(xs.min()), int(ys.min())
                            rx1, ry1 = int(xs.max()) + 1, int(ys.max()) + 1
                            self._surf.mark_dirty_rectangle(rx0, ry0, rx1 - rx0, ry1 - ry0)
                            self._wash_done_idx = n_wash
                    elif wash_p > 0.0:
                        done_thresh = np.float32(wash_p * 1.18 - 0.18)
                        active_thresh = np.float32(wash_p * 1.18)
                        s0 = self._wash_done_idx
                        idx_done = int(np.searchsorted(self._wash_ord_sorted, done_thresh, side="right"))
                        if idx_done < s0:
                            idx_done = s0
                        idx_act = int(np.searchsorted(self._wash_ord_sorted, active_thresh, side="left"))
                        if idx_act < idx_done:
                            idx_act = idx_done
                        if idx_done > s0:
                            flat_bgra[self._wash_flat_idx[s0:idx_done], :3] = self._wash_bgr_sorted[s0:idx_done]
                            self._wash_done_idx = idx_done
                        if idx_act > idx_done:
                            sw = np.clip(
                                (active_thresh - self._wash_ord_sorted[idx_done:idx_act]) * np.float32(1.0 / 0.18),
                                0.0,
                                1.0,
                            )[:, None]
                            flat_bgra[self._wash_flat_idx[idx_done:idx_act], :3] = (
                                self._wash_ink_f32_sorted[idx_done:idx_act]
                                + self._wash_delta_f32_sorted[idx_done:idx_act] * sw
                            ).astype(np.uint8)
                        if idx_act > s0:
                            xs = self._wash_x[s0:idx_act]
                            ys = self._wash_y[s0:idx_act]
                            rx0, ry0 = int(xs.min()), int(ys.min())
                            rx1, ry1 = int(xs.max()) + 1, int(ys.max()) + 1
                            self._surf.mark_dirty_rectangle(rx0, ry0, rx1 - rx0, ry1 - ry0)

        ctx.save()
        ctx.set_operator(cairo.OPERATOR_MULTIPLY)
        ctx.set_source_surface(self._surf, self.x0, sy0)
        ctx.paint()
        ctx.restore()
        return active_tip


def _normalize_stroke(s: Any, default_color: Color = INK, default_width: float = 2.4) -> Tuple[Sequence[Point], Color, float]:
    if isinstance(s, dict):
        return s["pts"], s.get("color", default_color), s.get("width", default_width)
    return s, default_color, default_width


def draw_brush_strokes_progressive(
    ctx: cairo.Context,
    strokes: Sequence[Any],
    progress: float,
    offset_y: float = 0.0,
) -> Optional[Tuple[float, float, Color]]:
    """Draw calligraphic variable-pressure strokes up to ``progress`` in [0, 1].

    Clips to the active strokes' tight bounding box and composites via a single
    opaque Cairo group painted at 0.95 alpha so adjacent round-cap segments never
    create darker overlap dots at joints while keeping 1080p rendering fast.
    """
    if progress <= 0.0 or not strokes:
        return None
    norm = [_normalize_stroke(s) for s in strokes]
    lengths = [max(1.0, stroke_length(pts)) for pts, _, _ in norm]
    target_len = min(1.0, progress) * sum(lengths)

    # Compute tight clip bounds for the strokes we will draw
    min_x = min_y = 1e9
    max_x = max_y = -1e9
    max_w = 2.4
    acc_b = 0.0
    for (pts, _, bw), slen in zip(norm, lengths):
        if acc_b >= target_len:
            break
        if len(pts) >= 2:
            if bw > max_w:
                max_w = bw
            for px, py in pts:
                py_s = py - offset_y
                if px < min_x: min_x = px
                if px > max_x: max_x = px
                if py_s < min_y: min_y = py_s
                if py_s > max_y: max_y = py_s
        acc_b += slen
    if max_x < min_x:
        return None

    pad = max_w * 2.5 + 4.0
    ctx.save()
    ctx.rectangle(min_x - pad, min_y - pad, (max_x - min_x) + 2.0 * pad, (max_y - min_y) + 2.0 * pad)
    ctx.clip()
    ctx.push_group()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)

    acc, active_tip = 0.0, None
    for (pts, color, base_width), slen in zip(norm, lengths):
        if acc >= target_len:
            break
        if len(pts) < 2:
            acc += slen
            continue
        r, g, b = color
        draw_limit = slen if (acc + slen <= target_len) else (target_len - acc)
        is_partial = acc + slen > target_len
        cur = 0.0
        tip_x, tip_y = pts[0][0], pts[0][1] - offset_y

        ctx.set_source_rgb(r, g, b)
        for i in range(len(pts) - 1):
            x0, y0 = pts[i][0], pts[i][1] - offset_y
            x1, y1 = pts[i + 1][0], pts[i + 1][1] - offset_y
            seg = math.hypot(x1 - x0, y1 - y0)
            if seg < 1e-5:
                continue
            done = cur + seg > draw_limit
            if done:
                frac = max(0.0, (draw_limit - cur) / seg)
                x1, y1 = x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac
            tip_x, tip_y = x1, y1
            t_along = (cur + seg * 0.5) / max(1.0, slen)
            w = (
                base_width
                * (0.68 + 0.42 * (math.sin(min(1.0, max(0.05, t_along)) * math.pi) ** 0.35))
                * (1.0 + 0.32 * max(0.0, (y1 - y0) / (seg + 1e-5)))
            )
            ctx.set_line_width(w)
            ctx.move_to(x0, y0)
            ctx.line_to(x1, y1)
            ctx.stroke()
            cur += seg
            if done:
                break
        if is_partial:
            active_tip = (tip_x, tip_y, color)
            break
        acc += slen

    ctx.pop_group_to_source()
    ctx.paint_with_alpha(0.95)
    ctx.restore()
    return active_tip


def draw_fountain_pen_nib(ctx: cairo.Context, x: float, y: float, color: Color = INK) -> None:
    """Render a shaded metallic fountain pen nib and colored barrel with drop shadow."""
    ctx.save()
    ctx.translate(x, y)
    ctx.save()
    ctx.translate(12, 18)
    ctx.rotate(-0.66)
    ctx.set_source_rgba(0.10, 0.08, 0.06, 0.16)
    ctx.move_to(0, 0)
    ctx.line_to(48, -11)
    ctx.line_to(185, -13)
    ctx.line_to(185, 13)
    ctx.line_to(48, 11)
    ctx.close_path()
    ctx.fill()
    ctx.restore()

    ctx.rotate(-0.72)
    grad_nib = cairo.LinearGradient(0, -10, 0, 10)
    grad_nib.add_color_stop_rgb(0.0, 0.90, 0.90, 0.88)
    grad_nib.add_color_stop_rgb(0.45, 0.68, 0.68, 0.65)
    grad_nib.add_color_stop_rgb(1.0, 0.35, 0.35, 0.34)
    ctx.set_source(grad_nib)
    ctx.move_to(0, 0)
    ctx.curve_to(14, -4, 24, -10, 42, -8.5)
    ctx.line_to(46, 0)
    ctx.line_to(42, 8.5)
    ctx.curve_to(24, 10, 14, 4, 0, 0)
    ctx.close_path()
    ctx.fill()
    ctx.set_source_rgb(0.15, 0.15, 0.15)
    ctx.set_line_width(1.2)
    ctx.stroke()
    ctx.set_source_rgb(0.12, 0.12, 0.13)
    ctx.set_line_width(1.3)
    ctx.move_to(1.5, 0)
    ctx.line_to(24, 0)
    ctx.stroke()
    ctx.arc(25, 0, 2.3, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_source_rgba(*color, 0.95)
    ctx.arc(1.2, 0, 2.2, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_source_rgb(0.16, 0.16, 0.18)
    ctx.rectangle(42, -10.5, 34, 21)
    ctx.fill()
    ctx.set_source_rgb(0.84, 0.68, 0.24)
    ctx.rectangle(76, -11.2, 6, 22.4)
    ctx.fill()
    r, g, b = color
    grad_bar = cairo.LinearGradient(82, -12, 82, 12)
    grad_bar.add_color_stop_rgb(0.0, min(1.0, r + 0.25), min(1.0, g + 0.25), min(1.0, b + 0.25))
    grad_bar.add_color_stop_rgb(0.45, r, g, b)
    grad_bar.add_color_stop_rgb(1.0, r * 0.45, g * 0.45, b * 0.45)
    ctx.set_source(grad_bar)
    ctx.rectangle(82, -11.5, 130, 23)
    ctx.fill()
    ctx.set_source_rgba(1, 1, 1, 0.32)
    ctx.rectangle(84, -7.5, 124, 3.6)
    ctx.fill()
    ctx.restore()
