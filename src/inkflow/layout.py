"""Coordinate-free auto-layout notebook canvas engine (InkFlow v0.6.0, Spec 01)."""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .geometry import curved_arrow_strokes, hand_box_strokes, hand_underline_strokes
from .glyphs import build_handwriting_strokes, build_handwriting_word_chunks, measure_line_width
from .mathjax import Anchor, BBox, build_mathjax_strokes, measure_mathjax_bbox, measure_mathjax_width
from .native_backend import create_notebook_paper_native, native_available
from .palette import CRIMSON, HL_YELLOW, INK
from .scene import (
    CadenceProfile,
    IncrementalWhiteboardScene,
    _resolve_item_durations,
    resolve_cadence,
    schedule_by_speed,
)
from .surface import create_notebook_paper_surface

Color = Tuple[float, float, float]
Point = Tuple[float, float]
RawItem = Tuple[Any, ...]


class LayoutBox(dict):
    """Bounding box + named ``\\anchor{id}{...}`` dictionary returned by ``NotebookCanvas`` methods.

    Supports both block-level anchor geometry (``.cx``, ``.cy``, ``.top``, ``.bottom``,
    ``.left``, ``.right``, ``.top_pt``, ``.bottom_pt``, ``.left_pt``, ``.right_pt``)
    and sub-expression lookup (``eq['a']`` -> ``Anchor``).
    """

    def __init__(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        anchors: Optional[Dict[str, Anchor]] = None,
    ) -> None:
        super().__init__(anchors or {})
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.cx = 0.5 * (self.x0 + self.x1)
        self.cy = 0.5 * (self.y0 + self.y1)

    @property
    def left(self) -> float:
        return self.x0

    @property
    def right(self) -> float:
        return self.x1

    @property
    def top(self) -> float:
        return self.y0

    @property
    def bottom(self) -> float:
        return self.y1

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def center(self) -> Point:
        return (self.cx, self.cy)

    @property
    def top_pt(self) -> Point:
        return (self.cx, self.y0)

    @property
    def bottom_pt(self) -> Point:
        return (self.cx, self.y1)

    @property
    def left_pt(self) -> Point:
        return (self.x0, self.cy)

    @property
    def right_pt(self) -> Point:
        return (self.x1, self.cy)


def _resolve_arrow_endpoints(
    start: Union[Point, LayoutBox, Anchor],
    end: Union[Point, LayoutBox, Anchor],
    pad: float = 10.0,
) -> Tuple[Point, Point]:
    """Resolve two endpoints (raw points or LayoutBox/Anchor) into non-overlapping edge points."""
    def _as_box(obj: Any) -> Optional[Tuple[float, float, float, float, float, float]]:
        if isinstance(obj, (LayoutBox, Anchor)):
            return (obj.cx, obj.cy, obj.x0, obj.y0, obj.x1, obj.y1)
        return None

    sb = _as_box(start)
    eb = _as_box(end)
    sx = sb[0] if sb is not None else float(start[0])
    sy = sb[1] if sb is not None else float(start[1])
    ex = eb[0] if eb is not None else float(end[0])
    ey = eb[1] if eb is not None else float(end[1])

    dx, dy = ex - sx, ey - sy

    def _edge_pt(box: Tuple[float, float, float, float, float, float], vx: float, vy: float) -> Point:
        cx, cy, x0, y0, x1, y1 = box
        if abs(vx) < 1e-6 and abs(vy) < 1e-6:
            return (cx, cy)
        hw = max(1.0, 0.5 * (x1 - x0)) + pad
        hh = max(1.0, 0.5 * (y1 - y0)) + pad
        if abs(vy) * hw >= abs(vx) * hh:
            return (cx, y1 + pad if vy > 0 else y0 - pad)
        return (x1 + pad if vx > 0 else x0 - pad, cy)

    p0 = _edge_pt(sb, dx, dy) if sb is not None else (sx, sy)
    p1 = _edge_pt(eb, -dx, -dy) if eb is not None else (ex, ey)
    return p0, p1


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _wrap_text_lines(text: str, size: float, max_w: float) -> List[str]:
    """Word-wrap plain text lines so each line fits within ``max_w``."""
    out: List[str] = []
    for raw_para in text.split("\n"):
        if not raw_para.strip():
            out.append("")
            continue
        words = raw_para.split(" ")
        cur = ""
        for w in words:
            cand = w if not cur else f"{cur} {w}"
            if cur and measure_line_width(cand, size=size) > max_w:
                out.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            out.append(cur)
    return out


class _FlowRegion:
    """Base flow-cursor container shared by ``NotebookCanvas`` and column slots."""

    def __init__(
        self,
        root: "NotebookCanvas",
        x_start: float,
        max_w: float,
        cursor_y: float,
    ) -> None:
        self._root = root
        self.x_start = float(x_start)
        self.max_w = float(max_w)
        self.cursor_y = float(cursor_y)

    def _next_seed(self, seed: Optional[int]) -> int:
        return self._root._alloc_seed(seed)

    def _emit_item(self, kind: str, payload: Any, meta: Optional[Dict[str, Any]] = None) -> None:
        if meta:
            self._root._items.append((kind, payload, meta))
        else:
            self._root._items.append((kind, payload))

    def space(self, px: float = 24.0) -> "_FlowRegion":
        """Advance the vertical flow cursor by ``px`` pixels."""
        self.cursor_y += float(px)
        return self

    def title(
        self,
        text: str,
        size: float = 48.0,
        color: Color = INK,
        underline: bool = True,
        double_underline: bool = False,
        highlight: Optional[Union[bool, Color]] = None,
        align: str = "left",
        gap: float = 26.0,
        width: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> LayoutBox:
        """Place a section title with automatic width downscaling and optional underline/highlight."""
        sd = self._next_seed(seed)
        raw_w = measure_mathjax_width(text, size=size)
        eff_size = size
        if raw_w > self.max_w and raw_w > 1e-6:
            eff_size = size * (self.max_w / raw_w)
        bb = measure_mathjax_bbox(text, size=eff_size)
        x = self._aligned_x(bb.width, align)
        y_place = self.cursor_y - bb.top
        sw = width if width is not None else max(2.0, eff_size * 0.068)

        if highlight:
            hl_col = HL_YELLOW if highlight is True else highlight
            pad_x = max(10.0, eff_size * 0.22)
            pad_y = max(8.0, eff_size * 0.22)
            self._emit_item("hl", (x - pad_x, bb.y_mid(y_place), bb.width + 2.0 * pad_x, bb.height + pad_y, hl_col, sd))

        strokes, w_real, anchors = build_mathjax_strokes(
            text, x=x, y=y_place, size=eff_size, color=color, width=sw, seed=sd
        )
        self._emit_item("strokes", strokes, {"font_size": eff_size, "role": "text"})

        y_bot = y_place + bb.bottom
        if underline or double_underline:
            ul_y = y_bot + max(6.0, eff_size * 0.14)
            ul_strokes = hand_underline_strokes(
                x, x + w_real, ul_y, color=color, width=max(1.8, sw * 0.72), double=double_underline, seed=sd + 13
            )
            self._emit_item("strokes", ul_strokes, {"role": "graphic", "base_px_per_sec": 680.0})
            y_bot = ul_y + (8.0 if double_underline else 3.0)

        self.cursor_y = y_bot + gap
        return LayoutBox(x, y_place + bb.top, x + w_real, y_bot, anchors=anchors)

    def math(
        self,
        expr: str,
        size: float = 36.0,
        color: Color = INK,
        highlight: Optional[Union[bool, Color]] = None,
        boxed: bool = False,
        align: str = "left",
        gap: float = 24.0,
        width: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> LayoutBox:
        """Place a handwritten LaTeX/MathJax expression with auto-scaling and auto-centered highlight."""
        sd = self._next_seed(seed)
        full_expr = rf"\boxed{{{expr}}}" if boxed else expr
        raw_w = measure_mathjax_width(full_expr, size=size)
        eff_size = size
        if raw_w > self.max_w and raw_w > 1e-6:
            eff_size = size * (self.max_w / raw_w)

        bb = measure_mathjax_bbox(full_expr, size=eff_size)
        x = self._aligned_x(bb.width, align)
        y_place = self.cursor_y - bb.top
        sw = width if width is not None else max(1.6, eff_size * 0.072)

        if highlight:
            hl_col = HL_YELLOW if highlight is True else highlight
            pad_x = max(8.0, eff_size * 0.24)
            pad_y = max(10.0, eff_size * 0.28)
            self._emit_item(
                "hl",
                (x - pad_x, bb.y_mid(y_place), bb.width + 2.0 * pad_x, bb.height + pad_y, hl_col, sd),
            )

        strokes, w_real, anchors = build_mathjax_strokes(
            full_expr, x=x, y=y_place, size=eff_size, color=color, width=sw, seed=sd
        )
        self._emit_item("strokes", strokes, {"font_size": eff_size, "role": "math"})

        box = LayoutBox(x, y_place + bb.top, x + w_real, y_place + bb.bottom, anchors=anchors)
        self.cursor_y = box.bottom + gap
        return box

    def text(
        self,
        text: str,
        size: float = 26.0,
        color: Color = INK,
        highlight: Optional[Union[bool, Color]] = None,
        align: str = "left",
        gap: float = 18.0,
        line_height: float = 1.42,
        width: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> LayoutBox:
        """Place word-wrapped editorial handwriting text that never overflows the margin."""
        sd = self._next_seed(seed)
        lines = _wrap_text_lines(text, size=size, max_w=self.max_w)
        sw = width if width is not None else max(1.5, size * 0.078)
        y0 = self.cursor_y
        min_x = self.x_start + self.max_w
        max_x = self.x_start
        cur_y = y0

        emitted_line = False
        for idx, line in enumerate(lines):
            if not line:
                if emitted_line:
                    self._emit_item("pause", {"kind": "line", "count": 1})
                cur_y += size * line_height * 0.6
                continue
            if emitted_line:
                self._emit_item("pause", {"kind": "line", "count": 1})
            lw = measure_line_width(line, size=size)
            eff_size = size
            if lw > self.max_w and lw > 1e-6:
                eff_size = size * (self.max_w / lw)
                lw = measure_line_width(line, size=eff_size)
            lx = self._aligned_x(lw, align)
            if highlight:
                hl_col = HL_YELLOW if highlight is True else highlight
                pad_x = max(6.0, eff_size * 0.18)
                self._emit_item(
                    "hl",
                    (lx - pad_x, cur_y + eff_size * 0.52, lw + 2.0 * pad_x, eff_size * 1.08, hl_col, sd + idx),
                )
            chunks = build_handwriting_word_chunks(
                line, x=lx, y=cur_y, size=eff_size, color=color, width=sw, seed=sd + idx * 17
            )
            for chunk_kind, chunk_payload, chunk_meta in chunks:
                self._emit_item(chunk_kind, chunk_payload, chunk_meta)
            emitted_line = True
            min_x = min(min_x, lx)
            max_x = max(max_x, lx + lw)
            cur_y += eff_size * line_height

        y1 = max(y0 + size, cur_y - size * (line_height - 1.0))
        if max_x <= min_x:
            min_x, max_x = self.x_start, self.x_start + self.max_w
        self.cursor_y = y1 + gap
        return LayoutBox(min_x, y0, max_x, y1)

    def box(
        self,
        inner_box: LayoutBox,
        pad_x: float = 16.0,
        pad_y: float = 12.0,
        color: Color = INK,
        width: float = 2.2,
        seed: Optional[int] = None,
    ) -> LayoutBox:
        """Draw a hand-wobbled frame around an existing ``LayoutBox``."""
        sd = self._next_seed(seed)
        bx = inner_box.x0 - pad_x
        by = inner_box.y0 - pad_y
        bw = inner_box.width + 2.0 * pad_x
        bh = inner_box.height + 2.0 * pad_y
        self._emit_item(
            "strokes",
            hand_box_strokes(bx, by, bw, bh, color=color, width=width, seed=sd),
            {"role": "graphic", "base_px_per_sec": 620.0},
        )
        self.cursor_y = max(self.cursor_y, by + bh + 12.0)
        return LayoutBox(bx, by, bx + bw, by + bh)

    def arrow(
        self,
        start: Union[Point, LayoutBox, Anchor],
        end: Union[Point, LayoutBox, Anchor],
        bend: float = 0.28,
        curvature: Optional[float] = None,
        color: Color = CRIMSON,
        width: float = 2.4,
        label: Optional[str] = None,
        label_size: float = 22.0,
        seed: Optional[int] = None,
    ) -> LayoutBox:
        """Draw a curved hand-drawn connector arrow between points, ``LayoutBox``es, or ``Anchor``s."""
        sd = self._next_seed(seed)
        eff_bend = curvature if curvature is not None else bend
        p0, p1 = _resolve_arrow_endpoints(start, end)
        st = curved_arrow_strokes(p0, p1, bend=eff_bend, color=color, width=width, seed=sd)
        self._emit_item("strokes", st, {"role": "graphic", "base_px_per_sec": 680.0})

        if label:
            mx = 0.5 * (p0[0] + p1[0])
            my = 0.5 * (p0[1] + p1[1])
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            dist = math.hypot(dx, dy) + 1e-6
            nx, ny = -dy / dist, dx / dist
            lx_mid = mx + nx * dist * eff_bend * 0.65
            ly_mid = my + ny * dist * eff_bend * 0.65
            bb = measure_mathjax_bbox(label, size=label_size)
            lst, _, _ = build_mathjax_strokes(
                label,
                x=lx_mid - bb.width * 0.5,
                y=ly_mid - bb.height * 0.5,
                size=label_size,
                color=color,
                width=max(1.5, width * 0.8),
                seed=sd + 7,
            )
            self._emit_item("strokes", lst, {"font_size": label_size, "role": "text"})

        return LayoutBox(min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))

    def add_items(
        self,
        items: Sequence[Tuple[Any, ...]],
        height: float = 0.0,
        gap: float = 0.0,
    ) -> LayoutBox:
        """Append low-level ``(kind, payload)`` items directly into the layout timeline."""
        y0 = self.cursor_y
        for entry in items:
            self._emit_item(entry[0], entry[1])
        y1 = y0 + height
        self.cursor_y = y1 + gap
        return LayoutBox(self.x_start, y0, self.x_start + self.max_w, y1)

    def paper3d(
        self,
        builder_or_items: Union[Callable[[float, float, float, float], Sequence[Tuple[Any, ...]]], Sequence[Tuple[Any, ...]]],
        height: float = 340.0,
        gap: float = 24.0,
        align: str = "center",
    ) -> LayoutBox:
        """Reserve a vertical slot for a 2.5D ``paper3d`` illustration and emit its items.

        If ``builder_or_items`` is callable, it is called as ``fn(cx, cy, max_w, height)``
        and should return a sequence of ``(kind, payload)`` items.
        """
        y0 = self.cursor_y
        cy = y0 + height * 0.5
        if align == "left":
            cx = self.x_start + min(self.max_w, height * 1.2) * 0.5
        elif align == "right":
            cx = self.x_start + self.max_w - min(self.max_w, height * 1.2) * 0.5
        else:
            cx = self.x_start + self.max_w * 0.5

        items = builder_or_items(cx, cy, self.max_w, height) if callable(builder_or_items) else builder_or_items
        for entry in items:
            self._emit_item(entry[0], entry[1])
        self.cursor_y = y0 + height + gap
        return LayoutBox(self.x_start, y0, self.x_start + self.max_w, y0 + height)

    @contextmanager
    def columns(
        self,
        n: int = 2,
        gap: float = 48.0,
        ratios: Optional[Sequence[float]] = None,
    ) -> Iterator[Tuple["_FlowRegion", ...]]:
        """Split the current horizontal region into ``n`` auto-flowing column slots."""
        if n < 1:
            raise ValueError(f"columns(n) requires n >= 1, got {n}")
        weights = list(ratios) if ratios is not None else [1.0] * n
        if len(weights) != n:
            raise ValueError(f"ratios length ({len(weights)}) must match n ({n})")
        total_wt = sum(weights)
        usable_w = max(40.0, self.max_w - gap * (n - 1))
        cols: List[_FlowRegion] = []
        cx = self.x_start
        for w in weights:
            cw = usable_w * (w / total_wt)
            cols.append(_FlowRegion(self._root, x_start=cx, max_w=cw, cursor_y=self.cursor_y))
            cx += cw + gap
        yield tuple(cols)
        self.cursor_y = max(c.cursor_y for c in cols)

    def _aligned_x(self, content_w: float, align: str) -> float:
        if align == "center":
            return self.x_start + max(0.0, 0.5 * (self.max_w - content_w))
        if align == "right":
            return self.x_start + max(0.0, self.max_w - content_w)
        return self.x_start


class NotebookCanvas(_FlowRegion):
    """High-level coordinate-free auto-layout notebook canvas with automatic multi-page panning.

    Eliminates manual pixel coordinate guessing, automatically downscales overflowing
    expressions to fit inside safe notebook margins, centers highlighters via
    ``BBox.y_mid(y)``, supports multi-column layouts, and auto-generates smooth
    vertical camera pans across ``page_break()`` boundaries.
    """

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        ruled: bool = True,
        seed: int = 42,
        backend: str = "auto",
        margin_left: Optional[float] = None,
        margin_right: Optional[float] = None,
        margin_top: Optional[float] = None,
        cadence: Union[str, CadenceProfile] = "natural",
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.ruled = bool(ruled)
        self.seed = int(seed)
        self.backend = backend
        self.cadence = resolve_cadence(cadence)

        scale = self.height / 1080.0
        self._rule_margin_x = max(24, int(round(92 * scale)))
        self._rule_spacing = max(18, int(round(52 * scale)))
        self._rule_top_margin = max(24, int(round(138 * scale)))
        m_gap = max(3, int(round(6 * scale)))

        if margin_left is not None:
            left_x = float(margin_left)
        elif ruled:
            left_x = float(self._rule_margin_x + m_gap + max(24, int(round(36 * scale))))
        else:
            left_x = float(max(32, int(round(72 * scale))))

        right_pad = float(margin_right) if margin_right is not None else float(max(32, int(round(68 * scale))))
        self.top_pad = float(margin_top) if margin_top is not None else float(max(28, int(round(58 * scale))))
        self._items: List[RawItem] = []
        self._seed_counter = seed * 100 + 1
        # Track page breaks: list of (page_top_y, first_item_index_on_page, pan_duration_s)
        self._pages: List[Tuple[float, int, float]] = [(0.0, 0, 0.0)]

        super().__init__(
            root=self,
            x_start=left_x,
            max_w=max(80.0, self.width - left_x - right_pad),
            cursor_y=self.top_pad,
        )

    def _alloc_seed(self, seed: Optional[int]) -> int:
        if seed is not None:
            return int(seed)
        self._seed_counter += 17
        return self._seed_counter

    @property
    def page_count(self) -> int:
        return len(self._pages)

    @property
    def total_height(self) -> int:
        last_page_y = self._pages[-1][0]
        needed = max(last_page_y + self.height, self.cursor_y + self.top_pad)
        return max(self.height, int(math.ceil(needed)))

    def page_break(self, pan_duration_s: float = 0.75) -> float:
        """Start a new vertical notebook page and register an automatic smoothstep camera pan."""
        next_page_y = max(len(self._pages) * float(self.height), self.cursor_y + self.top_pad)
        self._pages.append((next_page_y, len(self._items), max(0.1, float(pan_duration_s))))
        self.cursor_y = next_page_y + self.top_pad
        return next_page_y

    def _create_paper(self, total_h: int) -> np.ndarray:
        use_native = (self.backend == "native") or (self.backend == "auto" and native_available())
        if use_native:
            return create_notebook_paper_native(
                self.width,
                total_h,
                ruled=self.ruled,
                seed=self.seed,
                margin_x=self._rule_margin_x,
                rule_spacing=self._rule_spacing,
                top_margin=self._rule_top_margin,
            )
        _, buf = create_notebook_paper_surface(
            self.width,
            total_h,
            ruled=self.ruled,
            seed=self.seed,
            margin_x=self._rule_margin_x,
            rule_spacing=self._rule_spacing,
            top_margin=self._rule_top_margin,
        )
        return buf

    def build_scene(
        self,
        glyph_px_per_sec: Optional[float] = None,
        hl_px_per_sec: Optional[float] = None,
        poly_sec: Optional[float] = None,
        art_sec: Optional[float] = None,
        gap_sec: Optional[float] = None,
        cadence: Optional[Union[str, CadenceProfile]] = None,
    ) -> Tuple[IncrementalWhiteboardScene, float, Optional[Callable[[float], float]]]:
        """Compile the layout into an ``IncrementalWhiteboardScene`` with cadence-based timing and auto-pan."""
        total_h = self.total_height
        paper = self._create_paper(total_h)
        viewport_h = self.height if total_h > self.height else None

        eff_cadence: Optional[Union[str, CadenceProfile]]
        if cadence is not None:
            eff_cadence = resolve_cadence(cadence)
        elif glyph_px_per_sec is not None:
            eff_cadence = None
        else:
            eff_cadence = self.cadence

        # Insert clean pause gaps across page breaks so camera pan completes before drawing starts on the next page
        if len(self._pages) <= 1 or not self._items:
            sched, dur_s = schedule_by_speed(
                self._items,
                glyph_px_per_sec=glyph_px_per_sec,
                hl_px_per_sec=hl_px_per_sec,
                poly_sec=poly_sec,
                art_sec=art_sec,
                gap_sec=gap_sec,
                cadence=eff_cadence,
            )
            scene = IncrementalWhiteboardScene(
                paper, sched, W=self.width, H=total_h, viewport_h=viewport_h, backend=self.backend
            )
            return scene, max(0.5, dur_s), None

        # Multi-page scheduling: reserve explicit pan windows between pages
        resolved = _resolve_item_durations(
            self._items,
            glyph_px_per_sec=glyph_px_per_sec,
            hl_px_per_sec=hl_px_per_sec,
            poly_sec=poly_sec,
            art_sec=art_sec,
            gap_sec=gap_sec,
            cadence=eff_cadence,
        )
        break_map = {idx: (py, pdur) for py, idx, pdur in self._pages[1:]}

        cur_t = 0.08
        abs_items: List[Tuple[str, Any, float, float]] = []
        pan_segments: List[Tuple[float, float, float, float]] = []  # (t_pan_start, t_pan_end, y_from, y_to)
        cur_page_y = 0.0

        for idx, (kind, payload, dur, gb) in enumerate(resolved):
            if idx in break_map:
                next_y, pan_dur = break_map[idx]
                t_pan_0 = cur_t + 0.12
                t_pan_1 = t_pan_0 + pan_dur
                pan_segments.append((t_pan_0, t_pan_1, cur_page_y, next_y))
                cur_page_y = next_y
                cur_t = t_pan_1 + 0.08
                gb = 0.0
            if dur <= 0.0:
                continue
            cur_t += gb
            abs_items.append((kind, payload, cur_t, cur_t + dur))
            cur_t += dur

        # Handle trailing page_break with no items after it
        if len(self._items) in break_map:
            next_y, pan_dur = break_map[len(self._items)]
            t_pan_0 = cur_t + 0.10
            t_pan_1 = t_pan_0 + pan_dur
            pan_segments.append((t_pan_0, t_pan_1, cur_page_y, next_y))
            cur_t = t_pan_1 + 0.10

        total_dur = max(0.5, cur_t + 0.15)
        sched = [
            (kind, payload, t0 / total_dur, t1 / total_dur)
            for kind, payload, t0, t1 in abs_items
        ]
        norm_pans = [
            (t0 / total_dur, t1 / total_dur, y0, y1)
            for t0, t1, y0, y1 in pan_segments
        ]
        max_scroll = float(max(0, total_h - self.height))

        def offset_y_fn(norm_t: float) -> float:
            y = 0.0
            for t0, t1, y0, y1 in norm_pans:
                if norm_t < t0:
                    return max(0.0, min(max_scroll, y))
                if norm_t <= t1:
                    u = (norm_t - t0) / max(1e-6, t1 - t0)
                    return max(0.0, min(max_scroll, y0 + (y1 - y0) * _smoothstep(u)))
                y = y1
            return max(0.0, min(max_scroll, y))

        scene = IncrementalWhiteboardScene(
            paper, sched, W=self.width, H=total_h, viewport_h=viewport_h, backend=self.backend
        )
        return scene, total_dur, offset_y_fn

    def render_png(
        self,
        out_path: Union[str, Path],
        norm_t: float = 1.0,
        page: int = 0,
    ) -> Path:
        """Render a single page or timestamp directly to PNG."""
        scene, _, _ = self.build_scene()
        oy = self._pages[min(max(0, page), len(self._pages) - 1)][0]
        return scene.render_png(out_path, norm_t=norm_t, offset_y=oy)

    def render_gif(
        self,
        out_path: Union[str, Path],
        fps: int = 20,
        duration_s: Optional[float] = None,
        hold_end_s: float = 1.2,
        colors: int = 128,
        glyph_px_per_sec: Optional[float] = None,
        speed: float = 1.0,
        cadence: Optional[Union[str, CadenceProfile]] = None,
    ) -> Path:
        """Render the full auto-laid-out (and auto-panned) notebook to GIF."""
        scene, rec_dur, offset_y_fn = self.build_scene(glyph_px_per_sec=glyph_px_per_sec, cadence=cadence)
        return scene.render_gif(
            out_path,
            fps=fps,
            duration_s=rec_dur if duration_s is None else duration_s,
            hold_end_s=hold_end_s,
            colors=colors,
            offset_y_fn=offset_y_fn,
            speed=speed,
        )

    def render_mp4(
        self,
        out_path: Union[str, Path],
        fps: int = 30,
        duration_s: Optional[float] = None,
        hold_end_s: float = 1.0,
        crf: int = 18,
        audio_path: Optional[Union[str, Path]] = None,
        glyph_px_per_sec: Optional[float] = None,
        speed: float = 1.0,
        cadence: Optional[Union[str, CadenceProfile]] = None,
    ) -> Path:
        """Render the full auto-laid-out (and auto-panned) notebook to H.264 MP4."""
        scene, rec_dur, offset_y_fn = self.build_scene(glyph_px_per_sec=glyph_px_per_sec, cadence=cadence)
        return scene.render_mp4(
            out_path,
            fps=fps,
            duration_s=rec_dur if duration_s is None else duration_s,
            hold_end_s=hold_end_s,
            crf=crf,
            audio_path=audio_path,
            offset_y_fn=offset_y_fn,
            speed=speed,
        )
