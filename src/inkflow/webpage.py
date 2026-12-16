"""WebpageCanvas (STEM learning) & RoastCanvas (comedy roast) dual-aspect engine (InkFlow v0.7.0, Specs 01–07)."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from ._ffmpeg import build_ffmpeg_command, validate_local_input_path, validate_local_output_path
from .doodles import (
    build_circle_loop_strokes,
    build_curly_brace_strokes,
    build_doodle_strokes,
    build_rage_scribble_strokes,
    build_stamp_strokes,
    build_sticky_note_items,
    build_verdict_strokes,
)
from .geometry import curved_arrow_strokes, hand_box_strokes, hand_line_stroke, hand_underline_strokes
from .glyphs import build_handwriting_strokes, build_handwriting_word_chunks, measure_line_width
from .ingest import (
    MAX_IMAGE_PIXELS,
    MAX_PDF_PAGES,
    MAX_PDF_RENDER_SCALE,
    MAX_PDF_TOTAL_HEIGHT,
    MAX_STAGE_HEIGHT,
    Rect,
    TextSpanIndex,
    build_torn_paper_pad_9x16,
    compose_split_stage_16x9,
    draw_browser_chrome,
    ingest_html,
    ingest_image,
    ingest_pdf,
    ingest_url,
)
from .layout import _smoothstep, _wrap_text_lines
from .mathjax import build_mathjax_strokes, measure_mathjax_bbox, measure_mathjax_width
from .palette import CRIMSON, HL_BLUE, HL_GREEN, HL_PINK, HL_YELLOW, INK, ROYAL, SEPIA, TEAL
from .roast_audio import RoastAudioTrack, SFX
from .scene import CadenceProfile, IncrementalWhiteboardScene, _resolve_pause_seconds, _strokes_total_px, resolve_cadence

Color = Tuple[float, float, float]
RawItem = Tuple[str, Any]


@dataclass
class _BeatRecord:
    """Internal beat descriptor tying drawn items to camera target, zoom, shake, pause, and SFX."""

    target_cx: float
    target_cy: float
    doc_items: List[Tuple[str, Any, float]] = field(default_factory=list)  # (kind, payload, draw_dur_s)
    pad_items: List[Tuple[str, Any, float]] = field(default_factory=list)  # used in 9:16 bottom roast pad
    zoom: float = 1.0
    pause_s: float = 0.0
    shake: bool = False
    sfx_cues: List[Tuple[float, str, float]] = field(default_factory=list)  # (rel_offset_frac, sfx_kind, gain)
    clear_pad: bool = False


def _ease_out_quint(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 1.0 - (1.0 - u) ** 5


def _apply_zoom_and_shake(
    frame: np.ndarray,
    zoom: float,
    focus_x: float,
    focus_y: float,
    shake_dx: float,
    shake_dy: float,
) -> np.ndarray:
    """Apply zero-allocation affine micro-zoom around (focus_x, focus_y) + damped camera shake."""
    if abs(zoom - 1.0) < 1e-4 and abs(shake_dx) < 0.25 and abs(shake_dy) < 0.25:
        return frame
    H, W = frame.shape[:2]
    # Keep focus point anchored near its screen position while zooming in
    tx = (1.0 - zoom) * focus_x + shake_dx
    ty = (1.0 - zoom) * focus_y + shake_dy
    # Clamp so we don't expose black borders when zooming in
    if zoom > 1.0:
        min_tx = W * (1.0 - zoom)
        min_ty = H * (1.0 - zoom)
        tx = max(min_tx, min(0.0, tx)) + shake_dx
        ty = max(min_ty, min(0.0, ty)) + shake_dy
    M = np.array([[zoom, 0.0, tx], [0.0, zoom, ty]], dtype=np.float32)
    return cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class WebpageCanvas:
    """Unified webpage, HTML, PDF & screenshot annotation canvas (Specs 01–03 & 07).

    Supports both:
      - ``aspect="16:9"`` (1920x1080): Left 1260px browser/document stage + Right 660px rag-paper margin.
      - ``aspect="9:16"`` (1080x1920): Top 62% scrolling browser stage + Torn rag-paper edge + Bottom 38% Roast/Note Pad.
    """

    def __init__(
        self,
        doc_bgra: np.ndarray,
        span_index: TextSpanIndex,
        url_label: str = "https://example.com",
        aspect: str = "16:9",
        ruled_margin: bool = True,
        sfx: Union[str, bool] = False,
        seed: int = 42,
        backend: str = "auto",
        max_stage_height: int = MAX_STAGE_HEIGHT,
        cadence: Union[str, CadenceProfile] = "natural",
    ) -> None:
        if aspect not in ("16:9", "9:16"):
            raise ValueError(f"aspect must be '16:9' or '9:16', got {aspect!r}")
        if max_stage_height <= 0:
            raise ValueError(f"max_stage_height must be positive, got {max_stage_height}")
        self.aspect = aspect
        self.url_label = url_label
        self.ruled_margin = ruled_margin
        self.sfx_enabled = bool(sfx) and (sfx != "off")
        self.seed = int(seed)
        self.backend = backend
        self.max_stage_height = int(max_stage_height)
        self.cadence = resolve_cadence(cadence)
        self._seed_ctr = seed * 100 + 7

        if aspect == "16:9":
            self.width = 1920
            self.height = 1080
            self.stage_w = 1260
            self.view_doc_h = 1080
            self.pad_h = 0
            self.stage_buf, self.chrome_h = compose_split_stage_16x9(
                doc_bgra,
                url_label=url_label,
                width=self.width,
                stage_w=self.stage_w,
                chrome_h=56,
                ruled_margin=ruled_margin,
                seed=seed,
                max_stage_height=self.max_stage_height,
            )
            self.spans = span_index.offset(0.0, float(self.chrome_h))
            self.margin_x0 = float(self.stage_w + 38)
            self.margin_w = float(self.width - self.stage_w - 72)
            self._pad_bg = None
            self._pad_mask = None
            self._pad_solid_row = 0
            self._pad_jagged_mask: Optional[np.ndarray] = None
            self._pad_mask_ref: Optional[np.ndarray] = None
        else:
            # 9:16 Reels / Shorts / TikTok vertical mode (1080x1920)
            self.width = 1080
            self.height = 1920
            self.stage_w = 1080
            self.view_doc_h = 1210
            self.pad_h = 730
            dh, dw = doc_bgra.shape[:2]
            if dw <= 0 or dh <= 0:
                raise ValueError(f"Document image must have positive dimensions, got {dw}x{dh}")
            if dw != self.stage_w:
                new_h = max(1, int(round(dh * (self.stage_w / float(dw)))))
                if new_h > self.max_stage_height:
                    raise ValueError(
                        f"Scaled document height ({new_h}px) exceeds max_stage_height ({self.max_stage_height}px)"
                    )
                doc_bgra = cv2.resize(doc_bgra, (self.stage_w, new_h), interpolation=cv2.INTER_AREA)
                scale_y = new_h / float(dh)
                scale_x = self.stage_w / float(dw)
                span_index = TextSpanIndex([
                    type(s)(s.text, s.x0 * scale_x, s.y0 * scale_y, s.x1 * scale_x, s.y1 * scale_y)
                    for s in span_index.spans
                ])
                dh = new_h
            if dh > self.max_stage_height:
                raise ValueError(
                    f"Document height ({dh}px) exceeds max_stage_height ({self.max_stage_height}px)"
                )
            self.chrome_h = 56
            total_h = max(self.view_doc_h, dh + self.chrome_h)
            buf = np.full((total_h, self.stage_w, 4), 255, dtype=np.uint8)
            buf[: self.chrome_h, :, :] = draw_browser_chrome(self.stage_w, url_label=url_label, chrome_h=self.chrome_h)
            buf[self.chrome_h : self.chrome_h + dh, :, :] = doc_bgra
            self.stage_buf = buf
            self.spans = span_index.offset(0.0, float(self.chrome_h))
            self.margin_x0 = 56.0
            self.margin_w = float(self.width - 112)
            self._pad_bg, self._pad_mask = build_torn_paper_pad_9x16(
                width=self.width, pad_h=self.pad_h, ruled=ruled_margin, seed=seed
            )
            self._pad_solid_row = 0
            self._pad_jagged_mask = None
            self._pad_mask_ref = None
            self._precompute_pad_mask()

        self.total_h = int(self.stage_buf.shape[0])
        self._margin_cursor_y = 92.0  # Collision-free MarginNoteRouter tracker for 16:9
        self._pad_cursor_y = 66.0  # Vertical cursor inside 9:16 bottom Roast Pad
        self._last_target: Rect = (120.0, 180.0, 520.0, 220.0)
        self._beats: List[_BeatRecord] = []

    # ------------------------------------------------------------------
    # Unified Multi-Source Constructors (Spec 01)
    # ------------------------------------------------------------------
    @classmethod
    def from_url(
        cls,
        url: str,
        aspect: str = "16:9",
        max_height: int = 4200,
        **kwargs: Any,
    ) -> "WebpageCanvas":
        sw = 1260 if aspect == "16:9" else 1080
        bgra, spans = ingest_url(url, stage_w=sw, max_height=max_height)
        return cls(bgra, spans, url_label=url, aspect=aspect, **kwargs)

    @classmethod
    def from_html(
        cls,
        html: str,
        url_label: str = "https://preview.local",
        aspect: str = "16:9",
        max_height: int = 4200,
        use_browser: bool = True,
        **kwargs: Any,
    ) -> "WebpageCanvas":
        sw = 1260 if aspect == "16:9" else 1080
        bgra, spans = ingest_html(html, stage_w=sw, max_height=max_height, use_browser=use_browser)
        return cls(bgra, spans, url_label=url_label, aspect=aspect, **kwargs)

    @classmethod
    def from_pdf(
        cls,
        pdf_path: Union[str, Path],
        pages: Optional[Sequence[int]] = None,
        aspect: str = "16:9",
        max_pages: int = MAX_PDF_PAGES,
        max_total_height: int = MAX_PDF_TOTAL_HEIGHT,
        max_render_scale: float = MAX_PDF_RENDER_SCALE,
        **kwargs: Any,
    ) -> "WebpageCanvas":
        sw = 1260 if aspect == "16:9" else 1080
        bgra, spans = ingest_pdf(
            pdf_path,
            stage_w=sw,
            pages=pages,
            max_pages=max_pages,
            max_total_height=max_total_height,
            max_render_scale=max_render_scale,
        )
        kwargs.setdefault("max_stage_height", max(MAX_STAGE_HEIGHT, max_total_height))
        return cls(bgra, spans, url_label=Path(pdf_path).name, aspect=aspect, **kwargs)

    @classmethod
    def from_image(
        cls,
        img_path: Union[str, Path],
        ocr: bool = True,
        aspect: str = "16:9",
        max_height: int = MAX_STAGE_HEIGHT,
        max_pixels: int = MAX_IMAGE_PIXELS,
        **kwargs: Any,
    ) -> "WebpageCanvas":
        sw = 1260 if aspect == "16:9" else 1080
        bgra, spans = ingest_image(
            img_path,
            stage_w=sw,
            ocr=ocr,
            max_height=max_height,
            max_pixels=max_pixels,
        )
        kwargs.setdefault("max_stage_height", max(MAX_STAGE_HEIGHT, max_height))
        return cls(bgra, spans, url_label=Path(img_path).name, aspect=aspect, **kwargs)

    def _next_seed(self) -> int:
        self._seed_ctr += 19
        return self._seed_ctr

    def _resolve_target(self, phrase_or_rect: Optional[Union[str, Rect]], occurrence: int = 1) -> List[Rect]:
        if phrase_or_rect is None:
            return [self._last_target]
        if isinstance(phrase_or_rect, str):
            rects = self.spans.find_phrase(phrase_or_rect, occurrence=occurrence)
            self._last_target = (
                min(r[0] for r in rects),
                min(r[1] for r in rects),
                max(r[2] for r in rects),
                max(r[3] for r in rects),
            )
            return rects
        if isinstance(phrase_or_rect, (bytes, bytearray, dict)):
            raise ValueError(
                f"Target rectangle must be a 4-element numeric sequence (x0, y0, x1, y1), got {type(phrase_or_rect).__name__}"
            )
        try:
            raw_vals = list(itertools.islice(iter(phrase_or_rect), 5))
        except TypeError as exc:
            raise ValueError(
                f"Target rectangle must be a 4-element numeric sequence (x0, y0, x1, y1), got {type(phrase_or_rect).__name__}"
            ) from exc
        if len(raw_vals) != 4:
            raise ValueError(
                f"Target rectangle must contain exactly 4 numeric values (x0, y0, x1, y1), got {len(raw_vals)}"
            )
        coords: List[float] = []
        for v in raw_vals:
            if isinstance(v, bool):
                raise ValueError(f"Target rectangle coordinates must be finite numbers, got bool {v!r}")
            try:
                fv = float(v)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Target rectangle coordinates must be finite numbers, got {v!r}") from exc
            if not math.isfinite(fv):
                raise ValueError(f"Target rectangle coordinates must be finite numbers, got {fv!r}")
            coords.append(fv)

        x0, y0, x1, y1 = coords
        max_x = float(self.width)
        max_y = float(self.max_stage_height)
        if x0 < 0.0 or x1 < 0.0 or x0 > max_x or x1 > max_x:
            raise ValueError(
                f"Target rectangle x-coordinates ({x0}, {x1}) out of allowed bounds [0, {max_x}]"
            )
        if y0 < 0.0 or y1 < 0.0 or y0 > max_y or y1 > max_y:
            raise ValueError(
                f"Target rectangle y-coordinates ({y0}, {y1}) out of allowed bounds [0, {max_y}]"
            )
        if x1 < x0 or y1 < y0:
            raise ValueError(
                f"Target rectangle must satisfy x0 <= x1 and y0 <= y1, got ({x0}, {y0}, {x1}, {y1})"
            )

        self._last_target = (x0, y0, x1, y1)
        return [self._last_target]

    def _union_rect(self, rects: Sequence[Rect]) -> Rect:
        return (
            min(r[0] for r in rects),
            min(r[1] for r in rects),
            max(r[2] for r in rects),
            max(r[3] for r in rects),
        )

    def _ensure_stage_height(self, required_h: int) -> None:
        """Dynamically extend 16:9 stage downward when margin notes exceed document height."""
        if required_h <= self.total_h:
            return
        if required_h > self.max_stage_height:
            raise ValueError(
                f"Required stage height ({required_h}px) exceeds max_stage_height ({self.max_stage_height}px)"
            )
        if self.aspect != "16:9":
            return
        extra = required_h - self.total_h
        # Tile bottom 160px strip (keeps ruled margin spacing & seam shadow seamless)
        strip_h = min(160, max(40, self.total_h - self.chrome_h))
        strip = self.stage_buf[self.total_h - strip_h : self.total_h, :, :].copy()
        # Ensure left document side stays clean white below the webpage end
        strip[:, : self.stage_w, :] = 255
        reps = (extra + strip_h - 1) // strip_h
        ext = np.tile(strip, (reps, 1, 1))[:extra]
        self.stage_buf = np.vstack([self.stage_buf, ext])
        self.total_h = int(self.stage_buf.shape[0])

    def _route_margin_y(self, target_cy: float, block_h: float, min_gap: float = 28.0) -> float:
        """Collision-free MarginNoteRouter: places note near target_cy without overlapping prior notes."""
        if self.aspect == "16:9":
            y = max(72.0, target_cy - 0.5 * block_h, self._margin_cursor_y)
            self._ensure_stage_height(int(math.ceil(y + block_h + 90.0)))
            self._margin_cursor_y = y + block_h + min_gap
            return y
        # In 9:16 mode, each beat gets a clean pad region
        y = max(58.0, self._pad_cursor_y)
        self._pad_cursor_y = y + block_h + 20.0
        return y

    def _add_margin_note_to_beat(
        self,
        beat: _BeatRecord,
        union: Rect,
        note: str,
        note_color: Color = INK,
        arrow_color: Color = CRIMSON,
        text_size: Optional[float] = None,
        speed_px: Optional[float] = None,
    ) -> None:
        sd = self._next_seed()
        ts = float(text_size) if text_size is not None else (28.0 if self.aspect == "16:9" else 34.0)
        lines = _wrap_text_lines(note, size=ts, max_w=self.margin_w - 20.0)
        line_h = ts * 1.42
        block_h = max(ts, len(lines) * line_h)
        eff_text_speed = float(speed_px) if speed_px is not None else self.cadence.text_px_per_sec(ts)
        line_pause_s = self.cadence.pause_duration("line")

        def _append_line_chunks(
            target_list: List[Tuple[str, Any, float]],
            ln: str,
            lx: float,
            ly: float,
            sw: float,
            line_seed: int,
        ) -> None:
            chunks = build_handwriting_word_chunks(
                ln, x=lx, y=ly, size=ts, color=note_color, width=sw, seed=line_seed
            )
            for chunk_kind, chunk_payload, _ in chunks:
                if chunk_kind == "pause":
                    p_dur = _resolve_pause_seconds(chunk_payload, self.cadence)
                    if p_dur > 0.0:
                        target_list.append(("pause", chunk_payload, p_dur))
                else:
                    px = _strokes_total_px(chunk_payload)
                    target_list.append(("strokes", chunk_payload, max(0.04, px / eff_text_speed)))

        if self.aspect == "16:9":
            y0 = self._route_margin_y(0.5 * (union[1] + union[3]), block_h)
            x0 = self.margin_x0 + 14.0
            # Curved arrow crossing seam from right edge of phrase to margin note
            arr_start = (min(self.stage_w - 14.0, union[2] + 10.0), 0.5 * (union[1] + union[3]))
            arr_end = (x0 - 16.0, y0 + ts * 0.55)
            arr_st = curved_arrow_strokes(arr_start, arr_end, bend=-0.22, color=arrow_color, width=2.6, seed=sd)
            arr_speed = self.cadence.graphic_px_per_sec(680.0)
            beat.doc_items.append(("strokes", arr_st, max(0.18, _strokes_total_px(arr_st) / arr_speed)))

            emitted_line = False
            sw = max(2.0, ts * 0.082)
            for li, ln in enumerate(lines):
                if not ln:
                    if emitted_line and line_pause_s > 0.0:
                        beat.doc_items.append(("pause", {"kind": "line", "count": 1}, line_pause_s))
                    continue
                if emitted_line and line_pause_s > 0.0:
                    beat.doc_items.append(("pause", {"kind": "line", "count": 1}, line_pause_s))
                _append_line_chunks(beat.doc_items, ln, x0, y0 + li * line_h, sw, sd + li * 11)
                emitted_line = True
        else:
            # 9:16 bottom Roast Pad (cleared per beat for crisp mobile legibility)
            self._pad_cursor_y = 66.0
            beat.clear_pad = True
            y0 = self._route_margin_y(0.0, block_h)
            x0 = self.margin_x0
            emitted_line = False
            sw = max(2.4, ts * 0.088)
            for li, ln in enumerate(lines):
                if not ln:
                    if emitted_line and line_pause_s > 0.0:
                        beat.pad_items.append(("pause", {"kind": "line", "count": 1}, line_pause_s))
                    continue
                if emitted_line and line_pause_s > 0.0:
                    beat.pad_items.append(("pause", {"kind": "line", "count": 1}, line_pause_s))
                lw = measure_line_width(ln, size=ts)
                lx = x0 + max(0.0, 0.5 * (self.margin_w - lw))
                _append_line_chunks(beat.pad_items, ln, lx, y0 + li * line_h, sw, sd + li * 11)
                emitted_line = True

    # ------------------------------------------------------------------
    # Annotation & Roast DSL (Specs 01, 02, 04, 05, 06)
    # ------------------------------------------------------------------
    def highlight(
        self,
        phrase: Union[str, Rect],
        color: Color = HL_YELLOW,
        note: Optional[str] = None,
        note_color: Color = INK,
        arrow_color: Color = CRIMSON,
        occurrence: int = 1,
        zoom: float = 1.0,
        pause_s: float = 0.0,
        sfx: Optional[str] = None,
    ) -> Rect:
        """Highlight a phrase (auto-splitting across wrapped lines) with optional margin note."""
        rects = self._resolve_target(phrase, occurrence=occurrence)
        union = self._union_rect(rects)
        beat = _BeatRecord(
            target_cx=0.5 * (union[0] + union[2]),
            target_cy=0.5 * (union[1] + union[3]),
            zoom=zoom,
            pause_s=pause_s,
        )
        sd = self._next_seed()
        if sfx is not None:
            beat.sfx_cues.append((0.0, sfx, 0.9))
        elif self.sfx_enabled:
            beat.sfx_cues.append((0.0, SFX.VINE_THUD if zoom > 1.1 else SFX.HIGHLIGHT_SWISH, 0.85))

        for idx, (x0, y0, x1, y1) in enumerate(rects):
            w = max(20.0, (x1 - x0) + 12.0)
            h = max(18.0, (y1 - y0) + 8.0)
            ym = 0.5 * (y0 + y1)
            beat.doc_items.append(("hl", (x0 - 6.0, ym, w, h, color, sd + idx), max(0.20, w / 900.0)))

        if note:
            self._add_margin_note_to_beat(beat, union, note, note_color=note_color, arrow_color=arrow_color)

        self._beats.append(beat)
        return union

    def circle(
        self,
        phrase: Union[str, Rect],
        color: Color = CRIMSON,
        note: Optional[str] = None,
        note_color: Color = INK,
        occurrence: int = 1,
        zoom: float = 1.0,
        pause_s: float = 0.0,
        sfx: Optional[str] = None,
    ) -> Rect:
        """Draw a single-stroke organic oval loop around a phrase with optional zoom & margin note."""
        rects = self._resolve_target(phrase, occurrence=occurrence)
        union = self._union_rect(rects)
        beat = _BeatRecord(
            target_cx=0.5 * (union[0] + union[2]),
            target_cy=0.5 * (union[1] + union[3]),
            zoom=zoom,
            pause_s=pause_s,
        )
        if sfx is not None:
            beat.sfx_cues.append((0.0, sfx, 0.95))
        elif self.sfx_enabled and zoom > 1.1:
            beat.sfx_cues.append((0.0, SFX.VINE_THUD, 0.95))

        st = build_circle_loop_strokes(*union, color=color, width=3.2, seed=self._next_seed())
        beat.doc_items.append(("strokes", st, max(0.26, _strokes_total_px(st) / self.cadence.graphic_px_per_sec(620.0))))
        if note:
            self._add_margin_note_to_beat(beat, union, note, note_color=note_color, arrow_color=color)
        self._beats.append(beat)
        return union

    def underline(
        self,
        phrase: Union[str, Rect],
        color: Color = CRIMSON,
        double: bool = False,
        note: Optional[str] = None,
        occurrence: int = 1,
    ) -> Rect:
        """Draw a hand-wobbled single or double underline beneath a phrase."""
        rects = self._resolve_target(phrase, occurrence=occurrence)
        union = self._union_rect(rects)
        beat = _BeatRecord(target_cx=0.5 * (union[0] + union[2]), target_cy=0.5 * (union[1] + union[3]))
        sd = self._next_seed()
        ul_speed = self.cadence.graphic_px_per_sec(720.0)
        for idx, (x0, _, x1, y1) in enumerate(rects):
            st = hand_underline_strokes(x0, x1, y1 + 3.0, color=color, width=2.8, double=double, seed=sd + idx)
            beat.doc_items.append(("strokes", st, max(0.18, _strokes_total_px(st) / ul_speed)))
        if note:
            self._add_margin_note_to_beat(beat, union, note, arrow_color=color)
        self._beats.append(beat)
        return union

    def strike(
        self,
        phrase: Union[str, Rect],
        replacement: Optional[str] = None,
        color: Color = CRIMSON,
        note: Optional[str] = None,
        occurrence: int = 1,
        zoom: float = 1.0,
        pause_s: float = 0.0,
        sfx: Optional[str] = None,
    ) -> Rect:
        """Strike through a phrase and optionally write a sarcastic/corrected replacement above or in margin."""
        rects = self._resolve_target(phrase, occurrence=occurrence)
        union = self._union_rect(rects)
        beat = _BeatRecord(
            target_cx=0.5 * (union[0] + union[2]),
            target_cy=0.5 * (union[1] + union[3]),
            zoom=zoom,
            pause_s=pause_s,
        )
        sd = self._next_seed()
        if sfx is not None:
            beat.sfx_cues.append((0.0, sfx, 0.9))
        strike_speed = self.cadence.graphic_px_per_sec(780.0)
        for idx, (x0, y0, x1, y1) in enumerate(rects):
            ym = 0.5 * (y0 + y1)
            st = hand_line_stroke((x0 - 4.0, ym), (x1 + 4.0, ym), color=color, width=3.2, seed=sd + idx)
            beat.doc_items.append(("strokes", st, max(0.16, _strokes_total_px(st) / strike_speed)))
        if replacement:
            rep_note = f'"{replacement}"' if not note else f'"{replacement}" — {note}'
            self._add_margin_note_to_beat(beat, union, rep_note, note_color=color, arrow_color=color)
        elif note:
            self._add_margin_note_to_beat(beat, union, note, arrow_color=color)
        self._beats.append(beat)
        return union

    def rage_scribble(
        self,
        phrase: Union[str, Rect],
        replacement: Optional[str] = None,
        color: Color = CRIMSON,
        note: Optional[str] = None,
        occurrence: int = 1,
        zoom: float = 1.0,
        pause_s: float = 0.0,
        sfx: Optional[str] = None,
    ) -> Rect:
        """Frantic high-velocity crimson zig-zag cross-out with RAGE_SCRATCH foley (Spec 04 & 05)."""
        rects = self._resolve_target(phrase, occurrence=occurrence)
        union = self._union_rect(rects)
        beat = _BeatRecord(
            target_cx=0.5 * (union[0] + union[2]),
            target_cy=0.5 * (union[1] + union[3]),
            zoom=zoom,
            pause_s=pause_s,
        )
        if sfx is not None:
            beat.sfx_cues.append((0.0, sfx, 0.95))
        elif self.sfx_enabled:
            beat.sfx_cues.append((0.0, SFX.RAGE_SCRATCH, 0.95))

        sd = self._next_seed()
        rage_speed = self.cadence.graphic_px_per_sec(1250.0)
        for idx, r in enumerate(rects):
            st = build_rage_scribble_strokes(*r, color=color, width=3.2, passes=3, seed=sd + idx * 7)
            # Fast frantic velocity (1,250 px/s per Spec 05)
            beat.doc_items.append(("strokes", st, max(0.20, _strokes_total_px(st) / rage_speed)))

        if replacement:
            rep_txt = f"-> {replacement}" if not note else f"-> {replacement}\n{note}"
            self._add_margin_note_to_beat(beat, union, rep_txt, note_color=color, arrow_color=color)
        elif note:
            self._add_margin_note_to_beat(beat, union, note, note_color=color, arrow_color=color)
        self._beats.append(beat)
        return union

    def margin_math(
        self,
        phrase: Optional[Union[str, Rect]],
        latex_expr: str,
        color: Color = ROYAL,
        highlight: Optional[Union[bool, Color]] = None,
        boxed: bool = True,
        size: float = 30.0,
        occurrence: int = 1,
    ) -> Rect:
        """Place a hand-drawn MathJax derivation/counter-proof in the margin linked to ``phrase``."""
        rects = self._resolve_target(phrase, occurrence=occurrence)
        union = self._union_rect(rects)
        beat = _BeatRecord(target_cx=0.5 * (union[0] + union[2]), target_cy=0.5 * (union[1] + union[3]))
        sd = self._next_seed()
        expr = rf"\boxed{{{latex_expr}}}" if boxed else latex_expr
        max_w = self.margin_w - 28.0
        raw_w = measure_mathjax_width(expr, size=size)
        eff_sz = size * (max_w / raw_w) if raw_w > max_w and raw_w > 1e-6 else size
        bb = measure_mathjax_bbox(expr, size=eff_sz)

        if self.aspect == "16:9":
            y_top = self._route_margin_y(0.5 * (union[1] + union[3]), bb.height + 16.0)
            y_place = y_top - bb.top
            x0 = self.margin_x0 + 14.0
            arr = curved_arrow_strokes(
                (min(self.stage_w - 14.0, union[2] + 10.0), 0.5 * (union[1] + union[3])),
                (x0 - 14.0, bb.y_mid(y_place)),
                bend=-0.18,
                color=color,
                width=2.5,
                seed=sd,
            )
            beat.doc_items.append(("strokes", arr, max(0.18, _strokes_total_px(arr) / self.cadence.graphic_px_per_sec(680.0))))
            if highlight:
                hl_c = HL_BLUE if highlight is True else highlight
                beat.doc_items.append(("hl", (x0 - 8.0, bb.y_mid(y_place), bb.width + 16.0, bb.height + 10.0, hl_c, sd), 0.22))
            st, _, _ = build_mathjax_strokes(expr, x=x0, y=y_place, size=eff_sz, color=color, width=max(1.8, eff_sz * 0.075), seed=sd)
            beat.doc_items.append(("strokes", st, max(0.30, _strokes_total_px(st) / self.cadence.text_px_per_sec(eff_sz))))
        else:
            self._pad_cursor_y = 74.0
            beat.clear_pad = True
            y_top = self._route_margin_y(0.0, bb.height + 16.0)
            y_place = y_top - bb.top
            x0 = self.margin_x0 + max(0.0, 0.5 * (self.margin_w - bb.width))
            if highlight:
                hl_c = HL_BLUE if highlight is True else highlight
                beat.pad_items.append(("hl", (x0 - 8.0, bb.y_mid(y_place), bb.width + 16.0, bb.height + 10.0, hl_c, sd), 0.22))
            st, _, _ = build_mathjax_strokes(expr, x=x0, y=y_place, size=eff_sz, color=color, width=max(2.0, eff_sz * 0.08), seed=sd)
            beat.pad_items.append(("strokes", st, max(0.30, _strokes_total_px(st) / self.cadence.text_px_per_sec(eff_sz))))

        self._beats.append(beat)
        return union

    def curly_brace(
        self,
        phrase_start: Union[str, Rect],
        phrase_end: Optional[Union[str, Rect]] = None,
        note: Optional[str] = None,
        color: Color = INK,
    ) -> Rect:
        """Draw a hand-drawn curly margin brace spanning a paragraph or range of phrases."""
        r1 = self._union_rect(self._resolve_target(phrase_start))
        r2 = self._union_rect(self._resolve_target(phrase_end)) if phrase_end is not None else r1
        union = (min(r1[0], r2[0]), min(r1[1], r2[1]), max(r1[2], r2[2]), max(r1[3], r2[3]))
        beat = _BeatRecord(target_cx=0.5 * (union[0] + union[2]), target_cy=0.5 * (union[1] + union[3]))
        bx = min(self.stage_w - 28.0, union[2] + 16.0)
        st = build_curly_brace_strokes(bx, union[1] - 4.0, union[3] + 4.0, side="right", color=color, seed=self._next_seed())
        beat.doc_items.append(("strokes", st, max(0.22, _strokes_total_px(st) / self.cadence.graphic_px_per_sec(560.0))))
        if note:
            self._add_margin_note_to_beat(beat, union, note, note_color=color, arrow_color=color)
        self._beats.append(beat)
        return union

    def sticky_note(
        self,
        text: str,
        target_phrase: Optional[Union[str, Rect]] = None,
        angle_deg: float = -4.5,
        color: Color = INK,
    ) -> Rect:
        """Slap a tilted yellow hand-drawn sticky note into the margin / Roast Pad."""
        union = self._union_rect(self._resolve_target(target_phrase))
        beat = _BeatRecord(target_cx=0.5 * (union[0] + union[2]), target_cy=0.5 * (union[1] + union[3]))
        sd = self._next_seed()
        nw = 310.0 if self.aspect == "16:9" else 420.0
        nh = 150.0

        if self.aspect == "16:9":
            y0 = self._route_margin_y(0.5 * (union[1] + union[3]), nh)
            cx = self.margin_x0 + self.margin_w * 0.50
            cy = y0 + nh * 0.5
            beat.target_cy = max(beat.target_cy, cy)
            items = build_sticky_note_items(text, cx=cx, cy=cy, width=nw, angle_deg=angle_deg, ink_color=color, text_size=23.0, seed=sd)
            for kind, payload in items:
                dur = 0.14 if kind == "poly" else max(0.26, _strokes_total_px(payload) / 480.0)
                beat.doc_items.append((kind, payload, dur))
        else:
            y0 = self._route_margin_y(0.0, nh)
            cx = self.width * 0.5
            cy = y0 + nh * 0.5
            items = build_sticky_note_items(text, cx=cx, cy=cy, width=nw, angle_deg=angle_deg, ink_color=color, text_size=27.0, seed=sd)
            for kind, payload in items:
                dur = 0.14 if kind == "poly" else max(0.26, _strokes_total_px(payload) / 480.0)
                beat.pad_items.append((kind, payload, dur))

        self._beats.append(beat)
        return union

    def doodle(
        self,
        kind: str,
        target_phrase: Optional[Union[str, Rect]] = None,
        level: float = 0.96,
        label: Optional[str] = None,
        text: Optional[str] = None,
        color: Color = INK,
        accent: Color = CRIMSON,
        size: float = 155.0,
        sfx: Optional[str] = None,
    ) -> Rect:
        """Draw a single-stroke reaction doodle (skull, dumpster_fire, clown, bs_meter, eyeroll, speech_bubble)."""
        union = self._union_rect(self._resolve_target(target_phrase))
        beat = _BeatRecord(target_cx=0.5 * (union[0] + union[2]), target_cy=0.5 * (union[1] + union[3]))
        sd = self._next_seed()

        if sfx is not None:
            beat.sfx_cues.append((0.15, sfx, 0.95))
        elif self.sfx_enabled and kind.lower() == "bs_meter" and level >= 0.8:
            beat.sfx_cues.append((0.25, SFX.BS_ALARM, 0.90))

        eff_sz = size if self.aspect == "16:9" else size * 1.18
        if self.aspect == "16:9":
            y0 = self._route_margin_y(0.5 * (union[1] + union[3]), eff_sz + 24.0)
            cx = self.margin_x0 + self.margin_w * 0.48
            cy = y0 + eff_sz * 0.5
            beat.target_cy = max(beat.target_cy, cy)
            st = build_doodle_strokes(kind, cx=cx, cy=cy, size=eff_sz, color=color, accent=accent, level=level, label=label, text=text, seed=sd)
            beat.doc_items.append(("strokes", st, max(0.32, _strokes_total_px(st) / self.cadence.graphic_px_per_sec(620.0))))
        else:
            y0 = self._route_margin_y(0.0, eff_sz + 24.0)
            cx = self.width * 0.5
            cy = y0 + eff_sz * 0.5
            st = build_doodle_strokes(kind, cx=cx, cy=cy, size=eff_sz, color=color, accent=accent, level=level, label=label, text=text, seed=sd)
            beat.pad_items.append(("strokes", st, max(0.32, _strokes_total_px(st) / self.cadence.graphic_px_per_sec(620.0))))

        self._beats.append(beat)
        return union

    def stamp(
        self,
        label: str = "CAP",
        target_phrase: Optional[Union[str, Rect]] = None,
        color: Color = CRIMSON,
        angle_deg: float = -12.0,
        size: float = 42.0,
        shake: bool = True,
        sfx: Optional[str] = None,
    ) -> Rect:
        """Slam a tilted distressed double-border ink stamp with 4-frame screen shake & STAMP_SLAM foley."""
        union = self._union_rect(self._resolve_target(target_phrase))
        beat = _BeatRecord(
            target_cx=0.5 * (union[0] + union[2]),
            target_cy=0.5 * (union[1] + union[3]),
            shake=shake,
        )
        sd = self._next_seed()
        if sfx is not None:
            beat.sfx_cues.append((0.0, sfx, 1.0))
        elif self.sfx_enabled:
            beat.sfx_cues.append((0.0, SFX.STAMP_SLAM, 1.0))

        eff_sz = size if self.aspect == "16:9" else size * 1.15
        if self.aspect == "16:9":
            y0 = self._route_margin_y(0.5 * (union[1] + union[3]), eff_sz * 2.4)
            cx = self.margin_x0 + self.margin_w * 0.50
            cy = y0 + eff_sz * 1.15
            beat.target_cy = max(beat.target_cy, cy)
            st = build_stamp_strokes(label, cx=cx, cy=cy, angle_deg=angle_deg, color=color, size=eff_sz, splatter=True, seed=sd)
            # Fast slam impact duration
            beat.doc_items.append(("strokes", st, 0.24))
        else:
            y0 = self._route_margin_y(0.0, eff_sz * 2.4)
            cx = self.width * 0.5
            cy = y0 + eff_sz * 1.15
            st = build_stamp_strokes(label, cx=cx, cy=cy, angle_deg=angle_deg, color=color, size=eff_sz, splatter=True, seed=sd)
            beat.pad_items.append(("strokes", st, 0.24))

        self._beats.append(beat)
        return union

    def verdict(
        self,
        passed: bool = False,
        label: Optional[str] = None,
        target_phrase: Optional[Union[str, Rect]] = None,
    ) -> Rect:
        """Draw a hand-drawn checkmark or cross-mark verdict in the margin / Roast Pad."""
        union = self._union_rect(self._resolve_target(target_phrase))
        beat = _BeatRecord(target_cx=0.5 * (union[0] + union[2]), target_cy=0.5 * (union[1] + union[3]))
        sd = self._next_seed()
        if self.aspect == "16:9":
            y0 = self._route_margin_y(0.5 * (union[1] + union[3]), 64.0)
            st = build_verdict_strokes(passed, cx=self.margin_x0 + 48.0, cy=y0 + 32.0, label=label, size=34.0, seed=sd)
            beat.doc_items.append(("strokes", st, max(0.24, _strokes_total_px(st) / self.cadence.graphic_px_per_sec(560.0))))
        else:
            y0 = self._route_margin_y(0.0, 64.0)
            st = build_verdict_strokes(passed, cx=self.margin_x0 + 120.0, cy=y0 + 32.0, label=label, size=38.0, seed=sd)
            beat.pad_items.append(("strokes", st, max(0.24, _strokes_total_px(st) / self.cadence.graphic_px_per_sec(560.0))))
        self._beats.append(beat)
        return union

    # ------------------------------------------------------------------
    # Timeline Compilation, Target-Tracking Camera & Rendering (Specs 03, 05, 06)
    # ------------------------------------------------------------------
    def _compile_timeline(self, glide_s: float = 0.55) -> Dict[str, Any]:
        """Compile all beats into scheduled items, camera keyframes, zoom/shake windows, and SFX cues."""
        cur_t = 0.15
        max_scroll = float(max(0, self.total_h - self.view_doc_h))
        cam_keys: List[Tuple[float, float, float, float]] = []  # (t0, t1, y_from, y_to)
        zoom_windows: List[Tuple[float, float, float, float, float, float]] = []  # (t_in0, t_in1, t_out0, t_out1, zoom, fx, fy) -> 7-tuple
        shake_windows: List[Tuple[float, float]] = []  # (t_start, t_end)
        sfx_track = RoastAudioTrack()

        abs_doc: List[Tuple[str, Any, float, float]] = []
        abs_pad_groups: List[Tuple[float, List[Tuple[str, Any, float, float]]]] = []  # (clear_t, items)
        cur_pad_group: List[Tuple[str, Any, float, float]] = []
        cur_cam_y = 0.0

        for b_idx, beat in enumerate(self._beats):
            target_cam_y = max(0.0, min(max_scroll, beat.target_cy - 0.38 * self.view_doc_h))
            if b_idx == 0:
                cur_cam_y = target_cam_y
            elif abs(target_cam_y - cur_cam_y) > 24.0:
                cam_keys.append((cur_t, cur_t + glide_s, cur_cam_y, target_cam_y))
                cur_t += glide_s + 0.08
                cur_cam_y = target_cam_y

            beat_start_t = cur_t

            # Zoom punch-in before drawing (Spec 05: 0.22s ease-out quint + pause_s deadpan hold)
            if beat.zoom > 1.01:
                t_z0 = cur_t
                t_z1 = cur_t + 0.22
                cur_t = t_z1 + max(0.0, beat.pause_s)
            else:
                t_z0 = t_z1 = cur_t

            # Screen shake right at beat impact (Spec 05: 4-frame damped shake ~0.16s)
            if beat.shake:
                shake_windows.append((cur_t, cur_t + 0.18))

            # Clear 9:16 roast pad at start of a new clear_pad beat
            if self.aspect == "9:16" and beat.clear_pad and cur_pad_group:
                abs_pad_groups.append((beat_start_t, cur_pad_group))
                cur_pad_group = []

            draw_start_t = cur_t
            n_doc = len(beat.doc_items)
            for idx, (kind, payload, dur) in enumerate(beat.doc_items):
                abs_doc.append((kind, payload, cur_t, cur_t + dur))
                next_is_pause = (idx + 1 < n_doc and beat.doc_items[idx + 1][0] == "pause")
                cur_t += dur + (0.0 if (kind == "pause" or next_is_pause) else 0.05)
            n_pad = len(beat.pad_items)
            for idx, (kind, payload, dur) in enumerate(beat.pad_items):
                cur_pad_group.append((kind, payload, cur_t, cur_t + dur))
                next_is_pause = (idx + 1 < n_pad and beat.pad_items[idx + 1][0] == "pause")
                cur_t += dur + (0.0 if (kind == "pause" or next_is_pause) else 0.05)
            draw_end_t = cur_t

            # Schedule SFX cues locked to exact beat timing
            for rel_frac, skind, gain in beat.sfx_cues:
                if skind == SFX.VINE_THUD and beat.zoom > 1.01:
                    ev_t = t_z0
                elif skind == SFX.STAMP_SLAM:
                    ev_t = draw_start_t + 0.04
                else:
                    ev_t = draw_start_t + rel_frac * max(0.05, draw_end_t - draw_start_t)
                sfx_track.add(ev_t, skind, gain=gain)

            # Retract zoom smoothly after beat finishes
            if beat.zoom > 1.01:
                t_out0 = cur_t + 0.25
                t_out1 = t_out0 + 0.26
                zoom_windows.append((t_z0, t_z1, t_out0, t_out1, beat.zoom, beat.target_cx, beat.target_cy - cur_cam_y))
                cur_t = t_out1 + 0.08
            else:
                cur_t += 0.22

        if cur_pad_group:
            abs_pad_groups.append((0.0 if not abs_pad_groups else abs_pad_groups[-1][0] + 0.01, cur_pad_group))

        total_dur = max(1.0, cur_t + 0.35)
        sched_doc = [(k, p, t0 / total_dur, t1 / total_dur) for k, p, t0, t1 in abs_doc]

        def cam_y_at(t_sec: float) -> float:
            if not cam_keys:
                return max(0.0, min(max_scroll, (self._beats[0].target_cy - 0.38 * self.view_doc_h) if self._beats else 0.0))
            y = cam_keys[0][2]
            for t0, t1, y0, y1 in cam_keys:
                if t_sec < t0:
                    return y
                if t_sec <= t1:
                    u = (t_sec - t0) / max(1e-6, t1 - t0)
                    return y0 + (y1 - y0) * _smoothstep(u)
                y = y1
            return y

        def zoom_at(t_sec: float) -> Tuple[float, float, float]:
            for tz0, tz1, to0, to1, z, fx, fy in zoom_windows:
                if tz0 <= t_sec <= to1:
                    if t_sec <= tz1:
                        u = _ease_out_quint((t_sec - tz0) / max(1e-6, tz1 - tz0))
                        return (1.0 + (z - 1.0) * u, fx, fy)
                    if t_sec <= to0:
                        return (z, fx, fy)
                    u = _smoothstep((t_sec - to0) / max(1e-6, to1 - to0))
                    return (z + (1.0 - z) * u, fx, fy)
            return (1.0, self.width * 0.5, self.height * 0.5)

        def shake_at(t_sec: float) -> Tuple[float, float]:
            for ts0, ts1 in shake_windows:
                if ts0 <= t_sec <= ts1:
                    dt = t_sec - ts0
                    env = math.exp(-12.0 * dt)
                    dx = 16.0 * env * math.sin(95.0 * dt)
                    dy = 11.0 * env * math.cos(115.0 * dt)
                    return (dx, dy)
            return (0.0, 0.0)

        return {
            "total_dur": total_dur,
            "sched_doc": sched_doc,
            "abs_pad_groups": abs_pad_groups,
            "cam_y_at": cam_y_at,
            "zoom_at": zoom_at,
            "shake_at": shake_at,
            "sfx_track": sfx_track,
        }

    def _precompute_pad_mask(self) -> None:
        """Precompute 9:16 torn-paper mask split row and jagged-band boolean mask."""
        if self._pad_mask is None:
            self._pad_solid_row = 0
            self._pad_jagged_mask = None
            self._pad_mask_ref = None
            return
        mask_bool = self._pad_mask > 127
        row_all_solid = np.all(mask_bool, axis=1)
        non_solid = np.flatnonzero(~row_all_solid)
        solid_row = 0 if non_solid.size == 0 else int(non_solid[-1]) + 1
        self._pad_solid_row = solid_row
        self._pad_jagged_mask = np.ascontiguousarray(mask_bool[:solid_row]) if solid_row > 0 else None
        self._pad_mask_ref = self._pad_mask

    def _composite_9x16(
        self,
        out_frame: np.ndarray,
        doc_frame: np.ndarray,
        active_pad: np.ndarray,
    ) -> np.ndarray:
        """Composite top scrolling document viewport and bottom torn-paper pad into ``out_frame``."""
        assert self._pad_mask is not None
        if self._pad_mask is not self._pad_mask_ref:
            self._precompute_pad_mask()
        out_frame[: self.view_doc_h, :, :] = doc_frame
        pad_top = self.height - self.pad_h
        solid_row = self._pad_solid_row
        if solid_row > 0:
            jagged_roi = out_frame[pad_top : pad_top + solid_row, :, :]
            jagged_mask = self._pad_jagged_mask
            assert jagged_mask is not None
            jagged_roi[jagged_mask] = active_pad[:solid_row][jagged_mask]
        if solid_row < self.pad_h:
            out_frame[pad_top + solid_row : self.height, :, :] = active_pad[solid_row : self.pad_h]
        return out_frame

    def iter_frames(self, fps: int = 30, hold_end_s: float = 0.9, speed: float = 1.0) -> Iterator[np.ndarray]:
        """Yield ``(height, width, 4)`` uint8 BGRA frames with target tracking, zoom, and screen shake."""
        if speed <= 0.0:
            raise ValueError(f"speed must be > 0, got {speed}")
        tl = self._compile_timeline()
        total_dur = tl["total_dur"]
        eff_dur = total_dur / speed
        n_draw = max(2, int(round(fps * eff_dur)))
        n_hold = max(0, int(round(fps * hold_end_s)))

        doc_scene = IncrementalWhiteboardScene(
            self.stage_buf,
            tl["sched_doc"],
            W=self.stage_buf.shape[1],
            H=self.total_h,
            viewport_h=self.view_doc_h if self.total_h > self.view_doc_h else None,
            backend=self.backend,
        )

        # For 9:16 mode, build per-page Roast Pad scenes
        pad_scenes: List[Tuple[float, IncrementalWhiteboardScene]] = []
        if self.aspect == "9:16" and self._pad_bg is not None:
            for start_t, grp in tl["abs_pad_groups"]:
                sched_p = [(k, p, t0 / total_dur, t1 / total_dur) for k, p, t0, t1 in grp]
                sc_p = IncrementalWhiteboardScene(
                    self._pad_bg, sched_p, W=self.width, H=self.pad_h, backend=self.backend
                )
                pad_scenes.append((start_t, sc_p))

        composite_buf = (
            np.zeros((self.height, self.width, 4), dtype=np.uint8)
            if self.aspect == "9:16"
            else None
        )
        pad_idx = -1
        n_pads = len(pad_scenes)

        last_frame: Optional[np.ndarray] = None
        for i in range(n_draw):
            norm_t = i / (n_draw - 1)
            t_sec = norm_t * total_dur
            oy = tl["cam_y_at"](t_sec)
            doc_frame, _ = doc_scene.render_frame(norm_t, offset_y=oy)

            if self.aspect == "16:9":
                frame = np.ascontiguousarray(doc_frame)
            else:
                # Composite top scrolling browser + bottom torn-paper Roast Pad
                assert composite_buf is not None
                while pad_idx + 1 < n_pads and t_sec >= pad_scenes[pad_idx + 1][0]:
                    pad_idx += 1
                if pad_idx >= 0:
                    active_pad, _ = pad_scenes[pad_idx][1].render_frame(norm_t)
                else:
                    active_pad = self._pad_bg
                assert active_pad is not None
                frame = self._composite_9x16(composite_buf, doc_frame, active_pad)

            z, fx, fy = tl["zoom_at"](t_sec)
            sdx, sdy = tl["shake_at"](t_sec)
            frame = _apply_zoom_and_shake(frame, z, fx, fy, sdx, sdy)
            last_frame = frame
            yield frame

        assert last_frame is not None
        if n_hold > 0:
            if composite_buf is not None and last_frame is composite_buf:
                last_frame = last_frame.copy()
            for _ in range(n_hold):
                yield last_frame

    def render_png(self, out_path: Union[str, Path], norm_t: float = 1.0) -> Path:
        """Render a single keyframe at ``norm_t`` in [0, 1] directly to PNG."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tl = self._compile_timeline()
        total_dur = tl["total_dur"]
        t_sec = max(0.0, min(1.0, norm_t)) * total_dur
        oy = tl["cam_y_at"](t_sec)

        doc_scene = IncrementalWhiteboardScene(
            self.stage_buf,
            tl["sched_doc"],
            W=self.stage_buf.shape[1],
            H=self.total_h,
            viewport_h=self.view_doc_h if self.total_h > self.view_doc_h else None,
            backend=self.backend,
        )
        doc_frame, _ = doc_scene.render_frame(norm_t, offset_y=oy)
        if self.aspect == "16:9":
            frame = np.ascontiguousarray(doc_frame)
        else:
            frame = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            active_pad = self._pad_bg
            if self._pad_bg is not None and tl["abs_pad_groups"]:
                chosen = tl["abs_pad_groups"][0][1]
                for st_t, grp in tl["abs_pad_groups"]:
                    if t_sec >= st_t:
                        chosen = grp
                sched_p = [(k, p, t0 / total_dur, t1 / total_dur) for k, p, t0, t1 in chosen]
                sc_p = IncrementalWhiteboardScene(self._pad_bg, sched_p, W=self.width, H=self.pad_h, backend=self.backend)
                active_pad, _ = sc_p.render_frame(norm_t)
            assert active_pad is not None
            frame = self._composite_9x16(frame, doc_frame, active_pad)

        z, fx, fy = tl["zoom_at"](t_sec)
        frame = _apply_zoom_and_shake(frame, z, fx, fy, 0.0, 0.0)
        cv2.imwrite(str(out), frame[:, :, :3])
        return out

    def render_mp4(
        self,
        out_path: Union[str, Path],
        fps: int = 30,
        hold_end_s: float = 0.9,
        crf: int = 18,
        speed: float = 1.0,
        voiceover: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Render the full animated roast/annotation video to H.264 MP4 with procedural SFX & optional voiceover."""
        out = validate_local_output_path(out_path, label="output path")
        validated_voiceover = (
            validate_local_input_path(voiceover, label="voiceover")
            if voiceover is not None
            else None
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        tl = self._compile_timeline()
        total_video_s = tl["total_dur"] / speed + hold_end_s

        with tempfile.TemporaryDirectory() as tmp:
            sfx_wav: Optional[Path] = None
            if self.sfx_enabled and tl["sfx_track"].events:
                scaled_track = RoastAudioTrack()
                for ev in tl["sfx_track"].events:
                    scaled_track.add(ev.time_s / speed, ev.kind, gain=ev.gain)
                sfx_wav = scaled_track.render_wav(Path(tmp) / "roast_sfx.wav", total_duration_s=total_video_s + 0.5)

            inputs: List[Tuple[Sequence[str], Optional[Union[str, Path]]]] = [
                (
                    [
                        "-f", "rawvideo",
                        "-vcodec", "rawvideo",
                        "-pix_fmt", "bgra",
                        "-s", f"{self.width}x{self.height}",
                        "-r", str(fps),
                    ],
                    None,
                )
            ]

            if validated_voiceover is not None and sfx_wav is not None:
                inputs.extend([([], validated_voiceover), ([], sfx_wav)])
                output_args = [
                    "-filter_complex", "[1:a]volume=1.0[vo];[2:a]volume=0.52[fx];[vo][fx]amix=inputs=2:duration=longest:dropout_transition=0[aout]",
                    "-map", "0:v:0",
                    "-map", "[aout]",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
                    "-c:a", "aac", "-b:a", "192k", "-shortest",
                ]
            elif validated_voiceover is not None:
                inputs.append(([], validated_voiceover))
                output_args = ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-c:a", "aac", "-shortest"]
            elif sfx_wav is not None:
                inputs.append(([], sfx_wav))
                output_args = ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-c:a", "aac", "-b:a", "192k", "-shortest"]
            else:
                output_args = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf)]

            cmd, out = build_ffmpeg_command(
                inputs=inputs,
                output_args=output_args,
                output_path=out,
                allow_pipe=True,
            )
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            for frame in self.iter_frames(fps=fps, hold_end_s=hold_end_s, speed=speed):
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            if proc.stderr:
                proc.stderr.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr}")
        return out

    def _render_keyframe_bgra(self, norm_t: float = 1.0) -> np.ndarray:
        """Render a single composed BGRA keyframe at ``norm_t`` in [0, 1]."""
        tl = self._compile_timeline()
        total_dur = tl["total_dur"]
        norm_t = max(0.0, min(1.0, float(norm_t)))
        t_sec = norm_t * total_dur
        oy = tl["cam_y_at"](t_sec)

        doc_scene = IncrementalWhiteboardScene(
            self.stage_buf,
            tl["sched_doc"],
            W=self.stage_buf.shape[1],
            H=self.total_h,
            viewport_h=self.view_doc_h if self.total_h > self.view_doc_h else None,
            backend=self.backend,
        )
        doc_frame, _ = doc_scene.render_frame(norm_t, offset_y=oy)
        if self.aspect == "16:9":
            frame = np.ascontiguousarray(doc_frame)
        else:
            frame = np.empty((self.height, self.width, 4), dtype=np.uint8)
            frame[: self.view_doc_h, :, :] = doc_frame
            active_pad = self._pad_bg
            if self._pad_bg is not None and tl["abs_pad_groups"]:
                chosen = tl["abs_pad_groups"][0][1]
                for st_t, grp in tl["abs_pad_groups"]:
                    if t_sec >= st_t:
                        chosen = grp
                sched_p = [(k, p, t0 / total_dur, t1 / total_dur) for k, p, t0, t1 in chosen]
                sc_p = IncrementalWhiteboardScene(
                    self._pad_bg, sched_p, W=self.width, H=self.pad_h, backend=self.backend
                )
                active_pad, _ = sc_p.render_frame(norm_t)
            assert active_pad is not None and self._pad_mask is not None
            pad_top = self.height - self.pad_h
            roi = frame[pad_top : self.height, :, :]
            roi[self._pad_mask > 127] = active_pad[self._pad_mask > 127]

        z, fx, fy = tl["zoom_at"](t_sec)
        return _apply_zoom_and_shake(frame, z, fx, fy, 0.0, 0.0)

    def render_gif(
        self,
        out_path: Union[str, Path],
        fps: int = 15,
        hold_end_s: float = 0.8,
        speed: float = 1.0,
        colors: int = 128,
    ) -> Path:
        """Render the animated roast/annotation sequence to an optimized looping GIF."""
        from ._gif import StreamingGifWriter, bgra_to_pil_rgb

        if speed <= 0.0:
            raise ValueError(f"speed must be > 0, got {speed}")

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        frame_ms = 1000.0 / fps

        # Sample final keyframe at norm_t=1.0 for the shared MEDIANCUT palette
        ref_rgb = bgra_to_pil_rgb(self._render_keyframe_bgra(1.0))

        with StreamingGifWriter(out, ref_rgb, colors=colors, loop=0) as writer:
            del ref_rgb
            for bgra in self.iter_frames(fps=fps, hold_end_s=0.0, speed=speed):
                writer.add_bgra_frame(bgra, duration_ms=frame_ms)
            if hold_end_s > 0.0:
                writer.extend_last_frame(hold_end_s * 1000.0)

        return out

    def apply_script(self, beats: Sequence[Dict[str, Any]]) -> "WebpageCanvas":
        """Apply a list of JSON/dict beat directives (for ``inkflow roast`` / ``inkflow annotate`` CLI)."""
        color_lookup = {
            "yellow": HL_YELLOW,
            "blue": HL_BLUE,
            "pink": HL_PINK,
            "green": HL_GREEN,
            "crimson": CRIMSON,
            "royal": ROYAL,
            "teal": TEAL,
            "ink": INK,
            "sepia": SEPIA,
        }
        for b in beats:
            action = str(b.get("action", "highlight")).lower()
            phrase = b.get("phrase")
            note = b.get("note")
            zoom = float(b.get("zoom", 1.0))
            pause_s = float(b.get("pause_s", 0.0))
            occ = int(b.get("occurrence", 1))
            col = color_lookup.get(str(b.get("color", "")).lower())

            if action == "highlight":
                self.highlight(phrase, color=col or HL_YELLOW, note=note, occurrence=occ, zoom=zoom, pause_s=pause_s)
            elif action == "circle":
                self.circle(phrase, color=col or CRIMSON, note=note, occurrence=occ, zoom=zoom, pause_s=pause_s)
            elif action == "strike":
                self.strike(phrase, replacement=b.get("replacement"), color=col or CRIMSON, note=note, occurrence=occ, zoom=zoom, pause_s=pause_s)
            elif action == "rage_scribble":
                self.rage_scribble(phrase, replacement=b.get("replacement"), color=col or CRIMSON, note=note, occurrence=occ, zoom=zoom, pause_s=pause_s)
            elif action == "underline":
                self.underline(phrase, color=col or CRIMSON, double=bool(b.get("double", False)), note=note, occurrence=occ)
            elif action == "math":
                self.margin_math(phrase, b["math"], color=col or ROYAL, boxed=bool(b.get("boxed", True)), occurrence=occ)
            elif action == "sticky_note":
                self.sticky_note(str(b.get("text", note or "")), target_phrase=phrase)
            elif action == "doodle":
                self.doodle(
                    str(b.get("kind", "skull")),
                    target_phrase=phrase,
                    level=float(b.get("level", 0.96)),
                    label=b.get("label"),
                    text=b.get("text"),
                )
            elif action == "stamp":
                self.stamp(str(b.get("stamp", b.get("label", "CAP"))), target_phrase=phrase, color=col or CRIMSON)

            # Optional chained stamp/doodle/math fields on the same beat dict
            if action != "math" and b.get("math"):
                self.margin_math(phrase, str(b["math"]), color=ROYAL)
            if action != "doodle" and b.get("doodle"):
                self.doodle(str(b["doodle"]), target_phrase=phrase, level=float(b.get("level", 0.96)), label=b.get("label"))
            if action != "stamp" and b.get("stamp"):
                self.stamp(str(b["stamp"]), target_phrase=phrase, color=CRIMSON)
        return self


class RoastCanvas(WebpageCanvas):
    """Comedy-first preset of ``WebpageCanvas`` with procedural SFX enabled by default (Specs 04–07)."""

    def __init__(
        self,
        doc_bgra: np.ndarray,
        span_index: TextSpanIndex,
        url_label: str = "https://startup.ai",
        aspect: str = "16:9",
        ruled_margin: bool = True,
        sfx: Union[str, bool] = "auto",
        seed: int = 42,
        backend: str = "auto",
        max_stage_height: int = MAX_STAGE_HEIGHT,
        cadence: Union[str, CadenceProfile] = "natural",
    ) -> None:
        super().__init__(
            doc_bgra=doc_bgra,
            span_index=span_index,
            url_label=url_label,
            aspect=aspect,
            ruled_margin=ruled_margin,
            sfx=sfx,
            seed=seed,
            backend=backend,
            max_stage_height=max_stage_height,
            cadence=cadence,
        )
