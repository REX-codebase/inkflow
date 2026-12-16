"""Unit tests for the shared stroke profile and smooth arc-length hand wobble pipeline."""

from __future__ import annotations

import math
import time
import unittest

import cairo
import numpy as np

from inkflow import (
    INK,
    IncrementalWhiteboardScene,
    PackedStrokeBatch,
    add_hand_wobble,
    build_curly_brace_strokes,
    build_handwriting_strokes,
    build_mathjax_strokes,
    catmull_rom_chain,
    create_notebook_paper_surface,
    draw_brush_strokes_progressive,
    measure_line_width,
    schedule_sequential,
)
from inkflow.glyphs import GLYPHS
from inkflow.stroke_profile import compute_stroke_profile, subdivide_stroke


class _RecordingCairoContext:
    """Thin proxy around a real cairo.Context that records drawn segments and line widths."""

    def __init__(self, ctx: cairo.Context) -> None:
        self._ctx = ctx
        self._cur_width: float = 0.0
        self._cur_start = (0.0, 0.0)
        self._cur_end = (0.0, 0.0)
        self.segments: list[tuple[tuple[float, float], tuple[float, float], float]] = []

    def set_line_width(self, width: float) -> None:
        self._cur_width = float(width)
        self._ctx.set_line_width(width)

    def move_to(self, x: float, y: float) -> None:
        self._cur_start = (float(x), float(y))
        self._ctx.move_to(x, y)

    def line_to(self, x: float, y: float) -> None:
        self._cur_end = (float(x), float(y))
        self._ctx.line_to(x, y)

    def stroke(self) -> None:
        self.segments.append((self._cur_start, self._cur_end, self._cur_width))
        self._ctx.stroke()

    def __getattr__(self, name: str):
        return getattr(self._ctx, name)


def _circle_polyline(cx: float, cy: float, radius: float, n: int = 48) -> list[tuple[float, float]]:
    return [
        (cx + radius * math.cos(2.0 * math.pi * i / n), cy + radius * math.sin(2.0 * math.pi * i / n))
        for i in range(n + 1)
    ]


def _signed_turning_angles_deg(pts: list[tuple[float, float]]) -> list[float]:
    angles = []
    for i in range(1, len(pts) - 1):
        v0x = pts[i][0] - pts[i - 1][0]
        v0y = pts[i][1] - pts[i - 1][1]
        v1x = pts[i + 1][0] - pts[i][0]
        v1y = pts[i + 1][1] - pts[i][1]
        if math.hypot(v0x, v0y) < 1e-6 or math.hypot(v1x, v1y) < 1e-6:
            continue
        cross = v0x * v1y - v0y * v1x
        dot = v0x * v1x + v0y * v1y
        angles.append(math.degrees(math.atan2(cross, dot)))
    return angles


def _lag1_autocorrelation(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 3:
        return 0.0
    a = arr[:-1] - arr[:-1].mean()
    b = arr[1:] - arr[1:].mean()
    denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    if denom < 1e-12:
        return 1.0
    return float(np.sum(a * b) / denom)


class TestStrokeProfileAndSmoothWobble(unittest.TestCase):
    def test_tight_vs_wide_circle_width_ranges_both_backends(self):
        tight_pts = _circle_polyline(120.0, 120.0, radius=10.0, n=48)
        wide_pts = _circle_polyline(200.0, 200.0, radius=100.0, n=96)
        tight_stroke = [{"pts": tight_pts, "color": INK, "width": 2.4}]
        wide_stroke = [{"pts": wide_pts, "color": INK, "width": 2.4}]

        # Native backend (PackedStrokeBatch)
        batch_tight = PackedStrokeBatch(tight_stroke)
        batch_wide = PackedStrokeBatch(wide_stroke)
        tight_w_native = batch_tight.pts_r * 2.0
        wide_w_native = batch_wide.pts_r * 2.0

        self.assertGreater(float(tight_w_native.mean()), float(wide_w_native.mean()) + 0.25)
        self.assertGreater(float(tight_w_native.max()), float(wide_w_native.max()) + 0.25)

        # PyCairo backend (draw_brush_strokes_progressive)
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 400, 400)
        rec_tight = _RecordingCairoContext(cairo.Context(surf))
        draw_brush_strokes_progressive(rec_tight, tight_stroke, progress=1.0)
        rec_wide = _RecordingCairoContext(cairo.Context(surf))
        draw_brush_strokes_progressive(rec_wide, wide_stroke, progress=1.0)

        tight_w_cairo = np.array([w for _, _, w in rec_tight.segments], dtype=np.float64)
        wide_w_cairo = np.array([w for _, _, w in rec_wide.segments], dtype=np.float64)

        self.assertGreater(float(tight_w_cairo.mean()), float(wide_w_cairo.mean()) + 0.25)
        self.assertGreater(float(tight_w_cairo.max()), float(wide_w_cairo.max()) + 0.25)

        # Native and Cairo mean widths agree closely on both circles
        self.assertAlmostEqual(float(tight_w_native.mean()), float(tight_w_cairo.mean()), delta=0.05)
        self.assertAlmostEqual(float(wide_w_native.mean()), float(wide_w_cairo.mean()), delta=0.05)

    def test_two_point_vertical_stem_subdivides_and_tapers_both_backends(self):
        stem = [{"pts": [(100.0, 40.0), (100.0, 160.0)], "color": INK, "width": 3.0}]

        # Shared helper subdivides
        sub_pts = subdivide_stroke(stem[0]["pts"])
        self.assertGreater(len(sub_pts), 6)
        self.assertEqual(sub_pts[0], (100.0, 40.0))
        self.assertEqual(sub_pts[-1], (100.0, 160.0))

        # Native backend: endpoints thinner than midpoint
        batch = PackedStrokeBatch(stem)
        self.assertGreater(len(batch.pts_r), 6)
        mid_idx = len(batch.pts_r) // 2
        self.assertLess(float(batch.pts_r[0]), float(batch.pts_r[mid_idx]) * 0.8)
        self.assertLess(float(batch.pts_r[-1]), float(batch.pts_r[mid_idx]) * 0.8)

        # PyCairo backend: endpoints thinner than midpoint
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 240, 240)
        rec = _RecordingCairoContext(cairo.Context(surf))
        draw_brush_strokes_progressive(rec, stem, progress=1.0)
        self.assertGreater(len(rec.segments), 5)
        widths = [w for _, _, w in rec.segments]
        mid_seg = len(widths) // 2
        self.assertLess(widths[0], widths[mid_seg] * 0.85)
        self.assertLess(widths[-1], widths[mid_seg] * 0.85)

    def test_partial_downstroke_width_matches_full_stroke_within_1_percent(self):
        # Vertical downstrokes: 100px forces mid-segment splits at 25/50/75%; 120px tests vertex boundaries
        for length in (100.0, 120.0):
            stem = [{"pts": [(120.0, 20.0), (120.0, 20.0 + length)], "color": INK, "width": 3.2}]
            sub_pts, plen, radii, eff_len = compute_stroke_profile(stem[0]["pts"], 3.2)

            surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 240, 200)
            rec_full = _RecordingCairoContext(cairo.Context(surf))
            draw_brush_strokes_progressive(rec_full, stem, progress=1.0)

            for progress in (0.25, 0.50, 0.75):
                rec_part = _RecordingCairoContext(cairo.Context(surf))
                draw_brush_strokes_progressive(rec_part, stem, progress=progress)
                self.assertGreater(len(rec_part.segments), 0)

                partial_seg_idx = len(rec_part.segments) - 1
                partial_width = rec_part.segments[-1][2]
                full_width_at_same_seg = rec_full.segments[partial_seg_idx][2]

                rel_err = abs(partial_width - full_width_at_same_seg) / full_width_at_same_seg
                self.assertLess(
                    rel_err,
                    0.01,
                    msg=(
                        f"Partial downstroke (len={length}) at progress={progress:.2f} drifted by "
                        f"{rel_err * 100:.2f}%: partial={partial_width:.4f} vs full={full_width_at_same_seg:.4f}"
                    ),
                )

                target_s = progress * eff_len
                seg_i = partial_seg_idx
                seg_len = plen[seg_i + 1] - plen[seg_i]
                frac = max(0.0, min(1.0, (target_s - plen[seg_i]) / max(1e-6, seg_len)))
                expected_tip_w = 2.0 * (radii[seg_i] + (radii[seg_i + 1] - radii[seg_i]) * frac)
                rel_err_native = abs(partial_width - expected_tip_w) / expected_tip_w
                self.assertLess(rel_err_native, 0.015)

        # Also check pixel parity between Cairo and Native on partial downstroke frames
        stem = [{"pts": [(120.0, 20.0), (120.0, 140.0)], "color": INK, "width": 3.2}]
        _, paper = create_notebook_paper_surface(240, 200, ruled=False, seed=7)
        items = schedule_sequential([("strokes", stem, 1.0)], t_start=0.0, t_end=1.0, gap=0.0)
        sc_cairo = IncrementalWhiteboardScene(paper, items, W=240, H=200, backend="cairo")
        sc_native = IncrementalWhiteboardScene(paper, items, W=240, H=200, backend="native")
        for t in (0.25, 0.50, 0.75, 1.0):
            fc, _ = sc_cairo.render_frame(t)
            fn, _ = sc_native.render_frame(t)
            mean_diff = float(np.abs(fc[:, :, :3].astype(np.float32) - fn[:, :, :3].astype(np.float32)).mean())
            self.assertLess(mean_diff, 0.5)

    def test_glyph_o_turning_angle_smoothness_after_wobble(self):
        # 1. End-to-end build_handwriting_strokes("o") (wobble before Catmull-Rom)
        for seed in (1, 10, 42, 99):
            strokes = build_handwriting_strokes("o", x=100, y=100, size=28, seed=seed)
            self.assertEqual(len(strokes), 1)
            pts = strokes[0]["pts"]
            angles = _signed_turning_angles_deg(pts)
            self.assertGreater(len(angles), 10)

            ac1 = _lag1_autocorrelation(angles)
            max_jitter = max(abs(angles[i] - angles[i - 1]) for i in range(1, len(angles)))
            self.assertGreater(ac1, 0.0, msg=f"seed={seed}: lag-1 autocorr {ac1:.3f} <= 0")
            self.assertLess(max_jitter, 25.0, msg=f"seed={seed}: max turning jitter {max_jitter:.2f} deg >= 25")

        # 2. Direct add_hand_wobble on already-smoothed glyph `o`
        _, g_strokes = GLYPHS["o"]
        raw = [(100.0 + px * 28.0, 100.0 + py * 28.0) for px, py in g_strokes[0]]
        smooth_o = catmull_rom_chain(raw, 4)
        wobbled_o = add_hand_wobble(smooth_o, amp=0.26, seed=10)
        angles_direct = _signed_turning_angles_deg(wobbled_o)
        ac1_direct = _lag1_autocorrelation(angles_direct)
        max_jitter_direct = max(abs(angles_direct[i] - angles_direct[i - 1]) for i in range(1, len(angles_direct)))
        self.assertGreater(ac1_direct, 0.0)
        self.assertLess(max_jitter_direct, 25.0)

        # Endpoints of closed loop stay pinned cleanly
        self.assertEqual(wobbled_o[0], smooth_o[0])
        self.assertEqual(wobbled_o[-1], smooth_o[-1])

    def test_mathjax_and_doodle_curly_braces_smoothness(self):
        brace_strokes = build_curly_brace_strokes(100.0, 40.0, 220.0, side="right", seed=31)
        self.assertEqual(len(brace_strokes), 1)
        angles = _signed_turning_angles_deg(brace_strokes[0]["pts"])
        self.assertGreater(_lag1_autocorrelation(angles), 0.0)

        mj_strokes, _, _ = build_mathjax_strokes(r"\left\{ x + y \right\}", x=50, y=100, size=32, seed=10)
        self.assertGreater(len(mj_strokes), 4)

    def test_determinism_backward_compat_and_linear_packing_speed(self):
        pts = [(10.0 + i * 5.0, 50.0 + math.sin(i * 0.4) * 10.0) for i in range(25)]

        # Deterministic wobble
        w1 = add_hand_wobble(pts, amp=0.5, seed=123)
        w2 = add_hand_wobble(pts, amp=0.5, seed=123)
        w3 = add_hand_wobble(pts, amp=0.5, seed=124)
        self.assertEqual(w1, w2)
        self.assertNotEqual(w1, w3)

        # Deterministic stroke profile
        p1 = compute_stroke_profile(pts, 2.4)
        p2 = compute_stroke_profile(pts, 2.4)
        self.assertEqual(p1, p2)

        # Unchanged measure_line_width
        expected_w = sum(GLYPHS[ch][0] * 28.0 * 1.02 for ch in "InkFlow")
        self.assertAlmostEqual(measure_line_width("InkFlow", size=28), expected_w, places=9)

        # Linear packing speed check on 1000 strokes (~25k vertices)
        many_strokes = [{"pts": pts, "color": INK, "width": 2.4} for _ in range(1000)]
        t0 = time.perf_counter()
        batch = PackedStrokeBatch(many_strokes)
        elapsed = time.perf_counter() - t0
        self.assertEqual(batch.num_strokes, 1000)
        self.assertLess(elapsed, 0.5, msg=f"PackedStrokeBatch took {elapsed:.3f}s for 1000 strokes")


if __name__ == "__main__":
    unittest.main()
