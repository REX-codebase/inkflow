"""Tests for the shared kinematic time table across Native C11 and PyCairo backends."""

from __future__ import annotations

import copy
import math
import unittest

import cairo
import numpy as np

from inkflow import (
    CRIMSON,
    INK,
    ROYAL,
    IncrementalWhiteboardScene,
    KinematicProfile,
    NativeWhiteboardScene,
    PackedStrokeBatch,
    build_handwriting_strokes,
    compile_stroke_kinematics,
    create_notebook_paper_native,
    create_notebook_paper_surface,
    draw_brush_strokes_progressive,
    native_available,
    schedule_by_speed,
    schedule_sequential,
)
from inkflow.scene import _strokes_total_px


def _make_sinusoidal_scurve(n_pts: int = 121, width: float = 600.0, amp: float = 80.0):
    return [
        {
            "pts": [
                (100.0 + width * i / (n_pts - 1), 200.0 + amp * math.sin(2.0 * math.pi * i / (n_pts - 1)))
                for i in range(n_pts)
            ],
            "color": INK,
            "width": 2.6,
        }
    ]


class TestSharedKinematics(unittest.TestCase):
    def test_scurve_speed_variation_and_curvature_deceleration(self):
        strokes = _make_sinusoidal_scurve(n_pts=121, width=600.0, amp=80.0)

        kt_kin = compile_stroke_kinematics(strokes, timing="kinematic")
        kt_lin = compile_stroke_kinematics(strokes, timing="linear")

        n_samples = 100
        tips_kin = [kt_kin.resolve(i / n_samples) for i in range(1, n_samples)]
        tips_lin = [kt_lin.resolve(i / n_samples) for i in range(1, n_samples)]

        speeds_kin = [
            math.hypot(tips_kin[i + 1].tip_x - tips_kin[i].tip_x, tips_kin[i + 1].tip_y - tips_kin[i].tip_y)
            for i in range(len(tips_kin) - 1)
        ]
        speeds_lin = [
            math.hypot(tips_lin[i + 1].tip_x - tips_lin[i].tip_x, tips_lin[i + 1].tip_y - tips_lin[i].tip_y)
            for i in range(len(tips_lin) - 1)
        ]

        cv_kin = float(np.std(speeds_kin) / np.mean(speeds_kin)) * 100.0
        cv_lin = float(np.std(speeds_lin) / np.mean(speeds_lin)) * 100.0

        # Kinematic mode must exceed 15% CV; linear mode remains constant velocity (< 1% CV)
        self.assertGreaterEqual(cv_kin, 15.0, f"Expected kinematic CV >= 15%, got {cv_kin:.2f}%")
        self.assertLess(cv_lin, 1.0, f"Expected linear CV < 1%, got {cv_lin:.2f}%")

        # Compare tip speed near peak curvature (|y - 200| > 70, crests/troughs)
        # vs straighter central crossing (|y - 200| < 25, middle of stroke)
        peak_speeds = []
        straight_speeds = []
        for i, spd in enumerate(speeds_kin):
            mx = 0.5 * (tips_kin[i].tip_x + tips_kin[i + 1].tip_x)
            my = 0.5 * (tips_kin[i].tip_y + tips_kin[i + 1].tip_y)
            # Exclude start/end ease zones so we isolate curvature deceleration
            if 180.0 < mx < 620.0:
                if abs(my - 200.0) > 68.0:
                    peak_speeds.append(spd)
                elif abs(my - 200.0) < 25.0:
                    straight_speeds.append(spd)

        self.assertGreater(len(peak_speeds), 0)
        self.assertGreater(len(straight_speeds), 0)
        self.assertLess(
            float(np.mean(peak_speeds)),
            float(np.mean(straight_speeds)) * 0.85,
            "Tip speed at curvature peaks must be measurably slower than on straight segments",
        )

    def test_hello_world_pen_lifts_and_air_travel_interpolation(self):
        strokes = build_handwriting_strokes("Hello world", x=60, y=100, size=32, color=INK)
        kt = compile_stroke_kinematics(strokes, timing="kinematic")

        self.assertGreater(kt.num_strokes, 5)
        self.assertGreater(kt.total_lift_time, 0.0)
        self.assertAlmostEqual(kt.total_time, kt.total_ink_time + kt.total_lift_time, places=6)

        # Verify each inter-stroke lift duration scales with Euclidean jump distance
        prev_jump_and_dur = []
        for s in range(kt.num_strokes - 1):
            p_end = strokes[s]["pts"][-1]
            p_next = strokes[s + 1]["pts"][0]
            jump = math.hypot(p_next[0] - p_end[0], p_next[1] - p_end[1])
            lift_dur = float(kt.stroke_t0[s + 1] - kt.stroke_t1[s])
            self.assertGreater(lift_dur, 0.0)
            prev_jump_and_dur.append((jump, lift_dur))

            # Sample midpoint of the lift interval
            p_mid = 0.5 * (float(kt.stroke_t1[s]) + float(kt.stroke_t0[s + 1])) / kt.total_time
            st = kt.resolve(p_mid)
            self.assertFalse(st.is_drawing)
            self.assertTrue(st.is_lift)
            self.assertEqual(st.done_count, s + 1)
            self.assertEqual(st.active_stroke, -1)
            self.assertIsNotNone(st.tip_x)
            self.assertIsNotNone(st.tip_y)
            # Smoothstep(0.5) == 0.5 -> midpoint between endpoints
            self.assertAlmostEqual(st.tip_x, 0.5 * (p_end[0] + p_next[0]), places=3)
            self.assertAlmostEqual(st.tip_y, 0.5 * (p_end[1] + p_next[1]), places=3)

        # Larger jump gaps must have strictly larger lift durations (below lift_max clamp)
        min_gap = min(prev_jump_and_dur, key=lambda x: x[0])
        max_gap = max(prev_jump_and_dur, key=lambda x: x[0])
        self.assertGreater(max_gap[0], min_gap[0])
        self.assertGreater(max_gap[1], min_gap[1])

    def test_native_and_cairo_parity_across_41_timestamps(self):
        if not native_available():
            self.skipTest("Native C11 backend not available")

        W, H = 640, 240
        _, paper = create_notebook_paper_surface(W, H, ruled=True, seed=11)
        strokes = build_handwriting_strokes("Hello world", x=60, y=100, size=30, color=ROYAL)
        items = schedule_sequential([("strokes", strokes, 1.0)], t_start=0.0, t_end=1.0, gap=0.0)

        sc_native = IncrementalWhiteboardScene(paper, items, W=W, H=H, backend="native")
        sc_cairo = IncrementalWhiteboardScene(paper, items, W=W, H=H, backend="cairo")

        packed = sc_native._native._packed[0]
        kt_cairo = sc_cairo._kinematics[0]
        self.assertEqual(packed.num_strokes, kt_cairo.num_strokes)

        # Separate scratch surface to measure exact Cairo tip returned by draw_brush_strokes_progressive
        scratch_buf = np.zeros((H, W, 4), dtype=np.uint8)
        scratch_surf = cairo.ImageSurface.create_for_data(scratch_buf, cairo.FORMAT_ARGB32, W, H, W * 4)
        scratch_ctx = cairo.Context(scratch_surf)

        saw_drawing = False
        saw_lift = False

        for i in range(41):
            norm_t = i / 40.0
            fn, dn = sc_native.render_frame(norm_t)
            fc, dc = sc_cairo.render_frame(norm_t)

            self.assertEqual(dn, dc, f"is_drawing mismatch at norm_t={norm_t}")

            st_n = packed.kinematics.resolve(norm_t)
            st_c = kt_cairo.resolve(norm_t)
            self.assertEqual(st_n.done_count, st_c.done_count, f"done_count mismatch at norm_t={norm_t}")
            self.assertEqual(st_n.active_stroke, st_c.active_stroke)
            self.assertEqual(st_n.is_drawing, st_c.is_drawing)
            self.assertEqual(st_n.is_lift, st_c.is_lift)

            if st_n.is_drawing:
                saw_drawing = True
            if st_n.is_lift:
                saw_lift = True

            # Verify actual tip coordinates emitted by Cairo vs Native resolver match within 0.5 px
            cairo_tip = draw_brush_strokes_progressive(scratch_ctx, strokes, norm_t, kinematics=kt_cairo)
            if st_n.tip_x is not None and st_n.tip_y is not None:
                self.assertIsNotNone(cairo_tip, f"Missing Cairo tip at norm_t={norm_t}")
                dist = math.hypot(cairo_tip[0] - st_n.tip_x, cairo_tip[1] - st_n.tip_y)
                self.assertLessEqual(dist, 0.5, f"Tip drift {dist:.3f} px > 0.5 px at norm_t={norm_t}")
            else:
                self.assertIsNone(cairo_tip, f"Unexpected Cairo tip at norm_t={norm_t}")

            mean_diff = float(np.abs(fn[:, :, :3].astype(np.float32) - fc[:, :, :3].astype(np.float32)).mean())
            self.assertLess(mean_diff, 1.0, f"Pixel parity drift {mean_diff:.3f} at norm_t={norm_t}")

        self.assertTrue(saw_drawing, "Expected at least one in-stroke sample across 41 timestamps")
        self.assertTrue(saw_lift, "Expected at least one pen-lift sample across 41 timestamps")

    def test_schedule_by_speed_budgets_kinematic_time_and_linear_fallback(self):
        strokes = build_handwriting_strokes("Hello world", x=60, y=100, size=30, color=INK)
        kt_kin = compile_stroke_kinematics(strokes, timing="kinematic")
        kt_lin = compile_stroke_kinematics(strokes, timing="linear")

        self.assertAlmostEqual(kt_lin.total_time, _strokes_total_px(strokes), places=4)
        self.assertGreater(kt_kin.total_time, kt_lin.total_time)

        _, dur_kin = schedule_by_speed([("strokes", strokes)], glyph_px_per_sec=380.0, timing="kinematic")
        _, dur_lin = schedule_by_speed([("strokes", strokes)], glyph_px_per_sec=380.0, timing="linear")
        self.assertGreater(dur_kin, dur_lin)

        # Verify linear schedule_by_speed matches exact raw pixel budgeting
        expected_lin = max(0.08, _strokes_total_px(strokes) / 380.0) / (0.96 - 0.01)
        self.assertAlmostEqual(dur_lin, expected_lin, places=5)

    def test_linear_timing_mode_and_validation(self):
        strokes = build_handwriting_strokes("Hi", x=40, y=80, size=28, color=CRIMSON)
        kt_lin = compile_stroke_kinematics(strokes, timing="linear")
        self.assertEqual(kt_lin.total_lift_time, 0.0)
        for i in range(1, 40):
            st = kt_lin.resolve(i / 40.0)
            self.assertFalse(st.is_lift)

        paper = create_notebook_paper_native(200, 120, ruled=False)
        items = schedule_sequential([("strokes", strokes, 1.0)])
        sc_lin_nat = IncrementalWhiteboardScene(paper, items, backend="native", timing="linear")
        sc_lin_cai = IncrementalWhiteboardScene(paper, items, backend="cairo", timing="linear")
        self.assertEqual(sc_lin_nat.timing, "linear")
        self.assertEqual(sc_lin_cai.timing, "linear")

        with self.assertRaises(ValueError):
            compile_stroke_kinematics(strokes, timing="invalid")
        with self.assertRaises(ValueError):
            IncrementalWhiteboardScene(paper, items, timing="invalid")
        with self.assertRaises(ValueError):
            NativeWhiteboardScene(paper, items, timing="invalid")
        with self.assertRaises(ValueError):
            PackedStrokeBatch(strokes, timing="invalid")
        with self.assertRaises(ValueError):
            schedule_by_speed([("strokes", strokes)], timing="invalid")

    def test_edge_cases_clamping_and_no_input_mutation(self):
        # 1. Non-mutation of caller-supplied stroke dicts and raw point lists
        dict_strokes = build_handwriting_strokes("Abc", x=40, y=80, size=24, as_dicts=True)
        raw_strokes = build_handwriting_strokes("Abc", x=40, y=80, size=24, as_dicts=False)
        dict_snap = copy.deepcopy(dict_strokes)
        raw_snap = copy.deepcopy(raw_strokes)

        compile_stroke_kinematics(dict_strokes, timing="kinematic")
        compile_stroke_kinematics(raw_strokes, timing="kinematic")
        PackedStrokeBatch(dict_strokes, timing="kinematic")
        PackedStrokeBatch(raw_strokes, timing="kinematic")
        self.assertEqual(dict_strokes, dict_snap)
        self.assertEqual(raw_strokes, raw_snap)

        # 2. Empty and <2-point strokes
        kt_empty = compile_stroke_kinematics([])
        self.assertEqual(kt_empty.num_strokes, 0)
        self.assertEqual(kt_empty.resolve(0.5).done_count, 0)
        self.assertFalse(kt_empty.resolve(0.5).is_drawing)

        kt_degen = compile_stroke_kinematics([[], [(5.0, 5.0)], [(10.0, 10.0), (10.0, 10.0)]])
        self.assertEqual(kt_degen.num_strokes, 1)
        st_mid = kt_degen.resolve(0.5)
        self.assertTrue(st_mid.is_drawing)
        self.assertEqual(st_mid.tip_x, 10.0)
        self.assertEqual(st_mid.tip_y, 10.0)

        # 3. 2-point straight stroke still receives smooth ease-in/ease-out
        kt_line = compile_stroke_kinematics([[(0.0, 0.0), (400.0, 0.0)]], timing="kinematic")
        samples = [kt_line.resolve(i / 40.0).tip_x for i in range(1, 40)]
        spds = [samples[i + 1] - samples[i] for i in range(len(samples) - 1)]
        self.assertGreater(spds[len(spds) // 2], spds[0] * 1.5)
        self.assertGreater(spds[len(spds) // 2], spds[-1] * 1.5)

        # 4. Huge cross-page jump is clamped to lift_max
        prof = KinematicProfile(lift_max=50.0)
        kt_jump = compile_stroke_kinematics(
            [[(0.0, 0.0), (20.0, 0.0)], [(100000.0, 100000.0), (100020.0, 100000.0)]],
            timing="kinematic",
            profile=prof,
        )
        self.assertAlmostEqual(kt_jump.total_lift_time, 50.0, places=6)


if __name__ == "__main__":
    unittest.main()
