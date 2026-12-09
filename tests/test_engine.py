import os
import tempfile
import unittest
import cv2
import numpy as np

from inkflow import (
    INK,
    CRIMSON,
    ROYAL,
    TEAL,
    HL_YELLOW,
    HL_BLUE,
    build_handwriting_strokes,
    build_mathjax_strokes,
    measure_mathjax_width,
    schedule_sequential,
    curved_arrow_strokes,
    lone_pair_strokes,
    hand_box_strokes,
    hand_underline_strokes,
    hand_line_stroke,
    hand_polygon_ring_strokes,
    create_notebook_paper_surface,
    TracedWatercolorArt,
    IncrementalWhiteboardScene,
)


class TestInkFlowEngine(unittest.TestCase):
    def test_mathjax_parse_and_exact_width_parity(self):
        cases = [
            r"\anchor{c1}{CH_3}-C\updouble{O}^{\delta+}-H \xrightarrow[\Delta]{dil.\,NaOH} \frac{1}{2}",
            r"\boxed{CH_2^--CHO}",
            r"\color{royal}{E = mc^2} + \frac{\alpha + \beta}{\Delta x}",
            r"\int_{-\infty}^{\infty} e^{-x^2}\,dx = \frac{\pi}{1}",
            r"A \xrightleftharpoons[k_{-1}]{k_1} B",
        ]
        for expr in cases:
            strokes, width, anchors = build_mathjax_strokes(expr, x=100, y=200, size=32)
            measured = measure_mathjax_width(expr, size=32)
            self.assertGreater(len(strokes), 5)
            self.assertGreater(width, 0)
            self.assertAlmostEqual(width, measured, places=6, msg=f"Width mismatch for {expr}")

        _, _, anchors = build_mathjax_strokes(cases[0], x=100, y=200, size=32)
        self.assertIn("c1", anchors)
        self.assertEqual(len(anchors["c1"]), 6)

    def test_schedule_sequential_non_overlapping_and_clamped(self):
        items = [
            ("strokes", [], 1.0),
            ("hl", (0, 0, 10, 10, HL_YELLOW, 1), 0.5),
            ("strokes", [], 2.0),
        ]
        scheduled = schedule_sequential(items, t_start=0.02, t_end=0.95, gap=0.005)
        self.assertEqual(len(scheduled), 3)
        self.assertAlmostEqual(scheduled[0][2], 0.02, places=6)
        self.assertAlmostEqual(scheduled[-1][3], 0.95, places=6)
        for i in range(len(scheduled) - 1):
            self.assertLessEqual(scheduled[i][3], scheduled[i + 1][2] + 1e-9)

        # Many items with large gap must never overflow t_end
        many = [("strokes", [], 1.0) for _ in range(50)]
        sched_many = schedule_sequential(many, t_start=0.0, t_end=0.96, gap=0.05)
        self.assertLessEqual(sched_many[-1][3], 0.96 + 1e-9)
        for i in range(len(sched_many) - 1):
            self.assertLessEqual(sched_many[i][3], sched_many[i + 1][2] + 1e-9)

    def test_handwriting_strokes_work_directly_in_scene(self):
        _, paper = create_notebook_paper_surface(320, 180, ruled=False)
        strokes_dict = build_handwriting_strokes("Hello InkFlow!", x=20, y=60, size=24, color=ROYAL)
        strokes_raw = build_handwriting_strokes("Raw pts", x=20, y=110, size=20, as_dicts=False)
        self.assertIsInstance(strokes_dict[0], dict)
        self.assertIsInstance(strokes_raw[0], list)

        sched = schedule_sequential([
            ("strokes", strokes_dict, 1.0),
            ("strokes", strokes_raw, 1.0),
        ])
        scene = IncrementalWhiteboardScene(paper, sched)
        end_frame, _ = scene.render_frame(1.0)
        self.assertFalse(np.array_equal(paper, end_frame))

    def test_incremental_scene_renders_and_seeks_backwards(self):
        _, paper = create_notebook_paper_surface(320, 180, ruled=True)
        strokes, _, _ = build_mathjax_strokes(r"\color{crimson}{E = mc^2}", x=20, y=60, size=24, color=INK)
        scheduled = schedule_sequential([
            ("hl", (16, 72, 160, 30, HL_BLUE, 3), 0.5),
            ("strokes", strokes, 2.0),
        ])
        scene = IncrementalWhiteboardScene(paper, scheduled)

        mid_frame, drawing = scene.render_frame(0.5)
        self.assertEqual(mid_frame.shape, (180, 320, 4))
        self.assertTrue(drawing)

        end_frame, done_drawing = scene.render_frame(1.0)
        end_copy = end_frame.copy()
        self.assertFalse(done_drawing)
        self.assertFalse(np.array_equal(paper, end_copy))

        # Seeking backwards must reset baked surface cleanly
        zero_frame, z_drawing = scene.render_frame(0.0)
        self.assertFalse(z_drawing)
        self.assertTrue(np.array_equal(paper, zero_frame))
        self.assertFalse(np.array_equal(zero_frame, end_copy))

    def test_geometry_primitives(self):
        arrow = curved_arrow_strokes((10, 10), (100, 10), bend=-0.3)
        self.assertEqual(len(arrow), 2)
        lp = lone_pair_strokes(50, 50, vertical=True)
        self.assertEqual(len(lp), 2)
        box = hand_box_strokes(10, 10, 80, 60)
        self.assertEqual(len(box), 4)
        ul = hand_underline_strokes(10, 100, 50, double=True)
        self.assertEqual(len(ul), 2)
        line = hand_line_stroke((0, 0), (50, 50))
        self.assertEqual(len(line), 1)
        ring, verts = hand_polygon_ring_strokes(100, 100, 40, sides=6, double_edges=[0, 2, 4])
        self.assertEqual(len(verts), 6)
        self.assertEqual(len(ring), 9)

    def test_traced_watercolor_art_and_scene_integration(self):
        with self.assertRaises(FileNotFoundError):
            TracedWatercolorArt("/nonexistent/path/img.png", 100, 100, size=64)

        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "sketch.png")
            canvas = np.full((128, 128, 3), 245, dtype=np.uint8)
            cv2.circle(canvas, (64, 64), 36, (30, 30, 35), 3)
            cv2.imwrite(img_path, canvas)

            art = TracedWatercolorArt(img_path, 160, 90, size=100)
            _, paper = create_notebook_paper_surface(320, 180, ruled=False)
            sched = schedule_sequential([("art", art, 1.0)])
            scene = IncrementalWhiteboardScene(paper, sched)
            f_mid, _ = scene.render_frame(0.5)
            f_end, _ = scene.render_frame(1.0)
            self.assertFalse(np.array_equal(paper, f_end))
            f_back, _ = scene.render_frame(0.0)
            self.assertTrue(np.array_equal(paper, f_back))

    def test_render_gif_export(self):
        _, paper = create_notebook_paper_surface(320, 180, ruled=True)
        strokes, _, _ = build_mathjax_strokes(r"\color{teal}{a^2 + b^2 = c^2}", x=24, y=70, size=24, color=TEAL)
        sched = schedule_sequential([("strokes", strokes, 1.0)])
        scene = IncrementalWhiteboardScene(paper, sched)
        with tempfile.TemporaryDirectory() as tmp:
            gif_path = os.path.join(tmp, "out.gif")
            scene.render_gif(gif_path, fps=10, duration_s=0.6, hold_end_s=0.3)
            self.assertTrue(os.path.exists(gif_path))
            self.assertGreater(os.path.getsize(gif_path), 1000)


if __name__ == "__main__":
    unittest.main()
