import os
import tempfile
import unittest

import cv2
import numpy as np

from inkflow import (
    INK,
    TracedWatercolorArt,
    schedule_sequential,
)
from inkflow.native_backend import (
    NativeWhiteboardScene,
    _I32_P,
    _U64_P,
    _U8_P,
    _load_native_lib,
    create_notebook_paper_native,
)
from inkflow.webpage import WebpageCanvas

INT32_MAX = 2147483647
INT32_MIN = -2147483648


class TestBlitterSafety(unittest.TestCase):
    def setUp(self):
        self.lib = _load_native_lib()
        self.assertIsNotNone(self.lib, "Native C11 library must be available for blitter tests")

    def test_inkflow_blit_sprite_extreme_and_boundary_coords(self):
        W, H = 64, 64
        sw, sh = 16, 16
        dst = np.full((H, W, 4), 200, dtype=np.uint8)
        expected = dst.copy()

        sprite = np.zeros((sh, sw, 4), dtype=np.uint8)
        sprite[:, :, 0] = 10
        sprite[:, :, 1] = 20
        sprite[:, :, 2] = 30
        sprite[:, :, 3] = 255
        row_x0 = np.zeros(sh, dtype=np.int32)
        row_x1 = np.full(sh, sw, dtype=np.int32)

        num_words = 1
        dirty = np.zeros(num_words, dtype=np.uint64)

        out_of_bounds_coords = [
            (INT32_MAX, 0),
            (0, INT32_MAX),
            (INT32_MAX, INT32_MAX),
            (INT32_MIN, 0),
            (0, INT32_MIN),
            (INT32_MIN, INT32_MIN),
            (INT32_MAX, INT32_MIN),
            (INT32_MIN, INT32_MAX),
            (2147483600, 10),
            (10, 2147483600),
            (-2147483640, 10),
            (10, -2147483640),
            (W, 0),
            (0, H),
            (-sw, 0),
            (0, -sh),
        ]

        for dx, dy in out_of_bounds_coords:
            dirty[:] = 0
            self.lib.inkflow_blit_sprite(
                dst.ctypes.data_as(_U8_P),
                W,
                H,
                sprite.ctypes.data_as(_U8_P),
                sw,
                sh,
                row_x0.ctypes.data_as(_I32_P),
                row_x1.ctypes.data_as(_I32_P),
                dx,
                dy,
                dirty.ctypes.data_as(_U64_P),
                num_words,
            )
            self.assertTrue(
                np.array_equal(dst, expected),
                f"dst modified for out-of-bounds blit at ({dx}, {dy})",
            )
            self.assertEqual(
                int(dirty[0]),
                0,
                f"dirty bit set for out-of-bounds blit at ({dx}, {dy})",
            )

        # Partially off-screen top-left overhang must clip cleanly
        dirty[:] = 0
        self.lib.inkflow_blit_sprite(
            dst.ctypes.data_as(_U8_P),
            W,
            H,
            sprite.ctypes.data_as(_U8_P),
            sw,
            sh,
            row_x0.ctypes.data_as(_I32_P),
            row_x1.ctypes.data_as(_I32_P),
            -12,
            -10,
            dirty.ctypes.data_as(_U64_P),
            num_words,
        )
        self.assertTrue(np.all(dst[:6, :4, :3] == np.array([10, 20, 30], dtype=np.uint8)))
        self.assertTrue(np.all(dst[6:, :, :] == 200))
        self.assertTrue(np.all(dst[:, 4:, :] == 200))
        self.assertNotEqual(int(dirty[0]), 0)

        # Partially off-screen bottom-right overhang must clip cleanly
        dst[:] = 200
        dirty[:] = 0
        self.lib.inkflow_blit_sprite(
            dst.ctypes.data_as(_U8_P),
            W,
            H,
            sprite.ctypes.data_as(_U8_P),
            sw,
            sh,
            row_x0.ctypes.data_as(_I32_P),
            row_x1.ctypes.data_as(_I32_P),
            W - 3,
            H - 5,
            dirty.ctypes.data_as(_U64_P),
            num_words,
        )
        self.assertTrue(np.all(dst[H - 5 :, W - 3 :, :3] == np.array([10, 20, 30], dtype=np.uint8)))
        self.assertTrue(np.all(dst[: H - 5, :, :] == 200))
        self.assertTrue(np.all(dst[:, : W - 3, :] == 200))
        self.assertNotEqual(int(dirty[0]), 0)

    def test_inkflow_multiply_blit_extreme_and_boundary_coords(self):
        W, H = 64, 64
        sw, sh = 16, 16
        dst = np.full((H, W, 4), 255, dtype=np.uint8)
        expected = dst.copy()

        src = np.zeros((sh, sw, 3), dtype=np.uint8)
        src[:, :, 0] = 100
        src[:, :, 1] = 150
        src[:, :, 2] = 200

        num_words = 1
        dirty = np.zeros(num_words, dtype=np.uint64)

        out_of_bounds_coords = [
            (INT32_MAX, 0),
            (0, INT32_MAX),
            (INT32_MAX, INT32_MAX),
            (INT32_MIN, 0),
            (0, INT32_MIN),
            (INT32_MIN, INT32_MIN),
            (INT32_MAX, INT32_MIN),
            (INT32_MIN, INT32_MAX),
            (2147483600, 10),
            (10, 2147483600),
            (-2147483640, 10),
            (10, -2147483640),
            (W, 0),
            (0, H),
            (-sw, 0),
            (0, -sh),
        ]

        for dx, dy in out_of_bounds_coords:
            dirty[:] = 0
            self.lib.inkflow_multiply_blit(
                dst.ctypes.data_as(_U8_P),
                W,
                H,
                src.ctypes.data_as(_U8_P),
                sw,
                sh,
                dx,
                dy,
                dirty.ctypes.data_as(_U64_P),
                num_words,
            )
            self.assertTrue(
                np.array_equal(dst, expected),
                f"dst modified for out-of-bounds multiply blit at ({dx}, {dy})",
            )
            self.assertEqual(
                int(dirty[0]),
                0,
                f"dirty bit set for out-of-bounds multiply blit at ({dx}, {dy})",
            )

        # Partially off-screen clip must multiply only overlapping pixels
        dirty[:] = 0
        self.lib.inkflow_multiply_blit(
            dst.ctypes.data_as(_U8_P),
            W,
            H,
            src.ctypes.data_as(_U8_P),
            sw,
            sh,
            -12,
            -10,
            dirty.ctypes.data_as(_U64_P),
            num_words,
        )
        self.assertTrue(np.all(dst[:6, :4, :3] == np.array([100, 150, 200], dtype=np.uint8)))
        self.assertTrue(np.all(dst[6:, :, :] == 255))
        self.assertTrue(np.all(dst[:, 4:, :] == 255))
        self.assertNotEqual(int(dirty[0]), 0)

    def test_inkflow_multiply_blit_rect_and_indexed_safety(self):
        W, H = 128, 128
        sw, sh = 32, 32
        dst = np.full((H, W, 4), 255, dtype=np.uint8)
        expected = dst.copy()

        src = np.full((sh, sw, 3), 255, dtype=np.uint8)
        src[4:12, 6:14] = np.array([100, 150, 200], dtype=np.uint8)
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[:, :4] = 255

        num_words = 1
        dirty = np.zeros(num_words, dtype=np.uint64)

        for dx, dy in [
            (INT32_MAX, 0),
            (0, INT32_MAX),
            (INT32_MIN, 0),
            (0, INT32_MIN),
            (2147483600, 10),
            (-2147483640, 10),
            (W, 0),
            (0, H),
            (-sw, 0),
            (0, -sh),
        ]:
            dirty[:] = 0
            self.lib.inkflow_multiply_blit_rect(
                dst.ctypes.data_as(_U8_P),
                W,
                H,
                src.ctypes.data_as(_U8_P),
                sw,
                sh,
                6,
                4,
                14,
                12,
                mask.ctypes.data_as(_U8_P),
                8,
                dx,
                dy,
                dirty.ctypes.data_as(_U64_P),
                num_words,
            )
            self.assertTrue(np.array_equal(dst, expected))
            self.assertEqual(int(dirty[0]), 0)

        # Masked sub-rect blit modifies only masked pixels and marks only touched tile dirty
        dirty[:] = 0
        self.lib.inkflow_multiply_blit_rect(
            dst.ctypes.data_as(_U8_P),
            W,
            H,
            src.ctypes.data_as(_U8_P),
            sw,
            sh,
            6,
            4,
            14,
            12,
            mask.ctypes.data_as(_U8_P),
            8,
            0,
            0,
            dirty.ctypes.data_as(_U64_P),
            num_words,
        )
        self.assertTrue(np.all(dst[4:12, 6:10, :3] == np.array([100, 150, 200], dtype=np.uint8)))
        self.assertTrue(np.all(dst[4:12, 10:14, :3] == 255))
        # Only tile (0, 0) should be dirty (bit 0)
        self.assertEqual(int(dirty[0]), 1)

        # Indexed blit safety with extreme coordinates and clipping
        dst[:] = 255
        dirty[:] = 0
        xs = np.array([0, 70, 5], dtype=np.int32)
        ys = np.array([0, 70, 5], dtype=np.int32)
        bgr = np.array([[50, 60, 70], [80, 90, 100], [255, 255, 255]], dtype=np.uint8)
        for dx, dy in [(INT32_MAX, 0), (INT32_MIN, 0), (W, H), (-100, -100)]:
            self.lib.inkflow_multiply_blit_indexed(
                dst.ctypes.data_as(_U8_P),
                W,
                H,
                xs.ctypes.data_as(_I32_P),
                ys.ctypes.data_as(_I32_P),
                bgr.ctypes.data_as(_U8_P),
                3,
                dx,
                dy,
                dirty.ctypes.data_as(_U64_P),
                num_words,
            )
            self.assertTrue(np.array_equal(dst, expected))
            self.assertEqual(int(dirty[0]), 0)

        self.lib.inkflow_multiply_blit_indexed(
            dst.ctypes.data_as(_U8_P),
            W,
            H,
            xs.ctypes.data_as(_I32_P),
            ys.ctypes.data_as(_I32_P),
            bgr.ctypes.data_as(_U8_P),
            3,
            0,
            0,
            dirty.ctypes.data_as(_U64_P),
            num_words,
        )
        self.assertTrue(np.array_equal(dst[0, 0, :3], np.array([50, 60, 70], dtype=np.uint8)))
        self.assertTrue(np.array_equal(dst[70, 70, :3], np.array([80, 90, 100], dtype=np.uint8)))
        self.assertTrue(np.array_equal(dst[5, 5, :3], np.array([255, 255, 255], dtype=np.uint8)))
        # Tile (0,0) = bit 0, Tile (1,1) = bit 3 (since tiles_x = 2) -> mask = 0b1001 = 9
        self.assertEqual(int(dirty[0]), 9)

    def test_native_scene_guards_non_finite_and_huge_tip_and_overlay_coords(self):
        paper = create_notebook_paper_native(128, 128, ruled=False)

        extreme_strokes = [
            {"pts": [(100.0, 2147483600.0), (150.0, 2147483640.0)], "color": INK, "width": 2.0},
            {"pts": [(-2147483648.0, 10.0), (-2147483600.0, 20.0)], "color": INK, "width": 2.0},
            {"pts": [(1e20, 10.0), (1e20 + 50.0, 20.0)], "color": INK, "width": 2.0},
            {"pts": [(float("nan"), 10.0), (20.0, 20.0)], "color": INK, "width": 2.0},
            {"pts": [(float("inf"), 10.0), (float("-inf"), 20.0)], "color": INK, "width": 2.0},
        ]
        sched = schedule_sequential([("strokes", [s], 1.0) for s in extreme_strokes])
        scene = NativeWhiteboardScene(paper, sched)
        for t in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
            frame, _ = scene.render_frame(t)
            self.assertEqual(frame.shape, (128, 128, 4))

        # Test _draw_art_native with extreme/non-finite overlay positions
        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "art.png")
            cv2.imwrite(img_path, np.full((16, 16, 3), 120, dtype=np.uint8))
            for x0, y0 in [
                (INT32_MAX, 10),
                (INT32_MIN, 10),
                (1e20, 10),
                (float("nan"), 10),
                (float("inf"), float("-inf")),
            ]:
                art = TracedWatercolorArt(img_path, 32, 32, size=16)
                art.x0 = x0
                art.y0 = y0
                art_sched = schedule_sequential([("art", art, 1.0)])
                art_scene = NativeWhiteboardScene(paper, art_sched)
                frame, _ = art_scene.render_frame(0.5)
                self.assertEqual(frame.shape, (128, 128, 4))
                frame_end, _ = art_scene.render_frame(1.0)
                self.assertEqual(frame_end.shape, (128, 128, 4))

    def test_webpage_canvas_rejects_out_of_range_and_non_finite_rects(self):
        canvas = WebpageCanvas.from_html("<p>test</p>", use_browser=False, backend="native")

        invalid_rects = [
            [100, 2147483600, 150, 2147483640],
            [INT32_MAX, 0, INT32_MAX, 10],
            [INT32_MIN, 0, -2147483600, 10],
            [0, float("nan"), 10, 20],
            [0, float("inf"), 10, 20],
            [float("-inf"), 0, 10, 20],
            [0, 0, 1e6 + 1.0, 10],
            [-1e6 - 1.0, 0, 10, 10],
            [10, 20, 30],
            [10, 20, 30, 40, 50],
        ]
        for rect in invalid_rects:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for rect {rect!r}"):
                canvas.apply_script([{"action": "circle", "phrase": rect}])

        # Valid numeric rect continues to work normally
        canvas.apply_script([{"action": "circle", "phrase": [20, 30, 120, 80]}])
        frames = list(canvas.iter_frames(fps=8, hold_end_s=0.0))
        self.assertGreater(len(frames), 0)
