import importlib.util
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from inkflow import (
    MAX_IMAGE_PIXELS,
    MAX_PDF_PAGES,
    MAX_PDF_RENDER_SCALE,
    MAX_PDF_TOTAL_HEIGHT,
    MAX_STAGE_HEIGHT,
    TextSpanIndex,
    WebpageCanvas,
    ingest_image,
    ingest_pdf,
)
from inkflow.cli import main as cli_main


def _make_blank_canvas(height: int = 400, width: int = 1260, **kwargs) -> WebpageCanvas:
    doc_bgra = np.full((height, width, 4), 255, dtype=np.uint8)
    return WebpageCanvas(doc_bgra, TextSpanIndex([]), **kwargs)


class _FakeBitmap:
    def __init__(self, width: int, height: int) -> None:
        self._img = Image.new("RGBA", (width, height), (255, 255, 255, 255))

    def to_pil(self) -> Image.Image:
        return self._img


class _FakePdfPage:
    def __init__(self, width: float, height: float, render_calls: list) -> None:
        self._width = width
        self._height = height
        self._render_calls = render_calls

    def get_size(self):
        return (self._width, self._height)

    def render(self, scale: float = 1.0):
        self._render_calls.append(scale)
        w = max(1, int(round(self._width * scale)))
        h = max(1, int(round(self._height * scale)))
        return _FakeBitmap(w, h)

    def get_textpage(self):
        raise RuntimeError("no text layer")


class _FakePdfDocument:
    def __init__(self, pages):
        self._pages = pages
        self.closed = False

    def __len__(self) -> int:
        return len(self._pages)

    def __getitem__(self, idx: int):
        return self._pages[idx]

    def close(self) -> None:
        self.closed = True


class TestResourceLimits(unittest.TestCase):
    def test_default_limit_constants_exported(self):
        self.assertEqual(MAX_STAGE_HEIGHT, 16_000)
        self.assertEqual(MAX_IMAGE_PIXELS, 40_000_000)
        self.assertEqual(MAX_PDF_PAGES, 25)
        self.assertEqual(MAX_PDF_TOTAL_HEIGHT, 16_000)
        self.assertGreater(MAX_PDF_RENDER_SCALE, 0.0)

    def test_resolve_target_rejects_invalid_and_out_of_bounds_rects(self):
        canvas = _make_blank_canvas()

        invalid_rects = [
            [0, 50_000_000, 10, 50_000_010],
            [0, 10, 10],  # too few
            [0, 10, 20, 30, 40],  # too many
            [0, 10, 20, math.nan],
            [0, 10, 20, math.inf],
            [0, -math.inf, 20, 30],
            [-1, 10, 20, 30],  # negative x
            [0, -5, 20, 30],  # negative y
            [0, 10, 5000, 30],  # x > canvas width
            [0, 10, 20, MAX_STAGE_HEIGHT + 1],  # y > max_stage_height
            [100, 10, 50, 30],  # x1 < x0
            [10, 100, 50, 30],  # y1 < y0
            [True, 10, 20, 30],  # bool
            ["bad", 10, 20, 30],  # non-numeric
            {"x0": 0, "y0": 0, "x1": 10, "y1": 10},  # dict
            12345,  # non-iterable
        ]
        for bad in invalid_rects:
            with self.subTest(rect=bad):
                with self.assertRaises(ValueError):
                    canvas._resolve_target(bad)  # type: ignore[arg-type]

        # Valid rect within bounds succeeds
        rects = canvas._resolve_target([10, 80, 200, 120])
        self.assertEqual(rects, [(10.0, 80.0, 200.0, 120.0)])

    def test_ensure_stage_height_enforces_max_stage_height(self):
        canvas = _make_blank_canvas(height=400, max_stage_height=2000)

        # Valid growth within limit succeeds
        canvas._ensure_stage_height(1500)
        self.assertEqual(canvas.total_h, 1500)

        # Exceeding max_stage_height raises ValueError before np.tile / np.vstack
        with mock.patch("inkflow.webpage.np.tile") as tile_spy:
            with self.assertRaises(ValueError):
                canvas._ensure_stage_height(2001)
            tile_spy.assert_not_called()

        with mock.patch("inkflow.webpage.np.tile") as tile_spy:
            with self.assertRaises(ValueError):
                canvas._ensure_stage_height(50_000_000)
            tile_spy.assert_not_called()

        # Stage height remains unchanged
        self.assertEqual(canvas.total_h, 1500)

    def test_apply_script_rejects_excessive_coordinates_with_value_error(self):
        canvas = _make_blank_canvas(height=400)
        beats = [{"action": "highlight", "phrase": [0, 50_000_000, 10, 50_000_010], "note": "x"}]
        with self.assertRaises(ValueError):
            canvas.apply_script(beats)

        # Valid script within bounds succeeds
        valid_beats = [{"action": "highlight", "phrase": [20, 100, 300, 140], "note": "Valid note"}]
        canvas.apply_script(valid_beats)
        self.assertEqual(len(canvas._beats), 1)

    def test_ingest_image_rejects_extreme_aspect_ratio_and_pixel_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            tall_path = Path(tmp) / "tall.png"
            Image.new("RGB", (1, 50_000), (255, 255, 255)).save(tall_path)

            # Must fail with ValueError before cv2.resize is ever called
            with mock.patch("inkflow.ingest.cv2.resize") as resize_spy:
                with self.assertRaises(ValueError):
                    ingest_image(tall_path, stage_w=1260, ocr=False)
                resize_spy.assert_not_called()

            # Valid image within limits succeeds
            normal_path = Path(tmp) / "normal.png"
            Image.new("RGB", (400, 300), (240, 240, 240)).save(normal_path)
            bgra, _ = ingest_image(normal_path, stage_w=1260, ocr=False)
            self.assertEqual(bgra.shape[1], 1260)
            self.assertEqual(bgra.shape[0], 945)

            # Reject when max_pixels is exceeded
            with mock.patch("inkflow.ingest.cv2.imread") as imread_spy:
                with self.assertRaises(ValueError):
                    ingest_image(normal_path, stage_w=1260, ocr=False, max_pixels=10_000)
                imread_spy.assert_not_called()

            # Trusted caller can raise max_height explicitly
            tall_ok_path = Path(tmp) / "tall_ok.png"
            Image.new("RGB", (100, 2000), (255, 255, 255)).save(tall_ok_path)
            with self.assertRaises(ValueError):
                ingest_image(tall_ok_path, stage_w=1000, ocr=False, max_height=16_000)
            bgra_override, _ = ingest_image(
                tall_ok_path,
                stage_w=1000,
                ocr=False,
                max_height=25_000,
                max_pixels=30_000_000,
            )
            self.assertEqual(bgra_override.shape, (20_000, 1000, 4))

    def test_cli_annotate_rejects_malicious_script_and_tall_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            small_png = Path(tmp) / "small.png"
            Image.new("RGB", (100, 100), (255, 255, 255)).save(small_png)
            bad_script = Path(tmp) / "script.json"
            bad_script.write_text(
                json.dumps([{"action": "highlight", "phrase": [0, 50_000_000, 10, 50_000_010], "note": "x"}]),
                encoding="utf-8",
            )
            out1 = Path(tmp) / "out1.png"
            with self.assertRaises(ValueError):
                cli_main(["annotate", str(small_png), "--script", str(bad_script), "-o", str(out1)])

            tall_png = Path(tmp) / "tall.png"
            Image.new("RGB", (1, 50_000), (255, 255, 255)).save(tall_png)
            empty_script = Path(tmp) / "empty.json"
            empty_script.write_text("[]", encoding="utf-8")
            out2 = Path(tmp) / "out2.png"
            with self.assertRaises(ValueError):
                cli_main(["annotate", str(tall_png), "--script", str(empty_script), "-o", str(out2)])

    def test_ingest_pdf_rejects_excessive_pages_scale_and_height_before_render(self):
        # 1. Excessive page count (> MAX_PDF_PAGES)
        render_calls: list = []
        fake_mod = types.ModuleType("pypdfium2")
        fake_mod.PdfDocument = lambda _p: _FakePdfDocument(  # type: ignore[attr-defined]
            [_FakePdfPage(612.0, 792.0, render_calls) for _ in range(MAX_PDF_PAGES + 1)]
        )
        with mock.patch.dict(sys.modules, {"pypdfium2": fake_mod}):
            with mock.patch("inkflow.ingest.np.full") as full_spy:
                with self.assertRaises(ValueError):
                    ingest_pdf("dummy.pdf", stage_w=1260)
                self.assertEqual(render_calls, [])
                full_spy.assert_not_called()

        # 2. Excessive cumulative height (> MAX_PDF_TOTAL_HEIGHT)
        render_calls = []
        # 12 pages of US Letter (612x792) scaled to 1260px -> ~1631px each -> ~19,792px > 16,000px
        fake_mod.PdfDocument = lambda _p: _FakePdfDocument(  # type: ignore[attr-defined]
            [_FakePdfPage(612.0, 792.0, render_calls) for _ in range(12)]
        )
        with mock.patch.dict(sys.modules, {"pypdfium2": fake_mod}):
            with mock.patch("inkflow.ingest.np.full") as full_spy:
                with self.assertRaises(ValueError):
                    ingest_pdf("dummy.pdf", stage_w=1260)
                self.assertEqual(render_calls, [])
                full_spy.assert_not_called()

        # 3. Excessive render scale (tiny page width -> huge scale)
        render_calls = []
        fake_mod.PdfDocument = lambda _p: _FakePdfDocument(  # type: ignore[attr-defined]
            [_FakePdfPage(10.0, 10.0, render_calls)]
        )
        with mock.patch.dict(sys.modules, {"pypdfium2": fake_mod}):
            with self.assertRaises(ValueError):
                ingest_pdf("dummy.pdf", stage_w=1260)
            self.assertEqual(render_calls, [])

        # 4. Valid 2-page PDF within limits succeeds
        render_calls = []
        fake_mod.PdfDocument = lambda _p: _FakePdfDocument(  # type: ignore[attr-defined]
            [_FakePdfPage(612.0, 792.0, render_calls) for _ in range(2)]
        )
        with mock.patch.dict(sys.modules, {"pypdfium2": fake_mod}):
            bgra, _ = ingest_pdf("dummy.pdf", stage_w=612, page_gap=20)
            self.assertEqual(len(render_calls), 2)
            self.assertEqual(bgra.shape, (792 * 2 + 20, 612, 4))

    @unittest.skipUnless(importlib.util.find_spec("pypdfium2") is not None, "pypdfium2 not installed")
    def test_ingest_pdf_real_pypdfium2_valid_and_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "sample.pdf"
            pages = [Image.new("RGB", (612, 792), (255, 255, 255)) for _ in range(3)]
            pages[0].save(pdf_path, save_all=True, append_images=pages[1:])

            # Valid 2-page subset succeeds
            bgra, _ = ingest_pdf(pdf_path, stage_w=612, pages=[0, 1], page_gap=10)
            self.assertEqual(bgra.shape[1], 612)
            self.assertGreater(bgra.shape[0], 1000)

            # Reject when max_pages is lower than page count
            with self.assertRaises(ValueError):
                ingest_pdf(pdf_path, stage_w=612, max_pages=2)

            # Reject when max_total_height is lower than cumulative height
            with self.assertRaises(ValueError):
                ingest_pdf(pdf_path, stage_w=612, max_total_height=1000)


if __name__ == "__main__":
    unittest.main()
