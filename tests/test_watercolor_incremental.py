"""Parity and regression tests for incremental dirty-bbox ink compositing and banded wash."""

from __future__ import annotations

import os
import tempfile
import unittest

import cairo
import cv2
import numpy as np

from inkflow import (
    INK,
    IncrementalWhiteboardScene,
    NativeWhiteboardScene,
    TracedWatercolorArt,
    create_notebook_paper_native,
    create_notebook_paper_surface,
    schedule_sequential,
)
from inkflow.native_backend import _U64_P, _U8_P, _load_native_lib


def _make_watercolor_fixture(path: str, size: int = 320) -> None:
    """Create a deterministic ink-and-watercolor illustration with overlapping contours and washes."""
    img = np.full((size, size, 3), 248, dtype=np.uint8)
    # Colored watercolor wash fills
    cv2.circle(img, (int(size * 0.35), int(size * 0.40)), int(size * 0.22), (210, 170, 125), -1)
    cv2.circle(img, (int(size * 0.64), int(size * 0.56)), int(size * 0.23), (155, 200, 175), -1)
    cv2.ellipse(
        img,
        (int(size * 0.50), int(size * 0.68)),
        (int(size * 0.28), int(size * 0.12)),
        12,
        0,
        360,
        (170, 145, 215),
        -1,
    )
    # Dark ink outlines (overlapping strokes to verify no double-multiplication)
    cv2.circle(img, (int(size * 0.35), int(size * 0.40)), int(size * 0.22), (25, 25, 30), 4)
    cv2.circle(img, (int(size * 0.64), int(size * 0.56)), int(size * 0.23), (25, 25, 30), 4)
    cv2.ellipse(
        img,
        (int(size * 0.50), int(size * 0.68)),
        (int(size * 0.28), int(size * 0.12)),
        12,
        0,
        360,
        (25, 25, 30),
        4,
    )
    for i in range(4):
        y = int(size * (0.28 + i * 0.13))
        cv2.line(img, (int(size * 0.18), y), (int(size * 0.82), y + 18), (28, 28, 34), 3)
    cv2.imwrite(path, img)


def _baseline_compose_art(art: TracedWatercolorArt, p: float) -> np.ndarray:
    """Reference pre-optimization composition formula for TracedWatercolorArt at progress p."""
    if p < art._last_progress:
        art.reset()
    art._last_progress = p
    if p <= 0.0:
        return np.full((art.h, art.w, 3), 255, dtype=np.uint8)
    if p < 0.82:
        art._advance_ink_to((p / 0.82) * art.total_len)
        return np.where((art.reveal_mask > 0)[:, :, None], art.ink_bgr, 255).astype(np.uint8)
    if not art.finished_ink:
        art._advance_ink_to(art.total_len)
        art.reveal_mask[:, :] = 255
        art.finished_ink = True
    wash_p = min(1.0, (p - 0.82) / 0.18)
    if wash_p <= 0.0:
        return art.ink_bgr.copy()
    if wash_p >= 1.0:
        return art.wash_bgr.copy()
    sw = np.clip((wash_p * 1.18 - art.wash_order) / 0.18, 0.0, 1.0)[:, :, None]
    return (art.ink_bgr.astype(np.float32) * (1.0 - sw) + art.wash_bgr.astype(np.float32) * sw).astype(np.uint8)


class TestWatercolorIncremental(unittest.TestCase):
    def test_native_and_cairo_parity_across_phases_and_backwards_seek(self):
        lib = _load_native_lib()
        self.assertIsNotNone(lib)
        W, H = 640, 480

        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "art.png")
            _make_watercolor_fixture(img_path, size=320)

            # Sequence covering ink, transition (0.82), wash, completion (1.0), and backwards seek
            ps = [
                0.0,
                0.15,
                0.35,
                0.60,
                0.81,
                0.82,
                0.86,
                0.91,
                0.96,
                1.0,
                0.40,  # backwards seek to ink
                0.88,  # forward to wash
                0.0,   # backwards seek to start
                1.0,   # jump straight to completion
            ]

            # --- Native backend parity ---
            paper_native = create_notebook_paper_native(W, H, ruled=True)
            art_opt = TracedWatercolorArt(img_path, W / 2.0, H / 2.0, size=280)
            art_ref = TracedWatercolorArt(img_path, W / 2.0, H / 2.0, size=280)
            scene = NativeWhiteboardScene(
                paper_native,
                schedule_sequential([("art", art_opt, 1.0)], t_start=0.0, t_end=1.0),
            )

            for p in ps:
                frame_opt, _ = scene.render_frame(p)
                # Compare against baseline reference multiply-blit onto fresh paper (excluding nib sprite)
                comp_ref = np.ascontiguousarray(_baseline_compose_art(art_ref, p), dtype=np.uint8)
                expected = paper_native.copy()
                if p > 0.0:
                    dirty_dummy = np.zeros(1, dtype=np.uint64)
                    lib.inkflow_multiply_blit(
                        expected.ctypes.data_as(_U8_P),
                        W,
                        H,
                        comp_ref.ctypes.data_as(_U8_P),
                        art_ref.w,
                        art_ref.h,
                        int(art_ref.x0),
                        int(art_ref.y0),
                        dirty_dummy.ctypes.data_as(_U64_P),
                        0,
                    )

                # Compare baked_buf during ink/completion (nib sprite is only on frame_buf)
                # and frame_buf during wash (no nib sprite during wash or completion)
                if 0.0 < p < 0.82:
                    diff = np.abs(scene.baked_buf.astype(np.int16) - expected.astype(np.int16))
                    self.assertEqual(
                        int(diff.max()),
                        0,
                        f"Native ink mismatch at p={p}: max diff {int(diff.max())}",
                    )
                elif p == 0.0 or p == 0.82 or p == 1.0:
                    diff = np.abs(frame_opt.astype(np.int16) - expected.astype(np.int16))
                    self.assertEqual(
                        int(diff.max()),
                        0,
                        f"Native frame mismatch at p={p}: max diff {int(diff.max())}",
                    )
                else:
                    diff = np.abs(frame_opt.astype(np.int16) - expected.astype(np.int16))
                    self.assertLessEqual(
                        int(diff.max()),
                        1,
                        f"Native wash mismatch at p={p}: max diff {int(diff.max())}",
                    )

            # --- Cairo backend parity ---
            _, paper_cairo = create_notebook_paper_surface(W, H, ruled=True)
            art_cairo_opt = TracedWatercolorArt(img_path, W / 2.0, H / 2.0, size=280)
            art_cairo_ref = TracedWatercolorArt(img_path, W / 2.0, H / 2.0, size=280)

            for p in ps:
                buf_opt = paper_cairo.copy()
                surf_opt = cairo.ImageSurface.create_for_data(buf_opt, cairo.FORMAT_ARGB32, W, H, W * 4)
                ctx_opt = cairo.Context(surf_opt)
                art_cairo_opt.draw(ctx_opt, p, view_top=0, view_bot=H)

                comp_ref = _baseline_compose_art(art_cairo_ref, p)
                buf_ref = paper_cairo.copy()
                if p > 0.0:
                    surf_ref = cairo.ImageSurface.create_for_data(buf_ref, cairo.FORMAT_ARGB32, W, H, W * 4)
                    ctx_ref = cairo.Context(surf_ref)
                    bgra_ref = np.full((art_cairo_ref.h, art_cairo_ref.w, 4), 255, dtype=np.uint8)
                    bgra_ref[:, :, 0:3] = comp_ref
                    art_surf_ref = cairo.ImageSurface.create_for_data(
                        bgra_ref, cairo.FORMAT_ARGB32, art_cairo_ref.w, art_cairo_ref.h, art_cairo_ref.w * 4
                    )
                    ctx_ref.save()
                    ctx_ref.set_operator(cairo.OPERATOR_MULTIPLY)
                    ctx_ref.set_source_surface(art_surf_ref, art_cairo_ref.x0, art_cairo_ref.y0)
                    ctx_ref.paint()
                    ctx_ref.restore()

                diff = np.abs(buf_opt.astype(np.int16) - buf_ref.astype(np.int16))
                if p < 0.82 or p == 0.82 or p == 1.0:
                    self.assertEqual(
                        int(diff.max()),
                        0,
                        f"Cairo mismatch at p={p}: max diff {int(diff.max())}",
                    )
                else:
                    self.assertLessEqual(
                        int(diff.max()),
                        1,
                        f"Cairo wash mismatch at p={p}: max diff {int(diff.max())}",
                    )

    def test_ink_frames_mark_under_25_percent_tiles_dirty_and_skip_float32_wash_casts(self):
        W, H = 1920, 1080
        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "art_large.png")
            _make_watercolor_fixture(img_path, size=600)
            art = TracedWatercolorArt(img_path, W / 2.0, H / 2.0, size=600)

            # Precomputed wash arrays must exist right after __init__
            self.assertEqual(art._ink_f32.dtype, np.float32)
            self.assertEqual(art._wash_delta_f32.dtype, np.float32)
            self.assertEqual(art._non_ink_mask.dtype, np.bool_)

            # Verify dirty 64x64 tiles marked by incremental ink baking are < 25% of artwork tiles
            paper = create_notebook_paper_native(W, H, ruled=False)
            scene = NativeWhiteboardScene(paper, schedule_sequential([("art", art, 1.0)]))

            tiles_x = (W + 63) >> 6
            art_tx0 = max(0, int(art.x0) >> 6)
            art_tx1 = min(tiles_x - 1, (int(art.x0) + art.w - 1) >> 6)
            art_ty0 = max(0, int(art.y0) >> 6)
            art_ty1 = min(((H + 63) >> 6) - 1, (int(art.y0) + art.h - 1) >> 6)
            total_art_tiles = (art_tx1 - art_tx0 + 1) * (art_ty1 - art_ty0 + 1)
            self.assertGreater(total_art_tiles, 50)

            # Intercept inkflow_tile_restore to count dirty tiles marked during each ink frame
            dirty_ratios = []
            orig_restore = scene._lib.inkflow_tile_restore

            def counting_restore(frame_ptr, baked_ptr, w, h, dirty_ptr, num_words):
                # Count dirty bits overlapping the artwork tile range
                dirty_count = 0
                for ty in range(art_ty0, art_ty1 + 1):
                    for tx in range(art_tx0, art_tx1 + 1):
                        tid = ty * tiles_x + tx
                        word = tid >> 6
                        if word < len(scene._dirty_bits) and (int(scene._dirty_bits[word]) & (1 << (tid & 63))):
                            dirty_count += 1
                dirty_ratios.append(dirty_count / total_art_tiles)
                return orig_restore(frame_ptr, baked_ptr, w, h, dirty_ptr, num_words)

            scene._lib.inkflow_tile_restore = counting_restore
            try:
                # Render 40 progressive ink frames from p=0.02 to p=0.80
                for p in np.linspace(0.02, 0.80, 40):
                    scene.render_frame(float(p))
            finally:
                scene._lib.inkflow_tile_restore = orig_restore

            mean_ratio = float(np.mean(dirty_ratios))
            self.assertLess(
                mean_ratio,
                0.25,
                f"Expected ink frames to mark < 25% of artwork tiles dirty, got {mean_ratio * 100:.1f}%",
            )

            # Verify wash frames do NOT call full-image float32 casts on ink_bgr or wash_bgr
            class _NoCastArray(np.ndarray):
                def astype(self, *args, **kwargs):
                    raise AssertionError("Per-frame astype() cast should not be called during wash!")

            orig_ink_bgr = art.ink_bgr
            orig_wash_bgr = art.wash_bgr
            art.ink_bgr = orig_ink_bgr.view(_NoCastArray)
            art.wash_bgr = orig_wash_bgr.view(_NoCastArray)
            try:
                for p in np.linspace(0.82, 1.0, 10):
                    scene.render_frame(float(p))
            finally:
                art.ink_bgr = orig_ink_bgr
                art.wash_bgr = orig_wash_bgr


if __name__ == "__main__":
    unittest.main()
