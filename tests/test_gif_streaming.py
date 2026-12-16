import inspect
import os
import tempfile
import tracemalloc
import unittest

import numpy as np
from PIL import Image

from inkflow import (
    CRIMSON,
    HL_BLUE,
    HL_YELLOW,
    INK,
    ROYAL,
    IncrementalWhiteboardScene,
    NativeWhiteboardScene,
    NotebookCanvas,
    RoastCanvas,
    Storyboard,
    TextSpan,
    TextSpanIndex,
    Transition,
    WebpageCanvas,
    build_mathjax_strokes,
    create_notebook_paper_native,
    create_notebook_paper_surface,
    schedule_sequential,
)
from inkflow._gif import StreamingGifWriter, bgra_to_pil_rgb


def _read_gif_meta(path):
    """Return (size, n_frames, is_animated, loop, durations_ms, last_rgb_array)."""
    with Image.open(path) as im:
        size = im.size
        n_frames = im.n_frames
        is_animated = im.is_animated
        loop = im.info.get("loop")
        durations = []
        last_rgb = None
        for idx in range(n_frames):
            im.seek(idx)
            durations.append(im.info.get("duration", 0))
            if idx == n_frames - 1:
                last_rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    return size, n_frames, is_animated, loop, durations, last_rgb


def _make_sample_webpage_inputs():
    doc = np.full((520, 960, 4), 248, dtype=np.uint8)
    doc[:, :, 3] = 255
    idx = TextSpanIndex([
        TextSpan("AI", 60, 120, 100, 150),
        TextSpan("agents", 110, 120, 200, 150),
        TextSpan("speak", 210, 120, 290, 150),
        TextSpan("neuralese", 300, 120, 430, 150),
    ])
    return doc, idx


class TestStreamingGifEncoder(unittest.TestCase):
    def test_bgra_to_pil_rgb_matches_channel_swap_contiguous_and_strided(self):
        rng = np.random.default_rng(123)
        bgra = rng.integers(0, 256, size=(90, 120, 4), dtype=np.uint8)
        expected = bgra[:, :, [2, 1, 0]]

        rgb_img = bgra_to_pil_rgb(bgra)
        self.assertEqual(rgb_img.mode, "RGB")
        self.assertEqual(rgb_img.size, (120, 90))
        self.assertTrue(np.array_equal(np.asarray(rgb_img), expected))

        # Non-contiguous slice (horizontal crop)
        cropped = bgra[10:70, 15:95, :]
        self.assertFalse(cropped.flags["C_CONTIGUOUS"])
        rgb_crop = bgra_to_pil_rgb(cropped)
        self.assertTrue(np.array_equal(np.asarray(rgb_crop), cropped[:, :, [2, 1, 0]]))

    def test_consecutive_identical_frames_collapse_with_summed_duration(self):
        rng = np.random.default_rng(7)
        f0 = np.full((64, 96, 4), 240, dtype=np.uint8)
        f0[:, :, 3] = 255
        f1 = f0.copy()
        f1[16:48, 20:70, :3] = [30, 60, 190]
        f2 = f1.copy()
        f2[20:40, 30:50, :3] = [180, 40, 40]
        _ = rng

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "collapse.gif")
            with StreamingGifWriter(out, bgra_to_pil_rgb(f2), colors=32, loop=0) as w:
                # 3 identical f0 frames (50ms each -> 150ms)
                for _ in range(3):
                    w.add_bgra_frame(f0, duration_ms=50.0)
                # 4 identical f1 frames (50ms each -> 200ms)
                for _ in range(4):
                    w.add_bgra_frame(f1, duration_ms=50.0)
                # 2 identical f2 frames (50ms each -> 100ms) + 500ms hold extension -> 600ms
                for _ in range(2):
                    w.add_bgra_frame(f2, duration_ms=50.0)
                w.extend_last_frame(500.0)

            self.assertEqual(w.input_frames, 9)
            self.assertEqual(w.written_frames, 3)

            size, n_frames, is_anim, loop, durations, last_rgb = _read_gif_meta(out)
            self.assertEqual(size, (96, 64))
            self.assertEqual(n_frames, 3)
            self.assertTrue(is_anim)
            self.assertEqual(loop, 0)
            self.assertEqual(durations, [150, 200, 600])
            self.assertEqual(sum(durations), 950)
            self.assertLess(np.abs(last_rgb - f2[:, :, [2, 1, 0]].astype(np.float32)).mean(), 2.0)

    def test_edge_cases_single_frame_256_colors_and_centisecond_rounding(self):
        # 1. Single-frame GIF
        bgra = np.full((48, 64, 4), 200, dtype=np.uint8)
        bgra[:, :, 3] = 255
        with tempfile.TemporaryDirectory() as tmp:
            out_1 = os.path.join(tmp, "one.gif")
            with StreamingGifWriter(out_1, bgra_to_pil_rgb(bgra), colors=64, loop=0) as w:
                w.add_bgra_frame(bgra, duration_ms=250.0)
            size, n_frames, is_anim, loop, durations, _ = _read_gif_meta(out_1)
            self.assertEqual(size, (64, 48))
            self.assertEqual(n_frames, 1)
            self.assertFalse(is_anim)
            self.assertEqual(loop, 0)
            self.assertEqual(durations, [250])

            # 2. Full 256-color palette (no unused transparency index)
            grad = np.zeros((64, 64, 4), dtype=np.uint8)
            for r in range(16):
                for c in range(16):
                    idx = r * 16 + c
                    grad[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4, 0] = idx
                    grad[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4, 1] = (idx * 3) & 0xFF
                    grad[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4, 2] = (idx * 7) & 0xFF
            grad[:, :, 3] = 255
            grad2 = grad.copy()
            grad2[8:24, 8:24, :3] = 255 - grad2[8:24, 8:24, :3]

            out_256 = os.path.join(tmp, "full256.gif")
            with StreamingGifWriter(out_256, bgra_to_pil_rgb(grad), colors=256, loop=0) as w:
                self.assertIsNone(w._transparent_idx)
                w.add_bgra_frame(grad, duration_ms=100.0)
                w.add_bgra_frame(grad2, duration_ms=100.0)
            size, n_frames, is_anim, loop, durations, last_rgb = _read_gif_meta(out_256)
            self.assertEqual(size, (64, 64))
            self.assertEqual(n_frames, 2)
            self.assertTrue(is_anim)
            self.assertEqual(loop, 0)
            self.assertEqual(durations, [100, 100])
            # Decoded second frame matches quantized grad2 exactly
            ref_p = bgra_to_pil_rgb(grad).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
            q2 = bgra_to_pil_rgb(grad2).quantize(palette=ref_p, dither=Image.Dither.NONE)
            self.assertEqual(
                np.abs(last_rgb - np.asarray(q2.convert("RGB"), dtype=np.float32)).max(),
                0.0,
            )

            # 3. Centisecond rounding drift prevention at fps=15 (66.6667 ms/frame x 30 = 2000 ms)
            out_cs = os.path.join(tmp, "cs.gif")
            base = np.full((32, 32, 4), 240, dtype=np.uint8)
            base[:, :, 3] = 255
            ref_cs = base.copy()
            ref_cs[0:4, 0:4, :3] = [10, 20, 200]
            with StreamingGifWriter(out_cs, bgra_to_pil_rgb(ref_cs), colors=16, loop=0) as w:
                for i in range(30):
                    fr = base.copy()
                    fr[i, i, :3] = [10, 20, 200]
                    w.add_bgra_frame(fr, duration_ms=1000.0 / 15.0)
            _, n_frames, _, _, durations, _ = _read_gif_meta(out_cs)
            self.assertEqual(n_frames, 30)
            self.assertAlmostEqual(sum(durations), 2000, delta=10)

    def test_native_and_cairo_scene_and_notebook_render_gif(self):
        W, H = 360, 200
        _, paper_cairo = create_notebook_paper_surface(W, H, ruled=True, seed=5)
        paper_native = create_notebook_paper_native(W, H, ruled=True, seed=5)
        eq, eq_w, _ = build_mathjax_strokes(r"\boxed{E = mc^2}", x=40, y=90, size=24, color=ROYAL)
        items = schedule_sequential([
            ("hl", (36, 102, eq_w + 10, 30, HL_YELLOW, 3), 0.4),
            ("strokes", eq, 1.2),
        ])

        sc_native = NativeWhiteboardScene(paper_native, items, W=W, H=H)
        sc_cairo = IncrementalWhiteboardScene(paper_cairo, items, W=W, H=H, backend="cairo")
        self.assertEqual(sc_cairo.backend, "cairo")

        with tempfile.TemporaryDirectory() as tmp:
            # NativeWhiteboardScene
            nat_gif = sc_native.render_gif(
                os.path.join(tmp, "native.gif"), fps=10, duration_s=1.0, hold_end_s=0.6, colors=128
            )
            size, n_frames, is_anim, loop, durations, last_rgb = _read_gif_meta(nat_gif)
            self.assertEqual(size, (W, H))
            self.assertTrue(is_anim)
            self.assertGreaterEqual(n_frames, 5)
            self.assertEqual(loop, 0)
            # 9 draw frames @ 100ms + 1 final hold frame @ 600ms = 1500ms
            self.assertAlmostEqual(sum(durations), 1500, delta=20)
            self.assertGreaterEqual(durations[-1], 600)
            sc_native.reset()
            ref_bgra, _ = sc_native.render_frame(1.0)
            self.assertLess(np.abs(last_rgb - ref_bgra[:, :, [2, 1, 0]].astype(np.float32)).mean(), 2.5)

            # IncrementalWhiteboardScene (Cairo backend)
            cairo_gif = sc_cairo.render_gif(
                os.path.join(tmp, "cairo.gif"), fps=10, duration_s=1.0, hold_end_s=0.5, colors=128
            )
            size_c, n_frames_c, is_anim_c, loop_c, durations_c, last_rgb_c = _read_gif_meta(cairo_gif)
            self.assertEqual(size_c, (W, H))
            self.assertTrue(is_anim_c)
            self.assertGreaterEqual(n_frames_c, 5)
            self.assertEqual(loop_c, 0)
            self.assertAlmostEqual(sum(durations_c), 1400, delta=20)
            self.assertGreaterEqual(durations_c[-1], 500)
            sc_cairo.reset()
            ref_c, _ = sc_cairo.render_frame(1.0)
            self.assertLess(np.abs(last_rgb_c - ref_c[:, :, [2, 1, 0]].astype(np.float32)).mean(), 2.5)

            # Error checks preserved
            with self.assertRaises(ValueError):
                sc_native.render_gif(os.path.join(tmp, "bad_n.gif"), speed=0.0)
            with self.assertRaises(ValueError):
                sc_cairo.render_gif(os.path.join(tmp, "bad_c.gif"), speed=-1.0)

            # NotebookCanvas delegation
            nb = NotebookCanvas(width=360, height=200, ruled=True, seed=3)
            nb.title("Streaming GIF", size=22)
            nb.math(r"a^2 + b^2 = c^2", size=20, highlight=HL_BLUE)
            nb_gif = nb.render_gif(os.path.join(tmp, "nb.gif"), fps=10, duration_s=0.8, hold_end_s=0.4)
            size_nb, n_frames_nb, is_anim_nb, loop_nb, durations_nb, _ = _read_gif_meta(nb_gif)
            self.assertEqual(size_nb, (360, 200))
            self.assertTrue(is_anim_nb)
            self.assertGreaterEqual(n_frames_nb, 4)
            self.assertEqual(loop_nb, 0)
            self.assertGreaterEqual(durations_nb[-1], 400)

    def test_webpage_and_roast_canvas_render_gif_folds_hold_end(self):
        doc, idx = _make_sample_webpage_inputs()
        wp = WebpageCanvas(doc, idx, aspect="16:9", sfx=False, backend="native")
        wp.highlight("AI agents", color=HL_YELLOW, note="Check this")
        wp.circle("neuralese", color=CRIMSON)

        roast = RoastCanvas(doc, idx, aspect="9:16", sfx=False, backend="native")
        roast.rage_scribble("neuralese", replacement="matrix floats")
        roast.stamp("CAP")

        with tempfile.TemporaryDirectory() as tmp:
            wp_gif = wp.render_gif(os.path.join(tmp, "wp.gif"), fps=8, hold_end_s=0.75, speed=2.0, colors=96)
            size_w, n_frames_w, is_anim_w, loop_w, dur_w, _ = _read_gif_meta(wp_gif)
            self.assertEqual(size_w, (wp.width, wp.height))
            self.assertTrue(is_anim_w)
            self.assertGreaterEqual(n_frames_w, 4)
            self.assertEqual(loop_w, 0)
            # Final frame must include the folded 750ms hold_end_s
            self.assertGreaterEqual(dur_w[-1], 750)

            roast_gif = roast.render_gif(os.path.join(tmp, "roast.gif"), fps=8, hold_end_s=0.6, speed=2.0, colors=96)
            size_r, n_frames_r, is_anim_r, loop_r, dur_r, _ = _read_gif_meta(roast_gif)
            self.assertEqual(size_r, (roast.width, roast.height))
            self.assertTrue(is_anim_r)
            self.assertGreaterEqual(n_frames_r, 4)
            self.assertEqual(loop_r, 0)
            self.assertGreaterEqual(dur_r[-1], 600)

            with self.assertRaises(ValueError):
                wp.render_gif(os.path.join(tmp, "bad_wp.gif"), speed=0.0)

    def test_storyboard_render_gif_collapses_holds_and_ink_hold_transition(self):
        W, H = 320, 180
        p1 = create_notebook_paper_native(W, H, ruled=False, seed=1)
        s1, _, _ = build_mathjax_strokes(r"x = 1", x=60, y=90, size=24, color=INK)
        sc1 = IncrementalWhiteboardScene(p1, schedule_sequential([("strokes", s1, 1.0)]), W=W, H=H)

        p2 = create_notebook_paper_native(W, H, ruled=False, seed=2)
        s2, _, _ = build_mathjax_strokes(r"y = 2", x=60, y=90, size=24, color=ROYAL)
        sc2 = IncrementalWhiteboardScene(p2, schedule_sequential([("strokes", s2, 1.0)]), W=W, H=H)

        story = Storyboard(width=W, height=H, fps=10)
        story.add(sc1, duration_s=0.4, hold_end_s=0.6, transition=Transition.INK_HOLD(duration_s=0.4))
        story.add(sc2, duration_s=0.4, hold_end_s=0.5)

        raw_frame_count = sum(1 for _ in story.iter_frames(fps=10))

        with tempfile.TemporaryDirectory() as tmp:
            gif_path = story.render_gif(os.path.join(tmp, "story.gif"), fps=10, colors=96)
            size, n_frames, is_anim, loop, durations, _ = _read_gif_meta(gif_path)
            self.assertEqual(size, (W, H))
            self.assertTrue(is_anim)
            self.assertEqual(loop, 0)
            # Hold frames + INK_HOLD must collapse significantly below raw_frame_count
            self.assertLess(n_frames, raw_frame_count - 5)
            # Total duration matches raw_frame_count * 100ms within centisecond precision
            self.assertAlmostEqual(sum(durations), raw_frame_count * 100, delta=20)

            # Empty storyboard raises ValueError
            empty = Storyboard(width=W, height=H, fps=10)
            with self.assertRaises(ValueError):
                empty.render_gif(os.path.join(tmp, "empty.gif"))

    def test_streaming_memory_is_bounded_o1_with_frame_count(self):
        # 640x360: each RGB frame is 691 KB, each P frame is 230 KB -> 120 buffered frames would be ~110 MiB.
        # Streaming must stay well under 25 MiB peak tracemalloc delta and stay flat from 40 -> 120 frames.
        W, H = 640, 360
        paper = create_notebook_paper_native(W, H, ruled=True, seed=11)
        eq, eq_w, _ = build_mathjax_strokes(r"\frac{\partial \phi}{\partial t} = \nabla^2 \phi", x=50, y=150, size=26, color=ROYAL)
        items = schedule_sequential([
            ("hl", (45, 165, eq_w + 10, 34, HL_YELLOW, 3), 0.4),
            ("strokes", eq, 2.0),
        ])
        scene = NativeWhiteboardScene(paper, items, W=W, H=H)

        peaks = {}
        with tempfile.TemporaryDirectory() as tmp:
            for n_sec in (2.0, 6.0):  # 40 frames vs 120 frames at 20 fps
                out = os.path.join(tmp, f"mem_{int(n_sec * 20)}.gif")
                tracemalloc.start()
                try:
                    scene.render_gif(out, fps=20, duration_s=n_sec, hold_end_s=0.2, colors=128)
                    _, peak_bytes = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                peaks[int(n_sec * 20)] = peak_bytes / (1024 * 1024)

        # Peak Python heap during 120-frame export must stay tiny (would be > 80 MiB if buffered in a list)
        self.assertLess(peaks[120], 25.0, f"Peak memory too high (O(N) buffering?): {peaks}")
        # Peak memory at 120 frames must stay flat compared to 40 frames (within 5 MiB)
        self.assertLess(abs(peaks[120] - peaks[40]), 5.0, f"Memory grew with frame count: {peaks}")

    def test_no_render_gif_uses_fancy_indexing(self):
        for cls in (NativeWhiteboardScene, IncrementalWhiteboardScene, WebpageCanvas, Storyboard):
            src = inspect.getsource(cls.render_gif)
            self.assertNotIn("[2, 1, 0]", src, f"{cls.__name__}.render_gif still uses fancy indexing")

    def test_bgra_dirty_crop_pixel_equivalence_with_add_rgb_frame(self):
        """add_bgra_frame matches add_rgb_frame across holds, strokes, 256 colors, alpha edits, and in-place buffers."""
        def _decode_all_frames(path):
            frames = []
            durations = []
            with Image.open(path) as im:
                for idx in range(im.n_frames):
                    im.seek(idx)
                    durations.append(im.info.get("duration", 0))
                    frames.append(np.asarray(im.convert("RGB"), dtype=np.uint8).copy())
            return frames, durations

        def _build_sequence(h=64, w=80):
            # Reference / base with rich colors for both 32-color and 256-color palettes
            base = np.zeros((h, w, 4), dtype=np.uint8)
            for r in range(16):
                for c in range(16):
                    idx = r * 16 + c
                    y0, y1 = r * (h // 16), (r + 1) * (h // 16)
                    x0, x1 = c * (w // 16), (c + 1) * (w // 16)
                    base[y0:y1, x0:x1, 0] = idx
                    base[y0:y1, x0:x1, 1] = (idx * 3) & 0xFF
                    base[y0:y1, x0:x1, 2] = (idx * 7) & 0xFF
            base[:, :, 3] = 255

            seq = []
            cur = base.copy()
            # 0: initial frame
            seq.append((cur.copy(), 60.0))
            # 1: exact hold frame
            seq.append((cur.copy(), 60.0))
            # 2: alpha-only edit (must collapse like BGRX)
            cur[:, :, 3] = 17
            seq.append((cur.copy(), 60.0))
            # 3: small incremental stroke + simultaneous alpha change elsewhere
            cur[10:22, 15:30, :3] = [20, 40, 220]
            cur[40:55, 50:70, 3] = 200
            seq.append((cur.copy(), 60.0))
            # 4: 1x1 single-pixel stroke
            cur[3, 5, :3] = [250, 10, 10]
            seq.append((cur.copy(), 60.0))
            # 5: overlapping stroke (tests _written_frame is not mutated when patching _pending_frame)
            cur[16:28, 20:36, :3] = [10, 210, 40]
            seq.append((cur.copy(), 60.0))
            # 6: hold after strokes
            seq.append((cur.copy(), 80.0))
            # 7: full-canvas pan (>75% dirty fallback)
            cur = np.roll(cur, shift=7, axis=0)
            seq.append((cur.copy(), 60.0))
            # 8: small stroke after full-canvas fallback
            cur[30:42, 10:25, :3] = [220, 180, 20]
            seq.append((cur.copy(), 100.0))
            return base, seq

        base, seq = _build_sequence()
        with tempfile.TemporaryDirectory() as tmp:
            for colors in (32, 256):
                ref_rgb = bgra_to_pil_rgb(base)
                rgb_path = os.path.join(tmp, f"rgb_{colors}.gif")
                bgra_path = os.path.join(tmp, f"bgra_{colors}.gif")

                with StreamingGifWriter(rgb_path, ref_rgb, colors=colors, loop=0) as w_rgb:
                    for frame, dur in seq:
                        w_rgb.add_rgb_frame(bgra_to_pil_rgb(frame), duration_ms=dur)

                # Reuse a single buffer mutated in place to verify private BGRA snapshot isolation
                shared_buf = np.empty_like(base)
                with StreamingGifWriter(bgra_path, ref_rgb, colors=colors, loop=0) as w_bgra:
                    for frame, dur in seq:
                        np.copyto(shared_buf, frame)
                        w_bgra.add_bgra_frame(shared_buf, duration_ms=dur)
                        # Clobber caller buffer immediately after add_bgra_frame returns
                        shared_buf[:, :, :3] ^= 0xFF
                    self.assertIsNotNone(w_bgra._pending_bgra)
                # close() must release _pending_bgra
                self.assertIsNone(w_bgra._pending_bgra)

                self.assertEqual(w_bgra.input_frames, w_rgb.input_frames)
                self.assertEqual(w_bgra.written_frames, w_rgb.written_frames)

                rgb_frames, rgb_durs = _decode_all_frames(rgb_path)
                bgra_frames, bgra_durs = _decode_all_frames(bgra_path)
                self.assertEqual(len(bgra_frames), len(rgb_frames))
                self.assertEqual(bgra_durs, rgb_durs)
                for idx, (f_bgra, f_rgb) in enumerate(zip(bgra_frames, rgb_frames)):
                    self.assertTrue(
                        np.array_equal(f_bgra, f_rgb),
                        f"Pixel mismatch at colors={colors}, frame={idx}",
                    )

            # Non-contiguous strided slice + palette-equivalent collapse test
            padded = np.full((80, 100, 4), 240, dtype=np.uint8)
            padded[:, :, 3] = 255
            padded[20:30, 25:45, :3] = [10, 20, 200]
            view0 = padded[10:70, 10:90, :]  # (60, 80, 4), non-contiguous
            self.assertFalse(view0.flags["C_CONTIGUOUS"])
            ref_small = bgra_to_pil_rgb(view0)

            padded1 = padded.copy()
            # Tiny 1-step change on flat background -> quantizes to same palette index with colors=2
            padded1[12:18, 12:18, 0] = 239
            view1 = padded1[10:70, 10:90, :]
            padded2 = padded1.copy()
            padded2[35:45, 40:55, :3] = [10, 20, 200]
            view2 = padded2[10:70, 10:90, :]

            rgb_nc = os.path.join(tmp, "nc_rgb.gif")
            bgra_nc = os.path.join(tmp, "nc_bgra.gif")
            with StreamingGifWriter(rgb_nc, ref_small, colors=2, loop=0) as w_rgb:
                for v in (view0, view1, view2):
                    w_rgb.add_rgb_frame(bgra_to_pil_rgb(v), duration_ms=50.0)
            with StreamingGifWriter(bgra_nc, ref_small, colors=2, loop=0) as w_bgra:
                for v in (view0, view1, view2):
                    w_bgra.add_bgra_frame(v, duration_ms=50.0)

            self.assertEqual(w_bgra.written_frames, w_rgb.written_frames)
            f_bgra, d_bgra = _decode_all_frames(bgra_nc)
            f_rgb, d_rgb = _decode_all_frames(rgb_nc)
            self.assertEqual(d_bgra, d_rgb)
            self.assertEqual(len(f_bgra), len(f_rgb))
            for a, b in zip(f_bgra, f_rgb):
                self.assertTrue(np.array_equal(a, b))

    def test_mixed_add_bgra_frame_and_add_rgb_frame_sequence(self):
        """Interleaving add_bgra_frame and add_rgb_frame on one writer matches pure add_rgb_frame output."""
        def _decode_all_frames(path):
            frames = []
            durations = []
            with Image.open(path) as im:
                for idx in range(im.n_frames):
                    im.seek(idx)
                    durations.append(im.info.get("duration", 0))
                    frames.append(np.asarray(im.convert("RGB"), dtype=np.uint8).copy())
            return frames, durations

        f0 = np.full((64, 80, 4), 245, dtype=np.uint8)
        f0[:, :, 3] = 255
        f1 = f0.copy()
        f1[10:25, 12:32, :3] = [20, 40, 200]
        f2 = f1.copy()
        f2[30:45, 40:60, :3] = [190, 30, 30]
        f3 = f2.copy()  # hold after RGB frame
        f4 = f3.copy()
        f4[48:58, 15:35, :3] = [30, 170, 50]

        ref_rgb = bgra_to_pil_rgb(f4)
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = os.path.join(tmp, "pure_rgb.gif")
            mix_path = os.path.join(tmp, "mixed.gif")

            with StreamingGifWriter(ref_path, ref_rgb, colors=32, loop=0) as w_ref:
                for fr in (f0, f1, f2, f3, f4):
                    w_ref.add_rgb_frame(bgra_to_pil_rgb(fr), duration_ms=50.0)

            with StreamingGifWriter(mix_path, ref_rgb, colors=32, loop=0) as w_mix:
                w_mix.add_bgra_frame(f0, duration_ms=50.0)
                self.assertIsNotNone(w_mix._pending_bgra)
                w_mix.add_bgra_frame(f1, duration_ms=50.0)
                # Direct add_rgb_frame must clear _pending_bgra
                w_mix.add_rgb_frame(bgra_to_pil_rgb(f2), duration_ms=50.0)
                self.assertIsNone(w_mix._pending_bgra)
                # Next add_bgra_frame must refresh snapshot cleanly even if identical to f2
                w_mix.add_bgra_frame(f3, duration_ms=50.0)
                self.assertIsNotNone(w_mix._pending_bgra)
                # Subsequent stroke uses refreshed snapshot
                w_mix.add_bgra_frame(f4, duration_ms=50.0)

            self.assertEqual(w_mix.input_frames, w_ref.input_frames)
            self.assertEqual(w_mix.written_frames, w_ref.written_frames)
            f_mix, d_mix = _decode_all_frames(mix_path)
            f_ref, d_ref = _decode_all_frames(ref_path)
            self.assertEqual(d_mix, d_ref)
            self.assertEqual(len(f_mix), len(f_ref))
            for a, b in zip(f_mix, f_ref):
                self.assertTrue(np.array_equal(a, b))

    def test_hold_and_small_stroke_skip_full_frame_quantize(self):
        """Regression test: hold frames skip quantize completely and small strokes quantize only the dirty crop."""
        h, w = 240, 320
        base = np.full((h, w, 4), 240, dtype=np.uint8)
        base[:, :, 3] = 255
        stroke = base.copy()
        stroke[100:130, 120:160, :3] = [15, 45, 210]
        alpha_only = stroke.copy()
        alpha_only[:, :, 3] = 64

        ref_rgb = bgra_to_pil_rgb(stroke)
        quantize_sizes = []
        orig_quantize = Image.Image.quantize

        def spy_quantize(self_img, *args, **kwargs):
            quantize_sizes.append(self_img.size)
            return orig_quantize(self_img, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "spy.gif")
            with StreamingGifWriter(out, ref_rgb, colors=32, loop=0) as writer:
                Image.Image.quantize = spy_quantize
                try:
                    # 1. First frame: must quantize full canvas
                    writer.add_bgra_frame(base, duration_ms=50.0)
                    self.assertEqual(quantize_sizes, [(w, h)])

                    # 2. Hold frames: must NOT call quantize at all
                    quantize_sizes.clear()
                    writer.add_bgra_frame(base, duration_ms=50.0)
                    writer.add_bgra_frame(base, duration_ms=50.0)
                    self.assertEqual(quantize_sizes, [])

                    # 3. Small 40x30 stroke: must quantize only the 40x30 dirty crop
                    quantize_sizes.clear()
                    writer.add_bgra_frame(stroke, duration_ms=50.0)
                    self.assertEqual(quantize_sizes, [(40, 30)])

                    # 4. Alpha-only change: must NOT call quantize at all
                    quantize_sizes.clear()
                    writer.add_bgra_frame(alpha_only, duration_ms=50.0)
                    self.assertEqual(quantize_sizes, [])
                finally:
                    Image.Image.quantize = orig_quantize

            # Also verify _abort releases _pending_bgra immediately
            abort_out = os.path.join(tmp, "abort.gif")
            writer_abort = StreamingGifWriter(abort_out, ref_rgb, colors=32, loop=0)
            writer_abort.add_bgra_frame(base, duration_ms=50.0)
            self.assertIsNotNone(writer_abort._pending_bgra)
            writer_abort._abort()
            self.assertIsNone(writer_abort._pending_bgra)
            with self.assertRaises(ValueError):
                writer_abort.add_bgra_frame(base, duration_ms=50.0)



if __name__ == "__main__":
    unittest.main()
