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
    Anchor,
    BBox,
    build_handwriting_strokes,
    build_mathjax_strokes,
    measure_mathjax_bbox,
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
from inkflow.cli import main as cli_main


class TestInkFlowEngine(unittest.TestCase):
    def test_mathjax_parse_and_exact_width_parity(self):
        cases = [
            r"\anchor{c1}{CH_3}-C\updouble{O}^{\delta+}-H \xrightarrow[\Delta]{dil.\,NaOH} \frac{1}{2}",
            r"\boxed{CH_2^--CHO}",
            r"\boxed{\frac{\partial \phi}{\partial t} = \nabla^2 \phi}",
            r"\color{royal}{\sqrt{a^2 + b^2} = c} \pm \theta + \lambda + \mu + \omega + \Omega",
            r"\sum_{i=1}^{\infty} \frac{1}{i^2} = \frac{\pi^2}{6} \neq 0",
            r"foo\_bar \{x, y\}",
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
        anc = anchors["c1"]
        self.assertIsInstance(anc, Anchor)
        self.assertEqual(len(anc), 6)
        self.assertEqual(anc.top, anc[3])
        self.assertGreater(anc.width, 0)
        self.assertGreater(anc.height, 0)

    def test_mathjax_bbox_and_multiline_and_smart_boxed(self):
        bb_plain = measure_mathjax_bbox(r"x + y", size=30)
        bb_frac = measure_mathjax_bbox(r"\frac{a}{b}", size=30)
        bb_boxed_frac = measure_mathjax_bbox(r"\boxed{\frac{a}{b}}", size=30)
        bb_multi = measure_mathjax_bbox(r"a = 1 \\ b = 2", size=30)

        self.assertIsInstance(bb_frac, BBox)
        self.assertGreater(bb_frac.height, bb_plain.height)
        self.assertGreater(bb_boxed_frac.height, bb_frac.height)
        self.assertLess(bb_boxed_frac.top, bb_frac.top)
        self.assertGreater(bb_boxed_frac.bottom, bb_frac.bottom)
        self.assertGreater(bb_multi.height, bb_plain.height * 1.5)

    def test_wide_vertical_bonds_do_not_collide(self):
        strokes, _, _ = build_mathjax_strokes(r"C\upbond{CH_3}-C\upbond{CH_3}", x=50, y=200, size=28)
        self.assertGreater(len(strokes), 10)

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

    def test_incremental_scene_validation_panning_and_backwards_seek(self):
        with self.assertRaises(ValueError):
            IncrementalWhiteboardScene(np.zeros((100, 100, 3), dtype=np.uint8), [])
        with self.assertRaises(ValueError):
            IncrementalWhiteboardScene(np.zeros((100, 100, 4), dtype=np.float32), [])

        # Tall scrollable canvas with viewport_h
        _, tall_paper = create_notebook_paper_surface(320, 400, ruled=True)
        strokes, _, _ = build_mathjax_strokes(r"\color{crimson}{E = mc^2}", x=20, y=60, size=24, color=INK)
        scheduled = schedule_sequential([
            ("hl", (16, 72, 160, 30, HL_BLUE, 3), 0.5),
            ("strokes", strokes, 2.0),
        ])
        scene = IncrementalWhiteboardScene(tall_paper, scheduled, viewport_h=180)

        mid_frame, drawing = scene.render_frame(0.5, offset_y=20.0)
        self.assertEqual(mid_frame.shape, (180, 320, 4))
        self.assertTrue(drawing)

        end_frame, done_drawing = scene.render_frame(1.0, offset_y=0.0)
        end_copy = end_frame.copy()
        self.assertFalse(done_drawing)
        self.assertFalse(np.array_equal(tall_paper[:180], end_copy))

        # Seeking backwards must reset baked surface cleanly
        zero_frame, z_drawing = scene.render_frame(0.0, offset_y=0.0)
        self.assertFalse(z_drawing)
        self.assertTrue(np.array_equal(tall_paper[:180], zero_frame))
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

    def test_traced_watercolor_art_aspect_ratio_and_tiny_image(self):
        with self.assertRaises(FileNotFoundError):
            TracedWatercolorArt("/nonexistent/path/img.png", 100, 100, size=64)

        with tempfile.TemporaryDirectory() as tmp:
            # Non-square rectangular image (200x100 -> should preserve 2:1 aspect ratio)
            rect_path = os.path.join(tmp, "rect.png")
            canvas = np.full((100, 200, 3), 245, dtype=np.uint8)
            cv2.circle(canvas, (100, 50), 30, (30, 30, 35), 3)
            cv2.imwrite(rect_path, canvas)

            art = TracedWatercolorArt(rect_path, 160, 90, size=100)
            self.assertEqual(art.w, 100)
            self.assertEqual(art.h, 50)

            # Tiny image (< 45px) must not crash
            tiny_path = os.path.join(tmp, "tiny.png")
            cv2.imwrite(tiny_path, np.full((24, 24, 3), 240, dtype=np.uint8))
            tiny_art = TracedWatercolorArt(tiny_path, 50, 50, size=24)
            self.assertEqual((tiny_art.w, tiny_art.h), (24, 24))

            _, paper = create_notebook_paper_surface(320, 180, ruled=False)
            sched = schedule_sequential([("art", art, 1.0)])
            scene = IncrementalWhiteboardScene(paper, sched)
            scene.render_frame(0.5)
            f_end, _ = scene.render_frame(1.0)
            self.assertFalse(np.array_equal(paper, f_end))
            f_back, _ = scene.render_frame(0.0)
            self.assertTrue(np.array_equal(paper, f_back))

    def test_cli_render_png_and_gif(self):
        with tempfile.TemporaryDirectory() as tmp:
            png_path = os.path.join(tmp, "eq.png")
            gif_path = os.path.join(tmp, "eq.gif")
            rc1 = cli_main(["render", r"\boxed{\sqrt{a^2 + b^2} = c}", "-o", png_path, "--highlight", "--width", "400", "--height", "220"])
            rc2 = cli_main(["render", r"\theta + \lambda = \pi", "-o", gif_path, "--width", "320", "--height", "180", "--fps", "8", "--duration", "0.5"])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertTrue(os.path.exists(png_path) and os.path.getsize(png_path) > 1000)
            self.assertTrue(os.path.exists(gif_path) and os.path.getsize(gif_path) > 1000)



    def test_native_renderer_parity_backwards_seek_and_panning(self):
        from inkflow import (
            NativeWhiteboardScene,
            create_notebook_paper_native,
            native_available,
            HL_YELLOW,
            ROYAL,
        )

        self.assertTrue(native_available())

        W, H = 640, 360
        paper_native = create_notebook_paper_native(W, H, ruled=True, seed=42)
        self.assertEqual(paper_native.shape, (H, W, 4))
        self.assertEqual(paper_native.dtype, np.uint8)
        self.assertTrue(np.all(paper_native[:, :, 3] == 255))

        _, paper_shared = create_notebook_paper_surface(W, H, ruled=True, seed=42)
        eq, eq_w, _ = build_mathjax_strokes(
            r"\boxed{E = mc^2} + \frac{1}{2}mv^2", x=60, y=140, size=28, color=ROYAL
        )
        items = schedule_sequential([
            ("hl", (56, 154, eq_w + 12, 34, HL_YELLOW, 3), 0.5),
            ("strokes", eq, 1.5),
        ])

        sc_cairo = IncrementalWhiteboardScene(paper_shared, items, W=W, H=H, backend="cairo")
        sc_native = IncrementalWhiteboardScene(paper_shared, items, W=W, H=H, backend="native")
        self.assertEqual(sc_cairo.backend, "cairo")
        self.assertEqual(sc_native.backend, "native")

        for t in (0.45, 1.0):
            fc, dc = sc_cairo.render_frame(t)
            fn, dn = sc_native.render_frame(t)
            self.assertEqual(dc, dn)
            mean_diff = np.abs(fc[:, :, :3].astype(np.float32) - fn[:, :, :3].astype(np.float32)).mean()
            self.assertLess(mean_diff, 1.0)

        # Bit-exact backwards seek on NativeWhiteboardScene
        sc_seek = NativeWhiteboardScene(paper_shared, items, W=W, H=H)
        f_mid_fresh = sc_seek.render_frame(0.55)[0].copy()
        sc_seek.render_frame(0.95)
        f_mid_back = sc_seek.render_frame(0.55)[0].copy()
        self.assertTrue(np.array_equal(f_mid_fresh, f_mid_back))

        # Scrollable viewport_h panning + PNG/GIF export
        sc_pan = IncrementalWhiteboardScene(paper_native, items, W=W, H=H, viewport_h=200, backend="native")
        crop, _ = sc_pan.render_frame(0.8, offset_y=60.0)
        self.assertEqual(crop.shape, (200, W, 4))
        with tempfile.TemporaryDirectory() as tmp:
            out_png = sc_pan.render_png(os.path.join(tmp, "nat.png"), norm_t=1.0, offset_y=40.0)
            out_gif = sc_pan.render_gif(os.path.join(tmp, "nat.gif"), fps=8, duration_s=0.4, hold_end_s=0.1)
            self.assertTrue(out_png.exists() and out_png.stat().st_size > 1000)
            self.assertTrue(out_gif.exists() and out_gif.stat().st_size > 1000)


    def test_paper3d_all_illusions_and_cairo_native_poly_parity(self):
        import math
        from inkflow import (
            Camera25D,
            cube_mesh,
            octahedron_mesh,
            polyhedron_items,
            compass_turntable_strokes,
            horizon_surface_items,
            cyclohexane_chair_atoms_bonds,
            wedge_dash_molecule_items,
            vellum_slice_items,
            origami_popup_basis_items,
            depth_aperture_items,
            create_notebook_paper_native,
        )

        W, H = 640, 360
        _, paper = create_notebook_paper_surface(W, H, ruled=True, seed=7)

        cam_cube = Camera25D(cx=160, cy=180, scale=68, yaw_deg=34, pitch_deg=24)
        verts, faces = cube_mesh()
        cube_it = polyhedron_items(verts, faces, cam_cube)
        turn = compass_turntable_strokes(160, 235, rx=95, ry=36)

        cam_surf = Camera25D(cx=470, cy=185, scale=42, yaw_deg=28, pitch_deg=28)
        surf_it = horizon_surface_items(
            lambda x, y: math.sin(math.hypot(x, y) * 1.4) * math.exp(-0.18 * (x * x + y * y)),
            cam_surf,
            n_slices=8,
            n_samples=20,
        )

        # Combine polyhedron + horizon ribbons and verify Native vs Cairo parity
        items = schedule_sequential([("strokes", turn, 0.5)] + cube_it + surf_it)
        sc_cairo = IncrementalWhiteboardScene(paper, items, W=W, H=H, backend="cairo")
        sc_native = IncrementalWhiteboardScene(paper, items, W=W, H=H, backend="native")

        fc, _ = sc_cairo.render_frame(1.0)
        fn, _ = sc_native.render_frame(1.0)
        mean_diff = np.abs(fc[:, :, :3].astype(np.float32) - fn[:, :, :3].astype(np.float32)).mean()
        self.assertLess(mean_diff, 1.0)

        # Bit-exact backwards seek with poly masks
        f_mid = sc_native.render_frame(0.5)[0].copy()
        sc_native.render_frame(0.95)
        f_back = sc_native.render_frame(0.5)[0].copy()
        self.assertTrue(np.array_equal(f_mid, f_back))

        # Smoke test remaining paper3d compilers (octahedron, cyclohexane, vellum, origami, aperture)
        atoms, bonds = cyclohexane_chair_atoms_bonds()
        mol_it = wedge_dash_molecule_items(atoms, bonds, Camera25D(cx=160, cy=180, scale=55))
        vel_it = vellum_slice_items(Camera25D(cx=320, cy=180, scale=45))
        ori_it = origami_popup_basis_items(480, 220, size=75)
        apt_it = depth_aperture_items(320, 180, rx=80, ry=50)
        oct_v, oct_f = octahedron_mesh()
        oct_it = polyhedron_items(oct_v, oct_f, Camera25D(cx=160, cy=180, scale=55))

        paper_nat = create_notebook_paper_native(W, H, ruled=True, seed=9)
        sc_all = IncrementalWhiteboardScene(
            paper_nat,
            schedule_sequential(mol_it + vel_it + ori_it + apt_it + oct_it),
            W=W,
            H=H,
            backend="native",
        )
        f_end, _ = sc_all.render_frame(1.0)
        self.assertFalse(np.array_equal(paper_nat, f_end))


    def test_schedule_by_speed_and_render_speed_control(self):
        from inkflow import schedule_by_speed, create_notebook_paper_native

        short_s, _, _ = build_mathjax_strokes(r"a = b", x=40, y=60, size=24)
        long_s, _, _ = build_mathjax_strokes(r"a^2 + b^2 + c^2 + d^2 = e^2", x=40, y=120, size=24)

        sched_slow, dur_slow = schedule_by_speed([("strokes", short_s), ("strokes", long_s)], glyph_px_per_sec=200.0)
        sched_fast, dur_fast = schedule_by_speed([("strokes", short_s), ("strokes", long_s)], glyph_px_per_sec=600.0)
        self.assertGreater(dur_slow, dur_fast * 2.0)
        # Longer equation must receive a strictly larger time span than shorter equation
        span_short = sched_slow[0][3] - sched_slow[0][2]
        span_long = sched_slow[1][3] - sched_slow[1][2]
        self.assertGreater(span_long, span_short * 2.0)

        paper = create_notebook_paper_native(320, 180, ruled=False)
        scene = IncrementalWhiteboardScene(paper, sched_fast, W=320, H=180, backend="native")
        with self.assertRaises(ValueError):
            scene.render_gif("/tmp/bad.gif", speed=0.0)


    def test_v06_complex_latex_ast_and_exact_bbox_parity(self):
        cases = [
            r"\nabla \times \vec{E} = -\frac{\partial \vec{B}}{\partial t}",
            r"\hat{i} \times \hat{j} = \hat{k}, \quad \bar{x} + \overline{z_1 + z_2}",
            r"\dot{q} + \ddot{q} = \mathbf{F} \cdot \text{dx}",
            r"\sqrt[3]{x^2 + 1} + \sqrt[n]{a + b}",
            r"i \hbar \left( \frac{\partial \psi}{\partial t} \right) = \hat{H} \Psi",
            r"\left[ \frac{a}{b} \right] + \left\{ x \in S \mid x \notin T \right\} + \left| \frac{1}{2} \right|",
            r"R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}",
            r"M = \begin{bmatrix} \Gamma & \Lambda & \Phi \\ \gamma & \rho & \tau \end{bmatrix}",
            r"\forall x \in A \subset B, \exists y : A \cup B \cap C \propto \varepsilon \ll \gg \div",
        ]
        for expr in cases:
            strokes, w_render, _ = build_mathjax_strokes(expr, x=80, y=160, size=30)
            bb = measure_mathjax_bbox(expr, size=30)
            self.assertGreater(len(strokes), 4, msg=f"No strokes for {expr}")
            self.assertLess(abs(w_render - bb.width), 0.01, msg=f"Parity drift for {expr}: {w_render} vs {bb.width}")

        # Tall auto-delimiters must expand vertically around fractions
        bb_plain = measure_mathjax_bbox(r"x", size=30)
        bb_delim = measure_mathjax_bbox(r"\left( \frac{a}{b} \right)", size=30)
        bb_mat = measure_mathjax_bbox(r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}", size=30)
        self.assertGreater(bb_delim.height, bb_plain.height * 1.5)
        self.assertGreater(bb_mat.height, bb_plain.height * 1.8)

    def test_v06_notebook_canvas_layout_columns_autoscale_and_page_break(self):
        from inkflow import NotebookCanvas, LayoutBox

        nb = NotebookCanvas(width=640, height=360, ruled=True, seed=7)
        tbox = nb.title("InkFlow v0.6 Auto-Layout", size=34)
        self.assertIsInstance(tbox, LayoutBox)

        # Ultra-wide equation must auto-downscale so it never clips past max_w
        wide_eq = nb.math(
            r"\nabla \times \vec{E} = -\frac{\partial \vec{B}}{\partial t}, \quad \forall x \in S, \quad \sqrt[3]{x^2+y^2+z^2}",
            size=40,
            highlight=HL_YELLOW,
        )
        self.assertLessEqual(wide_eq.width, nb.max_w + 1.0)
        self.assertGreaterEqual(wide_eq.left, nb.x_start - 1.0)

        with nb.columns(2, gap=24) as (c1, c2):
            b1 = c1.text("Left column auto-wraps cleanly inside its slot.", size=18)
            b2 = c2.math(r"\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}", size=24, align="center")
        self.assertLess(b1.right, b2.left + 5.0)
        nb.arrow(wide_eq, b2, color=CRIMSON)

        # Page break must expand total_height and produce smoothstep offset_y_fn
        p2_y = nb.page_break(pan_duration_s=0.4)
        self.assertGreaterEqual(p2_y, 360.0)
        self.assertEqual(nb.page_count, 2)
        nb.title("Page 2", size=30)
        nb.math(r"E = mc^2", size=28, highlight=HL_BLUE)

        scene, rec_dur, oy_fn = nb.build_scene(glyph_px_per_sec=600.0)
        self.assertGreater(rec_dur, 0.5)
        self.assertIsNotNone(oy_fn)
        assert oy_fn is not None
        self.assertAlmostEqual(oy_fn(0.0), 0.0, places=3)
        self.assertGreater(oy_fn(1.0), 300.0)

        with tempfile.TemporaryDirectory() as tmp:
            p0 = nb.render_png(os.path.join(tmp, "p0.png"), page=0)
            p1 = nb.render_png(os.path.join(tmp, "p1.png"), page=1)
            self.assertTrue(p0.exists() and p0.stat().st_size > 1000)
            self.assertTrue(p1.exists() and p1.stat().st_size > 1000)

    def test_v06_storyboard_multi_scene_transitions_mp4_and_gif(self):
        from inkflow import NotebookCanvas, Storyboard, Transition, create_notebook_paper_native

        nb1 = NotebookCanvas(width=480, height=270, ruled=True, seed=1)
        nb1.title("Scene One", size=28)
        nb1.math(r"\vec{F} = m\ddot{x}", size=26, highlight=HL_YELLOW)

        nb2 = NotebookCanvas(width=480, height=270, ruled=True, seed=2)
        nb2.title("Scene Two", size=28)
        nb2.math(r"\left( \frac{\partial \psi}{\partial t} \right)", size=24)

        paper3 = create_notebook_paper_native(480, 270, ruled=False, seed=3)
        s3_strokes, _, _ = build_mathjax_strokes(r"\boxed{Q.E.D.}", x=140, y=110, size=32, color=ROYAL)
        sc3 = IncrementalWhiteboardScene(paper3, schedule_sequential([("strokes", s3_strokes, 1.0)]), W=480, H=270)

        story = Storyboard([
            nb1,
            Transition.PAPER_SLIDE(duration_s=0.25, direction="left"),
            nb2,
            Transition.CROSSFADE(duration_s=0.25),
            sc3,
        ], width=480, height=270, fps=12)

        # Explicitly set fast durations for quick unit test
        story.entries[0].duration_s = 0.4
        story.entries[0].hold_end_s = 0.1
        story.entries[1].duration_s = 0.4
        story.entries[1].hold_end_s = 0.1
        story.entries[2].duration_s = 0.4
        story.entries[2].hold_end_s = 0.1

        with tempfile.TemporaryDirectory() as tmp:
            import shutil
            if shutil.which("ffmpeg"):
                mp4_out = story.render_mp4(os.path.join(tmp, "story.mp4"), fps=12)
                self.assertTrue(mp4_out.exists() and mp4_out.stat().st_size > 2000)
            gif_out = story.render_gif(os.path.join(tmp, "story.gif"), fps=8)
            self.assertTrue(gif_out.exists() and gif_out.stat().st_size > 2000)


    def test_v07_doodles_stamps_and_procedural_sfx(self):
        from inkflow import (
            SFX,
            RoastAudioTrack,
            build_circle_loop_strokes,
            build_curly_brace_strokes,
            build_doodle_strokes,
            build_rage_scribble_strokes,
            build_stamp_strokes,
            build_sticky_note_items,
            build_verdict_strokes,
            synthesize_sfx,
        )

        for kind in ("skull", "dumpster_fire", "clown", "bs_meter", "eyeroll", "speech_bubble"):
            st = build_doodle_strokes(kind, cx=200, cy=200, size=120, level=0.98)
            self.assertGreater(len(st), 1, msg=f"Doodle {kind} empty")

        self.assertGreater(len(build_stamp_strokes("COOKED", 300, 300)), 8)
        self.assertGreater(len(build_rage_scribble_strokes(100, 100, 300, 130)), 2)
        self.assertEqual(len(build_circle_loop_strokes(100, 100, 260, 130)), 1)
        self.assertEqual(len(build_curly_brace_strokes(400, 100, 260)), 1)
        self.assertGreater(len(build_sticky_note_items("WHO FUNDED THIS??", 300, 300)), 1)
        self.assertGreater(len(build_verdict_strokes(False, 200, 200, label="CAP")), 2)

        track = RoastAudioTrack()
        for idx, cue in enumerate((SFX.VINE_THUD, SFX.STAMP_SLAM, SFX.RAGE_SCRATCH, SFX.HIGHLIGHT_SWISH, SFX.BS_ALARM)):
            wav = synthesize_sfx(cue)
            self.assertGreater(len(wav), 4000)
            self.assertFalse(np.isnan(wav).any())
            track.add(0.2 * idx, cue)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = track.render_wav(os.path.join(tmp, "sfx.wav"), total_duration_s=2.0)
            self.assertTrue(wav_path.exists() and wav_path.stat().st_size > 10000)

    def test_v07_webpage_canvas_and_roast_canvas_dual_aspect(self):
        import shutil
        from inkflow import WebpageCanvas, RoastCanvas, TextSpan, TextSpanIndex

        # Multi-line phrase snapping check
        idx = TextSpanIndex([
            TextSpan("AI", 50, 100, 80, 124),
            TextSpan("agents", 90, 100, 160, 124),
            TextSpan("speak", 50, 140, 110, 164),
            TextSpan("neuralese", 120, 140, 220, 164),
        ])
        rects = idx.find_phrase("AI agents speak neuralese")
        self.assertEqual(len(rects), 2, "Wrapped phrase must split into 2 line rects")

        sample_html = """
        <html><body>
          <h1>AI safety cannot wait</h1>
          <p>AI is slipping beyond our control while agents speak neuralese in secret.</p>
          <p>The AI sector will not save itself without new cloud KYC rules.</p>
        </body></html>
        """

        # Track A: STEM WebpageCanvas 16:9 (PIL fallback fast path)
        stem = WebpageCanvas.from_html(sample_html, url_label="https://arxiv.org/abs/2612.0001", aspect="16:9", use_browser=False)
        stem.highlight("slipping beyond our control", note="Check empirical evidence")
        stem.margin_math("neuralese", r"\mathcal{O}(n^2) \gg \mathcal{O}(n)")
        stem.curly_brace("The AI sector", note="Policy claim")

        # Track B: RoastCanvas 9:16 Reels/Shorts mode with SFX, doodles, zoom & shake
        roast = RoastCanvas.from_html(sample_html, url_label="https://blogs.microsoft.com", aspect="9:16", use_browser=False, sfx="auto")
        roast.rage_scribble("neuralese", replacement="just matrix floats", zoom=1.25, pause_s=0.15)
        roast.doodle("bs_meter", level=0.97, label="PR SPIN")
        roast.stamp("COOKED", shake=True)

        with tempfile.TemporaryDirectory() as tmp:
            p16 = stem.render_png(os.path.join(tmp, "stem_16x9.png"), norm_t=1.0)
            p9 = roast.render_png(os.path.join(tmp, "roast_9x16.png"), norm_t=1.0)
            self.assertTrue(p16.exists() and p16.stat().st_size > 2000)
            self.assertTrue(p9.exists() and p9.stat().st_size > 2000)
            if shutil.which("ffmpeg"):
                mp4_9 = roast.render_mp4(os.path.join(tmp, "roast_9x16.mp4"), fps=10, hold_end_s=0.2, speed=2.0)
                self.assertTrue(mp4_9.exists() and mp4_9.stat().st_size > 5000)

    def test_v07_text_span_index_lookup_semantics_and_edge_cases(self):
        from inkflow import TextSpan, TextSpanIndex

        spans = [
            TextSpan("AI", 10, 100, 30, 120),
            TextSpan("agents", 40, 100, 100, 120),
            TextSpan("—", 105, 100, 115, 120),  # punctuation-only -> normalizes to ""
            TextSpan("speak", 120, 100, 170, 120),
            TextSpan("neuralese", 10, 140, 110, 160),  # wrapped onto line 2
            TextSpan("in", 120, 140, 140, 160),
            TextSpan("AI", 10, 180, 30, 200),
            TextSpan("agents", 40, 180, 100, 200),
            TextSpan("supercomputer", 110, 180, 240, 200),
            TextSpan("cloud", 10, 220, 60, 240),
            TextSpan("governance", 70, 220, 170, 240),
            TextSpan("abxd", 180, 220, 220, 240),
            TextSpan("efyh", 230, 220, 270, 240),
        ]
        idx = TextSpanIndex(spans)

        # Exact match + occurrence handling (including <= 0 and > count clamping)
        r_first = idx.find_phrase("AI agents", occurrence=1)
        r_second = idx.find_phrase("AI agents", occurrence=2)
        self.assertEqual(r_first, [(10, 100, 100, 120)])
        self.assertEqual(r_second, [(10, 180, 100, 200)])
        self.assertEqual(idx.find_phrase("AI agents", occurrence=0), r_first)
        self.assertEqual(idx.find_phrase("AI agents", occurrence=-3), r_first)
        self.assertEqual(idx.find_phrase("AI agents", occurrence=99), r_second)

        # Multi-line wrapped phrase
        r_multi = idx.find_phrase("speak neuralese")
        self.assertEqual(len(r_multi), 2)
        self.assertEqual(r_multi[0], (120, 100, 170, 120))
        self.assertEqual(r_multi[1], (10, 140, 110, 160))

        # Single-token substring match
        self.assertEqual(idx.find_phrase("computer"), [(110, 180, 240, 200)])

        # Multi-token joined substring match
        self.assertEqual(idx.find_phrase("cloud gover"), [(10, 220, 170, 240)])

        # Fuzzy typo match (every word has a typo)
        self.assertEqual(idx.find_phrase("clowd governnce"), [(10, 220, 170, 240)])

        # Fuzzy match with zero shared 3-grams (falls back to pruned scan)
        self.assertEqual(idx.find_phrase("abcd efgh"), [(180, 220, 270, 240)])

        # Offset preserves lookup results with translated coordinates and reuses index structures
        shifted = idx.offset(5.0, 56.0)
        self.assertIs(shifted._norm, idx._norm)
        self.assertIs(shifted._tok_pos, idx._tok_pos)
        self.assertIs(shifted._trigram_pos, idx._trigram_pos)
        self.assertIs(shifted._len_prefix, idx._len_prefix)
        self.assertEqual(shifted.find_phrase("AI agents", occurrence=2), [(15.0, 236.0, 105.0, 256.0)])

        # Error contracts: ValueError on empty/punctuation-only phrase, KeyError on absent phrase
        with self.assertRaises(ValueError):
            idx.find_phrase("... ---")
        with self.assertRaises(KeyError):
            idx.find_phrase("quantum banana spaceship turbo widget")

    def test_v07_text_span_index_fuzzy_timing_regression(self):
        import time
        from inkflow import TextSpan, TextSpanIndex

        vocab = [
            "neural", "network", "gradient", "descent", "optimization", "transformer",
            "attention", "mechanism", "vector", "matrix", "eigenvalue", "manifold",
            "stochastic", "regularization", "inference", "latency", "throughput",
            "compiler", "memory", "cache", "pipeline", "architecture", "benchmark",
            "protocol", "consensus", "distributed", "kernel", "scheduler", "runtime",
        ]
        n_words = 2500
        spans = []
        for i in range(n_words):
            word = vocab[(i * 7 + (i // 11)) % len(vocab)]
            if i == n_words - 40:
                word = "slipping"
            elif i == n_words - 39:
                word = "beyond"
            elif i == n_words - 38:
                word = "our"
            elif i == n_words - 37:
                word = "empirical"
            elif i == n_words - 36:
                word = "control"
            x = float((i % 15) * 60)
            y = float((i // 15) * 28)
            spans.append(TextSpan(word, x, y, x + 50.0, y + 20.0))

        idx = TextSpanIndex(spans)
        t0 = time.perf_counter()
        rects = idx.find_phrase("sliping beynd our empiricl contrl")
        elapsed_s = time.perf_counter() - t0

        self.assertGreaterEqual(len(rects), 1)
        # Baseline unindexed fuzzy scan took ~1.95s on 2,500 words; indexed + pruned should be milliseconds.
        self.assertLess(
            elapsed_s,
            0.35,
            f"5-word fuzzy lookup on 2,500 words took {elapsed_s:.3f}s (expected << 1.95s baseline)",
        )


    def test_v08_voice_bookmarks_papermap_and_story_canvas(self):
        import tempfile
        from pathlib import Path
        from inkflow import (
            PaperMap3D,
            StoryCanvas,
            VoiceProfile,
            fast_pass_mesh_items,
            horizon_surface_items,
            parse_bookmarks,
            Camera25D,
        )

        clean, marks = parse_bookmarks("Watch <bookmark mark='A'/> India <bookmark mark='B'/> rise!")
        self.assertEqual(clean, "Watch India rise!")
        self.assertEqual([m[0] for m in marks], ["A", "B"])

        # Fast-pass Paper3D mesh pacing accelerates dense wireframes
        cam = Camera25D(cx=600, cy=500, scale=90)
        raw_3d = horizon_surface_items(lambda x, z: 0.2 * (x * x + z * z), cam)
        fast_3d = fast_pass_mesh_items(raw_3d, mesh_speedup=4.0)
        self.assertEqual(len(raw_3d), len(fast_3d))
        self.assertLessEqual(sum(w for _, _, w in fast_3d), sum(w for _, _, w in raw_3d))

        # PaperMap3D + StoryCanvas with voiceover() & Active Focus Camera
        with tempfile.TemporaryDirectory() as tmp:
            story = StoryCanvas(voice="silent", active_camera=True, seed=7)
            with story.voiceover("In 1757 <bookmark mark='A'/> Bengal changed history.", mood="hype_story") as tr:
                self.assertGreater(tr.duration, 0.5)
                self.assertIn("A", tr.bookmarks)
                story.title("1757: Bengal", subtitle="InkFlow v0.8 StoryCanvas")
                story.map3d("india", cx=560, cy=560, scale=300)
                story.map_pin("india", "bengal", label="Bengal")
                story.arc_3d("india", "delhi", "bengal")
            story.popup("ship", cx=1320, cy=480, label="East India Ship")
            story.actor("scheming", cx=1580, cy=500, speech="Phase 2...")
            story.timeline([("1757", "Plassey"), ("1857", "Revolt")], x0=1060, x1=1800, y=260)
            story.wax_treaty("Treaty of 1757", subtitle="Secret Deal", cx=1420, cy=820)
            story.reveal_full(hold_s=0.4)

            png = Path(tmp) / "story.png"
            story.render_png(png, norm_t=1.0)
            self.assertTrue(png.exists() and png.stat().st_size > 20_000)

            prof = VoiceProfile(speaker_id="test", moods={"explainer": {"f0_median_hz": 125.0}})
            pjson = Path(tmp) / "prof.json"
            prof.save(pjson)
            loaded = VoiceProfile.load(pjson)
            self.assertEqual(loaded.speaker_id, "test")



    def test_v081_bundled_rex_voice_profile_and_resolver(self) -> None:
        from inkflow import VoiceClonnxService, load_builtin_voice_profile, resolve_voice_service

        prof = load_builtin_voice_profile("rex")
        self.assertEqual(prof.speaker_id, "rex")
        for mood in ("explainer", "laugh_roast", "equation_calm", "hype_story"):
            clip = prof.ref_clip_for(mood)
            self.assertIsNotNone(clip, f"Missing bundled clip for mood={mood}")
            self.assertTrue(clip.exists(), f"Bundled clip does not exist: {clip}")
            self.assertGreater(clip.stat().st_size, 500_000)

        svc = VoiceClonnxService()
        self.assertEqual(svc.profile.speaker_id, "rex")
        resolved = resolve_voice_service("rex")
        self.assertIsInstance(resolved, VoiceClonnxService)
        self.assertEqual(resolved.profile.speaker_id, "rex")

    def test_voice_profile_path_and_identifier_validation(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from inkflow import VoiceProfile, analyze_voice_clips, load_builtin_voice_profile

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            out_dir = run_dir / "out"
            out_dir.mkdir()

            # 1. analyze_voice_clips rejects traversal/separator/invalid speaker_id and mood keys
            for bad_speaker in ("../escaped_speaker", "a/b", "a\\b", "", ".", "..", "bad\x00id"):
                with self.assertRaises(ValueError):
                    analyze_voice_clips({}, out_dir=out_dir, speaker_id=bad_speaker)
            self.assertFalse((run_dir / "escaped_speaker_voice_profile.json").exists())

            dummy_wav = run_dir / "dummy.wav"
            dummy_wav.write_bytes(b"RIFF")
            for bad_mood in ("../escaped_mood", "sub/mood", "sub\\mood", "", "..", "mood\x00x"):
                with self.assertRaises(ValueError):
                    analyze_voice_clips({bad_mood: dummy_wav}, out_dir=out_dir, speaker_id="valid_speaker")
            self.assertFalse((run_dir / "escaped_mood_24k.wav").exists())

            # Symlink inside out_dir escaping out_dir must also be rejected
            outside_json = run_dir / "outside_profile.json"
            symlink_json = out_dir / "sym_speaker_voice_profile.json"
            symlink_json.symlink_to(outside_json)
            with self.assertRaises(ValueError):
                analyze_voice_clips({}, out_dir=out_dir, speaker_id="sym_speaker")
            self.assertFalse(outside_json.exists())

            # Valid empty analyze_voice_clips still writes inside out_dir
            ok_prof = analyze_voice_clips({}, out_dir=out_dir, speaker_id="speaker_01")
            self.assertEqual(ok_prof.speaker_id, "speaker_01")
            self.assertTrue((out_dir / "speaker_01_voice_profile.json").exists())

            # 2. load_builtin_voice_profile rejects paths, traversal, separators, and NUL bytes
            canary_dir = run_dir / "canary_builtin"
            canary_dir.mkdir()
            (canary_dir / f"{canary_dir.name}_voice_profile.json").write_text(
                json.dumps({"speaker_id": "canary", "moods": {}}), encoding="utf-8"
            )
            for bad_name in (str(canary_dir), "../rex", "rex/sub", "rex\\sub", "", "..", "rex\x00"):
                with self.assertRaises(ValueError):
                    load_builtin_voice_profile(bad_name)
            with self.assertRaises(FileNotFoundError):
                load_builtin_voice_profile("nonexistent_voice_id")
            self.assertEqual(load_builtin_voice_profile("rex").speaker_id, "rex")

            # 3. VoiceProfile.ref_clip_for rejects traversal, absolute paths, and escaping symlinks
            outside_canary = run_dir / "outside_canary.wav"
            outside_canary.write_bytes(b"canary")

            prof_dir = run_dir / "custom_prof"
            prof_dir.mkdir()
            inside_clip = prof_dir / "explainer_24k.wav"
            inside_clip.write_bytes(b"ok")

            for bad_ref in ("../outside_canary.wav", "..\\outside_canary.wav", str(outside_canary), "bad\x00.wav"):
                profile_json = prof_dir / "profile.json"
                profile_json.write_text(
                    json.dumps({"speaker_id": "custom", "moods": {"explainer": {"ref_wav": bad_ref}}}),
                    encoding="utf-8",
                )
                loaded = VoiceProfile.load(profile_json)
                with self.assertRaises(ValueError):
                    loaded.ref_clip_for("explainer")

            # Symlink inside prof_dir pointing to outside_canary must be rejected
            escaping_link = prof_dir / "escaped_link.wav"
            escaping_link.symlink_to(outside_canary)
            profile_json = prof_dir / "profile_sym.json"
            profile_json.write_text(
                json.dumps({"speaker_id": "custom", "moods": {"explainer": {"ref_wav": "escaped_link.wav"}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                VoiceProfile.load(profile_json).ref_clip_for("explainer")

            # Valid custom relative clip inside base_dir works
            profile_json = prof_dir / "profile_ok.json"
            profile_json.write_text(
                json.dumps({"speaker_id": "custom", "moods": {"explainer": {"clean_ref_wav": "explainer_24k.wav"}}}),
                encoding="utf-8",
            )
            resolved_clip = VoiceProfile.load(profile_json).ref_clip_for("explainer")
            self.assertEqual(resolved_clip, inside_clip.resolve())

            # In-memory VoiceProfile without base_dir never returns untrusted paths
            unanchored = VoiceProfile(
                speaker_id="mem",
                moods={"explainer": {"ref_wav": str(outside_canary)}},
                base_dir=None,
            )
            self.assertIsNone(unanchored.ref_clip_for("explainer"))

    def test_native_lib_private_tempdir_fallback_and_dir_safety(self) -> None:
        import shutil
        import stat
        from pathlib import Path
        from unittest import mock
        import inkflow.native_backend as nb

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # POSIX directory safety validation checks
            if os.name == "posix":
                safe_700 = tmp_path / "safe_700"
                safe_700.mkdir(mode=0o700)
                os.chmod(safe_700, 0o700)
                self.assertTrue(nb._is_safe_lib_dir(safe_700))

                safe_755 = tmp_path / "safe_755"
                safe_755.mkdir(mode=0o755)
                os.chmod(safe_755, 0o755)
                self.assertTrue(nb._is_safe_lib_dir(safe_755))

                world_writable = tmp_path / "world_writable"
                world_writable.mkdir()
                os.chmod(world_writable, 0o777)
                self.assertFalse(nb._is_safe_lib_dir(world_writable))

                group_writable = tmp_path / "group_writable"
                group_writable.mkdir()
                os.chmod(group_writable, 0o775)
                self.assertFalse(nb._is_safe_lib_dir(group_writable))

                symlink_dir = tmp_path / "symlink_dir"
                symlink_dir.symlink_to(safe_700)
                self.assertFalse(nb._is_safe_lib_dir(symlink_dir))

            # Fallback test: read-only _native and INKFLOW_CACHE_DIR + pre-created 0777 $TMPDIR/inkflow_native
            ro_native = tmp_path / "ro_native"
            ro_cache = tmp_path / "ro_cache"
            fake_tmpdir = tmp_path / "tmpdir"
            shared_tmp_native = fake_tmpdir / "inkflow_native"
            ro_native.mkdir()
            ro_cache.mkdir()
            shared_tmp_native.mkdir(parents=True)
            if os.name == "posix":
                os.chmod(ro_native, 0o555)
                os.chmod(ro_cache, 0o555)
                os.chmod(shared_tmp_native, 0o777)

            orig_handle = nb._LIB_HANDLE
            orig_tried = nb._LIB_TRIED
            orig_error = nb._LIB_ERROR
            orig_temp_dir = nb._TEMP_LIB_DIR
            orig_native_dir = nb._NATIVE_DIR
            orig_tempdir_cache = tempfile.tempdir
            created_temp_dir = None
            try:
                nb._LIB_HANDLE = None
                nb._LIB_TRIED = False
                nb._LIB_ERROR = None
                nb._TEMP_LIB_DIR = None
                nb._NATIVE_DIR = ro_native
                tempfile.tempdir = None

                with mock.patch.dict(
                    os.environ,
                    {"INKFLOW_CACHE_DIR": str(ro_cache), "TMPDIR": str(fake_tmpdir)},
                ):
                    self.assertTrue(nb.native_available())
                    self.assertIsNotNone(nb._LIB_HANDLE)
                    loaded = Path(nb._LIB_HANDLE._name).resolve()
                    created_temp_dir = loaded.parent
                    self.assertNotEqual(loaded.parent, shared_tmp_native.resolve())
                    self.assertTrue(loaded.parent.name.startswith("inkflow_native_"))
                    if os.name == "posix":
                        self.assertEqual(stat.S_IMODE(loaded.parent.stat().st_mode), 0o700)

                # If mkdtemp fails when all candidates are unwritable, _load_native_lib returns None
                nb._LIB_HANDLE = None
                nb._LIB_TRIED = False
                nb._LIB_ERROR = None
                with mock.patch.dict(os.environ, {"INKFLOW_CACHE_DIR": str(ro_cache)}):
                    with mock.patch.object(tempfile, "mkdtemp", side_effect=OSError("disk full")):
                        self.assertIsNone(nb._load_native_lib())
            finally:
                nb._LIB_HANDLE = orig_handle
                nb._LIB_TRIED = orig_tried
                nb._LIB_ERROR = orig_error
                nb._TEMP_LIB_DIR = orig_temp_dir
                nb._NATIVE_DIR = orig_native_dir
                tempfile.tempdir = orig_tempdir_cache
                if os.name == "posix":
                    os.chmod(ro_native, 0o755)
                    os.chmod(ro_cache, 0o755)
                if created_temp_dir is not None and created_temp_dir.exists():
                    shutil.rmtree(created_temp_dir, ignore_errors=True)

    def test_mathjax_nesting_depth_limit_and_cli_error_handling(self) -> None:
        import contextlib
        import io
        from inkflow.mathjax import (
            MAX_MATHJAX_DEPTH,
            _is_xheight_only,
            _measure_bbox,
            _parse_mathjax,
        )

        # Normal nested expression under limit renders and measures identically
        normal_expr = (
            r"\left(\frac{\sqrt[3]{x^{2^{3}} + y_{1_{2}}}}"
            r"{\begin{pmatrix} a & \frac{b}{c} \\ d & e \end{pmatrix}}\right)"
        )
        bb = measure_mathjax_bbox(normal_expr, size=28)
        strokes, width, _ = build_mathjax_strokes(normal_expr, x=10, y=20, size=28)
        self.assertGreater(len(strokes), 5)
        self.assertAlmostEqual(width, bb.width, places=4)

        # Exact boundary: MAX_MATHJAX_DEPTH succeeds, MAX_MATHJAX_DEPTH + 1 fails
        at_limit = "{" * MAX_MATHJAX_DEPTH + "x" + "}" * MAX_MATHJAX_DEPTH
        bb_limit = measure_mathjax_bbox(at_limit, size=24)
        self.assertGreater(bb_limit.width, 0)
        strokes_limit, w_limit, _ = build_mathjax_strokes(at_limit, x=0, y=0, size=24)
        self.assertGreater(len(strokes_limit), 0)
        self.assertAlmostEqual(w_limit, bb_limit.width, places=6)

        over_limit = "{" * (MAX_MATHJAX_DEPTH + 1) + "x" + "}" * (MAX_MATHJAX_DEPTH + 1)
        with self.assertRaises(ValueError):
            measure_mathjax_bbox(over_limit)
        with self.assertRaises(ValueError):
            measure_mathjax_width(over_limit)
        with self.assertRaises(ValueError):
            build_mathjax_strokes(over_limit, x=0, y=0)

        # Deeply nested braces (1200) and unbalanced inputs must raise ValueError, not RecursionError
        deep_braces = "{" * 1200 + "x" + "}" * 1200
        unbalanced_braces = "{" * 1200
        unbalanced_brackets = r"\sqrt" + "[" * 1200 + "x"
        for bad_expr in (deep_braces, unbalanced_braces, unbalanced_brackets):
            with self.assertRaises(ValueError):
                measure_mathjax_bbox(bad_expr)
            with self.assertRaises(ValueError):
                build_mathjax_strokes(bad_expr, x=0, y=0)

        # Mixed nesting across {...}, \frac, \sqrt, \left...\right, pmatrix, and chained ^/_ scripts
        mixed = "x"
        for i in range(MAX_MATHJAX_DEPTH + 2):
            kind = i % 6
            if kind == 0:
                mixed = "{" + mixed + "}"
            elif kind == 1:
                mixed = rf"\frac{{{mixed}}}{{1}}"
            elif kind == 2:
                mixed = rf"\sqrt{{{mixed}}}"
            elif kind == 3:
                mixed = rf"\left({mixed}\right)"
            elif kind == 4:
                mixed = rf"\begin{{pmatrix}}{mixed}\end{{pmatrix}}"
            else:
                mixed = rf"a^{{{mixed}}}" if i % 2 else rf"a_{{{mixed}}}"
        with self.assertRaises(ValueError):
            _parse_mathjax(mixed)

        # Excessive \left...\right, \begin{pmatrix}...\end{pmatrix}, and chained scripts
        deep_left = r"\left(" * (MAX_MATHJAX_DEPTH + 2) + "x" + r"\right)" * (MAX_MATHJAX_DEPTH + 2)
        deep_mat = (
            r"\begin{pmatrix}" * (MAX_MATHJAX_DEPTH + 2)
            + "x"
            + r"\end{pmatrix}" * (MAX_MATHJAX_DEPTH + 2)
        )
        deep_scripts = "a^{" * (MAX_MATHJAX_DEPTH + 2) + "x" + "}" * (MAX_MATHJAX_DEPTH + 2)
        for bad_expr in (deep_left, deep_mat, deep_scripts):
            with self.assertRaises(ValueError):
                measure_mathjax_bbox(bad_expr)

        # Defensive AST traversal checks on manually constructed deep ASTs
        deep_ast = [("char", "x")]
        for _ in range(MAX_MATHJAX_DEPTH + 1):
            deep_ast = [("group", deep_ast)]
        with self.assertRaises(ValueError):
            _measure_bbox(deep_ast, 24.0)
        with self.assertRaises(ValueError):
            _is_xheight_only(deep_ast)

        # CLI render catches ValueError cleanly, prints to stderr, returns non-zero, and writes no file
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "should_not_exist.png")
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc = cli_main(["render", deep_braces, "-o", out_path])
            self.assertNotEqual(rc, 0)
            self.assertIn("nesting depth", stderr_buf.getvalue().lower())
            self.assertFalse(os.path.exists(out_path))

    def test_mp4_stream_helper_zero_copy_and_teardown(self) -> None:
        import io
        from unittest import mock
        from inkflow._mp4_stream import stream_bgra_to_mp4, write_bgra_frame

        # C-contiguous frame is written directly as a memoryview without copying
        frame = np.arange(4 * 6 * 4, dtype=np.uint8).reshape(4, 6, 4)
        seen_types = []

        class RecordingStream:
            def __init__(self) -> None:
                self.chunks: list[bytes] = []

            def write(self, data) -> int:
                seen_types.append(type(data))
                self.chunks.append(bytes(data))
                return len(data)

        stream = RecordingStream()
        write_bgra_frame(stream, frame)
        self.assertEqual(seen_types, [memoryview])
        self.assertEqual(b"".join(stream.chunks), frame.tobytes())

        # Non-contiguous slice falls back to np.ascontiguousarray and writes exact bytes
        non_contig = frame[:, ::2, :]
        self.assertFalse(non_contig.flags.c_contiguous)
        stream2 = RecordingStream()
        write_bgra_frame(stream2, non_contig)
        self.assertEqual(b"".join(stream2.chunks), np.ascontiguousarray(non_contig).tobytes())

        # Teardown closes stdin & stderr, waits, and raises RuntimeError on non-zero rc
        class StubPipe(io.BytesIO):
            def __init__(self, initial: bytes = b"") -> None:
                super().__init__(initial)
                self.was_closed = False

            def close(self) -> None:
                self.was_closed = True
                super().close()

        class StubProc:
            def __init__(self, rc: int = 0, stderr_data: bytes = b"") -> None:
                self.stdin = StubPipe()
                self.stderr = StubPipe(stderr_data)
                self.rc = rc
                self.waited = False

            def wait(self) -> int:
                self.waited = True
                return self.rc

        proc_err = StubProc(rc=2, stderr_data=b"bad codec")
        with mock.patch("subprocess.Popen", return_value=proc_err):
            with self.assertRaises(RuntimeError) as ctx:
                stream_bgra_to_mp4(["ffmpeg"], [frame])
        self.assertIn("ffmpeg exited with code 2: bad codec", str(ctx.exception))
        self.assertTrue(proc_err.stdin.was_closed)
        self.assertTrue(proc_err.stderr.was_closed)
        self.assertTrue(proc_err.waited)

        # Exception inside frame iterator still tears down stdin, stderr, and waits
        proc_exc = StubProc(rc=0)

        def failing_frames():
            yield frame
            raise ValueError("boom")

        with mock.patch("subprocess.Popen", return_value=proc_exc):
            with self.assertRaises(ValueError):
                stream_bgra_to_mp4(["ffmpeg"], failing_frames())
        self.assertTrue(proc_exc.stdin.was_closed)
        self.assertTrue(proc_exc.stderr.was_closed)
        self.assertTrue(proc_exc.waited)

    def test_single_compile_handoff_in_render_mp4(self) -> None:
        import io
        import tempfile
        from pathlib import Path
        from unittest import mock
        from inkflow import NotebookCanvas, StoryCanvas, Storyboard, Transition, WebpageCanvas

        class NullProc:
            def __init__(self) -> None:
                self.stdin = self
                self.stderr = io.BytesIO(b"")

            def write(self, data) -> int:
                return len(data)

            def close(self) -> None:
                pass

            def wait(self) -> int:
                return 0

        sample_html = (
            "<html><body><h1>Title</h1>"
            "<p>AI is slipping beyond our control while agents speak neuralese.</p>"
            "</body></html>"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)

            # 1. Storyboard._compile_entries runs once during render_mp4
            c1 = NotebookCanvas(width=320, height=180, seed=1)
            c1.title("Scene 1")
            c2 = NotebookCanvas(width=320, height=180, seed=2)
            c2.title("Scene 2")
            sb = Storyboard(fps=6, width=320, height=180)
            sb.add(c1, duration_s=0.4, hold_end_s=0.2, transition=Transition.CROSSFADE(0.2))
            sb.add(c2, duration_s=0.4, hold_end_s=0.2)

            with mock.patch("subprocess.Popen", side_effect=lambda *a, **kw: NullProc()):
                with mock.patch.object(sb, "_compile_entries", wraps=sb._compile_entries) as spy_sb:
                    sb.render_mp4(tmp_p / "sb.mp4", fps=6)
                    self.assertEqual(spy_sb.call_count, 1)

            # 2. WebpageCanvas._compile_timeline runs once during render_mp4
            web = WebpageCanvas.from_html(sample_html, url_label="https://example.com", aspect="16:9", use_browser=False)
            web.highlight("slipping beyond our control", note="Note")
            with mock.patch("subprocess.Popen", side_effect=lambda *a, **kw: NullProc()):
                with mock.patch.object(web, "_compile_timeline", wraps=web._compile_timeline) as spy_web:
                    web.render_mp4(tmp_p / "web.mp4", fps=6, hold_end_s=0.2, speed=2.0)
                    self.assertEqual(spy_web.call_count, 1)

            # 3. StoryCanvas._compile_timeline runs once during render_mp4
            story = StoryCanvas(voice="silent", active_camera=True, seed=7)
            story.title("1757: Bengal", subtitle="Test")
            story.reveal_full(hold_s=0.2)
            with mock.patch("subprocess.Popen", side_effect=lambda *a, **kw: NullProc()):
                with mock.patch.object(story, "_compile_timeline", wraps=story._compile_timeline) as spy_story:
                    story.render_mp4(tmp_p / "story.mp4", fps=6, hold_end_s=0.2, speed=2.0)
                    self.assertEqual(spy_story.call_count, 1)

    def test_all_five_mp4_exporters_byte_equivalent(self) -> None:
        import hashlib
        import io
        import tempfile
        from pathlib import Path
        from unittest import mock
        from inkflow import (
            INK,
            IncrementalWhiteboardScene,
            NotebookCanvas,
            RoastCanvas,
            StoryCanvas,
            Storyboard,
            Transition,
            WebpageCanvas,
            build_handwriting_strokes,
            create_notebook_paper_native,
            schedule_sequential,
        )
        from inkflow.native_backend import NativeWhiteboardScene

        class HashProc:
            def __init__(self, hasher) -> None:
                self.hasher = hasher
                self.stdin = self
                self.stderr = io.BytesIO(b"")

            def write(self, data) -> int:
                self.hasher.update(data)
                return len(data)

            def close(self) -> None:
                pass

            def wait(self) -> int:
                return 0

        def capture_sha256(fn) -> str:
            h = hashlib.sha256()
            with mock.patch("subprocess.Popen", side_effect=lambda *a, **kw: HashProc(h)):
                fn()
            return h.hexdigest()

        def hash_frames(frames) -> str:
            h = hashlib.sha256()
            for f in frames:
                h.update(np.ascontiguousarray(f).tobytes())
            return h.hexdigest()

        sample_html = (
            "<html><body><h1>AI safety cannot wait</h1>"
            "<p>AI is slipping beyond our control while agents speak neuralese in secret.</p>"
            "<p>The AI sector will not save itself without new cloud KYC rules.</p>"
            "</body></html>"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            paper_n = create_notebook_paper_native(320, 180, seed=7)
            strokes = build_handwriting_strokes("Hello", x=20, y=90, size=28, color=INK, width=2.0)
            items = schedule_sequential([("strokes", strokes, 1.0)])

            # 1. NativeWhiteboardScene (draw + hold frames)
            native_sc = NativeWhiteboardScene(paper_n, items, W=320, H=180)
            mp4_digest = capture_sha256(
                lambda: native_sc.render_mp4(tmp_p / "native.mp4", fps=6, duration_s=0.5, hold_end_s=0.5)
            )
            native_sc.reset()
            n_draw = max(2, int(round(6 * 0.5)))
            n_hold = max(0, int(round(6 * 0.5)))
            ref_h = hashlib.sha256()
            last_b = b""
            for i in range(n_draw):
                bgra, _ = native_sc.render_frame(i / (n_draw - 1))
                last_b = np.ascontiguousarray(bgra).tobytes()
                ref_h.update(last_b)
            for _ in range(n_hold):
                ref_h.update(last_b)
            self.assertEqual(mp4_digest, ref_h.hexdigest())

            # 2. IncrementalWhiteboardScene Cairo fallback (draw + hold frames)
            cairo_sc = IncrementalWhiteboardScene(paper_n, items, W=320, H=180, backend="cairo")
            cairo_digest = capture_sha256(
                lambda: cairo_sc.render_mp4(tmp_p / "cairo.mp4", fps=6, duration_s=0.5, hold_end_s=0.5)
            )
            cairo_sc.reset()
            ref_h = hashlib.sha256()
            last_b = b""
            for i in range(n_draw):
                bgra, _ = cairo_sc.render_frame(i / (n_draw - 1))
                last_b = np.ascontiguousarray(bgra).tobytes()
                ref_h.update(last_b)
            for _ in range(n_hold):
                ref_h.update(last_b)
            self.assertEqual(cairo_digest, ref_h.hexdigest())

            # 3. Storyboard with transitions and hold frames
            c1 = NotebookCanvas(width=320, height=180, seed=1)
            c1.title("Scene One")
            c2 = NotebookCanvas(width=320, height=180, seed=2)
            c2.title("Scene Two")
            sb = Storyboard(fps=6, width=320, height=180)
            sb.add(c1, duration_s=0.5, hold_end_s=0.35, transition=Transition.CROSSFADE(0.35))
            sb.add(c2, duration_s=0.5, hold_end_s=0.35)
            self.assertEqual(
                capture_sha256(lambda: sb.render_mp4(tmp_p / "sb.mp4", fps=6)),
                hash_frames(sb.iter_frames(fps=6)),
            )

            # 4a. WebpageCanvas 16:9
            web16 = WebpageCanvas.from_html(sample_html, url_label="https://example.com", aspect="16:9", use_browser=False)
            web16.highlight("slipping beyond our control", note="Check")
            self.assertEqual(
                capture_sha256(lambda: web16.render_mp4(tmp_p / "web16.mp4", fps=6, hold_end_s=0.35, speed=2.0)),
                hash_frames(web16.iter_frames(fps=6, hold_end_s=0.35, speed=2.0)),
            )

            # 4b. RoastCanvas / WebpageCanvas 9:16
            roast9 = RoastCanvas.from_html(sample_html, url_label="https://example.com", aspect="9:16", use_browser=False, sfx="auto")
            roast9.rage_scribble("neuralese", replacement="floats", zoom=1.2, pause_s=0.1)
            roast9.stamp("COOKED", shake=True)
            self.assertEqual(
                capture_sha256(lambda: roast9.render_mp4(tmp_p / "roast9.mp4", fps=6, hold_end_s=0.35, speed=2.0)),
                hash_frames(roast9.iter_frames(fps=6, hold_end_s=0.35, speed=2.0)),
            )

            # 5. StoryCanvas
            story = StoryCanvas(voice="silent", active_camera=True, seed=7)
            story.title("1757: Bengal", subtitle="Test")
            story.reveal_full(hold_s=0.3)
            self.assertEqual(
                capture_sha256(lambda: story.render_mp4(tmp_p / "story.mp4", fps=6, hold_end_s=0.35, speed=2.0)),
                hash_frames(story.iter_frames(fps=6, hold_end_s=0.35, speed=2.0)),
            )

    def test_storyboard_iter_frames_ownership_vs_render_mp4_zero_copy(self) -> None:
        import io
        import tempfile
        from pathlib import Path
        from unittest import mock
        from inkflow import NotebookCanvas, Storyboard, Transition
        import inkflow.storyboard as sb_mod

        c1 = NotebookCanvas(width=320, height=180, seed=1)
        c1.title("First")
        c2 = NotebookCanvas(width=320, height=180, seed=2)
        c2.title("Second")
        sb = Storyboard(fps=6, width=320, height=180)
        sb.add(c1, duration_s=1.0, hold_end_s=0.0, transition=Transition.CROSSFADE(0.35))
        sb.add(c2, duration_s=1.0, hold_end_s=0.0)

        # Public iter_frames yields distinct owned frame arrays for draw frames
        frames = list(sb.iter_frames(fps=6))
        self.assertGreaterEqual(len(frames), 12)
        # First scene has 6 draw frames; verify each draw frame has distinct memory
        draw_ptrs = {f.__array_interface__["data"][0] for f in frames[:6]}
        self.assertEqual(len(draw_ptrs), 6)
        # Mutating one frame must not mutate another
        before_val = int(frames[1][0, 0, 0])
        frames[0][0, 0, 0] ^= 0xFF
        self.assertEqual(int(frames[1][0, 0, 0]), before_val)

        # render_mp4 passes copy_frames=False and does not copy every draw frame
        copy_calls = 0
        orig_fit = sb_mod._fit_frame

        class CopyCountingArray(np.ndarray):
            def copy(self, order="C"):
                nonlocal copy_calls
                copy_calls += 1
                return np.ndarray.copy(self, order=order)

        def wrapped_fit(bgra, W, H):
            return orig_fit(bgra, W, H).view(CopyCountingArray)

        class NullProc:
            def __init__(self) -> None:
                self.stdin = self
                self.stderr = io.BytesIO(b"")

            def write(self, data) -> int:
                return len(data)

            def close(self) -> None:
                pass

            def wait(self) -> int:
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("subprocess.Popen", side_effect=lambda *a, **kw: NullProc()):
                with mock.patch.object(sb_mod, "_fit_frame", side_effect=wrapped_fit):
                    sb.render_mp4(Path(tmp) / "sb_nocopy.mp4", fps=6)
        # Only 2 copies total for the single transition (last_frame + next_first), NOT 12 draw-frame copies
        self.assertEqual(copy_calls, 2)

    def test_9x16_split_band_compositor_pixel_parity_and_custom_masks(self) -> None:
        from inkflow import RoastCanvas
        from inkflow.webpage import _apply_zoom_and_shake

        sample_html = """
        <html><body>
          <h1>AI safety cannot wait for enterprise synergy</h1>
          <p>Our autonomous agents speak neuralese in secret while scaling exponentially.</p>
          <p>We raised 400M seed capital to disrupt legacy workflows with zero hallucinations.</p>
          <p>Enterprise buyers demand turnkey governance and frictionless deployment pipelines.</p>
        </body></html>
        """

        def reference_composite(canvas, doc_frame, active_pad):
            ref = np.zeros((canvas.height, canvas.width, 4), dtype=np.uint8)
            ref[: canvas.view_doc_h, :, :] = doc_frame
            pad_top = canvas.height - canvas.pad_h
            roi = ref[pad_top : canvas.height, :, :]
            mask_bool = canvas._pad_mask > 127
            roi[mask_bool] = active_pad[mask_bool]
            return ref

        # 1. Verify iter_frames and render_png parity across multiple seeds, beats, zoom & shake
        for seed in (42, 7, 123):
            roast = RoastCanvas.from_html(
                sample_html,
                url_label="https://startup.ai",
                aspect="9:16",
                use_browser=False,
                sfx="auto",
                seed=seed,
                backend="native",
            )
            roast.highlight("enterprise synergy", note="Buzzword bingo")
            roast.rage_scribble("neuralese", replacement="just matrix floats", zoom=1.25, pause_s=0.1)
            roast.doodle("bs_meter", level=0.97, label="PR SPIN")
            roast.stamp("COOKED", shake=True)
            roast.underline("turnkey governance", double=True, note="PDF compliance")

            # Precomputed solid_row must be derived from _pad_mask (not hardcoded)
            self.assertGreater(roast._pad_solid_row, 0)
            self.assertLess(roast._pad_solid_row, roast.pad_h)

            tl = roast._compile_timeline()
            total_dur = tl["total_dur"]
            fps, speed = 6, 3.0
            eff_dur = total_dur / speed
            n_draw = max(2, int(round(fps * eff_dur)))

            # Build independent reference scenes
            ref_doc = IncrementalWhiteboardScene(
                roast.stage_buf,
                tl["sched_doc"],
                W=roast.stage_buf.shape[1],
                H=roast.total_h,
                viewport_h=roast.view_doc_h if roast.total_h > roast.view_doc_h else None,
                backend=roast.backend,
            )
            ref_pads = [
                (
                    st_t,
                    IncrementalWhiteboardScene(
                        roast._pad_bg,
                        [(k, p, t0 / total_dur, t1 / total_dur) for k, p, t0, t1 in grp],
                        W=roast.width,
                        H=roast.pad_h,
                        backend=roast.backend,
                    ),
                )
                for st_t, grp in tl["abs_pad_groups"]
            ]

            for i, got_frame in enumerate(roast.iter_frames(fps=fps, hold_end_s=0.0, speed=speed)):
                norm_t = i / (n_draw - 1)
                t_sec = norm_t * total_dur
                oy = tl["cam_y_at"](t_sec)
                doc_frame, _ = ref_doc.render_frame(norm_t, offset_y=oy)
                active_pad = roast._pad_bg
                for st_t, sc_p in ref_pads:
                    if t_sec >= st_t:
                        active_pad, _ = sc_p.render_frame(norm_t)
                ref_frame = reference_composite(roast, doc_frame, active_pad)
                z, fx, fy = tl["zoom_at"](t_sec)
                sdx, sdy = tl["shake_at"](t_sec)
                ref_frame = _apply_zoom_and_shake(ref_frame, z, fx, fy, sdx, sdy)
                self.assertTrue(
                    np.array_equal(got_frame, ref_frame),
                    msg=f"iter_frames pixel mismatch for seed={seed} frame={i}/{n_draw}",
                )

            # Verify render_png parity at multiple norm_t values
            with tempfile.TemporaryDirectory() as tmp:
                for norm_t in (0.0, 0.35, 0.72, 1.0):
                    png_path = roast.render_png(os.path.join(tmp, f"s{seed}_{norm_t:.2f}.png"), norm_t=norm_t)
                    got_bgr = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
                    self.assertIsNotNone(got_bgr)

                    t_sec = norm_t * total_dur
                    oy = tl["cam_y_at"](t_sec)
                    doc_sc = IncrementalWhiteboardScene(
                        roast.stage_buf,
                        tl["sched_doc"],
                        W=roast.stage_buf.shape[1],
                        H=roast.total_h,
                        viewport_h=roast.view_doc_h if roast.total_h > roast.view_doc_h else None,
                        backend=roast.backend,
                    )
                    doc_frame, _ = doc_sc.render_frame(norm_t, offset_y=oy)
                    active_pad = roast._pad_bg
                    if tl["abs_pad_groups"]:
                        chosen = tl["abs_pad_groups"][0][1]
                        for st_t, grp in tl["abs_pad_groups"]:
                            if t_sec >= st_t:
                                chosen = grp
                        pad_sc = IncrementalWhiteboardScene(
                            roast._pad_bg,
                            [(k, p, t0 / total_dur, t1 / total_dur) for k, p, t0, t1 in chosen],
                            W=roast.width,
                            H=roast.pad_h,
                            backend=roast.backend,
                        )
                        active_pad, _ = pad_sc.render_frame(norm_t)
                    ref_frame = reference_composite(roast, doc_frame, active_pad)
                    z, fx, fy = tl["zoom_at"](t_sec)
                    ref_frame = _apply_zoom_and_shake(ref_frame, z, fx, fy, 0.0, 0.0)
                    self.assertTrue(
                        np.array_equal(got_bgr, ref_frame[:, :, :3]),
                        msg=f"render_png pixel mismatch for seed={seed} norm_t={norm_t}",
                    )

        # 2. Custom / arbitrary _pad_mask shapes: no solid rows, all solid rows, and mid-mask hole
        canvas = RoastCanvas.from_html(sample_html, aspect="9:16", use_browser=False, seed=42)
        rng = np.random.default_rng(1234)
        fake_doc = rng.integers(0, 256, size=(canvas.view_doc_h, canvas.width, 4), dtype=np.uint8)
        fake_pad = rng.integers(0, 256, size=(canvas.pad_h, canvas.width, 4), dtype=np.uint8)

        no_solid_mask = np.zeros((canvas.pad_h, canvas.width), dtype=np.uint8)
        no_solid_mask[:, : canvas.width // 2] = 255  # Every row has at least one 0 -> solid_row == pad_h

        all_solid_mask = np.full((canvas.pad_h, canvas.width), 255, dtype=np.uint8)  # solid_row == 0

        hole_mask = np.full((canvas.pad_h, canvas.width), 255, dtype=np.uint8)
        hole_mask[:12, ::2] = 0
        hole_mask[400, 500] = 0  # Hole deep in the pad -> solid_row == 401

        for label, custom_mask, expected_solid_row in (
            ("no_solid", no_solid_mask, canvas.pad_h),
            ("all_solid", all_solid_mask, 0),
            ("hole", hole_mask, 401),
        ):
            canvas._pad_mask = custom_mask
            out_buf = np.zeros((canvas.height, canvas.width, 4), dtype=np.uint8)
            got = canvas._composite_9x16(out_buf, fake_doc, fake_pad)
            self.assertEqual(canvas._pad_solid_row, expected_solid_row, msg=f"Wrong solid_row for {label}")
            ref = reference_composite(canvas, fake_doc, fake_pad)
            self.assertTrue(np.array_equal(got, ref), msg=f"Custom mask parity mismatch for {label}")

    def test_9x16_iter_frames_single_pad_render_per_frame(self) -> None:
        from unittest import mock
        from inkflow import RoastCanvas

        sample_html = """
        <html><body>
          <h1>AI safety cannot wait for enterprise synergy</h1>
          <p>Our autonomous agents speak neuralese in secret while scaling exponentially.</p>
          <p>We raised 400M seed capital to disrupt legacy workflows with zero hallucinations.</p>
          <p>The benchmark numbers prove our proprietary model outperforms every baseline.</p>
        </body></html>
        """
        roast = RoastCanvas.from_html(sample_html, aspect="9:16", use_browser=False, seed=42)
        roast.highlight("enterprise synergy", note="Beat 1")
        roast.doodle("bs_meter", level=0.95, label="PR")
        roast.stamp("COOKED", shake=True)
        roast.circle("400M seed capital", note="Beat 4")
        roast.doodle("dumpster_fire", label="PROD")
        roast.stamp("CAP", shake=True)
        roast.strike("zero hallucinations", replacement="plenty", note="Beat 7")
        roast.doodle("skull", label="RIP")
        roast.stamp("NOPE", shake=True)

        tl = roast._compile_timeline()
        self.assertGreaterEqual(len(tl["abs_pad_groups"]), 3, "Test requires multiple pad groups")

        fps, speed = 8, 2.0
        n_draw = max(2, int(round(fps * (tl["total_dur"] / speed))))

        orig_render = IncrementalWhiteboardScene.render_frame
        total_pad_calls = 0
        frame_pad_calls = 0

        def counting_render(scene_self, *args, **kwargs):
            nonlocal total_pad_calls, frame_pad_calls
            if scene_self.H == roast.pad_h and scene_self.W == roast.width:
                total_pad_calls += 1
                frame_pad_calls += 1
            return orig_render(scene_self, *args, **kwargs)

        with mock.patch.object(IncrementalWhiteboardScene, "render_frame", counting_render):
            yielded = 0
            for _ in roast.iter_frames(fps=fps, hold_end_s=0.0, speed=speed):
                self.assertLessEqual(
                    frame_pad_calls,
                    1,
                    f"Frame {yielded} invoked pad render_frame {frame_pad_calls} times (prior pad re-rendered)",
                )
                frame_pad_calls = 0
                yielded += 1

        self.assertEqual(yielded, n_draw)
        self.assertGreater(total_pad_calls, 0)
        self.assertLessEqual(total_pad_calls, n_draw)

    def test_9x16_buffer_reuse_hold_frames_mp4_and_gif(self) -> None:
        import shutil
        from PIL import Image
        from inkflow import RoastCanvas

        sample_html = """
        <html><body>
          <h1>AI safety cannot wait</h1>
          <p>Agents speak neuralese in secret while scaling exponentially.</p>
        </body></html>
        """
        roast = RoastCanvas.from_html(sample_html, aspect="9:16", use_browser=False, sfx="auto", seed=42)
        roast.rage_scribble("neuralese", replacement="matrix floats", zoom=1.2, pause_s=0.1)
        roast.stamp("COOKED", shake=True)

        tl = roast._compile_timeline()
        fps, hold_end_s, speed = 8, 0.5, 3.0
        n_draw = max(2, int(round(fps * (tl["total_dur"] / speed))))
        n_hold = max(0, int(round(fps * hold_end_s)))
        self.assertGreater(n_hold, 0)

        draw_copies = []
        hold_frames = []
        for idx, frame in enumerate(roast.iter_frames(fps=fps, hold_end_s=hold_end_s, speed=speed)):
            self.assertEqual(frame.shape, (1920, 1080, 4))
            self.assertEqual(frame.dtype, np.uint8)
            if idx < n_draw:
                if idx in (0, n_draw - 1):
                    draw_copies.append(frame.copy())
            else:
                hold_frames.append(frame)

        self.assertEqual(len(hold_frames), n_hold)
        # First and last draw frames must differ (animation actually progressed)
        self.assertFalse(np.array_equal(draw_copies[0], draw_copies[-1]))
        # Every hold frame must exactly equal the final draw frame
        for hf in hold_frames:
            self.assertTrue(np.array_equal(hf, draw_copies[-1]))

        with tempfile.TemporaryDirectory() as tmp:
            gif_path = roast.render_gif(os.path.join(tmp, "roast_9x16.gif"), fps=6, hold_end_s=0.35, speed=4.0)
            self.assertTrue(gif_path.exists() and gif_path.stat().st_size > 2000)
            with Image.open(gif_path) as im:
                self.assertEqual(im.size, (1080, 1920))
                self.assertGreater(getattr(im, "n_frames", 1), 2)

            if shutil.which("ffmpeg"):
                mp4_path = roast.render_mp4(os.path.join(tmp, "roast_9x16.mp4"), fps=8, hold_end_s=0.35, speed=4.0)
                self.assertTrue(mp4_path.exists() and mp4_path.stat().st_size > 5000)

    def test_native_sub_primitive_baking_and_sparse_tile_pixel_identity(self):
        import math
        from inkflow import (
            CRIMSON,
            HL_YELLOW,
            INK,
            ROYAL,
            TEAL,
            NativeWhiteboardScene,
            create_notebook_paper_native,
            native_available,
        )

        if not native_available():
            self.skipTest("Native C11 backend not available")

        W, H = 640, 360
        paper = create_notebook_paper_native(W, H, ruled=True, seed=19)

        # Multi-stroke batch with overlapping curved strokes + 2-point & multi-segment diagonals
        stroke_batch = [
            {"pts": [(30.0, 30.0), (610.0, 330.0)], "color": CRIMSON, "width": 3.4},
            {"pts": [(600.0, 40.0), (40.0, 320.0)], "color": ROYAL, "width": 3.2},
            {
                "pts": [(50.0 + k * 22.0, 90.0 + math.sin(k * 0.8) * 45.0) for k in range(24)],
                "color": INK,
                "width": 2.8,
            },
        ]
        for i in range(12):
            x0 = 80.0 + (i % 4) * 120.0
            y0 = 110.0 + (i // 4) * 70.0
            pts = [(x0 + k * 14.0, y0 + math.cos(k * 0.7 + i) * 24.0) for k in range(9)]
            stroke_batch.append({"pts": pts, "color": TEAL if i % 2 else INK, "width": 2.6})

        # Multi-polygon batch exercising all three blend modes with overlapping regions
        poly_batch = []
        modes = ("alpha_over", "multiply", "paper_copy")
        for i in range(9):
            cx = 160.0 + (i % 3) * 140.0
            cy = 110.0 + (i // 3) * 75.0
            pts = [
                (cx - 85.0, cy - 45.0),
                (cx + 85.0, cy - 35.0),
                (cx + 70.0, cy + 50.0),
                (cx - 75.0, cy + 40.0),
            ]
            poly_batch.append({
                "pts": pts,
                "mode": modes[i % 3],
                "color": CRIMSON if i % 2 else TEAL,
                "alpha": 0.45,
            })

        items = schedule_sequential([
            ("strokes", stroke_batch, 2.0),
            ("poly", poly_batch, 2.0),
            ("hl", (80.0, 180.0, 440.0, 34.0, HL_YELLOW, 5), 0.5),
        ])

        sc_inc = NativeWhiteboardScene(paper, items, W=W, H=H)
        sampled_ts = [i / 40.0 for i in range(41)]
        fresh_refs = {}

        # Forward frame-by-frame render must match a fresh single-frame render bit-for-bit
        for t in sampled_ts:
            frame_inc, draw_inc = sc_inc.render_frame(t)
            sc_fresh = NativeWhiteboardScene(paper, items, W=W, H=H)
            frame_ref, draw_ref = sc_fresh.render_frame(t)
            fresh_refs[t] = (frame_ref.copy(), draw_ref)
            self.assertEqual(draw_inc, draw_ref, f"is_drawing mismatch at norm_t={t}")
            self.assertTrue(
                np.array_equal(frame_inc, frame_ref),
                f"Incremental frame differed from fresh render at norm_t={t}",
            )

        # Backwards seek and replay must remain bit-for-bit identical (zero double-blending)
        for t in (0.65, 0.25, 0.90, 0.15, 0.50, 1.0):
            frame_seek, draw_seek = sc_inc.render_frame(t)
            ref_frame, ref_draw = fresh_refs[t]
            self.assertEqual(draw_seek, ref_draw, f"Backwards seek is_drawing mismatch at norm_t={t}")
            self.assertTrue(
                np.array_equal(frame_seek, ref_frame),
                f"Backwards seek frame mismatch at norm_t={t}",
            )

        # Direct baked_up_to mutation must reset _active_sub_baked cleanly
        sc_inc.reset()
        sc_inc.render_frame(0.25)
        self.assertGreater(sc_inc._active_sub_baked, 0)
        sc_inc.baked_up_to = 0
        self.assertEqual(sc_inc._active_sub_baked, 0)

    def test_native_sub_primitive_baking_and_diagonal_tile_performance(self):
        import math
        import time
        from inkflow import (
            CRIMSON,
            INK,
            ROYAL,
            TEAL,
            NativeWhiteboardScene,
            create_notebook_paper_native,
            native_available,
        )

        if not native_available():
            self.skipTest("Native C11 backend not available")

        W, H = 1920, 1080
        paper = create_notebook_paper_native(W, H, ruled=True, seed=42)
        n_frames = 60

        def measure_mean_ms(scene: NativeWhiteboardScene) -> float:
            scene.reset()
            scene.render_frame(0.5)
            scene.reset()
            t0 = time.perf_counter()
            for i in range(n_frames):
                scene.render_frame(i / (n_frames - 1))
            return ((time.perf_counter() - t0) * 1000.0) / n_frames

        # 1. 200-stroke batch vs 200 individual stroke items
        strokes_200 = []
        for i in range(200):
            x0 = 120.0 + (i % 20) * 84.0
            y0 = 140.0 + (i // 20) * 84.0
            pts = [(x0 + k * 6.0, y0 + math.sin(k * 0.6 + i) * 18.0) for k in range(12)]
            strokes_200.append({"pts": pts, "color": INK if i % 2 == 0 else ROYAL, "width": 2.6})

        sc_s_batch = NativeWhiteboardScene(paper, schedule_sequential([("strokes", strokes_200, 1.0)]), W=W, H=H)
        sc_s_indiv = NativeWhiteboardScene(
            paper, schedule_sequential([("strokes", [s], 1.0) for s in strokes_200], gap=0.0), W=W, H=H
        )
        ms_s_batch = measure_mean_ms(sc_s_batch)
        ms_s_indiv = measure_mean_ms(sc_s_indiv)
        self.assertLessEqual(
            ms_s_batch,
            ms_s_indiv * 1.5,
            f"200-stroke batch ({ms_s_batch:.3f} ms/f) exceeded 1.5x of per-stroke ({ms_s_indiv:.3f} ms/f)",
        )

        # 2. 20-polygon batch vs 20 individual polygon items
        polys_20 = []
        modes = ("paper_copy", "multiply", "alpha_over")
        for i in range(20):
            cx = 220.0 + (i % 5) * 350.0
            cy = 200.0 + (i // 5) * 210.0
            pts = [(cx - 120, cy - 70), (cx + 120, cy - 50), (cx + 100, cy + 70), (cx - 110, cy + 60)]
            polys_20.append({"pts": pts, "mode": modes[i % 3], "color": TEAL if i % 2 == 0 else CRIMSON, "alpha": 0.45})

        sc_p_batch = NativeWhiteboardScene(paper, schedule_sequential([("poly", polys_20, 1.0)]), W=W, H=H)
        sc_p_indiv = NativeWhiteboardScene(
            paper, schedule_sequential([("poly", p, 1.0) for p in polys_20], gap=0.0), W=W, H=H
        )
        ms_p_batch = measure_mean_ms(sc_p_batch)
        ms_p_indiv = measure_mean_ms(sc_p_indiv)
        self.assertLessEqual(
            ms_p_batch,
            ms_p_indiv * 1.5,
            f"20-polygon batch ({ms_p_batch:.3f} ms/f) exceeded 1.5x of per-polygon ({ms_p_indiv:.3f} ms/f)",
        )

        # 3. 20 long diagonal strokes vs 20 equal-length horizontal strokes
        diag_strokes = []
        horiz_strokes = []
        length = math.hypot(1400.0, 760.0)
        for i in range(20):
            dy_off = i * 6.0
            dpts = [(160.0 + (1400.0 * k / 24.0), 120.0 + dy_off + (760.0 * k / 24.0)) for k in range(25)]
            diag_strokes.append({"pts": dpts, "color": CRIMSON, "width": 3.0})
            hpts = [(160.0 + (length * k / 24.0), 160.0 + i * 38.0) for k in range(25)]
            horiz_strokes.append({"pts": hpts, "color": CRIMSON, "width": 3.0})

        sc_diag = NativeWhiteboardScene(
            paper, schedule_sequential([("strokes", [s], 1.0) for s in diag_strokes], gap=0.0), W=W, H=H
        )
        sc_horiz = NativeWhiteboardScene(
            paper, schedule_sequential([("strokes", [s], 1.0) for s in horiz_strokes], gap=0.0), W=W, H=H
        )
        ms_diag = measure_mean_ms(sc_diag)
        ms_horiz = measure_mean_ms(sc_horiz)
        self.assertLessEqual(
            ms_diag,
            ms_horiz * 1.5,
            f"20 diagonal strokes ({ms_diag:.3f} ms/f) exceeded 1.5x of horizontal ({ms_horiz:.3f} ms/f)",
        )


if __name__ == "__main__":
    unittest.main()
