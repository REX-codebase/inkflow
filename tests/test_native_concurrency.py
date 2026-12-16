"""Regression tests for thread-safe concurrent rendering in the native C11 backend."""

from __future__ import annotations

import threading
from typing import Dict, List, Tuple

import numpy as np
import pytest

from inkflow import (
    CRIMSON,
    INK,
    ROYAL,
    TEAL,
    Camera25D,
    NativeWhiteboardScene,
    create_notebook_paper_native,
    cube_mesh,
    hand_box_strokes,
    native_available,
    polyhedron_items,
    schedule_sequential,
)
from inkflow.native_backend import _load_native_lib


def _make_box_scene(
    paper: np.ndarray,
    box_size: int,
    W: int,
    H: int,
    color: Tuple[float, float, float],
) -> NativeWhiteboardScene:
    strokes = hand_box_strokes(40.0, 40.0, float(box_size), float(box_size), color=color, width=3.5)
    items = schedule_sequential([("strokes", strokes, 1.0)])
    return NativeWhiteboardScene(paper, items, W=W, H=H)


@pytest.mark.skipif(not native_available(), reason="Native C11 backend not available")
def test_concurrent_render_frame_strokes_matches_single_threaded_reference() -> None:
    """Concurrent NativeWhiteboardScene.render_frame calls must be memory-safe and deterministic."""
    W, H = 1200, 1200
    sizes = [120, 260, 420, 620, 820, 1040]
    colors = [INK, ROYAL, CRIMSON, TEAL, INK, ROYAL]
    paper = create_notebook_paper_native(W, H, ruled=False, seed=42)

    refs: Dict[int, np.ndarray] = {}
    for sz, col in zip(sizes, colors):
        sc = _make_box_scene(paper, sz, W, H, col)
        frame, _ = sc.render_frame(1.0)
        refs[sz] = frame.copy()

    num_threads = 4
    rounds = 4
    barrier = threading.Barrier(num_threads)
    errors: List[BaseException] = []

    def worker(tid: int) -> None:
        try:
            scenes = {
                sz: _make_box_scene(paper, sz, W, H, col)
                for sz, col in zip(sizes, colors)
            }
            ordered = sizes[tid % len(sizes) :] + sizes[: tid % len(sizes)]
            for _ in range(rounds):
                barrier.wait()
                for sz in ordered:
                    sc = scenes[sz]
                    sc.reset()
                    frame, _ = sc.render_frame(1.0)
                    if not np.array_equal(frame, refs[sz]):
                        raise AssertionError(f"Thread {tid}: frame mismatch for box size {sz}")
        except BaseException as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent stroke rendering failed: {errors!r}"


@pytest.mark.skipif(not native_available(), reason="Native C11 backend not available")
def test_concurrent_render_frame_polygons_and_wide_heap_fallback() -> None:
    """Concurrent inkflow_fill_polygon_mask calls (stack & heap paths) must match references."""
    W, H = 640, 360
    paper = create_notebook_paper_native(W, H, ruled=True, seed=11)
    verts, faces = cube_mesh()
    scales = [48.0, 68.0, 88.0, 105.0]

    def make_poly_scene(scale: float) -> NativeWhiteboardScene:
        cam = Camera25D(cx=320.0, cy=180.0, scale=scale, yaw_deg=32.0, pitch_deg=24.0)
        items = schedule_sequential(polyhedron_items(verts, faces, cam))
        return NativeWhiteboardScene(paper, items, W=W, H=H)

    refs = {s: make_poly_scene(s).render_frame(1.0)[0].copy() for s in scales}

    num_threads = 4
    rounds = 4
    barrier = threading.Barrier(num_threads)
    errors: List[BaseException] = []

    def worker(tid: int) -> None:
        try:
            scenes = {s: make_poly_scene(s) for s in scales}
            ordered = scales[tid % len(scales) :] + scales[: tid % len(scales)]
            for _ in range(rounds):
                barrier.wait()
                for s in ordered:
                    sc = scenes[s]
                    sc.reset()
                    frame, _ = sc.render_frame(1.0)
                    if not np.array_equal(frame, refs[s]):
                        raise AssertionError(f"Thread {tid}: polygon frame mismatch for scale {s}")
        except BaseException as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent polygon rendering failed: {errors!r}"

    # Also exercise the heap-allocated cov_row path in inkflow_fill_polygon_mask (bw > 4096)
    wide_W, wide_H = 4200, 32
    wide_paper = create_notebook_paper_native(wide_W, wide_H, ruled=False, seed=3)
    wide_poly = [(10.0, 4.0), (4190.0, 4.0), (4190.0, 28.0), (10.0, 28.0)]
    wide_payload = {"pts": wide_poly, "mode": "alpha_over", "color": CRIMSON, "alpha": 0.85}
    wide_items = schedule_sequential([("poly", wide_payload, 1.0)])
    wide_ref, _ = NativeWhiteboardScene(wide_paper, wide_items, W=wide_W, H=wide_H).render_frame(1.0)
    wide_ref = wide_ref.copy()
    assert not np.array_equal(wide_paper, wide_ref)

    wide_barrier = threading.Barrier(num_threads)
    wide_errors: List[BaseException] = []

    def wide_worker(tid: int) -> None:
        try:
            sc = NativeWhiteboardScene(wide_paper, wide_items, W=wide_W, H=wide_H)
            for _ in range(rounds):
                wide_barrier.wait()
                sc.reset()
                frame, _ = sc.render_frame(1.0)
                if not np.array_equal(frame, wide_ref):
                    raise AssertionError(f"Thread {tid}: wide polygon frame mismatch")
        except BaseException as exc:  # pragma: no cover - captured for assertion
            wide_errors.append(exc)

    wide_threads = [threading.Thread(target=wide_worker, args=(i,)) for i in range(num_threads)]
    for t in wide_threads:
        t.start()
    for t in wide_threads:
        t.join()

    assert not wide_errors, f"Concurrent wide polygon rendering failed: {wide_errors!r}"


@pytest.mark.skipif(not native_available(), reason="Native C11 backend not available")
def test_inkflow_free_scratch_remains_abi_compatible_noop() -> None:
    """inkflow_free_scratch must remain exported as a safe no-op for ctypes compatibility."""
    lib = _load_native_lib()
    assert lib is not None
    lib.inkflow_free_scratch()


@pytest.mark.skipif(not native_available(), reason="Native C11 backend not available")
def test_concurrent_render_frame_wet_drying_window_deterministic() -> None:
    """Concurrent wet-window age-modulated stroke rendering must be thread-safe and bit-exact."""
    W, H = 640, 360
    paper = create_notebook_paper_native(W, H, ruled=False, seed=29)
    colors = [INK, ROYAL, CRIMSON, TEAL]
    sample_ts = (0.18, 0.42, 0.76, 0.98, 1.15)

    def make_scene(idx: int) -> NativeWhiteboardScene:
        strokes = hand_box_strokes(40.0 + idx * 12.0, 40.0, 220.0 + idx * 40.0, 180.0, color=colors[idx], width=3.2)
        items = schedule_sequential([("strokes", strokes, 1.0)])
        return NativeWhiteboardScene(paper, items, W=W, H=H, dry_window_t=0.15)

    refs = {
        (idx, t): make_scene(idx).render_frame(t)[0].copy()
        for idx in range(len(colors))
        for t in sample_ts
    }

    num_threads = 4
    rounds = 4
    barrier = threading.Barrier(num_threads)
    errors: List[BaseException] = []

    def worker(tid: int) -> None:
        try:
            scenes = [make_scene(idx) for idx in range(len(colors))]
            for _ in range(rounds):
                barrier.wait()
                for idx in range(len(colors)):
                    sc = scenes[(idx + tid) % len(colors)]
                    sc.reset()
                    for t in sample_ts:
                        frame, _ = sc.render_frame(t)
                        if not np.array_equal(frame, refs[((idx + tid) % len(colors), t)]):
                            raise AssertionError(f"Thread {tid}: wet-window frame mismatch at t={t}")
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent wet-window rendering failed: {errors!r}"
