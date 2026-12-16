"""Parity, edge-case, and timing regression tests for inkflow_fill_polygon_mask."""

from __future__ import annotations

import ctypes
import math
import time
from typing import Sequence, Tuple

import numpy as np
import pytest

from inkflow import create_notebook_paper_native, native_available
from inkflow.native_backend import _F32_P, _U8_P, _U64_P, _load_native_lib

MODE_PAPER_COPY = 0
MODE_MULTIPLY = 1
MODE_ALPHA_OVER = 2


def _reference_fill_polygon_mask(
    dst_bgra: np.ndarray,
    paper_origin: np.ndarray | None,
    poly_x: Sequence[float],
    poly_y: Sequence[float],
    mode: int,
    rgba: int,
    progress: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reference implementation matching the original inkflow_fill_polygon_mask algorithm."""
    H, W, _ = dst_bgra.shape
    out = dst_bgra.copy()
    num_words = (((W + 63) // 64) * ((H + 63) // 64) + 63) // 64
    dirty = np.zeros(num_words, dtype=np.uint64)

    n_verts = len(poly_x)
    if W <= 0 or H <= 0 or n_verts < 3:
        return out, dirty
    if mode == MODE_PAPER_COPY and paper_origin is None:
        return out, dirty

    p = max(0.0, min(1.0, float(progress)))
    if p <= 0.001:
        return out, dirty

    xs = [float(np.float32(x)) for x in poly_x]
    ys = [float(np.float32(y)) for y in poly_y]

    bx0 = max(0, min(W, int(math.floor(min(xs)))))
    bx1 = max(0, min(W, int(math.ceil(max(xs)))))
    by0 = max(0, min(H, int(math.floor(min(ys)))))
    by1 = max(0, min(H, int(math.ceil(max(ys)))))
    if bx0 >= bx1 or by0 >= by1:
        return out, dirty

    sr = rgba & 0xFF
    sg = (rgba >> 8) & 0xFF
    sb = (rgba >> 16) & 0xFF
    base_a = (rgba >> 24) & 0xFF
    if mode == MODE_PAPER_COPY and base_a == 0:
        base_a = 255
    eff_a = int(float(base_a) * p + 0.5)
    if eff_a == 0:
        return out, dirty

    bw = bx1 - bx0
    sub_y = (0.125, 0.375, 0.625, 0.875)

    for y in range(by0, by1):
        cov_row = [0] * bw
        for sy in sub_y:
            fy = float(y) + sy
            nodes = []
            j = n_verts - 1
            for i in range(n_verts):
                yi = ys[i]
                yj = ys[j]
                if (yi < fy <= yj) or (yj < fy <= yi):
                    xi = xs[i]
                    xj = xs[j]
                    ix = xi + (fy - yi) / (yj - yi) * (xj - xi)
                    nodes.append(ix)
                j = i
            if len(nodes) < 2:
                continue
            nodes.sort()
            for k in range(0, len(nodes) - 1, 2):
                x_left = nodes[k]
                x_right = nodes[k + 1]
                if x_right <= float(bx0) or x_left >= float(bx1):
                    continue
                ix0 = max(bx0, min(bx1, int(math.floor(x_left))))
                ix1 = max(bx0, min(bx1, int(math.ceil(x_right))))
                for x in range(ix0, ix1):
                    f0 = float(x)
                    f1 = f0 + 1.0
                    ov = min(x_right, f1) - max(x_left, f0)
                    if ov > 0.0:
                        add = int(ov * 63.75 + 0.5)
                        v = cov_row[x - bx0] + add
                        cov_row[x - bx0] = 255 if v > 255 else v

        for lx in range(bw):
            cov = cov_row[lx]
            if cov == 0:
                continue
            a = (cov * eff_a + 127) // 255
            if a == 0:
                continue
            x = bx0 + lx
            px = out[y, x]
            if mode == MODE_PAPER_COPY:
                assert paper_origin is not None
                pp = paper_origin[y, x]
                if a >= 255:
                    px[0], px[1], px[2], px[3] = pp[0], pp[1], pp[2], 255
                else:
                    inv_a = 255 - a
                    px[0] = (int(px[0]) * inv_a + int(pp[0]) * a + 127) // 255
                    px[1] = (int(px[1]) * inv_a + int(pp[1]) * a + 127) // 255
                    px[2] = (int(px[2]) * inv_a + int(pp[2]) * a + 127) // 255
                    px[3] = 255
            elif mode == MODE_MULTIPLY:
                inv_a = 255 - a
                mb = (int(px[0]) * sb + 127) // 255
                mg = (int(px[1]) * sg + 127) // 255
                mr = (int(px[2]) * sr + 127) // 255
                px[0] = (int(px[0]) * inv_a + mb * a + 127) // 255
                px[1] = (int(px[1]) * inv_a + mg * a + 127) // 255
                px[2] = (int(px[2]) * inv_a + mr * a + 127) // 255
            else:
                if a >= 255:
                    px[0], px[1], px[2], px[3] = sb, sg, sr, 255
                else:
                    inv_a = 255 - a
                    px[0] = (int(px[0]) * inv_a + sb * a + 127) // 255
                    px[1] = (int(px[1]) * inv_a + sg * a + 127) // 255
                    px[2] = (int(px[2]) * inv_a + sr * a + 127) // 255
                    px[3] = 255

    # Mark dirty tiles
    tiles_x = (W + 63) >> 6
    tx0 = max(0, min(W - 1, bx0)) >> 6
    tx1 = max(0, min(W - 1, bx1 - 1)) >> 6
    ty0 = max(0, min(H - 1, by0)) >> 6
    ty1 = max(0, min(H - 1, by1 - 1)) >> 6
    for ty in range(ty0, ty1 + 1):
        row_base = ty * tiles_x
        for tx in range(tx0, tx1 + 1):
            tid = row_base + tx
            dirty[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)

    return out, dirty


def _call_native_polygon(
    dst_bgra: np.ndarray,
    paper_origin: np.ndarray | None,
    poly_x: Sequence[float],
    poly_y: Sequence[float],
    mode: int,
    rgba: int,
    progress: float,
) -> Tuple[np.ndarray, np.ndarray]:
    lib = _load_native_lib()
    assert lib is not None
    H, W, _ = dst_bgra.shape
    out = np.ascontiguousarray(dst_bgra.copy(), dtype=np.uint8)
    paper_c = (
        np.ascontiguousarray(paper_origin, dtype=np.uint8)
        if paper_origin is not None
        else None
    )
    xs = np.ascontiguousarray(poly_x, dtype=np.float32)
    ys = np.ascontiguousarray(poly_y, dtype=np.float32)
    num_words = (((W + 63) // 64) * ((H + 63) // 64) + 63) // 64
    dirty = np.zeros(num_words, dtype=np.uint64)

    lib.inkflow_fill_polygon_mask(
        out.ctypes.data_as(_U8_P),
        paper_c.ctypes.data_as(_U8_P) if paper_c is not None else ctypes.cast(0, _U8_P),
        W,
        H,
        xs.ctypes.data_as(_F32_P),
        ys.ctypes.data_as(_F32_P),
        len(xs),
        ctypes.c_uint32(mode),
        ctypes.c_uint32(rgba),
        ctypes.c_float(progress),
        dirty.ctypes.data_as(_U64_P),
        num_words,
    )
    return out, dirty


def _make_star(cx: float, cy: float, r_outer: float, r_inner: float, n_points: int) -> Tuple[list[float], list[float]]:
    xs, ys = [], []
    for i in range(2 * n_points):
        ang = math.pi * i / n_points
        r = r_outer if i % 2 == 0 else r_inner
        xs.append(cx + r * math.cos(ang))
        ys.append(cy + r * math.sin(ang))
    return xs, ys


@pytest.mark.skipif(not native_available(), reason="Native C11 backend not available")
@pytest.mark.parametrize("mode", [MODE_PAPER_COPY, MODE_MULTIPLY, MODE_ALPHA_OVER])
@pytest.mark.parametrize("alpha", [255, 180, 75])
@pytest.mark.parametrize("progress", [0.0, 0.25, 0.6, 1.0])
def test_polygon_mask_parity_all_modes_and_progress(mode: int, alpha: int, progress: float) -> None:
    """Optimized polygon fill must match the reference rasterizer across modes, alpha, and progress."""
    W, H = 96, 72
    rng = np.random.default_rng(1234)
    dst = rng.integers(0, 256, size=(H, W, 4), dtype=np.uint8)
    # Use a sentinel alpha channel to verify MODE_MULTIPLY leaves dp[3] untouched
    dst[:, :, 3] = 123
    paper = rng.integers(0, 256, size=(H, W, 4), dtype=np.uint8)
    paper[:, :, 3] = 200

    # Concave 5-point star with non-integer coordinates
    xs, ys = _make_star(48.3, 36.7, 32.5, 13.2, 5)
    rgba = (alpha << 24) | (64 << 16) | (142 << 8) | 210

    ref_out, ref_dirty = _reference_fill_polygon_mask(dst, paper, xs, ys, mode, rgba, progress)
    nat_out, nat_dirty = _call_native_polygon(dst, paper, xs, ys, mode, rgba, progress)

    assert np.array_equal(nat_dirty, ref_dirty), "dirty_bits mismatch"
    diff = np.abs(nat_out.astype(np.int16) - ref_out.astype(np.int16))
    # Allow at most 1 LSB on AA boundary pixels due to float32 inv_slope rounding; interior is exact
    assert int(diff.max()) <= 1, f"max pixel diff {diff.max()} for mode={mode}, alpha={alpha}, progress={progress}"
    assert int(np.count_nonzero(diff)) <= 4, f"too many differing pixels: {np.count_nonzero(diff)}"

    if mode == MODE_MULTIPLY:
        assert np.all(nat_out[:, :, 3] == 123), "MODE_MULTIPLY must leave dp[3] untouched"
    elif progress > 0.001:
        # Interior center pixel (48, 36) is fully covered
        assert nat_out[36, 48, 3] == 255, f"mode={mode} must set dp[3]=255 on covered pixels"


@pytest.mark.skipif(not native_available(), reason="Native C11 backend not available")
def test_polygon_mask_edge_cases_and_heap_fallbacks() -> None:
    """Test concave, self-intersecting, zero-area, clipped, >256-vertex, and >4096-wide polygons."""
    W, H = 128, 96
    rng = np.random.default_rng(77)
    dst = rng.integers(20, 240, size=(H, W, 4), dtype=np.uint8)
    dst[:, :, 3] = 99
    paper = rng.integers(20, 240, size=(H, W, 4), dtype=np.uint8)

    cases = [
        # U-shaped concave polygon with horizontal segments
        (
            [10.0, 110.0, 110.0, 80.0, 80.0, 40.0, 40.0, 10.0],
            [10.0, 10.0, 80.0, 80.0, 35.0, 35.0, 80.0, 80.0],
            MODE_ALPHA_OVER,
            (255 << 24) | (30 << 16) | (90 << 8) | 200,
        ),
        # Self-intersecting bowtie
        (
            [15.25, 112.75, 15.25, 112.75],
            [12.5, 82.5, 82.5, 12.5],
            MODE_MULTIPLY,
            (200 << 24) | (80 << 16) | (120 << 8) | 180,
        ),
        # Clipped polygon extending outside all four borders
        (
            [-30.5, 160.25, 140.0, -15.75],
            [-20.0, 25.5, 115.25, 80.0],
            MODE_PAPER_COPY,
            0x00000000,  # base_a == 0 defaults to 255 in MODE_PAPER_COPY
        ),
        # Sub-pixel thin sliver (width < 1px)
        (
            [40.2, 40.7, 40.8, 40.3],
            [10.0, 10.0, 80.0, 80.0],
            MODE_ALPHA_OVER,
            (255 << 24) | (10 << 16) | (20 << 8) | 250,
        ),
        # Zero-area all-horizontal degenerate polygon
        (
            [10.0, 50.0, 90.0, 30.0],
            [40.0, 40.0, 40.0, 40.0],
            MODE_ALPHA_OVER,
            (255 << 24) | (10 << 16) | (20 << 8) | 250,
        ),
        # >256 vertices heap fallback (300-vertex concave star)
        (
            *_make_star(64.0, 48.0, 42.0, 20.0, 150),
            MODE_ALPHA_OVER,
            (190 << 24) | (50 << 16) | (150 << 8) | 220,
        ),
    ]

    for xs, ys, mode, rgba in cases:
        ref_out, ref_dirty = _reference_fill_polygon_mask(dst, paper, xs, ys, mode, rgba, 1.0)
        nat_out, nat_dirty = _call_native_polygon(dst, paper, xs, ys, mode, rgba, 1.0)
        assert np.array_equal(nat_dirty, ref_dirty)
        diff = np.abs(nat_out.astype(np.int16) - ref_out.astype(np.int16))
        assert int(diff.max()) <= 1
        if mode == MODE_MULTIPLY:
            assert np.all(nat_out[:, :, 3] == 99)

    # >4096 pixels wide heap fallback for cov_row
    wide_W, wide_H = 4200, 16
    wide_dst = np.full((wide_H, wide_W, 4), 200, dtype=np.uint8)
    wide_dst[:, :, 3] = 77
    wide_xs = [5.25, 4194.75, 4192.5, 7.5]
    wide_ys = [2.0, 2.0, 14.0, 14.0]
    rgba = (220 << 24) | (40 << 16) | (90 << 8) | 180
    ref_out, ref_dirty = _reference_fill_polygon_mask(
        wide_dst, None, wide_xs, wide_ys, MODE_MULTIPLY, rgba, 1.0
    )
    nat_out, nat_dirty = _call_native_polygon(
        wide_dst, None, wide_xs, wide_ys, MODE_MULTIPLY, rgba, 1.0
    )
    assert np.array_equal(nat_dirty, ref_dirty)
    assert np.array_equal(nat_out, ref_out)
    assert np.all(nat_out[:, :, 3] == 77)


@pytest.mark.skipif(not native_available(), reason="Native C11 backend not available")
def test_polygon_mask_1200x750_timing_regression() -> None:
    """A 1200x750 polygon fill should complete well under the pre-optimization 18-24ms baseline."""
    lib = _load_native_lib()
    assert lib is not None

    W, H = 1200, 750
    paper = create_notebook_paper_native(W, H, ruled=False, seed=42)
    dst = paper.copy()
    num_words = (((W + 63) // 64) * ((H + 63) // 64) + 63) // 64
    dirty = np.zeros(num_words, dtype=np.uint64)

    xs = np.array([10.5, 1189.25, 1185.75, 14.25], dtype=np.float32)
    ys = np.array([8.25, 12.75, 741.5, 738.25], dtype=np.float32)
    rgba = (180 << 24) | (60 << 16) | (120 << 8) | 200

    # Warmup
    for _ in range(2):
        lib.inkflow_fill_polygon_mask(
            dst.ctypes.data_as(_U8_P),
            paper.ctypes.data_as(_U8_P),
            W,
            H,
            xs.ctypes.data_as(_F32_P),
            ys.ctypes.data_as(_F32_P),
            len(xs),
            MODE_MULTIPLY,
            rgba,
            ctypes.c_float(1.0),
            dirty.ctypes.data_as(_U64_P),
            num_words,
        )

    runs = 10
    t0 = time.perf_counter()
    for _ in range(runs):
        lib.inkflow_fill_polygon_mask(
            dst.ctypes.data_as(_U8_P),
            paper.ctypes.data_as(_U8_P),
            W,
            H,
            xs.ctypes.data_as(_F32_P),
            ys.ctypes.data_as(_F32_P),
            len(xs),
            MODE_MULTIPLY,
            rgba,
            ctypes.c_float(1.0),
            dirty.ctypes.data_as(_U64_P),
            num_words,
        )
    avg_ms = (time.perf_counter() - t0) * 1000.0 / runs
    # Pre-optimization baseline was ~18-24 ms/call; optimized is ~3-5 ms/call
    assert avg_ms < 12.0, f"1200x750 MODE_MULTIPLY polygon fill regressed: {avg_ms:.2f} ms/call"
