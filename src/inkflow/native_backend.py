"""Native C11 fast software renderer backend for InkFlow.

Auto-compiles ``_native/inkflow_core.c`` into a platform shared library on first
import (when a C compiler is available) and drives it via ``ctypes`` with:
- Procedural rag-paper & resolution-scaled notebook ruling shader
- 64x64 tile dirty-rect incremental baking (zero full-frame memcpy per frame)
- Analytic tapered capsule SDF stroke rasterizer with max-coverage union
- Multiply-blended organic chisel highlighter
- Pre-baked premultiplied BGRA nib sprite cache with row-span blitting
"""

from __future__ import annotations

import atexit
import ctypes
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._ffmpeg import build_ffmpeg_command
from .palette import INK

Color = Tuple[float, float, float]
Point = Tuple[float, float]
ScheduledItem = Tuple[str, Any, float, float]

_NATIVE_DIR = Path(__file__).resolve().parent / "_native"
_C_SOURCE = _NATIVE_DIR / "inkflow_core.c"

_LIB_HANDLE: Optional[ctypes.CDLL] = None
_LIB_TRIED: bool = False
_LIB_ERROR: Optional[str] = None
_TEMP_LIB_DIR: Optional[Path] = None

# Pointer types for ctypes
_U8_P = ctypes.POINTER(ctypes.c_uint8)
_I32_P = ctypes.POINTER(ctypes.c_int32)
_U32_P = ctypes.POINTER(ctypes.c_uint32)
_U64_P = ctypes.POINTER(ctypes.c_uint64)
_F32_P = ctypes.POINTER(ctypes.c_float)


def _shared_lib_name() -> str:
    if sys.platform == "win32":
        return "inkflow_core.dll"
    if sys.platform == "darwin":
        return "libinkflow_core.dylib"
    return "libinkflow_core.so"


def _candidate_lib_paths() -> List[Path]:
    name = _shared_lib_name()
    paths = [_NATIVE_DIR / name]
    cache_root = Path(os.environ.get("INKFLOW_CACHE_DIR", Path.home() / ".cache" / "inkflow"))
    paths.append(cache_root / name)
    return paths


def _is_safe_lib_dir(directory: Path) -> bool:
    """Validate that a directory is safe for compiling or loading native libraries."""
    if os.name != "posix":
        return directory.is_dir() and not directory.is_symlink()
    try:
        st = os.lstat(directory)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    if st.st_uid != os.getuid():
        return False
    if (st.st_mode & 0o022) != 0:
        return False
    return True


def _cleanup_temp_lib_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _compile_native_lib(dst_path: Path) -> bool:
    if not _C_SOURCE.exists():
        return False
    parent = dst_path.parent
    if parent.is_symlink():
        return False
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not _is_safe_lib_dir(parent):
        return False

    with tempfile.NamedTemporaryFile(dir=parent, suffix=dst_path.suffix, delete=False) as tmp_file:
        tmp_out = Path(tmp_file.name)

    compilers: List[List[str]] = []
    if sys.platform == "win32":
        for cc in ("gcc", "clang"):
            if shutil.which(cc):
                compilers.append([cc, "-std=c11", "-O3", "-shared", str(_C_SOURCE), "-o", str(tmp_out), "-lm"])
        if shutil.which("cl"):
            compilers.append(["cl", "/nologo", "/O2", "/LD", str(_C_SOURCE), f"/Fe:{tmp_out}"])
    elif sys.platform == "darwin":
        for cc in ("clang", "gcc", "cc"):
            if shutil.which(cc):
                compilers.append([cc, "-std=c11", "-O3", "-dynamiclib", "-fPIC", str(_C_SOURCE), "-o", str(tmp_out), "-lm"])
    else:
        for cc in ("gcc", "clang", "cc"):
            if shutil.which(cc):
                compilers.append([cc, "-std=c11", "-O3", "-shared", "-fPIC", str(_C_SOURCE), "-o", str(tmp_out), "-lm"])

    try:
        for cmd in compilers:
            try:
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
                if res.returncode == 0 and tmp_out.exists():
                    os.replace(tmp_out, dst_path)
                    return True
            except OSError:
                pass
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
    return False


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.inkflow_create_paper.argtypes = [
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.inkflow_create_paper.restype = None

    lib.inkflow_tile_restore.argtypes = [
        _U8_P,
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        _U64_P,
        ctypes.c_int32,
    ]
    lib.inkflow_tile_restore.restype = ctypes.c_int32

    lib.inkflow_draw_strokes.argtypes = [
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        _F32_P,
        _F32_P,
        _F32_P,
        _F32_P,
        _U32_P,
        _U32_P,
        _F32_P,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        _U64_P,
        ctypes.c_int32,
        _F32_P,
        _F32_P,
        _U32_P,
        _I32_P,
    ]
    lib.inkflow_draw_strokes.restype = None

    lib.inkflow_draw_strokes_range.argtypes = [
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        _F32_P,
        _F32_P,
        _F32_P,
        _F32_P,
        _U32_P,
        _U32_P,
        _F32_P,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        _U64_P,
        ctypes.c_int32,
        _F32_P,
        _F32_P,
        _U32_P,
        _I32_P,
    ]
    lib.inkflow_draw_strokes_range.restype = None

    lib.inkflow_draw_highlighter.argtypes = [
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_int32,
        ctypes.c_float,
        _U64_P,
        ctypes.c_int32,
        _F32_P,
        _F32_P,
        _I32_P,
    ]
    lib.inkflow_draw_highlighter.restype = None

    lib.inkflow_blit_sprite.argtypes = [
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        _I32_P,
        _I32_P,
        ctypes.c_int32,
        ctypes.c_int32,
        _U64_P,
        ctypes.c_int32,
    ]
    lib.inkflow_blit_sprite.restype = None

    lib.inkflow_multiply_blit.argtypes = [
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        _U64_P,
        ctypes.c_int32,
    ]
    lib.inkflow_multiply_blit.restype = None

    lib.inkflow_multiply_blit_rect.argtypes = [
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        _U64_P,
        ctypes.c_int32,
    ]
    lib.inkflow_multiply_blit_rect.restype = None

    lib.inkflow_multiply_blit_indexed.argtypes = [
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        _I32_P,
        _I32_P,
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        _U64_P,
        ctypes.c_int32,
    ]
    lib.inkflow_multiply_blit_indexed.restype = None

    lib.inkflow_fill_polygon_mask.argtypes = [
        _U8_P,
        _U8_P,
        ctypes.c_int32,
        ctypes.c_int32,
        _F32_P,
        _F32_P,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        _U64_P,
        ctypes.c_int32,
    ]
    lib.inkflow_fill_polygon_mask.restype = None

    lib.inkflow_free_scratch.argtypes = []
    lib.inkflow_free_scratch.restype = None
    return lib


def _load_native_lib() -> Optional[ctypes.CDLL]:
    global _LIB_HANDLE, _LIB_TRIED, _LIB_ERROR, _TEMP_LIB_DIR
    if _LIB_TRIED:
        return _LIB_HANDLE
    _LIB_TRIED = True

    src_mtime = _C_SOURCE.stat().st_mtime if _C_SOURCE.exists() else 0.0
    candidates = _candidate_lib_paths()

    # 1. Try existing up-to-date binary
    for path in candidates:
        try:
            if (
                _is_safe_lib_dir(path.parent)
                and not path.is_symlink()
                and path.exists()
                and path.stat().st_mtime >= src_mtime
            ):
                _LIB_HANDLE = _configure_signatures(ctypes.CDLL(str(path)))
                return _LIB_HANDLE
        except OSError as exc:
            _LIB_ERROR = str(exc)

    # 2. Auto-compile into the first writable safe candidate path
    for target in candidates:
        try:
            if _compile_native_lib(target) and _is_safe_lib_dir(target.parent):
                _LIB_HANDLE = _configure_signatures(ctypes.CDLL(str(target)))
                return _LIB_HANDLE
        except OSError as exc:
            _LIB_ERROR = str(exc)

    # 3. Fallback to a per-process private 0700 temp directory
    temp_dir: Optional[Path] = None
    try:
        temp_dir = Path(tempfile.mkdtemp(prefix="inkflow_native_"))
        if os.name == "posix":
            os.chmod(temp_dir, 0o700)
        target = temp_dir / _shared_lib_name()
        if _compile_native_lib(target) and _is_safe_lib_dir(target.parent):
            _LIB_HANDLE = _configure_signatures(ctypes.CDLL(str(target)))
            _TEMP_LIB_DIR = temp_dir
            atexit.register(_cleanup_temp_lib_dir, temp_dir)
            return _LIB_HANDLE
    except OSError as exc:
        _LIB_ERROR = str(exc)

    if temp_dir is not None:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return None


def native_available() -> bool:
    """Return True if the C11 native renderer library is loaded and ready."""
    return _load_native_lib() is not None


def create_notebook_paper_native(
    W: int = 1920,
    H: int = 1080,
    ruled: bool = True,
    seed: int = 42,
    margin_x: Optional[int] = None,
    rule_spacing: Optional[int] = None,
    top_margin: Optional[int] = None,
) -> np.ndarray:
    """Generate warm rag-paper BGRA buffer directly in the C11 native core."""
    lib = _load_native_lib()
    if lib is None:
        raise RuntimeError(f"InkFlow native library is unavailable ({_LIB_ERROR or 'no C compiler found'})")
    buf = np.empty((H, W, 4), dtype=np.uint8)
    lib.inkflow_create_paper(
        buf.ctypes.data_as(_U8_P),
        int(W),
        int(H),
        1 if ruled else 0,
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        -1 if margin_x is None else int(margin_x),
        -1 if rule_spacing is None else int(rule_spacing),
        -1 if top_margin is None else int(top_margin),
    )
    return buf


def _color_to_rgba_u32(color: Color, alpha_u8: int = 242) -> int:
    r = max(0, min(255, int(round(color[0] * 255.0))))
    g = max(0, min(255, int(round(color[1] * 255.0))))
    b = max(0, min(255, int(round(color[2] * 255.0))))
    return (alpha_u8 << 24) | (b << 16) | (g << 8) | r


class PackedStrokeBatch:
    """Contiguous Structure-of-Arrays (SoA) stroke geometry packed once at scene init."""

    __slots__ = (
        "pts_x",
        "pts_y",
        "pts_r",
        "prefix_len",
        "stroke_off",
        "stroke_rgba",
        "stroke_len",
        "stroke_cum_len",
        "total_len",
        "num_strokes",
        "colors",
    )

    def __init__(self, strokes: Sequence[Any]) -> None:
        xs: List[float] = []
        ys: List[float] = []
        rs: List[float] = []
        plens: List[float] = []
        offs: List[int] = [0]
        rgbas: List[int] = []
        slens: List[float] = []
        colors: List[Color] = []

        for s in strokes:
            if isinstance(s, dict):
                pts = s["pts"]
                col = s.get("color", INK)
                bw = float(s.get("width", 2.4))
            else:
                pts = s
                col = INK
                bw = 2.4
            n = len(pts)
            if n < 2:
                continue

            seg_lens: List[float] = []
            acc = 0.0
            local_plen = [0.0]
            for i in range(n - 1):
                dx = float(pts[i + 1][0]) - float(pts[i][0])
                dy = float(pts[i + 1][1]) - float(pts[i][1])
                seg = math.hypot(dx, dy)
                seg_lens.append(seg)
                acc += seg
                local_plen.append(acc)

            eff_len = max(1.0, acc)
            # Compute pressure-tapered half-width per segment, then average onto vertices
            seg_r: List[float] = []
            for i in range(n - 1):
                seg = seg_lens[i]
                dy = float(pts[i + 1][1]) - float(pts[i][1])
                t_along = (local_plen[i] + seg * 0.5) / eff_len
                t_c = min(1.0, max(0.05, t_along))
                w = bw * (0.68 + 0.42 * (math.sin(t_c * math.pi) ** 0.35)) * (
                    1.0 + 0.32 * max(0.0, dy / (seg + 1e-5))
                )
                seg_r.append(0.5 * w)

            for i in range(n):
                xs.append(float(pts[i][0]))
                ys.append(float(pts[i][1]))
                plens.append(local_plen[i])
                if i == 0:
                    rs.append(seg_r[0])
                elif i == n - 1:
                    rs.append(seg_r[-1])
                else:
                    rs.append(0.5 * (seg_r[i - 1] + seg_r[i]))

            offs.append(len(xs))
            rgbas.append(_color_to_rgba_u32(col, 242))
            slens.append(eff_len)
            colors.append(col)

        self.pts_x = np.ascontiguousarray(xs, dtype=np.float32)
        self.pts_y = np.ascontiguousarray(ys, dtype=np.float32)
        self.pts_r = np.ascontiguousarray(rs, dtype=np.float32)
        self.prefix_len = np.ascontiguousarray(plens, dtype=np.float32)
        self.stroke_off = np.ascontiguousarray(offs, dtype=np.uint32)
        self.stroke_rgba = np.ascontiguousarray(rgbas, dtype=np.uint32)
        self.stroke_len = np.ascontiguousarray(slens, dtype=np.float32)
        self.num_strokes = len(slens)
        cum = np.empty(self.num_strokes + 1, dtype=np.float32)
        cum[0] = np.float32(0.0)
        acc_f32 = np.float32(0.0)
        one_f32 = np.float32(1.0)
        for s_idx in range(self.num_strokes):
            sl = self.stroke_len[s_idx]
            acc_f32 = np.float32(acc_f32 + (sl if sl > one_f32 else one_f32))
            cum[s_idx + 1] = acc_f32
        self.stroke_cum_len = cum
        self.total_len = float(acc_f32)
        self.colors = colors


_POLY_MODES = {
    "paper_copy": 0,
    "multiply": 1,
    "alpha_over": 2,
}


class PackedPolyBatch:
    """Pre-packed 2D polygon masks for InkFlow 2.5D paper-illusion rendering."""

    __slots__ = ("polys",)

    def __init__(self, payload: Any) -> None:
        raw_list = [payload] if isinstance(payload, dict) else list(payload)
        self.polys: List[Tuple[np.ndarray, np.ndarray, int, int, int]] = []
        for item in raw_list:
            pts = item.get("pts", [])
            if len(pts) < 3:
                continue
            xs = np.ascontiguousarray([float(p[0]) for p in pts], dtype=np.float32)
            ys = np.ascontiguousarray([float(p[1]) for p in pts], dtype=np.float32)
            mode_val = item.get("mode", "alpha_over")
            mode_int = mode_val if isinstance(mode_val, int) else _POLY_MODES.get(str(mode_val), 2)
            col = item.get("color", (0.0, 0.0, 0.0))
            alpha_f = float(item.get("alpha", 1.0))
            alpha_u8 = max(0, min(255, int(round(alpha_f * 255.0))))
            rgba = _color_to_rgba_u32(col, alpha_u8)
            self.polys.append((xs, ys, len(pts), int(mode_int), rgba))


class _NibSprite:
    __slots__ = ("bgra", "w", "h", "anchor_x", "anchor_y", "row_x0", "row_x1")

    def __init__(self, bgra: np.ndarray, anchor_x: int, anchor_y: int) -> None:
        self.bgra = np.ascontiguousarray(bgra, dtype=np.uint8)
        self.h, self.w = self.bgra.shape[:2]
        self.anchor_x = anchor_x
        self.anchor_y = anchor_y
        alpha = self.bgra[:, :, 3]
        rx0 = np.zeros(self.h, dtype=np.int32)
        rx1 = np.zeros(self.h, dtype=np.int32)
        for y in range(self.h):
            nz = np.flatnonzero(alpha[y])
            if nz.size > 0:
                rx0[y] = int(nz[0])
                rx1[y] = int(nz[-1]) + 1
        self.row_x0 = np.ascontiguousarray(rx0, dtype=np.int32)
        self.row_x1 = np.ascontiguousarray(rx1, dtype=np.int32)


_NIB_CACHE: Dict[Tuple[str, int, int, int], _NibSprite] = {}


def _bake_nib_sprite(kind: str, color: Color) -> _NibSprite:
    key = (
        kind,
        max(0, min(255, int(round(color[0] * 255.0)))),
        max(0, min(255, int(round(color[1] * 255.0)))),
        max(0, min(255, int(round(color[2] * 255.0)))),
    )
    cached = _NIB_CACHE.get(key)
    if cached is not None:
        return cached

    if kind == "pen":
        sw, sh, ax, ay = 256, 192, 24, 152
    else:
        sw, sh, ax, ay = 240, 180, 24, 144

    bgra = np.zeros((sh, sw, 4), dtype=np.uint8)
    try:
        import cairo
        from .surface import draw_chisel_highlighter_nib, draw_fountain_pen_nib

        surf = cairo.ImageSurface.create_for_data(bgra, cairo.FORMAT_ARGB32, sw, sh, sw * 4)
        ctx = cairo.Context(surf)
        if kind == "pen":
            draw_fountain_pen_nib(ctx, float(ax), float(ay), color=color)
        else:
            draw_chisel_highlighter_nib(ctx, float(ax), float(ay), color=color)
        surf.flush()
    except Exception:
        # Pure-NumPy fallback nib when pycairo is absent
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        dx = xx - float(ax)
        dy = yy - float(ay)
        ang = 0.72 if kind == "pen" else 0.68
        ca, sa = math.cos(ang), math.sin(ang)
        u = dx * ca - dy * sa
        v = dx * sa + dy * ca
        r8, g8, b8 = key[1], key[2], key[3]
        if kind == "pen":
            nib = (u >= 0) & (u <= 44) & (np.abs(v) <= np.minimum(9.0, 1.5 + u * 0.22))
            barrel = (u > 44) & (u <= 190) & (np.abs(v) <= 11.0)
            bgra[nib] = [175, 175, 172, 255]
            bgra[barrel] = [b8, g8, r8, 255]
        else:
            tip = (u >= -4) & (u <= 22) & (np.abs(v) <= 11.0)
            body = (u > 22) & (u <= 175) & (np.abs(v) <= 15.0)
            bgra[tip] = [int(b8 * 0.9), int(g8 * 0.9), int(r8 * 0.9), 255]
            bgra[body] = [b8, g8, r8, 255]

    sprite = _NibSprite(bgra, ax, ay)
    _NIB_CACHE[key] = sprite
    return sprite


class NativeWhiteboardScene:
    """Ultra-fast C11 native software renderer with 64x64 tile dirty-rect baking.

    Drop-in API parity with :class:`inkflow.scene.IncrementalWhiteboardScene`.
    """

    def __init__(
        self,
        paper_buf: np.ndarray,
        scheduled_items: Sequence[ScheduledItem],
        W: Optional[int] = None,
        H: Optional[int] = None,
        viewport_h: Optional[int] = None,
    ) -> None:
        lib = _load_native_lib()
        if lib is None:
            raise RuntimeError(f"InkFlow native library is unavailable ({_LIB_ERROR or 'no C compiler found'})")
        self._lib = lib

        if not isinstance(paper_buf, np.ndarray) or paper_buf.ndim != 3 or paper_buf.shape[2] != 4:
            raise ValueError("paper_buf must be a 3D NumPy array with shape (H, W, 4) in BGRA format")
        if paper_buf.dtype != np.uint8:
            raise ValueError(f"paper_buf must have dtype uint8, got {paper_buf.dtype}")

        h_buf, w_buf = paper_buf.shape[:2]
        self.W = W if W is not None else w_buf
        self.H = H if H is not None else h_buf
        if self.W > w_buf or self.H > h_buf:
            raise ValueError(f"Requested ({self.W}x{self.H}) exceeds paper_buf ({w_buf}x{h_buf})")
        if viewport_h is not None and (viewport_h <= 0 or viewport_h > self.H):
            raise ValueError(f"viewport_h must be in (0, {self.H}], got {viewport_h}")
        self.viewport_h = viewport_h

        self.items = list(scheduled_items)
        self._packed: List[Any] = []
        for kind, payload, _, _ in self.items:
            if kind == "strokes":
                self._packed.append(PackedStrokeBatch(payload))
            elif kind == "poly":
                self._packed.append(PackedPolyBatch(payload))
            else:
                self._packed.append(payload)

        self._paper_origin = np.ascontiguousarray(paper_buf[: self.H, : self.W, :])
        self.baked_buf = np.empty_like(self._paper_origin)
        self.frame_buf = np.empty_like(self._paper_origin)

        tiles_x = (self.W + 63) >> 6
        tiles_y = (self.H + 63) >> 6
        self._num_dirty_words = max(1, ((tiles_x * tiles_y) + 63) >> 6)
        self._dirty_bits = np.zeros(self._num_dirty_words, dtype=np.uint64)

        # Reusable ctypes out-parameters (zero per-frame Python allocations)
        self._out_tx = ctypes.c_float(0.0)
        self._out_ty = ctypes.c_float(0.0)
        self._out_rgba = ctypes.c_uint32(0)
        self._out_has = ctypes.c_int32(0)
        self._paper_origin_ptr = self._paper_origin.ctypes.data_as(_U8_P)
        self._baked_ptr = self.baked_buf.ctypes.data_as(_U8_P)
        self._frame_ptr = self.frame_buf.ctypes.data_as(_U8_P)
        self._dirty_ptr = self._dirty_bits.ctypes.data_as(_U64_P)

        self.reset()

    @property
    def baked_up_to(self) -> int:
        return self._baked_up_to

    @baked_up_to.setter
    def baked_up_to(self, value: int) -> None:
        self._baked_up_to = int(value)
        self._active_sub_baked = 0

    def reset(self) -> None:
        """Restore baked and active buffers to blank paper for replay or backwards seek."""
        np.copyto(self.baked_buf, self._paper_origin)
        np.copyto(self.frame_buf, self._paper_origin)
        self._dirty_bits.fill(0)
        self._baked_up_to = 0
        self._active_sub_baked = 0
        self._last_t = -1.0
        for kind, payload, _, _ in self.items:
            if kind == "art" and hasattr(payload, "reset"):
                payload.reset()

    def _blit_art_rect(
        self,
        dst_ptr: Any,
        art: Any,
        src_bgr: np.ndarray,
        rx0: int,
        ry0: int,
        rx1: int,
        ry1: int,
        mask_u8: Optional[np.ndarray],
        mask_stride: int,
        mark_dirty: bool,
    ) -> None:
        if not (math.isfinite(art.x0) and math.isfinite(art.y0) and art.w > 0 and art.h > 0):
            return
        dst_x = int(art.x0)
        dst_y = int(art.y0)
        if dst_x + rx0 >= self.W or dst_y + ry0 >= self.H or dst_x + rx1 <= 0 or dst_y + ry1 <= 0:
            return
        src_c = src_bgr if src_bgr.flags.c_contiguous else np.ascontiguousarray(src_bgr, dtype=np.uint8)
        mask_ptr = None
        if mask_u8 is not None:
            mask_c = mask_u8 if mask_u8.flags.c_contiguous else np.ascontiguousarray(mask_u8, dtype=np.uint8)
            mask_ptr = mask_c.ctypes.data_as(_U8_P)
        self._lib.inkflow_multiply_blit_rect(
            dst_ptr,
            self.W,
            self.H,
            src_c.ctypes.data_as(_U8_P),
            art.w,
            art.h,
            rx0,
            ry0,
            rx1,
            ry1,
            mask_ptr,
            mask_stride,
            dst_x,
            dst_y,
            self._dirty_ptr if mark_dirty else None,
            self._num_dirty_words if mark_dirty else 0,
        )

    def _blit_art_indexed(
        self,
        dst_ptr: Any,
        art: Any,
        xs: np.ndarray,
        ys: np.ndarray,
        bgr: np.ndarray,
        mark_dirty: bool,
    ) -> None:
        count = int(xs.size)
        if count <= 0 or not (math.isfinite(art.x0) and math.isfinite(art.y0) and art.w > 0 and art.h > 0):
            return
        dst_x = int(art.x0)
        dst_y = int(art.y0)
        if dst_x >= self.W or dst_y >= self.H or dst_x + art.w <= 0 or dst_y + art.h <= 0:
            return
        xs_c = xs if xs.flags.c_contiguous else np.ascontiguousarray(xs, dtype=np.int32)
        ys_c = ys if ys.flags.c_contiguous else np.ascontiguousarray(ys, dtype=np.int32)
        bgr_c = bgr if bgr.flags.c_contiguous else np.ascontiguousarray(bgr, dtype=np.uint8)
        self._lib.inkflow_multiply_blit_indexed(
            dst_ptr,
            self.W,
            self.H,
            xs_c.ctypes.data_as(_I32_P),
            ys_c.ctypes.data_as(_I32_P),
            bgr_c.ctypes.data_as(_U8_P),
            count,
            dst_x,
            dst_y,
            self._dirty_ptr if mark_dirty else None,
            self._num_dirty_words if mark_dirty else 0,
        )

    def _draw_art_native(
        self,
        dst_ptr: Any,
        art: Any,
        p: float,
        mark_dirty: bool,
    ) -> Optional[Tuple[float, float, Color]]:
        if p < art._last_progress:
            art.reset()
        art._last_progress = p
        if p <= 0.0:
            return None
        active_tip = None
        if p < 0.82:
            tip, _, _ = art._advance_ink_to((p / 0.82) * art.total_len)
            if tip is not None:
                active_tip = (tip[0], tip[1], INK)
            wash_p = 0.0
        else:
            if not art.finished_ink:
                art._advance_ink_to(art.total_len)
                art.reveal_mask[:, :] = 255
                art.finished_ink = True
            wash_p = min(1.0, (p - 0.82) / 0.18)

        rkey = round(p, 3)
        if rkey != art._last_key or not hasattr(art, "_native_comp"):
            art._last_key = rkey
            if wash_p <= 0.0:
                comp = np.where((art.reveal_mask > 0)[:, :, None], art.ink_bgr, 255).astype(np.uint8)
            elif wash_p >= 1.0:
                comp = art.wash_bgr
            else:
                sw = np.clip((wash_p * 1.18 - art.wash_order) / 0.18, 0.0, 1.0)[:, :, None]
                comp = (art._ink_f32 + art._wash_delta_f32 * sw).astype(np.uint8)
            art._native_comp = np.ascontiguousarray(comp, dtype=np.uint8)

        if math.isfinite(art.x0) and math.isfinite(art.y0) and art.w > 0 and art.h > 0:
            dst_x = int(art.x0)
            dst_y = int(art.y0)
            if dst_x < self.W and dst_y < self.H and dst_x + art.w > 0 and dst_y + art.h > 0:
                self._lib.inkflow_multiply_blit(
                    dst_ptr,
                    self.W,
                    self.H,
                    art._native_comp.ctypes.data_as(_U8_P),
                    art.w,
                    art.h,
                    dst_x,
                    dst_y,
                    self._dirty_ptr if mark_dirty else None,
                    self._num_dirty_words if mark_dirty else 0,
                )
        return active_tip

    def _draw_packed_item(
        self,
        dst_ptr: Any,
        idx: int,
        p: float,
    ) -> Tuple[Optional[str], Optional[Tuple[float, float, Color]]]:
        kind = self.items[idx][0]
        packed = self._packed[idx]

        if kind == "strokes":
            if packed.num_strokes == 0:
                return (None, None)
            self._lib.inkflow_draw_strokes(
                dst_ptr,
                self.W,
                self.H,
                packed.pts_x.ctypes.data_as(_F32_P),
                packed.pts_y.ctypes.data_as(_F32_P),
                packed.pts_r.ctypes.data_as(_F32_P),
                packed.prefix_len.ctypes.data_as(_F32_P),
                packed.stroke_off.ctypes.data_as(_U32_P),
                packed.stroke_rgba.ctypes.data_as(_U32_P),
                packed.stroke_len.ctypes.data_as(_F32_P),
                packed.num_strokes,
                float(p),
                0.0,
                self._dirty_ptr,
                self._num_dirty_words,
                ctypes.byref(self._out_tx),
                ctypes.byref(self._out_ty),
                ctypes.byref(self._out_rgba),
                ctypes.byref(self._out_has),
            )
            if self._out_has.value:
                rgba = self._out_rgba.value
                col = ((rgba & 0xFF) / 255.0, ((rgba >> 8) & 0xFF) / 255.0, ((rgba >> 16) & 0xFF) / 255.0)
                return ("pen", (self._out_tx.value, self._out_ty.value, col))
            return ("pen", None)

        if kind == "hl":
            x0, y_mid, w, h, col, seed = packed
            sr = max(0, min(255, int(round(col[0] * 255.0))))
            sg = max(0, min(255, int(round(col[1] * 255.0))))
            sb = max(0, min(255, int(round(col[2] * 255.0))))
            self._lib.inkflow_draw_highlighter(
                dst_ptr,
                self.W,
                self.H,
                float(x0),
                float(y_mid),
                float(w),
                float(h),
                float(p),
                sr,
                sg,
                sb,
                int(seed),
                0.0,
                self._dirty_ptr,
                self._num_dirty_words,
                ctypes.byref(self._out_tx),
                ctypes.byref(self._out_ty),
                ctypes.byref(self._out_has),
            )
            if self._out_has.value:
                return ("hl", (self._out_tx.value, self._out_ty.value, col))
            return ("hl", None)

        if kind == "poly":
            n_poly = len(packed.polys)
            if n_poly == 0 or p <= 0.0:
                return (None, None)
            if n_poly == 1:
                xs, ys, nv, mode_int, rgba = packed.polys[0]
                self._lib.inkflow_fill_polygon_mask(
                    dst_ptr, self._paper_origin_ptr, self.W, self.H,
                    xs.ctypes.data_as(_F32_P), ys.ctypes.data_as(_F32_P),
                    nv, mode_int, rgba, float(p), self._dirty_ptr, self._num_dirty_words,
                )
            else:
                scaled = p * n_poly
                for k, (xs, ys, nv, mode_int, rgba) in enumerate(packed.polys):
                    lp = max(0.0, min(1.0, scaled - k))
                    if lp <= 0.001:
                        break
                    self._lib.inkflow_fill_polygon_mask(
                        dst_ptr, self._paper_origin_ptr, self.W, self.H,
                        xs.ctypes.data_as(_F32_P), ys.ctypes.data_as(_F32_P),
                        nv, mode_int, rgba, float(lp), self._dirty_ptr, self._num_dirty_words,
                    )
            return (None, None)

        if kind == "art":
            tip = self._draw_art_native(dst_ptr, packed, p, mark_dirty=True)
            return ("pen", tip)

        return (None, None)

    def _draw_strokes_range(
        self,
        dst_ptr: Any,
        packed: PackedStrokeBatch,
        start_stroke: int,
        end_stroke: int,
        is_partial: int,
        partial_limit: float,
    ) -> Tuple[Optional[str], Optional[Tuple[float, float, Color]]]:
        if packed.num_strokes == 0:
            return (None, None)
        self._lib.inkflow_draw_strokes_range(
            dst_ptr,
            self.W,
            self.H,
            packed.pts_x.ctypes.data_as(_F32_P),
            packed.pts_y.ctypes.data_as(_F32_P),
            packed.pts_r.ctypes.data_as(_F32_P),
            packed.prefix_len.ctypes.data_as(_F32_P),
            packed.stroke_off.ctypes.data_as(_U32_P),
            packed.stroke_rgba.ctypes.data_as(_U32_P),
            packed.stroke_len.ctypes.data_as(_F32_P),
            packed.num_strokes,
            int(start_stroke),
            int(end_stroke),
            int(is_partial),
            float(partial_limit),
            0.0,
            self._dirty_ptr,
            self._num_dirty_words,
            ctypes.byref(self._out_tx),
            ctypes.byref(self._out_ty),
            ctypes.byref(self._out_rgba),
            ctypes.byref(self._out_has),
        )
        if self._out_has.value:
            rgba = self._out_rgba.value
            col = ((rgba & 0xFF) / 255.0, ((rgba >> 8) & 0xFF) / 255.0, ((rgba >> 16) & 0xFF) / 255.0)
            return ("pen", (self._out_tx.value, self._out_ty.value, col))
        return ("pen", None)

    def _bake_remaining_item(self, idx: int) -> None:
        kind = self.items[idx][0]
        packed = self._packed[idx]
        if kind == "strokes":
            if self._active_sub_baked < packed.num_strokes:
                self._draw_strokes_range(
                    self._baked_ptr,
                    packed,
                    self._active_sub_baked,
                    packed.num_strokes,
                    0,
                    0.0,
                )
        elif kind == "poly":
            n_poly = len(packed.polys)
            for k in range(self._active_sub_baked, n_poly):
                xs, ys, nv, mode_int, rgba = packed.polys[k]
                self._lib.inkflow_fill_polygon_mask(
                    self._baked_ptr,
                    self._paper_origin_ptr,
                    self.W,
                    self.H,
                    xs.ctypes.data_as(_F32_P),
                    ys.ctypes.data_as(_F32_P),
                    nv,
                    mode_int,
                    rgba,
                    1.0,
                    self._dirty_ptr,
                    self._num_dirty_words,
                )
        elif kind == "art":
            art = packed
            if not art.finished_ink:
                unrevealed = (art.reveal_mask == 0).view(np.uint8)
                self._blit_art_rect(
                    self._baked_ptr,
                    art,
                    art.ink_bgr,
                    0,
                    0,
                    art.w,
                    art.h,
                    unrevealed,
                    art.w,
                    mark_dirty=True,
                )
                art.reveal_mask[:, :] = 255
                art.drawn_len = art.total_len
                art.finished_ink = True
            n_wash = int(art._wash_ord_sorted.size)
            if art._native_wash_baked_idx < n_wash:
                s0 = art._native_wash_baked_idx
                self._blit_art_indexed(
                    self._baked_ptr,
                    art,
                    art._wash_x[s0:],
                    art._wash_y[s0:],
                    art._wash_bgr_sorted[s0:],
                    mark_dirty=True,
                )
                art._native_wash_baked_idx = n_wash
            art._last_progress = 1.0
        else:
            self._draw_packed_item(self._baked_ptr, idx, 1.0)

    def render_frame(self, norm_t: float, offset_y: float = 0.0) -> Tuple[np.ndarray, bool]:
        """Render frame at normalized scene time ``norm_t`` in [0, 1] using dirty-tile restore."""
        norm_t = max(0.0, min(1.0, float(norm_t)))
        if norm_t < self._last_t:
            self.reset()
        self._last_t = norm_t

        # 1. Bake any newly completed items onto baked_buf (only remaining unbaked primitives)
        while self._baked_up_to < len(self.items) and norm_t >= self.items[self._baked_up_to][3]:
            self._bake_remaining_item(self._baked_up_to)
            self.baked_up_to += 1

        # 2. Sub-primitive bake for active "strokes" / "poly" / "art" item before tile restore
        active_kind: Optional[str] = None
        active_p: float = 0.0
        active_done: int = 0
        active_partial_limit: float = 0.0
        active_has_partial: bool = False
        active_poly_lp: float = 0.0
        active_art_tip: Optional[Tuple[float, float, Color]] = None
        active_art_wash_p: float = 0.0
        active_art_done_idx: int = 0
        active_art_act_idx: int = 0

        if self._baked_up_to < len(self.items):
            kind, _, t0, t1 = self.items[self._baked_up_to]
            if norm_t > t0:
                active_kind = kind
                active_p = min(1.0, (norm_t - t0) / max(1e-5, t1 - t0))
                if kind == "strokes":
                    packed = self._packed[self._baked_up_to]
                    if packed.num_strokes > 0 and active_p > 0.0:
                        target_len = np.float32(np.float32(active_p) * np.float32(packed.total_len))
                        done_count = int(np.searchsorted(packed.stroke_cum_len, target_len, side="right")) - 1
                        if done_count < 0:
                            done_count = 0
                        elif done_count > packed.num_strokes:
                            done_count = packed.num_strokes
                        if done_count > self._active_sub_baked:
                            self._draw_strokes_range(
                                self._baked_ptr,
                                packed,
                                self._active_sub_baked,
                                done_count,
                                0,
                                0.0,
                            )
                            self._active_sub_baked = done_count
                        active_done = done_count
                        if done_count < packed.num_strokes and target_len > packed.stroke_cum_len[done_count]:
                            active_has_partial = True
                            active_partial_limit = float(np.float32(target_len - packed.stroke_cum_len[done_count]))
                elif kind == "poly":
                    packed = self._packed[self._baked_up_to]
                    n_poly = len(packed.polys)
                    if n_poly > 0 and active_p > 0.0:
                        if n_poly == 1:
                            done_count = 1 if active_p >= 1.0 else 0
                            lp = active_p if done_count == 0 else 0.0
                        else:
                            scaled = active_p * n_poly
                            done_count = min(n_poly, int(math.floor(scaled)))
                            lp = max(0.0, min(1.0, scaled - done_count)) if done_count < n_poly else 0.0
                        if done_count > self._active_sub_baked:
                            for k in range(self._active_sub_baked, done_count):
                                xs, ys, nv, mode_int, rgba = packed.polys[k]
                                self._lib.inkflow_fill_polygon_mask(
                                    self._baked_ptr,
                                    self._paper_origin_ptr,
                                    self.W,
                                    self.H,
                                    xs.ctypes.data_as(_F32_P),
                                    ys.ctypes.data_as(_F32_P),
                                    nv,
                                    mode_int,
                                    rgba,
                                    1.0,
                                    self._dirty_ptr,
                                    self._num_dirty_words,
                                )
                            self._active_sub_baked = done_count
                        active_done = done_count
                        if done_count < n_poly and lp > 0.001:
                            active_has_partial = True
                            active_poly_lp = lp
                elif kind == "art":
                    art = self._packed[self._baked_up_to]
                    if active_p < art._last_progress:
                        art.reset()
                    art._last_progress = active_p
                    if active_p > 0.0:
                        if active_p < 0.82:
                            tip, dirty_rect, delta_u8 = art._advance_ink_to((active_p / 0.82) * art.total_len)
                            if dirty_rect is not None and delta_u8 is not None:
                                rx0, ry0, rx1, ry1 = dirty_rect
                                self._blit_art_rect(
                                    self._baked_ptr,
                                    art,
                                    art.ink_bgr,
                                    rx0,
                                    ry0,
                                    rx1,
                                    ry1,
                                    delta_u8,
                                    rx1 - rx0,
                                    mark_dirty=True,
                                )
                            if tip is not None:
                                active_art_tip = (tip[0], tip[1], INK)
                        else:
                            if not art.finished_ink:
                                unrevealed = (art.reveal_mask == 0).view(np.uint8)
                                self._blit_art_rect(
                                    self._baked_ptr,
                                    art,
                                    art.ink_bgr,
                                    0,
                                    0,
                                    art.w,
                                    art.h,
                                    unrevealed,
                                    art.w,
                                    mark_dirty=True,
                                )
                                art.reveal_mask[:, :] = 255
                                art.drawn_len = art.total_len
                                art.finished_ink = True
                            wash_p = min(1.0, (active_p - 0.82) / 0.18)
                            n_wash = int(art._wash_ord_sorted.size)
                            s0 = art._native_wash_baked_idx
                            if n_wash > 0:
                                if wash_p >= 1.0:
                                    idx_done = n_wash
                                    idx_act = n_wash
                                elif wash_p > 0.0:
                                    done_thresh = np.float32(wash_p * 1.18 - 0.18)
                                    active_thresh = np.float32(wash_p * 1.18)
                                    idx_done = int(np.searchsorted(art._wash_ord_sorted, done_thresh, side="right"))
                                    if idx_done < s0:
                                        idx_done = s0
                                    idx_act = int(np.searchsorted(art._wash_ord_sorted, active_thresh, side="left"))
                                    if idx_act < idx_done:
                                        idx_act = idx_done
                                else:
                                    idx_done = s0
                                    idx_act = s0
                                if idx_done > s0:
                                    self._blit_art_indexed(
                                        self._baked_ptr,
                                        art,
                                        art._wash_x[s0:idx_done],
                                        art._wash_y[s0:idx_done],
                                        art._wash_bgr_sorted[s0:idx_done],
                                        mark_dirty=True,
                                    )
                                    art._native_wash_baked_idx = idx_done
                                active_art_done_idx = idx_done
                                active_art_act_idx = idx_act
                            active_art_wash_p = wash_p

        # 3. Restore ONLY dirty 64x64 tiles from baked_buf -> frame_buf (clears dirty_bits)
        self._lib.inkflow_tile_restore(
            self._frame_ptr,
            self._baked_ptr,
            self.W,
            self.H,
            self._dirty_ptr,
            self._num_dirty_words,
        )

        # 4. Draw ONLY the single active partial primitive + pre-baked nib sprite onto frame_buf
        is_drawing = False
        if active_kind is not None:
            tool: Optional[str] = None
            tip: Optional[Tuple[float, float, Color]] = None
            if active_kind == "strokes":
                if active_has_partial:
                    packed = self._packed[self._baked_up_to]
                    tool, tip = self._draw_strokes_range(
                        self._frame_ptr,
                        packed,
                        active_done,
                        active_done,
                        1,
                        active_partial_limit,
                    )
            elif active_kind == "poly":
                if active_has_partial:
                    packed = self._packed[self._baked_up_to]
                    xs, ys, nv, mode_int, rgba = packed.polys[active_done]
                    self._lib.inkflow_fill_polygon_mask(
                        self._frame_ptr,
                        self._paper_origin_ptr,
                        self.W,
                        self.H,
                        xs.ctypes.data_as(_F32_P),
                        ys.ctypes.data_as(_F32_P),
                        nv,
                        mode_int,
                        rgba,
                        float(active_poly_lp),
                        self._dirty_ptr,
                        self._num_dirty_words,
                    )
            elif active_kind == "art":
                if active_p < 0.82:
                    tool, tip = ("pen", active_art_tip)
                elif 0.0 < active_art_wash_p < 1.0 and active_art_act_idx > active_art_done_idx:
                    art = self._packed[self._baked_up_to]
                    i0 = active_art_done_idx
                    i1 = active_art_act_idx
                    active_thresh = np.float32(active_art_wash_p * 1.18)
                    sw = np.clip(
                        (active_thresh - art._wash_ord_sorted[i0:i1]) * np.float32(1.0 / 0.18),
                        0.0,
                        1.0,
                    )[:, None]
                    band_bgr = (
                        art._wash_ink_f32_sorted[i0:i1]
                        + art._wash_delta_f32_sorted[i0:i1] * sw
                    ).astype(np.uint8)
                    self._blit_art_indexed(
                        self._frame_ptr,
                        art,
                        art._wash_x[i0:i1],
                        art._wash_y[i0:i1],
                        band_bgr,
                        mark_dirty=True,
                    )
                    tool, tip = ("pen", None)
                else:
                    tool, tip = ("pen", None)
            else:
                tool, tip = self._draw_packed_item(self._frame_ptr, self._baked_up_to, active_p)

            if tip is not None and tool in ("pen", "hl"):
                is_drawing = True
                tx, ty = tip[0], tip[1]
                if math.isfinite(tx) and math.isfinite(ty):
                    sprite = _bake_nib_sprite(tool, tip[2])
                    dst_x = int(round(tx)) - sprite.anchor_x
                    dst_y = int(round(ty)) - sprite.anchor_y
                    if dst_x < self.W and dst_y < self.H and dst_x + sprite.w > 0 and dst_y + sprite.h > 0:
                        self._lib.inkflow_blit_sprite(
                            self._frame_ptr,
                            self.W,
                            self.H,
                            sprite.bgra.ctypes.data_as(_U8_P),
                            sprite.w,
                            sprite.h,
                            sprite.row_x0.ctypes.data_as(_I32_P),
                            sprite.row_x1.ctypes.data_as(_I32_P),
                            dst_x,
                            dst_y,
                            self._dirty_ptr,
                            self._num_dirty_words,
                        )

        if self.viewport_h is not None:
            y0 = int(round(max(0.0, min(float(self.H - self.viewport_h), offset_y))))
            return self.frame_buf[y0 : y0 + self.viewport_h, :, :], is_drawing
        return self.frame_buf, is_drawing

    def render_png(self, out_path: Union[str, Path], norm_t: float = 1.0, offset_y: float = 0.0) -> Path:
        """Render a single frame at ``norm_t`` directly to a PNG file (zero OpenCV required)."""
        from PIL import Image

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        bgra, _ = self.render_frame(norm_t, offset_y=offset_y)
        rgb = bgra[:, :, [2, 1, 0]]
        Image.fromarray(rgb, mode="RGB").save(str(out))
        return out

    def render_gif(
        self,
        out_path: Union[str, Path],
        fps: int = 20,
        duration_s: float = 4.0,
        hold_end_s: float = 1.2,
        colors: int = 128,
        offset_y_fn: Optional[Callable[[float], float]] = None,
        speed: float = 1.0,
    ) -> Path:
        """Render the full animated whiteboard sequence directly to an optimized looping GIF."""
        from ._gif import StreamingGifWriter, bgra_to_pil_rgb

        if speed <= 0.0:
            raise ValueError(f"speed must be > 0, got {speed}")

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n_frames = max(2, int(round(fps * (duration_s / speed))))
        frame_ms = 1000.0 / fps

        # Sample final frame once for the shared MEDIANCUT palette, then reset for streaming
        self.reset()
        end_oy = offset_y_fn(1.0) if offset_y_fn is not None else 0.0
        ref_bgra, _ = self.render_frame(1.0, offset_y=end_oy)
        ref_rgb = bgra_to_pil_rgb(ref_bgra)
        self.reset()

        with StreamingGifWriter(out, ref_rgb, colors=colors, loop=0) as writer:
            del ref_rgb
            for i in range(n_frames):
                t = i / (n_frames - 1)
                oy = offset_y_fn(t) if offset_y_fn is not None else 0.0
                bgra, _ = self.render_frame(t, offset_y=oy)
                dur_ms = (hold_end_s * 1000.0) if (i == n_frames - 1 and hold_end_s > 0) else frame_ms
                writer.add_bgra_frame(bgra, duration_ms=dur_ms)

        return out

    def render_mp4(
        self,
        out_path: Union[str, Path],
        fps: int = 30,
        duration_s: float = 5.0,
        hold_end_s: float = 1.0,
        crf: int = 18,
        audio_path: Optional[Union[str, Path]] = None,
        offset_y_fn: Optional[Callable[[float], float]] = None,
        speed: float = 1.0,
    ) -> Path:
        """Stream frames directly to ffmpeg to encode an H.264 MP4 (optionally muxing an audio track)."""
        out_h = self.viewport_h if self.viewport_h is not None else self.H
        if speed <= 0.0:
            raise ValueError(f"speed must be > 0, got {speed}")
        n_draw = max(2, int(round(fps * (duration_s / speed))))
        n_hold = max(0, int(round(fps * hold_end_s)))

        inputs: List[Tuple[Sequence[str], Optional[Union[str, Path]]]] = [
            (
                [
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-pix_fmt", "bgra",
                    "-s", f"{self.W}x{out_h}",
                    "-r", str(fps),
                ],
                None,
            )
        ]
        output_args = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf)]
        if audio_path is not None:
            inputs.append(([], audio_path))
            output_args.extend(["-c:a", "aac", "-shortest"])

        cmd, out = build_ffmpeg_command(
            inputs=inputs,
            output_args=output_args,
            output_path=out_path,
            allow_pipe=True,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        self.reset()

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        last_bytes = b""
        for i in range(n_draw):
            t = i / (n_draw - 1)
            oy = offset_y_fn(t) if offset_y_fn is not None else 0.0
            bgra, _ = self.render_frame(t, offset_y=oy)
            last_bytes = np.ascontiguousarray(bgra).tobytes()
            proc.stdin.write(last_bytes)
        for _ in range(n_hold):
            proc.stdin.write(last_bytes)
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr}")
        return out
