"""Shared streaming GIF89a encoder with zero-copy BGRX conversion.

Replaces NumPy fancy-indexing (``bgra[:, :, [2, 1, 0]]``) and full-animation
in-RAM frame buffering with:
- Pillow's native ``BGRX`` raw decoder (``Image.frombytes``),
- upfront ``MEDIANCUT`` Global Color Table extraction,
- single-frame quantization (``dither=Image.Dither.NONE``) with immediate RGB
  release,
- consecutive identical frame collapsing by summed duration, and
- dirty bounding-box delta compression with a spare palette transparency index
  streamed directly to disk using only public Pillow APIs.
"""

from __future__ import annotations

import io
import struct
import sys
from pathlib import Path
from typing import BinaryIO, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageChops

_GIF89A_HEADER = b"GIF89a"
_GIF_TRAILER = b"\x3B"
_NETSCAPE_LOOP_PREFIX = b"\x21\xFF\x0BNETSCAPE2.0\x03\x01"
_BGR_MASK_U32 = np.uint32(0x00FFFFFF if sys.byteorder == "little" else 0xFFFFFF00)


def bgra_to_pil_rgb(bgra: np.ndarray) -> Image.Image:
    """Convert an ``(H, W, 4)`` uint8 BGRA array to a PIL RGB image via ``BGRX``."""
    h, w = int(bgra.shape[0]), int(bgra.shape[1])
    buf = np.ascontiguousarray(bgra)
    return Image.frombytes("RGB", (w, h), memoryview(buf), "raw", "BGRX")


def _find_bgra_dirty_bbox(
    cur_bgra: np.ndarray,
    prev_bgra: np.ndarray,
) -> Optional[Tuple[int, int, int, int]]:
    """Return ``(left, top, right, bottom)`` where BGR channels differ, or ``None``.

    Both inputs must be C-contiguous ``(H, W, 4)`` uint8 arrays of the same shape.
    The fourth alpha byte is masked out to match ``BGRX`` conversion semantics.
    """
    h, w = int(cur_bgra.shape[0]), int(cur_bgra.shape[1])
    if h == 0 or w == 0:
        return None
    cur_u32 = cur_bgra.view(np.uint32).reshape(h, w)
    prev_u32 = prev_bgra.view(np.uint32).reshape(h, w)

    neq = cur_u32 != prev_u32
    row_any = neq.any(axis=1)
    if not row_any.any():
        return None

    top = int(np.argmax(row_any))
    bottom = h - int(np.argmax(row_any[::-1]))

    sub_diff = ((cur_u32[top:bottom] ^ prev_u32[top:bottom]) & _BGR_MASK_U32) != 0
    sub_row_any = sub_diff.any(axis=1)
    if not sub_row_any.any():
        return None

    sub_top = int(np.argmax(sub_row_any))
    sub_bottom = (bottom - top) - int(np.argmax(sub_row_any[::-1]))
    col_any = sub_diff[sub_top:sub_bottom].any(axis=0)
    left = int(np.argmax(col_any))
    right = w - int(np.argmax(col_any[::-1]))
    return (left, top + sub_top, right, top + sub_bottom)


def _extract_lzw_payload(single_frame_gif: bytes) -> bytes:
    """Extract the LZW minimum code size and sub-blocks from a single-frame GIF."""
    n = len(single_frame_gif)
    if n < 14:
        raise ValueError("Truncated single-frame GIF payload from Pillow")

    # Skip 6-byte header + 7-byte Logical Screen Descriptor
    packed_lsd = single_frame_gif[10]
    pos = 13
    if packed_lsd & 0x80:
        gct_entries = 1 << ((packed_lsd & 0x07) + 1)
        pos += 3 * gct_entries

    # Walk blocks until the Image Descriptor (0x2C)
    while pos < n:
        block_id = single_frame_gif[pos]
        if block_id == 0x2C:
            # Image Descriptor is 10 bytes: 0x2C + x(2) + y(2) + w(2) + h(2) + packed(1)
            if pos + 10 > n:
                raise ValueError("Truncated GIF Image Descriptor")
            packed_img = single_frame_gif[pos + 9]
            pos += 10
            if packed_img & 0x80:
                lct_entries = 1 << ((packed_img & 0x07) + 1)
                pos += 3 * lct_entries

            # Next byte is LZW Minimum Code Size, followed by sub-blocks until 0x00
            lzw_start = pos
            if pos >= n:
                raise ValueError("Missing LZW minimum code size")
            pos += 1
            while pos < n:
                sub_len = single_frame_gif[pos]
                pos += 1
                if sub_len == 0:
                    return single_frame_gif[lzw_start:pos]
                pos += sub_len
            raise ValueError("Unterminated GIF LZW sub-block stream")
        elif block_id == 0x21:
            # Extension block: 0x21, label(1), then sub-blocks until 0x00
            pos += 2
            while pos < n:
                sub_len = single_frame_gif[pos]
                pos += 1
                if sub_len == 0:
                    break
                pos += sub_len
        elif block_id == 0x3B:
            break
        else:
            raise ValueError(f"Unexpected GIF block introducer: 0x{block_id:02x}")

    raise ValueError("No Image Descriptor found in single-frame GIF payload")


class StreamingGifWriter:
    """Constant-memory streaming GIF89a writer using public Pillow APIs.

    Holds at most two quantized ``P``-mode frames in memory (the previously
    flushed frame and the current pending frame) while streaming delta-encoded
    GIF89a blocks directly to disk.
    """

    def __init__(
        self,
        out_path: Union[str, Path],
        reference_rgb: Image.Image,
        *,
        colors: int = 128,
        loop: Optional[int] = 0,
    ) -> None:
        if colors < 2 or colors > 256:
            raise ValueError(f"colors must be in [2, 256], got {colors}")

        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width, self.height = reference_rgb.size
        self.colors = int(colors)
        self.loop = loop

        # Build shared MEDIANCUT palette once from the reference frame
        self._palette_img = reference_rgb.quantize(
            colors=self.colors,
            method=Image.Quantize.MEDIANCUT,
        )
        raw_palette = self._palette_img.getpalette() or [0, 0, 0]
        n_palette = len(raw_palette) // 3
        if n_palette < 1:
            raw_palette = [0, 0, 0]
            n_palette = 1

        # Reserve a spare palette index for delta transparency whenever < 256 colors are used
        if n_palette < 256:
            self._transparent_idx: Optional[int] = n_palette
            max_idx = n_palette
        else:
            self._transparent_idx = None
            max_idx = 255

        bits = max(1, max_idx.bit_length())
        self._gct_size = 1 << bits
        gct_size_exp = bits - 1  # 0..7 => 2..256 entries

        gct_list = list(raw_palette[: 3 * self._gct_size])
        if len(gct_list) < 3 * self._gct_size:
            gct_list.extend([0] * (3 * self._gct_size - len(gct_list)))
        self._gct_bytes = bytes(gct_list)

        # Open output file and write GIF89a Header + LSD + GCT + optional NETSCAPE2.0 loop block
        self._fh: Optional[BinaryIO] = open(self.out_path, "wb")
        self._closed = False

        # Packed LSD byte: GCT flag (0x80) | 8-bit color resolution (0x70) | gct_size_exp
        packed_lsd = 0x80 | 0x70 | (gct_size_exp & 0x07)
        self._fh.write(_GIF89A_HEADER)
        self._fh.write(struct.pack("<HHBBB", self.width, self.height, packed_lsd, 0, 0))
        self._fh.write(self._gct_bytes)
        if self.loop is not None:
            self._fh.write(_NETSCAPE_LOOP_PREFIX + struct.pack("<H", int(self.loop)) + b"\x00")

        # Streaming state: only two quantized frames alive at any time
        self._written_frame: Optional[Image.Image] = None
        self._pending_frame: Optional[Image.Image] = None
        self._pending_bgra: Optional[np.ndarray] = None
        self._pending_bbox: Optional[Tuple[int, int, int, int]] = None
        self._pending_ms: float = 0.0
        self._carry_ms: float = 0.0

        self.input_frames: int = 0
        self.written_frames: int = 0

    def __enter__(self) -> "StreamingGifWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self._abort()
        else:
            self.close()

    def add_bgra_frame(self, bgra: np.ndarray, duration_ms: float) -> None:
        """Convert a BGRA frame via ``BGRX``, quantize, and stream into the GIF."""
        if self._closed:
            raise ValueError("Cannot add frames to a closed StreamingGifWriter")
        if bgra.ndim != 3 or bgra.shape[2] != 4:
            raise ValueError(f"Expected (H, W, 4) BGRA array, got shape {bgra.shape}")
        h, w = int(bgra.shape[0]), int(bgra.shape[1])
        if (w, h) != (self.width, self.height):
            raise ValueError(
                f"Frame size {(w, h)} does not match GIF canvas {(self.width, self.height)}"
            )

        bgra_contig = np.ascontiguousarray(bgra, dtype=np.uint8)

        # First frame or snapshot invalidated by direct add_rgb_frame: quantize full frame
        if self._pending_frame is None or self._pending_bgra is None:
            rgb = bgra_to_pil_rgb(bgra_contig)
            try:
                self._ingest_rgb_frame(rgb, duration_ms=duration_ms)
            finally:
                del rgb
            self._pending_bgra = np.array(bgra_contig, copy=True)
            return

        dirty_box = _find_bgra_dirty_bbox(bgra_contig, self._pending_bgra)
        if dirty_box is None:
            # Identical BGR pixels (or alpha-only edits): collapse without converting/quantizing
            self.input_frames += 1
            self._pending_ms += float(duration_ms)
            return

        left, top, right, bottom = dirty_box
        # Fall back to full-frame quantization when > 75% of the canvas changed
        if (right - left) * (bottom - top) * 4 > self.width * self.height * 3:
            rgb = bgra_to_pil_rgb(bgra_contig)
            try:
                changed = self._ingest_rgb_frame(rgb, duration_ms=duration_ms)
            finally:
                del rgb
            if changed:
                np.copyto(self._pending_bgra, bgra_contig)
            return

        # Quantize only the dirty crop and verify against the pending quantized crop
        crop_rgb = bgra_to_pil_rgb(bgra_contig[top:bottom, left:right])
        try:
            q_crop = crop_rgb.quantize(palette=self._palette_img, dither=Image.Dither.NONE)
        finally:
            del crop_rgb

        self.input_frames += 1
        prev_crop = self._pending_frame.crop(dirty_box)
        crop_diff = ImageChops.difference(q_crop, prev_crop).getbbox()
        if crop_diff is None:
            # Palette-equivalent change: collapse duration without flushing
            self._pending_ms += float(duration_ms)
            return

        dl, dt, dr, db = crop_diff
        exact_bbox = (left + dl, top + dt, left + dr, top + db)

        # Flush pending frame, then copy before patching so _written_frame is never mutated
        self._flush_pending()
        new_pending = self._pending_frame.copy()
        new_pending.paste(q_crop, (left, top))
        self._written_frame = self._pending_frame
        self._pending_frame = new_pending
        self._pending_bbox = exact_bbox
        self._pending_ms = float(duration_ms)
        self._pending_bgra[top:bottom, left:right] = bgra_contig[top:bottom, left:right]

    def add_rgb_frame(self, rgb: Image.Image, duration_ms: float) -> None:
        """Quantize a PIL RGB frame against the shared palette and stream into the GIF."""
        if self._closed:
            raise ValueError("Cannot add frames to a closed StreamingGifWriter")
        if rgb.size != (self.width, self.height):
            raise ValueError(
                f"Frame size {rgb.size} does not match GIF canvas {(self.width, self.height)}"
            )
        self._pending_bgra = None
        self._ingest_rgb_frame(rgb, duration_ms=duration_ms)

    def _ingest_rgb_frame(self, rgb: Image.Image, duration_ms: float) -> bool:
        """Quantize a full PIL RGB frame and update pending/written state.

        Returns ``True`` when the pending frame was initialized or replaced, or
        ``False`` when the frame collapsed into the existing pending frame.
        """
        q = rgb.quantize(palette=self._palette_img, dither=Image.Dither.NONE)
        self.input_frames += 1

        if self._pending_frame is None:
            self._pending_frame = q
            self._pending_bbox = None
            self._pending_ms = float(duration_ms)
            return True

        diff_bbox = ImageChops.difference(q, self._pending_frame).getbbox()
        if diff_bbox is None:
            # Consecutive identical frame: collapse by summing duration
            self._pending_ms += float(duration_ms)
            return False

        # Flush the pending frame before advancing
        self._flush_pending()
        self._written_frame = self._pending_frame
        self._pending_frame = q
        self._pending_bbox = diff_bbox
        self._pending_ms = float(duration_ms)
        return True

    def extend_last_frame(self, extra_ms: float) -> None:
        """Add ``extra_ms`` to the currently pending (final) frame duration."""
        if self._closed:
            raise ValueError("Cannot extend frame on a closed StreamingGifWriter")
        if self._pending_frame is not None and extra_ms > 0.0:
            self._pending_ms += float(extra_ms)

    def _flush_pending(self) -> None:
        if self._pending_frame is None or self._fh is None:
            return

        frame = self._pending_frame
        use_transparency = False

        if self._written_frame is None or self._pending_bbox is None:
            left, top, right, bottom = 0, 0, self.width, self.height
            sub = frame
        else:
            left, top, right, bottom = self._pending_bbox
            sub = frame.crop(self._pending_bbox)
            if self._transparent_idx is not None:
                prev_sub = self._written_frame.crop(self._pending_bbox)
                sub_arr = np.array(sub, copy=True)
                prev_arr = np.asarray(prev_sub)
                unchanged = sub_arr == prev_arr
                if unchanged.any():
                    sub_arr[unchanged] = self._transparent_idx
                    sub = Image.fromarray(sub_arr, mode="P")
                    sub.putpalette(self._gct_bytes)
                    use_transparency = True

        # Encode cropped frame to LZW using Pillow's public Image.save API
        buf = io.BytesIO()
        sub.save(buf, format="GIF", optimize=False, interlace=False)
        lzw_payload = _extract_lzw_payload(buf.getvalue())

        # Convert duration to GIF centiseconds (10 ms units) with carry-over to avoid drift
        total_ms = self._pending_ms + self._carry_ms
        delay_cs = min(65535, max(1, int(round(total_ms / 10.0))))
        self._carry_ms = total_ms - delay_cs * 10.0

        # Graphic Control Extension: disposal=1 (do not dispose -> 0x04) + optional transparency (0x01)
        gce_packed = 0x04 | (0x01 if use_transparency else 0x00)
        trans_index = self._transparent_idx if (use_transparency and self._transparent_idx is not None) else 0
        self._fh.write(
            struct.pack("<BBBBHBB", 0x21, 0xF9, 0x04, gce_packed, delay_cs, trans_index, 0x00)
        )

        # Image Descriptor (uses Global Color Table => packed=0x00)
        self._fh.write(
            struct.pack("<BHHHHB", 0x2C, left, top, right - left, bottom - top, 0x00)
        )

        # LZW Minimum Code Size + sub-blocks + block terminator
        self._fh.write(lzw_payload)
        self.written_frames += 1

    def close(self) -> None:
        """Flush any pending frame, write the GIF89a trailer, and close the file."""
        if self._closed:
            return
        try:
            self._flush_pending()
            if self._fh is not None:
                self._fh.write(_GIF_TRAILER)
                self._fh.close()
        finally:
            self._fh = None
            self._pending_frame = None
            self._pending_bgra = None
            self._written_frame = None
            self._closed = True

    def _abort(self) -> None:
        """Close file handle without flushing after an exception."""
        if self._closed:
            return
        try:
            if self._fh is not None:
                self._fh.close()
        finally:
            self._fh = None
            self._pending_frame = None
            self._pending_bgra = None
            self._written_frame = None
            self._closed = True
