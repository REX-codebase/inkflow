"""Shared zero-copy BGRA frame streaming helper for FFmpeg MP4 pipes."""

from __future__ import annotations

import subprocess
from typing import BinaryIO, Iterable, Sequence

import numpy as np


def write_bgra_frame(stream: BinaryIO, frame: np.ndarray) -> None:
    """Write a BGRA NumPy frame to ``stream`` without intermediate ``.tobytes()`` copies."""
    buf = frame if frame.flags.c_contiguous else np.ascontiguousarray(frame)
    with memoryview(buf) as raw_view:
        with raw_view.cast("B") as byte_view:
            stream.write(byte_view)


def stream_bgra_to_mp4(cmd: Sequence[str], frames: Iterable[np.ndarray]) -> None:
    """Launch ``ffmpeg`` with ``cmd`` and stream ``frames`` zero-copy to its stdin pipe."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    stderr_bytes: bytes = b""
    rc: int = 0
    try:
        for frame in frames:
            write_bgra_frame(proc.stdin, frame)
    finally:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        if proc.stderr is not None:
            try:
                raw_stderr = proc.stderr.read()
                if isinstance(raw_stderr, (bytes, bytearray)):
                    stderr_bytes = bytes(raw_stderr)
                elif raw_stderr is not None:
                    stderr_bytes = str(raw_stderr).encode("utf-8", errors="replace")
            finally:
                proc.stderr.close()
        rc = proc.wait()
    if rc != 0:
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr}")
