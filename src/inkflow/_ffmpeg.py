"""Shared ffmpeg command builder with protocol and local-path guards."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

PathLike = Union[str, Path]

_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _reject_uri_scheme(raw: str, *, label: str) -> None:
    if not raw or not raw.strip():
        raise ValueError(f"{label} must be a non-empty local file path")
    if "\x00" in raw:
        raise ValueError(f"{label} contains NUL byte: {raw!r}")
    if _URI_SCHEME_RE.match(raw):
        # Allow Windows drive-letter paths (e.g. C:\foo or C:/foo) on Windows only.
        if not (os.name == "nt" and len(raw) >= 3 and raw[1] == ":" and raw[2] in ("\\", "/")):
            raise ValueError(f"Unsupported URI scheme in {label}: {raw!r}")


def validate_local_input_path(path: PathLike, *, label: str = "input path") -> Path:
    """Validate that *path* is an existing regular local file without a URI scheme."""
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise ValueError(f"{label} must be a string or Path")
    _reject_uri_scheme(raw, label=label)
    resolved = Path(raw).resolve()
    if not resolved.is_file():
        raise ValueError(f"{label} does not exist or is not a regular local file: {path!r}")
    return resolved


def validate_local_output_path(path: PathLike, *, label: str = "output path") -> Path:
    """Validate and resolve a local output path without a URI scheme."""
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise ValueError(f"{label} must be a string or Path")
    _reject_uri_scheme(raw, label=label)
    resolved = Path(raw).resolve()
    if resolved.is_dir():
        raise ValueError(f"{label} points to a directory, not a file: {path!r}")
    return resolved


def ffmpeg_file_arg(path: Path) -> str:
    """Format a resolved local Path as an explicit ``file:`` ffmpeg argument."""
    return f"file:{path.resolve()}"


def build_ffmpeg_command(
    *,
    inputs: Sequence[Tuple[Sequence[str], Optional[PathLike]]],
    output_args: Sequence[str],
    output_path: PathLike,
    allow_pipe: bool = False,
    overwrite: bool = True,
) -> Tuple[List[str], Path]:
    """Build a guarded ``ffmpeg`` argv list and return ``(cmd, resolved_output_path)``.

    Each entry in *inputs* is ``(pre_input_args, input_path)`` where
    ``input_path is None`` represents stdin piping (``-i pipe:0``), which
    requires ``allow_pipe=True``. All local file inputs are validated as
    existing regular files and passed with explicit ``file:`` prefixes.
    ``-protocol_whitelist`` is placed before every ``-i`` input option so
    ``ffmpeg`` restricts protocols to ``file,pipe`` (for stdin pipe inputs)
    or ``file`` (for local file inputs).
    """
    pipe_whitelist = "file,pipe" if allow_pipe else "file"
    resolved_out = validate_local_output_path(output_path, label="output path")

    cmd: List[str] = ["ffmpeg"]
    if overwrite:
        cmd.append("-y")

    for pre_args, inp in inputs:
        if inp is None:
            if not allow_pipe:
                raise ValueError("stdin pipe input requires allow_pipe=True")
            cmd.extend(["-protocol_whitelist", pipe_whitelist])
            cmd.extend(pre_args)
            cmd.extend(["-i", "pipe:0"])
        else:
            resolved_in = validate_local_input_path(inp, label="input path")
            cmd.extend(["-protocol_whitelist", "file"])
            cmd.extend(pre_args)
            cmd.extend(["-i", ffmpeg_file_arg(resolved_in)])

    cmd.extend(output_args)
    cmd.append(ffmpeg_file_arg(resolved_out))
    return cmd, resolved_out
