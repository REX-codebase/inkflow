"""Multi-scene zero-copy storyboard sequencer and transition engine (InkFlow v0.6.0, Spec 03)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from ._ffmpeg import build_ffmpeg_command, validate_local_input_path, validate_local_output_path
from .layout import NotebookCanvas, _smoothstep
from .scene import CadenceProfile, IncrementalWhiteboardScene, resolve_cadence


@dataclass(frozen=True)
class Transition:
    """Inter-scene transition descriptor for ``Storyboard``."""

    kind: str  # "crossfade" | "paper_slide" | "ink_hold"
    duration_s: float = 0.55
    direction: str = "left"  # for paper_slide: "left" | "right" | "up" | "down"

    @classmethod
    def CROSSFADE(cls, duration_s: float = 0.6) -> "Transition":
        return cls(kind="crossfade", duration_s=max(0.05, float(duration_s)))

    @classmethod
    def PAPER_SLIDE(cls, duration_s: float = 0.55, direction: str = "left") -> "Transition":
        if direction not in ("left", "right", "up", "down"):
            raise ValueError(f"direction must be 'left', 'right', 'up', or 'down', got {direction!r}")
        return cls(kind="paper_slide", duration_s=max(0.05, float(duration_s)), direction=direction)

    @classmethod
    def INK_HOLD(cls, duration_s: float = 0.7) -> "Transition":
        return cls(kind="ink_hold", duration_s=max(0.05, float(duration_s)))


@dataclass
class StoryboardEntry:
    """A single scene segment inside a ``Storyboard``."""

    source: Union[NotebookCanvas, IncrementalWhiteboardScene]
    duration_s: Optional[float] = None
    hold_end_s: float = 0.5
    speed: float = 1.0
    glyph_px_per_sec: Optional[float] = None
    cadence: Optional[Union[str, CadenceProfile]] = None
    offset_y_fn: Optional[Callable[[float], float]] = None
    audio_path: Optional[Union[str, Path]] = None
    transition_after: Optional[Transition] = None


def _fit_frame(bgra: np.ndarray, W: int, H: int) -> np.ndarray:
    """Ensure a BGRA frame matches target ``(H, W, 4)`` dimensions."""
    if bgra.shape[0] == H and bgra.shape[1] == W:
        return np.ascontiguousarray(bgra)
    return np.ascontiguousarray(cv2.resize(bgra, (W, H), interpolation=cv2.INTER_AREA))


def _blend_transition_frame(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    trans: Transition,
    u: float,
) -> np.ndarray:
    """Compute a single BGRA transition frame at normalized progress ``u`` in [0, 1]."""
    H, W = frame_a.shape[:2]
    if trans.kind == "ink_hold":
        return frame_a
    if trans.kind == "crossfade":
        alpha = _smoothstep(u)
        out = cv2.addWeighted(frame_a, 1.0 - alpha, frame_b, alpha, 0.0)
        out[:, :, 3] = 255
        return out
    if trans.kind == "paper_slide":
        s = _smoothstep(u)
        out = np.empty_like(frame_a)
        if trans.direction == "left":
            shift = int(round(s * W))
            if shift <= 0:
                return frame_a
            if shift >= W:
                return frame_b
            out[:, : W - shift, :] = frame_a[:, shift:, :]
            out[:, W - shift :, :] = frame_b[:, :shift, :]
            # Subtle paper sheet edge shadow along the seam
            seam = W - shift
            for k in range(1, min(14, seam + 1)):
                fac = 1.0 - 0.14 * (1.0 - k / 14.0)
                out[:, seam - k, :3] = (out[:, seam - k, :3].astype(np.float32) * fac).astype(np.uint8)
            return out
        if trans.direction == "right":
            shift = int(round(s * W))
            if shift <= 0:
                return frame_a
            if shift >= W:
                return frame_b
            out[:, shift:, :] = frame_a[:, : W - shift, :]
            out[:, :shift, :] = frame_b[:, W - shift :, :]
            return out
        if trans.direction == "up":
            shift = int(round(s * H))
            if shift <= 0:
                return frame_a
            if shift >= H:
                return frame_b
            out[: H - shift, :, :] = frame_a[shift:, :, :]
            out[H - shift :, :, :] = frame_b[:shift, :, :]
            return out
        # down
        shift = int(round(s * H))
        if shift <= 0:
            return frame_a
        if shift >= H:
            return frame_b
        out[shift:, :, :] = frame_a[: H - shift, :, :]
        out[:shift, :, :] = frame_b[H - shift :, :, :]
        return out
    return frame_b


class Storyboard:
    """Stitches heterogeneous ``NotebookCanvas`` & ``IncrementalWhiteboardScene`` scenes into one stream.

    Streams frames zero-copy directly into a single ``ffmpeg`` BGRA stdin pipe
    with zero temporary video files on disk, supporting ``CROSSFADE``,
    ``PAPER_SLIDE``, and ``INK_HOLD`` transitions plus optional per-scene audio sync.
    """

    def __init__(
        self,
        items: Optional[Sequence[Union[NotebookCanvas, IncrementalWhiteboardScene, StoryboardEntry, Transition]]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: int = 30,
        cadence: Optional[Union[str, CadenceProfile]] = None,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = int(fps)
        self.cadence = resolve_cadence(cadence) if cadence is not None else None
        self.entries: List[StoryboardEntry] = []
        if items:
            for obj in items:
                if isinstance(obj, Transition):
                    if not self.entries:
                        raise ValueError("A Transition cannot appear before the first scene in Storyboard")
                    self.entries[-1].transition_after = obj
                elif isinstance(obj, StoryboardEntry):
                    self.entries.append(obj)
                else:
                    self.entries.append(StoryboardEntry(source=obj))

    def add(
        self,
        scene: Union[NotebookCanvas, IncrementalWhiteboardScene],
        duration_s: Optional[float] = None,
        hold_end_s: float = 0.5,
        speed: float = 1.0,
        glyph_px_per_sec: Optional[float] = None,
        cadence: Optional[Union[str, CadenceProfile]] = None,
        offset_y_fn: Optional[Callable[[float], float]] = None,
        audio_path: Optional[Union[str, Path]] = None,
        transition: Optional[Transition] = None,
    ) -> "Storyboard":
        """Append a scene (``NotebookCanvas`` or ``IncrementalWhiteboardScene``) to the storyboard."""
        self.entries.append(
            StoryboardEntry(
                source=scene,
                duration_s=duration_s,
                hold_end_s=hold_end_s,
                speed=speed,
                glyph_px_per_sec=glyph_px_per_sec,
                cadence=cadence,
                offset_y_fn=offset_y_fn,
                audio_path=audio_path,
                transition_after=transition,
            )
        )
        return self

    def _compile_entries(
        self,
    ) -> Tuple[int, int, List[Tuple[IncrementalWhiteboardScene, float, float, Optional[Callable[[float], float]], Optional[Union[str, Path]], Optional[Transition]]]]:
        if not self.entries:
            raise ValueError("Storyboard has no scenes to render")

        compiled = []
        target_w = self.width
        target_h = self.height

        for entry in self.entries:
            if entry.speed <= 0.0:
                raise ValueError(f"speed must be > 0, got {entry.speed}")
            if isinstance(entry.source, NotebookCanvas):
                eff_cadence = entry.cadence if entry.cadence is not None else self.cadence
                sc, rec_dur, auto_oy = entry.source.build_scene(
                    glyph_px_per_sec=entry.glyph_px_per_sec,
                    cadence=eff_cadence,
                )
                dur = (rec_dur if entry.duration_s is None else entry.duration_s) / entry.speed
                oy_fn = entry.offset_y_fn if entry.offset_y_fn is not None else auto_oy
            else:
                sc = entry.source
                dur = (4.0 if entry.duration_s is None else entry.duration_s) / entry.speed
                oy_fn = entry.offset_y_fn

            sc_h = sc.viewport_h if sc.viewport_h is not None else sc.H
            if target_w is None:
                target_w = sc.W
            if target_h is None:
                target_h = sc_h
            compiled.append((sc, max(0.05, dur), max(0.0, entry.hold_end_s), oy_fn, entry.audio_path, entry.transition_after))

        assert target_w is not None and target_h is not None
        return target_w, target_h, compiled

    def iter_frames(self, fps: Optional[int] = None) -> Iterator[np.ndarray]:
        """Yield ``(H, W, 4)`` uint8 BGRA frames across all scenes and transitions."""
        eff_fps = int(fps or self.fps)
        W, H, compiled = self._compile_entries()
        n_scenes = len(compiled)

        # Pre-reset scenes
        for sc, _, _, _, _, _ in compiled:
            sc.reset()

        for idx, (sc, dur_s, hold_s, oy_fn, _, trans) in enumerate(compiled):
            n_draw = max(2, int(round(eff_fps * dur_s)))
            n_hold = max(0, int(round(eff_fps * hold_s)))
            last_frame: Optional[np.ndarray] = None

            for i in range(n_draw):
                t = i / (n_draw - 1)
                oy = oy_fn(t) if oy_fn is not None else 0.0
                raw, _ = sc.render_frame(t, offset_y=oy)
                last_frame = _fit_frame(raw, W, H).copy()
                yield last_frame

            assert last_frame is not None
            for _ in range(n_hold):
                yield last_frame

            if idx + 1 < n_scenes and trans is not None:
                next_sc, _, _, next_oy_fn, _, _ = compiled[idx + 1]
                next_oy = next_oy_fn(0.0) if next_oy_fn is not None else 0.0
                next_raw, _ = next_sc.render_frame(0.0, offset_y=next_oy)
                next_first = _fit_frame(next_raw, W, H).copy()
                next_sc.reset()

                n_trans = max(2, int(round(eff_fps * trans.duration_s)))
                for k in range(1, n_trans + 1):
                    u = k / n_trans
                    yield _blend_transition_frame(last_frame, next_first, trans, u)

    def render_mp4(
        self,
        out_path: Union[str, Path],
        fps: Optional[int] = None,
        crf: int = 18,
        audio_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Stream all scenes and transitions zero-copy into a single ffmpeg H.264 MP4."""
        eff_fps = int(fps or self.fps)
        out = validate_local_output_path(out_path, label="output path")
        validated_audio = (
            validate_local_input_path(audio_path, label="audio_path")
            if audio_path is not None
            else None
        )
        W, H, compiled = self._compile_entries()

        per_scene_audio = [ap for _, _, _, _, ap, _ in compiled]
        has_per_scene_audio = any(ap is not None for ap in per_scene_audio) and validated_audio is None

        inputs: List[Tuple[Sequence[str], Optional[Union[str, Path]]]] = [
            (
                [
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-pix_fmt", "bgra",
                    "-s", f"{W}x{H}",
                    "-r", str(eff_fps),
                ],
                None,
            )
        ]

        if validated_audio is not None:
            inputs.append(([], validated_audio))
            output_args = ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-c:a", "aac", "-shortest"]
        elif has_per_scene_audio:
            # Build concatenated audio filter_complex aligned to each scene's duration + transition
            filter_parts: List[str] = []
            concat_labels: List[str] = []
            input_idx = 1
            for s_idx, (_, dur_s, hold_s, _, ap, trans) in enumerate(compiled):
                seg_dur = dur_s + hold_s
                if s_idx + 1 < len(compiled) and trans is not None:
                    seg_dur += trans.duration_s
                lbl = f"a{s_idx}"
                if ap is not None:
                    inputs.append(([], ap))
                    filter_parts.append(
                        f"[{input_idx}:a]apad=whole_dur={seg_dur:.4f},atrim=0:{seg_dur:.4f},asetpts=PTS-STARTPTS[{lbl}]"
                    )
                    input_idx += 1
                else:
                    filter_parts.append(
                        f"anullsrc=r=44100:cl=stereo:d={seg_dur:.4f},asetpts=PTS-STARTPTS[{lbl}]"
                    )
                concat_labels.append(f"[{lbl}]")
            filter_parts.append(f"{''.join(concat_labels)}concat=n={len(compiled)}:v=0:a=1[aout]")
            output_args = [
                "-filter_complex", ";".join(filter_parts),
                "-map", "0:v:0",
                "-map", "[aout]",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", str(crf),
                "-c:a", "aac",
                "-shortest",
            ]
        else:
            output_args = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf)]

        cmd, out = build_ffmpeg_command(
            inputs=inputs,
            output_args=output_args,
            output_path=out,
            allow_pipe=True,
        )
        out.parent.mkdir(parents=True, exist_ok=True)

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for frame in self.iter_frames(fps=eff_fps):
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr}")
        return out

    def render_gif(
        self,
        out_path: Union[str, Path],
        fps: Optional[int] = None,
        colors: int = 128,
    ) -> Path:
        """Render all scenes and transitions into an optimized looping GIF."""
        from ._gif import StreamingGifWriter, bgra_to_pil_rgb

        eff_fps = int(fps or min(self.fps, 20))
        W, H, compiled = self._compile_entries()
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        frame_ms = 1000.0 / eff_fps

        # Sample final compiled scene at t=1.0 for the shared MEDIANCUT palette
        last_sc, _, _, last_oy_fn, _, _ = compiled[-1]
        last_sc.reset()
        end_oy = last_oy_fn(1.0) if last_oy_fn is not None else 0.0
        raw_ref, _ = last_sc.render_frame(1.0, offset_y=end_oy)
        ref_rgb = bgra_to_pil_rgb(_fit_frame(raw_ref, W, H))
        last_sc.reset()

        with StreamingGifWriter(out, ref_rgb, colors=colors, loop=0) as writer:
            del ref_rgb
            for bgra in self.iter_frames(fps=eff_fps):
                writer.add_bgra_frame(bgra, duration_ms=frame_ms)
            if writer.input_frames == 0:
                writer._abort()
                out.unlink(missing_ok=True)
                raise ValueError("Storyboard produced zero frames")

        return out
