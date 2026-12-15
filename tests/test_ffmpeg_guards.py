"""Unit tests for centralized ffmpeg protocol and path guards."""

from __future__ import annotations

import io
import os
import wave
from pathlib import Path
from typing import Any, List
from unittest import mock

import numpy as np
import pytest

from inkflow._ffmpeg import (
    build_ffmpeg_command,
    ffmpeg_file_arg,
    validate_local_input_path,
    validate_local_output_path,
)
from inkflow.layout import NotebookCanvas
from inkflow.mathjax import build_mathjax_strokes
from inkflow.native_backend import NativeWhiteboardScene, create_notebook_paper_native, native_available
from inkflow.palette import INK
from inkflow.scene import IncrementalWhiteboardScene, schedule_sequential
from inkflow.story import StoryCanvas
from inkflow.storyboard import Storyboard
from inkflow.surface import create_notebook_paper_surface
from inkflow.voice import _normalize_to_wav, analyze_voice_clips
from inkflow.webpage import WebpageCanvas


def _write_tiny_wav(path: Path, sample_rate: int = 24000, duration_s: float = 0.05) -> Path:
    n = max(1, int(round(sample_rate * duration_s)))
    data = np.zeros(n, dtype=np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())
    return path


class _FakePopen:
    """Minimal subprocess.Popen stub that captures the ffmpeg command."""

    def __init__(self, cmd: List[str], **kwargs: Any) -> None:
        self.cmd = list(cmd)
        self.kwargs = kwargs
        self.stdin = io.BytesIO()
        self.stderr = io.BytesIO(b"")

    def wait(self) -> int:
        return 0


def _assert_guarded_ffmpeg_cmd(
    cmd: List[str],
    *,
    expect_pipe: bool,
    expected_output: Path,
    expected_inputs: List[Path],
) -> None:
    assert cmd[0] == "ffmpeg"
    assert "-protocol_whitelist" in cmd

    # Every -i must be preceded by a -protocol_whitelist option in its input group.
    seen_inputs: List[str] = []
    current_wl: str | None = None
    i = 0
    while i < len(cmd):
        tok = cmd[i]
        if tok == "-protocol_whitelist":
            assert i + 1 < len(cmd)
            current_wl = cmd[i + 1]
            assert current_wl in ({"file", "file,pipe"} if expect_pipe else {"file"})
            i += 2
            continue
        if tok == "-i":
            assert i + 1 < len(cmd)
            inp = cmd[i + 1]
            assert current_wl is not None, f"Missing -protocol_whitelist before -i {inp!r} in {cmd}"
            if inp == "pipe:0":
                assert expect_pipe, f"Unexpected stdin pipe in non-piped command: {cmd}"
                assert current_wl == "file,pipe"
            else:
                assert current_wl == "file"
                assert inp.startswith("file:"), f"Input arg must use file: prefix, got {inp!r}"
            seen_inputs.append(inp)
            current_wl = None
            i += 2
            continue
        i += 1

    if expect_pipe:
        assert "pipe:0" in seen_inputs
    else:
        assert "pipe:0" not in seen_inputs

    file_inputs = [s for s in seen_inputs if s != "pipe:0"]
    assert file_inputs == [f"file:{p.resolve()}" for p in expected_inputs]

    # Output path must be the final argument with an explicit file: prefix.
    assert cmd[-1] == f"file:{expected_output.resolve()}"
    assert not cmd[-1].startswith("-")


def _make_cairo_scene() -> IncrementalWhiteboardScene:
    _, paper = create_notebook_paper_surface(64, 64, ruled=False)
    strokes, _, _ = build_mathjax_strokes("x", x=10, y=32, size=18, color=INK)
    return IncrementalWhiteboardScene(
        paper,
        schedule_sequential([("strokes", strokes, 1.0)]),
        W=64,
        H=64,
        backend="cairo",
    )


def _make_native_scene() -> NativeWhiteboardScene:
    paper = create_notebook_paper_native(64, 64, ruled=False)
    strokes, _, _ = build_mathjax_strokes("x", x=10, y=32, size=18, color=INK)
    return NativeWhiteboardScene(
        paper,
        schedule_sequential([("strokes", strokes, 1.0)]),
        W=64,
        H=64,
    )


def _make_webpage_canvas() -> WebpageCanvas:
    html = "<html><body><h1>Title</h1><p>Hello world test.</p></body></html>"
    canvas = WebpageCanvas.from_html(html, url_label="local.html", aspect="16:9", use_browser=False, sfx=False)
    canvas.highlight("Hello world")
    return canvas


def _make_storyboard(scene_audio: Any = None) -> Storyboard:
    nb = NotebookCanvas(width=128, height=128, ruled=False, seed=1)
    nb.title("Hi", size=20)
    sb = Storyboard([nb], width=128, height=128, fps=6)
    sb.entries[0].duration_s = 0.2
    sb.entries[0].hold_end_s = 0.0
    sb.entries[0].audio_path = scene_audio
    return sb


def _make_story_canvas() -> StoryCanvas:
    sc = StoryCanvas(width=128, height=128, voice="silent", active_camera=False, seed=1)
    sc.title("Hi")
    return sc


BAD_URLS = [
    "http://127.0.0.1:1/probe",
    "https://example.com/audio.mp3",
    "tcp://127.0.0.1:1234",
    "concat:a|b",
    "file:///etc/passwd",
]


class TestFfmpegHelper:
    @pytest.mark.parametrize("bad", BAD_URLS + ["", "   ", "bad\x00path.wav"])
    def test_validate_local_input_rejects_schemes_and_invalid(self, bad: str) -> None:
        with pytest.raises(ValueError):
            validate_local_input_path(bad)

    def test_validate_local_input_rejects_missing_and_directory(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            validate_local_input_path(tmp_path / "does_not_exist.wav")
        with pytest.raises(ValueError):
            validate_local_input_path(tmp_path)

    @pytest.mark.parametrize("bad", BAD_URLS + ["", "   ", "bad\x00out.mp4"])
    def test_validate_local_output_rejects_schemes_and_invalid(self, bad: str) -> None:
        with pytest.raises(ValueError):
            validate_local_output_path(bad)

    def test_validate_local_output_rejects_directory(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            validate_local_output_path(tmp_path)

    def test_leading_dash_filename_uses_resolved_file_prefix(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        dash_in = _write_tiny_wav(tmp_path / "-in.wav")
        cmd, resolved_out = build_ffmpeg_command(
            inputs=[([], "-in.wav")],
            output_args=["-ac", "1"],
            output_path="-out.mp4",
            allow_pipe=False,
        )
        assert resolved_out == (tmp_path / "-out.mp4").resolve()
        _assert_guarded_ffmpeg_cmd(
            cmd,
            expect_pipe=False,
            expected_output=tmp_path / "-out.mp4",
            expected_inputs=[dash_in],
        )
        assert ffmpeg_file_arg(dash_in) == f"file:{dash_in.resolve()}"


class TestAllSevenCallSitesRejectUntrustedInputs:
    @pytest.mark.parametrize("bad_input", ["http://127.0.0.1:1/probe", "concat:a|b"])
    def test_scene_render_mp4_rejects_bad_audio(self, tmp_path: Path, bad_input: str) -> None:
        scene = _make_cairo_scene()
        with mock.patch("inkflow.scene.subprocess.Popen") as popen:
            with pytest.raises(ValueError):
                scene.render_mp4(tmp_path / "out.mp4", fps=4, duration_s=0.25, hold_end_s=0.0, audio_path=bad_input)
            popen.assert_not_called()

    @pytest.mark.skipif(not native_available(), reason="native backend unavailable")
    @pytest.mark.parametrize("bad_input", ["http://127.0.0.1:1/probe", "concat:a|b"])
    def test_native_render_mp4_rejects_bad_audio(self, tmp_path: Path, bad_input: str) -> None:
        scene = _make_native_scene()
        with mock.patch("inkflow.native_backend.subprocess.Popen") as popen:
            with pytest.raises(ValueError):
                scene.render_mp4(tmp_path / "out.mp4", fps=4, duration_s=0.25, hold_end_s=0.0, audio_path=bad_input)
            popen.assert_not_called()

    @pytest.mark.parametrize("bad_input", ["http://127.0.0.1:1/probe", "concat:a|b"])
    def test_webpage_render_mp4_rejects_bad_voiceover(self, tmp_path: Path, bad_input: str) -> None:
        canvas = _make_webpage_canvas()
        with mock.patch("inkflow.webpage.subprocess.Popen") as popen:
            with pytest.raises(ValueError):
                canvas.render_mp4(tmp_path / "out.mp4", fps=4, hold_end_s=0.0, voiceover=bad_input)
            popen.assert_not_called()

    @pytest.mark.parametrize("bad_input", ["http://127.0.0.1:1/probe", "concat:a|b"])
    def test_storyboard_render_mp4_rejects_bad_audio_and_per_scene_audio(self, tmp_path: Path, bad_input: str) -> None:
        sb = _make_storyboard()
        with mock.patch("inkflow.storyboard.subprocess.Popen") as popen:
            with pytest.raises(ValueError):
                sb.render_mp4(tmp_path / "out.mp4", fps=4, audio_path=bad_input)
            popen.assert_not_called()

        sb_per_scene = _make_storyboard(scene_audio=bad_input)
        with mock.patch("inkflow.storyboard.subprocess.Popen") as popen:
            with pytest.raises(ValueError):
                sb_per_scene.render_mp4(tmp_path / "out.mp4", fps=4)
            popen.assert_not_called()

    @pytest.mark.parametrize("bad_output", ["http://127.0.0.1:1/probe", "concat:a|b"])
    def test_story_render_mp4_rejects_bad_output(self, bad_output: str) -> None:
        story = _make_story_canvas()
        with mock.patch("inkflow.story.subprocess.Popen") as popen:
            with pytest.raises(ValueError):
                story.render_mp4(bad_output, fps=4, hold_end_s=0.0)
            popen.assert_not_called()

    @pytest.mark.parametrize("bad_input", ["http://127.0.0.1:1/probe", "concat:a|b"])
    def test_normalize_to_wav_rejects_bad_src(self, tmp_path: Path, bad_input: str) -> None:
        with mock.patch("inkflow.voice.subprocess.run") as run:
            with pytest.raises(ValueError):
                _normalize_to_wav(bad_input, tmp_path / "out.wav")
            run.assert_not_called()

    @pytest.mark.parametrize("bad_input", ["http://127.0.0.1:1/probe", "concat:a|b"])
    def test_analyze_voice_clips_rejects_bad_src(self, tmp_path: Path, bad_input: str) -> None:
        with mock.patch("inkflow.voice.subprocess.run") as run:
            with pytest.raises(ValueError):
                analyze_voice_clips({"explainer": bad_input}, tmp_path / "out")
            run.assert_not_called()

    @pytest.mark.parametrize(
        "bad_mood",
        ["../escape", "/tmp/evil", "-flag", "a/b", r"a\b", "http://evil", "", "..", "bad mood"],
    )
    def test_analyze_voice_clips_rejects_unsafe_mood_keys(self, tmp_path: Path, bad_mood: str) -> None:
        src = _write_tiny_wav(tmp_path / "clip.wav")
        with mock.patch("inkflow.voice.subprocess.run") as run:
            with pytest.raises(ValueError):
                analyze_voice_clips({bad_mood: src}, tmp_path / "out")
            run.assert_not_called()


class TestAllSevenCallSitesConstructGuardedCommands:
    def test_scene_render_mp4_command(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        audio = _write_tiny_wav(tmp_path / "-audio.wav")
        captured: List[List[str]] = []

        def fake_popen(cmd: List[str], **kwargs: Any) -> _FakePopen:
            captured.append(list(cmd))
            return _FakePopen(cmd, **kwargs)

        scene = _make_cairo_scene()
        with mock.patch("inkflow.scene.subprocess.Popen", side_effect=fake_popen):
            out = scene.render_mp4("-out.mp4", fps=4, duration_s=0.25, hold_end_s=0.0, audio_path="-audio.wav")

        assert out == (tmp_path / "-out.mp4").resolve()
        assert len(captured) == 1
        _assert_guarded_ffmpeg_cmd(
            captured[0],
            expect_pipe=True,
            expected_output=tmp_path / "-out.mp4",
            expected_inputs=[audio],
        )

    @pytest.mark.skipif(not native_available(), reason="native backend unavailable")
    def test_native_render_mp4_command(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        audio = _write_tiny_wav(tmp_path / "-audio.wav")
        captured: List[List[str]] = []

        def fake_popen(cmd: List[str], **kwargs: Any) -> _FakePopen:
            captured.append(list(cmd))
            return _FakePopen(cmd, **kwargs)

        scene = _make_native_scene()
        with mock.patch("inkflow.native_backend.subprocess.Popen", side_effect=fake_popen):
            out = scene.render_mp4("-out.mp4", fps=4, duration_s=0.25, hold_end_s=0.0, audio_path="-audio.wav")

        assert out == (tmp_path / "-out.mp4").resolve()
        assert len(captured) == 1
        _assert_guarded_ffmpeg_cmd(
            captured[0],
            expect_pipe=True,
            expected_output=tmp_path / "-out.mp4",
            expected_inputs=[audio],
        )

    def test_webpage_render_mp4_command(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        vo = _write_tiny_wav(tmp_path / "-vo.wav")
        captured: List[List[str]] = []

        def fake_popen(cmd: List[str], **kwargs: Any) -> _FakePopen:
            captured.append(list(cmd))
            return _FakePopen(cmd, **kwargs)

        canvas = _make_webpage_canvas()
        with mock.patch("inkflow.webpage.subprocess.Popen", side_effect=fake_popen):
            out = canvas.render_mp4("-out.mp4", fps=4, hold_end_s=0.0, voiceover="-vo.wav")

        assert out == (tmp_path / "-out.mp4").resolve()
        assert len(captured) == 1
        _assert_guarded_ffmpeg_cmd(
            captured[0],
            expect_pipe=True,
            expected_output=tmp_path / "-out.mp4",
            expected_inputs=[vo],
        )

    def test_storyboard_render_mp4_command(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        ap = _write_tiny_wav(tmp_path / "-scene.wav")
        captured: List[List[str]] = []

        def fake_popen(cmd: List[str], **kwargs: Any) -> _FakePopen:
            captured.append(list(cmd))
            return _FakePopen(cmd, **kwargs)

        sb = _make_storyboard(scene_audio="-scene.wav")
        with mock.patch("inkflow.storyboard.subprocess.Popen", side_effect=fake_popen):
            out = sb.render_mp4("-out.mp4", fps=4)

        assert out == (tmp_path / "-out.mp4").resolve()
        assert len(captured) == 1
        _assert_guarded_ffmpeg_cmd(
            captured[0],
            expect_pipe=True,
            expected_output=tmp_path / "-out.mp4",
            expected_inputs=[ap],
        )

    def test_story_render_mp4_command(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        captured: List[List[str]] = []

        def fake_popen(cmd: List[str], **kwargs: Any) -> _FakePopen:
            captured.append(list(cmd))
            return _FakePopen(cmd, **kwargs)

        story = _make_story_canvas()
        with mock.patch("inkflow.story.subprocess.Popen", side_effect=fake_popen):
            out = story.render_mp4("-out.mp4", fps=4, hold_end_s=0.0)

        assert out == (tmp_path / "-out.mp4").resolve()
        assert len(captured) == 1
        _assert_guarded_ffmpeg_cmd(
            captured[0],
            expect_pipe=True,
            expected_output=tmp_path / "-out.mp4",
            expected_inputs=[],
        )

    def test_normalize_to_wav_command(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        src = _write_tiny_wav(tmp_path / "-src.wav")
        captured: List[List[str]] = []

        def fake_run(cmd: List[str], **kwargs: Any) -> mock.MagicMock:
            captured.append(list(cmd))
            return mock.MagicMock(returncode=0)

        with mock.patch("inkflow.voice.subprocess.run", side_effect=fake_run):
            dst = _normalize_to_wav("-src.wav", "-dst.wav", sample_rate=24000, t_start=0.1, t_end=0.5)

        assert dst == (tmp_path / "-dst.wav").resolve()
        assert len(captured) == 1
        _assert_guarded_ffmpeg_cmd(
            captured[0],
            expect_pipe=False,
            expected_output=tmp_path / "-dst.wav",
            expected_inputs=[src],
        )

    def test_analyze_voice_clips_command(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        src = _write_tiny_wav(tmp_path / "-clip.wav")
        out_dir = tmp_path / "profile_out"
        captured: List[List[str]] = []

        def fake_run(cmd: List[str], **kwargs: Any) -> mock.MagicMock:
            captured.append(list(cmd))
            # Write the expected WAV output so wave.open succeeds.
            out_arg = cmd[-1]
            assert out_arg.startswith("file:")
            _write_tiny_wav(Path(out_arg[len("file:") :]))
            return mock.MagicMock(returncode=0)

        with mock.patch("inkflow.voice.subprocess.run", side_effect=fake_run):
            prof = analyze_voice_clips({"explainer": "-clip.wav"}, out_dir, speaker_id="alice")

        assert prof.speaker_id == "alice"
        assert "explainer" in prof.moods
        assert len(captured) == 1
        _assert_guarded_ffmpeg_cmd(
            captured[0],
            expect_pipe=False,
            expected_output=out_dir / "explainer_24k.wav",
            expected_inputs=[src],
        )
