"""Voiceover synchronization, <bookmark/> timing, acoustic voice profiling, and pluggable TTS router (InkFlow v0.8.0, SPEC-01)."""

from __future__ import annotations

import asyncio
import json
import math
import re
import subprocess
import tempfile
import warnings
import wave
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._ffmpeg import (
    _reject_uri_scheme,
    build_ffmpeg_command,
    validate_local_input_path,
)

_BOOKMARK_RE = re.compile(r"""<bookmark\s+mark=["']([^"']+)["']\s*/>""")
_SAFE_MOOD_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_SAFE_IDENTIFIER_RE = re.compile(r"\A[A-Za-z0-9_-]+\Z")


def _validate_mood_key(mood: str) -> str:
    if not isinstance(mood, str) or not _SAFE_MOOD_RE.fullmatch(mood):
        raise ValueError(
            f"Invalid mood key {mood!r}: must start with an alphanumeric character "
            "and contain only ASCII letters, digits, underscores, or hyphens"
        )
    return mood


def _validate_identifier(value: str, field: str) -> str:
    """Validate that a speaker/mood/profile identifier is a safe single path segment."""
    if not isinstance(value, str) or not _SAFE_IDENTIFIER_RE.fullmatch(value):
        raise ValueError(
            f"Invalid {field}: {value!r} (expected non-empty alphanumeric, '_' or '-' without path separators)"
        )
    return value


def _resolve_contained_path(base_dir: Path, target: Path) -> Path:
    """Resolve ``target`` and verify that it stays within ``base_dir``."""
    resolved_base = base_dir.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise ValueError(f"Path {target!r} escapes base directory {base_dir!r}")
    return resolved_target


def parse_bookmarks(text: str) -> Tuple[str, List[Tuple[str, float]]]:
    """Strip ``<bookmark mark="A"/>`` tags and return ``(clean_text, [(mark, frac_pos), ...])``."""
    marks: List[Tuple[str, int]] = []
    clean_parts: List[str] = []
    pos = 0
    clean_len = 0
    for m in _BOOKMARK_RE.finditer(text):
        seg = text[pos : m.start()]
        clean_parts.append(seg)
        clean_len += len(seg)
        marks.append((m.group(1), clean_len))
        pos = m.end()
    tail = text[pos:]
    clean_parts.append(tail)
    clean_len += len(tail)
    clean = re.sub(r"\s+", " ", "".join(clean_parts)).strip()
    total = max(1, clean_len)
    return clean, [(name, min(0.98, max(0.02, offset / float(total)))) for name, offset in marks]


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        return wf.getnframes() / float(max(1, sr))


def _write_silence_wav(path: Path, duration_s: float, sample_rate: int = 24000) -> Path:
    n = max(1, int(round(duration_s * sample_rate)))
    data = np.zeros(n, dtype=np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())
    return path


def _normalize_to_wav(
    src: Union[str, Path],
    dst: Union[str, Path],
    sample_rate: int = 24000,
    t_start: Optional[float] = None,
    t_end: Optional[float] = None,
) -> Path:
    pre_args: List[str] = []
    if t_start is not None:
        pre_args.extend(["-ss", str(t_start)])
    if t_end is not None:
        pre_args.extend(["-to", str(t_end)])
    cmd, resolved_dst = build_ffmpeg_command(
        inputs=[(pre_args, src)],
        output_args=["-ac", "1", "-ar", str(sample_rate)],
        output_path=dst,
        allow_pipe=False,
    )
    resolved_dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return resolved_dst


def _estimate_f0_autocorr(x: np.ndarray, sr: int, fmin: float = 75.0, fmax: float = 340.0) -> Tuple[np.ndarray, np.ndarray]:
    frame_len = int(0.04 * sr)
    hop = int(0.01 * sr)
    min_lag = max(1, int(sr / fmax))
    max_lag = max(min_lag + 1, int(sr / fmin))
    f0s: List[float] = []
    energies: List[float] = []
    win = np.hanning(frame_len)
    for start in range(0, max(0, len(x) - frame_len), hop):
        seg = x[start : start + frame_len]
        rms = float(np.sqrt(np.mean(seg * seg)) + 1e-9)
        energies.append(rms)
        if rms < 0.015:
            continue
        seg_w = (seg - np.mean(seg)) * win
        ac = np.correlate(seg_w, seg_w, mode="full")[frame_len - 1 :]
        if ac[0] <= 1e-9:
            continue
        ac /= ac[0]
        sub = ac[min_lag : min(max_lag, len(ac))]
        if len(sub) == 0:
            continue
        pk = int(np.argmax(sub))
        if float(sub[pk]) > 0.42:
            f0s.append(sr / float(min_lag + pk))
    return np.asarray(f0s, dtype=np.float32), np.asarray(energies, dtype=np.float32)


@dataclass
class VoiceProfile:
    """Acoustic voice profile mapping moods to reference clips and prosody parameters."""

    speaker_id: str = "default"
    sample_rate: int = 24000
    moods: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    base_dir: Optional[str] = None

    def ref_clip_for(self, mood: str = "explainer") -> Optional[Path]:
        info = self.moods.get(mood) or (next(iter(self.moods.values())) if self.moods else None)
        if not info:
            return None
        ref = info.get("clean_ref_wav") or info.get("ref_wav")
        if not ref:
            return None
        if not self.base_dir:
            return None
        if not isinstance(ref, (str, Path)):
            raise ValueError(f"Invalid reference clip path: {ref!r}")
        ref_str = str(ref)
        if "\x00" in ref_str:
            raise ValueError(f"Invalid reference clip path containing NUL byte: {ref!r}")
        p = Path(ref_str)
        win_p = PureWindowsPath(ref_str)
        if p.is_absolute() or win_p.is_absolute():
            raise ValueError(f"Absolute reference clip path is not allowed: {ref!r}")
        if ".." in p.parts or ".." in win_p.parts:
            raise ValueError(f"Parent directory traversal is not allowed in reference clip path: {ref!r}")
        base_path = Path(self.base_dir)
        resolved = _resolve_contained_path(base_path, base_path / p)
        return resolved if resolved.is_file() else None

    def exaggeration_for(self, mood: str = "explainer") -> float:
        info = self.moods.get(mood) or {}
        return float(info.get("recommended_exaggeration", 0.55))

    def save(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "speaker_id": self.speaker_id,
            "sample_rate": self.sample_rate,
            "moods": self.moods,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Union[str, Path]) -> "VoiceProfile":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            speaker_id=str(data.get("speaker_id", "custom")),
            sample_rate=int(data.get("sample_rate", 24000)),
            moods=dict(data.get("moods", {})),
            base_dir=str(p.parent),
        )


def analyze_voice_clips(
    mood_clips: Dict[str, Union[str, Path]],
    out_dir: Union[str, Path],
    speaker_id: str = "custom",
    sample_rate: int = 24000,
) -> VoiceProfile:
    """Clean, normalize, and extract F0 pitch, WPM, and pause cadence for a speaker's mood clips."""
    speaker_id = _validate_identifier(speaker_id, "speaker_id")
    _reject_uri_scheme(str(out_dir), label="out_dir")
    out_path = Path(out_dir).resolve()
    profile_json = _resolve_contained_path(out_path, out_path / f"{speaker_id}_voice_profile.json")
    default_exagg = {"explainer": 0.55, "laugh_roast": 0.85, "equation_calm": 0.35, "hype_story": 0.75}
    moods: Dict[str, Dict[str, Any]] = {}

    prepared: List[Tuple[str, Path, Path, List[str]]] = []
    for mood, src_clip in mood_clips.items():
        valid_mood = _validate_mood_key(mood)
        src = validate_local_input_path(src_clip, label=f"mood_clips[{mood!r}]")
        clean_wav = _resolve_contained_path(out_path, out_path / f"{valid_mood}_24k.wav")
        cmd, clean_wav = build_ffmpeg_command(
            inputs=[([], src)],
            output_args=[
                "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ac", "1", "-ar", str(sample_rate),
            ],
            output_path=clean_wav,
            allow_pipe=False,
        )
        prepared.append((valid_mood, src, clean_wav, cmd))

    out_path.mkdir(parents=True, exist_ok=True)
    for mood, src, clean_wav, cmd in prepared:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with wave.open(str(clean_wav), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        dur = len(x) / float(sample_rate)
        f0s, energies = _estimate_f0_autocorr(x, sample_rate)
        moods[mood] = {
            "source_file": src.name,
            "clean_ref_wav": clean_wav.name,
            "duration_s": round(dur, 2),
            "f0_median_hz": round(float(np.median(f0s)), 1) if len(f0s) else 0.0,
            "f0_range_p10_p90_hz": [
                round(float(np.percentile(f0s, 10)), 1) if len(f0s) else 0.0,
                round(float(np.percentile(f0s, 90)), 1) if len(f0s) else 0.0,
            ],
            "pause_ratio": round(float(np.mean(energies < 0.015)), 3) if len(energies) else 0.0,
            "rms_dbfs": round(float(20.0 * np.log10(np.sqrt(np.mean(x * x)) + 1e-9)), 1),
            "recommended_exaggeration": default_exagg.get(mood, 0.55),
        }

    prof = VoiceProfile(speaker_id=speaker_id, sample_rate=sample_rate, moods=moods, base_dir=str(out_path))
    prof.save(profile_json)
    return prof


@dataclass
class VoiceSegment:
    """Synthesized or recorded narration segment with exact duration and bookmark timestamps."""

    text: str
    wav_path: Path
    duration_s: float
    bookmarks: Dict[str, float] = field(default_factory=dict)  # mark -> offset seconds from segment start
    mood: str = "explainer"


class VoiceoverTracker:
    """Manim-style tracker yielded by ``with canvas.voiceover(...) as tr:``."""

    def __init__(self, segment: VoiceSegment) -> None:
        self.segment = segment
        self.duration: float = segment.duration_s
        self.bookmarks: Dict[str, float] = dict(segment.bookmarks)
        self._cursor_s: float = 0.0

    def time_until_bookmark(self, mark: str, min_dur: float = 0.25) -> float:
        target = self.bookmarks.get(mark, self.duration)
        dt = max(min_dur, target - self._cursor_s)
        self._cursor_s = min(self.duration, self._cursor_s + dt)
        return dt

    @property
    def remaining_duration(self) -> float:
        return max(0.25, self.duration - self._cursor_s)


class VoiceService:
    """Abstract base class for pluggable InkFlow TTS & recording backends."""

    def synthesize(
        self,
        text: str,
        out_wav: Path,
        mood: str = "explainer",
        audio_file: Optional[Union[str, Path]] = None,
    ) -> VoiceSegment:
        raise NotImplementedError


class SilentTTSService(VoiceService):
    """Deterministic WPM-timed silent audio backend for fast offline rendering & tests."""

    def __init__(self, wpm: float = 135.0, sample_rate: int = 24000) -> None:
        self.wpm = float(wpm)
        self.sample_rate = int(sample_rate)

    def synthesize(
        self,
        text: str,
        out_wav: Path,
        mood: str = "explainer",
        audio_file: Optional[Union[str, Path]] = None,
    ) -> VoiceSegment:
        clean, mark_fracs = parse_bookmarks(text)
        if audio_file is not None and Path(audio_file).exists():
            _normalize_to_wav(Path(audio_file), out_wav, sample_rate=self.sample_rate)
            dur = _wav_duration(out_wav)
        else:
            words = max(1, len(clean.split()))
            dur = max(1.0, (words / self.wpm) * 60.0)
            _write_silence_wav(out_wav, dur, sample_rate=self.sample_rate)
        bms = {m: round(frac * dur, 3) for m, frac in mark_fracs}
        return VoiceSegment(text=clean, wav_path=out_wav, duration_s=dur, bookmarks=bms, mood=mood)


class FileAudioService(VoiceService):
    """Uses pre-recorded human audio files (e.g. your cleaned studio clips) with bookmark alignment."""

    def __init__(self, sample_rate: int = 24000, fallback_wpm: float = 125.0) -> None:
        self.sample_rate = int(sample_rate)
        self._fallback = SilentTTSService(wpm=fallback_wpm, sample_rate=sample_rate)

    def synthesize(
        self,
        text: str,
        out_wav: Path,
        mood: str = "explainer",
        audio_file: Optional[Union[str, Path]] = None,
    ) -> VoiceSegment:
        if audio_file is None or not Path(audio_file).exists():
            return self._fallback.synthesize(text, out_wav, mood=mood)
        clean, mark_fracs = parse_bookmarks(text)
        _normalize_to_wav(Path(audio_file), out_wav, sample_rate=self.sample_rate)
        dur = _wav_duration(out_wav)
        bms = {m: round(frac * dur, 3) for m, frac in mark_fracs}
        return VoiceSegment(text=clean, wav_path=out_wav, duration_s=dur, bookmarks=bms, mood=mood)


class EdgeTTSService(VoiceService):
    """Zero-key Microsoft Neural TTS backend via ``edge-tts`` (falls back gracefully if unavailable)."""

    def __init__(self, voice: str = "en-US-AndrewNeural", rate: str = "+0%", sample_rate: int = 24000) -> None:
        self.voice = voice
        self.rate = rate
        self.sample_rate = int(sample_rate)
        self._fallback = SilentTTSService(wpm=145.0, sample_rate=sample_rate)

    def synthesize(
        self,
        text: str,
        out_wav: Path,
        mood: str = "explainer",
        audio_file: Optional[Union[str, Path]] = None,
    ) -> VoiceSegment:
        if audio_file is not None and Path(audio_file).exists():
            return FileAudioService(sample_rate=self.sample_rate).synthesize(text, out_wav, mood=mood, audio_file=audio_file)
        clean, mark_fracs = parse_bookmarks(text)
        try:
            import edge_tts  # type: ignore

            mp3_tmp = out_wav.with_suffix(".mp3")
            out_wav.parent.mkdir(parents=True, exist_ok=True)

            async def _run() -> None:
                comm = edge_tts.Communicate(clean, voice=self.voice, rate=self.rate)
                await comm.save(str(mp3_tmp))

            asyncio.run(_run())
            _normalize_to_wav(mp3_tmp, out_wav, sample_rate=self.sample_rate)
            mp3_tmp.unlink(missing_ok=True)
            dur = _wav_duration(out_wav)
            bms = {m: round(frac * dur, 3) for m, frac in mark_fracs}
            return VoiceSegment(text=clean, wav_path=out_wav, duration_s=dur, bookmarks=bms, mood=mood)
        except Exception as exc:
            warnings.warn(f"InkFlow TTS fallback ({self.__class__.__name__}): {exc}", RuntimeWarning, stacklevel=2)
            return self._fallback.synthesize(text, out_wav, mood=mood)


class ChatterboxService(VoiceService):
    """Optional zero-shot voice-cloning backend powered by MIT ``chatterbox-tts`` + ``VoiceProfile``."""

    def __init__(
        self,
        profile: Union[VoiceProfile, str, Path],
        device: str = "cpu",
        nano: bool = True,
        sample_rate: int = 24000,
    ) -> None:
        self.profile = VoiceProfile.load(profile) if isinstance(profile, (str, Path)) else profile
        self.device = device
        self.nano = nano
        self.sample_rate = int(sample_rate)
        self._model: Any = None
        self._fallback = FileAudioService(sample_rate=sample_rate)

    def synthesize(
        self,
        text: str,
        out_wav: Path,
        mood: str = "explainer",
        audio_file: Optional[Union[str, Path]] = None,
    ) -> VoiceSegment:
        if audio_file is not None and Path(audio_file).exists():
            return self._fallback.synthesize(text, out_wav, mood=mood, audio_file=audio_file)
        clean, mark_fracs = parse_bookmarks(text)
        ref_clip = self.profile.ref_clip_for(mood)
        try:
            import torchaudio as ta  # type: ignore
            from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore

            if self._model is None:
                self._model = ChatterboxTurboTTS.from_pretrained(device=self.device, nano=self.nano)
            kwargs: Dict[str, Any] = {"exaggeration": self.profile.exaggeration_for(mood)}
            if ref_clip is not None:
                kwargs["audio_prompt_path"] = str(ref_clip)
            wav_tensor = self._model.generate(clean, **kwargs)
            raw_tmp = out_wav.with_suffix(".raw.wav")
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            ta.save(str(raw_tmp), wav_tensor, self._model.sr)
            _normalize_to_wav(raw_tmp, out_wav, sample_rate=self.sample_rate)
            raw_tmp.unlink(missing_ok=True)
            dur = _wav_duration(out_wav)
            bms = {m: round(frac * dur, 3) for m, frac in mark_fracs}
            return VoiceSegment(text=clean, wav_path=out_wav, duration_s=dur, bookmarks=bms, mood=mood)
        except Exception as exc:
            warnings.warn(f"InkFlow TTS fallback ({self.__class__.__name__}): {exc}", RuntimeWarning, stacklevel=2)
            return self._fallback.synthesize(text, out_wav, mood=mood)


def load_builtin_voice_profile(name: str = "rex") -> VoiceProfile:
    """Load a voice profile bundled inside the InkFlow package (default: ``'rex'``)."""
    normalized = name.strip().lower() if isinstance(name, str) else name
    voice_name = _validate_identifier(normalized, "voice profile name")
    voices_root = Path(__file__).resolve().parent / "assets" / "voices"
    voice_dir = _resolve_contained_path(voices_root, voices_root / voice_name)
    profile_json = _resolve_contained_path(voices_root, voice_dir / f"{voice_name}_voice_profile.json")
    if not profile_json.exists():
        raise FileNotFoundError(f"Built-in voice profile {name!r} not found at {profile_json}")
    return VoiceProfile.load(profile_json)


class VoiceClonnxService(VoiceService):
    """Pure-ONNX CPU zero-shot voice-cloning pipeline (EdgeTTS/base TTS -> voiceclonnx OpenVoice/Chatterbox)."""

    def __init__(
        self,
        profile: Optional[Union[VoiceProfile, str, Path]] = None,
        engine: str = "openvoice",
        base_voice: str = "en-IN-PrabhatNeural",
        rate: str = "-12%",
        sample_rate: int = 24000,
    ) -> None:
        if profile is None:
            self.profile = load_builtin_voice_profile("rex")
        elif isinstance(profile, (str, Path)):
            p = Path(profile)
            self.profile = VoiceProfile.load(p) if p.exists() else load_builtin_voice_profile(str(profile))
        else:
            self.profile = profile
        self.engine = engine
        self.sample_rate = int(sample_rate)
        self._base = EdgeTTSService(voice=base_voice, rate=rate, sample_rate=sample_rate)
        self._cloner: Any = None

    def synthesize(
        self,
        text: str,
        out_wav: Path,
        mood: str = "explainer",
        audio_file: Optional[Union[str, Path]] = None,
    ) -> VoiceSegment:
        if audio_file is not None and Path(audio_file).exists():
            return FileAudioService(sample_rate=self.sample_rate).synthesize(text, out_wav, mood=mood, audio_file=audio_file)
        base_wav = out_wav.with_suffix(".base.wav")
        seg = self._base.synthesize(text, base_wav, mood=mood)
        ref_clip = self.profile.ref_clip_for(mood)
        if ref_clip is None:
            base_wav.replace(out_wav)
            return VoiceSegment(text=seg.text, wav_path=out_wav, duration_s=seg.duration_s, bookmarks=seg.bookmarks, mood=mood)
        try:
            from voiceclonnx import VoiceCloner  # type: ignore

            if self._cloner is None:
                self._cloner = VoiceCloner(engine=self.engine)
            raw_cloned = out_wav.with_suffix(".cloned.wav")
            self._cloner.clone_voice(str(base_wav), str(ref_clip), str(raw_cloned))
            _normalize_to_wav(raw_cloned, out_wav, sample_rate=self.sample_rate)
            raw_cloned.unlink(missing_ok=True)
            base_wav.unlink(missing_ok=True)
            dur = _wav_duration(out_wav)
            return VoiceSegment(text=seg.text, wav_path=out_wav, duration_s=dur, bookmarks=seg.bookmarks, mood=mood)
        except Exception as exc:
            warnings.warn(f"InkFlow VoiceClonnx fallback (using base TTS): {exc}", RuntimeWarning, stacklevel=2)
            base_wav.replace(out_wav)
            return VoiceSegment(text=seg.text, wav_path=out_wav, duration_s=seg.duration_s, bookmarks=seg.bookmarks, mood=mood)


def resolve_voice_service(voice: Optional[Union[str, VoiceService, VoiceProfile]] = None) -> VoiceService:
    """Resolve a user-friendly string/profile into a concrete ``VoiceService``."""
    if isinstance(voice, VoiceService):
        return voice
    if isinstance(voice, VoiceProfile):
        return VoiceClonnxService(voice)
    if voice is None or voice == "silent":
        return SilentTTSService()
    v = str(voice).strip()
    vl = v.lower()
    if vl in ("rex", "voiceclonnx", "onnx", "default"):
        return VoiceClonnxService(load_builtin_voice_profile("rex"))
    if vl == "edge":
        return EdgeTTSService()
    if vl == "file":
        return FileAudioService()
    if v.endswith(".json") and Path(v).exists():
        return VoiceClonnxService(VoiceProfile.load(v))
    return EdgeTTSService(voice=v if "-" in v else "en-IN-PrabhatNeural")


class VoiceTrack:
    """Composites timed ``VoiceSegment`` clips onto a single master 24kHz WAV timeline."""

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = int(sample_rate)
        self.events: List[Tuple[float, Path]] = []

    def add(self, start_s: float, wav_path: Path) -> None:
        self.events.append((max(0.0, float(start_s)), Path(wav_path)))

    def render_wav(self, out_path: Union[str, Path], total_duration_s: float) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n_total = max(1, int(math.ceil(total_duration_s * self.sample_rate)))
        mix = np.zeros(n_total, dtype=np.float32)
        for start_s, wp in self.events:
            if not wp.exists():
                continue
            with wave.open(str(wp), "rb") as wf:
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
                seg = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if sr != self.sample_rate and len(seg) > 1:
                new_n = max(1, int(round(len(seg) * self.sample_rate / float(sr))))
                seg = np.interp(np.linspace(0, len(seg) - 1, new_n), np.arange(len(seg)), seg).astype(np.float32)
            i0 = int(round(start_s * self.sample_rate))
            if i0 >= n_total:
                continue
            i1 = min(n_total, i0 + len(seg))
            mix[i0:i1] += seg[: i1 - i0]
        peak = float(np.max(np.abs(mix))) if len(mix) else 1.0
        if peak > 0.95:
            mix = mix * (0.95 / peak)
        pcm = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm.tobytes())
        return out
