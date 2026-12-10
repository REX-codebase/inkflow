"""Procedural zero-copyright comedy SFX & frame-locked foley audio engine (InkFlow v0.7.0, Spec 06)."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np


class SFX:
    """Built-in procedural comedy & whiteboard foley cues."""

    VINE_THUD = "vine_thud"
    STAMP_SLAM = "stamp_slam"
    RAGE_SCRATCH = "rage_scratch"
    HIGHLIGHT_SWISH = "highlight_swish"
    BS_ALARM = "bs_alarm"


def _synth_vine_thud(sr: int = 48000) -> np.ndarray:
    """Deep 58Hz -> 26Hz exponential sub-bass boom synced to deadpan zoom punch-ins."""
    dur = 0.52
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float64)
    freq = 26.0 + 38.0 * np.exp(-t * 9.5)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    sub = np.sin(phase) + 0.35 * np.sin(2.0 * phase)
    # Initial transient knock
    rng = np.random.default_rng(101)
    knock = rng.normal(0.0, 0.35, t.shape) * np.exp(-t * 65.0)
    env = (1.0 - np.exp(-t * 220.0)) * np.exp(-t * 5.2)
    sig = np.tanh((sub + knock) * 1.45) * env * 0.85
    return sig.astype(np.float32)


def _synth_stamp_slam(sr: int = 48000) -> np.ndarray:
    """Punchy 110Hz impact thump + 18ms crisp rubber-on-paper slap."""
    dur = 0.32
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float64)
    freq = 48.0 + 95.0 * np.exp(-t * 24.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    thump = np.sin(phase) * np.exp(-t * 14.0)
    rng = np.random.default_rng(202)
    slap = rng.normal(0.0, 0.65, t.shape) * np.exp(-t * 95.0)
    sig = np.tanh((thump * 1.3 + slap) * 1.2) * 0.82
    return sig.astype(np.float32)


def _synth_rage_scratch(sr: int = 48000) -> np.ndarray:
    """Rapid frantic high-pass fountain-pen paper scrape bursts."""
    dur = 0.42
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(303)
    noise = rng.normal(0.0, 1.0, n)
    # Simple 1st-order high-pass difference filter for crisp paper scratch
    hp = np.empty_like(noise)
    hp[0] = noise[0]
    hp[1:] = noise[1:] - 0.86 * noise[:-1]
    # 5 rapid frantic back-and-forth bursts
    bursts = np.maximum(0.0, np.sin(2.0 * np.pi * 12.5 * t)) ** 1.4
    fade = np.minimum(1.0, t / 0.015) * np.minimum(1.0, (dur - t) / 0.03)
    sig = hp * bursts * fade * 0.38
    return sig.astype(np.float32)


def _synth_highlight_swish(sr: int = 48000) -> np.ndarray:
    """Soft felt-tip marker sweep across textured rag paper."""
    dur = 0.28
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(404)
    noise = rng.normal(0.0, 1.0, n)
    # Band-limit via moving average minus wider moving average
    k1 = np.ones(14) / 14.0
    k2 = np.ones(48) / 48.0
    bp = np.convolve(noise, k1, mode="same") - np.convolve(noise, k2, mode="same")
    env = np.maximum(0.0, np.sin(np.pi * t / dur)) ** 0.75
    sig = bp * env * 0.55
    return sig.astype(np.float32)


def _synth_bs_alarm(sr: int = 48000) -> np.ndarray:
    """Rising tick-tick-tick gauge climb + redline 920Hz buzzer ding."""
    dur = 0.58
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)
    sig = np.zeros(n, dtype=np.float64)
    # 4 rapid rising ticks
    for idx, t_tick in enumerate((0.02, 0.09, 0.15, 0.20)):
        i0 = int(t_tick * sr)
        tlen = min(int(0.035 * sr), n - i0)
        if tlen > 0:
            tt = np.linspace(0.0, tlen / sr, tlen, endpoint=False)
            f = 520.0 + idx * 140.0
            sig[i0 : i0 + tlen] += np.sin(2.0 * np.pi * f * tt) * np.exp(-tt * 85.0) * 0.42
    # Redline ding + buzz at 0.25s
    i_ding = int(0.25 * sr)
    dlen = n - i_ding
    if dlen > 0:
        td = np.linspace(0.0, dlen / sr, dlen, endpoint=False)
        ding = (np.sin(2.0 * np.pi * 920.0 * td) + 0.45 * np.sin(2.0 * np.pi * 1380.0 * td)) * np.exp(-td * 8.5)
        sig[i_ding:] += ding * 0.55
    return np.clip(sig, -0.95, 0.95).astype(np.float32)


_SYNTH_MAP = {
    SFX.VINE_THUD: _synth_vine_thud,
    SFX.STAMP_SLAM: _synth_stamp_slam,
    SFX.RAGE_SCRATCH: _synth_rage_scratch,
    SFX.HIGHLIGHT_SWISH: _synth_highlight_swish,
    SFX.BS_ALARM: _synth_bs_alarm,
}


def synthesize_sfx(kind: str, sample_rate: int = 48000) -> np.ndarray:
    """Return a float32 mono waveform in [-1, 1] for a built-in ``SFX`` cue."""
    fn = _SYNTH_MAP.get(kind)
    if fn is None:
        raise ValueError(f"Unknown SFX kind {kind!r}; expected one of {sorted(_SYNTH_MAP)}")
    return fn(sample_rate)


@dataclass(frozen=True)
class SFXEvent:
    """Single frame-locked SFX cue on a ``RoastAudioTrack``."""

    time_s: float
    kind: str
    gain: float = 1.0


class RoastAudioTrack:
    """Collects frame-locked comedy SFX events and renders a mastered 48kHz PCM WAV track."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = int(sample_rate)
        self.events: List[SFXEvent] = []

    def add(self, time_s: float, kind: str, gain: float = 1.0) -> "RoastAudioTrack":
        self.events.append(SFXEvent(time_s=max(0.0, float(time_s)), kind=kind, gain=float(gain)))
        return self

    def render_array(self, total_duration_s: float) -> np.ndarray:
        """Mix all scheduled SFX events into a float32 mono buffer of length ``total_duration_s``."""
        n_total = max(1, int(round(max(0.1, total_duration_s) * self.sample_rate)))
        buf = np.zeros(n_total, dtype=np.float32)
        cache: dict[str, np.ndarray] = {}
        for ev in self.events:
            if ev.kind not in cache:
                cache[ev.kind] = synthesize_sfx(ev.kind, self.sample_rate)
            wav = cache[ev.kind]
            i0 = int(round(ev.time_s * self.sample_rate))
            if i0 >= n_total:
                continue
            i1 = min(n_total, i0 + len(wav))
            buf[i0:i1] += wav[: i1 - i0] * ev.gain
        return np.tanh(buf * 0.95).astype(np.float32)

    def render_wav(self, out_path: Union[str, Path], total_duration_s: float) -> Path:
        """Write the mixed procedural SFX track to a 16-bit stereo PCM WAV file."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        mono = self.render_array(total_duration_s)
        pcm = np.clip(mono * 32767.0, -32768.0, 32767.0).astype(np.int16)
        stereo = np.column_stack([pcm, pcm]).ravel()
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(stereo.tobytes())
        return out
