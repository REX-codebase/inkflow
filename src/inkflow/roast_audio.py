"""Roast audio / SFX generation helpers for InkFlow RoastCanvas (v0.7.0)."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import List, Optional, Tuple


def _write_wav(path: Path, samples: List[float], rate: int = 22050) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = b"".join(struct.pack("<h", max(-32767, min(32767, int(s * 32767)))) for s in samples)
        wf.writeframes(frames)


def generate_roast_sfx(
    kind: str = "whoosh",
    duration_s: float = 0.35,
    rate: int = 22050,
    out: Optional[Path] = None,
) -> Path:
    """Generate a short cartoon/roast SFX wav. kinds: whoosh, pop, sting, scratch, boing."""
    n = int(duration_s * rate)
    t = [i / rate for i in range(n)]
    samples: List[float] = []
    if kind == "whoosh":
        for i, tt in enumerate(t):
            env = math.exp(-tt * 6)
            f = 200 + 1800 * (1 - tt / duration_s)
            samples.append(0.4 * env * math.sin(2 * math.pi * f * tt))
    elif kind == "pop":
        for i, tt in enumerate(t):
            env = math.exp(-tt * 25)
            samples.append(0.6 * env * math.sin(2 * math.pi * 600 * tt))
    elif kind == "sting":
        for i, tt in enumerate(t):
            env = math.exp(-tt * 4)
            samples.append(0.35 * env * (math.sin(2 * math.pi * 880 * tt) + 0.5 * math.sin(2 * math.pi * 1320 * tt)))
    elif kind == "scratch":
        import random
        random.seed(42)
        for i, tt in enumerate(t):
            env = math.exp(-tt * 8)
            samples.append(0.25 * env * (random.random() * 2 - 1))
    elif kind == "boing":
        for i, tt in enumerate(t):
            env = math.exp(-tt * 5)
            f = 300 * math.exp(-tt * 3)
            samples.append(0.45 * env * math.sin(2 * math.pi * f * tt))
    else:
        for i, tt in enumerate(t):
            samples.append(0.2 * math.sin(2 * math.pi * 440 * tt) * math.exp(-tt * 10))
    if out is None:
        out = Path(f"/tmp/inkflow_sfx_{kind}.wav")
    _write_wav(out, samples, rate)
    return out


class RoastAudio:
    """Simple multi-clip SFX timeline for roast videos."""

    def __init__(self, rate: int = 22050):
        self.rate = rate
        self.clips: List[Tuple[float, Path]] = []

    def add(self, t: float, kind: str = "whoosh", duration_s: float = 0.35) -> None:
        p = generate_roast_sfx(kind, duration_s=duration_s, rate=self.rate)
        self.clips.append((t, p))

    def render_wav(self, out: Path, total_s: float) -> Path:
        n = int(total_s * self.rate)
        mix = [0.0] * n
        for t0, path in self.clips:
            with wave.open(str(path), "r") as wf:
                frames = wf.readframes(wf.getnframes())
                samples = list(struct.unpack("<" + "h" * (len(frames) // 2), frames))
            start = int(t0 * self.rate)
            for i, s in enumerate(samples):
                if start + i < n:
                    mix[start + i] += s / 32767.0
        # soft clip
        mix = [max(-1.0, min(1.0, x)) for x in mix]
        _write_wav(out, mix, self.rate)
        return out
