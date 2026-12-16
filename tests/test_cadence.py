"""Unit tests for shared CadenceProfile and word-level pause scheduling."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inkflow import (
    CADENCE_PRESETS,
    CadenceProfile,
    IncrementalWhiteboardScene,
    NotebookCanvas,
    Storyboard,
    StoryCanvas,
    WebpageCanvas,
    build_handwriting_strokes,
    build_mathjax_strokes,
    create_notebook_paper_native,
    native_available,
    resolve_cadence,
    schedule_by_speed,
)
from inkflow.cli import main as cli_main

PANGRAM_44 = "The quick brown fox jumps over the lazy dog."


def test_cadence_presets_and_validation() -> None:
    assert set(CADENCE_PRESETS.keys()) == {"natural", "deliberate", "brisk", "legacy"}
    nat = resolve_cadence(None)
    assert nat.name == "natural"
    assert CadenceProfile.from_preset(nat) is nat

    # Font-normalized text speed scales linearly with font size for natural/deliberate/brisk
    assert nat.text_px_per_sec(48.0) == pytest.approx(nat.text_px_per_sec(24.0) * 2.0)
    # Legacy keeps fixed 380 px/s regardless of font size
    leg = resolve_cadence("legacy")
    assert leg.text_px_per_sec(18.0) == pytest.approx(380.0)
    assert leg.text_px_per_sec(48.0) == pytest.approx(380.0)

    # Graphic speed multiplier is independent of text font scaling
    assert nat.graphic_px_per_sec(680.0) == pytest.approx(680.0)
    assert resolve_cadence("brisk").graphic_px_per_sec(680.0) > nat.graphic_px_per_sec(680.0)

    with pytest.raises(ValueError, match="Unknown cadence preset"):
        resolve_cadence("nonexistent_preset")


@pytest.mark.parametrize("font_size", [18.0, 26.0, 36.0, 48.0, 54.0])
def test_notebook_pangram_default_cadence_rate(font_size: float) -> None:
    assert len(PANGRAM_44) == 44
    nb = NotebookCanvas()
    nb.text(PANGRAM_44, size=font_size)
    _, dur_s, _ = nb.build_scene()
    chars_per_sec = len(PANGRAM_44) / dur_s
    assert 2.5 <= chars_per_sec <= 3.5, f"size={font_size}: got {chars_per_sec:.3f} chars/sec (dur={dur_s:.3f}s)"


def test_notebook_font_size_invariance() -> None:
    nb_small = NotebookCanvas()
    nb_small.text(PANGRAM_44, size=18.0)
    _, dur_small, _ = nb_small.build_scene()

    nb_large = NotebookCanvas()
    nb_large.text(PANGRAM_44, size=48.0)
    _, dur_large, _ = nb_large.build_scene()

    rate_small = len(PANGRAM_44) / dur_small
    rate_large = len(PANGRAM_44) / dur_large
    rel_diff = abs(rate_small - rate_large) / max(rate_small, rate_large)
    assert rel_diff <= 0.20, f"rates {rate_small:.3f} vs {rate_large:.3f} differ by {rel_diff:.1%}"


def test_notebook_space_punctuation_and_line_pauses() -> None:
    def _measure(text: str) -> tuple[float, list]:
        nb = NotebookCanvas()
        nb.text(text)
        sc, dur, _ = nb.build_scene()
        pauses = [it for it in sc.items if it[0] == "pause"]
        return dur, pauses

    dur_none, p_none = _measure("helloworld")
    dur_one, p_one = _measure("hello world")
    dur_five, p_five = _measure("hello     world")

    assert len(p_none) == 0
    assert len(p_one) == 1
    assert len(p_five) == 1
    assert dur_one - dur_none >= 0.05
    assert dur_five > dur_one

    dur_plain, _ = _measure("Hello world")
    dur_clause, p_clause = _measure("Hello, world")
    dur_sentence, p_sentence = _measure("Hello. world")
    assert any(it[1].get("kind") == "clause" for it in p_clause)
    assert any(it[1].get("kind") == "sentence" for it in p_sentence)
    assert dur_clause > dur_plain
    assert dur_sentence > dur_clause

    dur_single_line, _ = _measure("alphabeta")
    dur_two_lines, p_lines = _measure("alpha\nbeta")
    assert any(it[1].get("kind") == "line" for it in p_lines)
    assert dur_two_lines - dur_single_line >= 0.15


def test_legacy_and_explicit_glyph_px_per_sec_restore_prior_timing() -> None:
    nb_init_legacy = NotebookCanvas(cadence="legacy")
    nb_init_legacy.text(PANGRAM_44)
    sc_init_leg, dur_init_leg, _ = nb_init_legacy.build_scene()

    nb_build_legacy = NotebookCanvas()
    nb_build_legacy.text(PANGRAM_44)
    sc_build_leg, dur_build_leg, _ = nb_build_legacy.build_scene(cadence="legacy")
    sc_explicit_px, dur_explicit_px, _ = nb_build_legacy.build_scene(glyph_px_per_sec=380.0)

    # Prior baseline for 44-char pangram at 380 px/s was ~4.213s (10.44 chars/sec)
    for sc, dur in [
        (sc_init_leg, dur_init_leg),
        (sc_build_leg, dur_build_leg),
        (sc_explicit_px, dur_explicit_px),
    ]:
        assert not any(it[0] == "pause" for it in sc.items)
        assert dur == pytest.approx(4.213, abs=0.05)


def test_schedule_by_speed_pause_items_and_invariants() -> None:
    s1 = build_handwriting_strokes("Hi", x=20, y=40, size=26.0)
    s2 = build_handwriting_strokes("there", x=80, y=40, size=26.0)

    sched_no_pause, dur_no_pause = schedule_by_speed(
        [("strokes", s1), ("strokes", s2)],
        glyph_px_per_sec=300.0,
    )
    sched_with_pause, dur_with_pause = schedule_by_speed(
        [("strokes", s1), ("pause", 0.40), ("strokes", s2)],
        glyph_px_per_sec=300.0,
    )

    assert any(it[0] == "pause" for it in sched_with_pause)
    assert dur_with_pause > dur_no_pause + 0.30
    for i in range(len(sched_with_pause) - 1):
        assert sched_with_pause[i][3] <= sched_with_pause[i + 1][2] + 1e-9
    assert sched_with_pause[-1][3] <= 0.96 + 1e-9


def test_native_and_cairo_parity_with_pause_items() -> None:
    if not native_available():
        pytest.skip("Native C11 backend not available")

    nb = NotebookCanvas(width=640, height=360, ruled=True, seed=11)
    nb.text("Hello, world!\nSecond line here.", size=26.0)
    sc_base, _, _ = nb.build_scene()
    pauses = [it for it in sc_base.items if it[0] == "pause"]
    assert len(pauses) >= 3

    paper = create_notebook_paper_native(640, 360, ruled=True, seed=11)
    sc_native = IncrementalWhiteboardScene(paper, sc_base.items, W=640, H=360, backend="native")
    sc_cairo = IncrementalWhiteboardScene(paper, sc_base.items, W=640, H=360, backend="cairo")

    # Mid-pause frame: neither backend draws a pen nib, and pixels match closely
    pause_mid_t = 0.5 * (pauses[0][2] + pauses[0][3])
    f_nat_p, draw_nat_p = sc_native.render_frame(pause_mid_t)
    f_cai_p, draw_cai_p = sc_cairo.render_frame(pause_mid_t)
    assert draw_nat_p is False
    assert draw_cai_p is False
    assert float(np.mean(np.abs(f_nat_p.astype(np.float32) - f_cai_p.astype(np.float32)))) < 0.5

    # End frame parity
    f_nat_end, _ = sc_native.render_frame(1.0)
    f_cai_end, _ = sc_cairo.render_frame(1.0)
    assert float(np.mean(np.abs(f_nat_end.astype(np.float32) - f_cai_end.astype(np.float32)))) < 0.5


@pytest.mark.parametrize("aspect", ["16:9", "9:16"])
def test_webpage_canvas_wrapped_margin_note_pauses(aspect: str) -> None:
    html = "<html><body><h1>Headline</h1><p>This benchmark claim needs a closer look.</p></body></html>"
    wp = WebpageCanvas.from_html(html, aspect=aspect, use_browser=False, sfx=False)
    long_note = (
        "This margin note is deliberately long enough to wrap across multiple lines, "
        "so we can verify word pauses and line breaks!"
    )
    wp.highlight("benchmark claim", note=long_note)
    wp.stamp("CAP")

    tl = wp._compile_timeline()
    if aspect == "16:9":
        items = tl["sched_doc"]
    else:
        assert tl["abs_pad_groups"]
        items = tl["abs_pad_groups"][0][1]

    stroke_items = [it for it in items if it[0] == "strokes"]
    pause_items = [it for it in items if it[0] == "pause"]
    pause_kinds = {it[1].get("kind") for it in pause_items if isinstance(it[1], dict)}

    assert len(stroke_items) >= 6  # Split across lines and words, not merged into one batch
    assert "word" in pause_kinds
    assert "line" in pause_kinds

    # Stamp beat keeps its punchy 0.24s impact duration
    stamp_beat = wp._beats[-1]
    stamp_items = stamp_beat.doc_items if aspect == "16:9" else stamp_beat.pad_items
    assert stamp_items[0][2] == pytest.approx(0.24)


def test_story_canvas_cadence_pauses_and_voiceover_sync() -> None:
    sc = StoryCanvas(width=640, height=360, voice="silent", active_camera=False, seed=7)
    sc.title("Hello, world!", subtitle="Two words here")
    tl_plain = sc._compile_timeline()
    pause_kinds = {
        it[1].get("kind")
        for it in tl_plain["sched"]
        if it[0] == "pause" and isinstance(it[1], dict)
    }
    assert "clause" in pause_kinds or "word" in pause_kinds
    assert "line" in pause_kinds

    # Voiceover duration stretching stays locked to spoken beat duration
    sc_nat = StoryCanvas(width=640, height=360, voice="silent", active_camera=False, seed=7, cadence="natural")
    sc_leg = StoryCanvas(width=640, height=360, voice="silent", active_camera=False, seed=7, cadence="legacy")
    spoken = "This is a spoken sentence that defines the exact voiceover beat length."
    with sc_nat.voiceover(spoken):
        sc_nat.title("Beat Title", subtitle="Sub")
    with sc_leg.voiceover(spoken):
        sc_leg.title("Beat Title", subtitle="Sub")
    assert sc_nat._compile_timeline()["total_dur"] == pytest.approx(
        sc_leg._compile_timeline()["total_dur"], abs=1e-6
    )


def test_storyboard_inherits_cadence_defaults() -> None:
    nb = NotebookCanvas(width=480, height=270, ruled=True, seed=1)
    nb.text(PANGRAM_44)

    sb_nat = Storyboard([nb], width=480, height=270, fps=10)
    _, _, comp_nat = sb_nat._compile_entries()
    dur_nat = comp_nat[0][1]

    sb_leg = Storyboard([nb], width=480, height=270, fps=10, cadence="legacy")
    _, _, comp_leg = sb_leg._compile_entries()
    dur_leg = comp_leg[0][1]

    _, dur_expected_leg, _ = nb.build_scene(glyph_px_per_sec=380.0)
    assert 2.5 <= (len(PANGRAM_44) / dur_nat) <= 3.5
    assert dur_leg == pytest.approx(dur_expected_leg, abs=1e-6)


def test_cli_render_auto_duration_and_explicit_duration() -> None:
    def _gif_total_ms(path: Path) -> int:
        with Image.open(path) as im:
            total = 0
            for idx in range(getattr(im, "n_frames", 1)):
                im.seek(idx)
                total += int(im.info.get("duration", 0))
            return total

    with tempfile.TemporaryDirectory() as tmp:
        short_gif = Path(tmp) / "short.gif"
        long_gif = Path(tmp) / "long.gif"
        fixed_gif = Path(tmp) / "fixed.gif"

        rc1 = cli_main([
            "render", r"E = mc^2", "-o", str(short_gif),
            "--width", "320", "--height", "180", "--fps", "10", "--hold", "0.0",
        ])
        rc2 = cli_main([
            "render", r"\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}", "-o", str(long_gif),
            "--width", "480", "--height", "180", "--fps", "10", "--hold", "0.0",
        ])
        rc3 = cli_main([
            "render", r"E = mc^2", "-o", str(fixed_gif),
            "--width", "320", "--height", "180", "--fps", "10", "--duration", "3.0", "--hold", "0.0",
        ])

        assert rc1 == 0 and rc2 == 0 and rc3 == 0
        ms_short = _gif_total_ms(short_gif)
        ms_long = _gif_total_ms(long_gif)
        ms_fixed = _gif_total_ms(fixed_gif)

        assert ms_long > ms_short * 1.5
        assert 2800 <= ms_fixed <= 3200


def test_build_handwriting_and_mathjax_signatures_preserved() -> None:
    st_dicts = build_handwriting_strokes("Hello world", x=10, y=20, size=24)
    assert isinstance(st_dicts, list) and len(st_dicts) > 0
    assert isinstance(st_dicts[0], dict) and "pts" in st_dicts[0]

    st_raw = build_handwriting_strokes("Hello", x=10, y=20, size=24, as_dicts=False)
    assert isinstance(st_raw, list) and isinstance(st_raw[0], list)

    res = build_mathjax_strokes(r"E = mc^2", x=10, y=20, size=24)
    assert isinstance(res, tuple) and len(res) == 3
    strokes, width, anchors = res
    assert isinstance(strokes, list) and isinstance(width, float) and isinstance(anchors, dict)


def test_multipage_notebook_canvas_with_pauses_and_legacy() -> None:
    nb = NotebookCanvas(width=640, height=360, ruled=True, seed=5)
    nb.text("Page one, first sentence.")
    nb.page_break(pan_duration_s=0.5)
    nb.text("Page two, second sentence.")

    sc_nat, dur_nat, oy_nat = nb.build_scene(cadence="natural")
    sc_leg, dur_leg, oy_leg = nb.build_scene(cadence="legacy")

    assert oy_nat is not None and oy_leg is not None
    assert oy_nat(0.0) == pytest.approx(0.0)
    assert oy_nat(1.0) > 0.0
    assert oy_leg(1.0) > 0.0
    assert dur_nat > dur_leg
    assert any(it[0] == "pause" for it in sc_nat.items)
    assert not any(it[0] == "pause" for it in sc_leg.items)
