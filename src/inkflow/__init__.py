"""InkFlow: Stroke-by-stroke hand-drawn editorial whiteboard & MathJax animation engine."""

from .palette import (
    INK,
    CRIMSON,
    ROYAL,
    GOLD,
    TEAL,
    ORANGE,
    SEPIA,
    PURPLE,
    COLOR_MAP,
    HL_YELLOW,
    HL_BLUE,
    HL_PINK,
    HL_GREEN,
)
from .geometry import (
    catmull_rom_chain,
    add_hand_wobble,
    stroke_length,
    curved_arrow_strokes,
    lone_pair_strokes,
    hand_box_strokes,
    hand_underline_strokes,
    hand_line_stroke,
    hand_polygon_ring_strokes,
)
from .glyphs import (
    GLYPHS,
    LATEX_SYMBOLS,
    measure_line_width,
    build_handwriting_strokes,
)
from .mathjax import (
    Anchor,
    BBox,
    build_mathjax_strokes,
    measure_mathjax_bbox,
    measure_mathjax_width,
)
from .surface import (
    create_notebook_paper_surface,
    draw_organic_highlighter_progressive,
    draw_chisel_highlighter_nib,
    draw_brush_strokes_progressive,
    draw_fountain_pen_nib,
    TracedWatercolorArt,
)
from .native_backend import (
    NativeWhiteboardScene,
    PackedStrokeBatch,
    create_notebook_paper_native,
    native_available,
)
from .scene import (
    schedule_sequential,
    IncrementalWhiteboardScene,
)

__version__ = "0.4.0"

__all__ = [
    "INK",
    "CRIMSON",
    "ROYAL",
    "GOLD",
    "TEAL",
    "ORANGE",
    "SEPIA",
    "PURPLE",
    "COLOR_MAP",
    "HL_YELLOW",
    "HL_BLUE",
    "HL_PINK",
    "HL_GREEN",
    "GLYPHS",
    "LATEX_SYMBOLS",
    "Anchor",
    "BBox",
    "catmull_rom_chain",
    "add_hand_wobble",
    "stroke_length",
    "measure_line_width",
    "measure_mathjax_bbox",
    "measure_mathjax_width",
    "build_handwriting_strokes",
    "build_mathjax_strokes",
    "schedule_sequential",
    "curved_arrow_strokes",
    "lone_pair_strokes",
    "hand_box_strokes",
    "hand_underline_strokes",
    "hand_line_stroke",
    "hand_polygon_ring_strokes",
    "create_notebook_paper_surface",
    "create_notebook_paper_native",
    "draw_organic_highlighter_progressive",
    "draw_chisel_highlighter_nib",
    "draw_brush_strokes_progressive",
    "draw_fountain_pen_nib",
    "TracedWatercolorArt",
    "IncrementalWhiteboardScene",
    "NativeWhiteboardScene",
    "PackedStrokeBatch",
    "native_available",
]
