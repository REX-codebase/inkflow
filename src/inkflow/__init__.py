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
)
from .scene import (
    IncrementalWhiteboardScene,
    schedule_sequential,
    schedule_parallel,
)
from .storyboard import Storyboard
from .paper3d import Paper3DScene
from .layout import NotebookCanvas
from .native_backend import NativeInkflow

# v0.7.0 surface
from .doodles import DoodleLibrary, doodle
from .ingest import IngestPipeline
from .roast_audio import RoastAudio, generate_roast_sfx
from .webpage import WebpageCanvas, RoastCanvas

__version__ = "0.7.0"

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
    "catmull_rom_chain",
    "add_hand_wobble",
    "stroke_length",
    "curved_arrow_strokes",
    "lone_pair_strokes",
    "hand_box_strokes",
    "hand_underline_strokes",
    "hand_line_stroke",
    "hand_polygon_ring_strokes",
    "GLYPHS",
    "LATEX_SYMBOLS",
    "measure_line_width",
    "build_handwriting_strokes",
    "Anchor",
    "BBox",
    "build_mathjax_strokes",
    "measure_mathjax_bbox",
    "measure_mathjax_width",
    "create_notebook_paper_surface",
    "draw_organic_highlighter_progressive",
    "draw_chisel_highlighter_nib",
    "draw_brush_strokes_progressive",
    "draw_fountain_pen_nib",
    "IncrementalWhiteboardScene",
    "schedule_sequential",
    "schedule_parallel",
    "Storyboard",
    "Paper3DScene",
    "NotebookCanvas",
    "NativeInkflow",
    "DoodleLibrary",
    "doodle",
    "IngestPipeline",
    "RoastAudio",
    "generate_roast_sfx",
    "WebpageCanvas",
    "RoastCanvas",
    "__version__",
]
