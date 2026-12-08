r"""
Reusable core engine for editorial-whiteboard-video (v2 with Handwritten MathJax & Chemistry Engine):
- Mixed-case (A-Z, a-z, 0-9, Greek, math/chemistry symbols) single-stroke vector handwriting font
  with variable-pressure calligraphic brush rendering
- Handwritten MathJax / LaTeX parser & layout engine:
    * Subscripts (_) and superscripts (^) with stacked sub+super support
    * Fractions (\frac{num}{den})
    * Reaction arrows (\xrightarrow[below]{above}, \xrightleftharpoons[below]{above})
    * Vertical single & double chemical bonds (\upbond{X}, \downbond{X}, \updouble{X}, \downdouble{X})
    * Inline color spans (\color{crimson}{...}, royal, teal, orange, gold, sepia, ink)
    * Boxed formulas (\boxed{...})
    * Named anchors (\anchor{id}{...}) for pixel-accurate curved electron-pushing arrows & lone pairs
- Strict single-pen sequential scheduling (schedule_sequential)
- Incremental baked-surface rendering (SceneRenderer) for fast 1080p long-form video generation
- Organic rough-edged chisel-marker highlighter & realistic shaded fountain pen nib
- Warm rag-paper grain & subtle notebook ruling helpers
"""

import math
import re
import cv2
import numpy as np
import cairo

INK = (0.11, 0.11, 0.13)
CRIMSON = (0.78, 0.16, 0.16)
ROYAL = (0.12, 0.35, 0.62)
GOLD = (0.78, 0.54, 0.08)
TEAL = (0.10, 0.50, 0.43)
ORANGE = (0.84, 0.35, 0.10)
SEPIA = (0.42, 0.37, 0.31)
PURPLE = (0.46, 0.20, 0.58)

COLOR_MAP = {
    "ink": INK,
    "black": INK,
    "crimson": CRIMSON,
    "red": CRIMSON,
    "royal": ROYAL,
    "blue": ROYAL,
    "gold": GOLD,
    "teal": TEAL,
    "green": TEAL,
    "orange": ORANGE,
    "sepia": SEPIA,
    "purple": PURPLE,
}

HL_YELLOW = (0.98, 0.87, 0.36)
HL_BLUE = (0.64, 0.84, 0.98)
HL_PINK = (0.98, 0.72, 0.76)
HL_GREEN = (0.68, 0.92, 0.76)


def _hash_noise(i, seed=0):
    x = math.sin(i * 12.9898 + seed * 78.233) * 43758.5453
    return (x - math.floor(x)) * 2.0 - 1.0


def catmull_rom_chain(pts, samples_per_seg=5):
    if len(pts) < 3:
        return list(pts)
    ext = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    out.append(pts[-1])
    return out


def add_hand_wobble(pts, amp=0.45, seed=1):
    if len(pts) < 2 or amp <= 0:
        return pts
    out = []
    for i, (x, y) in enumerate(pts):
        edge = min(1.0, i / 3.0, (len(pts) - 1 - i) / 3.0) if len(pts) > 4 else 0.5
        out.append((x + _hash_noise(i * 1.37, seed) * amp * edge, y + _hash_noise(i * 1.91, seed + 17) * amp * edge))
    return out


def stroke_length(pts):
    return sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts)))


def _circle_pts(cx, cy, r, n=14):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n + 1)]


GLYPHS = {
    # Uppercase A-Z
    'A': (0.76, [[(0.05, 0.98), (0.37, 0.04), (0.70, 0.98)], [(0.16, 0.66), (0.60, 0.64)]]),
    'B': (0.72, [[(0.10, 0.05), (0.10, 0.98)], [(0.10, 0.07), (0.50, 0.07), (0.62, 0.22), (0.54, 0.44), (0.12, 0.50)], [(0.12, 0.50), (0.58, 0.52), (0.66, 0.74), (0.54, 0.96), (0.10, 0.98)]]),
    'C': (0.70, [[(0.64, 0.18), (0.44, 0.04), (0.18, 0.18), (0.08, 0.52), (0.20, 0.88), (0.46, 0.98), (0.66, 0.84)]]),
    'D': (0.74, [[(0.10, 0.06), (0.10, 0.98)], [(0.10, 0.08), (0.46, 0.08), (0.66, 0.30), (0.66, 0.72), (0.44, 0.96), (0.10, 0.98)]]),
    'E': (0.66, [[(0.12, 0.06), (0.10, 0.98)], [(0.12, 0.08), (0.60, 0.06)], [(0.12, 0.50), (0.50, 0.49)], [(0.10, 0.96), (0.62, 0.95)]]),
    'F': (0.62, [[(0.12, 0.06), (0.10, 0.98)], [(0.12, 0.08), (0.58, 0.06)], [(0.12, 0.50), (0.48, 0.48)]]),
    'G': (0.76, [[(0.64, 0.18), (0.42, 0.04), (0.16, 0.20), (0.08, 0.54), (0.20, 0.88), (0.48, 0.98), (0.68, 0.82), (0.68, 0.54), (0.42, 0.54)]]),
    'H': (0.74, [[(0.10, 0.06), (0.10, 0.98)], [(0.62, 0.06), (0.62, 0.98)], [(0.10, 0.50), (0.62, 0.48)]]),
    'I': (0.40, [[(0.08, 0.08), (0.34, 0.08)], [(0.21, 0.08), (0.20, 0.96)], [(0.07, 0.96), (0.35, 0.96)]]),
    'J': (0.56, [[(0.46, 0.06), (0.44, 0.78), (0.30, 0.98), (0.12, 0.92), (0.06, 0.74)]]),
    'K': (0.72, [[(0.10, 0.06), (0.10, 0.98)], [(0.62, 0.08), (0.12, 0.54), (0.64, 0.98)]]),
    'L': (0.62, [[(0.12, 0.06), (0.10, 0.96), (0.58, 0.96)]]),
    'M': (0.88, [[(0.08, 0.98), (0.10, 0.06), (0.44, 0.62), (0.78, 0.06), (0.80, 0.98)]]),
    'N': (0.76, [[(0.10, 0.98), (0.10, 0.06), (0.64, 0.96), (0.64, 0.06)]]),
    'O': (0.78, [[(0.39, 0.05), (0.16, 0.18), (0.08, 0.52), (0.18, 0.86), (0.41, 0.98), (0.64, 0.86), (0.70, 0.50), (0.60, 0.16), (0.39, 0.05)]]),
    'P': (0.70, [[(0.10, 0.06), (0.10, 0.98)], [(0.10, 0.08), (0.48, 0.08), (0.64, 0.24), (0.60, 0.46), (0.44, 0.56), (0.10, 0.56)]]),
    'Q': (0.80, [[(0.39, 0.05), (0.16, 0.18), (0.08, 0.52), (0.18, 0.86), (0.41, 0.98), (0.64, 0.86), (0.70, 0.50), (0.60, 0.16), (0.39, 0.05)], [(0.48, 0.74), (0.74, 1.02)]]),
    'R': (0.74, [[(0.10, 0.06), (0.10, 0.98)], [(0.10, 0.08), (0.48, 0.08), (0.62, 0.22), (0.58, 0.44), (0.42, 0.54), (0.10, 0.54)], [(0.36, 0.54), (0.66, 0.98)]]),
    'S': (0.70, [[(0.60, 0.16), (0.40, 0.04), (0.16, 0.14), (0.12, 0.34), (0.34, 0.48), (0.58, 0.62), (0.62, 0.84), (0.42, 0.98), (0.16, 0.92), (0.08, 0.80)]]),
    'T': (0.70, [[(0.06, 0.08), (0.66, 0.06)], [(0.35, 0.08), (0.34, 0.98)]]),
    'U': (0.74, [[(0.10, 0.06), (0.10, 0.72), (0.24, 0.96), (0.48, 0.96), (0.64, 0.72), (0.64, 0.06)]]),
    'V': (0.74, [[(0.06, 0.06), (0.37, 0.98), (0.68, 0.06)]]),
    'W': (0.94, [[(0.06, 0.06), (0.24, 0.98), (0.47, 0.38), (0.68, 0.98), (0.88, 0.06)]]),
    'X': (0.70, [[(0.08, 0.06), (0.64, 0.98)], [(0.64, 0.06), (0.08, 0.98)]]),
    'Y': (0.70, [[(0.06, 0.06), (0.35, 0.52), (0.64, 0.06)], [(0.35, 0.52), (0.34, 0.98)]]),
    'Z': (0.70, [[(0.08, 0.08), (0.62, 0.08), (0.08, 0.96), (0.64, 0.96)]]),
    # Lowercase a-z
    'a': (0.60, [[(0.50, 0.48), (0.36, 0.38), (0.14, 0.46), (0.08, 0.72), (0.18, 0.96), (0.38, 0.96), (0.50, 0.78)], [(0.50, 0.40), (0.50, 0.90), (0.56, 0.98)]]),
    'b': (0.62, [[(0.12, 0.04), (0.12, 0.98)], [(0.12, 0.54), (0.28, 0.38), (0.48, 0.44), (0.56, 0.68), (0.46, 0.94), (0.24, 0.98), (0.12, 0.86)]]),
    'c': (0.54, [[(0.48, 0.48), (0.34, 0.38), (0.14, 0.48), (0.08, 0.72), (0.18, 0.94), (0.38, 0.98), (0.50, 0.88)]]),
    'd': (0.62, [[(0.50, 0.54), (0.34, 0.38), (0.14, 0.46), (0.08, 0.72), (0.18, 0.96), (0.38, 0.96), (0.50, 0.82)], [(0.50, 0.04), (0.50, 0.92), (0.56, 0.98)]]),
    'e': (0.56, [[(0.10, 0.68), (0.48, 0.66), (0.48, 0.48), (0.32, 0.38), (0.14, 0.48), (0.08, 0.72), (0.18, 0.94), (0.40, 0.98), (0.52, 0.90)]]),
    'f': (0.44, [[(0.42, 0.12), (0.30, 0.04), (0.20, 0.14), (0.20, 0.98)], [(0.06, 0.44), (0.38, 0.42)]]),
    'g': (0.60, [[(0.50, 0.48), (0.34, 0.38), (0.14, 0.46), (0.08, 0.70), (0.18, 0.92), (0.38, 0.92), (0.50, 0.76)], [(0.50, 0.40), (0.50, 1.08), (0.36, 1.24), (0.16, 1.22), (0.10, 1.12)]]),
    'h': (0.60, [[(0.12, 0.04), (0.12, 0.98)], [(0.12, 0.56), (0.28, 0.38), (0.46, 0.44), (0.50, 0.64), (0.50, 0.98)]]),
    'i': (0.28, [[(0.14, 0.40), (0.14, 0.96)], [(0.14, 0.18), (0.15, 0.24)]]),
    'j': (0.34, [[(0.22, 0.40), (0.22, 1.08), (0.12, 1.24), (0.02, 1.18)], [(0.22, 0.18), (0.23, 0.24)]]),
    'k': (0.56, [[(0.12, 0.04), (0.12, 0.98)], [(0.48, 0.40), (0.14, 0.70), (0.50, 0.98)]]),
    'l': (0.28, [[(0.14, 0.04), (0.14, 0.92), (0.22, 0.98)]]),
    'm': (0.86, [[(0.10, 0.40), (0.10, 0.98)], [(0.10, 0.54), (0.24, 0.38), (0.40, 0.46), (0.42, 0.98)], [(0.42, 0.54), (0.58, 0.38), (0.74, 0.46), (0.76, 0.98)]]),
    'n': (0.60, [[(0.12, 0.40), (0.12, 0.98)], [(0.12, 0.56), (0.28, 0.38), (0.46, 0.44), (0.50, 0.64), (0.50, 0.98)]]),
    'o': (0.60, [[(0.30, 0.38), (0.12, 0.48), (0.08, 0.70), (0.16, 0.92), (0.32, 0.98), (0.48, 0.88), (0.52, 0.66), (0.44, 0.44), (0.30, 0.38)]]),
    'p': (0.62, [[(0.12, 0.40), (0.12, 1.24)], [(0.12, 0.54), (0.28, 0.38), (0.48, 0.44), (0.54, 0.68), (0.46, 0.92), (0.26, 0.96), (0.12, 0.84)]]),
    'q': (0.62, [[(0.50, 0.54), (0.34, 0.38), (0.14, 0.46), (0.08, 0.70), (0.18, 0.94), (0.36, 0.94), (0.50, 0.80)], [(0.50, 0.40), (0.50, 1.24)]]),
    'r': (0.44, [[(0.12, 0.40), (0.12, 0.98)], [(0.12, 0.58), (0.24, 0.40), (0.38, 0.42)]]),
    's': (0.52, [[(0.44, 0.46), (0.28, 0.38), (0.12, 0.44), (0.12, 0.58), (0.30, 0.68), (0.46, 0.78), (0.44, 0.92), (0.26, 0.98), (0.10, 0.90)]]),
    't': (0.42, [[(0.20, 0.12), (0.20, 0.88), (0.28, 0.98), (0.38, 0.94)], [(0.06, 0.42), (0.36, 0.40)]]),
    'u': (0.60, [[(0.12, 0.40), (0.12, 0.80), (0.22, 0.96), (0.38, 0.96), (0.50, 0.78)], [(0.50, 0.40), (0.50, 0.98)]]),
    'v': (0.56, [[(0.08, 0.40), (0.28, 0.98), (0.48, 0.40)]]),
    'w': (0.80, [[(0.06, 0.40), (0.20, 0.98), (0.40, 0.56), (0.58, 0.98), (0.74, 0.40)]]),
    'x': (0.56, [[(0.08, 0.40), (0.48, 0.98)], [(0.48, 0.40), (0.08, 0.98)]]),
    'y': (0.58, [[(0.08, 0.40), (0.28, 0.94)], [(0.50, 0.40), (0.18, 1.24)]]),
    'z': (0.54, [[(0.08, 0.42), (0.46, 0.42), (0.08, 0.96), (0.48, 0.96)]]),
    # Digits 0-9
    '0': (0.70, [[(0.35, 0.06), (0.14, 0.24), (0.10, 0.54), (0.18, 0.86), (0.37, 0.98), (0.56, 0.82), (0.60, 0.48), (0.52, 0.18), (0.35, 0.06)]]),
    '1': (0.48, [[(0.14, 0.22), (0.28, 0.06), (0.28, 0.98)], [(0.12, 0.98), (0.44, 0.98)]]),
    '2': (0.68, [[(0.10, 0.24), (0.28, 0.06), (0.50, 0.08), (0.60, 0.28), (0.44, 0.56), (0.10, 0.96), (0.62, 0.96)]]),
    '3': (0.66, [[(0.12, 0.16), (0.36, 0.05), (0.56, 0.18), (0.52, 0.40), (0.30, 0.48), (0.56, 0.60), (0.58, 0.84), (0.36, 0.98), (0.12, 0.88)]]),
    '4': (0.70, [[(0.48, 0.98), (0.48, 0.06), (0.08, 0.66), (0.64, 0.66)]]),
    '5': (0.68, [[(0.56, 0.08), (0.16, 0.08), (0.14, 0.48), (0.44, 0.44), (0.60, 0.62), (0.54, 0.88), (0.34, 0.98), (0.12, 0.88)]]),
    '6': (0.68, [[(0.54, 0.12), (0.32, 0.06), (0.14, 0.28), (0.10, 0.68), (0.24, 0.96), (0.50, 0.94), (0.60, 0.72), (0.46, 0.52), (0.14, 0.56)]]),
    '7': (0.66, [[(0.08, 0.08), (0.60, 0.08), (0.24, 0.98)]]),
    '8': (0.68, [[(0.34, 0.48), (0.14, 0.34), (0.16, 0.14), (0.35, 0.06), (0.54, 0.16), (0.52, 0.36), (0.34, 0.48), (0.12, 0.66), (0.14, 0.88), (0.35, 0.98), (0.56, 0.86), (0.54, 0.64), (0.34, 0.48)]]),
    '9': (0.68, [[(0.56, 0.44), (0.34, 0.54), (0.14, 0.42), (0.14, 0.18), (0.34, 0.06), (0.56, 0.20), (0.56, 0.66), (0.42, 0.94), (0.18, 0.96)]]),
    # Punctuation & Math/Chem
    '!': (0.34, [[(0.17, 0.06), (0.16, 0.72)], [(0.16, 0.88), (0.17, 0.96)]]),
    '?': (0.62, [[(0.12, 0.24), (0.26, 0.06), (0.46, 0.08), (0.54, 0.26), (0.42, 0.46), (0.28, 0.58), (0.28, 0.72)], [(0.28, 0.88), (0.29, 0.96)]]),
    '.': (0.28, [[(0.13, 0.88), (0.15, 0.96)]]),
    ',': (0.30, [[(0.17, 0.84), (0.09, 1.06)]]),
    ';': (0.30, [[(0.15, 0.44), (0.16, 0.50)], [(0.17, 0.84), (0.09, 1.06)]]),
    '-': (0.54, [[(0.08, 0.56), (0.46, 0.55)]]),
    '=': (0.62, [[(0.06, 0.42), (0.56, 0.41)], [(0.06, 0.68), (0.56, 0.67)]]),
    ':': (0.30, [[(0.15, 0.44), (0.16, 0.50)], [(0.15, 0.84), (0.16, 0.92)]]),
    "'": (0.26, [[(0.15, 0.08), (0.11, 0.30)]]),
    '"': (0.44, [[(0.13, 0.08), (0.09, 0.28)], [(0.30, 0.08), (0.26, 0.28)]]),
    '$': (0.70, [[(0.56, 0.20), (0.35, 0.10), (0.14, 0.20), (0.14, 0.38), (0.54, 0.58), (0.56, 0.78), (0.35, 0.90), (0.12, 0.80)], [(0.35, 0.00), (0.34, 1.02)]]),
    '%': (0.78, [[(0.64, 0.08), (0.14, 0.94)], [(0.22, 0.14), (0.12, 0.24), (0.22, 0.34), (0.32, 0.24), (0.22, 0.14)], [(0.56, 0.68), (0.46, 0.78), (0.56, 0.88), (0.66, 0.78), (0.56, 0.68)]]),
    '(': (0.40, [[(0.30, 0.04), (0.14, 0.32), (0.14, 0.70), (0.30, 0.98)]]),
    ')': (0.40, [[(0.10, 0.04), (0.26, 0.32), (0.26, 0.70), (0.10, 0.98)]]),
    '[': (0.42, [[(0.32, 0.02), (0.12, 0.02), (0.12, 1.02), (0.32, 1.02)]]),
    ']': (0.42, [[(0.10, 0.02), (0.30, 0.02), (0.30, 1.02), (0.10, 1.02)]]),
    '/': (0.52, [[(0.44, 0.04), (0.08, 0.98)]]),
    '+': (0.60, [[(0.30, 0.26), (0.30, 0.82)], [(0.06, 0.54), (0.54, 0.54)]]),
    '<': (0.60, [[(0.50, 0.24), (0.10, 0.54), (0.50, 0.84)]]),
    '>': (0.60, [[(0.10, 0.24), (0.50, 0.54), (0.10, 0.84)]]),
    '&': (0.76, [[(0.66, 0.96), (0.18, 0.36), (0.16, 0.16), (0.34, 0.06), (0.48, 0.16), (0.42, 0.36), (0.10, 0.66), (0.16, 0.92), (0.40, 0.96), (0.68, 0.56)]]),
    ' ': (0.36, []),
    # Greek & Chemistry/Math Special Glyphs (accessed via single unicode chars or \cmd)
    'α': (0.66, [[(0.58, 0.42), (0.46, 0.76), (0.28, 0.96), (0.12, 0.88), (0.08, 0.64), (0.20, 0.42), (0.38, 0.46), (0.48, 0.72), (0.56, 0.96), (0.64, 0.92)]]),
    'β': (0.64, [[(0.14, 1.22), (0.18, 0.26), (0.32, 0.06), (0.50, 0.10), (0.54, 0.28), (0.38, 0.44), (0.22, 0.48), (0.46, 0.52), (0.58, 0.72), (0.48, 0.94), (0.26, 0.96), (0.16, 0.88)]]),
    'δ': (0.62, [[(0.46, 0.16), (0.32, 0.06), (0.18, 0.14), (0.22, 0.30), (0.44, 0.50), (0.52, 0.72), (0.40, 0.94), (0.20, 0.96), (0.10, 0.78), (0.18, 0.54), (0.38, 0.46)]]),
    'Δ': (0.76, [[(0.38, 0.08), (0.08, 0.94), (0.68, 0.94), (0.38, 0.08)]]),
    'π': (0.70, [[(0.06, 0.42), (0.64, 0.40)], [(0.22, 0.42), (0.18, 0.96)], [(0.48, 0.41), (0.48, 0.88), (0.56, 0.96)]]),
    'σ': (0.66, [[(0.62, 0.42), (0.32, 0.42), (0.12, 0.54), (0.10, 0.78), (0.24, 0.96), (0.44, 0.92), (0.50, 0.68), (0.38, 0.46)]]),
    '≈': (0.68, [[(0.06, 0.44), (0.20, 0.34), (0.44, 0.50), (0.62, 0.40)], [(0.06, 0.68), (0.20, 0.58), (0.44, 0.74), (0.62, 0.64)]]),
    '≡': (0.66, [[(0.06, 0.34), (0.58, 0.34)], [(0.06, 0.54), (0.58, 0.54)], [(0.06, 0.74), (0.58, 0.74)]]),
    '×': (0.58, [[(0.10, 0.30), (0.48, 0.78)], [(0.48, 0.30), (0.10, 0.78)]]),
    '·': (0.30, [[(0.13, 0.52), (0.17, 0.56)]]),
    '°': (0.38, [_circle_pts(0.19, 0.24, 0.11, 10)]),
    '⊖': (0.74, [_circle_pts(0.37, 0.52, 0.30, 14), [(0.20, 0.52), (0.54, 0.52)]]),
    '⊕': (0.74, [_circle_pts(0.37, 0.52, 0.30, 14), [(0.20, 0.52), (0.54, 0.52)], [(0.37, 0.35), (0.37, 0.69)]]),
    '✓': (0.74, [[(0.08, 0.58), (0.28, 0.92), (0.68, 0.12)]]),
    '✗': (0.66, [[(0.10, 0.18), (0.56, 0.88)], [(0.56, 0.18), (0.10, 0.88)]]),
    '→': (1.10, [[(0.06, 0.54), (1.02, 0.54)], [(0.80, 0.36), (1.02, 0.54), (0.80, 0.72)]]),
    '↔': (1.24, [[(0.08, 0.54), (1.16, 0.54)], [(0.28, 0.38), (0.08, 0.54), (0.28, 0.70)], [(0.96, 0.38), (1.16, 0.54), (0.96, 0.70)]]),
    '⇌': (1.24, [[(0.08, 0.42), (1.14, 0.42), (0.94, 0.26)], [(1.14, 0.66), (0.08, 0.66), (0.28, 0.82)]]),
    '≥': (0.62, [[(0.10, 0.16), (0.52, 0.44), (0.10, 0.72)], [(0.10, 0.88), (0.52, 0.88)]]),
    '≤': (0.62, [[(0.52, 0.16), (0.10, 0.44), (0.52, 0.72)], [(0.10, 0.88), (0.52, 0.88)]]),
    '⇒': (1.16, [[(0.06, 0.42), (0.94, 0.42)], [(0.06, 0.66), (0.94, 0.66)], [(0.78, 0.28), (1.06, 0.54), (0.78, 0.80)]]),
    '—': (0.76, [[(0.06, 0.54), (0.70, 0.54)]]),
    '↑': (0.56, [[(0.28, 0.94), (0.28, 0.10)], [(0.10, 0.32), (0.28, 0.10), (0.46, 0.32)]]),
    '↓': (0.56, [[(0.28, 0.10), (0.28, 0.94)], [(0.10, 0.72), (0.28, 0.94), (0.46, 0.72)]]),
    '•': (0.32, [_circle_pts(0.16, 0.56, 0.08, 8)]),
}

LATEX_SYMBOLS = {
    'alpha': 'α',
    'beta': 'β',
    'delta': 'δ',
    'Delta': 'Δ',
    'pi': 'π',
    'sigma': 'σ',
    'approx': '≈',
    'equiv': '≡',
    'times': '×',
    'cdot': '·',
    'circ': '°',
    'deg': '°',
    'ominus': '⊖',
    'oplus': '⊕',
    'checkmark': '✓',
    'xmark': '✗',
    'to': '→',
    'rightarrow': '→',
    'leftrightarrow': '↔',
    'longleftrightarrow': '↔',
    'rightleftharpoons': '⇌',
    'ge': '≥',
    'geq': '≥',
    'le': '≤',
    'leq': '≤',
    'implies': '⇒',
    'Rightarrow': '⇒',
    'uparrow': '↑',
    'downarrow': '↓',
    'bullet': '•',
}


def measure_line_width(line, size=28):
    cx = 0.0
    for ch in line:
        adv, _ = GLYPHS.get(ch, GLYPHS.get(ch.upper(), GLYPHS[' ']))
        cx += adv * size * 1.02
    return cx


def _emit_char_strokes(ch, x, y, size, color, width, slant, seed, ci):
    adv, g_strokes = GLYPHS.get(ch, GLYPHS.get(ch.upper(), GLYPHS[' ']))
    dy_b = _hash_noise(ci * 3.1 + x * 0.07, seed) * size * 0.018
    out = []
    for si, st in enumerate(g_strokes):
        raw = [(x + (px + (0.5 - py) * slant) * size, y + py * size + dy_b) for px, py in st]
        sm = catmull_rom_chain(raw, 4) if len(raw) >= 3 else raw
        out.append({"pts": add_hand_wobble(sm, 0.24, seed + ci * 7 + si), "color": color, "width": width})
    return out, adv * size * 1.02


def build_handwriting_strokes(text, x, y, size=28, slant=-0.09, line_height=1.42, seed=10, angle_deg=0.0):
    """Build smooth mixed-case editorial notebook handwriting strokes (raw point lists)."""
    all_strokes = []
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    for li, line in enumerate(text.split('\n')):
        cx, cy = 0.0, li * size * line_height
        for ci, ch in enumerate(line):
            adv, g_strokes = GLYPHS.get(ch, GLYPHS.get(ch.upper(), GLYPHS[' ']))
            dy_b = _hash_noise(ci * 3.1 + li * 11, seed) * size * 0.022
            for si, st in enumerate(g_strokes):
                raw = []
                for px, py in st:
                    lx = cx + (px + (0.5 - py) * slant) * size
                    ly = cy + py * size + dy_b
                    raw.append((x + lx * ca - ly * sa, y + lx * sa + ly * ca))
                sm = catmull_rom_chain(raw, 4) if len(raw) >= 3 else raw
                all_strokes.append(add_hand_wobble(sm, 0.26, seed + ci * 7 + si))
            cx += adv * size * 1.02
    return all_strokes


# ==============================================================================
# HANDWRITTEN MATHJAX / CHEMISTRY PARSER & STROKE ENGINE
# ==============================================================================

def _read_braced(s, idx):
    """Read a {...} group starting at s[idx] == '{', returning (inner_str, next_idx)."""
    assert idx < len(s) and s[idx] == '{'
    depth = 0
    start = idx + 1
    i = idx
    while i < len(s):
        if s[i] == '{':
            depth += 1
        elif s[i] == '}':
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], len(s)


def _read_optional_bracket(s, idx):
    """Read an optional [...] group starting at s[idx] == '[', returning (inner_str, next_idx)."""
    if idx >= len(s) or s[idx] != '[':
        return None, idx
    depth = 0
    start = idx + 1
    i = idx
    while i < len(s):
        if s[i] == '[':
            depth += 1
        elif s[i] == ']':
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], len(s)


def _read_arg(s, idx):
    """Read either a braced {...} group or a single token (char or \\cmd)."""
    while idx < len(s) and s[idx] == ' ':
        idx += 1
    if idx >= len(s):
        return "", idx
    if s[idx] == '{':
        return _read_braced(s, idx)
    if s[idx] == '\\':
        j = idx + 1
        while j < len(s) and s[j].isalpha():
            j += 1
        return s[idx:j], j
    return s[idx], idx + 1


def _parse_mathjax(expr):
    """Parse MathJax-like string into a list of AST nodes."""
    nodes = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == '\\':
            # Escape spaces \, \; \!
            if i + 1 < n and expr[i + 1] == '%':
                nodes.append(('char', '%'))
                i += 2
                continue
            if i + 1 < n and expr[i + 1] in (',', ';', ' ', '!'):
                sp = 0.22 if expr[i + 1] == ',' else (0.38 if expr[i + 1] in (';', ' ') else -0.05)
                nodes.append(('space', sp))
                i += 2
                continue
            j = i + 1
            while j < n and expr[j].isalpha():
                j += 1
            cmd = expr[i + 1:j]
            i = j
            if cmd in LATEX_SYMBOLS:
                nodes.append(('char', LATEX_SYMBOLS[cmd]))
            elif cmd == 'text':
                arg, i = _read_arg(expr, i)
                nodes.append(('group', _parse_mathjax(arg)))
            elif cmd == 'color':
                cname, i = _read_arg(expr, i)
                body, i = _read_arg(expr, i)
                nodes.append(('color', cname.strip().lower(), _parse_mathjax(body)))
            elif cmd == 'boxed':
                body, i = _read_arg(expr, i)
                nodes.append(('boxed', _parse_mathjax(body)))
            elif cmd == 'anchor':
                aname, i = _read_arg(expr, i)
                body, i = _read_arg(expr, i)
                nodes.append(('anchor', aname.strip(), _parse_mathjax(body)))
            elif cmd == 'frac':
                num, i = _read_arg(expr, i)
                den, i = _read_arg(expr, i)
                nodes.append(('frac', _parse_mathjax(num), _parse_mathjax(den)))
            elif cmd in ('xrightarrow', 'xrightleftharpoons'):
                below, i = _read_optional_bracket(expr, i)
                above, i = _read_arg(expr, i)
                nodes.append(('xarrow', cmd, _parse_mathjax(above), _parse_mathjax(below) if below else []))
            elif cmd in ('upbond', 'downbond', 'updouble', 'downdouble'):
                body, i = _read_arg(expr, i)
                nodes.append(('vbond', cmd, _parse_mathjax(body)))
            elif cmd == 'qquad':
                nodes.append(('space', 1.2))
            elif cmd == 'quad':
                nodes.append(('space', 0.7))
            elif cmd in ('left', 'right'):
                pass
            else:
                # Unknown command: render literally
                for c in cmd:
                    nodes.append(('char', c))
        elif ch in ('_', '^'):
            is_sub = (ch == '_')
            arg, i = _read_arg(expr, i + 1)
            sub_nodes = _parse_mathjax(arg)
            # Attach to previous node if it's already a script container
            if nodes and nodes[-1][0] == 'scripts':
                prev = nodes[-1]
                if is_sub:
                    nodes[-1] = ('scripts', sub_nodes, prev[2])
                else:
                    nodes[-1] = ('scripts', prev[1], sub_nodes)
            else:
                nodes.append(('scripts', sub_nodes if is_sub else None, None if is_sub else sub_nodes))
        elif ch == '{':
            body, i = _read_braced(expr, i)
            nodes.append(('group', _parse_mathjax(body)))
        else:
            nodes.append(('char', ch))
            i += 1
    return nodes


def _measure_nodes(nodes, size):
    """Measure horizontal width of parsed MathJax AST at given size."""
    w = 0.0
    for node in nodes:
        kind = node[0]
        if kind == 'char':
            adv, _ = GLYPHS.get(node[1], GLYPHS.get(node[1].upper(), GLYPHS[' ']))
            w += adv * size * 1.02
        elif kind == 'space':
            w += node[1] * size
        elif kind == 'group':
            w += _measure_nodes(node[1], size)
        elif kind == 'color':
            w += _measure_nodes(node[2], size)
        elif kind == 'anchor':
            w += _measure_nodes(node[2], size)
        elif kind == 'boxed':
            w += _measure_nodes(node[1], size) + size * 0.56
        elif kind == 'scripts':
            sw1 = _measure_nodes(node[1], size * 0.62) if node[1] else 0.0
            sw2 = _measure_nodes(node[2], size * 0.62) if node[2] else 0.0
            w += max(sw1, sw2) + size * 0.06
        elif kind == 'frac':
            w1 = _measure_nodes(node[1], size * 0.78)
            w2 = _measure_nodes(node[2], size * 0.78)
            w += max(w1, w2) + size * 0.44
        elif kind == 'xarrow':
            wa = _measure_nodes(node[2], size * 0.64) if node[2] else 0.0
            wb = _measure_nodes(node[3], size * 0.64) if node[3] else 0.0
            w += max(size * 2.2, max(wa, wb) + size * 0.9) + size * 0.5
        elif kind == 'vbond':
            # Zero horizontal advance — attaches directly above/below previous atom!
            pass
    return w


def build_mathjax_strokes(expr, x, y, size=32, color=INK, width=2.4, slant=-0.08, seed=10, anchors=None):
    """
    Parse a MathJax-like string and build colored calligraphic strokes in natural left-to-right
    notebook writing order.
    Returns (strokes_list, total_width, anchors_dict).
    Each stroke is {"pts": [...], "color": (r,g,b), "width": float}.
    """
    if anchors is None:
        anchors = {}
    ast = _parse_mathjax(expr)
    strokes = []
    state = {"ci": 0, "last_atom_cx": x + size * 0.35}

    def emit(nodes, cx, cy, cur_size, cur_color, cur_width):
        for node in nodes:
            kind = node[0]
            if kind == 'char':
                ch = node[1]
                st, adv = _emit_char_strokes(ch, cx, cy, cur_size, cur_color, cur_width, slant, seed, state["ci"])
                strokes.extend(st)
                if ch not in (' ', '-', '='):
                    state["last_atom_cx"] = cx + adv * 0.46
                cx += adv
                state["ci"] += 1
            elif kind == 'space':
                cx += node[1] * cur_size
            elif kind == 'group':
                cx = emit(node[1], cx, cy, cur_size, cur_color, cur_width)
            elif kind == 'color':
                col = COLOR_MAP.get(node[1], cur_color)
                cx = emit(node[2], cx, cy, cur_size, col, cur_width)
            elif kind == 'anchor':
                aname = node[1]
                x0 = cx
                cx = emit(node[2], cx, cy, cur_size, cur_color, cur_width)
                anchors[aname] = (0.5 * (x0 + cx), cy + cur_size * 0.52, x0, cy, cx, cy + cur_size)
            elif kind == 'boxed':
                pad_x = cur_size * 0.28
                pad_y = cur_size * 0.22
                bx0 = cx
                cx += pad_x
                cx = emit(node[1], cx, cy, cur_size, cur_color, cur_width)
                bx1 = cx + pad_x
                cx = bx1
                by0, by1 = cy - pad_y, cy + cur_size * 1.18 + pad_y * 0.5
                box_pts = [
                    (bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1), (bx0, by0)
                ]
                # Break box into 4 hand-drawn sides
                for p0, p1 in zip(box_pts[:-1], box_pts[1:]):
                    pts = [(p0[0] + (p1[0] - p0[0]) * k / 10, p0[1] + (p1[1] - p0[1]) * k / 10) for k in range(11)]
                    strokes.append({"pts": add_hand_wobble(pts, 0.55, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.92})
                    state["ci"] += 1
            elif kind == 'scripts':
                sub_n, sup_n = node[1], node[2]
                sc_sz = cur_size * 0.62
                sc_w = max(1.45, cur_width * 0.78)
                x_start = cx
                end_x = cx
                if sub_n:
                    ex1 = emit(sub_n, x_start, cy + cur_size * 0.44, sc_sz, cur_color, sc_w)
                    end_x = max(end_x, ex1)
                if sup_n:
                    ex2 = emit(sup_n, x_start, cy - cur_size * 0.24, sc_sz, cur_color, sc_w)
                    end_x = max(end_x, ex2)
                cx = end_x + cur_size * 0.05
            elif kind == 'frac':
                num_n, den_n = node[1], node[2]
                f_sz = cur_size * 0.78
                f_w = max(1.6, cur_width * 0.85)
                w1 = _measure_nodes(num_n, f_sz)
                w2 = _measure_nodes(den_n, f_sz)
                fw = max(w1, w2) + cur_size * 0.36
                # Numerator
                emit(num_n, cx + (fw - w1) * 0.5, cy - cur_size * 0.42, f_sz, cur_color, f_w)
                # Fraction bar
                bar_y = cy + cur_size * 0.52
                bar_pts = [(cx + 4 + (fw - 8) * k / 10, bar_y) for k in range(11)]
                strokes.append({"pts": add_hand_wobble(bar_pts, 0.4, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.9})
                state["ci"] += 1
                # Denominator
                emit(den_n, cx + (fw - w2) * 0.5, cy + cur_size * 0.66, f_sz, cur_color, f_w)
                cx += fw + cur_size * 0.08
            elif kind == 'xarrow':
                atype, above_n, below_n = node[1], node[2], node[3]
                l_sz = cur_size * 0.64
                l_w = max(1.5, cur_width * 0.76)
                wa = _measure_nodes(above_n, l_sz) if above_n else 0.0
                wb = _measure_nodes(below_n, l_sz) if below_n else 0.0
                arrow_w = max(cur_size * 2.2, max(wa, wb) + cur_size * 0.85)
                cx += cur_size * 0.22
                ax0, ax1 = cx, cx + arrow_w
                ay = cy + cur_size * 0.54
                if atype == 'xrightarrow':
                    shaft = [(ax0 + (ax1 - ax0) * k / 12, ay) for k in range(13)]
                    strokes.append({"pts": add_hand_wobble(shaft, 0.45, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.95})
                    ah = cur_size * 0.24
                    strokes.append({"pts": [(ax1 - ah, ay - ah * 0.75), (ax1, ay), (ax1 - ah, ay + ah * 0.75)], "color": cur_color, "width": cur_width * 0.95})
                else:
                    # Reversible equilibrium harpoons
                    sep = cur_size * 0.13
                    ah = cur_size * 0.24
                    s1 = [(ax0 + (ax1 - ax0) * k / 12, ay - sep) for k in range(13)] + [(ax1 - ah, ay - sep - ah * 0.72)]
                    s2 = [(ax1 - (ax1 - ax0) * k / 12, ay + sep) for k in range(13)] + [(ax0 + ah, ay + sep + ah * 0.72)]
                    strokes.append({"pts": add_hand_wobble(s1, 0.38, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.9})
                    strokes.append({"pts": add_hand_wobble(s2, 0.38, seed + state["ci"] + 5), "color": cur_color, "width": cur_width * 0.9})
                state["ci"] += 2
                if above_n:
                    emit(above_n, ax0 + (arrow_w - wa) * 0.5, ay - cur_size * 0.92, l_sz, cur_color, l_w)
                if below_n:
                    emit(below_n, ax0 + (arrow_w - wb) * 0.5, ay + cur_size * 0.28, l_sz, cur_color, l_w)
                cx = ax1 + cur_size * 0.28
            elif kind == 'vbond':
                btype, body_n = node[1], node[2]
                acx = state["last_atom_cx"]
                bw = _measure_nodes(body_n, cur_size * 0.92)
                blen = cur_size * 0.78
                if btype in ('upbond', 'updouble'):
                    y_bot = cy - cur_size * 0.06
                    y_top = y_bot - blen
                    if btype == 'upbond':
                        strokes.append({"pts": add_hand_wobble([(acx, y_bot), (acx, y_top)], 0.3, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.95})
                    else:
                        dx = cur_size * 0.10
                        strokes.append({"pts": add_hand_wobble([(acx - dx, y_bot), (acx - dx, y_top)], 0.25, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.9})
                        strokes.append({"pts": add_hand_wobble([(acx + dx, y_bot), (acx + dx, y_top)], 0.25, seed + state["ci"] + 3), "color": cur_color, "width": cur_width * 0.9})
                    emit(body_n, acx - bw * 0.48, y_top - cur_size * 1.02, cur_size * 0.92, cur_color, cur_width * 0.95)
                else:
                    y_top = cy + cur_size * 1.06
                    y_bot = y_top + blen
                    if btype == 'downbond':
                        strokes.append({"pts": add_hand_wobble([(acx, y_top), (acx, y_bot)], 0.3, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.95})
                    else:
                        dx = cur_size * 0.10
                        strokes.append({"pts": add_hand_wobble([(acx - dx, y_top), (acx - dx, y_bot)], 0.25, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.9})
                        strokes.append({"pts": add_hand_wobble([(acx + dx, y_top), (acx + dx, y_bot)], 0.25, seed + state["ci"] + 3), "color": cur_color, "width": cur_width * 0.9})
                    emit(body_n, acx - bw * 0.48, y_bot + cur_size * 0.10, cur_size * 0.92, cur_color, cur_width * 0.95)
                state["ci"] += 2
        return cx

    end_x = emit(ast, x, y, size, color, width)
    return strokes, end_x - x, anchors


def measure_mathjax_width(expr, size=32):
    return _measure_nodes(_parse_mathjax(expr), size)


# ==============================================================================
# CHEMISTRY / NOTEBOOK GEOMETRY HELPERS
# ==============================================================================

def schedule_sequential(items, t_start=0.01, t_end=0.96, gap=0.004):
    """Strictly non-overlapping single-pen scheduler: t1[i] <= t0[i+1] ALWAYS."""
    if not items:
        return []
    n = len(items)
    total_gap = gap * max(0, n - 1)
    avail = max(0.05, (t_end - t_start) - total_gap)
    total_w = sum(max(0.05, w) for _, _, w in items)
    cur = t_start
    out = []
    for idx, (kind, payload, w) in enumerate(items):
        span = avail * (max(0.05, w) / total_w)
        out.append((kind, payload, cur, cur + span))
        cur += span + (gap if idx < n - 1 else 0.0)
    return out


def curved_arrow_strokes(p0, p1, bend=0.28, head_size=14, color=CRIMSON, width=2.4, seed=1):
    x0, y0 = p0
    x1, y1 = p1
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy) + 1e-6
    ctrl = (mx - dy / dist * dist * bend, my + dx / dist * dist * bend)
    shaft = [((1 - i / 20) ** 2 * x0 + 2 * (1 - i / 20) * (i / 20) * ctrl[0] + (i / 20) ** 2 * x1,
              (1 - i / 20) ** 2 * y0 + 2 * (1 - i / 20) * (i / 20) * ctrl[1] + (i / 20) ** 2 * y1) for i in range(21)]
    shaft = add_hand_wobble(shaft, 0.55, seed)
    ang = math.atan2(y1 - shaft[-3][1], x1 - shaft[-3][0])
    h1 = (x1 - head_size * math.cos(ang - 0.50), y1 - head_size * math.sin(ang - 0.50))
    h2 = (x1 - head_size * math.cos(ang + 0.50), y1 - head_size * math.sin(ang + 0.50))
    return [
        {"pts": shaft, "color": color, "width": width},
        {"pts": [h1, (x1, y1), h2], "color": color, "width": width},
    ]


def lone_pair_strokes(cx, cy, vertical=False, spacing=9.0, color=CRIMSON, width=3.8):
    """Draw two crisp ink dots representing a lone pair of electrons."""
    if vertical:
        p1, p2 = (cx, cy - spacing * 0.5), (cx, cy + spacing * 0.5)
    else:
        p1, p2 = (cx - spacing * 0.5, cy), (cx + spacing * 0.5, cy)
    return [
        {"pts": [p1, (p1[0] + 1.5, p1[1] + 0.5)], "color": color, "width": width},
        {"pts": [p2, (p2[0] + 1.5, p2[1] + 0.5)], "color": color, "width": width},
    ]


def hand_box_strokes(x0, y0, x1, y1, color=INK, width=2.3, seed=1):
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    out = []
    for k, (p0, p1) in enumerate(zip(corners[:-1], corners[1:])):
        pts = [(p0[0] + (p1[0] - p0[0]) * i / 12, p0[1] + (p1[1] - p0[1]) * i / 12) for i in range(13)]
        out.append({"pts": add_hand_wobble(pts, 0.65, seed + k * 7), "color": color, "width": width})
    return out


def hand_underline_strokes(x0, x1, y, double=False, color=CRIMSON, width=2.8, seed=1):
    res = []
    for k in range(2 if double else 1):
        yk = y + k * 6.0
        pts = [(x0 + (x1 - x0) * (i / 16), yk + math.sin((i / 16) * math.pi) * (-1.6 if k == 0 else 1.1)) for i in range(17)]
        res.append({"pts": add_hand_wobble(pts, 0.7, seed + k * 13), "color": color, "width": width})
    return res


def hand_line_stroke(p0, p1, color=INK, width=2.2, seed=1):
    pts = [(p0[0] + (p1[0] - p0[0]) * i / 10, p0[1] + (p1[1] - p0[1]) * i / 10) for i in range(11)]
    return [{"pts": add_hand_wobble(pts, 0.45, seed), "color": color, "width": width}]


def hand_polygon_ring_strokes(cx, cy, radius, sides=5, start_angle_deg=-90, double_edges=None, color=INK, width=2.6, seed=1):
    """Draw a hand-sketched organic ring (e.g., cyclopentenone or benzene) with optional inner double bonds."""
    double_edges = double_edges or []
    verts = []
    for i in range(sides):
        a = math.radians(start_angle_deg + i * (360.0 / sides))
        verts.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    strokes = []
    for i in range(sides):
        p0, p1 = verts[i], verts[(i + 1) % sides]
        pts = [(p0[0] + (p1[0] - p0[0]) * k / 10, p0[1] + (p1[1] - p0[1]) * k / 10) for k in range(11)]
        strokes.append({"pts": add_hand_wobble(pts, 0.45, seed + i * 5), "color": color, "width": width})
        if i in double_edges:
            # Inner parallel double bond shifted toward center
            q0 = (p0[0] + (cx - p0[0]) * 0.18 + (p1[0] - p0[0]) * 0.12,
                  p0[1] + (cy - p0[1]) * 0.18 + (p1[1] - p0[1]) * 0.12)
            q1 = (p1[0] + (cx - p1[0]) * 0.18 - (p1[0] - p0[0]) * 0.12,
                  p1[1] + (cy - p1[1]) * 0.18 - (p1[1] - p0[1]) * 0.12)
            dpts = [(q0[0] + (q1[0] - q0[0]) * k / 8, q0[1] + (q1[1] - q0[1]) * k / 8) for k in range(9)]
            strokes.append({"pts": add_hand_wobble(dpts, 0.35, seed + i * 11 + 3), "color": color, "width": width * 0.9})
    return strokes, verts


# ==============================================================================
# PAPER BACKGROUND, HIGHLIGHTER, BRUSH & NIB RENDERING
# ==============================================================================

def create_notebook_paper_surface(W=1920, H=1080, ruled=True):
    """Warm rag-paper grain (#F4F1E8) with editorial vignette and subtle notebook ruling."""
    rng = np.random.default_rng(42)
    base = np.zeros((H, W, 4), dtype=np.uint8)
    # Warm rag paper BGR = (232, 241, 244)
    grain = rng.normal(0.0, 2.2, (H, W, 1))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.5)
    ny = (yy - H * 0.5) / (H * 0.5)
    vig = 1.0 - 0.055 * np.clip(nx * nx + ny * ny, 0.0, 2.0)

    b = np.clip((232.0 + grain[:, :, 0]) * vig, 0, 255).astype(np.uint8)
    g = np.clip((241.0 + grain[:, :, 0]) * vig, 0, 255).astype(np.uint8)
    r = np.clip((244.0 + grain[:, :, 0]) * vig, 0, 255).astype(np.uint8)
    base[:, :, 0] = b
    base[:, :, 1] = g
    base[:, :, 2] = r
    base[:, :, 3] = 255

    surf = cairo.ImageSurface.create_for_data(base, cairo.FORMAT_ARGB32, W, H, W * 4)
    if ruled:
        ctx = cairo.Context(surf)
        # Subtle notebook horizontal rules
        ctx.set_source_rgba(0.35, 0.45, 0.62, 0.075)
        ctx.set_line_width(1.0)
        for y in range(138, H - 30, 52):
            ctx.move_to(0, y)
            ctx.line_to(W, y)
            ctx.stroke()
        # Subtle notebook left margin line
        ctx.set_source_rgba(0.80, 0.26, 0.26, 0.14)
        ctx.set_line_width(1.6)
        ctx.move_to(92, 0)
        ctx.line_to(92, H)
        ctx.stroke()
        ctx.set_source_rgba(0.80, 0.26, 0.26, 0.09)
        ctx.move_to(98, 0)
        ctx.line_to(98, H)
        ctx.stroke()
    return surf, base


def draw_organic_highlighter_progressive(ctx, x0, y_mid, width, height, progress, color=HL_YELLOW, seed=1):
    p = max(0.0, min(1.0, progress))
    if p <= 0.001:
        return None
    cur_w = width * p
    steps = max(4, int(cur_w / 14))
    top_pts, bot_pts = [], []
    for i in range(steps + 1):
        frac = i / steps
        px = x0 + cur_w * frac
        wob_t = _hash_noise(i * 1.7, seed) * 2.0 + math.sin(frac * math.pi * 2.5 + seed) * 1.1
        wob_b = _hash_noise(i * 2.3, seed + 9) * 2.0 - math.sin(frac * math.pi * 2.1 + seed) * 1.1
        top_pts.append((px, y_mid - height * 0.5 + wob_t))
        bot_pts.append((px, y_mid + height * 0.5 + wob_b))

    ctx.save()
    ctx.set_operator(cairo.OPERATOR_MULTIPLY)
    r, g, b = color
    ctx.set_source_rgba(r, g, b, 0.68)
    ctx.move_to(*top_pts[0])
    for pt in top_pts[1:]:
        ctx.line_to(*pt)
    ctx.line_to(top_pts[-1][0] - height * 0.22, bot_pts[-1][1])
    for pt in reversed(bot_pts[:-1]):
        ctx.line_to(*pt)
    ctx.close_path()
    ctx.fill()
    ctx.restore()

    if p < 0.999:
        return (x0 + cur_w, y_mid, color)
    return None


def draw_chisel_highlighter_nib(ctx, x, y, color=HL_YELLOW):
    ctx.save()
    ctx.translate(x, y)
    ctx.save()
    ctx.translate(14, 18)
    ctx.rotate(-0.62)
    ctx.set_source_rgba(0.10, 0.08, 0.06, 0.14)
    ctx.rectangle(0, -14, 175, 28)
    ctx.fill()
    ctx.restore()

    ctx.rotate(-0.68)
    r, g, b = color
    ctx.set_source_rgb(r * 0.92, g * 0.92, b * 0.92)
    ctx.move_to(-4, -10); ctx.line_to(22, -12); ctx.line_to(22, 12); ctx.line_to(-8, 10); ctx.close_path()
    ctx.fill()
    ctx.set_source_rgba(0.2, 0.2, 0.2, 0.4); ctx.set_line_width(1.2); ctx.stroke()
    ctx.set_source_rgb(0.22, 0.22, 0.24); ctx.rectangle(22, -14, 24, 28); ctx.fill()

    grad = cairo.LinearGradient(46, -17, 46, 17)
    grad.add_color_stop_rgb(0.0, min(1.0, r + 0.18), min(1.0, g + 0.18), min(1.0, b + 0.18))
    grad.add_color_stop_rgb(0.5, r, g, b)
    grad.add_color_stop_rgb(1.0, r * 0.65, g * 0.65, b * 0.65)
    ctx.set_source(grad); ctx.rectangle(46, -17, 145, 34); ctx.fill()
    ctx.set_source_rgba(1, 1, 1, 0.35); ctx.rectangle(50, -12, 135, 5); ctx.fill()
    ctx.restore()


class TracedWatercolorArt:
    """Separates an ink-and-watercolor image into pen-traced ink contours + watercolor wash."""

    def __init__(self, img_path, doc_cx, doc_cy, size=470):
        self.size = size
        self.x0 = int(doc_cx - size / 2)
        self.y0 = int(doc_cy - size / 2)
        raw = cv2.imread(img_path, cv2.IMREAD_COLOR)
        sh, sw = raw.shape[:2]
        bg_bgr = np.median(raw[10:45, 10:45].reshape(-1, 3), axis=0).astype(np.float32)
        raw[int(sh * 0.86):, int(sw * 0.86):] = bg_bgr.astype(np.uint8)
        resized = cv2.resize(raw, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        norm = np.clip(resized / np.maximum(bg_bgr, 1.0) * 255.0, 0, 255).astype(np.uint8)
        norm[np.max(255 - norm, axis=2) < 14] = 255

        gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
        sat = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)[:, :, 1]
        ink_u8 = ((((gray < 145) & (sat < 130)) | (gray < 95)).astype(np.uint8)) * 255
        self.ink_bgr = np.full_like(norm, 255)
        ink_soft = cv2.dilate(ink_u8, np.ones((2, 2), np.uint8), iterations=1)
        self.ink_bgr[ink_soft > 0] = norm[ink_soft > 0]
        self.wash_bgr = norm.copy()

        contours, _ = cv2.findContours(ink_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        raw_paths = []
        for c in contours:
            if len(c) < 5:
                continue
            pts = [(float(p[0][0]), float(p[0][1])) for p in cv2.approxPolyDP(c, 1.6, False)]
            if len(pts) >= 2 and stroke_length(pts) >= 5.0:
                raw_paths.append((stroke_length(pts), pts))
        raw_paths.sort(key=lambda item: -item[0])

        def chain_nearest(pool):
            res = []
            if not pool:
                return res
            pool.sort(key=lambda p: p[0][1] * 0.8 + p[0][0] * 0.4)
            cur = pool.pop(0)
            res.append(cur)
            while pool:
                ex, ey = cur[-1]
                bi, bd, brev = 0, 1e18, False
                for idx, cand in enumerate(pool):
                    d0 = (cand[0][0] - ex) ** 2 + (cand[0][1] - ey) ** 2
                    d1 = (cand[-1][0] - ex) ** 2 + (cand[-1][1] - ey) ** 2
                    if d0 < bd:
                        bi, bd, brev = idx, d0, False
                    if d1 < bd:
                        bi, bd, brev = idx, d1, True
                nxt = pool.pop(bi)
                if brev:
                    nxt = list(reversed(nxt))
                res.append(nxt)
                cur = nxt
            return res

        self.paths = chain_nearest([p for _, p in raw_paths[:18]]) + chain_nearest([p for _, p in raw_paths[18:]])
        self.total_len = sum(max(1.0, stroke_length(p)) for p in self.paths) + 1e-6

        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        self.wash_order = np.clip((xx * 0.65 + yy * 0.85) / (size * 1.50) + 0.045 * np.sin(yy * 0.06), 0.0, 1.0)
        self.reveal_mask = np.zeros((size, size), dtype=np.uint8)
        self.drawn_len = 0.0
        self.cur_path_idx = 0
        self.cur_pt_idx = 0
        self.cur_seg_rem = 0.0
        self.last_tip = None
        self.finished_ink = False
        self._bgra = np.full((size, size, 4), 255, dtype=np.uint8)
        self._surf = cairo.ImageSurface.create_for_data(self._bgra, cairo.FORMAT_ARGB32, size, size, size * 4)
        self._last_key = None

    def _advance_ink_to(self, target_len):
        budget = target_len - self.drawn_len
        while budget > 0 and self.cur_path_idx < len(self.paths):
            pts = self.paths[self.cur_path_idx]
            if self.cur_pt_idx >= len(pts) - 1:
                self.cur_path_idx += 1
                self.cur_pt_idx = 0
                self.cur_seg_rem = 0.0
                continue
            p0, p1 = pts[self.cur_pt_idx], pts[self.cur_pt_idx + 1]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            seg = math.hypot(dx, dy)
            if seg < 1e-4:
                self.cur_pt_idx += 1
                self.cur_seg_rem = 0.0
                continue
            rem = seg - self.cur_seg_rem
            sx, sy = p0[0] + dx * (self.cur_seg_rem / seg), p0[1] + dy * (self.cur_seg_rem / seg)
            if budget >= rem:
                ex, ey = p1[0], p1[1]
                cv2.line(self.reveal_mask, (int(sx), int(sy)), (int(ex), int(ey)), 255, 10)
                self.drawn_len += rem
                budget -= rem
                self.cur_pt_idx += 1
                self.cur_seg_rem = 0.0
            else:
                frac = (self.cur_seg_rem + budget) / seg
                ex, ey = p0[0] + dx * frac, p0[1] + dy * frac
                cv2.line(self.reveal_mask, (int(sx), int(sy)), (int(ex), int(ey)), 255, 10)
                self.drawn_len += budget
                self.cur_seg_rem += budget
                budget = 0.0
            self.last_tip = (self.x0 + ex, self.y0 + ey)
        return self.last_tip

    def draw(self, ctx, progress, offset_y=0.0, view_top=0, view_bot=1080):
        if progress <= 0.0:
            return None
        sy0 = self.y0 - offset_y
        if sy0 + self.size < view_top - 40 or sy0 > view_bot + 40:
            if progress >= 0.82 and not self.finished_ink:
                self.reveal_mask[:, :] = 255
                self.finished_ink = True
            return None
        active_tip = None
        if progress < 0.82:
            tip = self._advance_ink_to((progress / 0.82) * self.total_len)
            if tip is not None:
                active_tip = (tip[0], tip[1] - offset_y, INK)
            wash_p = 0.0
        else:
            if not self.finished_ink:
                self._advance_ink_to(self.total_len)
                self.reveal_mask[:, :] = 255
                self.finished_ink = True
            wash_p = min(1.0, (progress - 0.82) / 0.18)

        rkey = round(progress, 3)
        if rkey != self._last_key:
            self._last_key = rkey
            if wash_p <= 0.0:
                comp = np.where((self.reveal_mask > 0)[:, :, None], self.ink_bgr, 255)
            elif wash_p >= 1.0:
                comp = self.wash_bgr
            else:
                sw = np.clip((wash_p * 1.18 - self.wash_order) / 0.18, 0.0, 1.0)[:, :, None]
                comp = (self.ink_bgr.astype(np.float32) * (1.0 - sw) + self.wash_bgr.astype(np.float32) * sw).astype(np.uint8)
            self._bgra[:, :, 0:3] = comp
            self._bgra[:, :, 3] = 255
            self._surf.mark_dirty()

        ctx.save()
        ctx.set_operator(cairo.OPERATOR_MULTIPLY)
        ctx.set_source_surface(self._surf, self.x0, sy0)
        ctx.paint()
        ctx.restore()
        return active_tip

def draw_brush_strokes_progressive(ctx, strokes, progress, offset_y=0.0):
    if progress <= 0.0 or not strokes:
        return None
    lengths = [max(1.0, stroke_length(s["pts"])) for s in strokes]
    target_len = min(1.0, progress) * sum(lengths)
    acc, active_tip = 0.0, None
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    for s, slen in zip(strokes, lengths):
        if acc >= target_len:
            break
        pts = s["pts"]
        if len(pts) < 2:
            acc += slen
            continue
        r, g, b = s["color"]
        draw_limit = slen if (acc + slen <= target_len) else (target_len - acc)
        is_partial = (acc + slen > target_len)
        cur = 0.0
        tip_x, tip_y = pts[0][0], pts[0][1] - offset_y
        for i in range(len(pts) - 1):
            x0, y0 = pts[i][0], pts[i][1] - offset_y
            x1, y1 = pts[i + 1][0], pts[i + 1][1] - offset_y
            seg = math.hypot(x1 - x0, y1 - y0)
            if seg < 1e-5:
                continue
            done = (cur + seg > draw_limit)
            if done:
                frac = max(0.0, (draw_limit - cur) / seg)
                x1, y1 = x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac
            tip_x, tip_y = x1, y1
            t_along = (cur + seg * 0.5) / max(1.0, slen)
            w = s["width"] * (0.68 + 0.42 * (math.sin(min(1.0, max(0.05, t_along)) * math.pi) ** 0.35)) * (1.0 + 0.32 * max(0.0, (y1 - y0) / (seg + 1e-5)))
            ctx.set_source_rgba(r, g, b, 0.95)
            ctx.set_line_width(w)
            ctx.move_to(x0, y0)
            ctx.line_to(x1, y1)
            ctx.stroke()
            cur += seg
            if done:
                break
        if is_partial:
            active_tip = (tip_x, tip_y, s["color"])
            break
        acc += slen
    return active_tip


def draw_fountain_pen_nib(ctx, x, y, color=INK):
    ctx.save()
    ctx.translate(x, y)
    ctx.save()
    ctx.translate(12, 18)
    ctx.rotate(-0.66)
    ctx.set_source_rgba(0.10, 0.08, 0.06, 0.16)
    ctx.move_to(0, 0); ctx.line_to(48, -11); ctx.line_to(185, -13); ctx.line_to(185, 13); ctx.line_to(48, 11); ctx.close_path(); ctx.fill()
    ctx.restore()
    ctx.rotate(-0.72)
    grad_nib = cairo.LinearGradient(0, -10, 0, 10)
    grad_nib.add_color_stop_rgb(0.0, 0.90, 0.90, 0.88); grad_nib.add_color_stop_rgb(0.45, 0.68, 0.68, 0.65); grad_nib.add_color_stop_rgb(1.0, 0.35, 0.35, 0.34)
    ctx.set_source(grad_nib)
    ctx.move_to(0, 0); ctx.curve_to(14, -4, 24, -10, 42, -8.5); ctx.line_to(46, 0); ctx.line_to(42, 8.5); ctx.curve_to(24, 10, 14, 4, 0, 0); ctx.close_path(); ctx.fill()
    ctx.set_source_rgb(0.15, 0.15, 0.15); ctx.set_line_width(1.2); ctx.stroke()
    ctx.set_source_rgb(0.12, 0.12, 0.13); ctx.set_line_width(1.3); ctx.move_to(1.5, 0); ctx.line_to(24, 0); ctx.stroke()
    ctx.arc(25, 0, 2.3, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(*color, 0.95); ctx.arc(1.2, 0, 2.2, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgb(0.16, 0.16, 0.18); ctx.rectangle(42, -10.5, 34, 21); ctx.fill()
    ctx.set_source_rgb(0.84, 0.68, 0.24); ctx.rectangle(76, -11.2, 6, 22.4); ctx.fill()
    r, g, b = color
    grad_bar = cairo.LinearGradient(82, -12, 82, 12)
    grad_bar.add_color_stop_rgb(0.0, min(1.0, r + 0.25), min(1.0, g + 0.25), min(1.0, b + 0.25))
    grad_bar.add_color_stop_rgb(0.45, r, g, b); grad_bar.add_color_stop_rgb(1.0, r * 0.45, g * 0.45, b * 0.45)
    ctx.set_source(grad_bar); ctx.rectangle(82, -11.5, 130, 23); ctx.fill()
    ctx.set_source_rgba(1, 1, 1, 0.32); ctx.rectangle(84, -7.5, 124, 3.6); ctx.fill()
    ctx.restore()


# ==============================================================================
# FAST INCREMENTAL BAKED-CANVAS SCENE RENDERER (1080p LONG-FORM)
# ==============================================================================

class IncrementalWhiteboardScene:
    """
    Renders strictly sequential items onto a persistent baked surface so completed
    strokes are never re-rasterized on subsequent frames. Makes 9+ minute 1080p 30fps
    whiteboard rendering ~30x faster while guaranteeing zero ghost ink.
    """
    def __init__(self, paper_buf, scheduled_items, W=1920, H=1080):
        self.W = W
        self.H = H
        self.items = scheduled_items
        self.baked_buf = paper_buf.copy()
        self.baked_surf = cairo.ImageSurface.create_for_data(self.baked_buf, cairo.FORMAT_ARGB32, W, H, W * 4)
        self.baked_ctx = cairo.Context(self.baked_surf)
        self.frame_buf = np.empty_like(paper_buf)
        self.frame_surf = cairo.ImageSurface.create_for_data(self.frame_buf, cairo.FORMAT_ARGB32, W, H, W * 4)
        self.frame_ctx = cairo.Context(self.frame_surf)
        self.baked_up_to = 0

    def _draw_item(self, ctx, kind, payload, p):
        if kind == "strokes":
            return ("pen", draw_brush_strokes_progressive(ctx, payload, p))
        elif kind == "hl":
            x0, y_mid, w, h, col, seed = payload
            return ("hl", draw_organic_highlighter_progressive(ctx, x0, y_mid, w, h, p, color=col, seed=seed))
        return (None, None)

    def render_frame(self, norm_t):
        """Render frame at normalized scene time norm_t in [0, 1]. Returns (frame_buf, is_drawing)."""
        # Bake any newly completed items permanently into baked_surf
        while self.baked_up_to < len(self.items) and norm_t >= self.items[self.baked_up_to][3]:
            kind, payload, t0, t1 = self.items[self.baked_up_to]
            self._draw_item(self.baked_ctx, kind, payload, 1.0)
            self.baked_up_to += 1

        # Fast memcpy of baked surface into working frame buffer
        np.copyto(self.frame_buf, self.baked_buf)
        self.frame_surf.mark_dirty()

        is_drawing = False
        # Draw at most ONE active item
        if self.baked_up_to < len(self.items):
            kind, payload, t0, t1 = self.items[self.baked_up_to]
            if norm_t > t0:
                p = min(1.0, (norm_t - t0) / max(1e-5, t1 - t0))
                tool, tip = self._draw_item(self.frame_ctx, kind, payload, p)
                if tip is not None:
                    is_drawing = True
                    if tool == "pen":
                        draw_fountain_pen_nib(self.frame_ctx, tip[0], tip[1], color=tip[2])
                    elif tool == "hl":
                        draw_chisel_highlighter_nib(self.frame_ctx, tip[0], tip[1], color=tip[2])

        self.frame_surf.flush()
        return self.frame_buf, is_drawing
