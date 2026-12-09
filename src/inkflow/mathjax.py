"""Handwritten MathJax & organic chemistry parser and single-stroke layout engine."""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from .palette import INK, COLOR_MAP
from .geometry import add_hand_wobble
from .glyphs import GLYPHS, LATEX_SYMBOLS, _emit_char_strokes

Color = Tuple[float, float, float]
StrokeDict = Dict[str, Any]
ASTNode = Tuple[Any, ...]


class Anchor(NamedTuple):
    """Named bounding box captured by ``\\anchor{id}{...}``.

    Backwards-compatible with 6-tuple indexing ``(cx, cy, x0, y0, x1, y1)``.
    """

    cx: float
    cy: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def left(self) -> float:
        return self.x0

    @property
    def right(self) -> float:
        return self.x1

    @property
    def top(self) -> float:
        return self.y0

    @property
    def bottom(self) -> float:
        return self.y1

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


class BBox(NamedTuple):
    """Measured horizontal advance and vertical extents relative to baseline ``y``."""

    width: float
    top: float
    bottom: float

    @property
    def height(self) -> float:
        return self.bottom - self.top

    def y_mid(self, y: float) -> float:
        """Return vertical midpoint in canvas coordinates for an expression placed at ``y``."""
        return y + 0.5 * (self.top + self.bottom)


# Shared layout metrics so measure_mathjax_width/bbox() match build_mathjax_strokes() exactly.
_LAYOUT = {
    "boxed_pad_x": 0.28,
    "boxed_pad_y": 0.22,
    "script_scale": 0.62,
    "script_pad_x": 0.05,
    "frac_scale": 0.78,
    "frac_inner_pad": 0.36,
    "frac_after_pad": 0.08,
    "sqrt_hook_w": 0.58,
    "sqrt_pad_r": 0.14,
    "sqrt_pad_top": 0.18,
    "xarrow_label_scale": 0.64,
    "xarrow_min_w": 2.2,
    "xarrow_label_pad": 0.85,
    "xarrow_lead_pad": 0.22,
    "xarrow_trail_pad": 0.28,
    "line_height": 1.65,
}


def _read_braced(s: str, idx: int) -> Tuple[str, int]:
    """Read a {...} group starting at s[idx] == '{', returning (inner_str, next_idx)."""
    assert idx < len(s) and s[idx] == '{'
    depth = 0
    start = idx + 1
    i = idx
    while i < len(s):
        if s[i] == '\\' and i + 1 < len(s) and s[i + 1] in ('{', '}'):
            i += 2
            continue
        if s[i] == '{':
            depth += 1
        elif s[i] == '}':
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], len(s)


def _read_optional_bracket(s: str, idx: int) -> Tuple[Optional[str], int]:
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


def _read_arg(s: str, idx: int) -> Tuple[str, int]:
    """Read either a braced {...} group or a single token (char or \\cmd)."""
    while idx < len(s) and s[idx] == ' ':
        idx += 1
    if idx >= len(s):
        return "", idx
    if s[idx] == '{':
        return _read_braced(s, idx)
    if s[idx] == '\\':
        if idx + 1 < len(s) and not s[idx + 1].isalpha():
            return s[idx:idx + 2], idx + 2
        j = idx + 1
        while j < len(s) and s[j].isalpha():
            j += 1
        return s[idx:j], j
    return s[idx], idx + 1


def _parse_mathjax(expr: str) -> List[ASTNode]:
    """Parse a MathJax/LaTeX-like string into a list of AST nodes."""
    nodes: List[ASTNode] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == '\\':
            if i + 1 < n and expr[i + 1] == '\\':
                nodes.append(('newline',))
                i += 2
                continue
            if i + 1 < n and expr[i + 1] in ('%', '_', '{', '}'):
                nodes.append(('char', expr[i + 1]))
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
            elif cmd == 'sqrt':
                body, i = _read_arg(expr, i)
                nodes.append(('sqrt', _parse_mathjax(body)))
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
                for c in cmd:
                    nodes.append(('char', c))
        elif ch in ('_', '^'):
            is_sub = ch == '_'
            arg, i = _read_arg(expr, i + 1)
            sub_nodes = _parse_mathjax(arg)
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


def _measure_bbox(nodes: List[ASTNode], size: float) -> BBox:
    """Measure exact horizontal width and vertical (top, bottom) extents relative to baseline 0."""
    cur_w = 0.0
    max_w = 0.0
    line_y = 0.0
    top = 0.0
    bottom = size
    for node in nodes:
        kind = node[0]
        if kind == 'newline':
            max_w = max(max_w, cur_w)
            cur_w = 0.0
            line_y += size * _LAYOUT["line_height"]
            bottom = max(bottom, line_y + size)
        elif kind == 'char':
            adv, _ = GLYPHS.get(node[1], GLYPHS.get(node[1].upper(), GLYPHS[' ']))
            cur_w += adv * size * 1.02
            top = min(top, line_y)
            bottom = max(bottom, line_y + size)
        elif kind == 'space':
            cur_w += node[1] * size
        elif kind in ('group', 'color', 'anchor'):
            sub = node[1] if kind == 'group' else node[2]
            bb = _measure_bbox(sub, size)
            cur_w += bb.width
            top = min(top, line_y + bb.top)
            bottom = max(bottom, line_y + bb.bottom)
        elif kind == 'boxed':
            bb = _measure_bbox(node[1], size)
            pad_x = size * _LAYOUT["boxed_pad_x"]
            pad_y = size * _LAYOUT["boxed_pad_y"]
            cur_w += bb.width + 2.0 * pad_x
            top = min(top, line_y + bb.top - pad_y)
            bottom = max(bottom, line_y + bb.bottom + pad_y)
        elif kind == 'sqrt':
            bb = _measure_bbox(node[1], size)
            cur_w += size * _LAYOUT["sqrt_hook_w"] + bb.width + size * _LAYOUT["sqrt_pad_r"]
            top = min(top, line_y + bb.top - size * _LAYOUT["sqrt_pad_top"])
            bottom = max(bottom, line_y + bb.bottom)
        elif kind == 'scripts':
            sc_sz = size * _LAYOUT["script_scale"]
            bb1 = _measure_bbox(node[1], sc_sz) if node[1] else None
            bb2 = _measure_bbox(node[2], sc_sz) if node[2] else None
            sw1 = bb1.width if bb1 else 0.0
            sw2 = bb2.width if bb2 else 0.0
            cur_w += max(sw1, sw2) + size * _LAYOUT["script_pad_x"]
            if bb1:
                bottom = max(bottom, line_y + size * 0.44 + bb1.bottom)
            if bb2:
                top = min(top, line_y - size * 0.24 + bb2.top)
        elif kind == 'frac':
            f_sz = size * _LAYOUT["frac_scale"]
            bb1 = _measure_bbox(node[1], f_sz)
            bb2 = _measure_bbox(node[2], f_sz)
            cur_w += max(bb1.width, bb2.width) + size * (_LAYOUT["frac_inner_pad"] + _LAYOUT["frac_after_pad"])
            top = min(top, line_y - size * 0.42 + bb1.top)
            bottom = max(bottom, line_y + size * 0.66 + bb2.bottom)
        elif kind == 'xarrow':
            l_sz = size * _LAYOUT["xarrow_label_scale"]
            bba = _measure_bbox(node[2], l_sz) if node[2] else None
            bbb = _measure_bbox(node[3], l_sz) if node[3] else None
            wa = bba.width if bba else 0.0
            wb = bbb.width if bbb else 0.0
            arrow_w = max(size * _LAYOUT["xarrow_min_w"], max(wa, wb) + size * _LAYOUT["xarrow_label_pad"])
            cur_w += size * _LAYOUT["xarrow_lead_pad"] + arrow_w + size * _LAYOUT["xarrow_trail_pad"]
            if bba:
                top = min(top, line_y + size * 0.54 - size * 0.92 + bba.top)
            if bbb:
                bottom = max(bottom, line_y + size * 0.54 + size * 0.28 + bbb.bottom)
        elif kind == 'vbond':
            btype, body_n = node[1], node[2]
            bb = _measure_bbox(body_n, size * 0.92)
            blen = size * 0.78
            if btype in ('upbond', 'updouble'):
                y_top = -size * 0.06 - blen
                top = min(top, line_y + y_top - size * 1.02 + bb.top)
            else:
                y_bot = size * 1.06 + blen
                bottom = max(bottom, line_y + y_bot + size * 0.10 + bb.bottom)
    return BBox(max(max_w, cur_w), top, bottom)


def _measure_nodes(nodes: List[ASTNode], size: float) -> float:
    """Measure exact horizontal width of a parsed MathJax AST at the given size."""
    return _measure_bbox(nodes, size).width


def build_mathjax_strokes(
    expr: str,
    x: float,
    y: float,
    size: float = 32,
    color: Color = INK,
    width: float = 2.4,
    slant: float = -0.08,
    seed: int = 10,
    anchors: Optional[Dict[str, Anchor]] = None,
) -> Tuple[List[StrokeDict], float, Dict[str, Anchor]]:
    """Parse a MathJax-like string and build colored calligraphic strokes in left-to-right writing order.

    Returns ``(strokes_list, total_width, anchors_dict)``.
    Each stroke is ``{"pts": [...], "color": (r, g, b), "width": float}``.
    Each anchor is an ``Anchor(cx, cy, x0, y0, x1, y1)`` NamedTuple.
    """
    if anchors is None:
        anchors = {}
    ast = _parse_mathjax(expr)
    strokes: List[StrokeDict] = []
    state: Dict[str, Any] = {
        "ci": 0,
        "last_atom_cx": x + size * 0.35,
        "max_x": x,
        "vbond_right_up": -1e9,
        "vbond_right_down": -1e9,
    }

    def emit(nodes: List[ASTNode], cx: float, cy: float, cur_size: float, cur_color: Color, cur_width: float) -> float:
        line_start_x = cx
        for node in nodes:
            kind = node[0]
            if kind == 'newline':
                state["max_x"] = max(state["max_x"], cx)
                cx = line_start_x
                cy += cur_size * _LAYOUT["line_height"]
                state["vbond_right_up"] = -1e9
                state["vbond_right_down"] = -1e9
            elif kind == 'char':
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
                bb = _measure_bbox(node[2], cur_size)
                cx = emit(node[2], cx, cy, cur_size, cur_color, cur_width)
                y0_a = cy + bb.top
                y1_a = cy + bb.bottom
                anchors[aname] = Anchor(0.5 * (x0 + cx), 0.5 * (y0_a + y1_a), x0, y0_a, cx, y1_a)
            elif kind == 'boxed':
                pad_x = cur_size * _LAYOUT["boxed_pad_x"]
                pad_y = cur_size * _LAYOUT["boxed_pad_y"]
                bb = _measure_bbox(node[1], cur_size)
                bx0 = cx
                cx += pad_x
                cx = emit(node[1], cx, cy, cur_size, cur_color, cur_width)
                bx1 = cx + pad_x
                cx = bx1
                by0 = cy + bb.top - pad_y
                by1 = cy + bb.bottom + pad_y
                box_pts = [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1), (bx0, by0)]
                for p0, p1 in zip(box_pts[:-1], box_pts[1:]):
                    pts = [
                        (p0[0] + (p1[0] - p0[0]) * k / 10, p0[1] + (p1[1] - p0[1]) * k / 10)
                        for k in range(11)
                    ]
                    strokes.append(
                        {"pts": add_hand_wobble(pts, 0.55, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.92}
                    )
                    state["ci"] += 1
            elif kind == 'sqrt':
                bb = _measure_bbox(node[1], cur_size)
                hook_w = cur_size * _LAYOUT["sqrt_hook_w"]
                pad_r = cur_size * _LAYOUT["sqrt_pad_r"]
                top_y = cy + bb.top - cur_size * _LAYOUT["sqrt_pad_top"]
                bot_y = cy + bb.bottom
                mid_y = cy + bb.top + bb.height * 0.52
                rad_pts = [
                    (cx + hook_w * 0.06, mid_y + cur_size * 0.08),
                    (cx + hook_w * 0.24, mid_y),
                    (cx + hook_w * 0.52, bot_y),
                    (cx + hook_w * 0.96, top_y),
                ]
                bar_end_x = cx + hook_w + bb.width + pad_r
                bar_pts = [
                    (cx + hook_w * 0.96 + (bar_end_x - (cx + hook_w * 0.96)) * k / 10, top_y)
                    for k in range(1, 11)
                ]
                strokes.append(
                    {"pts": add_hand_wobble(rad_pts + bar_pts, 0.38, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.95}
                )
                state["ci"] += 1
                emit(node[1], cx + hook_w, cy, cur_size, cur_color, cur_width)
                cx = bar_end_x
            elif kind == 'scripts':
                sub_n, sup_n = node[1], node[2]
                sc_sz = cur_size * _LAYOUT["script_scale"]
                sc_w = max(1.45, cur_width * 0.78)
                x_start = cx
                end_x = cx
                if sub_n:
                    ex1 = emit(sub_n, x_start, cy + cur_size * 0.44, sc_sz, cur_color, sc_w)
                    end_x = max(end_x, ex1)
                if sup_n:
                    ex2 = emit(sup_n, x_start, cy - cur_size * 0.24, sc_sz, cur_color, sc_w)
                    end_x = max(end_x, ex2)
                cx = end_x + cur_size * _LAYOUT["script_pad_x"]
            elif kind == 'frac':
                num_n, den_n = node[1], node[2]
                f_sz = cur_size * _LAYOUT["frac_scale"]
                f_w = max(1.6, cur_width * 0.85)
                w1 = _measure_nodes(num_n, f_sz)
                w2 = _measure_nodes(den_n, f_sz)
                fw = max(w1, w2) + cur_size * _LAYOUT["frac_inner_pad"]
                emit(num_n, cx + (fw - w1) * 0.5, cy - cur_size * 0.42, f_sz, cur_color, f_w)
                bar_y = cy + cur_size * 0.52
                bar_pts = [(cx + 4 + (fw - 8) * k / 10, bar_y) for k in range(11)]
                strokes.append(
                    {"pts": add_hand_wobble(bar_pts, 0.4, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.9}
                )
                state["ci"] += 1
                emit(den_n, cx + (fw - w2) * 0.5, cy + cur_size * 0.66, f_sz, cur_color, f_w)
                cx += fw + cur_size * _LAYOUT["frac_after_pad"]
            elif kind == 'xarrow':
                atype, above_n, below_n = node[1], node[2], node[3]
                l_sz = cur_size * _LAYOUT["xarrow_label_scale"]
                l_w = max(1.5, cur_width * 0.76)
                wa = _measure_nodes(above_n, l_sz) if above_n else 0.0
                wb = _measure_nodes(below_n, l_sz) if below_n else 0.0
                arrow_w = max(
                    cur_size * _LAYOUT["xarrow_min_w"],
                    max(wa, wb) + cur_size * _LAYOUT["xarrow_label_pad"],
                )
                cx += cur_size * _LAYOUT["xarrow_lead_pad"]
                ax0, ax1 = cx, cx + arrow_w
                ay = cy + cur_size * 0.54
                if atype == 'xrightarrow':
                    shaft = [(ax0 + (ax1 - ax0) * k / 12, ay) for k in range(13)]
                    strokes.append(
                        {"pts": add_hand_wobble(shaft, 0.45, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.95}
                    )
                    ah = cur_size * 0.24
                    strokes.append(
                        {"pts": [(ax1 - ah, ay - ah * 0.75), (ax1, ay), (ax1 - ah, ay + ah * 0.75)], "color": cur_color, "width": cur_width * 0.95}
                    )
                else:
                    sep = cur_size * 0.13
                    ah = cur_size * 0.24
                    s1 = [(ax0 + (ax1 - ax0) * k / 12, ay - sep) for k in range(13)] + [(ax1 - ah, ay - sep - ah * 0.72)]
                    s2 = [(ax1 - (ax1 - ax0) * k / 12, ay + sep) for k in range(13)] + [(ax0 + ah, ay + sep + ah * 0.72)]
                    strokes.append(
                        {"pts": add_hand_wobble(s1, 0.38, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.9}
                    )
                    strokes.append(
                        {"pts": add_hand_wobble(s2, 0.38, seed + state["ci"] + 5), "color": cur_color, "width": cur_width * 0.9}
                    )
                state["ci"] += 2
                if above_n:
                    emit(above_n, ax0 + (arrow_w - wa) * 0.5, ay - cur_size * 0.92, l_sz, cur_color, l_w)
                if below_n:
                    emit(below_n, ax0 + (arrow_w - wb) * 0.5, ay + cur_size * 0.28, l_sz, cur_color, l_w)
                cx = ax1 + cur_size * _LAYOUT["xarrow_trail_pad"]
            elif kind == 'vbond':
                btype, body_n = node[1], node[2]
                acx = state["last_atom_cx"]
                bw = _measure_nodes(body_n, cur_size * 0.92)
                blen = cur_size * 0.78
                is_up = btype in ('upbond', 'updouble')
                prev_right = state["vbond_right_up"] if is_up else state["vbond_right_down"]
                label_x = max(acx - bw * 0.48, prev_right + cur_size * 0.18)
                if is_up:
                    y_bot = cy - cur_size * 0.06
                    y_top = y_bot - blen
                    if btype == 'upbond':
                        strokes.append(
                            {"pts": add_hand_wobble([(acx, y_bot), (acx, y_top)], 0.3, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.95}
                        )
                    else:
                        dx = cur_size * 0.10
                        strokes.append(
                            {"pts": add_hand_wobble([(acx - dx, y_bot), (acx - dx, y_top)], 0.25, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.9}
                        )
                        strokes.append(
                            {"pts": add_hand_wobble([(acx + dx, y_bot), (acx + dx, y_top)], 0.25, seed + state["ci"] + 3), "color": cur_color, "width": cur_width * 0.9}
                        )
                    emit(body_n, label_x, y_top - cur_size * 1.02, cur_size * 0.92, cur_color, cur_width * 0.95)
                    state["vbond_right_up"] = label_x + bw
                else:
                    y_top = cy + cur_size * 1.06
                    y_bot = y_top + blen
                    if btype == 'downbond':
                        strokes.append(
                            {"pts": add_hand_wobble([(acx, y_top), (acx, y_bot)], 0.3, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.95}
                        )
                    else:
                        dx = cur_size * 0.10
                        strokes.append(
                            {"pts": add_hand_wobble([(acx - dx, y_top), (acx - dx, y_bot)], 0.25, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.9}
                        )
                        strokes.append(
                            {"pts": add_hand_wobble([(acx + dx, y_top), (acx + dx, y_bot)], 0.25, seed + state["ci"] + 3), "color": cur_color, "width": cur_width * 0.9}
                        )
                    emit(body_n, label_x, y_bot + cur_size * 0.10, cur_size * 0.92, cur_color, cur_width * 0.95)
                    state["vbond_right_down"] = label_x + bw
                state["ci"] += 2
        state["max_x"] = max(state["max_x"], cx)
        return cx

    end_x = emit(ast, x, y, size, color, width)
    total_w = max(end_x, state["max_x"]) - x
    return strokes, total_w, anchors


def measure_mathjax_bbox(expr: str, size: float = 32) -> BBox:
    """Return exact ``BBox(width, top, bottom)`` of a MathJax expression relative to baseline ``y``."""
    return _measure_bbox(_parse_mathjax(expr), size)


def measure_mathjax_width(expr: str, size: float = 32) -> float:
    """Return exact horizontal pixel advance of a MathJax expression at ``size``."""
    return _measure_bbox(_parse_mathjax(expr), size).width
