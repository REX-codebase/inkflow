"""Handwritten MathJax & organic chemistry parser and single-stroke layout engine."""

from .palette import INK, COLOR_MAP
from .geometry import add_hand_wobble
from .glyphs import GLYPHS, LATEX_SYMBOLS, _emit_char_strokes

# Shared layout metrics so measure_mathjax_width() matches build_mathjax_strokes() exactly.
_LAYOUT = {
    "boxed_pad_x": 0.28,
    "boxed_pad_y": 0.22,
    "script_scale": 0.62,
    "script_pad_x": 0.05,
    "frac_scale": 0.78,
    "frac_inner_pad": 0.36,
    "frac_after_pad": 0.08,
    "xarrow_label_scale": 0.64,
    "xarrow_min_w": 2.2,
    "xarrow_label_pad": 0.85,
    "xarrow_lead_pad": 0.22,
    "xarrow_trail_pad": 0.28,
}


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
    """Parse a MathJax/LaTeX-like string into a list of AST nodes."""
    nodes = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == '\\':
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


def _measure_nodes(nodes, size):
    """Measure exact horizontal width of a parsed MathJax AST at the given size."""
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
            w += _measure_nodes(node[1], size) + size * (2.0 * _LAYOUT["boxed_pad_x"])
        elif kind == 'scripts':
            sc_sz = size * _LAYOUT["script_scale"]
            sw1 = _measure_nodes(node[1], sc_sz) if node[1] else 0.0
            sw2 = _measure_nodes(node[2], sc_sz) if node[2] else 0.0
            w += max(sw1, sw2) + size * _LAYOUT["script_pad_x"]
        elif kind == 'frac':
            f_sz = size * _LAYOUT["frac_scale"]
            w1 = _measure_nodes(node[1], f_sz)
            w2 = _measure_nodes(node[2], f_sz)
            w += max(w1, w2) + size * (_LAYOUT["frac_inner_pad"] + _LAYOUT["frac_after_pad"])
        elif kind == 'xarrow':
            l_sz = size * _LAYOUT["xarrow_label_scale"]
            wa = _measure_nodes(node[2], l_sz) if node[2] else 0.0
            wb = _measure_nodes(node[3], l_sz) if node[3] else 0.0
            arrow_w = max(size * _LAYOUT["xarrow_min_w"], max(wa, wb) + size * _LAYOUT["xarrow_label_pad"])
            w += size * _LAYOUT["xarrow_lead_pad"] + arrow_w + size * _LAYOUT["xarrow_trail_pad"]
        elif kind == 'vbond':
            pass
    return w


def build_mathjax_strokes(expr, x, y, size=32, color=INK, width=2.4, slant=-0.08, seed=10, anchors=None):
    """Parse a MathJax-like string and build colored calligraphic strokes in left-to-right writing order.

    Returns ``(strokes_list, total_width, anchors_dict)``.
    Each stroke is ``{"pts": [...], "color": (r, g, b), "width": float}``.
    Each anchor is ``(cx, cy, x0, y0, x1, y1)``.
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
                pad_x = cur_size * _LAYOUT["boxed_pad_x"]
                pad_y = cur_size * _LAYOUT["boxed_pad_y"]
                bx0 = cx
                cx += pad_x
                cx = emit(node[1], cx, cy, cur_size, cur_color, cur_width)
                bx1 = cx + pad_x
                cx = bx1
                by0, by1 = cy - pad_y, cy + cur_size * 1.18 + pad_y * 0.5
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
                if btype in ('upbond', 'updouble'):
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
                    emit(body_n, acx - bw * 0.48, y_top - cur_size * 1.02, cur_size * 0.92, cur_color, cur_width * 0.95)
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
                    emit(body_n, acx - bw * 0.48, y_bot + cur_size * 0.10, cur_size * 0.92, cur_color, cur_width * 0.95)
                state["ci"] += 2
        return cx

    end_x = emit(ast, x, y, size, color, width)
    return strokes, end_x - x, anchors


def measure_mathjax_width(expr, size=32):
    """Return exact horizontal pixel advance of a MathJax expression at ``size``."""
    return _measure_nodes(_parse_mathjax(expr), size)
