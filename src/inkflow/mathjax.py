"""Handwritten MathJax & organic chemistry parser and single-stroke layout engine."""

from __future__ import annotations

import math
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from .palette import INK, COLOR_MAP
from .geometry import add_hand_wobble, catmull_rom_chain
from .glyphs import GLYPHS, LATEX_SYMBOLS, _emit_char_strokes

Color = Tuple[float, float, float]
StrokeDict = Dict[str, Any]
ASTNode = Tuple[Any, ...]

_XHEIGHT_LOWER = frozenset("acemnopqrsuvwxyzıȷαγεμνοπρσω")
MAX_MATHJAX_DEPTH = 64


def _check_depth(depth: int, max_depth: int = MAX_MATHJAX_DEPTH) -> None:
    """Raise ValueError when nesting depth exceeds the allowed ceiling."""
    if depth > max_depth:
        raise ValueError(
            f"MathJax expression exceeds maximum nesting depth of {MAX_MATHJAX_DEPTH}"
        )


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
    """Measured horizontal advance and vertical extents relative to cap-top ``y``."""

    width: float
    top: float
    bottom: float

    @property
    def height(self) -> float:
        return self.bottom - self.top

    def y_mid(self, y: float) -> float:
        """Return vertical midpoint in canvas coordinates for an expression placed at cap-top ``y``."""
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
    "sqrt_idx_scale": 0.48,
    "xarrow_label_scale": 0.64,
    "xarrow_min_w": 2.2,
    "xarrow_label_pad": 0.85,
    "xarrow_lead_pad": 0.22,
    "xarrow_trail_pad": 0.28,
    "line_height": 1.65,
    "delim_pad_y": 0.14,
    "delim_pad_x": 0.10,
    "mat_cell_scale": 0.86,
    "mat_col_gap": 0.56,
    "mat_row_gap": 0.34,
    "mat_pad_x": 0.14,
    "mat_pad_y": 0.16,
    "bold_width_mult": 1.35,
}


def _delim_width(ch: str, size: float) -> float:
    if ch in ("", "."):
        return 0.0
    if ch == "|":
        return size * 0.28
    if ch in ("{", "}"):
        return size * 0.48
    return size * 0.42


def _read_braced(s: str, idx: int, max_depth: int = MAX_MATHJAX_DEPTH) -> Tuple[str, int]:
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
            _check_depth(depth, max_depth)
        elif s[i] == '}':
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], len(s)


def _read_optional_bracket(s: str, idx: int, max_depth: int = MAX_MATHJAX_DEPTH) -> Tuple[Optional[str], int]:
    """Read an optional [...] group starting at s[idx] == '[', returning (inner_str, next_idx)."""
    j = idx
    while j < len(s) and s[j] == ' ':
        j += 1
    if j >= len(s) or s[j] != '[':
        return None, idx
    depth = 0
    start = j + 1
    i = j
    while i < len(s):
        if s[i] == '[':
            depth += 1
            _check_depth(depth, max_depth)
        elif s[i] == ']':
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], len(s)


def _read_arg(s: str, idx: int, max_depth: int = MAX_MATHJAX_DEPTH) -> Tuple[str, int]:
    """Read either a braced {...} group or a single token (char or \\cmd)."""
    while idx < len(s) and s[idx] == ' ':
        idx += 1
    if idx >= len(s):
        return "", idx
    if s[idx] == '{':
        return _read_braced(s, idx, max_depth=max_depth)
    if s[idx] == '\\':
        if idx + 1 < len(s) and not s[idx + 1].isalpha():
            return s[idx:idx + 2], idx + 2
        j = idx + 1
        while j < len(s) and s[j].isalpha():
            j += 1
        return s[idx:j], j
    return s[idx], idx + 1


def _read_delim_token(s: str, idx: int) -> Tuple[str, int]:
    """Read a delimiter token following \\left or \\right (e.g. (, ), [, ], \\{, \\}, |, .)."""
    while idx < len(s) and s[idx] == ' ':
        idx += 1
    if idx >= len(s):
        return ".", idx
    if s[idx] == '\\' and idx + 1 < len(s):
        if s[idx + 1] in ('{', '}', '|'):
            return s[idx + 1], idx + 2
        j = idx + 1
        while j < len(s) and s[j].isalpha():
            j += 1
        cmd = s[idx + 1:j]
        if cmd in ('lvert', 'rvert', 'vert', 'mid'):
            return '|', j
        if cmd == 'lbrace':
            return '{', j
        if cmd == 'rbrace':
            return '}', j
        return ".", j
    return s[idx], idx + 1


def _find_matching_right(s: str, idx: int, max_depth: int = MAX_MATHJAX_DEPTH) -> Tuple[str, str, int]:
    """Scan from idx for matching \\right<delim> at nesting depth 0."""
    depth = 1
    _check_depth(depth, max_depth)
    i = idx
    n = len(s)
    while i < n:
        if s[i] == '\\':
            j = i + 1
            while j < n and s[j].isalpha():
                j += 1
            cmd = s[i + 1:j]
            if cmd == 'left':
                depth += 1
                _check_depth(depth, max_depth)
                _, i = _read_delim_token(s, j)
                continue
            if cmd == 'right':
                depth -= 1
                rdelim, next_i = _read_delim_token(s, j)
                if depth == 0:
                    return s[idx:i], rdelim, next_i
                i = next_i
                continue
            i = max(j, i + 2)
        else:
            i += 1
    return s[idx:], ".", n


def _find_matching_end(s: str, idx: int, env_name: str, max_depth: int = MAX_MATHJAX_DEPTH) -> Tuple[str, int]:
    """Scan from idx for matching \\end{env_name} respecting nested \\begin/\\end."""
    depth = 1
    _check_depth(depth, max_depth)
    i = idx
    n = len(s)
    while i < n:
        if s[i] == '\\':
            j = i + 1
            while j < n and s[j].isalpha():
                j += 1
            cmd = s[i + 1:j]
            if cmd == 'begin':
                inner_env, next_i = _read_arg(s, j, max_depth=max_depth)
                if inner_env.strip() == env_name:
                    depth += 1
                    _check_depth(depth, max_depth)
                i = next_i
                continue
            if cmd == 'end':
                inner_env, next_i = _read_arg(s, j, max_depth=max_depth)
                if inner_env.strip() == env_name:
                    depth -= 1
                    if depth == 0:
                        return s[idx:i], next_i
                i = next_i
                continue
            i = max(j, i + 2)
        else:
            i += 1
    return s[idx:], n


def _split_top_level(s: str, sep: str, max_depth: int = MAX_MATHJAX_DEPTH) -> List[str]:
    """Split string on ``sep`` at brace depth 0 (and outside nested \\begin...\\end)."""
    parts: List[str] = []
    depth = 0
    env_depth = 0
    start = 0
    i = 0
    n = len(s)
    slen = len(sep)
    while i < n:
        if s[i] == '\\' and i + 1 < n and s[i + 1] in ('{', '}', '&'):
            i += 2
            continue
        if s[i] == '{':
            depth += 1
            _check_depth(depth, max_depth)
            i += 1
            continue
        if s[i] == '}':
            depth = max(0, depth - 1)
            i += 1
            continue
        if s[i] == '\\':
            j = i + 1
            while j < n and s[j].isalpha():
                j += 1
            cmd = s[i + 1:j]
            if cmd == 'begin':
                env_depth += 1
                _check_depth(env_depth, max_depth)
                i = j
                continue
            if cmd == 'end':
                env_depth = max(0, env_depth - 1)
                i = j
                continue
        if depth == 0 and env_depth == 0 and s[i:i + slen] == sep:
            parts.append(s[start:i])
            i += slen
            start = i
            continue
        i += 1
    parts.append(s[start:])
    return parts


def _suppress_ij_dots(nodes: List[ASTNode]) -> List[ASTNode]:
    """Replace bare 'i'/'j' with dotless 'ı'/'ȷ' when placed under \\hat / \\vec / \\dot."""
    if len(nodes) == 1 and nodes[0][0] == 'char':
        if nodes[0][1] == 'i':
            return [('char', 'ı')]
        if nodes[0][1] == 'j':
            return [('char', 'ȷ')]
    return nodes


def _is_xheight_only(nodes: List[ASTNode], _depth: int = 0) -> bool:
    """True when nodes consist solely of x-height lowercase chars (no ascenders)."""
    _check_depth(_depth)
    if not nodes:
        return False
    for nd in nodes:
        if nd[0] == 'char':
            if nd[1] not in _XHEIGHT_LOWER:
                return False
        elif nd[0] in ('group', 'bold'):
            if not _is_xheight_only(nd[1], _depth=_depth + 1):
                return False
        else:
            return False
    return True


def _parse_mathjax(expr: str, _depth: int = 0) -> List[ASTNode]:
    """Parse a MathJax/LaTeX-like string into a list of AST nodes."""
    _check_depth(_depth)
    remaining_depth = MAX_MATHJAX_DEPTH - _depth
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
            if i + 1 < n and expr[i + 1] in ('%', '_', '{', '}', '|', '&'):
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
            elif cmd in ('text', 'mathrm', 'mathit', 'operatorname'):
                arg, i = _read_arg(expr, i, max_depth=remaining_depth)
                nodes.append(('group', _parse_mathjax(arg, _depth=_depth + 1)))
            elif cmd in ('mathbf', 'boldsymbol', 'mathbb', 'bm'):
                arg, i = _read_arg(expr, i, max_depth=remaining_depth)
                nodes.append(('bold', _parse_mathjax(arg, _depth=_depth + 1)))
            elif cmd in ('vec', 'hat', 'bar', 'overline', 'dot', 'ddot'):
                arg, i = _read_arg(expr, i, max_depth=remaining_depth)
                body_nodes = _parse_mathjax(arg, _depth=_depth + 1)
                if cmd in ('hat', 'vec', 'dot', 'ddot'):
                    body_nodes = _suppress_ij_dots(body_nodes)
                kind_name = 'bar' if cmd == 'overline' else cmd
                nodes.append(('accent', kind_name, body_nodes))
            elif cmd == 'color':
                cname, i = _read_arg(expr, i, max_depth=remaining_depth)
                body, i = _read_arg(expr, i, max_depth=remaining_depth)
                nodes.append(('color', cname.strip().lower(), _parse_mathjax(body, _depth=_depth + 1)))
            elif cmd == 'boxed':
                body, i = _read_arg(expr, i, max_depth=remaining_depth)
                nodes.append(('boxed', _parse_mathjax(body, _depth=_depth + 1)))
            elif cmd == 'sqrt':
                idx_str, i = _read_optional_bracket(expr, i, max_depth=remaining_depth)
                body, i = _read_arg(expr, i, max_depth=remaining_depth)
                idx_nodes = _parse_mathjax(idx_str, _depth=_depth + 1) if idx_str is not None else None
                nodes.append(('sqrt', _parse_mathjax(body, _depth=_depth + 1), idx_nodes))
            elif cmd == 'anchor':
                aname, i = _read_arg(expr, i, max_depth=remaining_depth)
                body, i = _read_arg(expr, i, max_depth=remaining_depth)
                nodes.append(('anchor', aname.strip(), _parse_mathjax(body, _depth=_depth + 1)))
            elif cmd == 'frac':
                num, i = _read_arg(expr, i, max_depth=remaining_depth)
                den, i = _read_arg(expr, i, max_depth=remaining_depth)
                nodes.append(('frac', _parse_mathjax(num, _depth=_depth + 1), _parse_mathjax(den, _depth=_depth + 1)))
            elif cmd in ('xrightarrow', 'xrightleftharpoons'):
                below, i = _read_optional_bracket(expr, i, max_depth=remaining_depth)
                above, i = _read_arg(expr, i, max_depth=remaining_depth)
                nodes.append((
                    'xarrow',
                    cmd,
                    _parse_mathjax(above, _depth=_depth + 1),
                    _parse_mathjax(below, _depth=_depth + 1) if below else [],
                ))
            elif cmd in ('upbond', 'downbond', 'updouble', 'downdouble'):
                body, i = _read_arg(expr, i, max_depth=remaining_depth)
                nodes.append(('vbond', cmd, _parse_mathjax(body, _depth=_depth + 1)))
            elif cmd == 'left':
                ldelim, i = _read_delim_token(expr, i)
                inner_str, rdelim, i = _find_matching_right(expr, i, max_depth=remaining_depth)
                nodes.append(('delim', ldelim, rdelim, _parse_mathjax(inner_str, _depth=_depth + 1)))
            elif cmd == 'right':
                _, i = _read_delim_token(expr, i)
            elif cmd == 'begin':
                env_name, i = _read_arg(expr, i, max_depth=remaining_depth)
                env_clean = env_name.strip()
                body_str, i = _find_matching_end(expr, i, env_clean, max_depth=remaining_depth)
                cell_depth_budget = max(0, remaining_depth - 1)
                raw_rows = _split_top_level(body_str.strip(), r'\\', max_depth=cell_depth_budget)
                rows: List[List[List[ASTNode]]] = []
                for rr in raw_rows:
                    if not rr.strip() and len(raw_rows) > 1:
                        continue
                    cols = _split_top_level(rr, '&', max_depth=cell_depth_budget)
                    rows.append([_parse_mathjax(c.strip(), _depth=_depth + 1) for c in cols])
                if not rows:
                    rows = [[[]]]
                nodes.append(('matrix', env_clean, rows))
            elif cmd == 'qquad':
                nodes.append(('space', 1.2))
            elif cmd == 'quad':
                nodes.append(('space', 0.7))
            elif cmd in ('displaystyle', 'textstyle', 'scriptstyle', 'limits', 'nolimits'):
                pass
            else:
                for c in cmd:
                    nodes.append(('char', c))
        elif ch in ('_', '^'):
            is_sub = ch == '_'
            arg, i = _read_arg(expr, i + 1, max_depth=remaining_depth)
            sub_nodes = _parse_mathjax(arg, _depth=_depth + 1)
            if nodes and nodes[-1][0] == 'scripts':
                prev = nodes[-1]
                if is_sub:
                    nodes[-1] = ('scripts', sub_nodes, prev[2])
                else:
                    nodes[-1] = ('scripts', prev[1], sub_nodes)
            else:
                nodes.append(('scripts', sub_nodes if is_sub else None, None if is_sub else sub_nodes))
        elif ch == '{':
            body, i = _read_braced(expr, i, max_depth=remaining_depth)
            nodes.append(('group', _parse_mathjax(body, _depth=_depth + 1)))
        else:
            nodes.append(('char', ch))
            i += 1
    return nodes


def _matrix_layout(
    env_name: str,
    rows: List[List[List[ASTNode]]],
    size: float,
    _depth: int = 0,
    bbox_memo: Optional[Dict[Tuple[int, float], BBox]] = None,
    matrix_memo: Optional[Dict[Tuple[int, float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute exact shared geometry for a 2D matrix so _measure_bbox & emit match identically."""
    _check_depth(_depth)
    if matrix_memo is not None:
        mkey = (id(rows), size)
        cached = matrix_memo.get(mkey)
        if cached is not None:
            return cached
    c_sz = size * _LAYOUT["mat_cell_scale"]
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=1)
    cell_bbs: List[List[BBox]] = []
    col_w = [0.0] * n_cols
    row_top = [0.0] * n_rows
    row_bot = [c_sz] * n_rows

    for r_idx, row in enumerate(rows):
        row_bbs: List[BBox] = []
        for c_idx in range(n_cols):
            cell_ast = row[c_idx] if c_idx < len(row) else []
            bb = _measure_bbox(
                cell_ast,
                c_sz,
                _depth=_depth + 1,
                bbox_memo=bbox_memo,
                matrix_memo=matrix_memo,
            )
            row_bbs.append(bb)
            if bb.width > col_w[c_idx]:
                col_w[c_idx] = bb.width
            if bb.top < row_top[r_idx]:
                row_top[r_idx] = bb.top
            if bb.bottom > row_bot[r_idx]:
                row_bot[r_idx] = bb.bottom
        cell_bbs.append(row_bbs)

    col_gap = size * _LAYOUT["mat_col_gap"]
    row_gap = size * _LAYOUT["mat_row_gap"]
    pad_x = size * _LAYOUT["mat_pad_x"]
    pad_y = size * _LAYOUT["mat_pad_y"]

    if env_name == 'pmatrix':
        ld, rd = '(', ')'
    elif env_name == 'bmatrix':
        ld, rd = '[', ']'
    elif env_name == 'Bmatrix':
        ld, rd = '{', '}'
    elif env_name == 'vmatrix':
        ld, rd = '|', '|'
    else:
        ld, rd = '.', '.'

    lw = _delim_width(ld, size)
    rw = _delim_width(rd, size)

    inner_w = sum(col_w) + col_gap * max(0, n_cols - 1)
    total_w = lw + pad_x + inner_w + pad_x + rw

    row_heights = [row_bot[r] - row_top[r] for r in range(n_rows)]
    total_inner_h = sum(row_heights) + row_gap * max(0, n_rows - 1)

    # Center matrix vertically around math axis (cy + 0.50 * size)
    axis_y = size * 0.50
    top_inner = axis_y - 0.5 * total_inner_h
    row_y: List[float] = []
    cur_y = top_inner
    for r_idx in range(n_rows):
        # Baseline y for row so that y + row_top[r] == cur_y
        row_y.append(cur_y - row_top[r_idx])
        cur_y += row_heights[r_idx] + row_gap

    y_top = top_inner - pad_y
    y_bot = top_inner + total_inner_h + pad_y
    res = {
        "c_sz": c_sz,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "cell_bbs": cell_bbs,
        "col_w": col_w,
        "col_gap": col_gap,
        "pad_x": pad_x,
        "ld": ld,
        "rd": rd,
        "lw": lw,
        "rw": rw,
        "inner_w": inner_w,
        "total_w": total_w,
        "row_y": row_y,
        "y_top": y_top,
        "y_bot": y_bot,
    }
    if matrix_memo is not None:
        matrix_memo[mkey] = res
    return res


def _accent_geometry(
    kind: str,
    body: List[ASTNode],
    bb: BBox,
    size: float,
    _depth: int = 0,
) -> Tuple[float, float]:
    """Return (accent_y_base, new_top_relative_to_cy) for an accent over ``body``."""
    base_top = size * 0.34 if _is_xheight_only(body, _depth=_depth + 1) else bb.top
    if kind == 'vec':
        ay = base_top - size * 0.14
        return ay, min(bb.top, ay - size * 0.14)
    if kind == 'hat':
        ay = base_top - size * 0.08
        return ay, min(bb.top, ay - size * 0.18)
    if kind == 'bar':
        ay = base_top - size * 0.10
        return ay, min(bb.top, ay - size * 0.06)
    # dot / ddot
    ay = base_top - size * 0.14
    return ay, min(bb.top, ay - size * 0.10)


def _measure_bbox(
    nodes: List[ASTNode],
    size: float,
    _depth: int = 0,
    bbox_memo: Optional[Dict[Tuple[int, float], BBox]] = None,
    matrix_memo: Optional[Dict[Tuple[int, float], Dict[str, Any]]] = None,
) -> BBox:
    """Measure exact horizontal width and vertical (top, bottom) extents relative to cap-top 0."""
    _check_depth(_depth)
    if not nodes:
        return BBox(0.0, 0.0, size)
    if bbox_memo is not None:
        bkey = (id(nodes), size)
        cached = bbox_memo.get(bkey)
        if cached is not None:
            return cached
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
        elif kind in ('group', 'bold', 'color', 'anchor'):
            sub = node[1] if kind in ('group', 'bold') else node[2]
            bb = _measure_bbox(sub, size, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
            cur_w += bb.width
            top = min(top, line_y + bb.top)
            bottom = max(bottom, line_y + bb.bottom)
        elif kind == 'accent':
            akind, body = node[1], node[2]
            bb = _measure_bbox(body, size, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
            _, acc_top = _accent_geometry(akind, body, bb, size, _depth=_depth)
            cur_w += bb.width
            top = min(top, line_y + acc_top)
            bottom = max(bottom, line_y + bb.bottom)
        elif kind == 'boxed':
            bb = _measure_bbox(node[1], size, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
            pad_x = size * _LAYOUT["boxed_pad_x"]
            pad_y = size * _LAYOUT["boxed_pad_y"]
            cur_w += bb.width + 2.0 * pad_x
            top = min(top, line_y + bb.top - pad_y)
            bottom = max(bottom, line_y + bb.bottom + pad_y)
        elif kind == 'sqrt':
            body = node[1]
            idx_nodes = node[2] if len(node) > 2 else None
            bb = _measure_bbox(body, size, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
            idx_extra = 0.0
            if idx_nodes:
                idx_bb = _measure_bbox(
                    idx_nodes,
                    size * _LAYOUT["sqrt_idx_scale"],
                    _depth=_depth + 1,
                    bbox_memo=bbox_memo,
                    matrix_memo=matrix_memo,
                )
                idx_extra = max(0.0, idx_bb.width - size * _LAYOUT["sqrt_hook_w"] * 0.42)
            cur_w += idx_extra + size * _LAYOUT["sqrt_hook_w"] + bb.width + size * _LAYOUT["sqrt_pad_r"]
            top = min(top, line_y + bb.top - size * _LAYOUT["sqrt_pad_top"])
            bottom = max(bottom, line_y + bb.bottom)
        elif kind == 'delim':
            ld, rd, inner = node[1], node[2], node[3]
            bb = _measure_bbox(inner, size, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
            pad_x = size * _LAYOUT["delim_pad_x"]
            pad_y = size * _LAYOUT["delim_pad_y"]
            lw = _delim_width(ld, size)
            rw = _delim_width(rd, size)
            cur_w += lw + (pad_x if lw > 0 else 0.0) + bb.width + (pad_x if rw > 0 else 0.0) + rw
            top = min(top, line_y + bb.top - pad_y)
            bottom = max(bottom, line_y + bb.bottom + pad_y)
        elif kind == 'matrix':
            ml = _matrix_layout(
                node[1],
                node[2],
                size,
                _depth=_depth,
                bbox_memo=bbox_memo,
                matrix_memo=matrix_memo,
            )
            cur_w += ml["total_w"]
            top = min(top, line_y + ml["y_top"])
            bottom = max(bottom, line_y + ml["y_bot"])
        elif kind == 'scripts':
            sc_sz = size * _LAYOUT["script_scale"]
            bb1 = (
                _measure_bbox(node[1], sc_sz, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                if node[1]
                else None
            )
            bb2 = (
                _measure_bbox(node[2], sc_sz, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                if node[2]
                else None
            )
            sw1 = bb1.width if bb1 else 0.0
            sw2 = bb2.width if bb2 else 0.0
            cur_w += max(sw1, sw2) + size * _LAYOUT["script_pad_x"]
            if bb1:
                bottom = max(bottom, line_y + size * 0.44 + bb1.bottom)
            if bb2:
                top = min(top, line_y - size * 0.24 + bb2.top)
        elif kind == 'frac':
            f_sz = size * _LAYOUT["frac_scale"]
            bb1 = _measure_bbox(node[1], f_sz, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
            bb2 = _measure_bbox(node[2], f_sz, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
            cur_w += max(bb1.width, bb2.width) + size * (_LAYOUT["frac_inner_pad"] + _LAYOUT["frac_after_pad"])
            top = min(top, line_y - size * 0.42 + bb1.top)
            bottom = max(bottom, line_y + size * 0.66 + bb2.bottom)
        elif kind == 'xarrow':
            l_sz = size * _LAYOUT["xarrow_label_scale"]
            bba = (
                _measure_bbox(node[2], l_sz, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                if node[2]
                else None
            )
            bbb = (
                _measure_bbox(node[3], l_sz, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                if node[3]
                else None
            )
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
            bb = _measure_bbox(body_n, size * 0.92, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
            blen = size * 0.78
            if btype in ('upbond', 'updouble'):
                y_top = -size * 0.06 - blen
                top = min(top, line_y + y_top - size * 1.02 + bb.top)
            else:
                y_bot = size * 1.06 + blen
                bottom = max(bottom, line_y + y_bot + size * 0.10 + bb.bottom)
    res = BBox(max(max_w, cur_w), top, bottom)
    if bbox_memo is not None:
        bbox_memo[bkey] = res
    return res


def _measure_nodes(
    nodes: List[ASTNode],
    size: float,
    _depth: int = 0,
    bbox_memo: Optional[Dict[Tuple[int, float], BBox]] = None,
    matrix_memo: Optional[Dict[Tuple[int, float], Dict[str, Any]]] = None,
) -> float:
    """Measure exact horizontal width of a parsed MathJax AST at the given size."""
    return _measure_bbox(nodes, size, _depth=_depth, bbox_memo=bbox_memo, matrix_memo=matrix_memo).width


def _emit_tall_delim(
    ch: str,
    x: float,
    y_top: float,
    y_bot: float,
    w: float,
    color: Color,
    width: float,
    seed: int,
) -> List[StrokeDict]:
    """Emit a single-stroke hand-wobbled tall delimiter spanning [y_top, y_bot]."""
    if ch in ("", ".") or w <= 0.0:
        return []
    h = max(12.0, y_bot - y_top)
    ym = 0.5 * (y_top + y_bot)
    sw = width * 0.96
    pts: List[Tuple[float, float]] = []

    if ch == '(':
        n_seg = 14
        for k in range(n_seg + 1):
            t = k / n_seg
            py = y_top + h * t
            bulge = math.sin(t * math.pi)
            px = x + w * 0.82 - bulge * w * 0.56
            pts.append((px, py))
    elif ch == ')':
        n_seg = 14
        for k in range(n_seg + 1):
            t = k / n_seg
            py = y_top + h * t
            bulge = math.sin(t * math.pi)
            px = x + w * 0.18 + bulge * w * 0.56
            pts.append((px, py))
    elif ch == '[':
        x_in = x + w * 0.82
        x_out = x + w * 0.24
        pts = [(x_in, y_top), (x_out, y_top)]
        for k in range(1, 10):
            pts.append((x_out, y_top + h * (k / 10.0)))
        pts.extend([(x_out, y_bot), (x_in, y_bot)])
    elif ch == ']':
        x_in = x + w * 0.18
        x_out = x + w * 0.76
        pts = [(x_in, y_top), (x_out, y_top)]
        for k in range(1, 10):
            pts.append((x_out, y_top + h * (k / 10.0)))
        pts.extend([(x_out, y_bot), (x_in, y_bot)])
    elif ch == '{':
        ctrl = [
            (x + w * 0.84, y_top),
            (x + w * 0.52, y_top + h * 0.05),
            (x + w * 0.50, ym - h * 0.08),
            (x + w * 0.16, ym),
            (x + w * 0.50, ym + h * 0.08),
            (x + w * 0.52, y_bot - h * 0.05),
            (x + w * 0.84, y_bot),
        ]
        pts = catmull_rom_chain(ctrl, 4)
    elif ch == '}':
        ctrl = [
            (x + w * 0.16, y_top),
            (x + w * 0.48, y_top + h * 0.05),
            (x + w * 0.50, ym - h * 0.08),
            (x + w * 0.84, ym),
            (x + w * 0.50, ym + h * 0.08),
            (x + w * 0.48, y_bot - h * 0.05),
            (x + w * 0.16, y_bot),
        ]
        pts = catmull_rom_chain(ctrl, 4)
    elif ch == '|':
        xm = x + w * 0.50
        pts = [(xm, y_top + h * (k / 10.0)) for k in range(11)]
    else:
        return []

    return [{"pts": add_hand_wobble(pts, 0.35, seed), "color": color, "width": sw}]


def _parse_and_fit_mathjax(
    expr: str,
    size: float,
    max_w: Optional[float] = None,
) -> Tuple[List[ASTNode], float, BBox, Dict[Tuple[int, float], BBox], Dict[Tuple[int, float], Dict[str, Any]]]:
    """Parse ``expr`` once, measure at ``size``, and re-measure at ``eff_size`` only if wider than ``max_w``."""
    ast = _parse_mathjax(expr)
    bbox_memo: Dict[Tuple[int, float], BBox] = {}
    matrix_memo: Dict[Tuple[int, float], Dict[str, Any]] = {}
    bb = _measure_bbox(ast, size, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
    eff_size = size
    if max_w is not None and bb.width > max_w and bb.width > 1e-6:
        eff_size = size * (max_w / bb.width)
        bbox_memo = {}
        matrix_memo = {}
        bb = _measure_bbox(ast, eff_size, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
    return ast, eff_size, bb, bbox_memo, matrix_memo


def _build_mathjax_strokes_from_ast(
    ast: List[ASTNode],
    x: float,
    y: float,
    size: float = 32,
    color: Color = INK,
    width: float = 2.4,
    slant: float = -0.08,
    seed: int = 10,
    anchors: Optional[Dict[str, Anchor]] = None,
    bbox_memo: Optional[Dict[Tuple[int, float], BBox]] = None,
    matrix_memo: Optional[Dict[Tuple[int, float], Dict[str, Any]]] = None,
) -> Tuple[List[StrokeDict], float, Dict[str, Anchor]]:
    """Build hand-drawn strokes from a pre-parsed MathJax AST with memoized subtree measurements."""
    if anchors is None:
        anchors = {}
    if bbox_memo is None:
        bbox_memo = {}
    if matrix_memo is None:
        matrix_memo = {}
    strokes: List[StrokeDict] = []
    state: Dict[str, Any] = {
        "ci": 0,
        "last_atom_cx": x + size * 0.35,
        "max_x": x,
        "vbond_right_up": -1e9,
        "vbond_right_down": -1e9,
    }

    def emit(
        nodes: List[ASTNode],
        cx: float,
        cy: float,
        cur_size: float,
        cur_color: Color,
        cur_width: float,
        _depth: int = 0,
    ) -> float:
        _check_depth(_depth)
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
                cx = emit(node[1], cx, cy, cur_size, cur_color, cur_width, _depth=_depth + 1)
            elif kind == 'bold':
                cx = emit(node[1], cx, cy, cur_size, cur_color, cur_width * _LAYOUT["bold_width_mult"], _depth=_depth + 1)
            elif kind == 'color':
                col = COLOR_MAP.get(node[1], cur_color)
                cx = emit(node[2], cx, cy, cur_size, col, cur_width, _depth=_depth + 1)
            elif kind == 'anchor':
                aname = node[1]
                x0 = cx
                bb = _measure_bbox(node[2], cur_size, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                cx = emit(node[2], cx, cy, cur_size, cur_color, cur_width, _depth=_depth + 1)
                y0_a = cy + bb.top
                y1_a = cy + bb.bottom
                anchors[aname] = Anchor(0.5 * (x0 + cx), 0.5 * (y0_a + y1_a), x0, y0_a, cx, y1_a)
            elif kind == 'accent':
                akind, body = node[1], node[2]
                bb = _measure_bbox(body, cur_size, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                x0 = cx
                cx = emit(body, cx, cy, cur_size, cur_color, cur_width, _depth=_depth + 1)
                w_child = max(cur_size * 0.34, cx - x0)
                xm = x0 + 0.5 * (cx - x0)
                ay_rel, _ = _accent_geometry(akind, body, bb, cur_size, _depth=_depth)
                ay = cy + ay_rel
                acc_w = max(1.4, cur_width * 0.88)
                if akind == 'vec':
                    ax0 = x0 + cur_size * 0.04
                    ax1 = max(ax0 + cur_size * 0.44, cx - cur_size * 0.02)
                    shaft = [(ax0 + (ax1 - ax0) * k / 6, ay) for k in range(7)]
                    strokes.append({"pts": add_hand_wobble(shaft, 0.25, seed + state["ci"]), "color": cur_color, "width": acc_w})
                    ah = cur_size * 0.14
                    strokes.append({
                        "pts": [(ax1 - ah, ay - ah * 0.65), (ax1, ay), (ax1 - ah, ay + ah * 0.65)],
                        "color": cur_color,
                        "width": acc_w,
                    })
                elif akind == 'hat':
                    hw = min(w_child * 0.44, cur_size * 0.28)
                    hh = cur_size * 0.16
                    pts = [(xm - hw, ay), (xm, ay - hh), (xm + hw, ay)]
                    strokes.append({"pts": add_hand_wobble(pts, 0.20, seed + state["ci"]), "color": cur_color, "width": acc_w})
                elif akind == 'bar':
                    bx0 = x0 + cur_size * 0.03
                    bx1 = max(bx0 + cur_size * 0.30, cx - cur_size * 0.03)
                    bar_pts = [(bx0 + (bx1 - bx0) * k / 8, ay) for k in range(9)]
                    strokes.append({"pts": add_hand_wobble(bar_pts, 0.28, seed + state["ci"]), "color": cur_color, "width": acc_w})
                elif akind == 'dot':
                    r = max(1.2, cur_size * 0.04)
                    strokes.append({"pts": [(xm - r * 0.5, ay), (xm + r * 0.5, ay + r * 0.4)], "color": cur_color, "width": cur_width * 1.15})
                elif akind == 'ddot':
                    dx = cur_size * 0.12
                    r = max(1.2, cur_size * 0.04)
                    strokes.append({"pts": [(xm - dx - r * 0.4, ay), (xm - dx + r * 0.4, ay + r * 0.4)], "color": cur_color, "width": cur_width * 1.12})
                    strokes.append({"pts": [(xm + dx - r * 0.4, ay), (xm + dx + r * 0.4, ay + r * 0.4)], "color": cur_color, "width": cur_width * 1.12})
                state["ci"] += 2
            elif kind == 'boxed':
                pad_x = cur_size * _LAYOUT["boxed_pad_x"]
                pad_y = cur_size * _LAYOUT["boxed_pad_y"]
                bb = _measure_bbox(node[1], cur_size, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                bx0 = cx
                cx += pad_x
                cx = emit(node[1], cx, cy, cur_size, cur_color, cur_width, _depth=_depth + 1)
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
                body = node[1]
                idx_nodes = node[2] if len(node) > 2 else None
                bb = _measure_bbox(body, cur_size, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                hook_w = cur_size * _LAYOUT["sqrt_hook_w"]
                pad_r = cur_size * _LAYOUT["sqrt_pad_r"]
                top_y = cy + bb.top - cur_size * _LAYOUT["sqrt_pad_top"]
                bot_y = cy + bb.bottom
                mid_y = cy + bb.top + bb.height * 0.52

                idx_extra = 0.0
                if idx_nodes:
                    idx_sz = cur_size * _LAYOUT["sqrt_idx_scale"]
                    idx_bb = _measure_bbox(
                        idx_nodes,
                        idx_sz,
                        _depth=_depth + 1,
                        bbox_memo=bbox_memo,
                        matrix_memo=matrix_memo,
                    )
                    idx_extra = max(0.0, idx_bb.width - hook_w * 0.42)
                    idx_x = cx + idx_extra + hook_w * 0.42 - idx_bb.width
                    idx_y = mid_y - idx_sz * 1.02
                    emit(idx_nodes, idx_x, idx_y, idx_sz, cur_color, max(1.3, cur_width * 0.72), _depth=_depth + 1)

                rx = cx + idx_extra
                rad_pts = [
                    (rx + hook_w * 0.06, mid_y + cur_size * 0.08),
                    (rx + hook_w * 0.24, mid_y),
                    (rx + hook_w * 0.52, bot_y),
                    (rx + hook_w * 0.96, top_y),
                ]
                bar_end_x = rx + hook_w + bb.width + pad_r
                bar_pts = [
                    (rx + hook_w * 0.96 + (bar_end_x - (rx + hook_w * 0.96)) * k / 10, top_y)
                    for k in range(1, 11)
                ]
                strokes.append(
                    {"pts": add_hand_wobble(rad_pts + bar_pts, 0.38, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.95}
                )
                state["ci"] += 1
                emit(body, rx + hook_w, cy, cur_size, cur_color, cur_width, _depth=_depth + 1)
                cx = bar_end_x
            elif kind == 'delim':
                ld, rd, inner = node[1], node[2], node[3]
                bb = _measure_bbox(inner, cur_size, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                pad_x = cur_size * _LAYOUT["delim_pad_x"]
                pad_y = cur_size * _LAYOUT["delim_pad_y"]
                lw = _delim_width(ld, cur_size)
                rw = _delim_width(rd, cur_size)
                y_top = cy + bb.top - pad_y
                y_bot = cy + bb.bottom + pad_y
                if lw > 0.0:
                    strokes.extend(_emit_tall_delim(ld, cx, y_top, y_bot, lw, cur_color, cur_width, seed + state["ci"]))
                    state["ci"] += 1
                    cx += lw + pad_x
                cx = emit(inner, cx, cy, cur_size, cur_color, cur_width, _depth=_depth + 1)
                if rw > 0.0:
                    cx += pad_x
                    strokes.extend(_emit_tall_delim(rd, cx, y_top, y_bot, rw, cur_color, cur_width, seed + state["ci"]))
                    state["ci"] += 1
                    cx += rw
            elif kind == 'matrix':
                env_name, rows = node[1], node[2]
                ml = _matrix_layout(
                    env_name,
                    rows,
                    cur_size,
                    _depth=_depth,
                    bbox_memo=bbox_memo,
                    matrix_memo=matrix_memo,
                )
                y_top = cy + ml["y_top"]
                y_bot = cy + ml["y_bot"]
                x0 = cx
                if ml["lw"] > 0.0:
                    strokes.extend(_emit_tall_delim(ml["ld"], x0, y_top, y_bot, ml["lw"], cur_color, cur_width, seed + state["ci"]))
                    state["ci"] += 1
                grid_x = x0 + ml["lw"] + ml["pad_x"]
                c_w = max(1.5, cur_width * 0.90)
                for r_idx, row in enumerate(rows):
                    ry = cy + ml["row_y"][r_idx]
                    col_x = grid_x
                    for c_idx in range(ml["n_cols"]):
                        cell_ast = row[c_idx] if c_idx < len(row) else []
                        cbb = ml["cell_bbs"][r_idx][c_idx]
                        cell_x = col_x + 0.5 * (ml["col_w"][c_idx] - cbb.width)
                        emit(cell_ast, cell_x, ry, ml["c_sz"], cur_color, c_w, _depth=_depth + 1)
                        col_x += ml["col_w"][c_idx] + ml["col_gap"]
                if ml["rw"] > 0.0:
                    rx = grid_x + ml["inner_w"] + ml["pad_x"]
                    strokes.extend(_emit_tall_delim(ml["rd"], rx, y_top, y_bot, ml["rw"], cur_color, cur_width, seed + state["ci"]))
                    state["ci"] += 1
                cx = x0 + ml["total_w"]
            elif kind == 'scripts':
                sub_n, sup_n = node[1], node[2]
                sc_sz = cur_size * _LAYOUT["script_scale"]
                sc_w = max(1.45, cur_width * 0.78)
                x_start = cx
                end_x = cx
                if sub_n:
                    ex1 = emit(sub_n, x_start, cy + cur_size * 0.44, sc_sz, cur_color, sc_w, _depth=_depth + 1)
                    end_x = max(end_x, ex1)
                if sup_n:
                    ex2 = emit(sup_n, x_start, cy - cur_size * 0.24, sc_sz, cur_color, sc_w, _depth=_depth + 1)
                    end_x = max(end_x, ex2)
                cx = end_x + cur_size * _LAYOUT["script_pad_x"]
            elif kind == 'frac':
                num_n, den_n = node[1], node[2]
                f_sz = cur_size * _LAYOUT["frac_scale"]
                f_w = max(1.6, cur_width * 0.85)
                w1 = _measure_nodes(num_n, f_sz, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                w2 = _measure_nodes(den_n, f_sz, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                fw = max(w1, w2) + cur_size * _LAYOUT["frac_inner_pad"]
                emit(num_n, cx + (fw - w1) * 0.5, cy - cur_size * 0.42, f_sz, cur_color, f_w, _depth=_depth + 1)
                bar_y = cy + cur_size * 0.52
                bar_pts = [(cx + 4 + (fw - 8) * k / 10, bar_y) for k in range(11)]
                strokes.append(
                    {"pts": add_hand_wobble(bar_pts, 0.4, seed + state["ci"]), "color": cur_color, "width": cur_width * 0.9}
                )
                state["ci"] += 1
                emit(den_n, cx + (fw - w2) * 0.5, cy + cur_size * 0.66, f_sz, cur_color, f_w, _depth=_depth + 1)
                cx += fw + cur_size * _LAYOUT["frac_after_pad"]
            elif kind == 'xarrow':
                atype, above_n, below_n = node[1], node[2], node[3]
                l_sz = cur_size * _LAYOUT["xarrow_label_scale"]
                l_w = max(1.5, cur_width * 0.76)
                wa = (
                    _measure_nodes(above_n, l_sz, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                    if above_n
                    else 0.0
                )
                wb = (
                    _measure_nodes(below_n, l_sz, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
                    if below_n
                    else 0.0
                )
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
                    emit(above_n, ax0 + (arrow_w - wa) * 0.5, ay - cur_size * 0.92, l_sz, cur_color, l_w, _depth=_depth + 1)
                if below_n:
                    emit(below_n, ax0 + (arrow_w - wb) * 0.5, ay + cur_size * 0.28, l_sz, cur_color, l_w, _depth=_depth + 1)
                cx = ax1 + cur_size * _LAYOUT["xarrow_trail_pad"]
            elif kind == 'vbond':
                btype, body_n = node[1], node[2]
                acx = state["last_atom_cx"]
                bw = _measure_nodes(body_n, cur_size * 0.92, _depth=_depth + 1, bbox_memo=bbox_memo, matrix_memo=matrix_memo)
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
                    emit(body_n, label_x, y_top - cur_size * 1.02, cur_size * 0.92, cur_color, cur_width * 0.95, _depth=_depth + 1)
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
                    emit(body_n, label_x, y_bot + cur_size * 0.10, cur_size * 0.92, cur_color, cur_width * 0.95, _depth=_depth + 1)
                    state["vbond_right_down"] = label_x + bw
                state["ci"] += 2
        state["max_x"] = max(state["max_x"], cx)
        return cx

    end_x = emit(ast, x, y, size, color, width)
    total_w = max(end_x, state["max_x"]) - x
    return strokes, total_w, anchors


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
    """Parse a MathJax/LaTeX string and build hand-drawn single-stroke paths in left-to-right order.

    Coordinate convention:
        ``y`` is the **cap-top** (top edge) of the main text line, whereas
        ``draw_organic_highlighter_progressive`` takes ``y_mid`` (vertical center).
        Use ``measure_mathjax_bbox(expr, size).y_mid(y)`` to align a highlighter,
        or use ``NotebookCanvas.math(..., highlight=HL_YELLOW)`` for automatic alignment.

    Returns ``(strokes_list, total_width, anchors_dict)``.
    Each stroke is ``{"pts": [...], "color": (r, g, b), "width": float}``.
    Each anchor is an ``Anchor(cx, cy, x0, y0, x1, y1)`` NamedTuple.
    """
    ast = _parse_mathjax(expr)
    return _build_mathjax_strokes_from_ast(
        ast,
        x=x,
        y=y,
        size=size,
        color=color,
        width=width,
        slant=slant,
        seed=seed,
        anchors=anchors,
        bbox_memo={},
        matrix_memo={},
    )


def measure_mathjax_bbox(expr: str, size: float = 32) -> BBox:
    """Return exact ``BBox(width, top, bottom)`` of a MathJax expression relative to cap-top ``y``."""
    return _measure_bbox(_parse_mathjax(expr), size)


def measure_mathjax_width(expr: str, size: float = 32) -> float:
    """Return exact horizontal pixel advance of a MathJax expression at ``size``."""
    return _measure_bbox(_parse_mathjax(expr), size).width
