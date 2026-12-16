"""Multi-source webpage, HTML, PDF & screenshot ingestion + TextSpanIndex (InkFlow v0.7.0, Specs 01 & 02)."""

from __future__ import annotations

import contextvars
import difflib
import ipaddress
import math
import re
import socket
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import urljoin, urlsplit

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import _hash_noise
from .native_backend import create_notebook_paper_native, native_available
from .surface import create_notebook_paper_surface

MAX_STAGE_HEIGHT: int = 16_000
MAX_IMAGE_PIXELS: int = 40_000_000
MAX_PDF_PAGES: int = 25
MAX_PDF_TOTAL_HEIGHT: int = 16_000
MAX_PDF_RENDER_SCALE: float = 20.0


@dataclass(frozen=True)
class TextSpan:
    """Word or token bounding box in stage pixel coordinates."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


Rect = Tuple[float, float, float, float]


_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _norm_tok(s: str) -> str:
    return _NON_ALNUM_RE.sub("", s.lower())


def _merge_line_rects(spans: Sequence[TextSpan]) -> List[Rect]:
    """Merge consecutive word spans on the same visual line into per-line bounding boxes."""
    if not spans:
        return []
    lines: List[List[TextSpan]] = []
    for sp in spans:
        if not lines:
            lines.append([sp])
            continue
        prev = lines[-1][-1]
        line_h = max(10.0, max(prev.height, sp.height))
        if abs(sp.cy - prev.cy) <= line_h * 0.65 and sp.x0 >= prev.x0 - 20.0:
            lines[-1].append(sp)
        else:
            lines.append([sp])
    out: List[Rect] = []
    for grp in lines:
        out.append((
            min(s.x0 for s in grp),
            min(s.y0 for s in grp),
            max(s.x1 for s in grp),
            max(s.y1 for s in grp),
        ))
    return out


class TextSpanIndex:
    """Zero-coordinate phrase-to-bounding-box lookup with multi-line splitting & fuzzy fallback."""

    def __init__(self, spans: Sequence[TextSpan]) -> None:
        self.spans: List[TextSpan] = list(spans)
        self._norm: List[str] = [_norm_tok(s.text) for s in self.spans]
        tok_pos: Dict[str, List[int]] = {}
        trigram_pos: Dict[str, List[int]] = {}
        len_prefix: List[int] = [0] * (len(self._norm) + 1)
        running_len = 0
        for idx, tok in enumerate(self._norm):
            tok_len = len(tok)
            running_len += tok_len
            len_prefix[idx + 1] = running_len
            if not tok:
                continue
            plist = tok_pos.get(tok)
            if plist is None:
                tok_pos[tok] = [idx]
            else:
                plist.append(idx)
            if tok_len >= 3:
                seen_grams = set()
                for j in range(tok_len - 2):
                    gram = tok[j : j + 3]
                    if gram in seen_grams:
                        continue
                    seen_grams.add(gram)
                    glist = trigram_pos.get(gram)
                    if glist is None:
                        trigram_pos[gram] = [idx]
                    else:
                        glist.append(idx)
        self._tok_pos: Dict[str, List[int]] = tok_pos
        self._trigram_pos: Dict[str, List[int]] = trigram_pos
        self._len_prefix: List[int] = len_prefix

    def offset(self, dx: float = 0.0, dy: float = 0.0) -> "TextSpanIndex":
        inst = TextSpanIndex.__new__(TextSpanIndex)
        inst.spans = [
            TextSpan(s.text, s.x0 + dx, s.y0 + dy, s.x1 + dx, s.y1 + dy)
            for s in self.spans
        ]
        inst._norm = self._norm
        inst._tok_pos = self._tok_pos
        inst._trigram_pos = self._trigram_pos
        inst._len_prefix = self._len_prefix
        return inst

    def find_phrase(self, phrase: str, occurrence: int = 1, min_fuzzy: float = 0.72) -> List[Rect]:
        """Return per-line ``[(x0, y0, x1, y1), ...]`` rects matching ``phrase``.

        Automatically splits multi-line wrapped phrases into separate line rectangles.
        Raises ``KeyError`` if no match is found.
        """
        q_tokens = [nt for tok in phrase.split() if (nt := _norm_tok(tok))]
        if not q_tokens:
            raise ValueError("phrase must contain at least one alphanumeric character")

        n = len(self._norm)
        m = len(q_tokens)
        target_count = max(1, int(occurrence))
        matches: List[Tuple[int, int]] = []

        # 1. Exact token-sequence match anchored on the rarest query token
        if n >= m:
            anchor_offset = -1
            anchor_postings: Optional[List[int]] = None
            for k, tok in enumerate(q_tokens):
                postings = self._tok_pos.get(tok)
                if not postings:
                    anchor_postings = None
                    break
                if anchor_postings is None or len(postings) < len(anchor_postings):
                    anchor_postings = postings
                    anchor_offset = k
            if anchor_postings is not None:
                norm = self._norm
                max_start = n - m
                if m == 1:
                    for pos in anchor_postings:
                        matches.append((pos, pos + 1))
                        if len(matches) >= target_count:
                            break
                else:
                    for pos in anchor_postings:
                        start = pos - anchor_offset
                        if start < 0 or start > max_start:
                            continue
                        ok = True
                        for k in range(m):
                            if norm[start + k] != q_tokens[k]:
                                ok = False
                                break
                        if ok:
                            matches.append((start, start + m))
                            if len(matches) >= target_count:
                                break

        # 2. Substring match on single-token or joined multi-token windows
        if not matches:
            q_joined = "".join(q_tokens)
            q_joined_len = len(q_joined)
            norm = self._norm
            for i, tok in enumerate(norm):
                if len(tok) >= q_joined_len and q_joined in tok:
                    matches.append((i, i + 1))
                    if len(matches) >= target_count:
                        break
            if not matches and m > 1 and n >= m:
                prefix = self._len_prefix
                for i in range(0, n - m + 1):
                    if prefix[i + m] - prefix[i] < q_joined_len:
                        continue
                    win = "".join(norm[i : i + m])
                    if q_joined in win:
                        matches.append((i, i + m))
                        if len(matches) >= target_count:
                            break

        # 3. Pruned fuzzy SequenceMatcher fallback
        if not matches and n >= 1 and min_fuzzy <= 1.0:
            q_str = " ".join(q_tokens)
            q_len = len(q_str)
            norm = self._norm
            prefix = self._len_prefix
            win_lo = max(1, m - 1)
            win_hi = min(n, m + 2)
            matcher = difflib.SequenceMatcher(None, "", q_str)

            best_score = 0.0
            best_rng: Optional[Tuple[int, int]] = None

            def _len_bounds(threshold: float) -> Tuple[int, int]:
                if threshold <= 0.0:
                    return 0, 1 << 60
                if threshold >= 1.0:
                    return q_len, q_len
                lo = math.ceil((q_len * threshold) / (2.0 - threshold) - 1e-12)
                hi = math.floor((q_len * (2.0 - threshold)) / threshold + 1e-12)
                return lo, hi

            min_cand_len, max_cand_len = _len_bounds(min_fuzzy)

            def _eval_window(start: int, wlen: int) -> None:
                nonlocal best_score, best_rng, min_cand_len, max_cand_len
                cand_len = prefix[start + wlen] - prefix[start] + wlen - 1
                if cand_len < min_cand_len or cand_len > max_cand_len:
                    return
                cand = " ".join(norm[start : start + wlen])
                matcher.set_seq1(cand)
                if best_rng is None:
                    if matcher.quick_ratio() < min_fuzzy:
                        return
                else:
                    if matcher.quick_ratio() <= best_score:
                        return
                score = matcher.ratio()
                if best_rng is None:
                    if score >= min_fuzzy:
                        best_score = score
                        best_rng = (start, start + wlen)
                        min_cand_len, max_cand_len = _len_bounds(best_score)
                elif score > best_score:
                    best_score = score
                    best_rng = (start, start + wlen)
                    min_cand_len, max_cand_len = _len_bounds(best_score)

            # Collect candidate start positions from exact token and 3-gram postings
            pos_hits: Dict[int, int] = {}
            has_trigrams = False
            tok_pos = self._tok_pos
            trigram_pos = self._trigram_pos
            for tok in q_tokens:
                exact_posts = tok_pos.get(tok)
                if exact_posts:
                    for p in exact_posts:
                        pos_hits[p] = pos_hits.get(p, 0) + 3
                if len(tok) >= 3:
                    has_trigrams = True
                    seen_grams = set()
                    for j in range(len(tok) - 2):
                        gram = tok[j : j + 3]
                        if gram in seen_grams:
                            continue
                        seen_grams.add(gram)
                        gram_posts = trigram_pos.get(gram)
                        if gram_posts:
                            for p in gram_posts:
                                pos_hits[p] = pos_hits.get(p, 0) + 1

            start_hits: Dict[int, int] = {}
            if pos_hits:
                max_valid_start = n - win_lo
                for p, weight in pos_hits.items():
                    s_lo = p - win_hi + 1
                    if s_lo < 0:
                        s_lo = 0
                    s_hi = p if p <= max_valid_start else max_valid_start
                    for s in range(s_lo, s_hi + 1):
                        start_hits[s] = start_hits.get(s, 0) + weight

                ranked_starts = sorted(start_hits, key=lambda s: (-start_hits[s], s))
                for start in ranked_starts:
                    max_w = n - start
                    if max_w > win_hi:
                        max_w = win_hi
                    for wlen in range(win_lo, max_w + 1):
                        _eval_window(start, wlen)

            # Fallback to a length- and quick_ratio-pruned scan if query has no 3-grams
            # or indexed candidates yielded no match above min_fuzzy.
            if best_rng is None or not has_trigrams:
                for wlen in range(win_lo, win_hi + 1):
                    for start in range(0, n - wlen + 1):
                        if start in start_hits:
                            continue
                        _eval_window(start, wlen)

            if best_rng is not None and best_score >= min_fuzzy:
                matches.append(best_rng)

        if not matches:
            raise KeyError(f"Phrase {phrase!r} not found in document TextSpanIndex ({n} words indexed)")

        idx = max(0, min(len(matches) - 1, int(occurrence) - 1))
        i0, i1 = matches[idx]
        return _merge_line_rects(self.spans[i0:i1])


def _load_pil_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_browser_chrome(
    stage_w: int,
    url_label: str = "https://example.com",
    chrome_h: int = 56,
) -> np.ndarray:
    """Render a crisp macOS-style browser chrome bar (BGRA uint8, shape ``(chrome_h, stage_w, 4)``)."""
    img = Image.new("RGBA", (stage_w, chrome_h), (236, 237, 240, 255))
    draw = ImageDraw.Draw(img)

    # Bottom subtle divider
    draw.line([(0, chrome_h - 1), (stage_w, chrome_h - 1)], fill=(208, 210, 216, 255), width=2)

    # Traffic-light dots
    cy = chrome_h // 2
    for idx, col in enumerate(((255, 95, 86, 255), (255, 189, 46, 255), (39, 201, 63, 255))):
        cx = 26 + idx * 22
        draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=col)

    # Rounded URL pill
    pill_x0 = 108
    pill_x1 = max(pill_x0 + 180, stage_w - 42)
    pill_y0 = 10
    pill_y1 = chrome_h - 10
    draw.rounded_rectangle((pill_x0, pill_y0, pill_x1, pill_y1), radius=10, fill=(255, 255, 255, 255), outline=(212, 215, 222, 255), width=1)

    font = _load_pil_font(17, bold=False)
    disp_url = url_label if len(url_label) <= 78 else url_label[:75] + "..."
    draw.text((pill_x0 + 18, cy - 10), disp_url, fill=(65, 72, 86, 255), font=font)

    rgba = np.asarray(img, dtype=np.uint8)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    return bgra


def _make_paper(w: int, h: int, ruled: bool = True, seed: int = 42, ref_h: int = 1080) -> np.ndarray:
    scale = ref_h / 1080.0
    step = max(24, int(round(52 * scale)))
    top_m = max(24, int(round(72 * scale)))
    if native_available():
        return create_notebook_paper_native(w, h, ruled=ruled, seed=seed, margin_x=18, rule_spacing=step, top_margin=top_m)
    _, buf = create_notebook_paper_surface(w, h, ruled=ruled, seed=seed, margin_x=18, rule_spacing=step, top_margin=top_m)
    return buf


def compose_split_stage_16x9(
    doc_bgra: np.ndarray,
    url_label: str = "https://example.com",
    width: int = 1920,
    stage_w: int = 1260,
    chrome_h: int = 56,
    ruled_margin: bool = True,
    seed: int = 42,
    max_stage_height: int = MAX_STAGE_HEIGHT,
) -> Tuple[np.ndarray, int]:
    """Compose a ``(total_H, width, 4)`` BGRA split-stage buffer (left browser + right rag-paper margin)."""
    if max_stage_height <= 0:
        raise ValueError(f"max_stage_height must be positive, got {max_stage_height}")
    dh, dw = doc_bgra.shape[:2]
    if dw <= 0 or dh <= 0:
        raise ValueError(f"Document image must have positive dimensions, got {dw}x{dh}")
    if dw != stage_w:
        new_h = max(1, int(round(dh * (stage_w / float(dw)))))
        if new_h > max_stage_height:
            raise ValueError(
                f"Scaled document height ({new_h}px) exceeds max_stage_height ({max_stage_height}px)"
            )
        doc_bgra = cv2.resize(doc_bgra, (stage_w, new_h), interpolation=cv2.INTER_AREA)
        dh = new_h

    if dh > max_stage_height:
        raise ValueError(
            f"Document height ({dh}px) exceeds max_stage_height ({max_stage_height}px)"
        )
    total_h = max(1080, dh + chrome_h)
    margin_w = max(120, width - stage_w)
    full = np.full((total_h, width, 4), 255, dtype=np.uint8)

    # Right sketching margin in warm rag paper
    margin_paper = _make_paper(margin_w, total_h, ruled=ruled_margin, seed=seed, ref_h=1080)
    full[:, stage_w : stage_w + margin_w, :] = margin_paper

    # Left document stage + browser chrome bar
    chrome = draw_browser_chrome(stage_w, url_label=url_label, chrome_h=chrome_h)
    full[:chrome_h, :stage_w, :] = chrome
    full[chrome_h : chrome_h + dh, :stage_w, :] = doc_bgra

    # Soft vertical seam shadow between browser stage and rag-paper margin
    for k in range(12):
        fac = 1.0 - 0.13 * (1.0 - k / 12.0) ** 2
        col_x = stage_w + k
        if col_x < width:
            full[:, col_x, :3] = (full[:, col_x, :3].astype(np.float32) * fac).astype(np.uint8)
    full[:, stage_w - 1, :3] = (full[:, stage_w - 1, :3].astype(np.float32) * 0.78).astype(np.uint8)

    return full, chrome_h


def build_torn_paper_pad_9x16(
    width: int = 1080,
    pad_h: int = 730,
    ruled: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build bottom 38% ``(pad_h, width, 4)`` rag-paper Roast Pad with a jagged torn top edge + alpha mask."""
    paper = _make_paper(width, pad_h, ruled=ruled, seed=seed, ref_h=1080)
    mask = np.zeros((pad_h, width), dtype=np.uint8)
    edge_y = np.zeros(width, dtype=np.int32)
    for x in range(width):
        jag = (
            _hash_noise(x * 0.08, seed) * 9.0
            + _hash_noise(x * 0.25, seed + 7) * 4.0
            + np.sin(x * 0.025 + seed) * 4.5
        )
        ey = int(round(18 + jag))
        ey = max(4, min(38, ey))
        edge_y[x] = ey
        mask[ey:, x] = 255

    # Subtle paper-fiber highlight along the torn lip
    for x in range(width):
        ey = edge_y[x]
        if ey + 2 < pad_h:
            paper[ey : ey + 2, x, :3] = np.minimum(255, paper[ey : ey + 2, x, :3].astype(np.int32) + 14).astype(np.uint8)
    return paper, mask


class _SimpleHTMLBlocks(HTMLParser):
    """Lightweight HTML text-block extractor used only as fallback when Playwright is unavailable."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks: List[Tuple[str, str]] = []
        self._cur_tag = "p"
        self._buf: List[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip += 1
            return
        if t in ("h1", "h2", "h3", "p", "li", "blockquote", "div"):
            self._flush()
            self._cur_tag = t

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip = max(0, self._skip - 1)
            return
        if t in ("h1", "h2", "h3", "p", "li", "blockquote"):
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip > 0:
            return
        self._buf.append(data)

    def _flush(self) -> None:
        txt = " ".join("".join(self._buf).split())
        self._buf.clear()
        if txt:
            self.blocks.append((self._cur_tag, txt))


def _fallback_render_html_pil(html: str, stage_w: int) -> Tuple[np.ndarray, TextSpanIndex]:
    """Pure-Python PIL HTML renderer + exact word bounding-box extractor (fallback if Playwright absent)."""
    parser = _SimpleHTMLBlocks()
    parser.feed(html)
    parser._flush()
    blocks = parser.blocks or [("p", "Empty document")]

    pad_x = 56
    max_w = stage_w - 2 * pad_x
    cur_y = 48.0
    spans: List[TextSpan] = []
    draw_ops: List[Tuple[str, float, float, Any, Tuple[int, int, int, int]]] = []

    for tag, text in blocks:
        if tag == "h1":
            fsize, bold, col, gap_after = 40, True, (18, 22, 32, 255), 26.0
        elif tag == "h2":
            fsize, bold, col, gap_after = 30, True, (24, 34, 52, 255), 20.0
        elif tag == "h3":
            fsize, bold, col, gap_after = 24, True, (40, 52, 72, 255), 16.0
        elif tag == "blockquote":
            fsize, bold, col, gap_after = 22, False, (55, 65, 85, 255), 20.0
        else:
            fsize, bold, col, gap_after = 21, False, (36, 42, 54, 255), 18.0

        font = _load_pil_font(fsize, bold=bold)
        tmp_img = Image.new("RGBA", (10, 10))
        tmp_draw = ImageDraw.Draw(tmp_img)
        line_h = fsize * 1.48
        words = text.split()
        cx = float(pad_x)
        for w in words:
            bb = tmp_draw.textbbox((0, 0), w, font=font)
            ww = float(bb[2] - bb[0])
            wh = float(max(fsize, bb[3] - bb[1]))
            sp_w = float(tmp_draw.textlength(" ", font=font))
            if cx > pad_x and cx + ww > pad_x + max_w:
                cx = float(pad_x)
                cur_y += line_h
            spans.append(TextSpan(w, cx, cur_y, cx + ww, cur_y + wh))
            draw_ops.append((w, cx, cur_y, font, col))
            cx += ww + sp_w
        cur_y += line_h + gap_after

    total_h = max(1080, int(cur_y + 80))
    img = Image.new("RGBA", (stage_w, total_h), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img)
    for word, wx, wy, font, col in draw_ops:
        draw.text((wx, wy), word, fill=col, font=font)

    bgra = cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)
    return bgra, TextSpanIndex(spans)


_PLAYWRIGHT_WORD_RECTS_JS = """
() => {
  const spans = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const range = document.createRange();
  let node;
  while ((node = walker.nextNode())) {
    const parent = node.parentElement;
    if (!parent) continue;
    const style = window.getComputedStyle(parent);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) === 0) continue;
    const tag = parent.tagName.toLowerCase();
    if (tag === 'script' || tag === 'style' || tag === 'noscript') continue;
    const text = node.nodeValue || '';
    const re = /\\S+/g;
    let m;
    while ((m = re.exec(text)) !== null) {
      range.setStart(node, m.index);
      range.setEnd(node, m.index + m[0].length);
      const rects = range.getClientRects();
      for (const r of rects) {
        if (r.width >= 2 && r.height >= 4) {
          spans.push({
            text: m[0],
            x0: r.left + window.scrollX,
            y0: r.top + window.scrollY,
            x1: r.right + window.scrollX,
            y1: r.bottom + window.scrollY
          });
          break;
        }
      }
    }
  }
  return spans;
}
"""


_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_MAX_REDIRECTS = 10
_DNS_CACHE_TTL_S: float = 10.0
_DNS_VALIDATION_CACHE: contextvars.ContextVar[Optional[Dict[Tuple[str, int], float]]] = (
    contextvars.ContextVar("inkflow_dns_validation_cache", default=None)
)


def _is_globally_routable_ip(ip: Union[ipaddress.IPv4Address, ipaddress.IPv6Address]) -> bool:
    """Return True only if ``ip`` is a globally routable unicast address."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_globally_routable_ip(ip.ipv4_mapped)
        if ip.sixtofour is not None and not _is_globally_routable_ip(ip.sixtofour):
            return False
    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def validate_url(url: str, *, allow_private_network: bool = False) -> str:
    """Validate that ``url`` uses ``http``/``https`` and resolves only to globally routable IPs.

    Raises ``ValueError`` for disallowed schemes (e.g. ``file://``, ``data:``, ``javascript:``),
    missing hostnames, unresolvable hosts, or any loopback/private/link-local/multicast/reserved IP.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string")
    cleaned = url.strip()
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_URL_SCHEMES:
        raise ValueError(f"Unsupported URL scheme {parsed.scheme!r}; only http and https are allowed")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"URL is missing a hostname: {cleaned!r}")

    # Validate port syntax/range if explicitly supplied
    port = parsed.port or (443 if scheme == "https" else 80)

    if allow_private_network:
        return cleaned

    host_no_zone = hostname.split("%", 1)[0]
    try:
        literal_ip = ipaddress.ip_address(host_no_zone)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if not _is_globally_routable_ip(literal_ip):
            raise ValueError(f"URL target IP {literal_ip} is not globally routable")
        return cleaned

    dns_cache = _DNS_VALIDATION_CACHE.get()
    cache_key = (host_no_zone.lower(), port)
    if dns_cache is not None:
        expires_at = dns_cache.get(cache_key)
        if expires_at is not None:
            if time.monotonic() < expires_at:
                return cleaned
            dns_cache.pop(cache_key, None)

    try:
        addrinfo = socket.getaddrinfo(host_no_zone, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Unable to resolve hostname {hostname!r}: {exc}") from exc

    if not addrinfo:
        raise ValueError(f"Hostname {hostname!r} resolved to no addresses")

    for _family, _socktype, _proto, _canonname, sockaddr in addrinfo:
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        resolved_ip = ipaddress.ip_address(raw_ip)
        if not _is_globally_routable_ip(resolved_ip):
            raise ValueError(
                f"Hostname {hostname!r} resolved to non-global IP address {resolved_ip}"
            )

    if dns_cache is not None:
        dns_cache[cache_key] = time.monotonic() + _DNS_CACHE_TTL_S

    return cleaned


def _render_via_playwright(
    *,
    url: Optional[str] = None,
    html: Optional[str] = None,
    stage_w: int = 1260,
    max_height: int = 4200,
    timeout_ms: int = 25000,
    allow_network: bool = True,
    allow_javascript: bool = True,
    allow_private_network: bool = False,
) -> Tuple[np.ndarray, TextSpanIndex]:
    dns_cache: Dict[Tuple[str, int], float] = {}
    cache_token = _DNS_VALIDATION_CACHE.set(dns_cache)
    try:
        if url is not None:
            url = validate_url(url, allow_private_network=allow_private_network)

        from playwright.sync_api import sync_playwright

        blocked_nav_error: Optional[ValueError] = None

        with sync_playwright() as p:
            launch_kwargs: dict[str, Any] = {"headless": True}
            for exe in ("/usr/bin/chromium", "/usr/bin/google-chrome", "/usr/bin/chromium-browser"):
                if Path(exe).exists():
                    launch_kwargs["executable_path"] = exe
                    break
            browser = p.chromium.launch(**launch_kwargs)
            try:
                page = browser.new_page(
                    viewport={"width": stage_w, "height": 1080},
                    device_scale_factor=1,
                    java_script_enabled=allow_javascript,
                )

                def _record_nav_block(route: Any, err: ValueError) -> None:
                    nonlocal blocked_nav_error
                    if (
                        blocked_nav_error is None
                        and route.request.is_navigation_request()
                        and route.request.frame == page.main_frame
                    ):
                        blocked_nav_error = err

                def _handle_route(route: Any) -> None:
                    route_cache_token = _DNS_VALIDATION_CACHE.set(dns_cache)
                    try:
                        req_url = route.request.url
                        req_scheme = urlsplit(req_url).scheme.lower()

                        if not allow_network:
                            if req_url == "about:blank" or (
                                req_scheme == "data" and not route.request.is_navigation_request()
                            ):
                                route.continue_()
                            else:
                                _record_nav_block(
                                    route,
                                    ValueError(f"Outbound network request blocked in offline mode: {req_url!r}"),
                                )
                                route.abort("blockedbyclient")
                            return

                        if req_url == "about:blank" or (
                            req_scheme == "data" and not route.request.is_navigation_request()
                        ):
                            route.continue_()
                            return

                        cur_url = req_url
                        cur_method = route.request.method
                        for hop in range(_MAX_REDIRECTS + 1):
                            try:
                                cur_url = validate_url(cur_url, allow_private_network=allow_private_network)
                            except ValueError as exc:
                                _record_nav_block(route, exc)
                                route.abort("blockedbyclient")
                                return

                            try:
                                if hop == 0:
                                    resp = route.fetch(max_redirects=0, timeout=timeout_ms)
                                else:
                                    fetch_kwargs: dict[str, Any] = {
                                        "url": cur_url,
                                        "method": cur_method,
                                        "max_redirects": 0,
                                        "timeout": timeout_ms,
                                    }
                                    if cur_method == "GET":
                                        fetch_kwargs["post_data"] = None
                                    resp = route.fetch(**fetch_kwargs)
                            except Exception:
                                route.abort("failed")
                                return

                            location = resp.headers.get("location")
                            if 300 <= resp.status < 400 and location:
                                next_url = urljoin(cur_url, location)
                                if resp.status in (301, 302, 303) and cur_method == "POST":
                                    cur_method = "GET"
                                resp.dispose()
                                cur_url = next_url
                                continue

                            route.fulfill(response=resp)
                            return

                        _record_nav_block(
                            route,
                            ValueError(f"Too many redirects while loading {req_url!r}"),
                        )
                        route.abort("blockedbyclient")
                    finally:
                        _DNS_VALIDATION_CACHE.reset(route_cache_token)

                page.route("**/*", _handle_route)

                if url is not None:
                    try:
                        page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                    except Exception as exc:
                        if blocked_nav_error is not None:
                            raise blocked_nav_error from exc
                        raise
                    page.wait_for_timeout(1200)
                    if blocked_nav_error is not None:
                        raise blocked_nav_error
                else:
                    assert html is not None
                    page.set_content(html, wait_until="load")
                    page.wait_for_timeout(200)

                raw_spans = page.evaluate(_PLAYWRIGHT_WORD_RECTS_JS)
                png_bytes = page.screenshot(full_page=True, type="png")
            finally:
                browser.close()
    finally:
        dns_cache.clear()
        _DNS_VALIDATION_CACHE.reset(cache_token)

    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode Playwright screenshot")
    if bgr.shape[0] > max_height:
        bgr = bgr[:max_height, :, :]
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    spans = [
        TextSpan(str(d["text"]), float(d["x0"]), float(d["y0"]), float(d["x1"]), float(d["y1"]))
        for d in raw_spans
        if float(d["y0"]) < bgra.shape[0]
    ]
    return bgra, TextSpanIndex(spans)


def ingest_html(
    html: str,
    stage_w: int = 1260,
    max_height: int = 4200,
    use_browser: bool = True,
    *,
    allow_network: bool = False,
    allow_javascript: bool = False,
    allow_private_network: bool = False,
) -> Tuple[np.ndarray, TextSpanIndex]:
    """Render an HTML string to a BGRA stage buffer + ``TextSpanIndex``."""
    if use_browser:
        try:
            return _render_via_playwright(
                html=html,
                stage_w=stage_w,
                max_height=max_height,
                allow_network=allow_network,
                allow_javascript=allow_javascript,
                allow_private_network=allow_private_network,
            )
        except Exception:
            pass
    return _fallback_render_html_pil(html, stage_w=stage_w)


def ingest_url(
    url: str,
    stage_w: int = 1260,
    max_height: int = 4200,
    timeout_ms: int = 25000,
    *,
    allow_javascript: bool = True,
    allow_private_network: bool = False,
) -> Tuple[np.ndarray, TextSpanIndex]:
    """Fetch and render a live URL via headless Chromium to a BGRA stage buffer + ``TextSpanIndex``."""
    return _render_via_playwright(
        url=url,
        stage_w=stage_w,
        max_height=max_height,
        timeout_ms=timeout_ms,
        allow_network=True,
        allow_javascript=allow_javascript,
        allow_private_network=allow_private_network,
    )


def ingest_pdf(
    pdf_path: Union[str, Path],
    stage_w: int = 1260,
    pages: Optional[Sequence[int]] = None,
    page_gap: int = 20,
    max_pages: int = MAX_PDF_PAGES,
    max_total_height: int = MAX_PDF_TOTAL_HEIGHT,
    max_render_scale: float = MAX_PDF_RENDER_SCALE,
) -> Tuple[np.ndarray, TextSpanIndex]:
    """Render PDF pages via ``pypdfium2`` and extract word bounding boxes from the PDF text layer."""
    if stage_w <= 0:
        raise ValueError(f"stage_w must be positive, got {stage_w}")
    if page_gap < 0:
        raise ValueError(f"page_gap must be non-negative, got {page_gap}")
    if max_pages <= 0:
        raise ValueError(f"max_pages must be positive, got {max_pages}")
    if max_total_height <= 0:
        raise ValueError(f"max_total_height must be positive, got {max_total_height}")
    if not math.isfinite(max_render_scale) or max_render_scale <= 0.0:
        raise ValueError(f"max_render_scale must be a positive finite number, got {max_render_scale}")

    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        n_pages = len(doc)
        indices = list(pages) if pages is not None else list(range(n_pages))
        valid_indices = [p_idx for p_idx in indices if 0 <= p_idx < n_pages]

        if len(valid_indices) > max_pages:
            raise ValueError(
                f"PDF page count ({len(valid_indices)}) exceeds max_pages ({max_pages})"
            )
        if not valid_indices:
            raise ValueError(f"No valid pages rendered from {pdf_path}")

        # Pre-flight validation: inspect all page sizes, render scales, and cumulative height
        # BEFORE calling page.render() or allocating any bitmap buffers.
        page_specs: List[Tuple[int, float, float, float]] = []
        est_total_h = 0
        for idx_pos, p_idx in enumerate(valid_indices):
            page = doc[p_idx]
            pw, ph = page.get_size()
            pw_f = float(pw)
            ph_f = float(ph)
            if not (math.isfinite(pw_f) and math.isfinite(ph_f)) or pw_f <= 0.0 or ph_f <= 0.0:
                raise ValueError(f"PDF page {p_idx} has invalid dimensions ({pw_f}x{ph_f})")
            scale = stage_w / pw_f
            if not math.isfinite(scale) or scale > max_render_scale:
                raise ValueError(
                    f"PDF page {p_idx} render scale ({scale:.2f}x) exceeds max_render_scale ({max_render_scale:.2f}x)"
                )
            est_h = max(1, int(round(ph_f * scale)))
            est_total_h += est_h + (page_gap if idx_pos > 0 else 0)
            if est_total_h > max_total_height:
                raise ValueError(
                    f"PDF cumulative height ({est_total_h}px) exceeds max_total_height ({max_total_height}px)"
                )
            page_specs.append((p_idx, pw_f, ph_f, scale))

        rendered: List[np.ndarray] = []
        all_spans: List[TextSpan] = []
        cur_y = 0.0
        actual_total_h = 0

        for idx_pos, (p_idx, _pw, ph, scale) in enumerate(page_specs):
            page = doc[p_idx]
            pil_img = page.render(scale=scale).to_pil().convert("RGBA")
            if pil_img.width != stage_w:
                new_h = max(1, int(round(pil_img.height * (stage_w / float(pil_img.width)))))
                projected_h = actual_total_h + new_h + (page_gap if idx_pos > 0 else 0)
                if projected_h > max_total_height:
                    raise ValueError(
                        f"PDF rendered height ({projected_h}px) exceeds max_total_height ({max_total_height}px)"
                    )
                pil_img = pil_img.resize((stage_w, new_h), Image.Resampling.LANCZOS)
            bgra = cv2.cvtColor(np.asarray(pil_img, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)
            img_h = bgra.shape[0]
            actual_total_h += img_h + (page_gap if idx_pos > 0 else 0)
            if actual_total_h > max_total_height:
                raise ValueError(
                    f"PDF cumulative rendered height ({actual_total_h}px) exceeds max_total_height ({max_total_height}px)"
                )

            # Extract word bounding boxes from PDF textpage
            try:
                tp = page.get_textpage()
                full_txt = tp.get_text_range()
                n_chars = len(full_txt)
                word_chars: List[str] = []
                w_x0, w_y0, w_x1, w_y1 = 1e9, 1e9, -1e9, -1e9
                for ci in range(n_chars):
                    ch = full_txt[ci]
                    if ch.isspace():
                        if word_chars and w_x1 > w_x0:
                            all_spans.append(TextSpan("".join(word_chars), w_x0, cur_y + w_y0, w_x1, cur_y + w_y1))
                        word_chars.clear()
                        w_x0, w_y0, w_x1, w_y1 = 1e9, 1e9, -1e9, -1e9
                        continue
                    try:
                        l, b, r, t = tp.get_charbox(ci)
                        px0 = l * scale
                        px1 = r * scale
                        py0 = (ph - t) * scale
                        py1 = (ph - b) * scale
                        w_x0 = min(w_x0, px0)
                        w_y0 = min(w_y0, py0)
                        w_x1 = max(w_x1, px1)
                        w_y1 = max(w_y1, py1)
                    except Exception:
                        pass
                    word_chars.append(ch)
                if word_chars and w_x1 > w_x0:
                    all_spans.append(TextSpan("".join(word_chars), w_x0, cur_y + w_y0, w_x1, cur_y + w_y1))
            except Exception:
                pass

            rendered.append(bgra)
            cur_y += img_h + page_gap

        total_h = sum(r.shape[0] for r in rendered) + page_gap * max(0, len(rendered) - 1)
        if total_h > max_total_height:
            raise ValueError(
                f"PDF total height ({total_h}px) exceeds max_total_height ({max_total_height}px)"
            )
        out = np.full((total_h, stage_w, 4), 232, dtype=np.uint8)
        out[:, :, 3] = 255
        y = 0
        for r in rendered:
            h = r.shape[0]
            out[y : y + h, :, :] = r
            y += h + page_gap
        return out, TextSpanIndex(all_spans)
    finally:
        if hasattr(doc, "close"):
            doc.close()


def _validate_image_dimensions(
    w: int,
    h: int,
    stage_w: int,
    max_height: int,
    max_pixels: int,
) -> int:
    if w <= 0 or h <= 0:
        raise ValueError(f"Image must have positive dimensions, got {w}x{h}")
    src_pixels = w * h
    if src_pixels > max_pixels:
        raise ValueError(
            f"Image pixel count ({w}x{h} = {src_pixels:,}) exceeds max_pixels ({max_pixels:,})"
        )
    scale = stage_w / float(w)
    new_h = max(1, int(round(h * scale)))
    if new_h > max_height:
        raise ValueError(
            f"Scaled image height ({new_h}px from {w}x{h} to width {stage_w}px) exceeds max_height ({max_height}px)"
        )
    dst_pixels = stage_w * new_h
    if dst_pixels > max_pixels:
        raise ValueError(
            f"Scaled image pixel count ({stage_w}x{new_h} = {dst_pixels:,}) exceeds max_pixels ({max_pixels:,})"
        )
    return new_h


def ingest_image(
    img_path: Union[str, Path],
    stage_w: int = 1260,
    ocr: bool = True,
    max_height: int = MAX_STAGE_HEIGHT,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Tuple[np.ndarray, TextSpanIndex]:
    """Load a PNG/JPG screenshot, scale to ``stage_w``, and optionally OCR word boxes."""
    if stage_w <= 0:
        raise ValueError(f"stage_w must be positive, got {stage_w}")
    if max_height <= 0:
        raise ValueError(f"max_height must be positive, got {max_height}")
    if max_pixels <= 0:
        raise ValueError(f"max_pixels must be positive, got {max_pixels}")

    path = Path(img_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    # Inspect header dimensions lazily via Pillow before full decoding / OpenCV allocation.
    try:
        with Image.open(path) as im:
            hdr_w, hdr_h = im.size
        _validate_image_dimensions(hdr_w, hdr_h, stage_w, max_height, max_pixels)
    except Image.DecompressionBombError as exc:
        raise ValueError(
            f"Image pixel count exceeds safety limit (max_pixels={max_pixels:,})"
        ) from exc
    except ValueError:
        raise
    except Exception:
        # Fall through to cv2.imread for any format Pillow cannot inspect.
        pass

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    h, w = bgr.shape[:2]
    new_h = _validate_image_dimensions(w, h, stage_w, max_height, max_pixels)
    resized = cv2.resize(bgr, (stage_w, new_h), interpolation=cv2.INTER_AREA)
    bgra = cv2.cvtColor(resized, cv2.COLOR_BGR2BGRA)

    spans: List[TextSpan] = []
    if ocr:
        try:
            import pytesseract

            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            data = pytesseract.image_to_data(Image.fromarray(rgb), output_type=pytesseract.Output.DICT)
            for i, txt in enumerate(data["text"]):
                if txt and txt.strip():
                    x0 = float(data["left"][i])
                    y0 = float(data["top"][i])
                    x1 = x0 + float(data["width"][i])
                    y1 = y0 + float(data["height"][i])
                    spans.append(TextSpan(txt.strip(), x0, y0, x1, y1))
        except Exception:
            pass
    return bgra, TextSpanIndex(spans)
