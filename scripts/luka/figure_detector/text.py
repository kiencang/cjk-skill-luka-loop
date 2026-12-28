"""Phase 1 — page text analysis: caption classification, dict-block splitting, `analyze_page()`."""

from __future__ import annotations

import math
import re
import time
import unicodedata
from collections.abc import Callable

from .geometry import (
    _horiz_overlap,
    _vert_overlap,
)
from .model import (
    _COMMA_PROSE_AFTER_NUM_RE,
    _FIG_CAPTION_RE,
    _INLINE_REF_AFTER_NUM_RE,
    _LEAD_TRIM_RE,
    _PLURAL_CAPTION_NOUN_RE,
    _PLURAL_PROSE_AFTER_NUM_RE,
    _PROSE_AFTER_NUM_RE,
    _SUBPANEL_LABEL_RE,
    _TAB_CAPTION_RE,
    AUTO_PROFILE,
    DEFAULT_CONFIG,
    DetectorConfig,
    LanguageProfile,
    PageContext,
    TextBlock,
    _ensure_pymupdf,
    pymupdf,
)


def _clean_text(text: str) -> str:
    """Collapse internal newlines/whitespace and normalize common PDF ligatures."""
    return (
        " ".join(text.strip().split())
        .replace("ﬁ", "fi")
        .replace("ﬂ", "fl")
        .replace("ﬀ", "ff")
        .replace("ﬃ", "ffi")
        .replace("ﬄ", "ffl")
    )


def _is_prose_after_label(cleaned: str, label_end: int, profile: LanguageProfile = AUTO_PROFILE) -> bool:
    """Return True when lowercase running prose (never capitalized caption titles) follows a label."""
    tail = cleaned[label_end:]
    if tail == "." or _INLINE_REF_AFTER_NUM_RE.match(tail):
        return True
    if _PROSE_AFTER_NUM_RE.match(tail) or _COMMA_PROSE_AFTER_NUM_RE.match(tail):
        return True
    if profile.prose_after_en_label_rx.match(tail):
        return True
    return bool(
        _PLURAL_CAPTION_NOUN_RE.match(cleaned) and _PLURAL_PROSE_AFTER_NUM_RE.match(tail)
    )


# List-of-Figures / TOC entry ending with 4+ leader dots (ASCII or CJK middle dots) and a page number.
_TOC_LEADER_LINE_RE = re.compile(r"(?:[.·・⋯•]\s*){4,}(?:\d+|[ivxlcdmIVXLCDM]+)$")
_EQUATION_NUMBER_RE = re.compile(r"^\(\d+(?:\.\d+)*[a-z]?\)$")
_CAPTION_NUM_EXTRACT_RE = re.compile(r"([A-Z]\.?\d+(?:[.\-‐‑－–—−]\d+)*|\d+(?:[.\-‐‑－–—−]\d+)*|[IVXLCDM]+)")
_CAPTION_DASH_RE = re.compile(r"[‐‑－–—−·・]")


def _caption_script_and_num(text: str, profile: LanguageProfile = AUTO_PROFILE) -> tuple[str, str, str] | None:
    """Return `(kind, script, norm_num)` for a caption header, e.g. `('fig_caption', 'cjk', '1-2')`."""
    collapsed = unicodedata.normalize("NFKC", _clean_text(text))
    if not collapsed:
        return None
    cleaned = _LEAD_TRIM_RE.sub("", collapsed)
    for kind, rx in (("fig_caption", _FIG_CAPTION_RE), ("tab_caption", _TAB_CAPTION_RE)):
        m = rx.match(cleaned)
        if m and not _is_prose_after_label(cleaned, m.end(), profile):
            nm = _CAPTION_NUM_EXTRACT_RE.search(m.group(0))
            if nm:
                return (kind, "en", _CAPTION_DASH_RE.sub("-", nm.group(1)).upper())
    for kind, rxs in (("fig_caption", profile.fig_caption_rxs), ("tab_caption", profile.tab_caption_rxs)):
        for rx in rxs:
            m = rx.match(cleaned)
            if m and (
                (kind == "fig_caption" and m.group(0).endswith((":", "：")))
                or not profile.prose_after_cjk_num_rx.match(cleaned[m.end() :])
            ):
                nm = _CAPTION_NUM_EXTRACT_RE.search(m.group(0))
                if nm:
                    return (kind, "cjk", _CAPTION_DASH_RE.sub("-", nm.group(1)).upper())
    return None


def _is_bilingual_partner_caption(first_text: str, second_text: str, profile: LanguageProfile = AUTO_PROFILE) -> bool:
    """True when `second_text` is the English translation caption matching `first_text`'s CJK caption number."""
    a = _caption_script_and_num(first_text, profile)
    b = _caption_script_and_num(second_text, profile)
    return bool(a and b and a[0] == b[0] and a[1] == "cjk" and b[1] == "en" and a[2] == b[2])


def _classify_text_block(text: str, profile: LanguageProfile = AUTO_PROFILE) -> str:
    """Classify a text block as figure caption, table caption, or regular text using `profile`."""
    collapsed = unicodedata.normalize("NFKC", _clean_text(text))
    if not collapsed:
        return "text"
    if _TOC_LEADER_LINE_RE.search(collapsed):
        return "text"
    cleaned = _LEAD_TRIM_RE.sub("", collapsed)
    fig_m = _FIG_CAPTION_RE.match(cleaned)
    if fig_m and not _is_prose_after_label(cleaned, fig_m.end(), profile):
        return "fig_caption"
    tab_m = _TAB_CAPTION_RE.match(cleaned)
    if tab_m and not _is_prose_after_label(cleaned, tab_m.end(), profile):
        return "tab_caption"
    for rx in profile.fig_caption_rxs:
        m = rx.match(cleaned)
        if m and (
            m.group(0).endswith((":", "："))
            or not profile.prose_after_cjk_num_rx.match(cleaned[m.end() :])
        ):
            return "fig_caption"
    for rx in profile.tab_caption_rxs:
        m = rx.match(cleaned)
        if m and not profile.prose_after_cjk_num_rx.match(cleaned[m.end() :]):
            return "tab_caption"
    return "text"


def _is_bare_caption_label(text: str, profile: LanguageProfile = AUTO_PROFILE) -> bool:
    """Return True when `text` contains only a caption prefix/number (e.g. `圖3-2`, `Figure 1:`) and no title."""
    collapsed = unicodedata.normalize("NFKC", _clean_text(text))
    if not collapsed:
        return False
    cleaned = _LEAD_TRIM_RE.sub("", collapsed)
    for rx in (_FIG_CAPTION_RE, _TAB_CAPTION_RE, *profile.fig_caption_rxs, *profile.tab_caption_rxs):
        m = rx.match(cleaned)
        if m and not cleaned[m.end() :].strip(" :：.．-–—|"):
            return True
    return False


def _is_non_caption_axis_line(
    text: str,
    profile: LanguageProfile = AUTO_PROFILE,
    *,
    cur_cap_sz: float = 0.0,
    line_sz: float = 0.0,
) -> bool:
    """True when a line below a caption is an adjacent chart axis tick, bare unit, or tiny `%` data label.

    Prevents figure captions sitting right above a plot from swallowing the top Y-axis tick (`80.0%`),
    bare unit (`%`, `(%)`), or smaller-font pie/bar data label (`イギリス 1.0%`), which would both pollute
    the caption text and block axis-label absorption on the chart.
    """
    cleaned = unicodedata.normalize("NFKC", _clean_text(text))
    if not cleaned:
        return False
    if cleaned in ("%", "(%)"):
        return True
    if cleaned.endswith("%"):
        if profile.tick_token_rx.match(cleaned):
            return True
        if profile.count_words(cleaned) <= 4 and (cur_cap_sz <= 0.0 or line_sz <= 0.0 or line_sz <= 0.85 * cur_cap_sz):
            return True
    if profile.tick_token_rx.match(cleaned) and not cleaned.endswith("."):
        # Avoid splitting a standalone 4-digit year unless it is visibly smaller than the caption font.
        if re.fullmatch(r"\d{4}", cleaned):
            return cur_cap_sz > 0.0 and line_sz > 0.0 and line_sz <= 0.85 * cur_cap_sz
        return True
    return False


def _split_dict_block(
    blk: dict, cfg: DetectorConfig = DEFAULT_CONFIG, profile: LanguageProfile = AUTO_PROFILE
) -> list[TextBlock]:
    """Split a PyMuPDF dict block across horizontal column jumps, mid-block captions, or chart ticks."""
    _ensure_pymupdf()
    raw_lines: list[tuple[pymupdf.Rect, str, float]] = []
    for ln in blk.get("lines", ()):
        spans = ln.get("spans", ())
        txt = "".join(s.get("text", "") for s in spans).strip()
        if not txt:
            continue
        r = pymupdf.Rect(ln["bbox"])
        if not r.is_empty:
            sz = max((float(s.get("size") or 0.0) for s in spans), default=0.0)
            raw_lines.append((r, txt, sz))

    if not raw_lines:
        return []

    groups: list[list[tuple[pymupdf.Rect, str, float]]] = []
    cur: list[tuple[pymupdf.Rect, str, float]] = []
    cur_rect: pymupdf.Rect | None = None

    for lr, ltxt, lsz in raw_lines:
        if not cur or cur_rect is None:
            cur = [(lr, ltxt, lsz)]
            cur_rect = pymupdf.Rect(lr)
            continue

        gap_x = max(cur_rect.x0, lr.x0) - min(cur_rect.x1, lr.x1)
        prev_r, prev_txt, _prev_sz = cur[-1]
        cur_text = "\n".join(t for _, t, _ in cur)
        cur_kind = _classify_text_block(cur_text, profile)
        line_kind = _classify_text_block(ltxt, profile)
        is_bilingual_partner = (
            cur_kind in ("fig_caption", "tab_caption")
            and line_kind == cur_kind
            and (lr.y0 - prev_r.y1) <= 18.0
            and _is_bilingual_partner_caption(cur[0][1], ltxt, profile)
        )
        caption_split = (
            line_kind in ("fig_caption", "tab_caption")
            and not is_bilingual_partner
            and (
                cur_kind == "text"
                or prev_txt.rstrip().endswith((".", "!", "?", "。", "！", "？"))
                or (lr.y0 - prev_r.y1) >= 4.0
            )
        )
        axis_tick_split = cur_kind in ("fig_caption", "tab_caption") and _is_non_caption_axis_line(
            ltxt, profile, cur_cap_sz=cur[0][2], line_sz=lsz
        )
        # Body prose right below a smaller-font caption (e.g. 9pt caption -> 10.6pt CJK paragraph) must not join it.
        prose_font_jump_split = (
            cur_kind in ("fig_caption", "tab_caption")
            and line_kind == "text"
            and cur[0][2] > 0.0
            and lsz >= 1.12 * cur[0][2]
            and profile.count_words(ltxt) >= 5
        )
        if gap_x >= cfg.col_split_gap_x or caption_split or axis_tick_split or prose_font_jump_split:
            groups.append(cur)
            cur = [(lr, ltxt, lsz)]
            cur_rect = pymupdf.Rect(lr)
        else:
            cur.append((lr, ltxt, lsz))
            cur_rect = cur_rect | lr

    if cur:
        groups.append(cur)

    result: list[TextBlock] = []
    for grp in groups:
        grp_rect = pymupdf.Rect(grp[0][0])
        for r, _, _ in grp[1:]:
            grp_rect = grp_rect | r
        joined = "\n".join(t for _, t, _ in grp)
        inside = [r for r, _, _ in raw_lines if (r & grp_rect).get_area() >= 0.5 * max(r.get_area(), 1e-6)]
        result.append(
            TextBlock(
                grp_rect,
                joined,
                _classify_text_block(joined, profile),
                word_count=profile.count_words(joined),
                rows=_count_visual_rows(inside) or 1,
            )
        )
    return result


def _count_visual_rows(rects: list[pymupdf.Rect]) -> int:
    """Count visual rows: PDF lines overlapping vertically (>= 40% of the shorter one) share a row.

    PyMuPDF splits ``−t [GeV²]`` into separate lines for the superscript and bracket; they sit
    on one baseline band and must count as one row, not four.
    """
    rows: list[tuple[float, float]] = []
    for r in sorted(rects, key=lambda r: r.y0):
        for k, (a, b) in enumerate(rows):
            if min(b, r.y1) - max(a, r.y0) >= 0.4 * min(b - a, r.height):
                rows[k] = (min(a, r.y0), max(b, r.y1))
                break
        else:
            rows.append((r.y0, r.y1))
    return len(rows)


def _merge_caption_continuations(
    blocks: list[TextBlock],
    rules: list[pymupdf.Rect],
    cfg: DetectorConfig = DEFAULT_CONFIG,
    profile: LanguageProfile = AUTO_PROFILE,
) -> list[TextBlock]:
    """Re-attach same-row titles after bare caption labels and continuation lines split into adjacent blocks."""
    if len(blocks) < 2:
        return blocks

    consumed: set[int] = set()

    # Pass 1: bare caption label ("圖3-2", "Figure 2:") separated by a tab/badge gap from its same-row title,
    # or a single-line caption split mid-line by inline math superscripts/subscripts ("図１ 𝑒𝑡" + "1に対する...").
    for i, cap in enumerate(blocks):
        if i in consumed or cap.kind not in ("fig_caption", "tab_caption"):
            continue
        is_bare = _is_bare_caption_label(cap.text, profile)
        if not is_bare and cap.rows > 1:
            continue
        max_gap_x = 32.0 if is_bare else 6.0
        min_gap_x = -2.0 if is_bare else -4.0
        best_j: int | None = None
        best_gap_x = max_gap_x + 0.1
        cap_cy = 0.5 * (cap.rect.y0 + cap.rect.y1)
        for j, nxt in enumerate(blocks):
            if j == i or j in consumed or nxt.kind != "text":
                continue
            gap_x = nxt.rect.x0 - cap.rect.x1
            if not (min_gap_x <= gap_x <= max_gap_x):
                continue
            min_h = max(1.0, min(cap.rect.height, nxt.rect.height))
            if _vert_overlap(cap.rect, nxt.rect) < 0.4 * min_h:
                continue
            nxt_cy = 0.5 * (nxt.rect.y0 + nxt.rect.y1)
            if abs(cap_cy - nxt_cy) > 0.6 * max(cap.rect.height, nxt.rect.height):
                continue
            if nxt.rows > (3 if is_bare else 1) or nxt.word_count > (45 if is_bare else 30):
                continue
            if any(
                rr.width <= 4.0
                and cap.rect.x1 - 1.0 <= rr.x0 <= nxt.rect.x0 + 1.0
                and _vert_overlap(rr, cap.rect | nxt.rect) >= 0.4 * cap.rect.height
                for rr in rules
            ):
                continue
            sep = "" if (not is_bare and gap_x <= 0.5) else " "
            candidate_text = cap.text.rstrip() + sep + nxt.text.lstrip()
            if _classify_text_block(candidate_text, profile) != cap.kind:
                continue
            if gap_x < best_gap_x:
                best_gap_x = gap_x
                best_j = j
        if best_j is not None:
            nxt = blocks[best_j]
            sep = "" if (not is_bare and (nxt.rect.x0 - cap.rect.x1) <= 0.5) else " "
            cap.rect = cap.rect | nxt.rect
            cap.text = cap.text.rstrip() + sep + nxt.text.lstrip()
            cap.word_count = profile.count_words(cap.text)
            cap.rows = max(cap.rows, nxt.rows)
            consumed.add(best_j)

    # Pass 2: vertical continuation lines (and matching-number bilingual English captions) below a caption.
    changed = True
    while changed:
        changed = False
        for i, cap in enumerate(blocks):
            if i in consumed or cap.kind not in ("fig_caption", "tab_caption"):
                continue
            cap_clean = _clean_text(cap.text)
            cap_ends_sentence = cap_clean.endswith((".", "!", "?", "。", "！", "？"))
            cap_cx = 0.5 * (cap.rect.x0 + cap.rect.x1)
            cap_first_line = cap.text.splitlines()[0] if cap.text else ""

            best_j = None
            best_gap = max(cfg.caption_cont_max_gap_y, 18.0) + 0.1
            for j, nxt in enumerate(blocks):
                if j == i or j in consumed:
                    continue
                is_bilingual = (
                    nxt.kind == cap.kind
                    and _is_bilingual_partner_caption(cap_first_line, nxt.text, profile)
                )
                if nxt.kind != "text" and not is_bilingual:
                    continue
                gap_y = nxt.rect.y0 - cap.rect.y1
                max_gy = 18.0 if is_bilingual else cfg.caption_cont_max_gap_y
                if not (-2.0 <= gap_y <= max_gy):
                    continue
                if is_bilingual:
                    nxt_cx = 0.5 * (nxt.rect.x0 + nxt.rect.x1)
                    if (
                        _horiz_overlap(cap.rect, nxt.rect) < 0.35 * min(cap.rect.width, nxt.rect.width)
                        and abs(cap_cx - nxt_cx) > 45.0
                    ):
                        continue
                else:
                    if nxt.rect.x0 < cap.rect.x0 - 10.0 or nxt.rect.x0 > cap.rect.x0 + 60.0:
                        continue
                    if nxt.rect.x1 > cap.rect.x1 + 35.0:
                        continue
                    if _horiz_overlap(cap.rect, nxt.rect) < 0.35 * min(cap.rect.width, nxt.rect.width):
                        continue
                nxt_clean = _clean_text(nxt.text)
                if not nxt_clean:
                    continue
                cap_line_h = cap.rect.height / max(1, cap.rows)
                nxt_line_h = nxt.rect.height / max(1, nxt.rows)
                if not is_bilingual:
                    if _is_non_caption_axis_line(nxt_clean, profile, cur_cap_sz=cap_line_h, line_sz=nxt_line_h):
                        continue
                    # Never swallow a larger-font multi-line body paragraph sitting directly below a caption.
                    if nxt.rows >= 2 and nxt.word_count >= 20 and nxt_line_h >= 1.12 * cap_line_h:
                        continue
                    if cap_ends_sentence and not (nxt_clean[0].islower() or nxt_clean[0] in "(["):
                        continue
                if any(
                    rr.height <= 4.0
                    and cap.rect.y1 - 1.0 <= rr.y0 <= nxt.rect.y0 + 1.0
                    and _horiz_overlap(rr, cap.rect | nxt.rect) >= 0.4 * cap.rect.width
                    for rr in rules
                ):
                    continue
                if gap_y < best_gap:
                    best_gap = gap_y
                    best_j = j

            if best_j is not None:
                nxt = blocks[best_j]
                cap.rect = cap.rect | nxt.rect
                cap.text = cap.text.rstrip() + "\n" + nxt.text.lstrip()
                cap.word_count = profile.count_words(cap.text)
                cap.rows = cap.rows + max(1, nxt.rows)
                consumed.add(best_j)
                changed = True

    return [b for idx, b in enumerate(blocks) if idx not in consumed]


def _collect_separator_rules(drawings: list[dict], pw: float, ph: float) -> list[pymupdf.Rect]:
    """Identify long thin horizontal/vertical rules used as table/section dividers."""
    rules: list[pymupdf.Rect] = []
    for dr in drawings:
        r = dr["rect"]
        if r.height <= 4.0 and r.width >= 0.25 * pw:
            rules.append(r)
        elif r.width <= 4.0 and r.height >= 0.30 * ph:
            rules.append(r)
    return rules


def _clipped_drawings(page: pymupdf.Page) -> list[dict]:
    """Page drawings with `rect` cut to the part visible inside their clip path.

    `get_drawings()` reports a path's full geometry, but a PDF often draws a long curve or fit line and shows only
    the part inside a clip (a plot frame). That "ribbon" reaches far past the visible ink and stretches the figure box
    into the neighbouring text (DocLayNet 1001.1751 p1: a curve 68 pt left of its plot, a fit line 46 pt above it).
    The clip stack of `get_drawings(extended=True)` gives each path its effective clip; `rect` becomes the visible
    part and a path drawn wholly outside its clip is dropped. `items` stay as drawn, and the drawn bbox is kept in
    `unclipped_rect` for the table finder, whose grid detection was tuned on it.
    """
    out: list[dict] = []
    stack: list[tuple[int, pymupdf.Rect]] = []  # (nesting level, effective clip)
    for dr in page.get_drawings(extended=True):
        lvl = dr.get("level", 0)
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        kind = dr.get("type")
        if kind == "clip":
            sc = pymupdf.Rect(dr["scissor"])
            if stack:
                sc = sc & stack[-1][1]
            stack.append((lvl, sc))
            continue
        if kind not in ("f", "s", "fs"):
            continue
        if stack:
            r, sc = dr["rect"], stack[-1][1]
            # Intersect by hand: pymupdf calls zero-width/height rects (straight rules) empty and `&` would drop them.
            v = pymupdf.Rect(max(r.x0, sc.x0), max(r.y0, sc.y0), min(r.x1, sc.x1), min(r.y1, sc.y1))
            if v.x0 > v.x1 or v.y0 > v.y1:
                continue
            dr["unclipped_rect"] = r
            dr["rect"] = v
        out.append(dr)
    return out


def analyze_page(
    page: pymupdf.Page,
    cfg: DetectorConfig = DEFAULT_CONFIG,
    *,
    clock: Callable[[], float] | None = None,
    profile: LanguageProfile = AUTO_PROFILE,
) -> PageContext:
    """Phase 1: Build reusable `PageContext` once per page."""
    _ensure_pymupdf()
    clock_fn = time.monotonic if clock is None else clock
    deadline = (clock_fn() + cfg.max_page_seconds) if cfg.max_page_seconds > 0 else None
    page_rect = page.rect
    pw, ph = page_rect.width, page_rect.height

    drawings = _clipped_drawings(page)
    rules = _collect_separator_rules(drawings, pw, ph) if drawings else []

    raw_blocks: list[TextBlock] = []
    # Skip image blocks (type != 0) so MuPDF does not decode every embedded/inline image into bytes just to discard it.
    text_flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for b in page.get_text("dict", flags=text_flags).get("blocks", ()):
        if b.get("type") != 0:
            continue
        raw_blocks.extend(_split_dict_block(b, cfg=cfg, profile=profile))
    text_blocks = _merge_caption_continuations(raw_blocks, rules, cfg=cfg, profile=profile)

    fig_captions = [tb for tb in text_blocks if tb.kind == "fig_caption"]
    tab_captions = [tb for tb in text_blocks if tb.kind == "tab_caption"]
    words = page.get_text("words")
    word_rects = [pymupdf.Rect(w[:4]) for w in words]

    return PageContext(
        page=page,
        page_rect=page_rect,
        pw=pw,
        ph=ph,
        text_blocks=text_blocks,
        fig_captions=fig_captions,
        tab_captions=tab_captions,
        words=words,
        word_rects=word_rects,
        drawings=drawings,
        separator_rules=rules,
        profile=profile,
        deadline=deadline,
        _clock=clock_fn,
    )


def _is_short_axis_label(
    tb: TextBlock, vertical_ok: bool = False, profile: LanguageProfile = AUTO_PROFILE
) -> bool:
    """Return True for compact axis titles, rotated Y labels, tick-value rows, or subpanel markers."""
    if tb.kind != "text":
        return False
    cleaned = _clean_text(tb.text)
    if not cleaned or profile.section_heading_rx.match(cleaned) or _EQUATION_NUMBER_RE.match(cleaned):
        return False
    tokens = cleaned.split()
    n_words = profile.count_words(cleaned)
    ends_sentence = cleaned.endswith((".", "。", "！", "？", "；"))
    if vertical_ok and tb.rect.width <= 32.0 and (
        tb.rect.height >= 1.4 * tb.rect.width or (tb.rect.height <= 42.0 and n_words <= 8)
    ):
        return True
    if tb.rect.height <= 30.0 and n_words <= 4 and not ends_sentence:
        return True
    # Narrow inline math/chemical/axis label whose subscripts/superscripts split into extra short tokens
    if tb.rect.width <= 115.0 and tb.rect.height <= 26.0 and n_words <= 10 and not ends_sentence:
        return True
    if tb.rect.height <= 26.0 and len(tokens) <= 12:
        tick_hits = sum(1 for tok in tokens if profile.tick_token_rx.match(tok))
        if tick_hits >= max(2, int(math.ceil(0.60 * len(tokens)))):
            return True
    if (
        tb.rect.height <= 26.0
        and (n_words <= 16 or (tb.rows == 1 and n_words <= 28 and not ends_sentence))
        and _SUBPANEL_LABEL_RE.match(cleaned)
    ):
        return True
    if (
        tb.rows == 1
        and tb.rect.height <= 18.0
        and n_words <= 14
        and not ends_sentence
        and (
            (cleaned.startswith("（") and cleaned.endswith("）"))
            or (cleaned.startswith("(") and cleaned.endswith(")"))
        )
    ):
        return True
    return False


# Plain text blocks that count as prose. Several steps keep a figure box from growing into, across or past running
# prose, and each step settled on its own word count. The names below say which role each count plays; the shares
# are DocLayNet tune text blocks (figure labels / body Text and List-item) that the test calls prose
# (dev/doclaynet_reference.md §5). The main-text guard (main_text.py) is a separate, stricter test.
PARAGRAPH_MIN_WORDS = 12  # 0.56% of label blocks, 66.3% of body blocks (column gutters, merges, label steps)
SENTENCE_MIN_WORDS = 10  # 0.88% / 74.0% (caption search bands, prose over a raster backdrop)
PHRASE_MIN_WORDS = 6  # short axis labels left out: 0.86% / 82.7% (axis-label step, small-piece rescue)


def _is_caption(tb: TextBlock) -> bool:
    """A figure or table caption block."""
    return tb.kind in ("fig_caption", "tab_caption")


def _is_paragraph(tb: TextBlock, *, axis_labels_ok: bool = False) -> bool:
    """A plain text block of at least `PARAGRAPH_MIN_WORDS` words.

    With `axis_labels_ok`, a block that reads as a short axis label (tick values merged into one long block) is not
    counted, so a step may still reach it.
    """
    return (
        tb.kind == "text"
        and tb.word_count >= PARAGRAPH_MIN_WORDS
        and not (axis_labels_ok and _is_short_axis_label(tb, vertical_ok=True))
    )


def _is_sentence(tb: TextBlock) -> bool:
    """A plain text block of at least `SENTENCE_MIN_WORDS` words."""
    return tb.kind == "text" and tb.word_count >= SENTENCE_MIN_WORDS


def _blocks_caption_search(tb: TextBlock) -> bool:
    """A caption or sentence that ends a search band reaching out from a caption."""
    return _is_caption(tb) or _is_sentence(tb)


def _blocks_axis_labels(tb: TextBlock) -> bool:
    """A caption, or a plain text block of at least `PHRASE_MIN_WORDS` words that is not a short axis label."""
    return tb.kind != "text" or (tb.word_count >= PHRASE_MIN_WORDS and not _is_short_axis_label(tb, vertical_ok=True))


def _is_text_heading_banner(
    r: pymupdf.Rect,
    ctx: PageContext,
    cfg: DetectorConfig,
    *,
    allow_multiline_box: bool = False,
    max_overlaid_blocks: int = 0,
) -> bool:
    """True for a decorative banner/header/TOC box overlaid with a section/chapter heading (raster or vector)."""
    is_thin_strip = r.height < cfg.min_raster_dim and r.width >= 0.50 * ctx.pw
    is_multiline_heading_box = (
        allow_multiline_box
        and r.height <= 95.0
        and r.width >= 0.30 * ctx.pw
        and r.width >= 2.2 * r.height
    )
    is_top_chapter_banner = (
        allow_multiline_box
        and r.y0 <= ctx.page_rect.y0 + 4.0
        and r.height <= 0.18 * ctx.ph
        and r.width >= 0.65 * ctx.pw
    )
    is_top_toc_badge = (
        allow_multiline_box
        and r.y0 <= ctx.page_rect.y0 + 0.12 * ctx.ph
        and r.height <= 95.0
        and r.width >= 1.1 * r.height
    )
    if not (is_thin_strip or is_multiline_heading_box or is_top_chapter_banner or is_top_toc_badge):
        return False
    overlaid = [
        tb
        for tb in ctx.text_blocks
        if tb.kind == "text"
        and r.intersects(tb.rect)
        and (
            _vert_overlap(r, tb.rect) >= 0.45 * min(r.height, tb.rect.height)
            if is_thin_strip
            else (r & tb.rect).get_area() >= 0.60 * max(1.0, tb.rect.get_area())
        )
    ]
    if not overlaid:
        return False
    if max_overlaid_blocks > 0 and len(overlaid) > max_overlaid_blocks:
        return False
    overlaid.sort(key=lambda b: (round(b.rect.y0, 1), b.rect.x0))
    total_w = sum(tb.rect.width for tb in overlaid)
    total_words = sum(tb.word_count for tb in overlaid)
    joined = unicodedata.normalize("NFKC", _clean_text(" ".join(tb.text for tb in overlaid)))
    joined_matches = bool(ctx.profile.section_heading_rx.match(joined))

    if is_thin_strip:
        if joined_matches or any(
            ctx.profile.section_heading_rx.match(unicodedata.normalize("NFKC", _clean_text(tb.text)))
            for tb in overlaid
        ):
            return True
        return total_words >= 4 and total_w >= 0.30 * r.width

    if is_top_chapter_banner and joined_matches and total_words <= 40:
        return True
    if is_multiline_heading_box:
        if joined_matches and (total_words <= 15 or total_w >= 0.40 * r.width):
            return True
        if total_w >= 0.40 * r.width and any(
            ctx.profile.section_heading_rx.match(unicodedata.normalize("NFKC", _clean_text(tb.text)))
            for tb in overlaid
        ):
            return True
    if is_top_toc_badge and joined_matches and total_words <= 6:
        return True
    return False
