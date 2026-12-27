"""Running heads and folios found from repetition across the pages of one document.

A running head (journal or chapter title, page number) repeats at the same height on page after page, while
the labels of a figure do not. Looking at the whole document first lets the per-page pipeline keep these lines
out of figure boxes, even when they sit right on top of a figure or below the top band of the page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .model import heavy_page_content_bytes, pymupdf

_DIGITS_RE = re.compile(r"\d+")
_LETTER_RE = re.compile(r"[^\W\d_]")
TOP_BAND = 0.16  # share of page height searched for running heads
BOTTOM_BAND = 0.16  # share of page height searched for running feet: DocLayNet tune Page-footer tops sit within
#   16% of the page bottom for 99.9% of boxes, within 10% for only 81.6% (dev/doclaynet_reference.md §9, §16)
Y_TOLERANCE = 3.0  # pt between the same line on different pages
MIN_OTHER_PAGES = 2  # pages, besides this one, that must repeat the line
PAGE_WINDOW = 8  # ...within this many pages: heads recur page after page, a repeated figure label does not
MAX_WORDS = 16


@dataclass(frozen=True)
class EdgeLine:
    """One text line of the topmost or bottommost row of a page."""

    side: str  # "top" | "bottom"
    key: str  # lower-cased text with every number replaced by "#"
    text: str
    rect: pymupdf.Rect


def _row(lines: list[tuple[pymupdf.Rect, str]], first: pymupdf.Rect) -> list[tuple[pymupdf.Rect, str]]:
    """Lines sharing a row with `first` (vertical overlap of at least half the smaller line)."""
    return [
        (r, t)
        for r, t in lines
        if min(r.y1, first.y1) - max(r.y0, first.y0) >= 0.5 * min(r.height, first.height)
    ]


def page_edge_lines(page: pymupdf.Page) -> list[EdgeLine]:
    """The topmost and bottommost rows of horizontal text lines of `page`, when they lie in the page margins."""
    if heavy_page_content_bytes(page):
        return []  # left to manual render+crop; reading its text would cost as much as detecting figures
    area = page.rect
    groups: dict[tuple[int, int], tuple[pymupdf.Rect, list[str]]] = {}
    for w in page.get_text("words"):
        key = (w[5], w[6])
        r = pymupdf.Rect(w[:4])
        if key in groups:
            groups[key] = (groups[key][0] | r, groups[key][1] + [w[4]])
        else:
            groups[key] = (r, [w[4]])
    # Rotated text (a tall line of several characters) has no row; a lone folio digit is tall too, so keep it.
    lines = [
        (r, " ".join(ws))
        for r, ws in groups.values()
        if not r.is_empty and (r.height <= 1.5 * r.width or len("".join(ws)) <= 3)
    ]
    if not lines:
        return []
    out: list[EdgeLine] = []
    top = min(lines, key=lambda lt: lt[0].y0)[0]
    for r, t in _row(lines, top):
        if r.y1 <= area.y0 + TOP_BAND * area.height and len(t.split()) <= MAX_WORDS:
            out.append(EdgeLine("top", _DIGITS_RE.sub("#", t.lower()).strip(), t, r))
    bottom = max(lines, key=lambda lt: lt[0].y1)[0]
    for r, t in _row(lines, bottom):
        if r.y0 >= area.y1 - BOTTOM_BAND * area.height and len(t.split()) <= MAX_WORDS:
            out.append(EdgeLine("bottom", _DIGITS_RE.sub("#", t.lower()).strip(), t, r))
    return out


def find_running_heads(pages: list[list[EdgeLine]]) -> list[list[pymupdf.Rect]]:
    """Per page, the edge lines repeated at the same height on `MIN_OTHER_PAGES` other pages nearby.

    A line made mostly of digits ("3", "S3", "- 3 -") must change from page to page, as a page counter does:
    tick values of the same chart layout repeated on several pages stay identical and are never taken.
    """
    index: dict[tuple[str, str], list[tuple[int, float, str]]] = {}
    for i, lines in enumerate(pages):
        for line in lines:
            index.setdefault((line.side, line.key), []).append((i, (line.rect.y0 + line.rect.y1) / 2, line.text))
    found: list[list[pymupdf.Rect]] = [[] for _ in pages]
    for i, lines in enumerate(pages):
        for line in lines:
            cy = (line.rect.y0 + line.rect.y1) / 2
            counter = len(_LETTER_RE.findall(line.text)) < 3
            others = {
                j
                for j, y, text in index[(line.side, line.key)]
                if j != i and abs(j - i) <= PAGE_WINDOW and abs(y - cy) <= Y_TOLERANCE and (not counter or text != line.text)
            }
            if len(others) >= MIN_OTHER_PAGES:
                found[i].append(pymupdf.Rect(line.rect))
    return found


# Document-level repeated raster ornaments (running header/footer logos and body watermarks).
RASTER_EDGE_BAND = 0.12
RASTER_POS_TOL = 4.0
RASTER_MIRROR_TOL = 6.0
RASTER_DIM_TOL = 3.0
RASTER_EDGE_MAX_H = 60.0
RASTER_EDGE_MAX_W_FRAC = 0.35
RASTER_WATERMARK_MIN_DIM = 120.0
RASTER_WATERMARK_MIN_OTHERS = 3


@dataclass(frozen=True)
class PageImageBox:
    """Placed bitmap image box on one page, used to spot logos/watermarks repeated across pages."""

    rect: pymupdf.Rect
    pw: float
    ph: float


def page_image_boxes(page: pymupdf.Page) -> list[PageImageBox]:
    """Non-background placed bitmap image boxes of `page` (header metadata only; decodes zero pixels)."""
    if heavy_page_content_bytes(page):
        return []
    area = page.rect
    pw, ph = float(area.width), float(area.height)
    if pw <= 0.0 or ph <= 0.0:
        return []
    out: list[PageImageBox] = []
    for info in page.get_image_info(xrefs=False):
        r = pymupdf.Rect(info["bbox"]) & area
        if r.is_empty or r.width < 12.0 or r.height < 12.0:
            continue
        if (r.width * r.height) / (pw * ph) >= 0.78:
            continue
        out.append(PageImageBox(r, pw, ph))
    return out


def find_repeated_rasters(pages: list[list[PageImageBox]]) -> list[list[pymupdf.Rect]]:
    """Per page, image boxes repeated at the same (or mirrored odd/even) position across nearby pages.

    Catches two document-level non-figure patterns without decoding pixels:
      1. Header/footer edge logos (top/bottom 12% band, <= 60 pt tall, <= 35% page width) recurring at the
         same y and same or horizontally mirrored x on at least `MIN_OTHER_PAGES` other nearby pages.
      2. Body watermarks (>= 120x120 pt) recurring at the exact same (x, y, w, h) on at least
         `RASTER_WATERMARK_MIN_OTHERS` other nearby pages (4+ pages total); `raster.py` still requires
         such body watermarks to be uncaptioned and overlaid with text/code before dropping them.
    """
    n = len(pages)
    found: list[list[pymupdf.Rect]] = [[] for _ in range(n)]
    if n < MIN_OTHER_PAGES + 1:
        return found

    for i, boxes in enumerate(pages):
        if not boxes:
            continue
        lo = max(0, i - PAGE_WINDOW)
        hi = min(n, i + PAGE_WINDOW + 1)
        for box in boxes:
            r, pw, ph = box.rect, box.pw, box.ph
            in_edge = (
                (r.y1 <= RASTER_EDGE_BAND * ph or r.y0 >= (1.0 - RASTER_EDGE_BAND) * ph)
                and r.height <= RASTER_EDGE_MAX_H
                and r.width <= RASTER_EDGE_MAX_W_FRAC * pw
            )
            is_wm_size = r.width >= RASTER_WATERMARK_MIN_DIM and r.height >= RASTER_WATERMARK_MIN_DIM
            if not (in_edge or is_wm_size):
                continue
            mirrored_x0 = pw - r.x1
            matched_pages = 0
            for j in range(lo, hi):
                if j == i:
                    continue
                for other in pages[j]:
                    o = other.rect
                    if (
                        abs(o.width - r.width) > RASTER_DIM_TOL
                        or abs(o.height - r.height) > RASTER_DIM_TOL
                        or abs(o.y0 - r.y0) > RASTER_POS_TOL
                    ):
                        continue
                    same_x = abs(o.x0 - r.x0) <= RASTER_POS_TOL
                    mirrored_x = in_edge and abs(o.x0 - mirrored_x0) <= RASTER_MIRROR_TOL
                    if same_x or mirrored_x:
                        matched_pages += 1
                        break
            need = MIN_OTHER_PAGES if in_edge else RASTER_WATERMARK_MIN_OTHERS
            if matched_pages >= need:
                found[i].append(pymupdf.Rect(r))
    return found
