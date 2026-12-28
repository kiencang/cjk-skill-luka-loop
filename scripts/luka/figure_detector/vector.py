"""Phase 3 — drawing filtering, vector clustering and feature-based cluster classification."""

from __future__ import annotations

import math
import sys
from functools import cached_property

from .caption_match import (
    _is_inner_caption,
    _match_caption,
    _match_caption_scored,
)
from .geometry import (
    _count_non_grid_detail,
    _count_words_inside,
    _horiz_overlap,
    _is_edge_ornament,
    _is_frame_for,
    _is_full_bleed_edge_strip,
    _is_light_gray_watermark_glyph,
    _is_page_background,
    _is_simple_box_drawing,
    _is_tiny_bullet_dot,
    _rect_center_inside,
    _vert_overlap,
)
from .model import (
    _NUMERIC_TOKEN_RE,
    DEFAULT_CONFIG,
    DetectorConfig,
    FilterDecision,
    PageContext,
    PageTableInfo,
    pymupdf,
)
from .text import (
    _blocks_axis_labels,
    _blocks_caption_search,
    _is_short_axis_label,
    _is_text_heading_banner,
)


_WORD_BAND_PT = 16.0


def _build_word_bands(word_rects: list[pymupdf.Rect]) -> dict[int, list[tuple[float, float, pymupdf.Rect]]]:
    """Bucket word boxes into horizontal strips so highlight/watermark checks avoid O(drawings * words)."""
    bands: dict[int, list[tuple[float, float, pymupdf.Rect]]] = {}
    for wr in word_rects:
        if wr.is_empty or wr.is_infinite or not (math.isfinite(wr.y0) and math.isfinite(wr.y1)):
            continue
        entry = (wr.x0, wr.x1, wr)
        b0 = math.floor(wr.y0 / _WORD_BAND_PT)
        b1 = math.floor(wr.y1 / _WORD_BAND_PT)
        for b in range(b0, b1 + 1):
            bands.setdefault(b, []).append(entry)
    return bands


def _has_overlapping_word(
    r: pymupdf.Rect,
    word_bands: dict[int, list[tuple[float, float, pymupdf.Rect]]],
    *,
    require_half_vert: bool = False,
) -> bool:
    """Exact equivalent of `any(r.intersects(wr) ... for wr in word_rects)` restricted to overlapping Y-bands."""
    if not word_bands or r.is_empty or r.is_infinite or not (math.isfinite(r.y0) and math.isfinite(r.y1)):
        return False
    rx0, rx1 = r.x0, r.x1
    b0 = math.floor(r.y0 / _WORD_BAND_PT)
    b1 = math.floor(r.y1 / _WORD_BAND_PT)
    for b in range(b0, b1 + 1):
        bucket = word_bands.get(b)
        if not bucket:
            continue
        for wx0, wx1, wr in bucket:
            if wx1 <= rx0 or rx1 <= wx0:
                continue
            if r.intersects(wr):
                if not require_half_vert or _vert_overlap(r, wr) >= 0.5 * min(r.height, wr.height):
                    return True
    return False


def _is_non_white_fill(fill: object) -> bool:
    if isinstance(fill, (int, float)):
        return float(fill) < 0.96
    if isinstance(fill, (tuple, list)) and fill:
        return min(float(v) for v in fill[:3]) < 0.96
    return False


def _fill_key(fill: object) -> tuple[int, ...]:
    if isinstance(fill, (int, float)):
        v = round(float(fill) * 50)
        return (v, v, v)
    if isinstance(fill, (tuple, list)):
        return tuple(round(float(v) * 50) for v in fill[:3])
    return ()


def _find_bar_series_indices(drawings: list[dict], pw: float) -> set[int]:
    """Identify strokeless filled rects belonging to horizontal or stacked bar-chart series.

    Protects chart data bars carrying overlaid percentage/value labels or wide 100%-scale bars from being
    stripped by `_filter_drawings`'s text-highlight and wide-band filters, while never matching uniform-width
    table row shading or fixed-column shaded tables (requires varying bar lengths or varying split positions).
    """
    cands: list[tuple[int, pymupdf.Rect, tuple[int, ...]]] = []
    max_w = 0.72 * pw
    for idx, dr in enumerate(drawings):
        if dr.get("color") is not None or dr.get("fill") is None:
            continue
        if not _is_non_white_fill(dr["fill"]):
            continue
        r = dr["rect"]
        if 3.0 <= r.height <= 28.0 and 2.0 <= r.width <= max_w:
            cands.append((idx, r, _fill_key(dr["fill"])))
    if len(cands) < 4:
        return set()

    protected: set[int] = set()

    # Pattern A: >= 4 horizontal bars aligned on left (x0) or right (x1) with matching height and varying widths.
    for edge_fn in (lambda r: r.x0, lambda r: r.x1):
        ordered = sorted(cands, key=lambda it: (edge_fn(it[1]), it[1].height))
        i = 0
        n = len(ordered)
        while i < n:
            e0 = edge_fn(ordered[i][1])
            j = i + 1
            while j < n and edge_fn(ordered[j][1]) - e0 <= 2.0:
                j += 1
            if j - i >= 4:
                # Partition this aligned-edge slice by bar height (tolerance 2.0 pt)
                by_h = sorted(ordered[i:j], key=lambda it: it[1].height)
                a = 0
                while a < len(by_h):
                    h0 = by_h[a][1].height
                    b = a + 1
                    while b < len(by_h) and by_h[b][1].height - h0 <= 2.0:
                        b += 1
                    grp = by_h[a:b]
                    if len(grp) >= 4:
                        # Count distinct non-overlapping Y rows and distinct bar widths
                        ys = sorted(0.5 * (it[1].y0 + it[1].y1) for it in grp)
                        distinct_rows = 1
                        last_y = ys[0]
                        for cy in ys[1:]:
                            if cy - last_y >= 4.0:
                                distinct_rows += 1
                                last_y = cy
                        ws = [it[1].width for it in grp]
                        width_bins = {int(w // 4.0) for w in ws}
                        if distinct_rows >= 4 and (max(ws) - min(ws)) >= 15.0 and len(width_bins) >= 3:
                            for idx, _, _ in grp:
                                protected.add(idx)
                    a = b
            i = j

    # Pattern B: >= 3 stacked horizontal bar rows of >= 2 touching multi-color segments with varying split Xs.
    by_y = sorted(cands, key=lambda it: (it[1].y0, it[1].x0))
    rows: list[list[tuple[int, pymupdf.Rect, tuple[int, ...]]]] = []
    for item in by_y:
        _, r, _ = item
        if rows and abs(r.y0 - rows[-1][0][1].y0) <= 1.5 and abs(r.y1 - rows[-1][0][1].y1) <= 1.5:
            rows[-1].append(item)
        else:
            rows.append([item])

    stacked_rows: list[tuple[float, float, float, list[int]]] = []  # (x0, h, first_split_x, indices)
    for row in rows:
        if len(row) < 2:
            continue
        row.sort(key=lambda it: it[1].x0)
        chain: list[tuple[int, pymupdf.Rect, tuple[int, ...]]] = [row[0]]
        for item in row[1:]:
            prev_r = chain[-1][1]
            cur_r = item[1]
            if cur_r.x0 >= prev_r.x0 - 1.0 and cur_r.x0 - prev_r.x1 <= 2.5:
                chain.append(item)
            else:
                if len(chain) >= 2 and len({it[2] for it in chain}) >= 2:
                    stacked_rows.append((chain[0][1].x0, chain[0][1].height, chain[0][1].x1, [it[0] for it in chain]))
                chain = [item]
        if len(chain) >= 2 and len({it[2] for it in chain}) >= 2:
            stacked_rows.append((chain[0][1].x0, chain[0][1].height, chain[0][1].x1, [it[0] for it in chain]))

    if len(stacked_rows) >= 3:
        stacked_rows.sort(key=lambda s: (s[0], s[1]))
        i = 0
        while i < len(stacked_rows):
            x0_ref, h_ref = stacked_rows[i][0], stacked_rows[i][1]
            j = i + 1
            while j < len(stacked_rows) and stacked_rows[j][0] - x0_ref <= 2.5 and abs(stacked_rows[j][1] - h_ref) <= 2.0:
                j += 1
            grp_s = stacked_rows[i:j]
            if len(grp_s) >= 3:
                splits = [s[2] for s in grp_s]
                if (max(splits) - min(splits)) >= 4.0:
                    for _, _, _, idxs in grp_s:
                        protected.update(idxs)
            i = j

    return protected


def _filter_drawings(
    ctx: PageContext, raster_rects: list[pymupdf.Rect], cfg: DetectorConfig = DEFAULT_CONFIG
) -> list[dict]:
    """Remove page frames, divider rules, highlights, watermarks, and tall sidebar containers."""
    top_y, bot_y = ctx.page_rect.y0, ctx.page_rect.y1
    word_bands = _build_word_bands(ctx.word_rects) if ctx.word_rects else {}
    bar_series_indices = _find_bar_series_indices(ctx.drawings, ctx.pw)
    wm_indices = {i for i, dr in enumerate(ctx.drawings) if _is_light_gray_watermark_glyph(dr)}
    drop_wm = len(wm_indices) >= 4 and any(
        _has_overlapping_word(ctx.drawings[i]["rect"], word_bands) for i in wm_indices
    )

    filtered: list[dict] = []
    for idx, dr in enumerate(ctx.drawings):
        if (idx & 1023) == 1023 and ctx.budget_exceeded("filter_drawings"):
            return []
        if drop_wm and idx in wm_indices:
            continue
        r = dr["rect"]
        # Keep axis-aligned straight lines (width == 0 or height == 0) for flowchart connectors & plot axes.
        if r.is_infinite or r.x1 < r.x0 or r.y1 < r.y0 or (r.width <= 0.0 and r.height <= 0.0):
            continue
        if (
            r.x1 < ctx.page_rect.x0
            or r.x0 > ctx.page_rect.x1
            or r.y1 < ctx.page_rect.y0
            or r.y0 > ctx.page_rect.y1
        ):
            continue
        if _is_page_background(r, ctx.pw, ctx.ph, cfg) or _is_full_bleed_edge_strip(r, ctx.page_rect, cfg):
            continue
        if r.height <= 4.0 and r.width >= 0.62 * ctx.pw:
            continue
        if r.width <= 4.0 and r.height >= 0.45 * ctx.ph:
            continue
        if (r.y1 < (top_y + 48.0) or r.y0 > (bot_y - 40.0)) and r.height < 28.0:
            continue

        if dr.get("color") is None and dr.get("fill") is not None and idx not in bar_series_indices:
            if r.width >= 0.30 * ctx.pw:
                continue
            if 4.0 <= r.height <= 24.0 and _has_overlapping_word(r, word_bands, require_half_vert=True):
                continue
            if (
                r.height >= 0.45 * ctx.ph
                and r.width >= 0.12 * ctx.pw
                and _count_words_inside(r, ctx.word_rects) >= 10
            ):
                continue
        elif r.height >= 0.45 * ctx.ph and r.width >= 0.12 * ctx.pw and _is_simple_box_drawing(dr):
            # Drop tall framed sidebar card backdrops (stroked + filled) enclosing dense sidebar prose/tables.
            if (
                _count_words_inside(r, ctx.word_rects) >= 25
                and _match_caption(r, ctx.fig_captions, ctx.text_blocks, cfg, allow_side=False) is None
            ):
                ctx.log(f"drawing:skip tall_sidebar_box {r}")
                continue
        if dr.get("fill") is None and r.height >= 0.40 * ctx.ph and r.width >= 0.12 * ctx.pw and raster_rects:
            inside_rasters = sorted(
                (rr for rr in raster_rects if _rect_center_inside(rr, r)),
                key=lambda x: x.y0,
            )
            if len(inside_rasters) >= 2:
                max_gap = max(
                    inside_rasters[k + 1].y0 - inside_rasters[k].y1
                    for k in range(len(inside_rasters) - 1)
                )
                if max_gap >= 40.0 and _count_words_inside(r, ctx.word_rects) >= 10:
                    continue

        filtered.append(dr)

    return filtered


def _is_dense_heatmap_not_table(tab: PageTableInfo, word_count: int) -> bool:
    """Return True when PyMuPDF misclassifies a dense multi-cell vector heatmap/grid plot as a table."""
    cells = tab.row_count * tab.col_count
    return cells >= 20 and word_count < int(0.25 * cells)


def _is_ui_text_card(
    rect: pymupdf.Rect,
    inside_drawings: list[dict],
    word_count: int,
    ctx: PageContext,
) -> bool:
    """Return True for uncaptioned UI pricing/KPI/callout cards containing only chrome + stacked text."""
    if word_count < 15 or len(inside_drawings) > 12:
        return False
    has_outer_box = False
    bullet_x0s: list[float] = []
    for dr in inside_drawings:
        r = dr["rect"]
        if _is_frame_for(r, rect) and _is_simple_box_drawing(dr):
            has_outer_box = True
            continue
        # Accent bar or divider rule
        if min(r.width, r.height) <= 4.0 and (r.width >= 0.35 * rect.width or r.height >= 0.35 * rect.height):
            continue
        # Tiny list bullet dot (validated for vertical column alignment below)
        if _is_tiny_bullet_dot(dr):
            bullet_x0s.append(r.x0)
            continue
        # Text-bearing pill badge or sub-card (never empty bar-chart bars)
        if _is_simple_box_drawing(dr) and _count_words_inside(r, ctx.word_rects) >= 1:
            continue
        return False

    if not has_outer_box:
        return False
    if len(bullet_x0s) > 8:
        return False
    if len(bullet_x0s) >= 2 and (max(bullet_x0s) - min(bullet_x0s)) > 12.0:
        return False

    # Count distinct vertical text lines inside the card
    y_centers = sorted(
        0.5 * (wr.y0 + wr.y1)
        for wr in ctx.word_rects
        if rect.contains(wr) or (rect & wr).get_area() >= 0.5 * max(1e-6, wr.get_area())
    )
    lines = 0
    last_y = -999.0
    for cy in y_centers:
        if cy - last_y >= 7.0:
            lines += 1
            last_y = cy
    return lines >= 4


def _is_financial_numeric_table(
    rect: pymupdf.Rect,
    inside_drawings: list[dict],
    txt: str,
    word_count: int,
    ctx: PageContext,
) -> bool:
    """Return True for uncaptioned shaded/ruled financial tables dominated by tabular numbers."""
    if word_count < 12 or not inside_drawings:
        return False
    # Every drawing must be either a thin rule or a wide row/column shading band (never varying-height bars).
    for dr in inside_drawings:
        r = dr["rect"]
        is_thin = min(r.width, r.height) <= 3.0
        is_wide_band = r.width >= 0.35 * rect.width and r.height <= 32.0 and dr.get("color") is None
        is_outer_frame = _is_frame_for(r, rect) and _is_simple_box_drawing(dr)
        if not (is_thin or is_wide_band or is_outer_frame):
            return False
    tokens = txt.split()
    num_tokens = sum(1 for tok in tokens if _NUMERIC_TOKEN_RE.match(tok))
    if num_tokens < max(5, int(0.45 * len(tokens))):
        return False
    y_centers = sorted(
        0.5 * (wr.y0 + wr.y1)
        for wr in ctx.word_rects
        if rect.contains(wr) or (rect & wr).get_area() >= 0.5 * max(1e-6, wr.get_area())
    )
    lines = 0
    last_y = -999.0
    for cy in y_centers:
        if cy - last_y >= 7.0:
            lines += 1
            last_y = cy
    return lines >= 3


def _is_in_caption_above_zone(rect: pymupdf.Rect, ctx: PageContext) -> bool:
    """Return True if `rect` sits in an unobstructed figure zone above a `fig_caption`."""
    for cap in ctx.fig_captions:
        cr = cap.rect
        if rect.y1 > cr.y0 + 4.0 or (cr.y0 - rect.y0) > min(0.75 * ctx.ph, 540.0):
            continue
        pad_x = 120.0 if cr.width < 0.50 * ctx.pw else 60.0
        if rect.x0 < cr.x0 - pad_x or rect.x1 > cr.x1 + pad_x:
            continue
        span = pymupdf.Rect(min(rect.x0, cr.x0), rect.y1, max(rect.x1, cr.x1), cr.y0)
        blocked = any(
            tb.rect != cr
            and _horiz_overlap(tb.rect, span) >= 25.0
            and rect.y1 - 2.0 <= tb.rect.y0
            and tb.rect.y1 <= cr.y0 - 2.0
            and _blocks_caption_search(tb)
            for tb in ctx.text_blocks
        )
        if not blocked:
            return True
    return False


class _ClusterFeatures:
    """Features of one vector cluster, shared by every rule in `_VECTOR_CLUSTER_RULES`.

    Every feature is a `cached_property`: computed at most once, and only when a rule actually asks
    for it. Expensive work (`page.get_text`, `find_tables`) therefore still runs only for clusters
    that get past the cheaper rules, exactly as in the original chain of `if` statements.
    """

    def __init__(
        self,
        ctx: PageContext,
        rect: pymupdf.Rect,
        filtered_drawings: list[dict],
        raster_rects: list[pymupdf.Rect],
        page_raw_clusters: int,
        cfg: DetectorConfig,
    ) -> None:
        self.ctx = ctx
        self.rect = rect
        self.filtered_drawings = filtered_drawings
        self.raster_rects = raster_rects
        self.page_raw_clusters = page_raw_clusters
        self.cfg = cfg

    @cached_property
    def matched_fig_cap_idx(self) -> int | None:
        """Index of a non-side figure caption matched to the cluster (or inner framed-card caption), else None."""
        cap_idx, cap_side, _ = _match_caption_scored(
            self.rect, self.ctx.fig_captions, self.ctx.text_blocks, cfg=self.cfg, profile=self.ctx.profile
        )
        if cap_idx is None or cap_side == "side":
            return None
        if cap_side == "inner" and any(
            (self.rect & tc.rect).get_area() >= 0.65 * max(1.0, tc.rect.get_area())
            for tc in self.ctx.tab_captions
        ):
            return None
        return cap_idx

    @cached_property
    def has_fig_cap(self) -> bool:
        """A figure caption sits below/above the cluster, or inside its top/bottom banner (framed figure card)."""
        return self.matched_fig_cap_idx is not None

    @cached_property
    def has_only_ambiguous_fig_cap(self) -> bool:
        """True when the matched figure caption uses an ambiguous figure/table prefix (e.g. Japanese `図表`)."""
        rx = self.ctx.profile.ambiguous_fig_tab_caption_rx
        idx = self.matched_fig_cap_idx
        return bool(rx is not None and idx is not None and not self.has_tab_cap and rx.search(self.ctx.fig_captions[idx].text))

    @cached_property
    def has_tab_cap(self) -> bool:
        return (
            _match_caption(self.rect, self.ctx.tab_captions, self.ctx.text_blocks, self.cfg, profile=self.ctx.profile)
            is not None
        )

    @cached_property
    def min_dim(self) -> float:
        """Minimum width/height; uncaptioned clusters on large pages must be proportionally bigger."""
        dim_scale = 1.0 if self.has_fig_cap else max(1.0, min(self.ctx.pw, self.ctx.ph) / 792.0)
        return self.cfg.min_vector_dim * dim_scale

    @cached_property
    def has_raster(self) -> bool:
        return any(self.rect.intersects(rr) for rr in self.raster_rects)

    @cached_property
    def inside_drawings(self) -> list[dict]:
        return [dr for dr in self.filtered_drawings if self.rect.contains(dr["rect"])]

    @cached_property
    def inside_rects(self) -> list[pymupdf.Rect]:
        return [dr["rect"] for dr in self.inside_drawings]

    @cached_property
    def curve_count(self) -> int:
        """Curves/diagonals inside the cluster, capped at 30 (one pass serves all thresholds below)."""
        return _count_non_grid_detail(self.filtered_drawings, self.rect, limit=30)

    @property
    def has_curves_30(self) -> bool:
        return self.curve_count >= 30

    @property
    def has_curves_12(self) -> bool:
        return self.curve_count >= 12

    @property
    def has_curves_2(self) -> bool:
        return self.curve_count >= 2

    @property
    def has_curves_1(self) -> bool:
        return self.curve_count >= 1

    @cached_property
    def has_colored_bars(self) -> bool:
        """True when the cluster contains >= 8 saturated colored filled data bars/patches (bar/stacked chart)."""
        n = 0
        max_bar_w = 0.50 * max(1.0, self.rect.width)
        for dr in self.inside_drawings:
            fill = dr.get("fill")
            if not fill or len(fill) != 3 or (max(fill) - min(fill)) <= 0.12:
                continue
            items = dr.get("items") or ()
            re_items = [it for it in items if it[0] in ("re", "qu")]
            if re_items:
                for it in re_items:
                    sub_r = it[1]
                    w = abs(sub_r.x1 - sub_r.x0) if hasattr(sub_r, "x0") else 0.0
                    if w <= max_bar_w:
                        n += 1
            else:
                # Polygon bars drawn with lineto segments (e.g. Excel/Matplotlib compound bar paths)
                n += max(1, sum(1 for it in items if it[0] == "l") // 3)
            if n >= 8:
                return True
        return False

    @cached_property
    def txt(self) -> str:
        return self.ctx.page.get_text("text", clip=self.rect).strip()

    @cached_property
    def word_count(self) -> int:
        return self.ctx.profile.count_words(self.txt)

    @cached_property
    def non_tick_word_count(self) -> int:
        """Word count, ignoring axis tick values (numbers, units) inside curve-rich plots."""
        if self.has_curves_12:
            tick_rx = self.ctx.profile.tick_token_rx
            non_tick = " ".join(tok for tok in self.txt.split() if not tick_rx.match(tok))
            return self.ctx.profile.count_words(non_tick)
        return self.word_count

    @cached_property
    def is_captioned_strip(self) -> bool:
        rect = self.rect
        return (
            self.has_fig_cap
            and min(rect.width, rect.height) >= 18.0
            and max(rect.width, rect.height) >= 95.0
            and rect.get_area() >= 1800.0
        )

    @cached_property
    def is_caption_zone_subdiagram(self) -> bool:
        rect = self.rect
        return (
            min(rect.width, rect.height) >= 24.0
            and max(rect.width, rect.height) >= 38.0
            and rect.get_area() >= 1100.0
            and self.has_curves_2
            and len(self.inside_rects) >= 4
            and _is_in_caption_above_zone(rect, self.ctx)
        )


# ------------------------------------------------------------------------------
# Phase 3 rules. Each returns a FilterDecision to stop evaluation, or None to defer to the next rule.
# A rule states every condition it needs on its own (including the "no raster" / "no figure caption"
# guards), so rules can be read, tested and reordered individually.
# ------------------------------------------------------------------------------


def _reject_page_background(f: _ClusterFeatures) -> FilterDecision | None:
    """Cluster covers (almost) the whole page canvas."""
    if _is_page_background(f.rect, f.ctx.pw, f.ctx.ph, f.cfg):
        return FilterDecision(False, "reject:page_background")
    return None


def _reject_too_small(f: _ClusterFeatures) -> FilterDecision | None:
    """Narrower/shorter than `min_dim`, unless it is a captioned strip or a sub-diagram above a caption."""
    rect = f.rect
    if (rect.width < f.min_dim or rect.height < f.min_dim) and not (
        f.is_captioned_strip or f.is_caption_zone_subdiagram
    ):
        return FilterDecision(False, "reject:too_small")
    return None


def _reject_edge_ornament(f: _ClusterFeatures) -> FilterDecision | None:
    """Small running header/footer logo, page badge or margin bar."""
    if _is_edge_ornament(f.rect, f.ctx.page_rect, f.ctx.fig_captions):
        return FilterDecision(False, "reject:edge_ornament")
    return None


def _reject_inner_table_caption(f: _ClusterFeatures) -> FilterDecision | None:
    """Framed table card whose `Table X` title sits inside the box itself (e.g. rounded card tables)."""
    if not f.has_fig_cap and any(
        (f.rect & tc.rect).get_area() >= 0.65 * max(1.0, tc.rect.get_area())
        for tc in f.ctx.tab_captions
    ):
        return FilterDecision(False, "reject:inner_table_caption")
    return None


def _reject_excessive_words(f: _ClusterFeatures) -> FilterDecision | None:
    """Too much (non-tick) text for any figure."""
    limit = f.cfg.max_vector_words
    if f.has_fig_cap and not f.has_tab_cap and f.has_curves_12:
        limit = max(limit, 320)
    if f.non_tick_word_count > limit:
        return FilterDecision(False, "reject:excessive_words")
    return None


def _reject_uncaptioned_high_words(f: _ClusterFeatures) -> FilterDecision | None:
    """Too much (non-tick) text for a figure without a caption."""
    if f.has_fig_cap:
        return None
    if (getattr(f, "has_curves_30", False) or getattr(f, "has_colored_bars", False)) and f.non_tick_word_count <= 150:
        return None
    if f.non_tick_word_count > f.cfg.max_uncaptioned_vector_words:
        return FilterDecision(False, "reject:uncaptioned_high_words")
    return None


def _is_pure_rule_grid(drawings: list[dict]) -> bool:
    """True when every drawing consists solely of axis-aligned straight line strokes (e.g. compound booktabs rules)."""
    if not drawings:
        return False
    h_segs = 0
    for dr in drawings:
        if dr.get("fill") is not None:
            return False
        items = dr.get("items") or ()
        if not items:
            return False
        for it in items:
            if it[0] != "l":
                return False
            p1, p2 = it[1], it[2]
            if abs(p1.y - p2.y) <= 1.5:
                if abs(p1.x - p2.x) >= 20.0:
                    h_segs += 1
            elif abs(p1.x - p2.x) <= 1.5:
                continue
            else:
                return False
    return h_segs >= 2


def _reject_table_caption(f: _ClusterFeatures) -> FilterDecision | None:
    """Text-bearing cluster owned by a table caption (or pure booktabs table rules directly under one)."""
    if f.word_count >= 6 and f.has_tab_cap:
        if not f.has_fig_cap:
            return FilterDecision(False, "reject:table_caption")
        # A pure booktabs/rule table directly beneath a table caption must not be saved by a figure caption below it.
        if (
            not f.has_raster
            and not f.has_curves_1
            and not getattr(f, "has_colored_bars", False)
            and _is_pure_rule_grid(f.inside_drawings)
            and any(
                -4.0 <= f.rect.y0 - tc.rect.y1 <= 24.0
                and _horiz_overlap(f.rect, tc.rect) >= 0.30 * min(f.rect.width, tc.rect.width)
                for tc in f.ctx.tab_captions
            )
        ):
            return FilterDecision(False, "reject:table_caption")
    return None


def _reject_pymupdf_table(f: _ClusterFeatures) -> FilterDecision | None:
    """Curve-poor text-bearing cluster that PyMuPDF recognizes as a real table (not a dense heatmap)."""
    if f.has_curves_12:
        return None
    ambiguous_table_check = False
    if f.has_fig_cap and not f.has_tab_cap:
        # Japanese white papers label both charts and tables as "図表"; still reject pure data tables
        # (no raster, no curves, no colored bars) with >= 3x3 cells so they render as HTML tables.
        if (
            getattr(f, "has_only_ambiguous_fig_cap", False)
            and not f.has_raster
            and not f.has_curves_1
            and not getattr(f, "has_colored_bars", False)
        ):
            ambiguous_table_check = True
        else:
            return None
    rect, ctx, word_count = f.rect, f.ctx, f.word_count
    # Check cached page-level tables first; fallback to clip find_tables only if cluster has grid lines.
    rect_area = max(1.0, rect.get_area())
    min_dim_cells = 3 if ambiguous_table_check else 2
    if word_count < 6:
        # Still reject an uncaptioned, raster/curve/bar-free single column (e.g. checkbox column) lying
        # wholly (>= 80%) inside a multi-row multi-column table already detected on the page.
        if f.has_fig_cap or f.has_raster or f.has_curves_1 or getattr(f, "has_colored_bars", False):
            return None
        inside_tab = any(
            (t.rect & rect).get_area() >= 0.80 * rect_area
            and t.row_count >= 2
            and t.col_count >= 2
            and not _is_dense_heatmap_not_table(t, word_count)
            for t in ctx.get_page_tables()
        )
        if inside_tab:
            return FilterDecision(False, "reject:pymupdf_table", soft_reject=True)
        return None
    matched_tab = any(
        (t.rect & rect).get_area() > 0.45 * rect_area
        and t.row_count >= min_dim_cells
        and t.col_count >= min_dim_cells
        and not _is_dense_heatmap_not_table(t, word_count)
        for t in ctx.get_page_tables()
    )
    if not matched_tab and len(f.inside_rects) >= 4:
        clip_tabs = ctx.find_tables_in_clip(rect)
        matched_tab = any(
            t.rect.get_area() > 0.45 * rect_area
            and t.row_count >= min_dim_cells
            and t.col_count >= min_dim_cells
            and not _is_dense_heatmap_not_table(t, word_count)
            for t in clip_tabs
        )
    if matched_tab:
        return FilterDecision(False, "reject:pymupdf_table", soft_reject=True)
    return None


def _reject_table_column_slice(f: _ClusterFeatures) -> FilterDecision | None:
    """Uncaptioned, curve/bar/raster-free single column slice of an open-sided horizontal-ruled table.

    HWP/Word/InDesign tables often shade only the first column or draw checkboxes in one column while
    leaving outer left/right borders open (only horizontal row rules span the full table width). Those
    isolated shaded/ruled columns fail `find_tables` under pdfplumber yet sit flush against 2+ wide
    horizontal table rules extending far into the adjacent text column.
    """
    if f.has_raster or f.has_fig_cap or f.has_curves_1 or getattr(f, "has_colored_bars", False):
        return None
    rect, ctx = f.rect, f.ctx
    crossing_ys: list[float] = []
    ext_x0, ext_x1 = rect.x0, rect.x1
    for rl in ctx.separator_rules:
        if rl.height > 4.0:
            continue
        if not (rect.y0 - 4.0 <= rl.y0 <= rect.y1 + 4.0):
            continue
        # Manual X overlap so zero-height rules (y0 == y1) are never dropped by Rect.intersects.
        if max(rl.x0, rect.x0 - 4.0) > min(rl.x1, rect.x1 + 4.0):
            continue
        extends_right = rl.x1 - rect.x1 >= 100.0
        extends_left = rect.x0 - rl.x0 >= 100.0
        if not (extends_right or extends_left):
            continue
        if all(abs(rl.y0 - y) >= 10.0 for y in crossing_ys):
            crossing_ys.append(rl.y0)
        ext_x0 = min(ext_x0, rl.x0)
        ext_x1 = max(ext_x1, rl.x1)
    if len(crossing_ys) < 2:
        return None
    # Confirm there is real adjacent-column text inside the extended horizontal-rule span outside `rect`.
    adj_words = 0
    for tb in ctx.text_blocks:
        if tb.kind != "text":
            continue
        tr = tb.rect
        if tr.y1 < min(crossing_ys) - 2.0 or tr.y0 > max(crossing_ys) + 2.0:
            continue
        if tr.x1 <= ext_x0 - 2.0 or tr.x0 >= ext_x1 + 2.0:
            continue
        if (tr & rect).get_area() >= 0.5 * max(1.0, tr.get_area()):
            continue
        adj_words += tb.word_count
    if adj_words >= 8:
        return FilterDecision(False, "reject:table_column_slice", soft_reject=True)
    return None


def _reject_prose_box(f: _ClusterFeatures) -> FilterDecision | None:
    """Callout box holding running prose, unless it is a captioned curve-rich figure."""
    if f.word_count < 20:
        return None
    profile = f.ctx.profile
    tick_rx = profile.tick_token_rx
    prose_inside = [
        tb
        for tb in f.ctx.text_blocks
        if tb.kind == "text"
        and (tb.rect & f.rect).get_area() > 0.5 * tb.rect.get_area()
        and not _is_short_axis_label(tb, vertical_ok=True, profile=profile)
        and not (f.has_fig_cap and tb.rows <= 2 and profile.chart_footer_note_rx.match(tb.text.strip()))
    ]
    long_blocks = [
        tb
        for tb in prose_inside
        if profile.count_words(" ".join(tok for tok in tb.text.split() if not tick_rx.match(tok))) >= 12
    ]
    is_prose_callout = len(long_blocks) >= 2 or any(
        profile.count_words(" ".join(tok for tok in tb.text.split() if not tick_rx.match(tok))) >= 40
        for tb in long_blocks
    )
    if is_prose_callout and not (
        (f.has_fig_cap and not f.has_tab_cap and (f.has_curves_12 or getattr(f, "has_colored_bars", False)))
        or (not f.has_tab_cap and getattr(f, "has_curves_30", False) and f.non_tick_word_count <= 100)
        or (not f.has_tab_cap and getattr(f, "has_colored_bars", False) and f.non_tick_word_count <= 150)
    ):
        return FilterDecision(False, "reject:prose_box")
    return None


def _reject_trivial_shape(f: _ClusterFeatures) -> FilterDecision | None:
    """Uncaptioned, raster-free cluster of at most two shapes."""
    if not f.has_raster and not f.has_fig_cap and len(f.inside_rects) <= 2:
        return FilterDecision(False, "reject:trivial_shape")
    return None


def _reject_hollow_single_box(f: _ClusterFeatures) -> FilterDecision | None:
    """Uncaptioned, raster/curve/bar-free hollow or shaded single table cell (outer box + perimeter borders).

    HWP/Word/InDesign frequently emit a single table cell as 1 background fill + 4 separate border strokes
    (5-6 primitives), slipping past `_reject_trivial_shape (<= 2)` even though the interior holds zero
    graphic elements (only text, or 1-2 full-span cell dividers).
    """
    if (
        f.has_raster
        or f.has_fig_cap
        or f.has_curves_1
        or getattr(f, "has_colored_bars", False)
        or not f.inside_drawings
    ):
        return None
    rect = f.rect
    cell_fills = 0
    internal_dividers = 0
    for dr in f.inside_drawings:
        r = dr["rect"]
        if min(r.width, r.height) <= 3.5:
            on_left = r.width <= 3.5 and abs(r.x0 - rect.x0) <= 3.0
            on_right = r.width <= 3.5 and abs(r.x1 - rect.x1) <= 3.0
            on_top = r.height <= 3.5 and abs(r.y0 - rect.y0) <= 3.0
            on_bot = r.height <= 3.5 and abs(r.y1 - rect.y1) <= 3.0
            if on_left or on_right or on_top or on_bot:
                continue
            full_h_div = r.height <= 3.5 and r.width >= 0.85 * rect.width
            full_v_div = r.width <= 3.5 and r.height >= 0.85 * rect.height
            if full_h_div or full_v_div:
                internal_dividers += 1
                continue
            return None
        if _is_simple_box_drawing(dr):
            is_outer = _is_frame_for(r, rect)
            is_edge_col_fill = r.height >= 0.90 * rect.height and (
                abs(r.x0 - rect.x0) <= 3.0 or abs(r.x1 - rect.x1) <= 3.0
            )
            is_edge_row_fill = r.width >= 0.90 * rect.width and (
                abs(r.y0 - rect.y0) <= 3.0 or abs(r.y1 - rect.y1) <= 3.0
            )
            if is_outer or is_edge_col_fill or is_edge_row_fill:
                cell_fills += 1
                continue
        return None
    if cell_fills <= 2 and internal_dividers <= 2:
        return FilterDecision(False, "reject:hollow_single_box", soft_reject=True)
    return None


def _reject_section_heading_banner(f: _ClusterFeatures) -> FilterDecision | None:
    """Uncaptioned decorative vector banner/badge overlaid exclusively with a section/chapter/TOC heading."""
    if f.has_raster or f.has_fig_cap or getattr(f, "has_colored_bars", False):
        return None
    if _is_text_heading_banner(f.rect, f.ctx, f.cfg, allow_multiline_box=True, max_overlaid_blocks=2):
        return FilterDecision(False, "reject:section_heading_banner")
    return None


def _reject_tall_narrow_column(f: _ClusterFeatures) -> FilterDecision | None:
    """Uncaptioned, raster-free tall narrow column (sidebar rail, timeline bar)."""
    rect, ctx = f.rect, f.ctx
    if not f.has_raster and not f.has_fig_cap and rect.height >= 0.50 * ctx.ph and rect.width <= 0.18 * ctx.pw:
        return FilterDecision(False, "reject:tall_narrow_column")
    return None


def _reject_ui_text_card(f: _ClusterFeatures) -> FilterDecision | None:
    """Uncaptioned, raster-free pricing/KPI/callout card: chrome plus stacked text."""
    if not f.has_raster and not f.has_fig_cap and _is_ui_text_card(f.rect, f.inside_drawings, f.word_count, f.ctx):
        return FilterDecision(False, "reject:ui_text_card")
    return None


def _reject_financial_numeric_table(f: _ClusterFeatures) -> FilterDecision | None:
    """Uncaptioned, raster-free, curve-free shaded/ruled table dominated by numbers."""
    if (
        not f.has_raster
        and not f.has_fig_cap
        and not f.has_curves_1
        and _is_financial_numeric_table(f.rect, f.inside_drawings, f.txt, f.word_count, f.ctx)
    ):
        return FilterDecision(False, "reject:financial_numeric_table")
    return None


def _reject_hairline_table_grid(f: _ClusterFeatures) -> FilterDecision | None:
    """Uncaptioned, raster-free cluster made only of hairline rules forming a table grid."""
    if f.has_raster or f.has_fig_cap:
        return None
    rect, inside_rects, word_count = f.rect, f.inside_rects, f.word_count
    if not (inside_rects and all(min(x.width, x.height) <= 3.0 for x in inside_rects)):
        return None
    h_rules = sum(1 for x in inside_rects if x.height <= 3.0 and x.width >= 0.4 * rect.width)
    v_rules = sum(1 for x in inside_rects if x.width <= 3.0 and x.height >= 0.4 * rect.height)
    # LaTeX/booktabs simple cross tables (`{c|cc}`) draw one horizontal header rule and one vertical column
    # divider (sometimes split into per-row segments sharing the same x). Zero fills, zero curves, <= 6 strokes.
    is_simple_cross_table = False
    if word_count >= 5 and h_rules >= 1 and not f.has_curves_1 and len(inside_rects) <= 6 and all(
        dr.get("fill") is None and min(dr["rect"].width, dr["rect"].height) <= 1.5 for dr in f.inside_drawings
    ):
        v_segs = [x for x in inside_rects if x.width <= 1.5 and x.height >= 8.0]
        if v_segs:
            xs_v = [0.5 * (x.x0 + x.x1) for x in v_segs]
            v_span = max(x.y1 for x in v_segs) - min(x.y0 for x in v_segs)
            if (max(xs_v) - min(xs_v)) <= 2.0 and v_span >= 0.80 * rect.height:
                is_simple_cross_table = True
    if (
        (word_count >= 6 and h_rules >= 2 and v_rules >= 1)
        or (h_rules >= 3 and v_rules >= 2)
        or (
            h_rules >= 2
            and v_rules >= 2
            and not f.has_curves_1
            and (
                all(dr.get("fill") is None for dr in f.inside_drawings)
                or all(min(x.width, x.height) <= 1.5 for x in inside_rects)
            )
        )
        or (word_count >= 10 and h_rules >= 2 and not f.has_curves_1)
        or is_simple_cross_table
    ):
        return FilterDecision(False, "reject:hairline_table_grid")
    return None


def _reject_outlined_glyph_confetti(f: _ClusterFeatures) -> FilterDecision | None:
    """Uncaptioned, raster-free swarm of tiny filled glyph outlines (text or formulas drawn as paths)."""
    if f.has_raster or f.has_fig_cap or not f.inside_drawings:
        return None
    rect, ctx, inside_drawings = f.rect, f.ctx, f.inside_drawings
    # Only strokeless filled tiny paths represent outlined text/formula glyphs; stroked diagrams survive.
    glyph_cap = 12.0 * max(1.0, min(ctx.pw, ctx.ph) / 792.0)
    tiny_filled_glyphs = sum(
        1
        for dr in inside_drawings
        if dr.get("color") is None
        and dr.get("fill") is not None
        and dr["rect"].width <= glyph_cap
        and dr["rect"].height <= glyph_cap
    )
    tiny_ratio = tiny_filled_glyphs / len(inside_drawings)
    long_parts = sum(
        1
        for x in f.inside_rects
        if max(x.width, x.height) >= 0.45 * min(rect.width, rect.height)
    )
    if long_parts < 2 and (
        (len(inside_drawings) >= 120 and tiny_ratio >= 0.72)
        or (len(inside_drawings) >= 35 and f.word_count == 0 and tiny_ratio >= 0.85)
    ):
        return FilterDecision(False, "reject:outlined_glyph_confetti")
    return None


def _reject_dense_poster_fragment(f: _ClusterFeatures) -> FilterDecision | None:
    """Uncaptioned, raster-free, text-free small fragment on a page shattered into >= 80 clusters."""
    ctx = f.ctx
    if (
        not f.has_raster
        and not f.has_fig_cap
        and f.page_raw_clusters >= 80
        and f.word_count == 0
        and len(f.inside_rects) <= 16
        and f.rect.get_area() < 0.03 * ctx.pw * ctx.ph
    ):
        return FilterDecision(False, "reject:dense_poster_fragment")
    return None


# Evaluation order matters: the first rule that returns a decision wins.
_VECTOR_CLUSTER_RULES = (
    _reject_page_background,
    _reject_too_small,
    _reject_edge_ornament,
    _reject_inner_table_caption,
    _reject_excessive_words,
    _reject_uncaptioned_high_words,
    _reject_table_caption,
    _reject_pymupdf_table,
    _reject_table_column_slice,
    _reject_prose_box,
    _reject_trivial_shape,
    _reject_hollow_single_box,
    _reject_section_heading_banner,
    _reject_tall_narrow_column,
    _reject_ui_text_card,
    _reject_financial_numeric_table,
    _reject_hairline_table_grid,
    _reject_outlined_glyph_confetti,
    _reject_dense_poster_fragment,
)


def _evaluate_vector_cluster(
    ctx: PageContext,
    rect: pymupdf.Rect,
    filtered_drawings: list[dict],
    raster_rects: list[pymupdf.Rect],
    page_raw_clusters: int,
    cfg: DetectorConfig = DEFAULT_CONFIG,
) -> FilterDecision:
    """Phase 3 classifier: apply `_VECTOR_CLUSTER_RULES` in order; keep the cluster if no rule rejects it."""
    features = _ClusterFeatures(ctx, rect, filtered_drawings, raster_rects, page_raw_clusters, cfg)
    for rule in _VECTOR_CLUSTER_RULES:
        decision = rule(features)
        if decision is not None:
            return decision
    return FilterDecision(True, "keep:vector_figure")


def _downsample_dense_drawings(drawings: list[dict], grid_pt: float = 6.0) -> list[dict]:
    """Coalesce ultra-dense micro-segments onto an O(n) spatial grid before O(n^2) clustering."""
    inv = 1.0 / max(1.0, grid_pt)
    small_cap = grid_pt
    buckets: dict[tuple[int, ...], dict] = {}
    for dr in drawings:
        r = dr["rect"]
        is_stroked = 1 if dr.get("color") is not None else 0
        if max(r.width, r.height) <= small_cap:
            key: tuple[int, ...] = (
                0,
                is_stroked,
                int((r.x0 + r.x1) * 0.5 * inv),
                int((r.y0 + r.y1) * 0.5 * inv),
            )
        else:
            key = (
                1,
                is_stroked,
                int(r.x0 * inv),
                int(r.y0 * inv),
                int(r.x1 * inv),
                int(r.y1 * inv),
            )
        existing = buckets.get(key)
        if existing is None:
            buckets[key] = dict(dr)
        else:
            existing["rect"] = existing["rect"] | r
    return list(buckets.values())


def detect_vector_regions(
    ctx: PageContext,
    raster_rects: list[pymupdf.Rect],
    cfg: DetectorConfig = DEFAULT_CONFIG,
) -> tuple[list[pymupdf.Rect], list[dict], int]:
    """Phase 3: Filter page drawings, cluster vector graphics, and classify valid figure clusters."""
    if not ctx.drawings:
        return [], [], 0
    if ctx.budget_exceeded("vector_phase"):
        return [], [], 0
    if len(ctx.drawings) > cfg.max_page_drawings:
        ctx.log(f"vector:skip excessive_drawings count={len(ctx.drawings)} limit={cfg.max_page_drawings}")
        pno = getattr(ctx.page, "number", 0) + 1
        print(
            f"WARNING: Page {pno} has {len(ctx.drawings):,} vector drawings (> {cfg.max_page_drawings:,} limit); "
            f"skipped vector clustering on this page to prevent DoS (render the page and crop the figure with extract_pdf_assets.py render/crop if needed).",
            file=sys.stderr,
        )
        return [], [], 0

    filtered = _filter_drawings(ctx, raster_rects, cfg=cfg)
    if not filtered:
        return [], [], 0
    if len(filtered) > cfg.dense_drawing_downsample_threshold:
        orig_len = len(filtered)
        filtered = _downsample_dense_drawings(filtered, grid_pt=cfg.dense_drawing_grid_pt)
        ctx.log(f"vector:downsample_dense {orig_len}->{len(filtered)}")

    if len(filtered) > cfg.max_clustered_drawings:
        ctx.log(
            f"vector:skip excessive_clustered_drawings count={len(filtered)} limit={cfg.max_clustered_drawings}"
        )
        pno = getattr(ctx.page, "number", 0) + 1
        print(
            f"WARNING: Page {pno} still has {len(filtered):,} vector drawings after downsampling "
            f"(> {cfg.max_clustered_drawings:,} limit); skipped vector clustering on this page to prevent DoS "
            f"(render the page and crop the figure with extract_pdf_assets.py render/crop if needed).",
            file=sys.stderr,
        )
        return [], [], 0

    if ctx.budget_exceeded("cluster_drawings"):
        return [], [], 0
    raw_clusters = ctx.page.cluster_drawings(
        drawings=filtered, x_tolerance=cfg.cluster_tol_x, y_tolerance=cfg.cluster_tol_y
    )
    raw_count = len(raw_clusters)
    kept: list[pymupdf.Rect] = []

    def judge(c: pymupdf.Rect) -> None:
        dec = _evaluate_vector_cluster(ctx, c, filtered, raster_rects, raw_count, cfg=cfg)
        ctx.log(f"vector:{dec.reason} {[round(v, 1) for v in c]}")
        if dec.keep:
            kept.append(c)
        elif dec.reason == "reject:too_small":
            ctx.small_vector_rejects.append(pymupdf.Rect(c))

    for k, c in enumerate(raw_clusters):
        if ctx.budget_exceeded():
            # Clustering is the costly step and it is already paid for; judging a cluster is cheap once the budget
            # is gone (table lookups are skipped). Judge the remaining clusters largest-first, up to a fixed count,
            # instead of dropping figures that were found on a slow page.
            rest = sorted(raw_clusters[k:], key=lambda r: -r.get_area())
            late = rest[: cfg.budget_late_clusters]
            ctx.log(f"budget:late_clusters judged={len(late)}/{len(rest)} kept_before={len(kept)}")
            for c2 in late:
                judge(c2)
            break
        judge(c)
    return kept, filtered, raw_count


def _axis_gap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    """Larger of the horizontal and vertical gaps between two rectangles (0 if they overlap)."""
    return max(max(a.x0, b.x0) - min(a.x1, b.x1), max(a.y0, b.y0) - min(a.y1, b.y1), 0.0)


def _groups_within(rects: list[pymupdf.Rect], gap: float) -> list[list[int]]:
    """Union-find groups (of 2+ members) of rectangles chained by `_axis_gap` <= `gap`."""
    parent = list(range(len(rects)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            if _axis_gap(rects[i], rects[j]) <= gap:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(rects)):
        groups.setdefault(find(i), []).append(i)
    return [m for m in groups.values() if len(m) >= 2]


def rescue_small_vector_pieces(
    ctx: PageContext,
    filtered_drawings: list[dict],
    raster_rects: list[pymupdf.Rect],
    anchors: list[pymupdf.Rect],
    page_raw_clusters: int,
    cfg: DetectorConfig = DEFAULT_CONFIG,
) -> list[pymupdf.Rect]:
    """Phase 3b: regroup figures that the 5 pt clustering split into pieces each rejected as too_small.

    Grid cells, dotted schematics, legend marks and vector-drawn tick labels often sit more than 5 pt apart,
    so every piece fails `min_dim` on its own. Pieces not already inside an `anchors` rect (current
    candidates and recovered vectors) are chained with each other and with the anchors when their gap is
    <= `small_rescue_gap`; pieces touching prose (captions, sentences: equation bars and radicals) are left
    out. A group is skipped when it chains two anchors, when it has no anchor and no figure caption of its
    own (catalog headings drawn as outlines), or when its union swallows a caption. Otherwise the union must
    pass the whole `_VECTOR_CLUSTER_RULES` chain; kept unions are returned so the normal touch/caption merge
    steps fold them into the figure they belong to.
    """
    if ctx.budget_exceeded("rescue_small"):
        return []
    covered = [pymupdf.Rect(r) for r in anchors]
    pieces = [s for s in ctx.small_vector_rejects if not any(c.contains(s) for c in covered)]
    if not pieces or len(pieces) > cfg.small_rescue_max_pieces:
        return []
    prose = [tb.rect for tb in ctx.text_blocks if _blocks_axis_labels(tb)]
    pieces = [s for s in pieces if not any(s.intersects(p + (-0.5, -0.5, 0.5, 0.5)) for p in prose)]
    captions = [tb.rect for tb in ctx.text_blocks if tb.kind != "text"]
    # Self-contained framed figure cards (whose own fig_caption sits inside their border) must not pull in
    # adjacent tiny callout/QR boxes sitting outside their frame.
    chainable_anchors = [
        c for c in covered if not any(_is_inner_caption(c, fc.rect) for fc in ctx.fig_captions)
    ]
    rects = chainable_anchors + pieces
    n_anchors = len(chainable_anchors)
    rescued: list[pymupdf.Rect] = []
    for members in _groups_within(rects, cfg.small_rescue_gap):
        if ctx.budget_exceeded("rescue_small_loop"):
            break
        if all(i < n_anchors for i in members):
            continue
        if sum(i < n_anchors for i in members) >= 2:
            # Pieces chaining two figures (dashed separators, heading bars, icons on catalog pages): the
            # normal merge steps decide whether those figures belong together, not the rescue.
            ctx.log(f"vector:rescue_small:skip two_anchors members={len(members)}")
            continue
        union = pymupdf.Rect(rects[members[0]])
        for i in members[1:]:
            union |= rects[i]
        swallowed = [p for p in captions if union.contains((p.tl + p.br) / 2)]
        if any(not any(rects[i].contains((p.tl + p.br) / 2) for i in members) for p in swallowed):
            # The pieces bridge two figures across the caption between them.
            ctx.log(f"vector:rescue_small:skip prose_inside {[round(v, 1) for v in union]} members={len(members)}")
            continue
        if not any(i < n_anchors for i in members) and not _ClusterFeatures(
            ctx, union, filtered_drawings, raster_rects, page_raw_clusters, cfg
        ).has_fig_cap:
            # A new figure made only of pieces needs its own caption: on catalog pages the pieces are
            # often headings drawn as outlines.
            ctx.log(f"vector:rescue_small:skip uncaptioned {[round(v, 1) for v in union]} members={len(members)}")
            continue
        dec = _evaluate_vector_cluster(ctx, union, filtered_drawings, raster_rects, page_raw_clusters, cfg=cfg)
        ctx.log(f"vector:rescue_small:{dec.reason} {[round(v, 1) for v in union]} members={len(members)}")
        if dec.keep:
            rescued.append(union)
    return rescued
