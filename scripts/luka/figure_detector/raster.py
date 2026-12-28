"""Phase 2 — foreground raster regions; scanned-page detection; banner/watermark rejection."""

from __future__ import annotations

from image_ops import _ensure_rgb_or_gray, _find_ink_bounds

from .caption_match import (
    _match_caption,
    _match_caption_scored,
)
from .geometry import (
    _count_words_inside,
    _horiz_overlap,
    _is_edge_ornament,
    _is_full_bleed_edge_strip,
    _is_hero_header_banner,
    _is_page_background,
    _is_vertical_bleed_strip,
    _merge_touching,
    _vert_overlap,
)
from .model import (
    DEFAULT_CONFIG,
    DetectorConfig,
    PageContext,
    pymupdf,
)
from .text import (
    _is_sentence,
    _is_short_axis_label,
    _is_text_heading_banner,
)


def _smask_matches_size(doc, smask_xref: int, width: int, height: int, max_pixels: int) -> bool:
    """Verify via PDF xref dictionary headers (without decoding stream bytes) that `smask_xref` matches `(width, height)`."""
    w_key = doc.xref_get_key(smask_xref, "Width")
    h_key = doc.xref_get_key(smask_xref, "Height")
    if w_key[0] != "int" or h_key[0] != "int":
        return False
    sw, sh = int(w_key[1]), int(h_key[1])
    return sw == width and sh == height and 0 < sw * sh <= max_pixels


def _image_ink_rect(ctx: PageContext, info: dict, cfg: DetectorConfig) -> pymupdf.Rect | None:
    """Page-space bounding box of the non-white pixels of an embedded image, or None if unknown.

    Embedded images often carry wide white margins (scans, exported plots); their placement box then covers
    nearby captions, body text or the running header. The image's own pixels are analysed (not a page render,
    which would also contain text printed over the margin) and mapped through the image's placement matrix,
    which also handles rotated/flipped placements.
    """
    xref = info.get("xref") or 0
    if not xref:
        return None  # inline image: no xref to decode
    w, h = info.get("width") or 0, info.get("height") or 0
    if w <= 0 or h <= 0 or w * h > cfg.raster_trim_max_pixels:
        return None
    doc = ctx.page.parent
    try:
        pix = pymupdf.Pixmap(doc, xref)
        if pix.width <= 0 or pix.height <= 0 or pix.width * pix.height > cfg.raster_trim_max_pixels:
            return None
        smask = doc.xref_get_key(xref, "SMask")
        if smask[0] == "xref" and not pix.alpha:
            sm_xref = int(smask[1].split()[0])
            if _smask_matches_size(doc, sm_xref, pix.width, pix.height, cfg.raster_trim_max_pixels):
                mask = pymupdf.Pixmap(doc, sm_xref)
                if (mask.width, mask.height) == (pix.width, pix.height):
                    pix = pymupdf.Pixmap(pix, mask)  # apply soft mask as alpha
        if pix.width > 1600 or pix.height > 1600:
            # Shrink a private copy: Pixmap(doc, xref) can return the document's cached image, and shrinking that in
            # place changes it for every later reader (its digest no longer matches, so get_image_info loses the xref).
            pix = pymupdf.Pixmap(pix, 1 if pix.alpha else 0)
        while pix.width > 1600 or pix.height > 1600:
            pix.shrink(1)
        pix = _ensure_rgb_or_gray(pix)
        bounds = _find_ink_bounds(pix, threshold=247, step=2)
    except Exception as exc:  # noqa: BLE001 - trimming is optional: any decode problem keeps the original box
        ctx.log(f"raster:trim_failed xref={xref} {type(exc).__name__}: {exc}")
        return None
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    pw, ph = float(pix.width), float(pix.height)
    unit = pymupdf.Rect(max(0, x0 - 2) / pw, max(0, y0 - 2) / ph, min(pw, x1 + 3) / pw, min(ph, y1 + 3) / ph)
    return unit * pymupdf.Matrix(info["transform"])


def _reattach_overlaid_labels(ctx: PageContext, original: pymupdf.Rect, trimmed: pymupdf.Rect) -> pymupdf.Rect:
    """Re-include short label text (axis titles, ticks, panel letters) printed over the trimmed white margin.

    Plots exported as images frequently get their axis labels as real PDF text drawn on top of the image's white
    border. Those blocks lie inside the original placement box and belong to the figure; captions, prose and the
    running header/footer in the page margins do not.
    """
    top_band = ctx.page_rect.y0 + 0.10 * ctx.ph  # running headers sit in the top ~10%
    bottom_band = ctx.page_rect.y1 - 0.06 * ctx.ph
    inside = pymupdf.Rect(original.x0 - 1.0, original.y0 - 1.0, original.x1 + 1.0, original.y1 + 1.0)
    out = pymupdf.Rect(trimmed)
    for tb in ctx.text_blocks:
        r = tb.rect
        if tb.kind != "text" or not inside.contains(r) or trimmed.contains(r):
            continue
        if r.y1 <= top_band or r.y0 >= bottom_band or ctx.is_running_head(r):
            continue
        if _is_short_axis_label(tb, vertical_ok=True, profile=ctx.profile):
            out |= r
    return out


def _find_tiled_backdrop_indices(
    rects: list[pymupdf.Rect | None], ctx: PageContext, cfg: DetectorConfig
) -> set[int]:
    """Identify indices of full-width horizontal raster strips tiled seamlessly behind tables/text.

    Word/HWP/InDesign exports sometimes slice a single page-wide table or backdrop image into 4-10
    stacked horizontal strips (`width >= 0.90 * pw`, `height <= 0.22 * ph`). White-margin trimming
    breaks their touching edges so individual top/bottom strips would otherwise leak as bogus figures.
    """
    strip_idxs = [
        i
        for i, r in enumerate(rects)
        if r is not None and r.width >= 0.90 * ctx.pw and 0.0 < r.height <= 0.22 * ctx.ph
    ]
    if len(strip_idxs) < 3:
        return set()
    strip_idxs.sort(key=lambda i: rects[i].y0)  # type: ignore[union-attr]
    runs: list[list[int]] = [[strip_idxs[0]]]
    for idx in strip_idxs[1:]:
        prev = rects[runs[-1][-1]]
        cur = rects[idx]
        assert prev is not None and cur is not None
        if cur.y0 - prev.y1 <= 2.0 and _horiz_overlap(prev, cur) >= 0.85 * ctx.pw:
            runs[-1].append(idx)
        else:
            runs.append([idx])

    skipped: set[int] = set()
    for run in runs:
        if len(run) < 3:
            continue
        union = pymupdf.Rect(rects[run[0]])  # type: ignore[arg-type]
        for idx in run[1:]:
            union |= rects[idx]  # type: ignore[arg-type]
        if union.height < 0.55 * ctx.ph:
            continue
        if _match_caption(union, ctx.fig_captions, ctx.text_blocks, cfg, profile=ctx.profile) is not None:
            continue
        overlaid_words = sum(
            tb.word_count
            for tb in ctx.text_blocks
            if (tb.rect & union).get_area() >= 0.5 * max(1.0, tb.rect.get_area())
        )
        if overlaid_words >= 20:
            ctx.log(f"raster:skip tiled_horizontal_backdrop count={len(run)} {union}")
            skipped.update(run)
    return skipped


def _count_overlaid_words_cjk(rect: pymupdf.Rect, ctx: PageContext) -> int:
    """Count words inside `rect`, falling back to CJK-aware counting for spaceless Han/Kana prose."""
    n = _count_words_inside(rect, ctx.word_rects)
    if n >= 6:
        return n
    cjk_n = 0
    for w in ctx.words:
        wr = pymupdf.Rect(w[:4])
        if rect.contains(wr) or (rect & wr).get_area() >= 0.5 * max(1e-6, wr.get_area()):
            cjk_n += ctx.profile.count_words(str(w[4]))
    return max(n, cjk_n)


def _is_raster_table_under_caption(rect: pymupdf.Rect, ctx: PageContext) -> bool:
    """True for an uncaptioned wide raster pasted directly below a table caption with no intervening rows.

    Catches screenshot/image tables placed under `表1` / `表一` / `付表1` / `Table 1` / `표 1` while
    protecting real photos embedded inside table cells (which sit below text rows of the table).
    """
    if not ctx.tab_captions or rect.width < 0.45 * ctx.pw or rect.height < 40.0:
        return False
    for tc in ctx.tab_captions:
        gap_y = rect.y0 - tc.rect.y1
        if not (-4.0 <= gap_y <= 32.0):
            continue
        tc_cx = 0.5 * (tc.rect.x0 + tc.rect.x1)
        aligned_x = (
            _horiz_overlap(rect, tc.rect) >= 0.35 * min(rect.width, tc.rect.width)
            or (rect.x0 - 20.0 <= tc_cx <= rect.x1 + 20.0)
        )
        if not aligned_x:
            continue
        has_intervening_text = any(
            tb.rect != tc.rect
            and tb.rect.y0 >= tc.rect.y1 - 1.0
            and tb.rect.y1 <= rect.y0 + 2.0
            and _horiz_overlap(tb.rect, rect) >= 15.0
            for tb in ctx.text_blocks
        )
        if not has_intervening_text:
            return True
    return False


def detect_raster_regions(
    ctx: PageContext, cfg: DetectorConfig = DEFAULT_CONFIG
) -> tuple[list[pymupdf.Rect], bool]:
    """Phase 2: Collect foreground raster regions and report whether a full-page image exists."""
    raw_rects: list[pymupdf.Rect] = []
    has_full_page_img = False

    # Inline images (BI..EI) carry no xref and cannot be trimmed via Pixmap(doc, xref); skip costly xref matching
    # when the page has no image XObjects at all (e.g. pages tiled with thousands of inline images).
    has_xobjects = bool(ctx.page.get_images(full=False))
    infos = ctx.page.get_image_info(xrefs=has_xobjects)
    clipped_rects: list[pymupdf.Rect | None] = []
    trim_candidates = 0
    for info in infos:
        r = pymupdf.Rect(info["bbox"]) & ctx.page_rect
        if r.is_empty or r.width < 1.0 or r.height < 1.0:
            clipped_rects.append(None)
            continue
        clipped_rects.append(r)
        if info.get("xref") and r.get_area() >= cfg.min_raster_area:
            trim_candidates += 1
    trim_allowed = has_xobjects and trim_candidates <= cfg.raster_trim_max_images
    ctx.image_rects = [pymupdf.Rect(info["bbox"]) & ctx.page_rect for info in infos]
    tiled_skip = _find_tiled_backdrop_indices(clipped_rects, ctx, cfg)

    for idx, info in enumerate(infos):
        r = clipped_rects[idx]
        if r is None or idx in tiled_skip:
            continue
        if _is_page_background(r, ctx.pw, ctx.ph, cfg):
            has_full_page_img = True
            ctx.log(f"raster:skip page_background {r}")
            continue
        if (
            _is_vertical_bleed_strip(r, ctx.page_rect, cfg)
            and _match_caption(r, ctx.fig_captions, ctx.text_blocks, cfg, profile=ctx.profile) is None
        ):
            ctx.log(f"raster:skip vertical_bleed {r}")
            continue
        if (
            ctx.is_repeated_raster(r)
            and _match_caption(r, ctx.fig_captions, ctx.text_blocks, cfg, profile=ctx.profile) is None
        ):
            in_edge_band = r.y1 <= ctx.page_rect.y0 + 0.12 * ctx.ph or r.y0 >= ctx.page_rect.y1 - 0.12 * ctx.ph
            if in_edge_band or _count_overlaid_words_cjk(r, ctx) >= 6:
                ctx.log(f"raster:skip repeated_doc_raster {r}")
                continue
        # Trim white image margins only after the page-background checks above, so a scanned page with white
        # borders is still recognised as a background instead of turning into one giant "figure".
        if trim_allowed and info.get("xref") and r.get_area() >= cfg.min_raster_area:
            if ctx.budget_exceeded("raster_trim"):
                trim_allowed = False
            else:
                ink = _image_ink_rect(ctx, info, cfg)
                if ink is not None:
                    trimmed = ink & r
                    if trimmed.is_empty:
                        ctx.log(f"raster:skip blank_image {r}")
                        continue
                    if trimmed.get_area() < (1.0 - cfg.raster_trim_min_gain) * r.get_area():
                        trimmed = _reattach_overlaid_labels(ctx, r, trimmed)
                        ctx.log(f"raster:trim_white_margin {r} -> {trimmed}")
                        r = trimmed
        raw_rects.append(r)

    merged = _merge_touching(raw_rects, pad=cfg.touch_pad)
    kept: list[pymupdf.Rect] = []
    for r in merged:
        if _is_page_background(r, ctx.pw, ctx.ph, cfg):
            has_full_page_img = True
            ctx.log(f"raster:skip tiled_page_background {r}")
            continue
        is_normal_box = r.width >= cfg.min_raster_dim and r.height >= cfg.min_raster_dim and r.get_area() >= cfg.min_raster_area
        is_banner_strip = (
            min(r.width, r.height) >= cfg.min_strip_short_dim
            and max(r.width, r.height) >= cfg.min_strip_long_dim
            and r.get_area() >= cfg.min_strip_area
        )
        if not (is_normal_box or is_banner_strip):
            continue

        if not is_normal_box and _is_text_heading_banner(r, ctx, cfg):
            ctx.log(f"raster:skip text_heading_banner {r}")
            continue

        cap_idx, cap_side, _ = _match_caption_scored(
            r, ctx.fig_captions, ctx.text_blocks, cfg=cfg, profile=ctx.profile
        )
        has_cap = cap_idx is not None
        if not has_cap and is_normal_box and _is_text_heading_banner(r, ctx, cfg, allow_multiline_box=True):
            ctx.log(f"raster:skip multiline_section_heading_box {r}")
            continue
        if not has_cap and (_is_full_bleed_edge_strip(r, ctx.page_rect, cfg) or _is_hero_header_banner(r, ctx, cfg)):
            ctx.log(f"raster:skip edge_or_hero_banner {r}")
            continue
        if not has_cap and _is_raster_table_under_caption(r, ctx):
            ctx.log(f"raster:skip raster_table_under_caption {r}")
            continue
        if _is_edge_ornament(r, ctx.page_rect, ctx.fig_captions):
            ctx.log(f"raster:skip edge_ornament {r}")
            continue

        if not has_cap or cap_side == "inner":
            if not is_normal_box and not has_cap:
                if r.width < cfg.min_raster_dim and r.height >= 0.45 * ctx.ph:
                    continue
                if any(
                    r.intersects(wr) and _vert_overlap(r, wr) >= 0.45 * min(r.height, wr.height)
                    for wr in ctx.word_rects
                ):
                    ctx.log(f"raster:skip text_overlaid_strip {r}")
                    continue
            elif is_normal_box:
                prose_blocks = [
                    tb
                    for tb in ctx.text_blocks
                    if _is_sentence(tb)
                    and (tb.rect & r).get_area() >= 0.5 * min(tb.rect.get_area(), r.get_area())
                ]
                is_single_col_prose = (
                    _count_words_inside(r, ctx.word_rects) >= 85
                    and any(
                        (tb.rect & r).get_area() >= 0.75 * max(1.0, r.get_area()) and tb.word_count >= 85
                        for tb in prose_blocks
                    )
                )
                if (len(prose_blocks) >= 3 and sum(tb.word_count for tb in prose_blocks) >= 85) or is_single_col_prose:
                    ctx.log(f"raster:skip prose_backdrop_watermark {r}")
                    continue
        kept.append(r)

    return kept, has_full_page_img
