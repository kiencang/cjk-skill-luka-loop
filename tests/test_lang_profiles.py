"""Isolated CJK language profiles (zh/ja/ko/auto) and shared geometric backdrop/banner fixes."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "scripts" / "luka"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pymupdf  # noqa: E402
from figure_detector import (  # noqa: E402
    AUTO_PROFILE,
    JA_PROFILE,
    KO_PROFILE,
    ZH_PROFILE,
    _classify_text_block,
    get_language_profile,
)
from figure_detector.caption_match import _is_inner_caption  # noqa: E402
from figure_detector.lang_profiles import count_words_auto, count_words_cjk, count_words_ko  # noqa: E402
from figure_detector.pipeline import _run_page_pipeline  # noqa: E402


class TestLanguageProfileIsolation(unittest.TestCase):
    def test_profile_registry(self) -> None:
        self.assertIs(get_language_profile("zh"), ZH_PROFILE)
        self.assertIs(get_language_profile("JA"), JA_PROFILE)
        self.assertIs(get_language_profile("ko"), KO_PROFILE)
        self.assertIs(get_language_profile("auto"), AUTO_PROFILE)
        self.assertIs(get_language_profile("unknown"), AUTO_PROFILE)
        self.assertIs(get_language_profile(None), AUTO_PROFILE)

    def test_caption_classification_is_isolated_per_language(self) -> None:
        # Chinese profile accepts ZH + EN, ignores JA-only and KO-only captions.
        self.assertEqual(_classify_text_block("图1 模型结构", ZH_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("圖3-2 歷年產檢平均利用率", ZH_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("Figure 1 Architecture", ZH_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("図1 モデル構造", ZH_PROFILE), "text")
        self.assertEqual(_classify_text_block("그림 1 연구 모형", ZH_PROFILE), "text")
        self.assertEqual(_classify_text_block("图1-a）。3024 个仓储平台来自84 个国家", ZH_PROFILE), "text")
        self.assertEqual(_classify_text_block("图11\u20116 展示了数组插入元素的操作流程。", ZH_PROFILE), "text")
        self.assertEqual(_classify_text_block("图11\u20116 单次插入操作", ZH_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("図11\u20102に結果を示す。", JA_PROFILE), "text")

        # Japanese profile accepts JA + EN, rejects parenthesized subpanel inline prose, ignores KO & Simplified 图.
        self.assertEqual(_classify_text_block("図表Ⅰ-1-2-1 パラメータ数の推移", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("第１－１－１図 実質ＧＤＰの推移", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("図6 (a) 二段燃焼率と排ガスNOxの関係", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("図6 (a)に二段燃焼率と排ガスNOx の関係を", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("図10(a)から，石炭専焼でも", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("図13(a)，図13(b)に火炉出口における", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("図（２）（３））38。", JA_PROFILE), "text")
        # Japanese white-paper caption formats (Roman/alpha, Column, Reference, multi-level number-first, Forestry).
        self.assertEqual(_classify_text_block("第 I-2-2-7 図 鉱工業生産の推移", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("コラム３－１－３図 年齢階級別の実質等価消費", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("【コラム２－２図 フルタイム労働者の賃金プレミアム】", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("第1-3-8参考1図 生産年齢人口の推移", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("3-2-4-1図 少年院入院者の人員の推移", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("1-4-3②図 価格交渉・価格転嫁の動向", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("資料 特-6 スギ花粉飛散総数の推移", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("3-2-4-1図は、少年院入院者の推移を見たものである。", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("資料：総務省「労働力調査」", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("3-2-4-1図 少年院入院者の人員の推移", ZH_PROFILE), "text")
        self.assertEqual(_classify_text_block("그림 1 연구 모형", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("图1 模型结构", JA_PROFILE), "text")

        # Korean profile accepts KO + EN (including appendix 부록), rejects subpanel inline prose, ignores ZH/JA.
        self.assertEqual(_classify_text_block("[그림 3-1] 공연수요의 가격탄력성", KO_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("부록 그림 4. 계속", KO_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("부록 표 2-1 지역별 현황", KO_PROFILE), "tab_caption")
        self.assertEqual(_classify_text_block("부록 그림 4. 계속", ZH_PROFILE), "text")
        self.assertEqual(_classify_text_block("<표 2-1> 평균 티켓가격", KO_PROFILE), "tab_caption")
        self.assertEqual(_classify_text_block("그림 1(a)에서 확인되는 바와 같이", KO_PROFILE), "text")
        self.assertEqual(_classify_text_block("图1 模型结构", KO_PROFILE), "text")
        self.assertEqual(_classify_text_block("図1 モデル構造", KO_PROFILE), "text")

        # AUTO accepts all three languages.
        self.assertEqual(_classify_text_block("图1 模型结构", AUTO_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("図1 モデル構造", AUTO_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("그림 1 연구 모형", AUTO_PROFILE), "fig_caption")

    def test_toc_list_of_figures_entries_are_not_captions(self) -> None:
        self.assertEqual(_classify_text_block("第１－１－１図 ＧＤＰの推移 ························ ８", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("图 1.1 气候变化趋势 ………… 12", ZH_PROFILE), "text")
        self.assertEqual(_classify_text_block("그림 1 연구 모형 ...... 5", KO_PROFILE), "text")
        self.assertEqual(_classify_text_block("Figure 1 System overview . . . . . . 14", AUTO_PROFILE), "text")

    def test_inner_caption_rejects_caption_pills_and_page_tall_backdrops(self) -> None:
        # Real framed chart card with top inner banner -> True (even when ticks merge into caption bbox).
        self.assertTrue(_is_inner_caption(pymupdf.Rect(60, 80, 532, 285), pymupdf.Rect(72, 88, 420, 102)))
        self.assertTrue(_is_inner_caption(pymupdf.Rect(60, 80, 532, 285), pymupdf.Rect(72, 88, 420, 240)))
        # Thin decorative caption pill wrapping only the caption text -> False.
        self.assertFalse(_is_inner_caption(pymupdf.Rect(85, 565, 312, 597), pymupdf.Rect(92, 555, 295, 601)))
        self.assertFalse(_is_inner_caption(pymupdf.Rect(335, 752, 522, 770), pymupdf.Rect(329, 757, 475, 769)))
        # Giant page-tall backdrop with a mid-page caption 172 pt below its top -> False.
        self.assertFalse(_is_inner_caption(pymupdf.Rect(0, 68, 533, 789), pymupdf.Rect(75, 241, 305, 254)))

    def test_korean_word_count_is_calibrated_to_english_thresholds(self) -> None:
        # Short 1-2 syllable Korean labels stay at 1 word per token.
        self.assertEqual(count_words_ko("평균 점수"), 2)
        self.assertEqual(count_words_ko("서울"), 1)
        # Full-column Korean body line stays above label thresholds (> 8) even when space-separated or glued.
        ko_prose = "업들이 프로토 타입이나 시제품 생산시 필요한 금형비"
        self.assertGreaterEqual(count_words_ko(ko_prose), 10)
        self.assertEqual(count_words_auto(ko_prose), count_words_ko(ko_prose))
        glued_prose = "컨트롤러이며, 제자리걸음인지를위해사용되는트래커역시"
        self.assertGreaterEqual(count_words_ko(glued_prose), 12)
        # Spaceless Chinese/Japanese still uses character ratio (1.7 chars/word).
        zh_line = "天池伤科为东北地区骨伤学派的代表流派"
        self.assertEqual(count_words_auto(zh_line), count_words_cjk(zh_line))
        self.assertGreater(count_words_cjk(ko_prose), count_words_ko(ko_prose))


class TestGeometricBackdropBannerAndProfiles(unittest.TestCase):
    def setUp(self) -> None:
        if os.environ.get("LUKA_FORCE_COMPAT", "").strip().lower() in ("1", "true", "yes"):
            self.skipTest("PyMuPDF test, skipped under LUKA_FORCE_COMPAT=1")

    @staticmethod
    def _png_bytes(w: int, h: int, color: tuple[int, int, int]) -> bytes:
        import io

        buf = io.BytesIO()
        Image.new("RGB", (w, h), color).save(buf, format="PNG")
        return buf.getvalue()

    def test_tiled_full_width_horizontal_strips_behind_text_are_skipped(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=540, height=740)
        strip_png = self._png_bytes(540, 75, (235, 240, 248))
        # 6 full-width strips tiled seamlessly from y=100..550 (61% of page height) behind table/body text.
        for i in range(6):
            y0 = 100 + i * 75
            page.insert_image(pymupdf.Rect(0, y0, 540, y0 + 75), stream=strip_png, keep_proportion=False)
        for i in range(12):
            page.insert_text(
                (50, 130 + i * 32),
                f"Row {i + 1}: statistical table column values and descriptive text entries across page",
                fontsize=10,
            )
        _ctx, candidates, _ = _run_page_pipeline(page, profile=KO_PROFILE)
        doc.close()
        self.assertEqual(candidates, [])

    def test_thin_section_heading_banner_below_prior_caption_is_skipped(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        # Real map above with its caption right above a thin 22pt chapter-heading blue banner.
        map_png = self._png_bytes(240, 140, (60, 120, 180))
        page.insert_image(pymupdf.Rect(80, 110, 515, 285), stream=map_png)
        page.insert_text((150, 308), "图 1.9 2024年全国森林热源点分布", fontname="china-s", fontsize=9.5)
        banner_png = self._png_bytes(400, 22, (30, 95, 175))
        page.insert_image(pymupdf.Rect(46, 326, 550, 348), stream=banner_png)
        page.insert_text(
            (64, 342),
            "四、2000—2024年全国91%区域植被生态改善，生态服务功能提升",
            fontname="china-s",
            fontsize=11,
            color=(1, 1, 1),
        )
        _ctx, candidates, _ = _run_page_pipeline(page, profile=ZH_PROFILE)
        doc.close()
        self.assertEqual(len(candidates), 1, [c.rect for c in candidates])
        self.assertLess(candidates[0].rect.y1, 300.0)

    def test_japanese_centered_subtitle_below_left_caption_links_figure(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 410), "第１－１－14図　新設住宅着工数等", fontname="japan", fontsize=9.5)
        # Centered takeaway subtitle right below the left-aligned caption (barely overlapping caption x-range).
        page.insert_text((226, 422), "住宅の新設着工戸数は弱含みが続く", fontname="japan", fontsize=9.0)
        shape = page.new_shape()
        for i in range(5):
            shape.draw_rect(pymupdf.Rect(95 + i * 35, 510 - i * 16, 118 + i * 35, 580))
        shape.draw_line((85, 580), (285, 580))
        shape.draw_line((85, 580), (85, 445))
        shape.finish(color=(0, 0, 0), fill=(0.25, 0.5, 0.8))
        shape.commit()
        ctx, candidates, _ = _run_page_pipeline(page, profile=JA_PROFILE)
        doc.close()
        self.assertEqual(len(candidates), 1)
        self.assertIsNotNone(candidates[0].caption_idx)
        self.assertIn("第１－１－14図", ctx.fig_captions[candidates[0].caption_idx].text)

    def test_framed_inner_caption_card_does_not_absorb_external_tiny_badges(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        shape = page.new_shape()
        # Self-contained framed chart (y=80..285) with inner caption.
        shape.draw_rect(pymupdf.Rect(60, 80, 532, 285))
        for i in range(6):
            shape.draw_rect(pymupdf.Rect(100 + i * 60, 210 - i * 15, 135 + i * 60, 255))
        shape.draw_line((90, 255), (480, 255))
        shape.finish(color=(0, 0, 0), fill=(0.25, 0.5, 0.8))
        # Tiny decorative badge + QR box 13 pt below the card border (separate drawing objects,
        # outside 10 pt initial cluster gap, inside small_rescue_gap=22 pt).
        shape.draw_rect(pymupdf.Rect(60, 298, 92, 325))
        shape.finish(color=(0, 0, 0), fill=(0.25, 0.5, 0.8))
        shape.draw_rect(pymupdf.Rect(500, 298, 532, 325))
        shape.finish(color=(0, 0, 0), fill=(0.25, 0.5, 0.8))
        shape.commit()
        page.insert_text((72, 98), "図表Ⅰ-1-2-4 AI活力ランキング上位10カ国（2023年）", fontname="japan", fontsize=9.5)
        ctx, candidates, _ = _run_page_pipeline(page, profile=JA_PROFILE)
        doc.close()
        self.assertEqual(len(candidates), 1)
        self.assertLessEqual(candidates[0].rect.y1, 290.0, f"absorbed external badge below frame: {candidates[0].rect}")

    def test_top_running_header_banner_does_not_steal_caption_from_chart_below(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        header_png = self._png_bytes(595, 90, (225, 240, 215))
        page.insert_image(pymupdf.Rect(0, 0, 595, 90), stream=header_png, keep_proportion=False)
        page.insert_text((520, 62), "健康照護 04", fontname="china-t", fontsize=10)
        page.insert_text((88, 120), "圖4-4 歷年各科醫師人數", fontname="china-t", fontsize=10)
        shape = page.new_shape()
        for i in range(6):
            shape.draw_rect(pymupdf.Rect(110 + i * 55, 260 - i * 18, 138 + i * 55, 315))
        shape.draw_line((95, 315), (460, 315))
        shape.draw_line((95, 315), (95, 160))
        shape.finish(color=(0, 0, 0), fill=(0.35, 0.65, 0.35))
        shape.commit()
        ctx, candidates, _ = _run_page_pipeline(page, profile=ZH_PROFILE)
        doc.close()
        self.assertEqual(len(candidates), 1, [c.rect for c in candidates])
        self.assertGreater(candidates[0].rect.y0, 140.0)
        self.assertIsNotNone(candidates[0].caption_idx)
        self.assertIn("圖4-4", ctx.fig_captions[candidates[0].caption_idx].text)

    def test_vertical_side_chapter_rail_and_multiline_section_box_are_skipped(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        # Right-edge vertical thumb-index rail (flush at x1=pw, width=72pt, height=620pt).
        rail_png = self._png_bytes(72, 620, (120, 175, 110))
        page.insert_image(pymupdf.Rect(523, 60, 595, 680), stream=rail_png, keep_proportion=False)
        # Left-edge chapter tab ("第\n3\n部", flush at x0=0).
        tab_png = self._png_bytes(130, 70, (150, 150, 150))
        page.insert_image(pymupdf.Rect(0, 345, 130, 415), stream=tab_png, keep_proportion=False)
        page.insert_text((14, 368), "第", fontname="japan", fontsize=11)
        page.insert_text((14, 384), "3", fontname="japan", fontsize=11)
        page.insert_text((14, 400), "部", fontname="japan", fontsize=11)
        # Multi-line colored section-heading banner box (h=64pt >= min_raster_dim), separated from right rail.
        sec_png = self._png_bytes(245, 64, (220, 40, 120))
        page.insert_image(pymupdf.Rect(255, 290, 500, 354), stream=sec_png, keep_proportion=False)
        page.insert_text((265, 310), "第3節", fontname="japan", fontsize=10, color=(1, 1, 1))
        page.insert_text((265, 328), "カーボンニュートラル実現に向けた", fontname="japan", fontsize=11, color=(1, 1, 1))
        page.insert_text((265, 344), "次世代エネルギー革新技術の動向", fontname="japan", fontsize=11, color=(1, 1, 1))
        _ctx, candidates, _ = _run_page_pipeline(page, profile=JA_PROFILE)
        doc.close()
        self.assertEqual(candidates, [])

    def test_isolated_table_column_slice_and_cross_table_are_rejected(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=556, height=754)
        # Open-sided horizontal-ruled table: 4 gray shaded cells in col 1 (x=74..130) + horizontal rules
        # spanning x=74..482 + prose bullets in col 2 (x=140..475).
        for row in range(4):
            y0 = 130 + row * 38
            page.draw_rect(pymupdf.Rect(74, y0, 130, y0 + 38), color=None, fill=(0.9, 0.9, 0.9))
            page.insert_text((80, y0 + 22), f"Row{row + 1}", fontsize=9)
            page.insert_text(
                (142, y0 + 22),
                f"Detailed policy description bullet item number {row + 1} for table row",
                fontsize=9,
            )
        for row in range(5):
            y = 130 + row * 38
            page.draw_line((74, y), (482, y), color=(0, 0, 0), width=0.6)
        # Simple 2-line LaTeX cross table (`{c|cc}`) at y=600..650.
        page.draw_line((232, 617), (336, 617), color=(0, 0, 0), width=0.5)
        page.draw_line((263, 600), (263, 617), color=(0, 0, 0), width=0.5)
        page.draw_line((263, 617), (263, 634), color=(0, 0, 0), width=0.5)
        page.draw_line((263, 634), (263, 650), color=(0, 0, 0), width=0.5)
        page.insert_text((268, 612), "Count  Share", fontsize=9)
        page.insert_text((238, 629), "Male   30  71%", fontsize=9)
        page.insert_text((238, 646), "Female 12  29%", fontsize=9)
        _ctx, candidates, _ = _run_page_pipeline(page, profile=KO_PROFILE)
        doc.close()
        self.assertEqual(candidates, [])

    def test_compat_preserves_axis_aligned_straight_lines_with_cropbox_inset(self) -> None:
        if not all(importlib.util.find_spec(m) is not None for m in ("pypdf", "pdfplumber")):
            self.skipTest("pypdf/pdfplumber not installed")
        import _pymupdf_compat as compat

        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "cropped_axes.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=612, height=792)
            # Non-zero CropBox inset triggers the dx/dy page-bounds filter in `_pymupdf_compat.get_drawings()`.
            page.set_cropbox(pymupdf.Rect(18, 18, 594, 774))
            # Vertical Y-axis (x0 == x1) and horizontal X-axis (y0 == y1) inside the visible CropBox.
            page.draw_line((120, 140), (120, 280), color=(0, 0, 0), width=0.4)
            page.draw_line((120, 280), (340, 280), color=(0, 0, 0), width=0.4)
            doc.save(str(pdf_path))
            doc.close()

            cdoc = compat.open(str(pdf_path))
            try:
                drawings = cdoc[0].get_drawings()
            finally:
                cdoc.close()
            v_axes = [dr for dr in drawings if dr["rect"].width == 0.0 and dr["rect"].height >= 120.0]
            h_axes = [dr for dr in drawings if dr["rect"].height == 0.0 and dr["rect"].width >= 200.0]
            self.assertEqual(len(v_axes), 1, f"vertical axis dropped: {drawings}")
            self.assertEqual(len(h_axes), 1, f"horizontal axis dropped: {drawings}")

    def test_japanese_ambiguous_zuhyou_table_is_rejected_while_chart_is_kept(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        # Framed 4x4 pure data table labeled with Japanese "図表" (no curves, no colored bars).
        page.draw_rect(pymupdf.Rect(63, 180, 535, 340), color=(0.5, 0.5, 0.5), fill=None)
        page.insert_text((72, 200), "図表Ⅱ-1-12-3 営業損益の推移", fontname="japan", fontsize=9.5)
        for r in range(5):
            y = 220 + r * 26
            page.draw_line((72, y), (520, y), color=(0, 0, 0), width=0.5)
        for c in range(5):
            x = 72 + c * 112
            page.draw_line((x, 220), (x, 324), color=(0, 0, 0), width=0.5)
        headers = ("Year", "2021", "2022", "2023")
        for c, htxt in enumerate(headers):
            page.insert_text((82 + c * 112, 237), htxt, fontsize=9)
        for r in range(3):
            for c in range(4):
                page.insert_text((82 + c * 112, 263 + r * 26), f"{100 + r * 10 + c}", fontsize=9)
        _ctx, candidates, _ = _run_page_pipeline(page, profile=JA_PROFILE)
        doc.close()
        self.assertEqual(candidates, [])

    def test_korean_wrapped_sentence_tail_above_raster_is_not_absorbed(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=556, height=754)
        page.insert_text((103, 276), "17.1%) 등 순임", fontname="korea", fontsize=9.5)
        pie_png = self._png_bytes(320, 160, (70, 130, 190))
        page.insert_image(pymupdf.Rect(116, 295, 453, 458), stream=pie_png, keep_proportion=False)
        page.insert_text((170, 476), "[그림 3-5] 부처별 신규사업 현황", fontname="korea", fontsize=9.5)
        _ctx, candidates, _ = _run_page_pipeline(page, profile=KO_PROFILE)
        doc.close()
        self.assertEqual(len(candidates), 1)
        self.assertGreaterEqual(candidates[0].rect.y0, 290.0, f"absorbed Korean prose tail: {candidates[0].rect}")

    def test_chinese_above_caption_bridges_subtitle_plus_subpanel_row_and_absorbs_swatch_legend(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=612, height=792)
        # 1) Above caption + 1-line subtitle + 1-line "a) ... b) ..." subpanel header row above bar chart.
        page.insert_text((71, 298), "图 0.7 岗位流失对劳动力影响分布", fontname="china-s", fontsize=9.5)
        page.insert_text((130, 316), "CGE情景下相对于2018年流失与增加岗位的分布假设特征不变", fontname="china-s", fontsize=8.5)
        page.insert_text(
            (72, 334),
            "a) 收缩行业的工人特征（相对于2018年的百分比变化）  b) 扩张行业的工人特征（相对2018年的百分比变化）",
            fontname="china-s",
            fontsize=8.0,
        )
        for i in range(6):
            page.draw_rect(pymupdf.Rect(98 + i * 32, 348 + i * 6, 120 + i * 32, 460), color=(0, 0, 0), fill=(0.2, 0.5, 0.8))
        page.draw_line((90, 460), (295, 460), color=(0, 0, 0), width=1.0)
        page.draw_line((90, 348), (90, 460), color=(0, 0, 0), width=1.0)
        # 2) Right-side legend bridged by colored 4x4 swatch squares (gap ~25 pt > label_gap_right=20 pt).
        page.draw_rect(pymupdf.Rect(312, 400, 316, 404), color=None, fill=(0.85, 0.35, 0.45))
        page.insert_text((320, 405), "国际航空", fontname="china-s", fontsize=8.0)
        page.draw_rect(pymupdf.Rect(312, 416, 316, 420), color=None, fill=(0.35, 0.45, 0.85))
        page.insert_text((320, 421), "国际海运", fontname="china-s", fontsize=8.0)
        ctx, candidates, _ = _run_page_pipeline(page, profile=ZH_PROFILE)
        doc.close()
        self.assertEqual(len(candidates), 1)
        self.assertIsNotNone(candidates[0].caption_idx)
        self.assertIn("图 0.7", ctx.fig_captions[candidates[0].caption_idx].text)
        self.assertGreaterEqual(candidates[0].rect.x1, 350.0, f"missed right legend: {candidates[0].rect}")

    def test_japanese_horizontal_bar_long_left_survey_labels_are_not_sliced(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        page.insert_text((65, 92), "図表Ⅱ-1-11-17 デジタル化に関して現在認識している課題や障壁", fontname="japan", fontsize=9.5)
        # Horizontal bar chart at x=220..480, y=110..320 with short and long (10-11 word) left survey labels.
        page.draw_line((220, 110), (220, 320), color=(0, 0, 0), width=0.8)
        labels = [
            (130, 115, "明確な目的・目標が定まっていない"),
            (165, 165, "規制・制度による障壁"),
            (200, 102, "アナログな文化・価値観が定着している"),
            (235, 190, "人材不足"),
            (270, 108, "デジタル技術の知識・リテラシー不足"),
        ]
        for y, x0, txt in labels:
            page.draw_rect(pymupdf.Rect(220, y - 8, 390, y + 6), color=(0, 0, 0), fill=(0.3, 0.55, 0.85))
            page.insert_text((x0, y + 2), txt, fontname="japan", fontsize=7.5)
        _ctx, candidates, _ = _run_page_pipeline(page, profile=JA_PROFILE)
        doc.close()
        self.assertEqual(len(candidates), 1)
        self.assertLessEqual(candidates[0].rect.x0, 106.0, f"left survey labels sliced: {candidates[0].rect}")


if __name__ == "__main__":
    unittest.main()
