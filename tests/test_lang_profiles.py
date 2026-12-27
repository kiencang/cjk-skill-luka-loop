"""Isolated CJK language profiles (zh/ja/ko/auto) and shared geometric backdrop/banner fixes."""

from __future__ import annotations

import os
import sys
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

        # Japanese profile accepts JA + EN, rejects parenthesized subpanel inline prose, ignores KO & Simplified 图.
        self.assertEqual(_classify_text_block("図表Ⅰ-1-2-1 パラメータ数の推移", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("第１－１－１図 実質ＧＤＰの推移", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("図6 (a) 二段燃焼率と排ガスNOxの関係", JA_PROFILE), "fig_caption")
        self.assertEqual(_classify_text_block("図6 (a)に二段燃焼率と排ガスNOx の関係を", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("図10(a)から，石炭専焼でも", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("図13(a)，図13(b)に火炉出口における", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("図（２）（３））38。", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("그림 1 연구 모형", JA_PROFILE), "text")
        self.assertEqual(_classify_text_block("图1 模型结构", JA_PROFILE), "text")

        # Korean profile accepts KO + EN, rejects subpanel inline prose, ignores ZH/JA-only captions.
        self.assertEqual(_classify_text_block("[그림 3-1] 공연수요의 가격탄력성", KO_PROFILE), "fig_caption")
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


if __name__ == "__main__":
    unittest.main()
