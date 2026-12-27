"""Unit tests for language-organized keyword tables in `book_splitter.lang_keywords`."""

from __future__ import annotations

import dataclasses
import re
import sys
import unittest
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from _book_splitter_helpers import bs  # noqa: E402, F401
from book_splitter import bookmarks, constants, features, lang_keywords, subsplit  # noqa: E402

_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")


def _all_strings(ks: lang_keywords.BookKeywordSet) -> list[str]:
    out: list[str] = []
    for field in dataclasses.fields(ks):
        if field.name == "lang":
            continue
        out.extend(getattr(ks, field.name))
    return out


class TestBookLangKeywords(unittest.TestCase):
    def test_language_tables_are_complete_and_script_isolated(self) -> None:
        self.assertEqual(set(lang_keywords.BOOK_KEYWORDS_BY_LANG), {"zh", "ja", "ko"})

        zh_all = "\n".join(_all_strings(lang_keywords.ZH_KEYWORDS))
        ja_all = "\n".join(_all_strings(lang_keywords.JA_KEYWORDS))
        ko_all = "\n".join(_all_strings(lang_keywords.KO_KEYWORDS))

        # ZH table contains only Chinese (Han) — no Japanese Kana or Korean Hangul.
        self.assertFalse(_KANA_RE.search(zh_all), "ZH_KEYWORDS must not contain Kana")
        self.assertFalse(_HANGUL_RE.search(zh_all), "ZH_KEYWORDS must not contain Hangul")

        # JA table contains Kana and Kanji — no Korean Hangul.
        self.assertTrue(_KANA_RE.search(ja_all), "JA_KEYWORDS must contain Kana terms")
        self.assertFalse(_HANGUL_RE.search(ja_all), "JA_KEYWORDS must not contain Hangul")

        # KO table contains Hangul — no Kana or Han characters.
        self.assertTrue(_HANGUL_RE.search(ko_all), "KO_KEYWORDS must contain Hangul terms")
        self.assertFalse(_KANA_RE.search(ko_all), "KO_KEYWORDS must not contain Kana")
        self.assertFalse(_HAN_RE.search(ko_all), "KO_KEYWORDS must not contain Han characters")

    def test_helpers_deduplicate_shared_entries_deterministically(self) -> None:
        idx_kws = lang_keywords.collect_cjk_keywords("plain_index_keywords")
        self.assertEqual(idx_kws.count("索引"), 1)
        self.assertIn("색인", idx_kws)
        self.assertIn("찾아보기", idx_kws)

        l2_pats = lang_keywords.join_cjk_patterns("l2_numbered_chapter_patterns").split("|")
        self.assertEqual(len(l2_pats), len(set(l2_pats)))

    def test_composed_regexes_cover_zh_ja_ko_and_en(self) -> None:
        # TOC headings
        for sample in ("目录", "總目錄", "目次", "本編目次", "もくじ", "목차", "총목차", "차례", "Table of Contents"):
            self.assertTrue(constants._TOC_HEADING_RE.search(sample), f"TOC heading missed: {sample}")

        # Non-TOC list headings
        for sample in ("插图目录", "专栏目录", "図表目次", "コラム目次", "事例一覧", "그림 목차", "표 차례", "글상자 차례"):
            self.assertTrue(constants._NON_TOC_LIST_RE.search(sample), f"Non-TOC list missed: {sample}")

        # Front matter
        for sample in (
            "《中国史》总前言",
            "院長序",
            "出版说明",
            "はじめに",
            "まえがき",
            "本書で取り上げた事例一覧",
            "머리말",
            "국문요약(full version)",
            "일러두기",
        ):
            self.assertTrue(constants._FRONT_MATTER_RE.match(sample), f"Front matter missed: {sample}")

        # Back matter
        for sample in (
            "第 16 章 附录",
            "6 附錄",
            "参考文献",
            "版權頁",
            "封底",
            "おわりに",
            "用語の説明",
            "付属統計資料",
            "奥付",
            "裏表紙",
            "부록",
            "참고문헌",
            "찾아보기",
            "뒷표지",
        ):
            self.assertTrue(constants._BACK_MATTER_RE.match(sample), f"Back matter missed: {sample}")

        # Chapter-end sections
        for sample in ("本章小结", "思考题", "演習問題", "本章のまとめ", "연습문제", "장 요약"):
            self.assertTrue(constants._CHAPTER_END_SECTION_RE.match(sample), f"Chapter-end missed: {sample}")

        # Bookmark figure/table/box filter
        for sample in ("图 2-1 走势", "表3-2 数据", "专栏1 案例", "第1-2-3図 構成", "コラム2 解説", "그림 1-1", "글상자 3"):
            self.assertTrue(constants._BOOKMARK_FIG_TAB_BOX_RE.match(sample), f"Bookmark box/fig missed: {sample}")

        # Standalone page numbers with CJK units
        for sample in ("第 12 页", "45 頁", "12 ページ", "88 쪽", "99 페이지"):
            self.assertTrue(constants._STANDALONE_PAGE_NUM_RE.match(sample), f"Page num missed: {sample}")

        # Bookmarks L2 & subsplit structural headings + plain keywords in features
        for sample in ("第1章 概論", "제2장 현황"):
            self.assertTrue(bookmarks._NUMBERED_L2_CH_RE.match(sample), f"L2 chapter missed: {sample}")
            self.assertTrue(subsplit._SUBSPLIT_STRUCT_BOLD_RE.match(sample), f"Subsplit struct missed: {sample}")

        for kw in ("参考文献", "參考文獻", "참고문헌", "索引", "색인", "찾아보기"):
            self.assertIn(kw, features._TRAILING_BM_KEYWORDS)


if __name__ == "__main__":
    unittest.main()
