"""Isolated per-language text/caption/word-count profiles for the shared geometric figure detector.

Architecture:
  - ~85-90% of `figure_detector` is language-agnostic PDF geometry (clustering, table checks, raster
    trimming, caption spatial scoring, multi-panel merging, running heads).
  - The remaining ~10-15% (caption prefixes, inline prose citation filters, word counting, section
    headings, axis tick units, chart footer notes, above-caption subtitle policy) differs meaningfully
    between Chinese (`zh`), Japanese (`ja`), and Korean (`ko`).

Each `LanguageProfile` isolates one language's rules (always alongside English `Fig. N`/`Table N`
support for bilingual academic papers) so tuning Japanese never breaks Chinese or Korean, and vice
versa. `AUTO_PROFILE` merges all three for scanned, mixed-language, or unspecified documents.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from cjk_text import CJK_CHARS_PER_WORD, CJK_FILENAME_CHARS, CJK_RX, HAN_KANA_RX, HANGUL_RX

# ---------------------------------------------------------------------------
# Word-counting strategies
# ---------------------------------------------------------------------------

_KO_HANGUL_PER_WORD = 2.0


def count_words_cjk(text: str) -> int:
    """Word count for spaceless CJK scripts (Chinese & Japanese): Han/Kana counted via `CJK_CHARS_PER_WORD`."""
    cjk = len(CJK_RX.findall(text))
    if not cjk:
        return len(text.split())
    latin = len(CJK_RX.sub(" ", text).split())
    return latin + max(1, round(cjk / CJK_CHARS_PER_WORD))


def count_words_ko(text: str) -> int:
    """English-equivalent word count for Korean (Hangul ~2.0 syllables/word, never below whitespace tokens).

    Korean eojeols pack particles/endings onto stems (~1.4-1.6 English words per eojeol) and Korean PDFs
    frequently glue words without spaces. Using ~2.0 Hangul syllables per word keeps short 1-2 syllable
    chart labels at 1 word each while keeping full-column Korean prose calibrated to DocLayNet's
    English word-count guards (labels <= 8, sentences >= 10, paragraphs >= 12).
    """
    if not text:
        return 0
    hk = len(HAN_KANA_RX.findall(text))
    hg = len(HANGUL_RX.findall(text))
    if not hk and not hg:
        return len(text.split())
    rest = len(CJK_RX.sub(" ", text).split())
    cjk_est = (
        rest
        + (max(1, round(hk / CJK_CHARS_PER_WORD)) if hk else 0)
        + (max(1, round(hg / _KO_HANGUL_PER_WORD)) if hg else 0)
    )
    return max(len(text.split()), cjk_est)


def count_words_auto(text: str) -> int:
    """Script-aware default word count: spaceless ratio for Han/Kana, whitespace eojeols for Hangul-only text."""
    if not text:
        return 0
    if HAN_KANA_RX.search(text):
        return count_words_cjk(text)
    if HANGUL_RX.search(text):
        return count_words_ko(text)
    return len(text.split())


# ---------------------------------------------------------------------------
# Shared bracket & number building blocks
# ---------------------------------------------------------------------------


def _wrap_optional_brackets(body: str) -> str:
    """Allow an optional matching pair of CJK or ASCII brackets around a caption label."""
    pairs = (
        (r"<", r">"),
        (r"\[", r"\]"),
        (r"（", r"）"),
        (r"\(", r"\)"),
        (r"〈", r"〉"),
        (r"《", r"》"),
        (r"【", r"】"),
        (r"［", r"］"),
    )
    alts = [rf"{op}\s*{body}\s*{cl}" for op, cl in pairs]
    alts.append(body)
    return rf"^(?:{'|'.join(alts)})"


_CJK_NUM_SEQ = r"[0-9０-９]+(?:\s*[.\-‐‑．－–—−·・][0-9０-９]+)*[a-zA-Z]?"
_CJK_ALPHA_NUM = rf"[A-Z][.\-‐‑．－–—−]?{_CJK_NUM_SEQ}"
_CJK_ROMAN_NUM = (
    r"(?:[Ⅰ-Ⅻⅰ-ⅻ]+|(?:(?i:x?i{1,3}|x?iv|x?vi{0,3}|ix|x))(?![A-Za-z]))"
    rf"(?:\s*[.\-‐‑．－–—−·・]\s*{_CJK_NUM_SEQ})?"
)
_CJK_CAPTION_ID = (
    rf"(?:\s*[\-‐‑－–—−]?\s*(?:{_CJK_NUM_SEQ}|{_CJK_ALPHA_NUM}|{_CJK_ROMAN_NUM})"
    r"|\s*[一二三四五六七八九十百〇]+"
    r"|\s*[（(]\s*(?:[0-9０-９]+|[一二三四五六七八九十]+)\s*[）)])"
    r"(?![0-9０-９])"
)
# Optional inline subpanel suffix immediately following a figure number: "(a)", " (b)", "-a", "(2)(3)"
_OPT_SUBPANEL_REF = (
    r"(?:\s*[（(]\s*(?:[a-zA-Z]|[0-9０-９]{1,2}|[一二三四五六七八九十])\s*[）)]){0,2}"
    r"(?:[\-‐‑－–—−][a-zA-Z])?"
)

# ---------------------------------------------------------------------------
# Chinese (`zh`) patterns
# ---------------------------------------------------------------------------

_ZH_ONLY_FIG_BODY = (
    rf"(?:(?:附|补|補|续|續|参考)?[图圖]{_CJK_CAPTION_ID}"
    rf"|(?:附|补|補)?第\s*(?:{_CJK_NUM_SEQ}|[一二三四五六七八九十百〇]+)\s*[图圖]"
    r"(?:\s*[（(]\s*[0-9０-９a-zA-Z]+\s*[）)])?)"
)
_ZH_ONLY_TAB_BODY = (
    rf"(?:(?:附|补|補|续|續|参考)?表{_CJK_CAPTION_ID}"
    rf"|(?:附|补|補)?第\s*(?:{_CJK_NUM_SEQ}|[一二三四五六七八九十百〇]+)\s*表"
    r"(?:\s*[（(]\s*[0-9０-９a-zA-Z]+\s*[）)])?)"
)
_ZH_ONLY_FIG_RE = re.compile(_wrap_optional_brackets(_ZH_ONLY_FIG_BODY))
_ZH_ONLY_TAB_RE = re.compile(_wrap_optional_brackets(_ZH_ONLY_TAB_BODY))

_ZH_PROSE_BODY = (
    r"(?:\s*[）\)\]］】》〉]"
    r"|\s*(?:所示|显示|顯示|表明|说明|說明|可见|可見|可以看出|给出|給出|列出|展示|反映|描述|对比|對比|比较|比較"
    r"|统计[了出着]|統計[了出着]|归纳[了出着]|歸納[了出着]|总结[了出着]|總結[了出着]|汇总[了出着]|匯總[了出着]"
    r"|绘制[了出着]|繪製[了出着]|描绘[了出着]|描繪[了出着]|呈现[了出着]|呈現[了出着]|揭示[了出着]|记录[了出着]|記錄[了出着]"
    r"|报告[了出着]|報告[了出着])"
    r"|(?:中|为|為|是|和|与|與|及|或|的|、|，|,|。|；|;))"
)
_ZH_ONLY_PROSE_RE = re.compile(rf"^{_OPT_SUBPANEL_REF}{_ZH_PROSE_BODY}")
_ZH_EN_PROSE_RE = re.compile(
    rf"^{_OPT_SUBPANEL_REF}(?:\s*[）\]］】》〉]"
    r"|\s*(?:所示|显示|顯示|表明|说明|說明|可见|可見|可以看出|给出|給出|列出|展示|反映|描述|对比|對比|比较|比較"
    r"|统计[了出着]|統計[了出着]|归纳[了出着]|歸納[了出着]|总结[了出着]|總結[了出着]|汇总[了出着]|匯總[了出着]"
    r"|绘制[了出着]|繪製[了出着]|描绘[了出着]|描繪[了出着]|呈现[了出着]|呈現[了出着]|揭示[了出着]|记录[了出着]|記錄[了出着]"
    r"|报告[了出着]|報告[了出着])"
    r"|(?:中|为|為|是|和|与|與|及|或|的|、|，|。|；))"
)

# ---------------------------------------------------------------------------
# Japanese (`ja`) patterns
# ---------------------------------------------------------------------------

# Multi-level Japanese white-paper number-first prefix (requires >= 1 separator, e.g. "3-2-4-1図", "5-5-7図", "1-4-3②図").
_JA_MULTI_LEVEL_NUM = r"[0-9０-９]+(?:\s*[\-‐‑－–—−.．][0-9０-９]+)+"
# Japanese compound number allowing parenthesized sub-index (e.g. "1-(1)-6", "1-(1)-10").
_JA_PAREN_NUM_SEQ = r"[0-9０-９]+(?:\s*[.\-‐‑．－–—−·・]\s*(?:[0-9０-９]+|[（(][0-9０-９]+[）)]))+[a-zA-Z]?"
# ANRE-style bracketed multi-segment figure code without trailing 図 (e.g. "【第213-1-1】", "【第112-4-1】").
_JA_BRACKET_MULTI_SEG = r"【\s*第\s*[0-9０-９]+(?:\s*[\-‐‑－–—−]\s*[0-9０-９]+){2,}\s*】"
_JA_ONLY_FIG_BODY = (
    rf"(?:(?:附|付|補|続|参考)?(?:図表|図|写真){_CJK_CAPTION_ID}"
    r"|(?:参考)?写真\s*[:：](?=\s*\S)"
    rf"|(?:附|付|補)?第\s*(?:{_JA_PAREN_NUM_SEQ}|{_CJK_ROMAN_NUM}|{_CJK_ALPHA_NUM}|{_CJK_NUM_SEQ}|[一二三四五六七八九十百〇]+)\s*"
    r"(?:(?:参考|付|附)\s*[0-9０-９]*\s*)?(?:図表|図|写真)"
    r"(?:\s*[（(]\s*[0-9０-９a-zA-Z]+\s*[）)])?"
    rf"|{_JA_BRACKET_MULTI_SEG}"
    rf"|【?\s*コラム\s*(?:{_CJK_ROMAN_NUM}|{_CJK_NUM_SEQ})(?:\s*[①-⑳])?\s*(?:図表|図|写真)"
    rf"|{_JA_MULTI_LEVEL_NUM}(?:\s*[①-⑳])?\s*(?:図表|図)"
    r"|資料\s*特[\-‐‑－–—−]\s*[0-9０-９]+)"
)
_JA_ONLY_TAB_BODY = (
    rf"(?:(?:附|付|補|続|参考)?表{_CJK_CAPTION_ID}"
    rf"|(?:附|付|補)?第\s*(?:{_JA_PAREN_NUM_SEQ}|{_CJK_ROMAN_NUM}|{_CJK_ALPHA_NUM}|{_CJK_NUM_SEQ}|[一二三四五六七八九十百〇]+)\s*"
    r"(?:(?:参考|付|附)\s*[0-9０-９]*\s*)?表"
    r"(?:\s*[（(]\s*[0-9０-９a-zA-Z]+\s*[）)])?"
    rf"|【?\s*コラム\s*(?:{_CJK_ROMAN_NUM}|{_CJK_NUM_SEQ})(?:\s*[①-⑳])?\s*表"
    rf"|{_JA_MULTI_LEVEL_NUM}(?:\s*[①-⑳])?\s*表)"
)
_JA_ONLY_FIG_RE = re.compile(_wrap_optional_brackets(_JA_ONLY_FIG_BODY))
_JA_ONLY_TAB_RE = re.compile(_wrap_optional_brackets(_JA_ONLY_TAB_BODY))

_JA_PROSE_BODY = (
    r"(?:\s*[）\)\]］】》〉]"
    r"|(?:、|，|,|。|；|;)"
    r"|(?:は|が|を|に|の|で|と|も|へ|から|より|まで)"
    r"|\s*(?:は[、，,\s]|では|には|とは|への|での|との|において|における|によると|によれば"
    r"|に対して|について|に関して|のように|の様に|と同様に|同様に|に示す|を示す|に示|を示"
    r"|参照|を見|の通り|のとおり|および|及び|と図|と表)"
    r"|\s+(?:(?:に|を|が|の|で|へ)(?=[㐀-䶿一-鿿ァ-ヺA-Za-z])|は(?=[㐀-䶿一-鿿ァ-ヺ])))"
)
_JA_ONLY_PROSE_RE = re.compile(rf"^{_OPT_SUBPANEL_REF}{_JA_PROSE_BODY}")
_JA_EN_PROSE_RE = re.compile(
    rf"^{_OPT_SUBPANEL_REF}(?:\s*[）\]］】》〉]"
    r"|(?:、|，|。|；)"
    r"|(?:は|が|を|に|の|で|と|も|へ|から|より|まで)"
    r"|\s+(?:(?:に|を|が|の|で|へ)(?=[㐀-䶿一-鿿ァ-ヺA-Za-z])"
    r"|は(?=[、，,\s㐀-䶿一-鿿ァ-ヺ])"
    r"|では|には|とは|への|での|との|において|における|によると|によれば|より得られ|より分か|より明ら"
    r"|に対して|について|に関して|のように|の様に|と同様に|同様に|に示す|を示す|に示|を示"
    r"|参照|を見|の通り|のとおり|および|及び))"
)

# ---------------------------------------------------------------------------
# Korean (`ko`) patterns
# ---------------------------------------------------------------------------

_KO_NUM_SEQ = r"[0-9０-９]+(?:\s*[.\-‐‑．－–—−·・](?:[0-9０-９]+|[가-하]))*[a-zA-Z]?"
_KO_CAPTION_ID = (
    rf"\s*[\-‐‑－–—−]?\s*(?:{_KO_NUM_SEQ}|{_CJK_ALPHA_NUM}|{_CJK_ROMAN_NUM})"
    r"(?![0-9０-９])"
)
_KO_ONLY_FIG_RE = re.compile(
    _wrap_optional_brackets(rf"(?:(?:부록\s*)?(?:그림|도표|사진|부도)|(?:그림|도표|사진)\s+부록){_KO_CAPTION_ID}")
)
_KO_ONLY_TAB_RE = re.compile(
    _wrap_optional_brackets(rf"(?:(?:부록\s*)?(?:표|부표)|표\s+부록){_KO_CAPTION_ID}")
)

_KO_PROSE_BODY = (
    r"(?:\s*[）\)\]］】》〉]"
    r"|(?:은|는|이|가|을|를|의|에|에서|으로|로|과|와|도|만|부터|까지|처럼|보다|이나|나|이며|며|이고|고|인지|은지|는지)"
    r"|[,，。]\s*$|[,，]\s+\S"
    r"|\s+(?:및|참조(?:\s|$|\.)|과\s*같|와\s*같|을\s*보|를\s*보|에서\s*볼|에\s*나타|에\s*따르면|에\s*제시))"
)
_KO_ONLY_PROSE_RE = re.compile(rf"^{_OPT_SUBPANEL_REF}{_KO_PROSE_BODY}")
_KO_EN_PROSE_RE = re.compile(
    rf"^{_OPT_SUBPANEL_REF}(?:\s*[）\]］】》〉]"
    r"|(?:은|는|이|가|을|를|의|에|에서|으로|로|과|와|도|만|부터|까지|처럼|보다|이나|나|이며|며|이고|고|인지|은지|는지)"
    r"|\s+(?:및|참조(?:\s|$|\.)|과\s*같|와\s*같|을\s*보|를\s*보|에서\s*볼|에\s*나타|에\s*따르면|에\s*제시))"
)

# ---------------------------------------------------------------------------
# Combined (`auto`) CJK patterns — backwards compatible with existing exports
# ---------------------------------------------------------------------------

_COMBINED_ZH_JA_FIG_BODY = (
    rf"(?:(?:附|付|补|補|续|續|続|参考)?(?:図表|[图圖図]|写真){_CJK_CAPTION_ID}"
    r"|(?:参考)?写真\s*[:：](?=\s*\S)"
    rf"|(?:附|付|补|補)?第\s*(?:{_JA_PAREN_NUM_SEQ}|{_CJK_ROMAN_NUM}|{_CJK_ALPHA_NUM}|{_CJK_NUM_SEQ}|[一二三四五六七八九十百〇]+)\s*"
    r"(?:(?:参考|付|附)\s*[0-9０-９]*\s*)?(?:図表|[图圖図]|写真)"
    r"(?:\s*[（(]\s*[0-9０-９a-zA-Z]+\s*[）)])?"
    rf"|{_JA_BRACKET_MULTI_SEG}"
    rf"|【?\s*コラム\s*(?:{_CJK_ROMAN_NUM}|{_CJK_NUM_SEQ})(?:\s*[①-⑳])?\s*(?:図表|図|写真)"
    rf"|{_JA_MULTI_LEVEL_NUM}(?:\s*[①-⑳])?\s*(?:図表|図)"
    r"|資料\s*特[\-‐‑－–—−]\s*[0-9０-９]+)"
)
_COMBINED_ZH_JA_TAB_BODY = (
    rf"(?:(?:附|付|补|補|续|續|続|参考)?表{_CJK_CAPTION_ID}"
    rf"|(?:附|付|补|補)?第\s*(?:{_JA_PAREN_NUM_SEQ}|{_CJK_ROMAN_NUM}|{_CJK_ALPHA_NUM}|{_CJK_NUM_SEQ}|[一二三四五六七八九十百〇]+)\s*"
    r"(?:(?:参考|付|附)\s*[0-9０-９]*\s*)?表"
    r"(?:\s*[（(]\s*[0-9０-９a-zA-Z]+\s*[）)])?"
    rf"|【?\s*コラム\s*(?:{_CJK_ROMAN_NUM}|{_CJK_NUM_SEQ})(?:\s*[①-⑳])?\s*表"
    rf"|{_JA_MULTI_LEVEL_NUM}(?:\s*[①-⑳])?\s*表)"
)
_ZH_FIG_CAPTION_RE = re.compile(_wrap_optional_brackets(_COMBINED_ZH_JA_FIG_BODY))
_ZH_TAB_CAPTION_RE = re.compile(_wrap_optional_brackets(_COMBINED_ZH_JA_TAB_BODY))
_ZH_PROSE_AFTER_NUM_RE = re.compile(rf"^{_OPT_SUBPANEL_REF}(?:{_ZH_PROSE_BODY}|{_JA_PROSE_BODY})")
_KO_FIG_CAPTION_RE = _KO_ONLY_FIG_RE
_KO_TAB_CAPTION_RE = _KO_ONLY_TAB_RE
_KO_PROSE_AFTER_NUM_RE = _KO_ONLY_PROSE_RE
_CJK_PROSE_AFTER_EN_LABEL_RE = re.compile(
    rf"^(?:{_ZH_EN_PROSE_RE.pattern[1:]}|{_JA_EN_PROSE_RE.pattern[1:]}|{_KO_EN_PROSE_RE.pattern[1:]})"
)

# ---------------------------------------------------------------------------
# Section headings, axis ticks, and chart footer notes per language
# ---------------------------------------------------------------------------

_EN_SECTION_HEADING_PART = (
    r"(?:\d+(?:\.\d+)*\.?|[IVXLCDM]+\.)\s+[A-Z][a-zA-Z]{2,}"
    r"|(?:Abstract|Introduction|Conclusion|References|Appendix|Methods|Results|Discussion)\b"
)
_CJK_MULTI_LEVEL_HEADING = rf"\d+\.\d+\.\d+(?:\.\d+)*\.?\s+[{CJK_FILENAME_CHARS}]"

_ZH_SECTION_HEADING_RE = re.compile(
    rf"^(?:{_EN_SECTION_HEADING_PART}|{_CJK_MULTI_LEVEL_HEADING}"
    r"|第\s*[0-9０-９一二三四五六七八九十百]+\s*[章节節編部篇]"
    r"|[一二三四五六七八九十]{1,3}、\s*\S{3,}"
    r"|(?:摘要|引言|前言|绪论|结论|参考文献|致谢|附录)(?:\s|$))"
)
_JA_SECTION_HEADING_RE = re.compile(
    rf"^(?:{_EN_SECTION_HEADING_PART}|{_CJK_MULTI_LEVEL_HEADING}"
    r"|第\s*[0-9０-９一二三四五六七八九十百]+\s*[章節編部篇]"
    r"|(?:はじめに|おわりに|まとめ|参考文献|付録|要旨)(?:\s|$))"
)
_KO_SECTION_HEADING_RE = re.compile(
    rf"^(?:{_EN_SECTION_HEADING_PART}|{_CJK_MULTI_LEVEL_HEADING}"
    r"|제\s*[0-9０-９]+\s*[장절부편]"
    r"|(?:[Ⅰ-Ⅻⅰ-ⅻ]+|[IVX]{1,4}\.?)\s+[가-힣]{2,}"
    r"|(?:목\s*차|차\s*례|표\s*차\s*례|그림\s*차\s*례|서론|결론|참고문헌|부록|요약)(?:\s|$))"
)
_SECTION_HEADING_RE = re.compile(
    rf"^(?:{_EN_SECTION_HEADING_PART}|{_CJK_MULTI_LEVEL_HEADING}"
    r"|第\s*[0-9０-９一二三四五六七八九十百]+\s*[章節节編部篇]"
    r"|제\s*[0-9０-９]+\s*[장절부편]"
    r"|(?:[Ⅰ-Ⅻⅰ-ⅻ]+|[IVX]{1,4}\.?)\s+[가-힣]{2,}"
    r"|[一二三四五六七八九十]{1,3}、\s*\S{3,}"
    r"|(?:摘要|引言|前言|绪论|结论|参考文献|致谢|附录|はじめに|おわりに|まとめ|付録|要旨|목\s*차|차\s*례|표\s*차\s*례|그림\s*차\s*례|서론|결론|참고문헌|부록|요약)(?:\s|$))"
)

_BASE_TICK_PART = r"[($€£¥+\-−±]?\d[\d,./:%^eE+\-]*[)%°]?|\([a-zA-Z0-9]{1,2}\)|[xyztrfkpqvnmXYZT]"
_ZH_TICK_UNITS = r"年(?:\d+月)?|月|日|季度|[亿万千百億萬]?元|万人|萬人|人|件|台|个|個|％|倍|Tbps|Gbps|Mbps|ppm|℃"
_JA_TICK_UNITS = r"年(?:\d+月)?|年度|月|日|四半期|期|[億万千百]?円|万人|人|件|社|台|％|倍|ポイント|Tbps|Gbps|Mbps|ppm|℃"
_KO_TICK_UNITS = r"년(?:\d+월)?|월|일|분기|[조억만천]?원|만명|명|건|개|대|％|배|포인트|Tbps|Gbps|Mbps|ppm|℃"

_ZH_TICK_TOKEN_RE = re.compile(rf"^(?:{_BASE_TICK_PART}|\d+(?:[.,]\d+)?(?:{_ZH_TICK_UNITS}))$")
_JA_TICK_TOKEN_RE = re.compile(rf"^(?:{_BASE_TICK_PART}|\d+(?:[.,]\d+)?(?:{_JA_TICK_UNITS}))$")
_KO_TICK_TOKEN_RE = re.compile(rf"^(?:{_BASE_TICK_PART}|\d+(?:[.,]\d+)?(?:{_KO_TICK_UNITS}))$")
_TICK_TOKEN_RE = re.compile(
    rf"^(?:{_BASE_TICK_PART}|\d+(?:[.,]\d+)?(?:{_ZH_TICK_UNITS}|{_JA_TICK_UNITS}|{_KO_TICK_UNITS}))$"
)

_ZH_FOOTER_NOTE_RE = re.compile(
    r"^(?:[※＊*]\s*\d*|注\s*[：:.\d]|註\s*[：:.\d]|[（(]?\s*(?:来源|资料来源|資料來源|Source|Note)\s*[）):：])",
    re.IGNORECASE,
)
_JA_FOOTER_NOTE_RE = re.compile(
    r"^(?:[※＊*]\s*\d*|注\s*[：:.\d]|[（(]?\s*(?:出典|出所|資料|備考|Source|Note)\s*[）):：])",
    re.IGNORECASE,
)
_KO_FOOTER_NOTE_RE = re.compile(
    r"^(?:[※＊*]\s*\d*|주\s*[：:.\d]|[（(]?\s*(?:출처|자료|비고|Source|Note)\s*[）):：])",
    re.IGNORECASE,
)
_AUTO_FOOTER_NOTE_RE = re.compile(
    r"^(?:[※＊*]\s*\d*|注\s*[：:.\d]|註\s*[：:.\d]|주\s*[：:.\d]|"
    r"[（(]?\s*(?:出典|出所|資料|備考|来源|资料来源|資料來源|출처|자료|비고|Source|Note)\s*[）):：])",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# LanguageProfile dataclass & registry
# ---------------------------------------------------------------------------


# Japanese "図表" labels BOTH charts and data tables, so table checks still apply when no chart ink exists.
_JA_AMBIGUOUS_FIG_TAB_RE = re.compile(r"図表")
# Korean 개조식 bullet-sentence nominalized endings ("... 등 순임", "... 증가함", "... 확인됨") never end a chart label.
_KO_NARRATIVE_TAIL_RE = re.compile(
    r"(?:순임|증가함|감소함|확인됨|나타남|추정됨|필요함|예정임|가능함|해당함|수준임|상태임|유지됨|진행됨|포함됨|구성됨)$"
)


@dataclass(frozen=True)
class LanguageProfile:
    """Per-language policy bundle injected into `PageContext` and text/caption/vector rules."""

    name: str  # "zh" | "ja" | "ko" | "auto"
    fig_caption_rxs: tuple[re.Pattern[str], ...]
    tab_caption_rxs: tuple[re.Pattern[str], ...]
    prose_after_cjk_num_rx: re.Pattern[str]
    prose_after_en_label_rx: re.Pattern[str]
    section_heading_rx: re.Pattern[str]
    tick_token_rx: re.Pattern[str]
    chart_footer_note_rx: re.Pattern[str]
    count_words_fn: Callable[[str], int]
    above_caption_subtitle_max_words: int = 32
    above_caption_subtitle_span_overlap: bool = False
    ambiguous_fig_tab_caption_rx: re.Pattern[str] | None = None
    left_axis_label_max_words: int = 8
    narrative_tail_rx: re.Pattern[str] | None = None

    def count_words(self, text: str) -> int:
        return self.count_words_fn(text)


ZH_PROFILE = LanguageProfile(
    name="zh",
    fig_caption_rxs=(_ZH_ONLY_FIG_RE,),
    tab_caption_rxs=(_ZH_ONLY_TAB_RE,),
    prose_after_cjk_num_rx=_ZH_ONLY_PROSE_RE,
    prose_after_en_label_rx=_ZH_EN_PROSE_RE,
    section_heading_rx=_ZH_SECTION_HEADING_RE,
    tick_token_rx=_ZH_TICK_TOKEN_RE,
    chart_footer_note_rx=_ZH_FOOTER_NOTE_RE,
    count_words_fn=count_words_cjk,
    above_caption_subtitle_max_words=32,
    above_caption_subtitle_span_overlap=False,
)

JA_PROFILE = LanguageProfile(
    name="ja",
    fig_caption_rxs=(_JA_ONLY_FIG_RE,),
    tab_caption_rxs=(_JA_ONLY_TAB_RE,),
    prose_after_cjk_num_rx=_JA_ONLY_PROSE_RE,
    prose_after_en_label_rx=_JA_EN_PROSE_RE,
    section_heading_rx=_JA_SECTION_HEADING_RE,
    tick_token_rx=_JA_TICK_TOKEN_RE,
    chart_footer_note_rx=_JA_FOOTER_NOTE_RE,
    count_words_fn=count_words_cjk,
    above_caption_subtitle_max_words=40,
    above_caption_subtitle_span_overlap=True,
    ambiguous_fig_tab_caption_rx=_JA_AMBIGUOUS_FIG_TAB_RE,
    left_axis_label_max_words=14,
)

KO_PROFILE = LanguageProfile(
    name="ko",
    fig_caption_rxs=(_KO_ONLY_FIG_RE,),
    tab_caption_rxs=(_KO_ONLY_TAB_RE,),
    prose_after_cjk_num_rx=_KO_ONLY_PROSE_RE,
    prose_after_en_label_rx=_KO_EN_PROSE_RE,
    section_heading_rx=_KO_SECTION_HEADING_RE,
    tick_token_rx=_KO_TICK_TOKEN_RE,
    chart_footer_note_rx=_KO_FOOTER_NOTE_RE,
    count_words_fn=count_words_ko,
    above_caption_subtitle_max_words=32,
    above_caption_subtitle_span_overlap=False,
    narrative_tail_rx=_KO_NARRATIVE_TAIL_RE,
)

AUTO_PROFILE = LanguageProfile(
    name="auto",
    fig_caption_rxs=(_ZH_FIG_CAPTION_RE, _KO_FIG_CAPTION_RE),
    tab_caption_rxs=(_ZH_TAB_CAPTION_RE, _KO_TAB_CAPTION_RE),
    prose_after_cjk_num_rx=re.compile(
        rf"^{_OPT_SUBPANEL_REF}(?:{_ZH_PROSE_BODY}|{_JA_PROSE_BODY}|{_KO_PROSE_BODY})"
    ),
    prose_after_en_label_rx=_CJK_PROSE_AFTER_EN_LABEL_RE,
    section_heading_rx=_SECTION_HEADING_RE,
    tick_token_rx=_TICK_TOKEN_RE,
    chart_footer_note_rx=_AUTO_FOOTER_NOTE_RE,
    count_words_fn=count_words_auto,
    above_caption_subtitle_max_words=40,
    above_caption_subtitle_span_overlap=True,
    ambiguous_fig_tab_caption_rx=_JA_AMBIGUOUS_FIG_TAB_RE,
    narrative_tail_rx=_KO_NARRATIVE_TAIL_RE,
)

_PROFILES: dict[str, LanguageProfile] = {
    "zh": ZH_PROFILE,
    "ja": JA_PROFILE,
    "ko": KO_PROFILE,
    "auto": AUTO_PROFILE,
    "unknown": AUTO_PROFILE,
}


def get_language_profile(lang: str | None) -> LanguageProfile:
    """Resolve `'zh'`, `'ja'`, `'ko'`, or `'auto'`/`'unknown'`/`None` to its isolated `LanguageProfile`."""
    if not lang:
        return AUTO_PROFILE
    return _PROFILES.get(lang.strip().lower(), AUTO_PROFILE)
