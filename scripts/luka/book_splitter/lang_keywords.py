"""Language-organized keyword tables for `book_splitter` (Common EN/VI, ZH, JA, KO).

Tier-1 organization: each language keeps its own self-contained keyword and regex-fragment
table so future per-language tuning is readable and localized, while `constants.py`,
`features.py`, `bookmarks.py`, and `subsplit.py` compose them into the shared matchers
with zero runtime overhead or behavior change (bilingual and scanned-with-bookmarks books
keep recognizing all languages automatically).

If a future audit uncovers genuine cross-language heuristic conflicts (for example,
vertical-text Japanese TOC columns vs horizontal Chinese/Korean TOCs), `BookKeywordSet`
and `BOOK_KEYWORDS_BY_LANG` are already shaped to back runtime language profiles.
"""

from __future__ import annotations

from dataclasses import dataclass

# Shared numeral building blocks
HAN_NUM = r"[0-9０-９一二三四五六七八九十百千零〇两兩壹贰貳叁參肆伍陆陸柒捌玖拾]+"
KO_NUM = r"(?:[0-9０-９]+|[Ⅰ-Ⅹ]+|(?:I{1,3}|IV|VI{0,3}|IX|X)(?=\s*[장부편권과]))"
_CJK_END_BOUNDARY = r"(?=$|[\s:：(\[（\-–—])"


@dataclass(frozen=True)
class BookKeywordSet:
    """Self-contained book-splitting keyword/pattern table for one script family."""

    lang: str
    chapter_patterns: tuple[str, ...] = ()
    part_patterns: tuple[str, ...] = ()
    appendix_patterns: tuple[str, ...] = ()
    toc_patterns: tuple[str, ...] = ()
    preface_patterns: tuple[str, ...] = ()
    references_patterns: tuple[str, ...] = ()
    back_matter_patterns: tuple[str, ...] = ()
    front_matter_patterns: tuple[str, ...] = ()
    non_toc_list_patterns: tuple[str, ...] = ()
    fig_tab_row_patterns: tuple[str, ...] = ()
    fig_tab_numbered_row_patterns: tuple[str, ...] = ()
    bookmark_box_prefixes: tuple[str, ...] = ()
    toc_stop_prose_heads: tuple[str, ...] = ()
    body_start_stop_heads: tuple[str, ...] = ()
    chapter_heading_extras: tuple[str, ...] = ()
    chapter_end_section_patterns: tuple[str, ...] = ()
    trailing_ack_patterns: tuple[str, ...] = ()
    trailing_abstract_patterns: tuple[str, ...] = ()
    trailing_index_patterns: tuple[str, ...] = ()
    numbered_back_keywords: tuple[str, ...] = ()
    index_suffix_keywords: tuple[str, ...] = ()
    page_unit_suffixes: tuple[str, ...] = ()
    l2_numbered_chapter_patterns: tuple[str, ...] = ()
    subsplit_struct_patterns: tuple[str, ...] = ()
    plain_refs_keywords: tuple[str, ...] = ()
    plain_index_keywords: tuple[str, ...] = ()


# ------------------------------------------------------------------------------
# Chinese (Simplified + Traditional) — Tiếng Trung (Giản thể & Phồn thể)
# ------------------------------------------------------------------------------
_ZH_PREFACE_PREFIXES = (
    r"(?:《[^》]{1,40}》\s*)?"
    r"(?:[总總]\s*|自\s*|代\s*|再版\s*|新版\s*|修[订訂]版\s*|丛书\s*|叢書\s*|"
    r"出版\s*|推[荐薦]\s*|作者\s*|[编編]者\s*|主[编編]\s*|译者\s*|譯者\s*|"
    r"院[长長]\s*|局[长長]\s*|署[长長]\s*|部[长長]\s*|校[长長]\s*|主任\s*)?"
)

ZH_KEYWORDS = BookKeywordSet(
    lang="zh",
    chapter_patterns=(rf"第\s*{HAN_NUM}\s*(?:章|篇|编|編|部分|部|卷|讲|講|课|課|单元|單元)",),
    part_patterns=(rf"第\s*{HAN_NUM}\s*(?:篇|编|編|部分|部|卷)",),
    appendix_patterns=(r"附\s*[录錄]",),
    toc_patterns=(r"(?:[总總]\s*)?目\s*[录錄次]",),
    preface_patterns=(rf"{_ZH_PREFACE_PREFIXES}(?:前\s*言|序\s*言|序\s*文|序(?=\s*[一二三四五六七八九十0-9]?\s*$))",),
    references_patterns=(
        r"(?:主要)?(?:参\s*考\s*文\s*献|參\s*考\s*文\s*獻|参考书目|參考書目|引用文献|引用文獻|文献|文獻)",
    ),
    back_matter_patterns=(
        r"索\s*引",
        r"(?:[图圖]\s*(?:表\s*)?|表\s*)索\s*引",
        r"[后後]\s*[记記]",
        r"致\s*[谢謝]",
        r"[谢謝]\s*[辞辭]",
        r"鸣\s*谢",
        r"鳴\s*謝",
        r"术语表",
        r"術語表",
        r"名词解释",
        r"名詞解釋",
        r"名词索引",
        r"名詞索引",
        rf"附\s*[表图圖]{_CJK_END_BOUNDARY}",
        r"作者简介",
        r"作者簡介",
        r"参考答案",
        r"參考答案",
        r"习题解答",
        r"習題解答",
        r"版\s*[权權]\s*[页頁]\s*$",
        r"封\s*底\s*$",
    ),
    front_matter_patterns=(
        r"封\s*面",
        r"封\s*底",
        r"扉\s*[页頁]",
        r"版\s*[权權]",
        r"出版[说說]明",
        r"[编編]写[说說]明",
        r"編寫說明",
        r"[编編]者的[话話]",
        r"推[荐薦][语語]",
        r"[编編]者按",
        r"凡\s*例",
        r"[内內]容提要",
        r"[内內]容[简簡]介",
        r"摘\s*要",
        r"中文摘要",
        r"英文摘要",
        r"[关關][键鍵][词詞]",
        r"致\s*[谢謝]",
        r"誌\s*謝",
        r"[谢謝]\s*[辞辭]",
        r"[编編]委[会會]",
        r"口試委員(?:會)?審定書",
        r"[图圖]\s*(?:表\s*)?目\s*[录錄次]",
        r"表\s*目\s*[录錄次]",
        r"插[图圖]目[录錄]",
        r"[缩縮]略[语語]",
        r"符[号號][说說]明",
    ),
    non_toc_list_patterns=(
        r"(?:[图圖表]\s*(?:表\s*)?|插\s*[图圖表]\s*|附\s*[图圖表]\s*|专\s*栏\s*|專\s*欄\s*|框\s*文\s*)目\s*[录錄次]",
        r"(?:[图圖]\s*(?:表\s*)?|表\s*)索\s*引",
    ),
    fig_tab_row_patterns=(r"(?:附|补|補|续|續)?[图圖表]",),
    bookmark_box_prefixes=(r"专栏", r"專欄"),
    toc_stop_prose_heads=(
        r"摘\s*要",
        r"中文摘要",
        r"英文摘要",
        r"引\s*言",
        r"[导導]\s*言",
        r"[绪緒]\s*[论論]",
        r"致\s*[谢謝]",
        r"誌\s*謝",
    ),
    body_start_stop_heads=(r"[绪緒]\s*[论論]", r"[导導]\s*[论論言]", r"引\s*言"),
    chapter_heading_extras=(
        r"^[壹贰貳叁參肆伍陆陸柒捌玖拾]+\s*[、．.]",
        r"^[一二三四五六七八九十]+\s*、",
        r"^(?:引\s*言|[导導]\s*[言论論]|[绪緒]\s*[论論]|[结結]\s*[语語论論]|索\s*引|[后後]\s*[记記])\s*$",
    ),
    chapter_end_section_patterns=(
        r"习\s*题",
        r"習\s*題",
        r"练\s*习",
        r"練\s*習",
        r"思考题",
        r"思考題",
        r"复习题",
        r"複習題",
        r"本章小结",
        r"本章小結",
        r"小\s*结",
        r"小\s*結",
        r"本章参考文献",
        r"本章參考文獻",
    ),
    trailing_ack_patterns=(r"致\s*[谢謝]", r"[谢謝]\s*[辞辭]", r"誌\s*謝", r"鸣\s*谢", r"鳴\s*謝"),
    trailing_abstract_patterns=(r"英文\s*摘要(?:\s*[(\[（][^)\]）]{1,40}[)\]）])?\s*$",),
    trailing_index_patterns=(r"索\s*引", r"名[词詞]索引", r"主[题題]索引"),
    numbered_back_keywords=(r"附录", r"附錄", r"附表", r"参考文献", r"參考文獻", r"索引"),
    index_suffix_keywords=(r"索引",),
    page_unit_suffixes=(r"[页頁](?:\s*共\s*\d{1,4}\s*[页頁])?",),
    l2_numbered_chapter_patterns=(r"第\s*[0-9０-９一二三四五六七八九十]+\s*章",),
    subsplit_struct_patterns=(
        r"第\s*[0-9０-９一二三四五六七八九十]+\s*(?:章|节|節|部|编|編|篇)",
        r"[\[\(【〈《]?\s*附录\s*[\-－–—0-9A-Z]",
    ),
    plain_refs_keywords=("参考文献", "參考文獻", "参考书目", "參考書目", "引用文献", "引用文獻"),
    plain_index_keywords=("索引",),
)


# ------------------------------------------------------------------------------
# Japanese — Tiếng Nhật
# ------------------------------------------------------------------------------
JA_KEYWORDS = BookKeywordSet(
    lang="ja",
    chapter_patterns=(rf"第\s*{HAN_NUM}\s*(?:章|篇|編|部分|部|巻|回)",),
    part_patterns=(rf"第\s*{HAN_NUM}\s*(?:篇|編|部分|部|巻)",),
    appendix_patterns=(r"付\s*録",),
    toc_patterns=(r"(?:本\s*編\s*)?目\s*次", r"も\s*く\s*じ"),
    preface_patterns=(rf"(?:はじめに|まえがき|はしがき){_CJK_END_BOUNDARY}",),
    references_patterns=(r"参\s*考\s*文\s*献", r"引\s*用\s*文\s*献", r"文\s*献"),
    back_matter_patterns=(
        r"索\s*引",
        r"(?:図\s*(?:表\s*)?|表\s*)索\s*引",
        rf"(?:おわりに|あとがき|謝\s*辞|用\s*語\s*(?:集|解説|の説明|一覧)|補\s*遺|解\s*答\s*例?|演習問題の解答|"
        rf"付\s*属\s*(?:統\s*計\s*)?(?:資\s*料|図\s*表)|附\s*属\s*(?:統\s*計\s*)?資\s*料|資\s*料\s*編){_CJK_END_BOUNDARY}",
        r"(?:奥\s*付|裏\s*表\s*紙|付\s*[表図])\s*$",
    ),
    front_matter_patterns=(
        r"図\s*(?:表\s*)?目\s*次",
        r"(?:表\s*紙|見返し|扉|緒\s*言|発刊によせて|前\s*文|要\s*旨|概\s*要|謝\s*辞|"
        r"エグゼクティブ\s*[・･]?\s*サマリー)\s*$",
        r"(?:本書で取り上げた(?:事例|コラム)一覧|本文を読む前に(?:[（(]凡例[）)])?|(?:事例|コラム)\s*一覧)",
    ),
    non_toc_list_patterns=(
        r"(?:図\s*(?:表\s*)?|表\s*|付\s*[図表]\s*|写\s*真\s*|コ\s*ラ\s*ム\s*|事\s*例\s*|ボ\s*ッ\s*ク\s*ス\s*)目\s*次",
        r"(?:図\s*(?:表\s*)?|表\s*|コ\s*ラ\s*ム\s*|事\s*例\s*)索\s*引",
        r"(?:コ\s*ラ\s*ム|事\s*例)\s*一\s*覧",
    ),
    fig_tab_row_patterns=(
        r"(?:付|参考)?(?:図表|図|表|写真)",
    ),
    fig_tab_numbered_row_patterns=(
        r"第\s*+[0-9０-９一二三四五六七八九十.\-．－–—−]{1,12}\s*+(?:図表|図|表|写真)",
    ),
    bookmark_box_prefixes=(r"コラム",),
    toc_stop_prose_heads=(r"要\s*旨", r"概\s*要", r"謝\s*辞"),
    body_start_stop_heads=(r"序\s*章",),
    chapter_heading_extras=(r"^(?:序\s*章|終\s*章|おわりに|あとがき|索\s*引)\s*$",),
    chapter_end_section_patterns=(r"演習問題", r"練習問題", r"章末問題", r"本章のまとめ", r"まとめ"),
    trailing_ack_patterns=(r"謝\s*辞",),
    trailing_abstract_patterns=(r"英文\s*要旨(?:\s*[(\[（][^)\]）]{1,40}[)\]）])?\s*$",),
    trailing_index_patterns=(r"索\s*引",),
    numbered_back_keywords=(r"付録", r"参考文献", r"索引"),
    index_suffix_keywords=(r"索引",),
    page_unit_suffixes=(r"ページ",),
    l2_numbered_chapter_patterns=(r"第\s*[0-9０-９一二三四五六七八九十]+\s*章",),
    subsplit_struct_patterns=(
        r"第\s*[0-9０-９一二三四五六七八九十]+\s*(?:章|節|部|編|篇)",
        r"[\[\(【〈《]?\s*付録\s*[\-－–—0-9A-Z]",
    ),
    plain_refs_keywords=("参考文献", "引用文献"),
    plain_index_keywords=("索引",),
)


# ------------------------------------------------------------------------------
# Korean — Tiếng Hàn
# ------------------------------------------------------------------------------
KO_KEYWORDS = BookKeywordSet(
    lang="ko",
    chapter_patterns=(rf"제\s*{KO_NUM}\s*(?:장|부|편|권|과)",),
    part_patterns=(rf"제\s*{KO_NUM}\s*(?:부|편|권)",),
    appendix_patterns=(r"부\s*록", r"별\s*첨"),
    toc_patterns=(r"(?:총\s*)?목\s*차", r"차\s*례"),
    preface_patterns=(rf"(?:서\s*문|머\s*리\s*말|발\s*간\s*사|추\s*천\s*사|프\s*롤\s*로\s*그|들\s*어\s*가\s*며){_CJK_END_BOUNDARY}",),
    references_patterns=(r"참\s*고\s*문\s*헌", r"인\s*용\s*문\s*헌"),
    back_matter_patterns=(
        rf"(?:찾\s*아\s*보\s*기|용\s*어\s*(?:집|해설|정리)|해\s*답|정\s*답|"
        rf"맺\s*음\s*말|에\s*필\s*로\s*그|감사의\s*글|저자\s*소개){_CJK_END_BOUNDARY}",
        r"(?:색\s*인|판\s*권|뒷\s*표\s*지)\s*$",
    ),
    front_matter_patterns=(
        r"(?:〈?\s*요\s*약\s*〉?|초\s*록|일\s*러\s*두\s*기|범\s*례|표\s*지|감사의\s*글|사\s*사)\s*$",
        r"(?:국문|영문)\s*요\s*약(?:\s*[(\[（][^)\]）]{1,40}[)\]）])?\s*$",
        r"(?:그\s*림|표|도\s*표|사\s*진|글\s*상\s*자|상\s*자|박\s*스)\s*(?:목\s*차|차\s*례)",
    ),
    non_toc_list_patterns=(
        r"(?:그\s*림|표|도\s*표|사\s*진|글\s*상\s*자|상\s*자|박\s*스|칼\s*럼)\s*(?:목\s*차|차\s*례)(?=$|[\s|｜])",
    ),
    fig_tab_row_patterns=(r"그림", r"도표", r"사진", r"부도", r"부표", r"표"),
    bookmark_box_prefixes=(r"칼럼", r"글상자"),
    toc_stop_prose_heads=(r"요\s*약", r"초\s*록", r"서\s*론"),
    body_start_stop_heads=(r"서\s*론",),
    chapter_heading_extras=(r"^(?:서\s*론|결\s*론|색\s*인|찾\s*아\s*보\s*기)\s*$",),
    chapter_end_section_patterns=(r"연습문제", r"장\s*요약"),
    trailing_ack_patterns=(r"감사의\s*글", r"사\s*사"),
    trailing_abstract_patterns=(r"영문\s*요약(?:\s*[(\[（][^)\]）]{1,40}[)\]）])?\s*$",),
    trailing_index_patterns=(r"색\s*인", r"찾\s*아\s*보\s*기"),
    numbered_back_keywords=(r"부록", r"참고문헌", r"색인"),
    index_suffix_keywords=(r"색인",),
    page_unit_suffixes=(r"쪽", r"페이지"),
    l2_numbered_chapter_patterns=(r"제\s*[0-9０-９]+\s*장",),
    subsplit_struct_patterns=(
        r"제\s*[0-9０-９]+\s*(?:장|절|부|편)",
        r"[\[\(【〈《]?\s*부록\s*[\-－–—0-9A-Z]",
    ),
    plain_refs_keywords=("참고문헌", "참고 문헌"),
    plain_index_keywords=("색인", "찾아보기"),
)


CJK_KEYWORD_SETS: tuple[BookKeywordSet, ...] = (ZH_KEYWORDS, JA_KEYWORDS, KO_KEYWORDS)
BOOK_KEYWORDS_BY_LANG: dict[str, BookKeywordSet] = {ks.lang: ks for ks in CJK_KEYWORD_SETS}


def join_cjk_patterns(attr: str, sets: tuple[BookKeywordSet, ...] = CJK_KEYWORD_SETS) -> str:
    """Join unique regex alternatives for `attr` across `sets` in deterministic order."""
    seen: set[str] = set()
    parts: list[str] = []
    for ks in sets:
        for pat in getattr(ks, attr):
            if pat not in seen:
                seen.add(pat)
                parts.append(pat)
    return "|".join(parts)


def collect_cjk_keywords(attr: str, sets: tuple[BookKeywordSet, ...] = CJK_KEYWORD_SETS) -> tuple[str, ...]:
    """Collect unique plain-text keywords for `attr` across `sets` in deterministic order."""
    seen: set[str] = set()
    out: list[str] = []
    for ks in sets:
        for kw in getattr(ks, attr):
            if kw not in seen:
                seen.add(kw)
                out.append(kw)
    return tuple(out)
