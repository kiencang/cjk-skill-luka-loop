"""Word extraction of the fallback engine on rotated text (axis titles of charts)."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "scripts" / "luka"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

HAS_COMPAT_LIBS = all(importlib.util.find_spec(m) is not None for m in ("pypdf", "pdfplumber", "PIL"))
HAS_PYMUPDF = importlib.util.find_spec("pymupdf") is not None

TITLE = "Intensity(a.u.)"


def _make_chart_page(path: Path, rotate: int) -> None:
    """A y-axis title written vertically (rotate 90: bottom to top; 270: top to bottom) beside tick labels."""
    import pymupdf

    doc = pymupdf.open()
    try:
        page = doc.new_page(width=612, height=792)
        for i, tick in enumerate(("0.0", "0.5", "1.0", "1.5", "2.0")):
            page.insert_text((120, 300 - 30 * i), tick, fontsize=9)
        origin = (100, 260) if rotate == 90 else (100, 180)
        page.insert_text(origin, TITLE, fontsize=10, rotate=rotate)
        page.insert_text((72, 400), "Body text of the paper continues here.", fontsize=10)
        doc.save(str(path))
    finally:
        doc.close()


@unittest.skipUnless(HAS_COMPAT_LIBS and HAS_PYMUPDF, "fallback libraries and PyMuPDF (to build the PDF) are needed")
class TestVerticalWords(unittest.TestCase):
    def _words(self, rotate: int) -> list[tuple]:
        import _pymupdf_compat as compat

        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "chart.pdf"
            _make_chart_page(pdf, rotate)
            doc = compat.open(str(pdf))
            try:
                return list(doc[0].get_text("words"))
            finally:
                doc.close()

    def _check(self, rotate: int) -> None:
        words = self._words(rotate)
        title = [w for w in words if w[4] == TITLE]
        self.assertEqual(len(title), 1, f"vertical title not read whole and in order: {[w[4] for w in words]}")
        w = title[0]
        self.assertGreater(w[3] - w[1], 2 * (w[2] - w[0]), "the title's box should be tall and narrow")
        # Its own text line: no tick label or body word shares its (block, line) number.
        same_line = [o[4] for o in words if (o[5], o[6]) == (w[5], w[6]) and o is not w]
        self.assertEqual(same_line, [])
        for tick in ("0.0", "0.5", "1.0", "1.5", "2.0"):
            self.assertIn(tick, [o[4] for o in words])
        # Blocks are numbered by position (top, then left), the title among the ticks as PyMuPDF orders it: the
        # detector grows a figure in block order, and a title numbered last was reached only after the ticks had
        # widened the box over it (DocLayNet 1002.1987 p8).
        tops: dict[int, tuple[float, float]] = {}
        for o in words:
            tops[o[5]] = min(tops.get(o[5], (o[1], o[0])), (o[1], o[0]))
        order = [tops[b] for b in sorted(tops)]
        self.assertEqual(order, sorted(order))
        self.assertLess(w[5], max(tops), "the title must not be numbered after every other block")

    def test_bottom_to_top_title(self) -> None:
        self._check(90)

    def test_top_to_bottom_title(self) -> None:
        self._check(270)

    def test_faux_bold_overprinted_glyphs_are_deduplicated_without_merging_double_digits(self) -> None:
        import pymupdf
        import _pymupdf_compat as compat

        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "faux_bold.pdf"
            doc = pymupdf.open()
            try:
                page = doc.new_page(width=595, height=842)
                # Simulate faux-bold by overprinting identical glyphs at 0.0 pt and +0.25 pt offsets.
                page.insert_text((72.0, 100.0), "Figure 16", fontsize=12)
                page.insert_text((72.2, 100.0), "Figure 16", fontsize=12)
                # Legitimate repeated digits/letters on the next line must stay intact.
                page.insert_text((72.0, 140.0), "Year 2022 value 1100", fontsize=10)
                doc.save(str(pdf))
            finally:
                doc.close()

            cdoc = compat.open(str(pdf))
            try:
                text = cdoc[0].get_text("text")
                words = [w[4] for w in cdoc[0].get_text("words")]
            finally:
                cdoc.close()
            self.assertIn("Figure 16", text)
            self.assertNotIn("FFiigguurree", text)
            self.assertNotIn("1166", text)
            self.assertIn("2022", words)
            self.assertIn("1100", words)

    def test_inter_span_font_switch_preserves_visual_space(self) -> None:
        import pymupdf
        import _pymupdf_compat as compat

        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "span_space.pdf"
            doc = pymupdf.open()
            try:
                page = doc.new_page(width=595, height=842)
                # Bold "Fig. 1" followed by a visual horizontal gap and Roman "Design example: state"
                # (no literal space character emitted between the two font spans).
                page.insert_text((113.7, 250.0), "Fig. 1", fontname="hebo", fontsize=8.0)
                page.insert_text((140.0, 250.0), "Design example: state", fontname="helv", fontsize=8.0)
                doc.save(str(pdf))
            finally:
                doc.close()

            cdoc = compat.open(str(pdf))
            try:
                blocks = cdoc[0].get_text("dict")["blocks"]
                lines = ["".join(s["text"] for s in ln["spans"]) for b in blocks for ln in b.get("lines", ())]
            finally:
                cdoc.close()
            self.assertTrue(
                any("Fig. 1 Design example: state" in ln for ln in lines),
                f"expected preserved space across font change, got {lines}",
            )

    def test_diagonal_tick_labels_stay_separate_lines(self) -> None:
        import _pymupdf_compat as compat

        # Synthetic 45-degree rotated X-axis tick chars like matplotlib/Excel tilted ticks.
        chars = []
        for idx, label in enumerate(("100~200", "300~400", "500~600")):
            base_x = 100.0 + idx * 14.0
            for k, ch in enumerate(label):
                x0 = base_x + k * 2.7
                top = 200.0 - k * 2.7
                chars.append({
                    "text": ch,
                    "x0": x0,
                    "x1": x0 + 7.5,
                    "top": top,
                    "bottom": top + 7.5,
                    "size": 7.5,
                    "fontname": "Helvetica",
                    "matrix": (5.3, 5.3, -5.3, 5.3, x0, 600.0 - top),
                })
        d = compat._chars_to_dict(chars, 595.0, 842.0)
        lines = ["".join(s["text"] for s in ln["spans"]).strip() for b in d["blocks"] for ln in b["lines"]]
        self.assertEqual(lines, ["100~200", "300~400", "500~600"])


if __name__ == "__main__":
    unittest.main()
