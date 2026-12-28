"""The fallback engine skips pdfminer's discarded per-token debug log calls, and only those."""

from __future__ import annotations

import importlib.util
import logging
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "scripts" / "luka"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

HAS_COMPAT_LIBS = all(importlib.util.find_spec(m) is not None for m in ("pypdf", "pdfplumber", "PIL"))
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "synthetic_urban_benchmark.pdf"


def _pdfminer_loggers() -> list[logging.Logger]:
    return [logging.getLogger(n) for n in list(logging.root.manager.loggerDict) if n.startswith("pdfminer")]


@unittest.skipUnless(HAS_COMPAT_LIBS, "fallback libraries (pypdf + pdfplumber + Pillow) not installed")
class TestPdfminerDebugMute(unittest.TestCase):
    def setUp(self) -> None:
        import _pymupdf_compat as compat

        self.compat = compat
        self._reset()

    def tearDown(self) -> None:
        logging.getLogger("pdfminer").setLevel(logging.NOTSET)
        self._reset()

    def _reset(self) -> None:
        self.compat._PDFMINER_DEBUG_MUTED = False
        for lg in _pdfminer_loggers():
            lg.__dict__.pop("debug", None)
        font_lg = logging.getLogger("pdfminer.pdffont")
        font_lg.filters[:] = [
            f for f in font_lg.filters if not isinstance(f, self.compat._FontBBoxWarningFilter)
        ]

    def _open_and_read(self) -> None:
        doc = self.compat.open(str(SAMPLE))
        try:
            doc[0].get_text("dict")
        finally:
            doc.close()

    def test_debug_calls_become_noops_when_debug_is_off(self) -> None:
        self._open_and_read()
        psparser = logging.getLogger("pdfminer.psparser")
        self.assertIs(psparser.__dict__.get("debug"), self.compat._noop)
        self.assertIs(logging.getLogger("pdfminer.pdfinterp").__dict__.get("debug"), self.compat._noop)
        # Warnings and errors still go through the real logger methods.
        self.assertNotIn("warning", psparser.__dict__)

    def test_debug_logging_enabled_beforehand_is_left_alone(self) -> None:
        logging.getLogger("pdfminer").setLevel(logging.DEBUG)
        self._open_and_read()
        self.assertNotIn("debug", logging.getLogger("pdfminer.psparser").__dict__)
        font_lg = logging.getLogger("pdfminer.pdffont")
        self.assertFalse(any(isinstance(f, self.compat._FontBBoxWarningFilter) for f in font_lg.filters))

    def test_harmless_fontbbox_warning_is_filtered_while_other_warnings_survive(self) -> None:
        self._open_and_read()
        font_lg = logging.getLogger("pdfminer.pdffont")
        records: list[str] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record.getMessage())

        handler = _Capture()
        font_lg.addHandler(handler)
        try:
            font_lg.warning(
                "Could not get FontBBox from font descriptor because %r cannot be parsed as 4 floats",
                None,
            )
            font_lg.warning("Unrelated real font warning")
            font_lg.error("Could not get FontBBox from font descriptor error-level")
        finally:
            font_lg.removeHandler(handler)
        self.assertEqual(
            records,
            ["Unrelated real font warning", "Could not get FontBBox from font descriptor error-level"],
        )

    def test_drawings_pass_skips_font_loading(self) -> None:
        from unittest import mock

        import pdfminer.pdfinterp as pi

        doc = self.compat.open(str(SAMPLE))
        try:
            with mock.patch.object(pi.PDFResourceManager, "get_font", side_effect=AssertionError("font loaded")) as mf:
                drawings = doc[0].get_drawings(extended=True)
            self.assertGreater(len(drawings), 0)
            mf.assert_not_called()
        finally:
            doc.close()


if __name__ == "__main__":
    unittest.main()
