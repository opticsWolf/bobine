"""`convert_document`: markdown and report in one call (bobine 0.11, rung 4).

The old shape was `convert()` then `last_report()`. The returned dict now
carries "markdown" beside every key `last_report()` returns, for the same
run. Text files need no models, so these tests are cheap and always run; the
PDF case uses the fast path (`RoutingMode.Never`) with ONNX disabled.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import bobine

REPORT_KEYS = (
    "status",
    "pages_total",
    "pages_done",
    "pages_fast",
    "pages_surgical",
    "pages_full_structure",
    "issues",
    "stage_timings",
)
FIXTURE = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "ruled_table.pdf"
)


def _text_source(tmp: Path) -> Path:
    source = tmp / "notes.txt"
    # Bytes, not text mode: the text route returns the file verbatim, and
    # text-mode writing would rewrite "\n" as the platform's line ending.
    source.write_bytes(b"# Hi\n\nBody text.\n")
    return source


def _never_converter(cache_dir: Path) -> "bobine.HybridConverter":
    return bobine.HybridConverter(
        bobine.ConverterConfig(
            routing_mode=bobine.RoutingMode.Never, use_onnx=False
        ),
        cache_dir=str(cache_dir),
    )


class ConvertDocumentMethod(unittest.TestCase):
    def test_text_file_returns_markdown_and_the_report(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = _text_source(tmp)
            conv = _never_converter(tmp / "cache")

            out = conv.convert_document(str(source), str(tmp / "work"))
            self.assertEqual(out["markdown"], "# Hi\n\nBody text.\n")
            for key in REPORT_KEYS:
                self.assertIn(key, out, f"missing report key {key}")
            self.assertEqual(out["status"], "success")
            self.assertEqual(out["pages_total"], 0)
            self.assertEqual(out["issues"], [])
            self.assertEqual(out["stage_timings"], [])

            # The same keys, and the same values, as last_report().
            report = conv.last_report()
            self.assertEqual(
                {key: out[key] for key in REPORT_KEYS},
                {key: report[key] for key in REPORT_KEYS},
            )

    def test_markdown_matches_convert(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = _text_source(tmp)
            conv = _never_converter(tmp / "cache")

            converted = conv.convert(str(source), str(tmp / "work"))
            out = conv.convert_document(str(source), str(tmp / "work"))
            self.assertEqual(out["markdown"], converted)

    def test_pdf_fast_path_returns_both(self):
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conv = _never_converter(tmp / "cache")
            out = conv.convert_document(str(FIXTURE), str(tmp / "work"))

            self.assertTrue(out["markdown"].strip())
            self.assertEqual(out["status"], "success")
            self.assertGreater(out["pages_total"], 0)
            self.assertEqual(out["pages_done"], out["pages_total"])

    def test_missing_source_raises(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conv = _never_converter(tmp / "cache")
            with self.assertRaises(RuntimeError) as caught:
                conv.convert_document(str(tmp / "nope.txt"), str(tmp / "work"))
            self.assertIn("Document not found", str(caught.exception))

    def test_cancellation_is_reported_with_the_pages_made(self):
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conv = _never_converter(tmp / "cache")
            out = conv.convert_document(
                str(FIXTURE),
                str(tmp / "work"),
                should_continue=lambda: False,
            )
            self.assertEqual(out["status"], "cancelled")
            self.assertEqual(out["pages_done"], 0)
            self.assertEqual(
                [(issue["page"], issue["kind"]) for issue in out["issues"]],
                [(0, "cancelled")],
            )


class ConvertDocumentFunction(unittest.TestCase):
    def test_text_file_returns_markdown_and_the_report(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = _text_source(tmp)

            out = bobine.convert_document(
                str(source),
                str(tmp / "work"),
                config=bobine.ConverterConfig(
                    routing_mode=bobine.RoutingMode.Never, use_onnx=False
                ),
                cache_dir=str(tmp / "cache"),
            )
            self.assertEqual(out["markdown"], "# Hi\n\nBody text.\n")
            for key in REPORT_KEYS:
                self.assertIn(key, out, f"missing report key {key}")
            self.assertEqual(out["status"], "success")

    def test_defaults_need_no_config(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = _text_source(tmp)

            out = bobine.convert_document(
                str(source), str(tmp / "work"), cache_dir=str(tmp / "cache")
            )
            self.assertEqual(out["markdown"], "# Hi\n\nBody text.\n")
            self.assertEqual(out["status"], "success")

    def test_markdown_matches_convert_to_markdown(self):
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            config = bobine.ConverterConfig(
                routing_mode=bobine.RoutingMode.Never, use_onnx=False
            )
            cache = str(tmp / "cache")

            converted = bobine.convert_to_markdown(
                str(FIXTURE), config, str(tmp / "work"), cache
            )
            out = bobine.convert_document(
                str(FIXTURE), str(tmp / "work"), config=config, cache_dir=cache
            )
            self.assertEqual(out["markdown"], converted)
            self.assertEqual(out["status"], "success")


if __name__ == "__main__":
    unittest.main()
