"""The per-document timeout (bobine 0.11, rung 4).

`ConverterConfig(document_timeout_secs=...)` caps one PDF run. These tests
cover the constructor contract (accepted values, refused values, the getter)
and the end-to-end stop: a budget of one nanosecond has always passed by the
first page, so the run stops before the last page and says why.
"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import bobine

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "ruled_table.pdf"


class Constructor(unittest.TestCase):
    def test_default_is_no_limit(self):
        self.assertIsNone(bobine.ConverterConfig().document_timeout_secs)

    def test_accepts_a_positive_number(self):
        cfg = bobine.ConverterConfig(document_timeout_secs=2.5)
        self.assertEqual(cfg.document_timeout_secs, 2.5)

    def test_getter_reads_back_the_value(self):
        for value in (0.001, 1.0, 3600.0):
            cfg = bobine.ConverterConfig(document_timeout_secs=value)
            self.assertEqual(cfg.document_timeout_secs, value)

    def test_the_option_is_the_last_keyword(self):
        # Appended last, so existing positional callers keep working.
        cfg = bobine.ConverterConfig(True, True, True)
        self.assertIsNone(cfg.document_timeout_secs)

    def test_refuses_a_budget_that_can_never_elapse(self):
        for bad in (0, 0.0, -1, -0.5, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError, msg=repr(bad)):
                bobine.ConverterConfig(document_timeout_secs=bad)


class TheRunStops(unittest.TestCase):
    def test_a_passed_budget_ends_the_run_as_partial_success(self):
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = bobine.ConverterConfig(
                routing_mode=bobine.RoutingMode.Never,
                use_onnx=False,
                document_timeout_secs=1e-9,
            )
            conv = bobine.HybridConverter(cfg, cache_dir=str(tmp / "cache"))
            conv.convert(str(FIXTURE), str(tmp / "work"))

            report = conv.last_report()
            self.assertGreater(report["pages_total"], 0)
            self.assertLess(report["pages_done"], report["pages_total"])
            self.assertEqual(report["status"], "partial_success")
            kinds = [issue["kind"] for issue in report["issues"]]
            self.assertEqual(kinds, ["timeout"], report["issues"])
            self.assertIn("document timeout", report["issues"][0]["message"])

    def test_without_the_option_every_page_still_converts(self):
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conv = bobine.HybridConverter(
                bobine.ConverterConfig(
                    routing_mode=bobine.RoutingMode.Never, use_onnx=False
                ),
                cache_dir=str(tmp / "cache"),
            )
            md = conv.convert(str(FIXTURE), str(tmp / "work"))

            report = conv.last_report()
            self.assertTrue(md.strip())
            self.assertEqual(report["status"], "success")
            self.assertEqual(report["pages_done"], report["pages_total"])
            self.assertEqual(report["issues"], [])


if __name__ == "__main__":
    unittest.main()
