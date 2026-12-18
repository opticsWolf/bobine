"""Diagnostics for the last run (bobine 0.10.4).

`last_report()` says whether a run degraded and where, and `gate_stats()`
exposes the render-health counters. A fast (never) run of a real fixture
needs no models, so these tests are cheap and always run.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import bobine

FIXTURE = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "ruled_table.pdf"
)
GATE_KEYS = (
    "pages_checked",
    "pages_fired",
    "math_spans_suppressed",
    "math_spans_salvaged",
)


def _never_converter(cache_dir: Path) -> "bobine.HybridConverter":
    return bobine.HybridConverter(
        bobine.ConverterConfig(
            routing_mode=bobine.RoutingMode.Never, use_onnx=False
        ),
        cache_dir=str(cache_dir),
    )


class LastReport(unittest.TestCase):
    def test_fast_pdf_run_reports_success(self):
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conv = _never_converter(tmp / "cache")
            md = conv.convert(str(FIXTURE), str(tmp / "work"))
            self.assertTrue(md.strip())

            report = conv.last_report()
            self.assertEqual(report["status"], "success")
            self.assertGreater(report["pages_total"], 0)
            self.assertEqual(report["pages_done"], report["pages_total"])
            self.assertEqual(
                report["pages_fast"]
                + report["pages_surgical"]
                + report["pages_full_structure"],
                report["pages_done"],
            )
            self.assertEqual(report["issues"], [])

            stats = conv.gate_stats()
            for key in GATE_KEYS:
                self.assertIn(key, stats)

    def test_text_run_reports_success_without_pages(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = tmp / "doc.txt"
            source.write_text("# Hi\n\nbody\n", encoding="utf-8")
            conv = _never_converter(tmp / "cache")
            conv.convert(str(source), str(tmp / "work"))

            report = conv.last_report()
            self.assertEqual(report["status"], "success")
            self.assertEqual(report["pages_total"], 0)
            self.assertEqual(report["pages_done"], 0)
            self.assertEqual(report["issues"], [])

    def test_stage_timings_shape(self):
        # Per-stage wall-clock totals (0.11): the key is always there, and a
        # fast-path run reaches no page stage, so it is an empty list.
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conv = _never_converter(tmp / "cache")
            conv.convert(str(FIXTURE), str(tmp / "work"))

            report = conv.last_report()
            self.assertIn("stage_timings", report)
            self.assertIsInstance(report["stage_timings"], list)
            self.assertEqual(report["stage_timings"], [])

            # A text file reaches no page stage either.
            source = tmp / "doc.txt"
            source.write_text("# Hi\n\nbody\n", encoding="utf-8")
            conv.convert(str(source), str(tmp / "work2"))
            self.assertEqual(conv.last_report()["stage_timings"], [])

    def test_cancelled_run_is_reported(self):
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conv = _never_converter(tmp / "cache")
            conv.ingest_document(
                str(FIXTURE),
                str(tmp / "out"),
                should_continue=lambda: False,
            )

            report = conv.last_report()
            self.assertEqual(report["status"], "cancelled")
            self.assertEqual(report["pages_done"], 0)
            self.assertEqual(
                [(issue["page"], issue["kind"]) for issue in report["issues"]],
                [(0, "cancelled")],
            )


if __name__ == "__main__":
    unittest.main()
