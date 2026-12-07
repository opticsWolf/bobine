"""Phase progress (bobine 0.11).

``on_phase(phase, event)`` reports a started/completed pair per phase with the
snake_case names. A text file needs no models, so this runs without ONNX.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import bobine

FIXTURE = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "ruled_table.pdf"
)


def _never_converter(cache_dir: Path) -> "bobine.HybridConverter":
    return bobine.HybridConverter(
        bobine.ConverterConfig(routing_mode=bobine.RoutingMode.Never, use_onnx=False),
        cache_dir=str(cache_dir),
    )


class PhaseHook(unittest.TestCase):
    def test_text_file_reports_source_then_assemble(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = tmp / "notes.txt"
            source.write_text("# Notes\n\nbody\n", encoding="utf-8")
            seen: list[tuple[str, str]] = []
            conv = _never_converter(tmp / "cache")
            md = conv.convert(
                str(source),
                str(tmp / "work"),
                on_phase=lambda phase, event: seen.append((phase, event)),
            )
            self.assertIn("Notes", md)
            self.assertEqual(
                seen,
                [
                    ("source", "started"),
                    ("source", "completed"),
                    ("assemble", "started"),
                    ("assemble", "completed"),
                ],
            )

    def test_fast_pdf_reports_source_pages_then_assemble(self):
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            seen: list[tuple[str, str]] = []
            conv = _never_converter(tmp / "cache")
            md = conv.convert(
                str(FIXTURE),
                str(tmp / "work"),
                on_phase=lambda phase, event: seen.append((phase, event)),
            )
            self.assertTrue(md.strip())
            self.assertEqual(
                seen,
                [
                    ("source", "started"),
                    ("source", "completed"),
                    ("pages", "started"),
                    ("pages", "completed"),
                    ("assemble", "started"),
                    ("assemble", "completed"),
                ],
            )
            # The fast path loads nothing, so it must not claim a model load.
            self.assertNotIn("load_models", [phase for phase, _ in seen])

    def test_ingest_accepts_the_same_callback(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = tmp / "notes.txt"
            source.write_text("body\n", encoding="utf-8")
            seen: list[str] = []
            doc = bobine.ingest_document(
                str(source),
                str(tmp / "out"),
                cache_dir=str(tmp / "cache"),
                on_phase=lambda phase, event: seen.append(f"{phase}:{event}"),
            )
            self.assertTrue(Path(doc.md_path).is_file())
            self.assertEqual(
                seen,
                ["source:started", "source:completed", "assemble:started", "assemble:completed"],
            )


if __name__ == "__main__":
    unittest.main()
