"""Format detection and in-memory input (bobine 0.11, rung 2).

``bobine.detect_format(path)`` is the decision ``convert()`` makes, and
``HybridConverter.convert_bytes`` runs the two routes whose backend takes
bytes. Text needs no models, so these run without ONNX.

The JATS fixture is the corpus article ``test_jats.rs`` reads; every JATS case
is skipped when the untracked ``ikat-corpus`` junction is absent.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import bobine

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "ruled_table.pdf"
DOCX = ROOT / "tests" / "fixtures" / "office" / "basic.docx"
JATS = ROOT / "ikat-corpus" / "jats" / "chem-olive-2024.xml"

ARTICLE = """<?xml version="1.0" encoding="UTF-8"?>
<article><front><article-meta><title-group><article-title>T</article-title>
</title-group></article-meta></front><body><p>hi</p></body></article>
"""


class DetectFormat(unittest.TestCase):
    def test_signatures(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self.assertEqual(bobine.detect_format(str(FIXTURE)), "pdf")
            self.assertEqual(bobine.detect_format(str(DOCX)), "docx")

            notes = tmp / "notes.txt"
            notes.write_text("# Notes\n", encoding="utf-8")
            self.assertEqual(bobine.detect_format(str(notes)), "text")

            # No extension in the name is still text.
            bare = tmp / "README"
            bare.write_text("just some words\n", encoding="utf-8")
            self.assertEqual(bobine.detect_format(str(bare)), "text")

            # Content beats the extension.
            disguised = tmp / "paper.txt"
            disguised.write_bytes(FIXTURE.read_bytes())
            self.assertEqual(bobine.detect_format(str(disguised)), "pdf")

            article = tmp / "article.xml"
            article.write_text(ARTICLE, encoding="utf-8")
            self.assertEqual(bobine.detect_format(str(article)), "jats")

            config = tmp / "config.xml"
            config.write_text("<config><x/></config>\n", encoding="utf-8")
            self.assertEqual(bobine.detect_format(str(config)), "text")

    def test_binary_and_unnamed_containers_raise(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            binary = tmp / "picture.txt"
            binary.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
            with self.assertRaises(RuntimeError):
                bobine.detect_format(str(binary))

            archive = tmp / "archive.txt"
            archive.write_bytes(b"PK\x03\x04rest of the package")
            with self.assertRaises(RuntimeError):
                bobine.detect_format(str(archive))

    def test_broken_pdf_keeps_its_extension(self):
        with tempfile.TemporaryDirectory() as td:
            broken = Path(td) / "truncated.pdf"
            broken.write_bytes(b"this is not a pdf at all\n")
            self.assertEqual(bobine.detect_format(str(broken)), "pdf")


class ConvertBytes(unittest.TestCase):
    def test_text(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conv = bobine.HybridConverter(bobine.ConverterConfig(), str(tmp / "cache"))
            md = conv.convert_bytes("notes.txt", b"# Notes\n\nbody\n", str(tmp / "work"))
            self.assertEqual(md, "# Notes\n\nbody\n")

    def test_text_reports_phases(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            seen: list[tuple[str, str]] = []
            conv = bobine.HybridConverter(bobine.ConverterConfig(), str(tmp / "cache"))
            conv.convert_bytes(
                "notes.txt",
                b"# Notes\n",
                str(tmp / "work"),
                on_phase=lambda phase, event: seen.append((phase, event)),
            )
            self.assertEqual(
                seen,
                [
                    ("source", "started"),
                    ("source", "completed"),
                    ("assemble", "started"),
                    ("assemble", "completed"),
                ],
            )

    def test_jats(self):
        if not JATS.is_file():
            self.skipTest(f"missing corpus fixture: {JATS}")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conv = bobine.HybridConverter(bobine.ConverterConfig(), str(tmp / "cache"))
            md = conv.convert_bytes(JATS.name, JATS.read_bytes(), str(tmp / "work"))
            self.assertTrue(md.startswith("#"), md[:80])
            # Same staging as the path route: the markdown lands in work_dir.
            staged = tmp / "work" / f"{JATS.stem}.md"
            self.assertEqual(staged.read_text(encoding="utf-8"), md)

    def test_pdf_refusal(self):
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conv = bobine.HybridConverter(bobine.ConverterConfig(), str(tmp / "cache"))
            with self.assertRaises(RuntimeError) as ctx:
                conv.convert_bytes("paper.pdf", FIXTURE.read_bytes(), str(tmp / "work"))
            self.assertIn("from bytes is not supported yet; pass a path", str(ctx.exception))


class StubDocumentsTheNewSurface(unittest.TestCase):
    def test_names_exist(self):
        self.assertTrue(callable(bobine.detect_format))
        self.assertTrue(callable(bobine.HybridConverter.convert_bytes))


if __name__ == "__main__":
    unittest.main()
