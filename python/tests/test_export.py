"""Exporters through `convert_document(..., outputs=...)` (bobine 0.11, rung 6).

The default call stays markdown-only; selecting `"ir"` and `"chunks"` adds
the `bobine-ir` JSON document (as a Python dict) and the chunk list.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import bobine

FIXTURE = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "ruled_table.pdf"
)


def _source(tmp: Path, body: bytes = b"# Title\n\nBody text.\n") -> Path:
    source = tmp / "notes.txt"
    source.write_bytes(body)
    return source


def _never_config() -> "bobine.ConverterConfig":
    return bobine.ConverterConfig(routing_mode=bobine.RoutingMode.Never, use_onnx=False)


class ConvertDocumentOutputs(unittest.TestCase):
    def test_default_is_markdown_only(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = _source(tmp)
            conv = bobine.HybridConverter(
                _never_config(), cache_dir=str(tmp / "cache")
            )
            out = conv.convert_document(str(source), str(tmp / "work"))
            self.assertEqual(out["markdown"], "# Title\n\nBody text.\n")
            self.assertNotIn("ir", out)
            self.assertNotIn("chunks", out)

    def test_outputs_selects_ir_json_document(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = _source(tmp)
            conv = bobine.HybridConverter(
                _never_config(), cache_dir=str(tmp / "cache")
            )
            out = conv.convert_document(
                str(source),
                str(tmp / "work"),
                outputs=("markdown", "ir"),
            )
            self.assertEqual(out["markdown"], "# Title\n\nBody text.\n")
            self.assertNotIn("chunks", out)
            doc = out["ir"]
            self.assertEqual(doc["schema"], "bobine-ir")
            self.assertEqual(doc["version"], 1)
            nodes = doc["ir"]["nodes"]
            self.assertTrue(nodes)
            self.assertEqual(nodes[0]["id"], "#/pages/0")
            self.assertEqual(nodes[0]["item"]["PageText"]["markdown"], out["markdown"])

    def test_outputs_selects_chunks_with_heading_path_pages_source(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = _source(
                tmp,
                b"# Paper\n\nIntro paragraph.\n\n## Methods\n\nMore text.\n",
            )
            conv = bobine.HybridConverter(
                _never_config(), cache_dir=str(tmp / "cache")
            )
            out = conv.convert_document(
                str(source),
                str(tmp / "work"),
                outputs=("chunks",),
            )
            self.assertNotIn("markdown", out)
            self.assertNotIn("ir", out)
            chunks = out["chunks"]
            self.assertGreaterEqual(len(chunks), 2)
            for chunk in chunks:
                self.assertIn("text", chunk)
                self.assertIn("heading_path", chunk)
                self.assertIn("pages", chunk)
                self.assertIn("source", chunk)
            self.assertEqual(chunks[0]["heading_path"], ["Paper"])
            self.assertIn(["Paper", "Methods"], [c["heading_path"] for c in chunks])
            self.assertTrue(chunks[0]["source"])
            self.assertEqual(chunks[0]["source"][0], "#/pages/0")

    def test_bad_output_name_raises_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = _source(tmp)
            conv = bobine.HybridConverter(
                _never_config(), cache_dir=str(tmp / "cache")
            )
            with self.assertRaises(ValueError) as caught:
                conv.convert_document(
                    str(source), str(tmp / "work"), outputs=("markdown", "bogus")
                )
            self.assertIn("unknown output 'bogus'", str(caught.exception))

    def test_pdf_fast_path_exports_ir_and_chunks_with_pages(self):
        self.assertTrue(FIXTURE.is_file(), FIXTURE)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conv = bobine.HybridConverter(
                _never_config(), cache_dir=str(tmp / "cache")
            )
            out = conv.convert_document(
                str(FIXTURE),
                str(tmp / "work"),
                outputs=("markdown", "ir", "chunks"),
            )
            self.assertTrue(out["markdown"].strip())
            self.assertEqual(out["ir"]["schema"], "bobine-ir")
            self.assertTrue(out["ir"]["ir"]["nodes"])
            self.assertTrue(out["chunks"])
            self.assertIn(0, out["chunks"][0]["pages"])


class ConvertDocumentFunctionOutputs(unittest.TestCase):
    def test_module_function_honours_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            source = _source(tmp)
            out = bobine.convert_document(
                str(source),
                str(tmp / "work"),
                config=_never_config(),
                cache_dir=str(tmp / "cache"),
                outputs=("markdown", "ir", "chunks"),
            )
            self.assertEqual(out["markdown"], "# Title\n\nBody text.\n")
            self.assertEqual(out["ir"]["schema"], "bobine-ir")
            self.assertIsInstance(out["chunks"], list)
            self.assertTrue(out["chunks"])


if __name__ == "__main__":
    unittest.main()
