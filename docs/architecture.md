# bobine — Architecture

A standalone **PDF / Office / text → Markdown ingestion engine**, implemented
in Rust (`bobine_rs` crate) with Python bindings via PyO3/maturin
(`import bobine`). This document explains how the pieces fit, the data
flows, and the non-obvious invariants.

> Current release: **0.13.2**. This patch bumps the shared **embroider
> 0.17.2**, which preflights ONNX Runtime presence and version (>= 1.27)
> before `ort` loads the library and returns a clear error instead of a
> panic; 0.13.1's figure changes remain: embedded bitmap boxes are flipped
> to top-down once at construction, `Auto` fast-path pages cluster vector
> drawing paths, crop captioned figures, and report
> `IssueKind::MissingFigure` when a likely figure emits no picture. The
> 0.13.0 PP-OCRv6 OCR changes remain: **PP-OCRv6 small** default (medium
> opt-in via `ocr_model_tier`) from `opticsWolf/rapidocr-ppocrv6-onnx`,
> with BGR preprocessing, PP-OCRv6 DB thresholds, an 18,708-character
> dictionary, and tier-aware cache/status keys. 0.13.x is additive and adds
> no breaking API change.

> Template: `legacy/docs/architecture.md` (pure-Python bobine v0.2.0).

---

## 1. Goals & non-goals

**Goals**
- Convert PDF (fast native text + optional ONNX heavy passes), Office
  (docx/xlsx/pptx/doc/xls/ppt), and text documents (txt/md) to markdown.
- Formula recognition via **TexTeller** ONNX (ViT encoder → RoBERTa decoder).
- Page layout analysis via **PP-DocLayout_plus-L** (RT-DETR); text OCR
  via **PP-OCRv6** det+rec ONNX (small default, medium opt-in).
- Expose everything to Python with **zero Python ML dependencies** — no
  torch, no optimum, no opencv. The heavy lifting is pure Rust.

**Non-goals** (by design)
- No database, no embedding, no UI. The consumer owns storage/embedding.
- No RapidLaTeXOCR: TexTeller replaced it (5× faster per crop, better
  accuracy; costs ~1 GB more RAM).
- No CUDA-version coupling: `ort` uses `load-dynamic`; point
  `ORT_DYLIB_PATH` at any modern onnxruntime (≥1.28), CUDA included.

---

## 2. Module map

```
src/
├── lib.rs            crate root, re-exports
├── config.rs         ConverterConfig (Routing/Runtime/Render/Model/Text/
│                     Provider/Health/Math groups, #[non_exhaustive] with
│                     with_* builders, #[serde(flatten)] — wire format
│                     unchanged), RoutingMode, FormulaBackend, ModelPrecision,
│                     ModelQuantization, OcrModelTier, ImageMode (Link/EmbedBase64) +
│                     RenderOpts.image_mode/max_embed_bytes/preserve_layout;
│                     Device/Precision vocabulary + runtime_plan() (pure:
│                     the CUDA state is an argument)
├── error.rs          BobineError enum
├── format.rs         InputFormat: content-first detection (magic/ZIP/OLE2/
│                     JATS root), the one dispatch decision
├── report.rs         RunStatus / IssueKind (incl. MissingFigure) / Stage /
│                     StageTiming / ConversionReport / ConvertedOutput
├── progress.rs       Phase / PhaseEvent progress contract
├── engine.rs         OnnxEngine — lazy model manager
│                     (TexTeller/Layout/OCR/Table/POTATR slots + provider
│                     resolution + model_status + bounded OCR result cache)
├── converter.rs      HybridConverter — core PDF/Office pipeline (~4.6 kLOC,
│                     split into claim_ranks / assign_glyph_owners /
│                     assign_region_lines / repair_seams / caption_block /
│                     figure_block / vector-figure clustering/cropping /
│                     text_block / table_block / math_blocks)
│                     (internals generic over PdfSource)
├── pdf_source.rs     PdfSource trait: converter ↔ PDF backend seam (chars,
│                     images, drawings, tables, structured math);
│                     pdf_oxide adapter + in-memory FakePdf test fakes
├── tex_teller.rs     TexTeller ONNX: preprocess → encoder → autoregressive decode
├── rapid_layout.rs   PP-DocLayout_plus-L (RT-DETR) → LayoutRegion
├── rapid_ocr.rs      PaddleOCR DBNet + CRNN: DB unclip (min-area rect +
│                     polygon offset), rotation-aware crops, CTC decode
├── rapid_table.rs    RapidTable (SLANet-plus): scanned-table → HTML
│                     (default table backend)
├── rapid_potatr.rs   POTATR page tables + captions → cells; P2 option-A
│                     routing claims them over layout regions (opt-in)
├── render_gate.rs    Render-health gate (Option C): OCR↔layer Jaccard
│                     probe + RenderGateStats, version-scoped < 0.3.79
├── build.rs          Emits `pdf_oxide_pre_0_3_79` cfg from Cargo.lock
│                     (gate expiry on the dep bump)
├── sanitize.rs       Post-OCR LaTeX repair (fences, split_cmds, script split)
├── mml.rs            MathML → LaTeX verbatim port (GREEK/OPS/FUNC_NAMES…
│                     tables, mml_to_tex + mathify + merge_math; 692-fixture
│                     byte-parity gate vs the shimmed Python reference)
├── math_source.rs    Tagged formula spans, origins, embedded files, reports
├── pdf_math_raw.rs   Bounded raw-object lookup for formula /AF, /A, /Alt, /NS
├── math_render.rs    Optional cached KaTeX validation / markup export
├── input_limits.rs   Shared path and in-memory source-size checks
├── ir.rs             Document IR (0.11.0): ConvertedIr / Node / NodeId /
│                     Item / Provenance / BBox / PageRender; numeric ids
│                     (JSON `#/texts/3`-style pointers on serde)
├── export/           Exporters over the IR: markdown.rs is the byte-exact
│                     Markdown renderer (page join, tail, galleries, title),
│                     json.rs is the versioned bobine-ir envelope
│                     (to_json/to_json_string/from_json; string node ids),
│                     chunks.rs splits into chunks with heading_path/pages/
│                     source (never cutting tables/code/math/paragraphs)
├── cli.rs            Optional CLI binary (feature `cli`, clap derive;
│                     [[bin]] name = "bobine"):
│                     `bobine convert <input> --to md,json,chunks`
├── jats.rs           JATS XML → GFM: convert_jats_str + JatsDocument
│                     (inline $…$ fused, display $$…\tag{N}$$, GFM tables,
│                     figure ![alt](href) links, sections/back-matter;
│                     .xml/.jats route here from convert())
├── tables.rs         HTML <table> → GFM pipe-table converter
├── excel.rs          Excel export: convert_excel → ExcelDocument
│                     (SheetData/CellData/CellJson) + csv/json/md renderers
├── office_images.rs  Office picture staging: IR walk + package-media
│                     fallback → positional splice + gallery
├── assets.rs         okf-asset:// staging store for unreferenced images
├── documents.rs      ConvertedDocument + YAML frontmatter (ingest layer)
├── runtime.rs        Where ONNX Runtime comes from: bootstrap over
│                     embroider's locator once per process, CUDA-DLL dirs,
│                     {dylib, source, version, set_by, cuda_dirs} report;
│                     execution_providers() probe for loaded EPs
├── hub_cache.rs      Pinned HuggingFace hub-cache fetch/cache probe
├── pipeline.rs       ingest_document / ingest_with_converter (warm path) /
│                     convert_directory / progress hooks
└── py_bindings.rs    PyO3 surface: bobine._native
python/bobine/        Python shim (__init__.py re-exports _native, __init__.pyi
                      stubs) + serve.py: `python -m bobine.serve`
legacy/               frozen pure-Python bobine v0.2.0 (reference implementation)
```

Dependency direction: `pipeline → converter → engine → (tex_teller |
rapid_layout | rapid_ocr | rapid_table | rapid_potatr)`; `converter → tables`,
`converter → pdf_source | math_source | math_render`,
`pdf_source → pdf_math_raw | math_source | input_limits`,
`converter → excel | office_images | input_limits`; `converter → ir`
(builds the IR alongside Markdown), `export::{markdown,json,chunks} → ir`
plus the pure Markdown post-processing helpers in `converter`; `src/cli.rs`
([[bin]] `bobine`, feature `cli`) → converter + export (clap only behind
`cli`); `pipeline →
excel` (workbook siblings); `documents/assets` sit beside the pipeline layer.
No cycles.

---

## 3. Data flows

### `HybridConverter.convert_pdf(path, work_dir)`

```
open pdf_oxide::api::Pdf
  for each page i:
    extract embedded images (if extract_images)
    page_md = route_page(pdf, i, work_dir)        ← routing decision
    maybe append image gallery
  join pages with "---" separators
```

### Per-page routing (`route_page`)

```
NEVER    → fast path (pdf_oxide to_markdown)                    [no models]
SURGICAL → scanned?  → full_structure_page_markdown
             else   → surgical_page_markdown (formula crops)
AUTO     → needs_onnx(page)? yes → full structure; else fast path
ALWAYS   → full structure on every page
```

Routing signals (mirroring the Python heuristics):
- **Math signal**: text-layer chars whose font matches TeX math keywords
  (`cmmi`, `cmsy`, `cmex`, …) or unicode math ranges (Greek, U+2200–22FF,
  U+1D400–1D7FF, …) above `math_char_threshold`.
- **Scanned**: fewer than `scanned_text_threshold` chars + page has images.

### Fast-path figures and diagnostics (0.13.1)

- Embedded images are converted from PDF-native bottom-up points to
  top-down once when `EmbeddedAsset`s are built. `interleave_images` flips
  page characters before finding the anchor line and caption, so a bitmap
  sits above its own caption rather than a line above it; `best_embedded_match`
  therefore compares like-for-like top-down boxes.
- In `Auto` mode, when `extract_images` is enabled, `fast_markdown_placed`
  calls `extract_vector_figures` in addition to placing embedded assets.
  `PdfSource::drawings` yields bottom-up `SourceDrawing` subpaths (pdf_oxide
  path operations with stroke inflation; backgrounds/clip paths and large
  white fills dropped). The converter flips and clusters them (12 pt gap,
  filtering page-sized frames, rules, and table regions), finds nearby
  figure captions above/below, renders the page once, and crops one image
  per caption group to `p{page}/fig{k}.png`. Cluster minimums use
  `RenderOpts::min_figure_area_pts`, the same threshold as embedded images
  and the gallery.
- After a page completes, if `extract_images` is enabled and the page
  contains figure captions or at least 15 non-table vector primitives but no
  picture was emitted, a `PageIssue` with
  `IssueKind::MissingFigure` (`"missing_figure"`) is recorded. `finish_report`
  turns any `MissingFigure` issue into `RunStatus::PartialSuccess`.
  `extract_images=false` skips both extraction and the warning.

### IR alongside Markdown (0.11.0)

```
converter (String path stays source of truth)
  ├── fast / surgical / attached-JATS / non-PDF
  │     → one Item::PageText per page (or per document)
  └── full-structure fs_region_dispatch / fs_assemble (PageWork)
        → typed Text / Caption / Table / Formula / Picture nodes
          (one per rendered region block, page + PDF-point bbox provenance)
                    │
                    ▼
       ConvertedIr { nodes, page_separator, promote_title,
                     embedded_math_tail, page_render }
         → ConvertedOutput::ir · HybridConverter::last_ir()
         → export::markdown::render_markdown(&ir) == returned Markdown
         → export::json::{to_json, from_json}      (bobine-ir envelope)
         → export::chunks::to_chunks(&ir, &opts)   (heading path/pages/source)
```

The IR is built alongside the existing `String` conversion; conversion
return values stay the same and the Markdown stays byte-identical. Per-page transforms that
happen after region dispatch (structured-math splices, heading promotion, code
fences, gallery sources) are recorded in `PageRender` entries; page joining,
embedded-math tail and `promote_document_title` are fields on `ConvertedIr`,
so `export::markdown::render_markdown` needs no converter state.

### Exporters (0.11.0)

```
ConvertedIr ──► export::markdown::render_markdown  (byte-exact Markdown)
            ├──► export::json::to_json             {schema:"bobine-ir",version:1,ir}
            │      from_json / from_json_str       refuses unknown schema/version
            └──► export::chunks::to_chunks         Vec<Chunk{text,heading_path,
                                                         pages,source}>
                                                   blocks split on blank lines;
                                                   never inside table/fence/$$/para;
                                                   oversized block = own chunk
```

`export::chunks` reuses the markdown exporter's page grouping and page-render
application, parses `Text` nodes and `PageText` blocks into atomic blocks
(headings skipped inside fenced code and `$$` math), mirrors page separators,
the embedded-math tail and title promotion, and verifies in tests that the
concatenated chunk text preserves every non-whitespace character of
`render_markdown(ir)` in order. `ChunkOpts { max_chars: 2000,
split_on_headings: true }` has `with_*` setters.

Python exposes the exporters through an opt-in keyword on both
`HybridConverter.convert_document` and module-level `bobine.convert_document`:
`outputs=None` means `("markdown",)` (no serialization cost); `"ir"` adds the
JSON envelope as a dict and `"chunks"` adds chunk dicts. The report keys are
always present.

The optional CLI (`cargo install bobine --features cli`) is
`src/cli.rs` behind `required-features = ["cli"]`; clap is an optional
dependency and is not compiled by the default build or the Python wheel:

```
bobine convert <input> [--to md,json,chunks] [-o <out_dir>] [--config <file>]
  HybridConverter::convert_document + hf_hub::resolve_cache_dir()
  writes <stem>.md · <stem>.json · <stem>.chunks.jsonl (one chunk per line)
  stderr: bobine: status=… pages=… issues=…
  exit 0 for success/partial_success, non-zero on error
```

`--config` loads a flat `ConverterConfig` JSON or TOML file (by extension,
else either is tried) and validates it.

### `convert()` / `convert_document()` dispatch

`InputFormat::detect(path)` (content first, extension as tie-breaker — see
`src/format.rs`) is the one parser decision shared by `convert`,
`convert_document`, `convert_to_markdown_with`, `is_supported`, the ingest
pipeline and `convert_bytes`:

| Detected `InputFormat` | Path |
|---|---|
| `Pdf` (`%PDF-` magic, or a `.pdf` with missing magic) | `convert_pdf_source` (routing modes) |
| `Docx` / `Xlsx` / `Pptx` / `Doc` / `Xls` / `Ppt` (ZIP/OLE2 named by extension, or extension fallback) | `convert_office_staged` (md + staged pictures) |
| `Jats` (`.xml` / `.jats` with an `<article>` root) | `convert_jats_str` |
| `Text` (everything else that is UTF-8; binary refused) | `convert_text`: binary sniff, then raw UTF-8 read |

`convert_bytes(name, bytes, work_dir, hooks)` uses `InputFormat::detect_bytes`
for in-memory JATS and text; other formats ask for a path. The text fallback
sniffs the first 512 bytes with `binaryornot-rs` (content-only — the extension
already had its say in the dispatch). A
binary file under a text-ish extension fails fast with
`UnsupportedFormat("binary file, not text: …")` instead of a raw
"invalid UTF-8" I/O error; an empty file is text and converts to `""`.
(v0.5.11+)

> Office export (Excel csv/json, picture staging) ships — see §12.

### Office conversion (`convert_office_staged`)

```
Document::open(path)                       ← office_oxide, magic-byte sniffed
md = doc.to_markdown()                     ← upstream rendering (footnote/hyperlink/
                                              formula-cell gaps logged upstream, no in-tree workarounds)
if !extract_images: return md              ← knob respected, md untouched
images = collect_office_images(doc.to_ir())
if images.empty(): images = collect_package_images(path)
return splice_office_images(md, images,    ← stage + positional rewrite +
                            <work>/<image_output_dir>/office/, stem)   gallery
```

Pure `HybridConverter::convert_office(path)` (associated function — no
state, config, or models) skips staging and returns the upstream markdown
as-is; the dispatcher always stages. Staged links are work-dir-relative
(`assets/office/img_<hash>.png`), so the ingest `stage_images` pass
promotes them to `okf-asset://` with no pipeline changes (it gained one
resolution candidate: work-dir-relative targets).

### Source and request size limits

`input_limits::ensure_input_file_size` runs before path-based conversion or
parsing for PDF, Office, JATS/XML, text, and workbook entry points. The shared
limit is 256 MiB (`MAX_INPUT_FILE_BYTES`); in-memory JATS conversion applies
the same limit to the XML byte slice. The HTTP host separately rejects
request bodies over 256 MiB before JSON decoding. A request body contains a
path, so the server body limit and the referenced-file limit protect different
inputs.

PDF attachment parsing has two additional per-file limits: 16 MiB for
document-level embedded sources, and 1 MiB for MathML associated with an
individual formula. These checks apply after `pdf_oxide` decodes attachment
streams. Consequently, they limit data Bobine passes to downstream parsers,
but do not bound decompression peak memory. Bobine also has no aggregate
attachment count or decoded-byte cap yet; the checks in the PDF object lookup
bound traversal work, not total decompressed attachment storage. Inline/base64
image output is separately capped at 4 MiB per image; larger images remain
file links.

### Excel export (`convert_excel`)

```
Document::open → as_xlsx / as_xls
  per sheet: grid of CellData { text (formatted display),
                                 value (typed: int/float/bool/text/null),
                                 formula (=… cached, never evaluated) }
  renderers: sheets_to_markdown (## {sheet} + GFM) · sheets_to_csv
             (RFC-4180, empty sheets skipped) · excel_to_json
pipeline: ingest writes <stem>.<sheet>.csv + <stem>.json siblings,
          recorded in ConvertedDocument.data_files
```

Integer-valued floats stay integers in JSON (`12`, not `12.0`);
dates/percents render as display text; errors keep text with `null` value;
interior empty rows are preserved (row alignment matters for formulas).

### Ingest pipeline (`ingest_document` / `ingest_with_converter`)

Two entry points, one body (`pipeline::ingest_with_converter`):

```
bobine.ingest_document(path, out, …)                 one-shot: build a
                                                     converter, use it, drop it
HybridConverter.ingest_document(path, out, …)        warm: reuse the sessions
                                                     this object already has

ingest_with_converter(converter, …):
  convert_to_markdown_with  → markdown text, images left loose in `out`
  write <stem>.md
  write_excel_siblings      → <stem>.<sheet>.csv + <stem>.json   (xls/xlsx)
  stage_images              → loose figures into `_assets/`, links rewritten
                              to `okf-asset://<id>`, `<stem>.md` rewritten
  page_count                → pdf_oxide, best-effort (0 on failure, warned)
  lint_fn?(md_text)         → optional `(fixed, content)`, written back
  ConvertedDocument { md_path, md_text, image_dir, image_count,
                      page_count, data_files }
```

The warm entry point is why 0.9 exists: the converter is the same object
across files, so `ensure_layout` / `ensure_ocr` / `ensure_tex_teller` find
their slot already loaded and the per-file model build disappears.
Sessions stay open until `close()` (or `with`, or the object is dropped);
a closed converter refuses work rather than rebuilding, so a caller always
knows whether it paid a reload. One document at a time — a concurrent call
raises PyO3's borrow error instead of corrupting state, and the callers in
the stack serialise (okfgraph's lock, the host's per-key lock).

`python -m bobine.serve` is this pipeline behind HTTP: one converter per
canonical settings key, kept warm until `--idle-seconds` elapse, with the
page callback streamed as NDJSON (`serve.py`; the conversion itself is
native).

---

## 4. OnnxEngine — lazy loading & degradation

Five lazy slots, each loaded on first use and cached:

| Slot | Model source | Loaded by |
|---|---|---|
| `tex_teller` | HuggingFace via `hf-hub` (blocking): `ModelQuantization::Fp32` (default) and `Int8` both resolve to the unified `opticsWolf/texteller3-onnx` serving repo (TexTeller3 canonical + OleehyO merged decoder, weight-identical; int8 byte-verified against the former Ji-Ha blobs), pinned revision | `ensure_tex_teller()` |
| `layout` | First-party HF `opticsWolf/pp-doclayout-plus-l-onnx` PP-DocLayout_plus-L (Apache-2.0; auto-download, probe-first) or local path (`set_layout_model()`) | `ensure_layout()` |
| `ocr` | First-party HF `opticsWolf/rapidocr-ppocrv6-onnx` PP-OCRv6 det+rec+dict (small default, medium opt-in; Apache-2.0; auto-download, probe-first) or local paths (`set_ocr_models()` / `set_ocr_models_with_dict()`) | `ensure_ocr()` |
| `table` | First-party `opticsWolf/slanet-plus-onnx` (byte-identical to RapidAI/RapidTable v2.0.0, Apache-2.0; ~7.8 MB) or local path via `set_table_model()` | `ensure_table()` (lazy — only on table regions) |
| `potatr` | First-party `opticsWolf/potatr-onnx` (kensho/POTATR-v1.1-Pub, MIT; ~116 MB) or local path via `set_potatr_model()` | `ensure_potatr()` (lazy — only on qualifying pages when `table_backend` selects Potatr) |

Degradation contract: model-load failures propagate as `BobineError`, but
`full_structure_page_markdown` failures are caught by the router
(`if let Ok(Some(md))`) and the page **falls back to the fast path** — a
missing layout.onnx never kills a conversion. `ModelPrecision::Fp16`
selects `*_fp16.onnx` filenames (shipped in the unified repo, 28-29/30
parity — see §8).

Provider resolution (0.9): `ConverterConfig::runtime_plan(cuda)` resolves
every slot from the **device** word plus the per-slot overrides, and the
engine reads that plan instead of the provider fields. It is pure — the
CUDA state is an argument — so the mapping is a table test, not a debate
(the `config.rs` unit tests).

`device` (`auto` / `cpu` / `cuda`, parsed through embroider's `DeviceReq`)
is the coarse knob; a per-slot `*_ort_providers` list still wins as the
expert override (`policy = "explicit"`):

| Slot | `auto` (default) | `cpu` | `cuda` | Why |
|---|---|---|---|---|
| layout, ocr | CUDA prepended when the loaded dylib exposes a usable CUDA EP | CPU | CUDA + CPU fallback | measured 12.3x / 3.6x on CUDA |
| table, potatr | **CPU-pinned** | CPU | CUDA + CPU fallback | SLANet measures 2-9x slower on CUDA (graph fragments across devices); the pin is a measurement, so an explicit `cuda` overrides it |
| tex_teller (encoder, decoder) | base `ort_providers` | CPU | CUDA + CPU fallback | fp32 is the default tier; Int8+CUDA and Fp16-without-CUDA are warned about |

`precision` (`auto` / `fp32` / `fp16` / `int8`) maps onto
`model_precision` / `model_quantization` and is authoritative when set;
`q8` is refused by name (no such artifact). Python's `describe()` (Rust:
`HybridConverter::runtime_report()`) reports the plan per pass with `policy`
(`auto-cuda`, `auto-cpu`, `cpu-pinned`, `cpu`, `cuda`, `explicit`), and
`providers = None` for an auto-CUDA slot until a
session lands — probing CUDA to describe a future load would load the
runtime for nothing.

Session construction runs through `engine::session_builder()`: the
`SessionPolicy::ort_defaults()` policy from the shared **embroider** crate
(this engine never tunes threads/optimization — declared explicitly since
v0.5.10), then embroider's `apply_providers` (clone-and-fallback
registration) and its `cuda_available()` probe. The probe is an
EP-availability check, deliberately not a registration probe: ort
2.0.0-rc.13 `with_execution_providers` returns `Ok` even against a CPU-only
dylib, which made the pre-embroider registration probe report CUDA on
every CPU box (the dylib's own commit-time fallback warning was the only
reveal). On CPU-only ONNX Runtime builds the probe is false and every slot
resolves to plain CPU — zero cost, no config needed either way.

Non-CUDA execution providers (`rocm`, `directml`, `openvino`, `coreml`,
`tensorrt`) are accepted explicitly and mapped to ORT dispatches; bobine
adds TensorRT to embroider's map and keeps the same clone-and-fallback
contract, so an EP the loaded dylib cannot register degrades to CPU.
`runtime::execution_providers()` probes what the loaded library supports.
None of these EPs is a default; only CUDA has measured per-slot defaults.

Ownership boundary with embroider (range `>=0.15, <0.18`, the crate
version okfgraph pins): this engine takes the session policy
(`SessionPolicy`), provider plumbing (`apply_providers`, `cuda_available`),
the shared pin resolution and cache surface (`cache_info_files`,
`fetch_repo_file`), and — since 0.9 — the one runtime locator
(`diag::locate_runtime` + `diag::prepare_cuda_dirs`, wrapped by
`runtime.rs`), so bobine, embroider and okfgraph find the same
`onnxruntime` binary without importing the Python module. Since 0.13.2
(embroider 0.17.2), model opens also benefit from embroider's pre-load
runtime check: a missing or older-than-1.27 library is refused with a
clear error naming the file, version, and minimum instead of an `ort`
panic, and a failed check is not cached so a corrected path can be
retried. Model fetch is
per-slot `hf_fetch`/explicit paths with this engine's own `hf_hub` clients
and repo constants (§8); every session is built and run here
(`session_builder` + slot code). embroider never sees converter weights
and runs no converter inference — it is the shared ONNX plumbing crate
that also contains the embedding/rerank/vision engines bobine never calls.

---

## 5. Coordinate spaces (the one real trap)

The Rust port is *simpler* than the Python one on this front:

| Space | Used for | Source |
|---|---|---|
| **PDF points (bottom-up)** | raw `SourceChar`, `SourceImage`, and `SourceDrawing` boxes at the `PdfSource` seam | pdf_oxide reports PDF-native points counted from the page bottom |
| **PDF points (top-down)** | formula boxes, region boxes, `EmbeddedAsset::bbox_pts`, IR bboxes | flip once with `page_h - y - height` before geometric matching |
| **Render pixels** | rendered page images, RapidLayout outputs | `render_page(dpi)`; scale factor `dpi / 72` |

Invariants:
- `flip_chars_topdown` / `flip_rect_topdown` convert bottom-up source boxes
  to top-down before clustering, caption matching, region assignment, and
  placement. `EmbeddedAsset::bbox_pts` is stored top-down; placement never
  re-flips it.
- `math_boxes_from_chars` returns **top-down points** after the source-box
  conversion.
- RapidLayout regions arrive in **render pixels** and are converted
  points-ward by dividing by `dpi/72` before cropping.
- `crop_image` maps top-down points → pixels with `dpi/72`; **no y-flip
  needed** there.
- `SourceImage` and `SourceDrawing` remain in PDF-native bottom-up points at
  the source seam; the converter flips them immediately before use.

---

## 6. Formula pipeline (SURGICAL)

1. **Detection**: identical heuristic to Python — math font keywords +
   unicode ranges over `extract_chars`; body fonts (`cmr`, `cmbx`)
   deliberately excluded.
2. **Line-aware merge**: chars → lines (0.8× median height baseline
   tolerance) → horizontal runs (gap ≤1.5× median height) → vertical merge
   only when lines horizontally overlap, gap fits line spacing, and merged
   box stays sane. Multi-line display equations = one crop.
3. **Recognition**: in-memory crop → `TexTeller::recognize_image` (path-based
   `recognize` stays as a thin wrapper; no PNG round-trip per crop):
   - trim white border (corner-sampled bg, threshold 15),
   - grayscale, fit within 448×448 (CatmullRom ≈ bicubic),
   - normalize `(x/255 − 0.9545467) / 0.15394445`, then pad bottom-right —
     the pad fill is 0.0 in *normalized* space (= raw ~243, background
     white), matching upstream's Normalize-before-pad order; padding with
     raw black measurably degrades recognition (e.g. `\oint` misreads),
   - encoder → `last_hidden_state` [1, 1024, 768],
   - greedy autoregressive decode via `decoder_model_merged.onnx` with
     KV-cache: false-branch prefill over `[bos]`, then one token per step
     with `use_cache_branch=true`. The decoder `present.*` `DynValue`
     handles are chained directly back as `past_key_values.*` inputs
     (no per-token host extraction/copy), names are precomputed once, and
     the one-token input buffer is reused; encoder cross-attention caches
     are pinned from the prefill (the true branch emits a broken zero-batch
     encoder cache). Greedy output is unchanged. Decodes stop early on a
     repetition loop (periodic suffix or repeated n-gram/token window) and
     a budget-exhausted decode without EOS is rejected rather than spliced
     as a truncated prefix.
   - BPE decode via `tokenizers` (`tokenizer.json`), bos `<s>`, eos `</s>`.
4. **Wrap + splice**: display vs inline chosen by
   `height > 1.6 × line_height ∥ width > formula_inline_max_width_pts`;
   LaTeX replaces the region's text-layer needle (whitespace-tolerant
   regex), unmatched blocks append at page end.

**P2 fallback** (`formula_layout_fallback=true`): when the text layer has
no math fonts, run RapidLayout and use `equation`-labelled regions
(`MATH_LAYOUT_LABELS`). Inline math is lost — opt-in only, same tradeoff
as Python.

### Tagged formula sources (0.10.0)

When `prefer_structured_math` is enabled, the PDF adapter reads tagged
`/Formula` elements from `pdf_oxide`'s parsed structure tree and aligns them
to page coordinates. The bounded raw-object lookup is restricted to those
formula elements and preserves normalized `/A` and `/NS` attributes, decodes
`/Alt` as a description, and follows `/AF` for associated MathML. Associated
files are reused from `extract_embedded_files()` only when the filename match
is unique; ambiguous or unregistered associations are skipped. Formula content
precedence is structure MathML, associated-file MathML, then description-only
`/Alt`. Structured spans replace only overlapping OCR candidates and are
spliced at their page positions. `math_source_report()` exposes counts and
warnings to callers. This path uses `pdf_oxide` for tree parsing and stream
decoding; Bobine does not implement a general PDF parser or decoder.

`math-validate` enables nonfatal KaTeX validation during extraction.
`math-export` enables the Rust `render_math_markup` API for HTML, MathML, or
both. Both features are opt-in on the Rust crate. The release workflow adds
`math-validate` when building published Python wheels; the default feature
list in `pyproject.toml` does not enable it for local source builds.

---

## 7. Full structure pipeline (AUTO/ALWAYS/scanned)

`full_structure_page_markdown`:
1. Render page at `render_dpi`.
2. **Render-health gate (Option C, version-scoped to pdf_oxide <
   0.3.79).** OCR↔text-layer word-Jaccard below threshold on a
   substantial layer means a corrupt render: discard the ONNX output,
   return `None` so the router falls back to the fast path
   (suppression-first math; opt-in inline `$…$` salvage). Judged before
   the expensive arms — outcome-equivalent to checking after, cheaper.
   Fires are loud (`warn!` + `RenderGateStats` + bench `report.md`).
3. `layout_regions` → regions in render pixels → converted to points,
   sorted reading order (y then x).
3. Per region:
   - `table` → **text layer first** (lossless on born-digital pages);
     runs through `html_tables_to_gfm` when enabled. Scans fall back to
     **RapidTable** (SLANet-plus): the crop is OCR'd, lines are matched
     into decoded cell quads, and the resulting HTML also goes through
     `html_tables_to_gfm`. Placeholder `[table: <label>]` remains as the
     last resort. With `table_backend = Potatr`, a page-level POTATR
     pre-pass runs first and claimed tables emit anchored markdown
     while suppressing their layout regions (P2 option A).
   - math labels → crop → TexTeller → `$$…$$`.
   - `figure`/`image` → crop saved to work_dir, `![](name.png)` link.
   - else → text layer first, page-level OCR fallback: PP-OCR detection +
     recognition run once on the full rendered page (lazily, on the first
     scanned region), and recognized lines are assigned to regions/table
     crops by geometry and claimed once (overlapping layout regions no
     longer duplicate or re-OCR text); `title` → `## heading`.
   - `OnnxEngine::ocr_lines` keeps a bounded content-hash LRU cache
     (`ocr_cache_max_entries` / `ocr_cache_max_bytes`, keyed by image
     content + OCR language/model paths) and clears it when OCR model
     paths change or the engine closes.
4. **Seam repair**: glyphs owned by no region are clustered into lines and
   re-assigned to the nearest region whose padded box contains them;
   only truly homeless lines fall through to a trailing block.
5. **Post-passes** (all modes): `promote_headings` maps scholarly section
   patterns (`I. X`, `3.1 Y`, `3.1.1 Z`, `A. W`) to `##`–`####`, guarded
   against prose/lists/axis labels; `promote_title` promotes the document
   title to `#` (first short block, or the first title-like heading on
   page 1).

---

## 8. Model acquisition

- **RapidTable (SLANet-plus)**: first-party
  `opticsWolf/slanet-plus-onnx` (byte-identical to RapidAI/RapidTable
  v2.0.0, Apache-2.0, ~7.8 MB). Default table backend (crop-level
  `table_block`); scanned tables only, born-digital pages use the text
  layer first.
- **POTATR page tables** (opt-in): first-party `opticsWolf/potatr-onnx`
  (kensho/POTATR-v1.1-Pub, MIT, ~116 MB, pinned `POTATR_REV`). Selected
  via `table_backend = Potatr|Auto`; P2 option-A routing claims tables
  over layout regions (see `docs/proposal_potatr.md`). Stays opt-in
  until the triple gate (accuracy + perf + trustworthy renders) flips
  it to `Auto`.
- **TexTeller**: downloaded automatically on first use into the shared
  hub cache (repo-isolated, pinned revisions). Default
  (`ModelQuantization::Fp32`):
  `https://huggingface.co/opticsWolf/texteller3-onnx`
  (`encoder_model.onnx` 344 MB, `decoder_model_merged.onnx` 909 MB,
  `tokenizer.json`, ~1.19 GB total) — TexTeller3 files canonical plus
  OleehyO's merged decoder verbatim, both upstreams proven weight-identical.
  The same repo also builds the `*_fp16.onnx` pair the upstreams lack, so
  `ModelPrecision::Fp16` filenames resolve (numerics measured: 28-29/30
  exact parity with fp32, differences confined to `\,` placement; see
  `docs/benchmarks.md`). Opt-in int8 (`ModelQuantization::Int8`):
  `encoder_model_dynamic-int8.onnx`,
  `decoder_model_merged_dynamic-int8.onnx`, `tokenizer.json`, ~303 MB —
  byte-identical to the former Ji-Ha files (sha256-verified), KV-cache
  interface retained.
- **RapidLayout / RapidOCR**: downloaded automatically on first use unless
  explicit local paths are set via `OnnxEngine::set_layout_model` /
  `set_ocr_models`. Layout: first-party `opticsWolf/pp-doclayout-plus-l-onnx`
  (RT-DETR-L, 20 classes, `pp_doclayout_plus_l.onnx` + `labels.txt`,
  ~130 MB, Apache-2.0 — byte-identical to the official PaddlePaddle
  export). Backend is detected from the input signature (`images` =
  YOLO path kept for custom models; `image`+`im_shape`+`scale_factor`
  = Paddle DETR path: direct 800x800 resize, /255, boxes already in
  original coords, score >= 0.5). Supersedes the YOLO export (lineage
  review closed by replacement). OCR:
  first-party `opticsWolf/rapidocr-ppocrv6-onnx` (pinned revision
  `e6d613f639d843527101f570972931704baf07ea`, Apache-2.0 — byte-identical
  to the official PaddlePaddle ONNX exports plus extracted charset text
  files). `ModelOpts.ocr_model_tier` selects `small` (default: ~31 MB,
  `ppocrv6_small_{det,rec}.onnx` + 18,708-line dict) or `medium` (opt-in:
  ~139 MB, same 18,708-line dict); the mirror also carries tiny's 6,904-line
  dict but tiny is not an exposed tier. PP-OCRv6 inference uses the CTC branch
  only (NRTR is training-only); small/medium produce 18,710 classes and
  `align_charset` adds the leading blank + trailing space. The rec exports
  carry no charset metadata, so the dict travels with the weights; local
  v6 ONNX overrides use `OnnxEngine::set_ocr_models_with_dict`, while the
  legacy `set_ocr_models` path still falls back to model metadata/ASCII.
  The PP-OCRv5 mirror remains available for local overrides; the v5 server
  tier was previously evaluated and rejected (not mirrored). Label lists /
  charsets are aligned against the model's actual class count at first decode,
  since exports vary in whether they include the leading CTC blank and
  trailing space classes.

## 9. Version pinning philosophy

Table-slot alternatives reviewed 2026-11-07: TableFormer (2022-03)
and TATR (2022) both predate SLANet_plus (2023 PaddleOCR improvement
for wireless/complex tables) — the SLANet slot stands. POTATR (2026) has
since been mirrored first-party (`opticsWolf/potatr-onnx`, MIT) and
integrated behind the opt-in `table_backend` flag (P2,
`docs/proposal_potatr.md`); TABLET 2025 and SLANet-1M 2025 still have no
clean ONNX serving artifacts; re-evaluate when they do.

Rust dependencies are locked in `Cargo.lock` (update deliberately with
`cargo update -p <crate>`, never blindly — the pdf_oxide 0.3.77→0.3.78
roll moved whole-corpus golden output and was reviewed file-by-file before
landing as v0.5.6). Model weights float too — no longer: every
converter weight (TexTeller fp32/int8, RapidLayout, RapidOCR det/rec,
SLANet-plus, POTATR) carries a pinned hub SHA next to its repo constant
(`*_REV`), verified present via the HF API, probe and download both
resolve the pin through embroider's shared surface (`cache_info_files`
+ `fetch_repo_file`). Current oxide pins: `office_oxide 0.1.16`,
`pdf_oxide 0.3.78`; the shared ONNX plumbing is `embroider 0.17`
(0.3 → 0.12 → 0.14.1 → 0.15.x → 0.17 in additive-only bumps: new model slots
and APIs only, every existing call site untouched; 0.9 additionally *adopts*
the locator and `prepare_cuda_dirs`)
(crates.io — same crate OKFgraph's embeddings use). The one external
binary contract is **onnxruntime itself**: `ort` 2.0-rc requires ≥1.28; a
stale system DLL fails at session creation with a clear `BadVersion`
error. Set `ORT_DYLIB_PATH` explicitly in CI/dev (e.g. the venv's
`onnxruntime/capi/onnxruntime.dll`).

## 10. Testing strategy

Three layers:

1. **Unit tests** (`#[cfg(test)]` modules, 279 lib tests passed / 2 ignored): pure logic —
   tables parsing, splice/ws_replace, math-font/unicode classifiers,
   TexTeller preprocessing shape/range, white-border trim, LetterBox,
   IoU/NMS, config serde round-trip, Excel renderers (GFM/CSV/JSON schema),
   office splice/collect, the device/precision resolution tables and the
   runtime-report classification. No models, no files.
2. **Integration** (`tests/`): real fixtures, no mocks —
   `test_office` (12: generated OOXML fixtures, ordered-content + staged
   pictures + goldens), `test_excel` (6: typed values, csv round-trip,
   ingest siblings), `test_golden` (2: PDF corpus + figures goldens — the
   tripwire for upstream pdf_oxide changes), `test_rapid_table` (model
   load + recognize), `test_converter` (7: config, text files, error
   paths, PDF fast paths incl. the ~2 min full-paper AUTO run), plus the
   0.11 suites `test_source` (10), `test_convert_document` (5), `test_cli`
   (4), `test_jats` (4), `test_phases` (3), `test_pipeline_sources` (2)
   and `test_potatr` (1); 0.12 adds OCR cache/provider tests inside the lib
   suite, 0.13 adds OCR tier/dictionary/cache-key tests, and 0.13.1 adds
   bottom-up bitmap box, `Auto` vector-figure, and `MissingFigure` tests.
   `test_golden_models` pins Auto/Surgical output (opt-in with
   `--ignored`; `BOBINE_GOLDEN_FIXTURES=a,b` restricts a run/update).
3. **Python bindings** (`python/tests/`, standard-library `unittest`, no
   pytest, no models): a fresh interpreter keeps `onnxruntime` out of
   `sys.modules` and still finds the library; the device/precision words,
   their resolution and `describe()` / `runtime_report()`; the warm converter (`ingest_document`
   across several files, `close()`/`with`, use-after-close); the host's
   pool rules and every route against a stub converter, plus one real
   model-free conversion through `python -m bobine.serve`; that
   `__init__.pyi` still describes the real object; and the site
   badge/pyproject version guard and that the release matrix still covers
   every Python bobine claims to support (88 tests, 2 skipped here). CI runs it
   in the linux wheel job.

   Run: `maturin develop` + `python -m unittest discover -s python/tests`.

Golden policy: goldens pin *intentional* output. Regenerate only via
`BOBINE_UPDATE_GOLDENS=1` after reviewing the diff (`tests/golden/` for
PDF, `tests/golden/office/` for OOXML — deterministic thanks to
content-hash staged links). Fixture provenance lives in
`tests/fixtures/SOURCES.md` (CC BY 4.0 arXiv trims + generated scanned
page + generated OOXML fixtures via `examples/gen_office_fixtures.rs`).

Run: `cargo test` (needs `ORT_DYLIB_PATH` — without a resolvable dylib
the test binary aborts). CI (`.github/workflows/ci.yml`) runs the full
locked suite on ubuntu with a CPU onnxruntime. Legacy Python keeps its own
frozen tests under `legacy/tests/`.

## 11. Licensing layout

- bobine_rs code: **Apache-2.0 OR MIT** (dual).
- `tests/fixtures/`: CC BY 4.0 arXiv papers (attribution in
  `tests/fixtures/SOURCES.md`).
- `legacy/`: frozen Python bobine v0.2.0, keeps its own dual license and
  vendored third-party notices.

---

## 12. Office export subsystem (v0.5.x)

The subsystem has three
parts with deliberately different trust levels:

- **`convert_office`** — thin delegation (`Document::open` +
  `to_markdown`). All rendering intelligence is office_oxide's; bobine
  pins *must-hold* behavior in `test_office` (GFM tables, sheet/slide
  `##` boundaries, typed cells, alt text). Upstream gaps still open:
  hyperlink URLs, pptx TSV tables. Fixed upstream in office_oxide 0.1.16
  (was: footnote bodies, xlsx formula cached values, pptx bullets —
  goldens prove all three). No in-tree workarounds — upstream
  fixes with minimal repros instead.
- **`office_images`** — bobine-owned staging. DOCX uses the IR walk
  (document order, alt text, decorative + link-only skipped,
  table/textbox/note nesting); PPTX uses its slide shape model and inserts
  pictures into their slide section; XLSX uses the `*/media/*` package scan
  (filename-stem alt) and appends a gallery. DOCX links pair positionally
  with IR images. `ingest_document` promotes all staged images identically.
- **`excel`** — bobine-owned data model over office_oxide cell access
  (`format_cell_value` for xlsx, `as_text` for xls). Formulas are cached
  values only, never evaluated — a load-bearing decision for JSON consumers.

Fixture strategy differs from PDF by necessity: no Office corpus can be
redistributed, so `examples/gen_office_fixtures.rs` *generates* fixtures
from office_oxide's own `create` API (IR→OOXML round-trip by construction).
Legacy doc/xls/ppt have no writers — no fixtures until real samples arrive;
the harness and the IR walk are format-agnostic so coverage lands with
zero code changes.

## 13. Error-handling philosophy

- `BobineError` is the single error type; upstream errors cross the seam
  as strings (`OfficeOxide(String)`, `PdfOxide(String)`) — coarse but
  uniform, and never panics on user files (empty-docx test pins this).
- **Degradation beats failure**: per-page fast-path fallback (missing
  models *or* render-health-gate fire on corrupt renders), per-sheet CSV skips (empty sheets), per-sibling warn-and-
  continue (Excel siblings never abort an ingest), provider
  auto-degradation (CUDA requested, CPU dylib loaded → CPU; the
  embroider EP-availability probe catches most of these up front — only
  a registration failure degrades at commit time).
- Ingest siblings and staging are best-effort with `warn!`; conversion
  results are exact or errored, never half-written (md written before
  staging, lint last).

## 14. Python binding layer

`py_bindings.rs` (feature `extension-module`) exposes `bobine._native`;
`python/bobine/__init__.py` re-exports a curated surface with `.pyi` stubs
as the documented contract. Rules:

- **Additive only** — new surface (`convert_excel`, `ExcelDocument`,
  `ConvertedDocument.data_files`, 0.9's `device`/`precision`,
  `describe()`, `ingest_document()`, `close()`, `runtime_info()`) extends;
  existing signatures never break.
- **Thin wrappers, logic in Rust** — every `#[pyfunction]` is a direct call
  into `src/` plus error mapping (`PyRuntimeError`). The Python layer only
  does what needs an interpreter: pass `sys.path` as locator hints, mirror
  the runtime choice into `os.environ`/`add_dll_directory`, and — for the
  host — HTTP framing and pool keying (`serve.py`). Runtime discovery, the
  device/precision mapping and the conversion pipeline are Rust.
- **The vocabulary is exported, not copied** — `bobine.DEVICES` /
  `bobine.PRECISIONS` come from `config.rs`, so a consumer (okfgraph)
  validates against the source instead of keeping a duplicate list.
- **Flat kwargs** — `PyConverterConfig` takes the same flat field names as
  the pre-grouping Rust struct (the `#[serde(flatten)]` grouping is a
  Rust-side organization; the Python surface never moved).
- The default (non-extension) build is Python-free — enforced in CI
  (`cargo check` without the feature) and at publish time.
