# What Bobine should learn from Docling — a concrete implementation plan

## Purpose

This document turns the Docling-vs-Bobine analysis into an implementation plan for
Bobine. It is deliberately concrete: it names the current Bobine functions that
will change, the Docling patterns worth copying, the new Rust modules/types I
would add, the compatibility façades that keep existing callers working, and the
tests/benchmarks that gate each step.

The guiding thesis:

> **Docling is a document platform; Bobine is a conversion engine.**
> Bobine should borrow Docling's *shape* — format registry, staged pipeline,
> structured document IR, explicit conversion results, exporters — without
> borrowing Docling's dependency weight or its "everything is a plugin" surface.

---

## 1. Evidence snapshot (CodeRadar)

Both repositories were indexed with `coderadar init`. Store stats:

| Repo | Modules | Classes | Functions | Imports | Call edges |
|---|---:|---:|---:|---:|---:|
| Docling | 690 | 1,116 | 8,937 | 7,116 | 25,902 |
| Bobine | 98 | 231 | 1,460 | 612 | 2,542 |

Bobine's graph includes the frozen `legacy/` Python implementation. Current
production Rust lives in 28 modules under `src/`.

### Docling chokepoints

```text
docling/document_converter.py::DocumentConverter.convert
  caller_count=472, callee_count=4, complexity=3, line_count=97

docling/document_converter.py::DocumentConverter.convert_all
  caller_count=22

docling/datamodel/document.py::_DocumentConversionInput._guess_format
  caller_count=26, callee_count=6, complexity=25, line_count=104

docling/datamodel/stage_model_specs.py::StagePresetMixin.from_preset
  caller_count=59

docling/backend/latex/backend.py::LatexDocumentBackend.convert
  caller_count=117
docling/backend/html_backend.py::HTMLDocumentBackend.convert
  caller_count=51, callee_count=24, complexity=17
```

`coderadar affected ... --max-depth 3` gives `DocumentConverter.convert` 797
dependents and `_guess_format` 47. That is the signature of a stable hub with a
large, format-specific perimeter.

Graph-descended detail:

- 28 `convert()` methods live under `docling/backend/`, from
  `LatexDocumentBackend.convert` to `XBRLDocumentBackend.convert`.
- 59 classes live under `docling/models/stages/`.
- `StandardPdfPipeline._init_models` has 17 callees including four factory
  lookups (`get_layout_factory`, `get_table_structure_factory`,
  `_make_ocr_model`) plus `PdfFormFieldModel`, `ReadingOrderModel`,
  `HeadingHierarchyModel`, `ScriptPositionModel`, `PageAssembleModel`, and
  `CodeFormulaVlmModel`.
- `_DocumentConversionInput.docs` has 21 callees including
  `resolve_source_to_stream`, `_guess_format`, `read_member`, `_zip_limit`,
  `_classify_source_error`, `InputRejection`, and `InputDocument`.
- `OutputFormat` has 12 members; `ConversionStatus` has 6;
  `FailureCategory` has 9; `ConversionPhase` has 4.

### Bobine chokepoints

```text
src/config.rs::ConverterConfig.default          caller_count=24
src/converter.rs::temp_dir                      caller_count=14
src/input_limits.rs::ensure_input_file_size     caller_count=9
src/converter.rs::HybridConverter.convert       callee_count=4
src/converter.rs::HybridConverter.route_page_inner           callee_count=9
src/converter.rs::HybridConverter.full_structure_page_markdown
                                              callee_count=22, complexity=22,
                                              line_count=248
src/converter.rs::HybridConverter.extract_embedded_math_sources
                                              complexity=25, line_count=138
src/mml.rs::tex                                 complexity=59, line_count=231
src/tables.rs::parse_simple_table               complexity=33, line_count=148
src/rapid_potatr.rs::table_structure_to_cells   complexity=33, line_count=176
```

`src/converter.rs::module` holds 9 classes and 160 functions. The call graph of
`HybridConverter.convert` is simply:

```text
convert → convert_office_staged
        → convert_pdf
        → convert_text
        → ensure_input_file_size
```

`convert_to_markdown_with` repeats part of that dispatch (it checks `.pdf`
itself, then calls `convert`, which checks the extension again). That is the
first concrete seam to remove.

`coderadar get-smells` reports 533 findings. Many are false positives for
public fields/API reached only through PyO3 or external callers, so the rule is:
**verify with `coderadar affected` before deleting anything.** The useful signal
is structural: `full_structure_page_markdown`, `extract_embedded_math_sources`,
and `mml::tex` are doing too much in one body.

---

## 2. Design principles for the port

These follow the Microsoft Pragmatic Rust Guidelines already used in this
workspace:

| Principle | Guideline | Application here |
|---|---|---|
| Keep the public API simple | `M-AVOID-WRAPPERS`, `M-DI-HIERARCHY` | Prefer enums/concrete types over `Arc<dyn Trait>` in public signatures. Traits stay internal. |
| Features are additive | `M-FEATURES-ADDITIVE`, `M-OOBE` | Default build stays ONNX-only and dependency-light; HTML/ZIP/remote/CLI are opt-in features. |
| Errors are canonical structs | `M-ERRORS-CANONICAL-STRUCTS` | Add `ConversionIssue`/`ConversionResult<T>` instead of growing one giant error enum. |
| I/O is mockable | `M-MOCKABLE-SYSCALLS` | Sources accept bytes/streams; `PdfSource` and fake fixtures already provide the pattern. |
| FFI only translates | `M-FFI-TRANSLATES`, `M-DONT-LEAK-TYPES` | PyO3 converts config dicts/result structs; no `dyn Trait` crosses the boundary. |
| Hot path first | `M-HOTPATH`, `M-MEM-REUSE`, `M-INITIAL-CAPACITY` | Preserve fast-path allocations; build IR with capacity and reuse buffers. |
| Integration tests under `tests/` | `M-INTEGRATION-TESTS` | Golden/IR snapshots consume only public API. |
| Module docs | `M-MODULE-DOCS` | Every new `src/*.rs` gets `//!` docs with a first-sentence summary. |
| Panics are stops | `M-PANIC-IS-STOP` | Malformed documents are `Result`, not `assert`/`unwrap`, except for proven internal invariants. |

Non-negotiable compatibility rules:

1. Existing `convert`, `convert_pdf`, `convert_pdf_source`, `ingest_document`,
   `convert_to_markdown`, and Python bindings keep working.
2. New behavior is additive: new functions/fields with defaults.
3. Markdown output stays byte-identical on the golden corpus until a deliberate
   format-version bump.

---

## 3. Target architecture

```text
InputSource (path | bytes | URL)            src/source.rs
        │
        ▼
FormatDetector ── FormatOption registry ── BackendKind      src/formats.rs
        │
        ├── PdfBackend ──> PdfSource (existing trait)       src/pdf_source.rs
        ├── OfficeBackend (office_oxide)                    src/converter.rs
        ├── JatsBackend (existing)                          src/jats.rs
        ├── HtmlBackend / TextBackend                       new / existing
        │
        ▼
PipelineKind { Fast, FullStructure, Surgical, Simple }
        │
        ▼
Page stages (explicit, named)                               src/stages.rs
  prepare → gate → layout → math → table → region → assemble
        │
        ▼
ConvertedIr { pages, nodes, assets, conversion_meta }       src/ir.rs
        │
        ├── MarkdownExporter  (current output, default)     src/export/markdown.rs
        ├── JsonExporter      (IR snapshot)                 src/export/json.rs
        ├── HtmlExporter      (later)
        └── ChunkExporter     (RAG JSONL, later)            src/export/chunks.rs
        │
        ▼
ConversionResult<T> { status, issues, timings, value }      src/result.rs
        │
        ▼
pipeline::ingest_document → ConvertedDocument (extended)    src/pipeline.rs
```

The key move: **Markdown becomes an exporter, not the canonical document**.

---

## 4. Workstream 1 — Source abstraction and format registry

### Why

Docling's `_guess_format` has 26 callers and 21 siblings in `docs()`. Bobine has
three different ad-hoc extension checks:

- `src/pipeline.rs::ext_of` + `SUPPORTED_EXTENSIONS`
- `src/converter.rs::HybridConverter.convert`
- `src/converter.rs::HybridConverter.convert_to_markdown_with`

Unifying them removes duplication and unlocks streams, URLs, and archives.

### New module: `src/source.rs`

```rust
//! Input sources and bounded source resolution.
//!
//! A source is what the pipeline reads before a backend is chosen: a path,
//! an owned byte buffer, or (behind the `remote` feature) an HTTP URL.
//! Detection is separate from resolution so both paths and streams share it.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputFormat {
    Pdf,
    Docx,
    Xlsx,
    Pptx,
    LegacyOffice,
    Jats,
    Html,
    Markdown,
    Text,
    Image,
    ZipArchive,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    Path(PathBuf),
    Bytes { name: String, bytes: Vec<u8> },
    #[cfg(feature = "remote")]
    Url { url: String, headers: Vec<(String, String)> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetectionEvidence {
    Extension(String),
    Magic(&'static str),
    ZipMember(&'static str),
    XmlDoctype(&'static str),
}

#[derive(Debug, Clone)]
pub struct FormatHint {
    pub format: Option<InputFormat>,
    pub evidence: Vec<DetectionEvidence>,
}

#[derive(Debug, Clone, Copy)]
pub struct SourceLimits {
    pub max_file_size: u64,
    pub max_zip_members: usize,
    pub max_zip_member_size: u64,
    pub max_zip_expanded_size: u64,
}
```

Detection must be pure and cheap:

```rust
/// Detect a format from a filename and the first `head` bytes of a source.
/// No I/O: callers already hold the head bytes.
pub fn detect_format(name: &str, head: &[u8]) -> FormatHint {
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());

    if head.starts_with(b"%PDF-") {
        return FormatHint {
            format: Some(InputFormat::Pdf),
            evidence: vec![DetectionEvidence::Magic("pdf")],
        };
    }
    if head.starts_with(&[0x50, 0x4b, 0x03, 0x04]) {
        // ZIP family. Add `zip = "2"` behind `format-zip`; for now use the
        // suffix to disambiguate OOXML/ODF, exactly as Docling does.
        let f = match ext.as_deref() {
            Some("docx") => InputFormat::Docx,
            Some("xlsx") => InputFormat::Xlsx,
            Some("pptx") => InputFormat::Pptx,
            _ => InputFormat::ZipArchive,
        };
        return FormatHint {
            format: Some(f),
            evidence: vec![DetectionEvidence::Magic("zip")],
        };
    }
    if head.starts_with(b"<?xml") || head.starts_with(b"<") {
        let text = String::from_utf8_lossy(head);
        let f = if text.contains("JATS") {
            InputFormat::Jats
        } else {
            InputFormat::Unknown
        };
        return FormatHint {
            format: Some(f),
            evidence: vec![DetectionEvidence::XmlDoctype("jats")],
        };
    }
    let f = match ext.as_deref() {
        Some("pdf") => InputFormat::Pdf,
        Some("docx") => InputFormat::Docx,
        Some("xlsx") => InputFormat::Xlsx,
        Some("pptx") => InputFormat::Pptx,
        Some("xml") | Some("jats") => InputFormat::Jats,
        Some("html") | Some("htm") | Some("xhtml") => InputFormat::Html,
        Some("md") | Some("markdown") | Some("txt") | Some("text") => InputFormat::Markdown,
        _ => InputFormat::Unknown,
    };
    FormatHint {
        format: if f == InputFormat::Unknown { None } else { Some(f) },
        evidence: ext.map(|e| vec![DetectionEvidence::Extension(e)]).unwrap_or_default(),
    }
}
```

Resolution stays bounded and mockable:

```rust
/// Read a source into memory, enforcing limits before any backend sees it.
pub fn resolve(source: &Source, limits: SourceLimits) -> crate::error::Result<(String, Vec<u8>)> {
    match source {
        Source::Path(path) => {
            crate::input_limits::ensure_input_file_size(path)?;
            Ok((
                path.file_name().unwrap_or_default().to_string_lossy().into_owned(),
                std::fs::read(path)?,
            ))
        }
        Source::Bytes { name, bytes } => {
            if bytes.len() as u64 > limits.max_file_size {
                return Err(crate::error::BobineError::InputFileTooLarge {
                    input: name.clone(),
                    size_bytes: bytes.len() as u64,
                    limit_bytes: limits.max_file_size,
                });
            }
            Ok((name.clone(), bytes.clone()))
        }
        #[cfg(feature = "remote")]
        Source::Url { url, headers } => crate::source::remote::fetch(url, headers, limits),
    }
}
```

`Source::Bytes` matters even before URL support: it lets integration tests feed
fixtures without touching disk (`M-MOCKABLE-SYSCALLS`) and matches Docling's
`DocumentStream`.

### New module: `src/formats.rs`

```rust
//! Format-to-backend routing.
//!
//! Mirrors Docling's `FormatOption`: one format selects a backend, a pipeline
//! kind, and a format-specific options blob. Unlike Docling, the registry is a
//! static match, not a plugin system.

use crate::source::InputFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    PdfOxide,
    OfficeOxide,
    Jats,
    Html,
    Text,
    ZipArchive,
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineKind {
    /// No models. pdf_oxide text + optional image staging.
    Fast,
    /// Formula crops only (current `Surgical` routing).
    Surgical,
    /// Layout + OCR + tables + math (current `Auto`/`Always` routing).
    FullStructure,
    /// Backend emits IR directly (Office, JATS, HTML, text).
    Simple,
}

#[derive(Debug, Clone)]
pub struct FormatOption {
    pub format: InputFormat,
    pub backend: BackendKind,
    pub pipeline: PipelineKind,
}

pub fn default_option(format: InputFormat) -> Option<FormatOption> {
    let option = match format {
        InputFormat::Pdf => FormatOption {
            format,
            backend: BackendKind::PdfOxide,
            pipeline: PipelineKind::FullStructure, // narrowed later by RoutingMode
        },
        InputFormat::Docx | InputFormat::Xlsx | InputFormat::Pptx | InputFormat::LegacyOffice => {
            FormatOption { format, backend: BackendKind::OfficeOxide, pipeline: PipelineKind::Simple }
        }
        InputFormat::Jats => FormatOption {
            format,
            backend: BackendKind::Jats,
            pipeline: PipelineKind::Simple,
        },
        InputFormat::Html => FormatOption {
            format,
            backend: BackendKind::Html,
            pipeline: PipelineKind::Simple,
        },
        InputFormat::Markdown | InputFormat::Text => FormatOption {
            format,
            backend: BackendKind::Text,
            pipeline: PipelineKind::Simple,
        },
        InputFormat::ZipArchive | InputFormat::Image | InputFormat::Unknown => return None,
    };
    Some(option)
}
```

### Refactor the existing entry points

Current duplicated dispatch:

```rust
// src/converter.rs (today)
pub fn convert(&mut self, input: &Path, work_dir: &Path) -> Result<String> {
    let ext = /* ... */;
    match ext.as_str() { "pdf" => ..., "docx" | ... => ..., "xml" | "jats" => ..., _ => ... }
}
```

Target shape:

```rust
/// One dispatcher for every entry point. `convert()` and
/// `convert_to_markdown_with()` both delegate here.
pub fn convert_source(
    &mut self,
    source: &Source,
    work_dir: &Path,
    hooks: &ProgressHooks<'_>,
) -> crate::error::Result<ConversionResult<ConvertedIr>> {
    let (name, bytes) = crate::source::resolve(source, self.config.limits())?;
    let hint = crate::source::detect_format(&name, &bytes[..bytes.len().min(4096)]);
    let option = crate::formats::default_option(hint.format.unwrap_or(InputFormat::Unknown))
        .ok_or_else(|| crate::error::BobineError::UnsupportedFormat(name.clone()))?;

    match option.backend {
        BackendKind::PdfOxide => {
            let mut pdf = crate::pdf_source::PdfDocumentSource::from_bytes(&bytes)?;
            self.convert_pdf_ir(&mut pdf, work_dir, hooks)
        }
        BackendKind::OfficeOxide => {
            // Stage bytes to a temp path only if the backend needs a path.
            let tmp = crate::source::with_temp_file(&name, &bytes)?;
            self.convert_office_ir(tmp.path(), work_dir)
        }
        BackendKind::Jats => crate::jats::convert_jats_ir(&bytes),
        BackendKind::Html => crate::html::convert_html_ir(&bytes),
        BackendKind::Text => crate::ir::from_plain_text(&name, &bytes),
        BackendKind::ZipArchive | BackendKind::Unsupported => {
            Err(crate::error::BobineError::UnsupportedFormat(name))
        }
    }
}
```

Compatibility façade:

```rust
pub fn convert(&mut self, input: &Path, work_dir: &Path) -> Result<String> {
    let r = self.convert_source(&Source::Path(input.to_path_buf()), work_dir, &ProgressHooks::default())?;
    r.into_markdown_string(&self.config) // fails on hard Failure, warns on PartialSuccess
}
```

### Exit criteria for workstream 1

- `coderadar callees src/converter.rs::HybridConverter.convert` still shows the
  same public behavior, but no extension check remains outside
  `source.rs`/`formats.rs`.
- All existing `tests/` pass without fixture edits.
- New tests in `tests/test_source.rs` cover `%PDF`, ZIP suffix, XML doctype,
  UTF-8 text, binary-under-`.txt`, and a 256 MiB+ input.
- Optional `remote` feature adds URL fetching with headers and the same limits;
  default build gains zero dependencies.

---

## 5. Workstream 2 — A minimal structured IR

### Why

Docling's core value is `DoclingDocument`: hierarchy, body/furniture, groups,
provenance, bboxes, and many exporters. Bobine's `ConvertedDocument` is a
staging bundle, and `documents.rs::Document` is a graph frontmatter wrapper —
neither is a document model.

Do **not** clone all of Docling's schema. Start with the smallest IR that fixes
real Bobine pain: figure placement, table ordering, math splicing, heading
levels, and chunk metadata.

### New module: `src/ir.rs`

```rust
//! Minimal structured document representation.
//!
//! Markdown is one projection of this model. The IR keeps enough geometry and
//! hierarchy to place figures, key chunks, and explain provenance without
//! tying those decisions to string offsets.

use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};

pub type NodeId = String; // stable, Docling-like: "#/texts/3", "#/tables/0"

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentLayer { Body, Furniture, Group }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextKind { Paragraph, Title, SectionHeader, ListItem, Caption, Footnote, Code, Formula }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind { TextLayer, Ocr, TaggedPdf, AssociatedFile, Heuristic, Office, Html, Jats }

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub x0: f32, pub y0: f32, pub x1: f32, pub y1: f32,
    /// PDF points, top-left origin — the convention used by `PdfSource`.
    pub page: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    pub source: SourceKind,
    pub bbox: Option<BBox>,
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextItem {
    pub kind: TextKind,
    pub text: String,
    pub level: Option<u8>,
    pub formatting: Vec<TextRun>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextRun {
    pub range: std::ops::Range<usize>, // byte offsets into TextItem.text
    pub bold: bool,
    pub italic: bool,
    pub mono: bool,
    pub script: Option<Script>,
    pub link: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Script { Sup, Sub }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FormulaItem {
    pub latex: String,
    pub display: bool,
    pub origin: SourceKind,
    pub validated: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableItem {
    /// GFM pipe table for now; a structured grid can replace it later.
    pub markdown: String,
    pub caption: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PictureItem {
    /// `okf-asset://<id>` or a local relative path before staging.
    pub asset: String,
    pub alt: Option<String>,
    pub caption: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Item {
    Text(TextItem),
    Formula(FormulaItem),
    Table(TableItem),
    Picture(PictureItem),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub id: NodeId,
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
    pub layer: ContentLayer,
    pub item: Item,
    pub prov: Option<Provenance>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Page {
    pub number: usize,
    pub width: f32,
    pub height: f32,
    pub nodes: Vec<NodeId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvertedIr {
    pub name: String,
    pub pages: BTreeMap<usize, Page>,
    pub nodes: BTreeMap<NodeId, Node>,
    pub assets: Vec<String>,
    pub meta: crate::result::ConversionMeta,
}
```

Design notes:

- `NodeId` as a string mirrors Docling's JSON-pointer-like references and makes
  JSON snapshots human-readable. A `u64` index would be faster; if benchmarking
  shows a hot-path cost, switch to `u32` IDs with a side table.
- `BBox` is intentionally *not* `pdf_oxide::geometry::Rect`: external types must
  not leak into serialized API types (`M-DONT-LEAK-TYPES`).
- `TextRun.range` covers bold/italic/mono/script/links without a second tree.
- `FormulaItem.origin` generalizes Bobine's `MathOrigin`; it already tracks
  `TaggedMathMl`, `AssociatedFile`, `OcrTexTeller`, etc.

### Builder, for a gradual migration

`full_structure_page_markdown` currently accumulates `Vec<String> blocks`. Change
it to accumulate nodes first:

```rust
/// Collects nodes in reading order and assigns stable IDs.
#[derive(Debug, Default)]
pub struct PageBuilder {
    nodes: Vec<Node>,
    counters: BTreeMap<&'static str, usize>,
}

impl PageBuilder {
    pub fn push_text(
        &mut self,
        text: String,
        kind: TextKind,
        prov: Option<Provenance>,
    ) -> NodeId {
        let id = self.next_id("texts");
        self.nodes.push(Node {
            id: id.clone(),
            parent: None,
            children: Vec::new(),
            layer: ContentLayer::Body,
            item: Item::Text(TextItem {
                kind, text, level: None, formatting: Vec::new(),
            }),
            prov,
        });
        id
    }

    pub fn push_formula(&mut self, latex: String, display: bool, origin: SourceKind) -> NodeId {
        let id = self.next_id("formulas");
        self.nodes.push(Node {
            id: id.clone(),
            parent: None,
            children: Vec::new(),
            layer: ContentLayer::Body,
            item: Item::Formula(FormulaItem {
                latex, display, origin, validated: None,
            }),
            prov: None,
        });
        id
    }

    fn next_id(&mut self, family: &'static str) -> NodeId {
        let n = self.counters.entry(family).or_insert(0);
        *n += 1;
        format!("#/{family}/{}", *n - 1)
    }

    pub fn finish(self, page_no: usize, width: f32, height: f32) -> Page {
        let nodes = self.nodes.into_iter().map(|n| n.id.clone()).collect();
        // Caller inserts `self.nodes` into `ConvertedIr.nodes`.
        Page { number: page_no, width, height, nodes }
    }

    pub fn into_nodes(self) -> Vec<Node> { self.nodes }
}
```

Then migrate the dispatch arms one at a time:

```rust
// Before
if potatr.suppressed[ri] {
    for &ti in &potatr.anchors[ri] {
        blocks.push(potatr_table_markdown(&self.config, &potatr.tables[ti]));
    }
    continue;
}

// After
if potatr.suppressed[ri] {
    for &ti in &potatr.anchors[ri] {
        let md = potatr_table_markdown(&self.config, &potatr.tables[ti]);
        let id = builder.push_table(md, None, Some(Provenance {
            source: SourceKind::Ocr,
            bbox: Some(bbox_from_region(&ctx, ri)),
            confidence: None,
        }));
        page_order.push(id);
    }
    continue;
}
```

Do this for:

1. `caption_block` → `TextKind::Caption`
2. `table_block` / `potatr_table_markdown` → `Item::Table`
3. `math_blocks` → `Item::Formula`
4. `figure_block` → `Item::Picture`
5. `text_block` → `TextItem` with `SourceKind::TextLayer` or `SourceKind::Ocr`
6. `repair_seams` → append homeless lines as `TextItem`s, never as raw strings

The final `blocks.join("\n\n")` becomes `render_markdown(&ir, &ctx)`.

### Golden migration gate

Add `tests/test_ir_parity.rs`:

```rust
#[test]
fn markdown_renderer_is_parity_with_legacy_blocks() {
    for fixture in crate::golden::fixtures() {
        let old = fixture.legacy_markdown();          // stored snapshot
        let (ir, _) = fixture.convert_to_ir();
        let new = bobine::export::markdown::render(&ir, &fixture.config());
        assert_eq!(old, new, "fixture {}", fixture.name());
    }
}
```

This is the single most important gate: the IR migration must not silently
change output.

### Exit criteria for workstream 2

- `ConvertedIr` serializes to stable JSON via `serde_json` (already a dependency).
- Every current fixture produces an IR with at least page number, item kind,
  text/table/formula/picture payload, and provenance where known.
- Markdown output is byte-identical on all golden fixtures.
- No `unwrap` on document-derived data in new IR code (`M-PANIC-IS-STOP`).

---

## 6. Workstream 3 — Named page stages

### Why

CodeRadar shows `full_structure_page_markdown` with 22 callees, complexity 22,
and 248 lines. The function is really six stages glued together: render/gate,
layout, glyph ownership, table prepass, region dispatch, seam repair.

Docling's `StandardPdfPipeline._create_run_ctx` names its stages explicitly and
wires them through queues. Bobine does **not** need the queues yet; it needs the
names and boundaries.

### New module: `src/stages.rs`

```rust
//! Named per-page stages.
//!
//! Stages are intentionally synchronous for now. Naming them first makes a
//! later threaded/batched implementation a wiring change, not a rewrite.

use crate::ir::{NodeId, PageBuilder};
use crate::pdf_source::PdfSource;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageOutcome { Continue, FallbackFast, SkipPage }

pub trait PageStage {
    /// Stable name used in timings and diagnostics.
    fn name(&self) -> &'static str;
    /// Apply this stage to one page's working set.
    fn process(&mut self, work: &mut PageWork<'_>) -> crate::error::Result<StageOutcome>;
}

#[derive(Debug)]
pub struct PageWork<'a> {
    pub page_index: usize,
    pub pdf: &'a mut dyn PdfSource,
    pub image: Option<image::DynamicImage>,
    pub chars: Vec<crate::pdf_source::SourceChar>,
    pub regions: Vec<crate::rapid_layout::LayoutRegion>,
    pub glyph_owner: Vec<Option<usize>>,
    pub builder: PageBuilder,
    pub order: Vec<NodeId>,
}
```

Stage sequence for `RoutingMode::Auto`/`Always`:

```rust
let stages: Vec<&mut dyn PageStage> = vec![
    &mut prepare,      // render_page_image, flip_chars_topdown, page_media_box
    &mut gate,         // render_gate_check
    &mut layout,       // engine.layout_regions, dedup_figure_regions, claim_ranks
    &mut structured,   // structured_math_for_page, suppress_structured_ocr_boxes
    &mut table,        // potatr_prepass
    &mut region,       // caption_block / text_block / math_blocks / figure_block
    &mut assemble,     // repair_seams, promote_headings, wrap_code_blocks
];

for stage in stages {
    let started = std::time::Instant::now();
    match stage.process(&mut work)? {
        StageOutcome::Continue => {}
        StageOutcome::FallbackFast => {
            return self.fast_markdown_placed(pdf, index, work_dir, assets)
                .map(|md| (md, work.timings));
        }
        StageOutcome::SkipPage => return Ok((String::new(), work.timings)),
    }
    work.timings.insert(stage.name(), started.elapsed());
}
```

Current-to-target mapping:

| Current code | New stage | Notes |
|---|---|---|
| `render_page_image`, `page_media_box`, `flip_chars_topdown`, `estimate_line_height` | `PreparePage` | Pure geometry; unit-test heavily. |
| `render_gate_check` | `RenderGate` | `GateAction::Fire` maps to `StageOutcome::FallbackFast`. |
| `engine.layout_regions`, `dedup_figure_regions`, `claim_ranks`, `assign_glyph_owners`, `assign_region_lines` | `LayoutAndOwnership` | Preserves glyph-exactly-once invariant. |
| `structured_math_for_page`, `suppress_structured_ocr_boxes` | `StructuredMath` | Reuses `MathSourceReport` counters. |
| `potatr_prepass` | `TablePrepass` | Keeps SLANet fallback intact. |
| `caption_block`, `table_block`, `math_blocks`, `figure_block`, `text_block` | `RegionDispatch` | Emits IR nodes, not strings. |
| `repair_seams`, `promote_headings`, `wrap_code_blocks`, `promote_document_title` | `Assemble` | May become document-level, not page-level, later. |
| new | `RenderMarkdown` | Separates structure from presentation. |

`RoutingMode::Surgical`, `Auto`, `Never`, and `needs_onnx`/`is_scanned` stay as
the **routing decision** before the stage list is built:

```rust
let stages = match (self.config.routing.routing_mode, is_scanned(pdf, index, threshold)) {
    (RoutingMode::Never, _) | (_, false) if !needs_onnx(pdf, index, &self.config) => fast_stages(),
    (RoutingMode::Surgical, false) => surgical_stages(),
    _ => full_stages(),
};
```

### Exit criteria for workstream 3

- `full_structure_page_markdown` shrinks below ~60 lines and complexity < 10
  (measure again with `coderadar query functions ... where name == ...`).
- Each stage has unit tests with hand-built `FakePdf` pages from
  `src/pdf_source.rs` tests.
- Golden markdown parity still passes.
- Timing map shows per-stage durations in `ConversionMeta`.

---

## 7. Workstream 4 — Conversion results, issues, and observability

### Why

Docling has `ConversionStatus`, `ErrorItem`, `FailureCategory`, `ConversionPhase`,
timings, confidence, and `PARTIAL_SUCCESS`. Bobine currently returns
`Result<String, BobineError>` and separately exposes `gate_stats()` and
`math_source_report()`. A model failure degrades quietly; a caller cannot tell
"clean success" from "fast path fallback after three model errors".

### New module: `src/result.rs`

```rust
//! Conversion status and diagnostics.
//!
//! `ConversionResult<T>` is additive: existing `Result<String>` APIs can still
//! project it while new APIs expose status, issues, and timings.

use std::collections::BTreeMap;
use std::time::Duration;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConversionStatus { Success, PartialSuccess, Failure, Skipped }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCategory {
    Policy,
    SourceUnavailable,
    Timeout,
    BackendFailure,
    InferenceFailure,
    Input,
    Internal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Component {
    Source,
    Backend,
    Layout,
    Ocr,
    Table,
    Math,
    Pipeline,
    Exporter,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversionIssue {
    pub category: ErrorCategory,
    pub component: Component,
    pub message: String,
    pub page: Option<usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConversionMeta {
    pub status: ConversionStatus,
    pub issues: Vec<ConversionIssue>,
    pub timings: BTreeMap<String, Duration>,
    pub pages_attempted: usize,
    pub pages_completed: usize,
    pub routed_fast: usize,
    pub routed_onnx: usize,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ConversionResult<T> {
    pub value: Option<T>,
    pub meta: ConversionMeta,
}

impl<T> ConversionResult<T> {
    pub fn ok(value: T) -> Self {
        let mut meta = ConversionMeta::default();
        meta.status = ConversionStatus::Success;
        Self { value: Some(value), meta }
    }

    pub fn issue(&mut self, issue: ConversionIssue) {
        self.meta.issues.push(issue);
        if self.meta.status == ConversionStatus::Success {
            self.meta.status = ConversionStatus::PartialSuccess;
        }
    }
}
```

Projection helper for compatibility:

```rust
impl ConversionResult<crate::ir::ConvertedIr> {
    /// Legacy façade: hard failures become `Err`; partial successes keep the
    /// markdown but record diagnostics in the IR meta.
    pub fn into_markdown_string(
        self,
        config: &crate::config::ConverterConfig,
    ) -> crate::error::Result<String> {
        match (self.value, self.meta.status) {
            (Some(ir), _) => Ok(crate::export::markdown::render(&ir, config)),
            (None, ConversionStatus::Failure) => Err(crate::error::BobineError::Other(
                self.meta.issues
                    .first()
                    .map(|i| i.message.clone())
                    .unwrap_or_else(|| "conversion failed".into()),
            )),
            (None, _) => Ok(String::new()),
        }
    }
}
```

### Progress hooks without breaking callers

`ProgressHooks` currently has two public boxed closures. Adding a field breaks
struct literals, so use a second optional hook set:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase { Source, Build, Assemble, Enrich, Export }

#[derive(Debug, Clone, Copy)]
pub enum PhaseEvent { Started, Completed, Failed }

#[derive(Default)]
pub struct PhaseHooks {
    pub on_phase: Option<Box<dyn Fn(Phase, PhaseEvent) + Send + Sync>>,
}
```

Add to `HybridConverter`:

```rust
pub fn convert_pdf_with_phases(
    &mut self,
    path: &Path,
    work_dir: &Path,
    hooks: &ProgressHooks<'_>,
    phases: &PhaseHooks,
) -> crate::error::Result<ConversionResult<crate::ir::ConvertedIr>>;
```

This mirrors Docling's `ConversionPhase` while preserving the existing API.

### Timeout and partial success

Add to `ConverterConfig` (flattened group, default `None` so configs keep
parsing):

```rust
pub struct LimitsOpts {
    /// Whole-document budget. `None` = no timeout.
    pub document_timeout_secs: Option<f64>,
    pub source_limits: crate::source::SourceLimits,
}
```

In `convert_pdf_source`:

```rust
let started = std::time::Instant::now();
for i in 0..n_pages {
    if let Some(budget) = self.config.limits.document_timeout_secs {
        if started.elapsed().as_secs_f64() > budget {
            result.issue(ConversionIssue {
                category: ErrorCategory::Timeout,
                component: Component::Pipeline,
                message: format!("document timeout after {:.1}s at page {}", started.elapsed().as_secs_f64(), i + 1),
                page: Some(i),
            });
            break; // PARTIAL_SUCCESS with pages already assembled
        }
    }
    // ... existing page loop
}
```

This matches Docling's behavior in `PaginatedPipeline._build_document`: record a
`TIMEOUT` `ErrorItem`, set `PARTIAL_SUCCESS`, and continue assembly with the
pages that finished.

### Exit criteria for workstream 4

- `ConversionResult` JSON round-trips via serde.
- Existing Python `convert_to_markdown` behavior unchanged; new
  `bobine.convert_document` returns status/issues/timings.
- Model degradation (missing layout model, failed OCR) now appears as an
  `InferenceFailure` issue instead of only a `tracing::warn!`.
- `coderadar node src/result.rs::module` shows module docs and no glob re-exports.

---

## 8. Workstream 5 — Exporters and a small CLI

### Why

Docling's CLI expands one IR into 12 output formats via
`_export_flags_from_formats` and `export_documents`. Bobine currently writes
one Markdown string plus Excel siblings. Once the IR exists, exporters are cheap
and unlock RAG/graph consumers without re-parsing.

### New module tree

```text
src/export/
├── mod.rs        //! Exporter registry and `ExportOpts`.
├── markdown.rs   //! The current renderer, moved out of converter.rs.
├── json.rs       //! Serialize ConvertedIr via serde_json.
├── text.rs       //! Plain text (strip markup, keep reading order).
├── html.rs       //! Later: headings/tables/images from IR.
└── chunks.rs     //! Later: JSONL chunks with heading/caption metadata.
```

```rust
//! Exporter registry.
use crate::ir::ConvertedIr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat { Markdown, Json, Text, Html, Chunks }

pub trait Exporter {
    fn format(&self) -> OutputFormat;
    fn write(&self, ir: &ConvertedIr, out_dir: &Path) -> crate::error::Result<Vec<PathBuf>>;
}
```

Markdown renderer (conceptual):

```rust
//! Markdown projection of the IR.
pub fn render(ir: &ConvertedIr, config: &ConverterConfig) -> String {
    let mut out = String::with_capacity(estimate_markdown_len(ir)); // M-INITIAL-CAPACITY
    for page in ir.pages.values() {
        if page.number > 1 && config.render.page_separator {
            out.push_str("\n\n---\n\n");
        }
        for id in &page.nodes {
            let Some(node) = ir.nodes.get(id) else { continue };
            match &node.item {
                Item::Text(t) => render_text(&mut out, t, node.prov.as_ref()),
                Item::Formula(f) => {
                    if f.display { out.push_str(&format!("\n\n$${}$$\n\n", f.latex)); }
                    else { out.push_str(&format!("${}$", f.latex)); }
                }
                Item::Table(t) => { out.push_str(&t.markdown); out.push_str("\n\n"); }
                Item::Picture(p) => {
                    out.push_str(&format!("![{}]({})\n\n", p.alt.as_deref().unwrap_or(""), p.asset));
                }
            }
        }
    }
    out
}
```

Chunk exporter example — this is where Docling's hierarchy pays off:

```rust
//! Structure-aware chunking.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Chunk {
    pub text: String,
    pub heading_path: Vec<String>,
    pub captions: Vec<String>,
    pub page: Option<usize>,
    pub source: Option<crate::ir::SourceKind>,
}

pub fn chunk(ir: &ConvertedIr, max_chars: usize) -> Vec<Chunk> {
    let mut out = Vec::with_capacity(ir.nodes.len());
    let mut headings: Vec<String> = Vec::new();
    for page in ir.pages.values() {
        for id in &page.nodes {
            let Some(node) = ir.nodes.get(id) else { continue };
            match &node.item {
                Item::Text(t) if t.kind == TextKind::SectionHeader => {
                    let level = t.level.unwrap_or(1) as usize;
                    headings.truncate(level.saturating_sub(1));
                    headings.push(t.text.clone());
                }
                Item::Text(t) => out.push(Chunk {
                    text: t.text.clone(),
                    heading_path: headings.clone(),
                    captions: vec![],
                    page: node.prov.and_then(|p| p.bbox).map(|b| b.page),
                    source: node.prov.map(|p| p.source),
                }),
                Item::Table(t) => out.push(Chunk {
                    text: t.markdown.clone(),
                    heading_path: headings.clone(),
                    captions: t.caption.clone().into_iter().collect(),
                    page: node.prov.and_then(|p| p.bbox).map(|b| b.page),
                    source: node.prov.map(|p| p.source),
                }),
                _ => {}
            }
        }
    }
    out
}
```

A token-aware `HybridChunker` equivalent can come later behind a `chunk-tokenizers`
feature; start with characters/words and metadata. Docling's chunking docs make
the same distinction: native structure-aware chunking versus markdown-then-chunk.

### Optional CLI

Add `src/bin/bobine.rs` behind a `cli` feature:

```text
bobine convert paper.pdf --to md,json,chunks --work-dir out/
bobine model-status
bobine bench --fixture tests/fixtures/...
```

Keep it thin: parse args, call `convert_source`, call exporters. Business logic
stays in the library (`M-FFI-TRANSLATES` applies to CLI too).

### Exit criteria for workstream 5

- `--to json` output can be re-read as `ConvertedIr`.
- `--to chunks` produces JSONL with heading path and page for each chunk.
- Python shim gains `bobine.convert_document(...)` returning a dict with
  `status`, `issues`, `timings`, and `outputs`, generated from the same result.

---

## 9. Workstream 6 — Selective enrichments

Do these only after the IR exists. Each becomes a stage or a document-level
enricher; none should become another 250-line function in `converter.rs`.

### 9.1 Reading order (high value, low cost)

Current behavior: `sorted.sort_by(y0, x0)`, `claim_ranks`,
`assign_glyph_owners`, `assign_region_lines`, `repair_seams`. Extract it:

```rust
//! Rule-based reading order.
pub fn rule_based_reading_order(regions: &[LayoutRegion]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..regions.len()).collect();
    order.sort_by(|&a, &b| {
        regions[a].y0.partial_cmp(&regions[b].y0).unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| regions[a].x0.partial_cmp(&regions[b].x0).unwrap_or(std::cmp::Ordering::Equal))
    });
    order
}
```

Later add a model-backed `ReadingOrderStage` implementing the same trait, with
`ReadingOrderOptions`-like config and a fallback to rules.

### 9.2 Heading hierarchy (medium cost)

Docling infers levels from bookmarks, numbering, and font style. Bobine has
pattern promotion (`promote_headings`, `promote_document_title`) but no outline.
Add an optional `PdfSource` method:

```rust
// src/pdf_source.rs — default keeps every existing implementor working.
fn outline(&mut self) -> Result<Vec<OutlineItem>> { Ok(Vec::new()) }

#[derive(Debug, Clone)]
pub struct OutlineItem { pub title: String, pub level: u8, pub page: Option<usize> }
```

Then `HeadingStage` sets `TextKind::SectionHeader` and `level` by matching
outline titles to text nodes by text similarity and page. No new model needed.

### 9.3 Script position (small, high fidelity)

`sanitize.rs::separate_consecutive_scripts` already repairs OCR LaTeX. Generalize
the idea to `TextRun.script`: detect raised/lowered glyph baselines in
`pdf_source::SourceChar.bbox`, attach `Script::Sup`/`Sub` to the run, and let the
Markdown/HTML exporters choose representation.

### 9.4 Form fields (medium)

Add `PdfSource::widgets()` with a default empty vec, map native AcroForm widgets
to `Item::Text` with a new `TextKind::FormField` or a future `Item::FormField`.
This is the Docling `PdfFormFieldModel` idea without its table-cell keying at
first.

### 9.5 Picture classification / description / charts (defer)

Only implement when a concrete consumer needs them. Feature-gate:

```toml
[features]
enrich-pictures = []
enrich-charts = []
remote-inference = []
```

If added, use IR `PictureItem` as the unit of work, not Markdown strings.

### 9.6 Picture/table placement

The existing `interleave_images` and `figure_block` logic already uses bboxes;
with IR, placement is a property of `Node.children`/order rather than a string
splice. `assets.rs::stage_images_as_okf_assets` keeps doing what it does best.

---

## 10. Workstream 7 — Plugin seams and presets, without plugin sprawl

Docling's `StagePresetMixin.from_preset` has 59 callers; presets are a heavily
used UX feature. Bobine's `ConverterConfig` is a large flattened struct with 24
calls to `default`. Add named presets:

```rust
//! Converter presets.
impl ConverterConfig {
    pub fn preset(name: &str) -> crate::error::Result<Self> {
        let mut cfg = Self::default();
        match name {
            "fast" => {
                cfg.routing.use_onnx = false;
                cfg.routing.routing_mode = RoutingMode::Never;
                cfg.render.extract_images = false;
            }
            "balanced" => {
                cfg.routing.routing_mode = RoutingMode::Auto;
                cfg.text.promote_headings = true;
            }
            "math" => {
                cfg.routing.routing_mode = RoutingMode::Surgical;
                cfg.math.prefer_structured_math = true;
                cfg.math.validate_math = true;
            }
            "scanned" => {
                cfg.routing.routing_mode = RoutingMode::Always;
                cfg.text.scanned_text_threshold = 0;
            }
            other => return Err(crate::error::BobineError::Other(format!("unknown preset {other}"))),
        }
        Ok(cfg)
    }
}
```

For extensibility, follow `M-DI-HIERARCHY`: concrete default types first, narrow
internal traits, `dyn Trait` only behind a custom wrapper if truly needed.

```rust
//! Internal model seams. Not exposed through PyO3.
pub trait LayoutBackend: Send {
    fn detect(&mut self, image: &image::DynamicImage) -> crate::error::Result<Vec<LayoutRegion>>;
}

pub trait OcrBackend: Send {
    fn lines(&mut self, image: &image::DynamicImage) -> crate::error::Result<Vec<OcrLine>>;
}
```

`OnnxEngine` implements these. Alternative implementations can be registered by
a future `plugins` feature with an explicit opt-in, mirroring Docling's
`allow_external_plugins=False` default. Do not add dynamic library loading or
`unsafe` for this.

---

## 11. Workstream 8 — Security and resource limits

Docling's `DocumentLimits` and `docs()` path apply limits to: file size, page
count, page range, ZIP member size, expanded ZIP size, and member count. Bobine
already has `input_limits.rs` (9 callers) and embedded-file caps, but its README
correctly notes there is no aggregate attachment cap.

Implement:

```rust
/// Bounds for hostile inputs.
pub struct ResourceLimits {
    pub max_source_bytes: u64,          // existing 256 MiB path cap
    pub max_embedded_file_bytes: u64,   // existing math.max_embedded_bytes
    pub max_formula_attachment_bytes: u64,
    pub max_struct_nodes: usize,
    pub max_attachments: usize,          // NEW
    pub max_total_attachment_bytes: u64, // NEW
    pub max_archive_members: usize,      // NEW, format-zip
    pub max_archive_expanded_bytes: u64, // NEW, format-zip
}
```

For archive expansion, copy Docling's checks including path traversal:

```rust
fn safe_member(name: &str) -> bool {
    let p = std::path::Path::new(name);
    !p.is_absolute() && !p.components().any(|c| c == std::path::Component::ParentDir)
}
```

Also add `enable_remote_services`-style opt-in for URL fetching, off by default.
This preserves Bobine's air-gapped story.

---

## 12. Test and benchmark gates

### Golden corpus

Existing assets: `tests/golden/`, `tests/fixtures/`, `tests/fixtures/SOURCES.md`,
`ikat-corpus/`, and `docs/benchmarks.md`.

Add four test families:

| Test | Location | Gates |
|---|---|---|
| Markdown parity | `tests/test_ir_parity.rs` | IR migration byte-identical |
| IR snapshot | `tests/golden/ir/*.json` | Stable schema, provenance, node IDs |
| Routing matrix | `tests/test_routing_matrix.rs` | `Never/Auto/Surgical/Always` x fixtures, expected model loads |
| Hostile input | `tests/test_limits.rs` | Size, ZIP traversal, attachment caps |

Per Rust guidance, public-API tests go under `tests/`, not `mod tests` in `src/`
(`M-INTEGRATION-TESTS`).

### Performance gates

Use `docs/benchmarks.md` as the baseline. For each milestone:

```text
fast path (RoutingMode::Never):  <= 5% slower than baseline
auto mode, born-digital paper:   <= 10% slower
surgical formula page:           <= 10% slower
model loads per document:        unchanged
peak RSS:                        <= +10%
```

Use `M-HOTPATH`: profile before optimizing. If IR construction shows up in the
fast path, keep the fast path returning Markdown directly until the exporter can
reuse buffers (`M-MEM-REUSE`).

### CodeRadar gates

Re-run after every workstream and record the delta:

```bash
coderadar -C D:/User/Documents/Rust/bobine query \
  'functions select id, complexity, line_count where file_path starts_with "src/" order by complexity desc limit 20'

coderadar -C D:/User/Documents/Rust/bobine callees \
  'src/converter.rs::HybridConverter.full_structure_page_markdown'

coderadar -C D:/User/Documents/Rust/bobine get-smells --rule-id high-cyclomatic-complexity
```

Targets:

```text
full_structure_page_markdown:  callee_count < 10, complexity < 10, lines < 60
extract_embedded_math_sources: complexity < 12
new stage functions:           complexity < 10 each
no new function > 150 lines except explicit table/format parsers
```

Treat `dead-code` findings carefully: CodeRadar cannot see PyO3 exports or
public consumers. Verify with `coderadar affected` before removal.

---

## 13. Milestone plan

| Milestone | Work | Exit criteria |
|---|---|---|
| M0 — Baseline | Capture golden markdown, timings, RSS, model-load counts; add `tests/golden/ir` scaffold | Baseline report committed to `docs/benchmarks.md` appendix |
| M1 — Source/format registry | `src/source.rs`, `src/formats.rs`, unify dispatch | No extension checks outside registry; source tests pass |
| M2 — IR skeleton | `src/ir.rs`, `ConversionMeta`, JSON export | All fixtures produce IR; JSON round-trips |
| M3 — Stage extraction | `src/stages.rs`, shrink `full_structure_page_markdown` | CodeRadar complexity targets met; markdown parity |
| M4 — Result model | `src/result.rs`, timeout, partial success, phase hooks | Degradations visible as issues; Python shim updated |
| M5 — Exporters | markdown/json/text/chunks, optional CLI | `--to md,json,chunks` works; parity gate holds |
| M6 — Enrichments | reading order, outline-based headings, script runs | New IR fields covered by snapshots |
| M7 — Formats | HTML first, then ODF/email/calendar by demand | Each new backend behind additive feature |
| M8 — Plugins/presets | `ConverterConfig::preset`, internal backend traits | Default build unchanged; presets documented |

Suggested sequencing: M0–M4 are one coherent "structured core" project. Do not
start M7 before M2 lands; every new backend should emit IR directly.

---

## 14. Risk register

| Risk | Mitigation |
|---|---|
| Markdown output changes during IR migration | Golden parity test is a hard gate; keep legacy renderer until all fixtures pass. |
| IR allocations hurt the fast path | Keep fast path direct initially; measure; reuse buffers and preallocate (`M-MEM-REUSE`, `M-INITIAL-CAPACITY`). |
| Public API breakage | Additive fields/functions only; old façades stay; deprecate in a later major. |
| Scope explosion into "Docling in Rust" | Explicit non-goals below. |
| Smell-based false deletions | `coderadar affected` verification before removing anything. |
| PyO3 surface drifts from Rust API | Keep FFI translation-only; update `python/bobine/__init__.pyi` in the same PR (`M-FFI-TRANSLATES`). |
| New dependencies violate air-gapped story | All new format/remote/enrichment work is feature-gated and off by default (`M-FEATURES-ADDITIVE`, `M-OOBE`). |
| Statics/global registries cause version-split state | Use per-converter state (`M-AVOID-STATICS`). |

---

## 15. Explicit non-goals

These are the things Docling does that Bobine should **not** copy in this plan:

1. **No torch/transformers default stack.**
   Bobine's lean ONNX runtime is a competitive advantage.
2. **No 40-format backend explosion.**
   Add HTML/ODF/email only when a real corpus demands it, behind features.
3. **No thread-per-stage queues yet.**
   Named stages first; measure before introducing concurrency. Rust threading is
   cheap to add later; debugging it early is expensive.
4. **No dynamic plugin loading.**
   Narrow internal traits and compile-time features are enough.
5. **No full DoclingDocument schema clone.**
   Minimal IR + provenance is enough for the next two years of Bobine use cases.
6. **No Markdown-only output after M2.**
   Once IR exists, new consumers should use it; Markdown is a view.

---

## 16. Concrete example: one paper, end to end

Today, a math-heavy PDF goes through:

```text
convert_pdf_source
  → extract_embedded_math_sources
  → route_page (per page)
      → structured_math_for_page
      → full_structure_page_markdown
          → render, gate, layout, glyph ownership, POTATR, region dispatch,
            seam repair, string join
      → merge_structured_math (string splice)
  → promote_document_title
  → Markdown string
```

After M0–M4:

```text
convert_source(Source::Path("paper.pdf"))
  → detect_format → InputFormat::Pdf → FormatOption{PdfOxide, FullStructure}
  → PdfDocumentSource::open
  → convert_pdf_ir
      → for page 1..n:
          → stages: prepare, gate, layout, structured math, table, region, assemble
          → PageBuilder nodes:
              #/texts/0   Title             prov TextLayer bbox p1
              #/formulas/0 Formula latex    prov TaggedMathMl bbox p1
              #/tables/0   Table markdown   prov Ocr bbox p2
              #/pictures/0 Picture asset    prov Heuristic bbox p2
      → ConvertedIr { pages, nodes, assets, meta }
  → ConversionResult<ConvertedIr> {
        status: PartialSuccess,
        issues: [InferenceFailure: layout OCR fell back on page 7],
        timings: {prepare: 12ms, layout: 180ms, ...},
        routed_fast: 3, routed_onnx: 9,
    }
  → MarkdownExporter::render → same Markdown as before
  → ChunkExporter::chunk → JSONL with heading_path/page/source for RAG
```

The important change is not prettier Markdown. It is that a consumer can now ask
"which formula came from tagged PDF?", "what caption belongs to this table?", or
"give me chunks with their section headings" without re-parsing a string.

---

## 17. Immediate next actions

1. Add `docs/docling_lessons_implementation_plan.md` (this file) and link it from
   `README.md`'s Docs section.
2. Open an M0 issue: capture golden Markdown hashes, timings, RSS, and model-load
   counts for all `tests/golden` and `ikat-corpus` fixtures.
3. Create `src/source.rs` and `src/formats.rs` with the types above; wire only
   `convert_to_markdown_with` to them first.
4. Add `tests/test_source.rs` and `tests/test_ir_parity.rs` skeletons before
   changing any converter behavior.
5. Re-run CodeRadar after M1 and paste the delta into this document.

The plan succeeds if Bobine keeps its speed and deployment story while gaining
the one thing Docling has that Bobine currently lacks: a document model that
other systems can build on.
