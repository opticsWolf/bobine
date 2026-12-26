# Changelog — bobine

## 0.13.2 — 2026-12-26

Dependency and runtime-hardening patch; additive, with no API or config
changes.

### Changed

- **embroider 0.17.1 → 0.17.2.** Lockfile-only bump inside the existing
  `>=0.15, <0.18` range. Every model open now checks ONNX Runtime presence
  and version (>= 1.27) before `ort` loads the library and returns a clear
  error naming the file, its version, and the minimum instead of risking an
  `ort` panic / `OrtGetApiBase` failure; a failed check is not cached, so
  `configure_runtime` can correct the path in the same process. No model or
  vector changes. README, quickref, architecture and site updated for the
  new pin and runtime preflight.

## 0.13.1 — 2026-12-26

Patch release fixing figure placement and captioning and restoring vector
figures on the default `Auto` fast path. Additive: existing config wire
formats and public APIs stay compatible; new issue kind
`IssueKind::MissingFigure` (`"missing_figure"`) and the optional
`PdfSource::drawings` hook are additive.

### Fixed

- **Embedded bitmap placement and captioning (#2).** `EmbeddedAsset::bbox_pts`
  is now flipped from PDF-native bottom-up points to top-down once at
  construction, and `interleave_images` flips page characters to top-down
  before matching anchors and captions. Embedded bitmaps no longer land above
  the wrong line in `Auto` or replace a mirrored-height figure region in
  `Always`. `gallery_sources` now also honors `RenderOpts::min_figure_area_pts`
  instead of a fixed `100.0`.
- **Vector figures in `Auto` mode and missing-figure reporting (#3).** On the
  fast path in `Auto` mode (when `extract_images` is enabled), bobine now
  reads vector drawing subpaths through `PdfSource::drawings`, clusters nearby
  paths (filtering page backgrounds, isolated rules, and table grids), crops
  clusters associated with figure captions from a single page render, and
  interleaves them alongside embedded bitmaps. Pages with `extract_images`
  enabled that contain figure captions or substantial non-table vector
  drawings (≥ 15 primitives) but emit no picture now record
  `IssueKind::MissingFigure` (`"missing_figure"`) and report
  `RunStatus::PartialSuccess`.

### Golden changes (deliberate)

- `tests/golden/2608.05540.figures.golden.md`: page 20/23/24 figures now sit
  below page numbers and immediately above their own `Figure 1–4` captions
  (with proper alt text on `p22/img0.png` and `p23/img1.png`).
- `tests/golden/solitons.figures.golden.md`: page 3 embedded images are now
  ordered top-down instead of bottom-up.

## 0.13.0 — 2026-12-19

Default OCR moves from PP-OCRv5 mobile to **PP-OCRv6 small**; **medium** is
opt-in via `ModelOpts.ocr_model_tier` / Python
`ConverterConfig(ocr_model_tier=bobine.OcrModelTier.Medium)`. Both source
from the first-party mirror `opticsWolf/rapidocr-ppocrv6-onnx` at pinned
revision `e6d613f639d843527101f570972931704baf07ea` (byte-identical official
PaddlePaddle ONNX files + extracted charset files; Apache-2.0). Additive
release: existing config JSON/TOML and public APIs continue to work;
`ModelOpts.ocr_model_tier` defaults to `small`, and the older PP-OCRv5
mirror remains usable through local paths.

### Changed

- **PP-OCRv6 preprocessing and DB postprocess.** BGR tensors (detection and
  recognition) per official `inference.yml`; detector thresholds
  `thresh=0.2`, `box_thresh=0.45`, `unclip_ratio=1.4`, max candidates 3000.
  No NRTR inference path is needed: PP-OCRv6 feeds CTC only at inference.
- **PP-OCRv6 charset.** Small/medium share the 18,708-character dictionary
  (18,710 classes with blank + space); tiny has a separate 6,904-character
  dictionary (mirrored, not exposed as a tier). The single `fetch_name_0`
  rec output is handled by the existing first-output fallback.
- **OCR tier selection.** Additive `OcrModelTier::{Small, Medium}` on
  `ModelOpts` (serde/words `small`/`medium`, default `small`), Python
  `OcrModelTier`, `ConverterConfig(ocr_model_tier=...)` getter, tier-aware
  `model_status()` files and OCR cache key (tier + dict path included).
- **Local metadata-less models.** Additive
  `OnnxEngine::set_ocr_models_with_dict(det, rec, dict)`; the old
  `set_ocr_models` path keeps metadata/ASCII fallback.
- **Docs/site/model card.** README, quickref, architecture, site and
  `docs/plan_0.13_ppocrv6.md` updated; model mirror published at
  `https://huggingface.co/opticsWolf/rapidocr-ppocrv6-onnx`.
- **embroider 0.17.0 → 0.17.1.** Lockfile-only bump inside the existing
  `>=0.15, <0.18` range. 0.17.1 disables `tokenizers`'s default
  `esaxx_fast` feature, dropping the `/MT` native archive and Windows
  MSVC CRT mismatch downstream; no API or model changes, same
  `ort =2.0.0-rc.13` pin.

### Golden changes (deliberate)

- `tests/golden/models/scanned_page.{auto,surgical}.golden.md`:
  PP-OCRv6 reads `x squared` instead of v5's `× squared` (v6 small;
  warm Auto + Surgical pair 8.96 s CPU vs 8.60 s v5).
- `tests/golden/models/2608.05540.auto.golden.md`: figure axis line now
  recovers `-- 1st Order 10-6 10-2 Time step τ` instead of the garbled
  `1stOrder ... t` (one line; Auto run 202.24 s CPU cold model build).

## 0.12.0 — 2026-12-18

The 0.12.0 performance and correctness release for the Surgical, TexTeller
and OCR paths (motivation and root-cause analysis in
`docs/improvement_plan_surgical_ocr.md`; release record in
`docs/release_plan_0.12.md`). No API-breaking changes: the new OCR cache
fields are additive on `#[non_exhaustive]` config groups, and existing
JSON/TOML configs continue to parse. Deliberate golden updates are listed
below. On the 5-page `2608.05540` CPU fixture, Surgical drops from 994 s to
~203 s and Auto from 385 s to ~199 s; scanned-page OCR no longer clips line
starts.

### Fixed

- **Scanned-page OCR no longer clips line starts.** `text_block` treated
  layout-region render pixels as PDF points before cropping (a 300 dpi page
  was cropped ~4.17x off-target). It now reuses a page-level OCR pass and
  assigns lines by geometry; overlapping regions claim each line once, so
  duplicated equation blocks disappear too. OCR reading-order sorting now
  groups same-row words by y-center before x-order (fixes title word order
  on `scanned_page`).
- **Surgical decodes are bounded and gated.** Formula crops use the
  area-scaled `crop_decode_budget` (now 48-192 tokens), apply
  `plausible_display_latex` before splicing, use glyph-tight 0 pt padding,
  and reject repetition loops early (periodic suffix or repeated n-gram/
  token window). A decode that exhausts its budget without EOS is rejected
  instead of spliced as a truncated prefix.
- **TexTeller formula crops stay in memory.** Surgical/refined/whole-region
  crops call `recognize_formula_image_capped`; the path-based methods remain
  as thin wrappers.

### Changed

- **TexTeller KV-cache chaining is zero-copy per token.** `present.*`
  outputs are moved as `DynValue` handles directly into the next step's
  `past_key_values.*` inputs, names are precomputed, and the one-token
  `input_ids` buffer is reused. Greedy output is unchanged.
- **Page-level OCR pass.** PP-OCR detection/recognition runs once per
  rendered page on first OCR need; table regions reuse the page lines
  translated into crop coordinates instead of re-OCR'ing each crop.
- **Bounded OCR result cache.** `ModelOpts` / Python `ConverterConfig` gain
  `ocr_cache_max_entries` (default 32) and `ocr_cache_max_bytes` (default
  8 MiB), an LRU cache keyed by image content hash + OCR language/model
  paths. Setting `ocr_cache_max_entries=0` disables it. Additive optional
  config fields; existing config JSON/TOML still parses.
- **Provider paths.** `TensorRTExecutionProvider`/`tensorrt`/`trt` is
  accepted alongside embroider's CUDA/ROCm/DirectML/OpenVINO/CoreML names;
  all non-registerable EPs log and fall back to CPU. Added
  `bobine::runtime::execution_providers()` (Rust) to probe the loaded
  runtime. No non-CUDA EP is a default; CUDA per-slot overrides
  (`encoder_ort_providers` / `decoder_ort_providers`) and the GPU-encoder +
  CPU-decoder split remain explicit.

### Golden changes (deliberate)

- `tests/golden/models/scanned_page.{auto,surgical}.golden.md`: full line
  starts, correct title word order, no duplicate equation block.
- `tests/golden/models/2608.05540.surgical.golden.md`: runaway/garbage
  Surgical blocks dropped by bounded + gated decodes; 61 blocks (23k chars,
  max 3.1 KB) -> 14 plausible blocks (3.1k chars, max ~1.1 KB).
- `tests/golden/models/2608.05540.auto.golden.md`: six repetition-loop
  formula blocks dropped by the early repetition guard (243 -> 237 display
  blocks); page-level OCR recovers a previously missed QED box and figure
  tick labels instead of clipping them at the old region-crop geometry.
- `tests/test_golden_models.rs` accepts `BOBINE_GOLDEN_FIXTURES=a,b` for
  targeted golden runs/updates.

### Deferred research

- Dynamic-batch TexTeller encoder/decoder exports (only adopt if EOS and
  formula parity hold), quantized OCR artifacts, decoder-only export with
  last-token logits, and the remaining Docling-plan items listed in
  `docs/release_plan_0.12.md`.

## 0.11.0 — 2026-12-18

The 0.11.0 feature release: a cleaner configuration surface, coarse phase
progress, content-first format detection, per-stage timings, a result-returning
conversion entry point with an optional per-document timeout, a document IR
with Markdown / JSON / chunk exporters, and an optional `bobine convert` CLI.
The one-time breaking cleanup is the `#[non_exhaustive]` configuration and hook
structs plus their builders (below, "Breaking changes / migration"); the
flattened JSON/TOML config wire format still parses exactly as before. Goldens
stay byte-identical; the behaviour changes are in *which* files route to which
parser, and each one is listed. Implementation history and per-step
verification live in `docs/release_plan_0.10.4_0.11.md`.

### Added

- **Exporters: `src/export/json.rs`, `src/export/chunks.rs`.**
  - `export::json::to_json(&ConvertedIr) -> serde_json::Value` and
    `to_json_string(ir, pretty)` emit a versioned envelope
    `{"schema": "bobine-ir", "version": 1, "ir": {...}}` with the
    `#/kind/n` string node ids; `from_json(&Value)` / `from_json_str(&str)`
    parse it back and refuse an unknown schema or version with a clear
    error. Shape and example: `docs/ir_json.md`. Re-exported at the crate
    root as `to_json`, `to_json_string`, `from_json`, `from_json_str`.
  - `export::chunks::to_chunks(&ConvertedIr, &ChunkOpts) -> Vec<Chunk>`
    returns retrieval-sized Markdown chunks (`#[non_exhaustive] Chunk {
    text, heading_path, pages, source }`, `Serialize`/`Deserialize`) with
    `ChunkOpts { max_chars (default 2000), split_on_headings (default true) }`
    and `with_*` setters. Heading paths come from Markdown ATX headings in
    typed `Text` nodes and parsed `PageText` blocks (headings inside fenced
    code and `$$` display math are ignored); `pages` come from provenance
    (the block's page for `PageText`), `source` from contributing `NodeId`s.
    Tables, fenced code blocks, `$$` math blocks and paragraphs are never
    split (an oversized single block becomes its own chunk), and the
    concatenated chunk text preserves every non-whitespace character of
    `render_markdown(ir)` in order, including page separators, embedded-math
    tail, page-render additions and promoted titles. Re-exported as
    `to_chunks`, `Chunk`, `ChunkOpts`.
  - Python: both `HybridConverter.convert_document` and
    `bobine.convert_document` gained `outputs=None` (a sequence of
    `"markdown"`, `"ir"`, `"chunks"`); `None` means `("markdown",)` and
    keeps the default call cheap — the JSON/chunk exporters only run when
    requested. `"ir"` is the `bobine-ir` document as a dict, `"chunks"` a
    list of chunk dicts. Stubs updated in `python/bobine/__init__.pyi`.
  - Optional `cli` feature and `[[bin]] name = "bobine"` (`required-features
    = ["cli"]`, only optional dependency `clap` with derive):
    `bobine convert <input> [--to md,json,chunks] [-o <out_dir>]
    [--config <file.json|toml>]`. It uses `HybridConverter::convert_document`
    with the standard hub cache, writes `<stem>.md`, `<stem>.json` and
    `<stem>.chunks.jsonl` (one chunk per line), prints
    `bobine: status=… pages=… issues=…` to stderr, and exits zero on
    `success`/`partial_success` and non-zero on error (`--help` documents
    every flag and the exit rule). The default build and the wheel do not
    compile clap.
  - Tests: `tests/common/mod.rs::assert_ir_consistency` now also asserts
    `from_json(to_json(ir)) == ir`, that re-rendering the parsed IR equals
    the converted Markdown, and chunk content preservation on every fixture
    (including the ignored model goldens); unit tests for the JSON envelope
    and chunk rules; `tests/test_cli.rs` (gated on feature `cli`) runs the
    built binary on a text fixture and a fast-path PDF; new
    `python/tests/test_export.py`; CI's Rust test job passes `--features cli`
    and runs `test_cli`.
- **Document IR: `src/ir.rs`, `src/export/markdown.rs`.**
  Every conversion now also builds a `ConvertedIr` (a reading-order list of
  `Node { id, item, provenance }` plus document-level render data), re-exported
  from the crate root with `ConvertedIr`, `Node`, `NodeId`, `Item`,
  `Provenance`, `BBox`, `MathSplice` and `PageRender` — all `#[non_exhaustive]`
  and `Debug, Clone, PartialEq, Serialize, Deserialize`. `NodeId` is numeric
  in Rust and serializes as a per-kind JSON pointer (`#/texts/3`,
  `#/tables/0`, `#/formulas/1`, `#/pictures/2`, …) that deserializes back.
  `Item` is `PageText`, `Text`, `Caption`, `Table`, `Formula` (with cheap
  `latex` when the fragment is a standalone display block) and `Picture`
  (with `src` when readable from the emitted link). The fast PDF path, the
  surgical path, the attached-JATS early return, and every non-PDF route
  (Office, JATS, text, `convert_bytes`) emit one `Item::PageText` per page or
  per document; the full-structure path emits typed nodes from region dispatch
  (`fs_region_dispatch`, `fs_assemble`, `PageWork`), one node per rendered
  region block with page + bbox provenance in PDF points (top-left origin).
  The new
  `export::markdown::render_markdown(&ConvertedIr) -> String` (also re-exported
  as `bobine::render_markdown`) reproduces the returned Markdown byte for byte,
  including `"\n\n---\n\n"` page joins, the embedded-math tail, structured-math
  splices, heading promotion, code fences, image galleries and
  `promote_document_title`. `ConvertedOutput` gains `pub ir: ConvertedIr`, and
  `HybridConverter::last_ir(&self) -> &ConvertedIr` returns the last run's IR
  alongside `last_report()`, reset on every run. **The String path stays the
  source of truth and `convert*` return values are unchanged; Python's
  conversion return values are unchanged.** Tests assert side-by-side that
  `render_markdown(&output.ir) == output.markdown` and that the IR survives a
  JSON round-trip (with string `#/kind/n` ids) inside the existing fast,
  figure, model, office, JATS and text tests (`tests/common/mod.rs`), with
  unit tests for `NodeId` (de)serialization and every `Item` renderer.
- **`HybridConverter::convert_document(path, work_dir, hooks)` →
  `ConvertedOutput`.** One call returns both halves of a conversion:
  `ConvertedOutput { markdown, report }` (`#[non_exhaustive]`, `Clone`,
  `Serialize`), where `markdown` is what `convert_to_markdown_with` produces
  for the same source and `report` is the same `ConversionReport`
  `last_report()` returns afterwards. It is the canonical entry point — the
  pipeline guards (open converter, existing source inside the size limit,
  `work_dir` created), one `InputFormat::detect`, one dispatch —
  and `convert_to_markdown_with` is now a thin wrapper that maps the
  markdown out, so its behaviour and errors are unchanged. `convert`,
  `convert_bytes`, `convert_text`, `convert_pdf` and `convert_pdf_with`
  keep exactly the guards they had (the size check only, no `ensure_open`,
  no `create_dir_all`); their docs now point at `convert_document` as the
  preferred call. Python: `HybridConverter.convert_document(path, work_dir,
  should_continue=None, on_page=None, on_phase=None) -> dict` and the
  one-shot `bobine.convert_document(path, work_dir, config=None,
  cache_dir=None, ...) -> dict`, whose dict is `{"markdown": str}` plus every
  key of `last_report()` — `status`, `pages_total`, `pages_done`,
  `pages_fast`, `pages_surgical`, `pages_full_structure`, `issues`,
  `stage_timings`. Both are documented in the stub, and the report dict is
  built by one shared helper so those keys cannot drift.
- **Tests:** `tests/test_convert_document.rs` (text and JATS files agree with
  `convert_to_markdown_with` and with `last_report()`; a missing path and a
  closed converter error; a cancelled fast-path PDF returns its first page
  with `status == "cancelled"`) and `python/tests/test_convert_document.py`
  (method and module function, keys, markdown equal to `convert()` /
  `convert_to_markdown`, cancellation).
- **`InputFormat` and format detection.** `bobine::InputFormat`
  (`Pdf`, `Docx`, `Xlsx`, `Pptx`, `Doc`, `Xls`, `Ppt`, `Jats`, `Text`) with
  `as_str()`, `is_office()`, `is_spreadsheet()` and the two entry points
  `InputFormat::detect(path)` and `InputFormat::detect_bytes(name, bytes)`.
  Detection reads at most the first 8 KiB and decides content first, extension
  as the tie-breaker: a file that opens with `%PDF-` is a PDF; a ZIP container
  is `.docx`/`.xlsx`/`.pptx` by extension; an OLE2 compound file is
  `.doc`/`.xls`/`.ppt`; `.xml`/`.jats` is JATS when the root element is
  `<article>` (DOCTYPE-bearing publisher files included — the same declaration
  stripping the JATS parser does); everything else is text unless it is binary,
  which is refused with `BobineError::UnsupportedFormat`. The type is
  `#[non_exhaustive]` and serializes as snake_case. **Unknown text keeps
  converting**: `.rs`, `.csv`, `.json`, `.html` and files with no extension
  stay `Text`. One decision now drives `convert`, `convert_to_markdown_with`,
  the shared ingest pipeline, `is_supported`, the Excel sheet siblings, the
  ingest page count and the Office picture staging; the private `Route` /
  `route_for` / `ext_of` helpers are gone.
- **`HybridConverter::convert_bytes(name, bytes, work_dir, hooks)`.** In-memory
  input for the routes whose backend already takes bytes: `Jats` (parsed with
  `convert_jats_str`, markdown staged into `work_dir` as the path route does,
  `name` supplying the `<stem>.md`) and `Text` (UTF-8). Every other format
  returns `UnsupportedFormat("... from bytes is not supported yet; pass a
  path")` — PDF bytes wait until `pdf_oxide` can open from memory. Same 256 MiB
  input limit and the same `Source` / `Assemble` phase pairs as the file
  routes.
- **Python: `bobine.detect_format(path) -> str`** (the snake_case name) and
  **`HybridConverter.convert_bytes(name, data, work_dir, on_phase=None) -> str`**,
  both documented in `python/bobine/__init__.pyi`.
- **Tests:** `tests/test_source.rs` pins one case per signature (PDF, ZIP+docx,
  OLE2+doc, JATS article, non-article XML, plain text, `.rs`, no extension),
  binary under `.txt`, a PDF under `.txt`, a ZIP under `.txt`, a truncated
  `.pdf`, `detect_bytes` agreeing with `detect` on every fixture, and the
  `convert_bytes` routes; `python/tests/test_source.py` covers the bindings.
- **Per-stage timings in `ConversionReport`.** `bobine::Stage`
  (`prepare`, `gate`, `structured_math`, `layout`, `table_prepass`,
  `region_dispatch`, `assemble`, `surgical_text_layer`,
  `surgical_formula_boxes`, `surgical_crops`, `surgical_recognize`,
  `surgical_splice`) with `as_str()`, `bobine::StageTiming`
  (`stage` / `seconds` / `calls`), and the new
  `ConversionReport::stage_timings: Vec<StageTiming>`: the per-run wall-clock
  total of every page stage that ran, one entry per stage, in first-run order,
  summed over pages. Both types are `#[non_exhaustive]` and serialize as
  snake_case; the field is additive because the report already was. Empty on a
  run that reaches no page stage (fast path, text, an attached JATS document).
  Python's `last_report()` gains `"stage_timings"`: a list of
  `{"stage", "seconds", "calls"}`. **The split is internal — output is
  unchanged**: `full_structure_page_markdown` and `surgical_page_markdown` keep
  their signatures and now call the named stages in the order the single body
  ran them, so every fixture's Markdown stays byte-identical.
- **`RuntimeOpts::document_timeout_secs: Option<f64>`.** A wall-clock
  budget for one PDF run, in seconds, with `None` (the default) meaning no
  limit; Python spells it `ConverterConfig(document_timeout_secs=...)`, a
  keyword appended last so positional callers keep working. When the budget
  has passed, the run stops at the next **page boundary** exactly as a
  `should_continue` cancellation does and ends as `RunStatus::PartialSuccess`
  with one new issue kind, `IssueKind::Timeout` (`"timeout"`, serde and
  `as_str()` the same, doc: "the document timeout stopped the run before this
  page"). Cancellation by the caller's hook still wins and still reports
  `Cancelled`. `validate()` and the Python constructor refuse `0`, negative
  values, `nan` and `inf`. Two caveats, both documented on the field: the
  budget is checked only between pages, so a single slow page (a model decode,
  an OCR pass) can overrun it, and non-PDF formats — office documents, JATS,
  text, bytes — convert in one step and are not interrupted at all. With the
  option unset nothing changes: same output, byte for byte.

### Behaviour changes

- **A PDF under a wrong extension now converts as a PDF.** Detection goes by
  content: `paper.txt` (or a PDF with no extension) whose bytes open with
  `%PDF-` takes the PDF path. A text file that merely mentions `%PDF-` stays
  text. Before, such a PDF was read as
  text (`paper.txt`) or refused as binary. The extension still names PDFs whose
  magic is missing, so a truncated `.pdf` goes to the PDF backend and reports
  its own parse error instead of turning into Markdown.
- **A non-`<article>` `.xml`/`.jats` now converts as text.** Before,
  `convert()` routed every `.xml`/`.jats` file to the JATS parser, which
  refused a config file or feed with `Err(Jats("not a JATS article"))`. Now the
  root element decides: `<article>` is JATS, anything else falls through to the
  text rule and converts as its own UTF-8 text (so a stray `config.xml` in an
  ingest folder becomes a Markdown document instead of an error). Folder ingest
  keeps skipping non-article XML — `is_supported` is unchanged in meaning
  there.
- **ZIP and OLE2 containers are named by their extension.** A ZIP is
  `.docx`/`.xlsx`/`.pptx` and an OLE2 file is `.doc`/`.xls`/`.ppt`; any other
  extension is `UnsupportedFormat` (a zip does not get opened to guess, and no
  zip dependency was added). Before, e.g. docx bytes named `.doc` (or `.ppt`)
  went to `office_oxide`, which sniffs content. Correctly named files are
  unaffected.
- **`is_supported(path)` needs a readable file.** It stays "true for every
  format with a parser, and for text only when the extension is in
  `TEXT_EXTS`", but detection failure (missing path, oversized, binary,
  unreadable) now answers `false` for *every* extension — before, `a.pdf`
  returned `true` from the extension alone. Folder ingest only ever asks about
  files it listed, so it sees no difference; a caller using `is_supported` as a
  pure extension check should use `SUPPORTED_EXTENSIONS` / `TEXT_EXTS`.
- **DOCTYPE-bearing JATS articles are now seen by folder ingest.** Real
  publisher files carry `<!DOCTYPE article PUBLIC ...>`, which `roxmltree`
  rejects; the 0.10.4 `<article>` sniff did not strip it, so a corpus of
  publisher JATS `.xml` files was still skipped by `collect_sources`. Detection
  uses the parser's own declaration stripping, so those files are ingested
  (they already converted fine through `convert()`).

### Breaking changes / migration

- **Config groups are `#[non_exhaustive]`.** `ConverterConfig` and every
  `*Opts` group (`RoutingOpts`, `ProviderOpts`, `RuntimeOpts`, `RenderOpts`,
  `ModelOpts`, `RenderHealthOpts`, `TextOpts`, `MathOpts`) can no longer be
  built with a struct literal from another crate — `..Default::default()`
  included. Each type has a consuming `with_<field>` setter per public field
  (plus `with_routing`, `with_providers`, `with_render`, `with_health`,
  `with_runtime`, `with_models`, `with_text`, `with_math` on
  `ConverterConfig`). Every field stays `pub`, so reading and mutating
  (`cfg.render.extract_images = false;`) works as before, and the defaults are
  unchanged.

  Before:

  ```rust
  let config = ConverterConfig {
      routing: RoutingOpts {
          routing_mode: RoutingMode::Surgical,
          ..Default::default()
      },
      render: RenderOpts {
          extract_images: false,
          ..Default::default()
      },
      ..Default::default()
  };
  ```

  After:

  ```rust
  let config = ConverterConfig::default()
      .with_routing(RoutingOpts::default().with_routing_mode(RoutingMode::Surgical))
      .with_render(RenderOpts::default().with_extract_images(false));

  // Shortcuts for the most used knobs (`render.extract_images`,
  // `routing.routing_mode`, `routing.use_onnx`):
  let config = ConverterConfig::default()
      .with_routing_mode(RoutingMode::Surgical)
      .with_extract_images(false);
  ```

- **`ConvertedDocument` is `#[non_exhaustive]`.** It is a result type built
  inside the crate; read the fields, do not construct it.

- **`ProgressHooks` is `#[non_exhaustive]` and gains a third hook,
  `on_phase`.** The two existing fields keep their names and types. Build with
  `ProgressHooks::new()` / `ProgressHooks::default()` and the setters:

  Before:

  ```rust
  let hooks = ProgressHooks {
      should_continue: Box::new(|| true),
      on_page: Box::new(|i, n| eprintln!("{}/{}", i + 1, n)),
  };
  ```

  After:

  ```rust
  let hooks = ProgressHooks::default()
      .with_should_continue(|| true)
      .with_on_page(|i, n| eprintln!("{}/{}", i + 1, n));
  ```

- **New: coarse phase progress (Rust and Python).** `bobine::Phase`
  (`LoadModels`, `Source`, `Pages`, `Assemble`) and `bobine::PhaseEvent`
  (`Started`, `Completed`) are new public, `#[non_exhaustive]` enums with
  `as_str()` and snake_case serde names. `on_phase` gets a `Started` /
  `Completed` pair per phase, and no `Completed` for a phase that errored; the
  `Phase` docs state the exact contract per route (the PDF route also emits
  `LoadModels`, lazily, only when the run actually loads a model — the fast
  path, `RoutingMode::Never` and a warm converter therefore emit none).

  Rust:

  ```rust
  let hooks = ProgressHooks::default().with_on_phase(|phase, event| {
      eprintln!("{} {}", phase.as_str(), event.as_str());
  });
  let md = conv.convert_pdf_with(path, work_dir, &hooks)?;
  ```

  Python (`convert`, `convert_pdf`, `ingest_document`,
  `convert_to_markdown`, `HybridConverter.ingest_document`):

  ```python
  md = conv.convert(
      "paper.pdf", work_dir="/tmp/out",
      on_phase=lambda phase, event: print(phase, event),
  )
  # source started / completed, pages started,
  # load_models started / completed (first heavy page only),
  # pages completed, assemble started / completed
  ```

- **Additive changes on already-`#[non_exhaustive]` types.** `IssueKind`
  gains `Timeout` (`"timeout"`, used when the document timeout stops a run)
  beside the existing `ModelFallback`, `StructuredMathUnreadable`,
  `ImageExtraction` and `Cancelled`, and `ConversionReport` gains
  `stage_timings: Vec<StageTiming>`. Both types were already
  `#[non_exhaustive]` since 0.10.4, so this is not a breaking change; code
  that matches `IssueKind` explicitly should add a `Timeout` arm, and
  consumers can read the new report field. `PageIssue` keeps its shape and
  `PageIssue::new` constructor. The new `Stage` and `StageTiming` types
  are `#[non_exhaustive]` too.

## 0.10.4 — 2026-12-06

Bug fixes and additive diagnostics; no breaking API change and no change to
the Markdown any document produces.

- **Behaviour change: folder ingest picks up JATS articles.** `convert()`
  always routed `.xml`/`.jats` to the JATS converter, but `is_supported()` —
  the filter folder ingest uses — ignored both extensions, so a folder of
  JATS articles ingested as nothing. `is_supported()` now accepts an
  `.xml`/`.jats` file when its root element is `<article>`; other XML (config
  files, feeds) and files over the 256 MiB input limit are still skipped, so
  they do not turn into ingest errors. `SUPPORTED_EXTENSIONS` is unchanged
  and now documents that `is_supported()` is authoritative.
- **`gate_stats()` describes the last run only.** The render-gate counters
  were never reset, so a warm converter reported totals across every
  document it had converted. They now reset at the start of each PDF pass,
  like `math_source_report()`.
- **`HybridConverter::last_report()` → `ConversionReport`.** New, additive:
  `status` (`Success`, `PartialSuccess`, `Cancelled`), `pages_total`,
  `pages_done`, pages per path (`pages_fast`, `pages_surgical`,
  `pages_full_structure`) and per-page `issues` (`ModelFallback`,
  `StructuredMathUnreadable`, `ImageExtraction`, `Cancelled`). A page whose
  ONNX pass failed still falls back to the fast path and logs a warning, and
  now also records an issue, so callers can tell a degraded or cancelled run
  from a clean one. The new types are `#[non_exhaustive]` and serialize with
  serde. Return types of `convert*` are unchanged.
- **Python: `HybridConverter.gate_stats()` and `last_report()`**, both
  returning dicts; the stub gains both.
- **Ingest parses each PDF once.** `ingest_document` re-opened the PDF after
  conversion just to read its page count; it now reuses the count from the
  conversion pass.
- **Internal:** one private routing decision now backs `convert()`,
  `convert_to_markdown_with()` and `is_supported()`.
- **Tests:** `tests/test_golden_models.rs` pins Auto and Surgical output for
  three fixtures (opt-in with `--ignored`, needs ONNX Runtime and the model
  cache, ~30 min) and fails if a page silently falls back from ONNX. A
  pre-refactor timing and memory baseline is in `docs/benchmarks.md`.

## 0.10.3 — 2026-12-05

- **Accept embroider 0.17.** The dependency widens to `embroider = ">=0.15,
  <0.18"` and the lock resolves 0.17.0, so a stack shares one embroider
  instead of linking 0.16 and 0.17 side by side. 0.17 adds a `tts` registry
  kind (Supertonic 3 speech: four graphs plus a voice set) behind a new
  optional `tts` feature; the default `runtime` keeps every API used here,
  embedding/rerank/decision vectors are unchanged, and `ort` stays pinned at
  `=2.0.0-rc.13`, so this crate's own exact pin still agrees. No code
  changes.

## 0.10.2 — 2026-12-01

- **`ort` is pinned exactly (`=2.0.0-rc.13`).** Cargo reads a bare
  `2.0.0-rc.13` as `^2.0.0-rc.13`, so a fresh resolve took `2.0.0-rc.15`
  and the crate stopped compiling: rc.15 makes `Session::builder` take an
  `&Environment` and turns `ExecutionProvider::is_available` into an
  associated function. The ONNX Runtime you load is unchanged (API 27,
  1.27 or newer; 1.31.1 recommended). No code changes; same fix as
  embroider 0.16.1.

## 0.10.1 — 2026-11-29

- **Accept embroider 0.16.** The dependency is `embroider = ">=0.15,
  <0.17"`, so okfgraph 0.16 (embroider 0.15.1) and okfgraph 0.17
  (embroider 0.16.0) each link one embroider instead of two. 0.16 only adds
  embroider's `registry` feature; its default `runtime` keeps every API
  bobine uses. No behaviour change; the lock resolves 0.16.0.

## 0.10.0 — 2026-11-22

- **Tagged PDF math and provenance.** Read `/Formula` structure elements,
  MathML text, raw formula attributes, `/Alt` descriptions, and associated
  MathML files through `pdf_oxide`. Structured formulas are inserted by page
  position and suppress only overlapping OCR candidates; provenance and
  source warnings are available to Rust and Python callers. The Rust crate
  keeps KaTeX optional; published Python wheels enable validation, while
  HTML/MathML export remains opt-in.
- **Explicit input and body limits.** Reject input files larger than 256 MiB
  across conversion entry points and enforce the separate 256 MiB HTTP
  request-body cap. Document-level embedded sources have a 16 MiB per-file
  parsing cap, base64 image embedding has a 4 MiB per-image cap, and
  formula-associated attachments retain their 1 MiB per-file cap. The PDF
  backend decodes catalog attachments before Bobine applies parsing limits;
  there is no aggregate attachment count/byte cap, and peak decompression
  memory is not bounded by these checks.
- **Binary text fallback detection.** Use `binaryornot-rs` when deciding
  whether unrecognized or text-suffixed inputs can safely take the text
  fallback.
- **PPTX slide image ordering.** Keep pictures with the slide content they
  belong to during conversion.

## 0.9.1 — 2026-11-12

- **A machine with no ONNX Runtime reports it quietly.** `runtime_info()`
  used to call embroider's `prepare_cuda_dirs` even when the locator found
  nothing; that call ends in a runtime report which probes CUDA, and on a
  host whose only `onnxruntime` is a stale copy on the OS loader path the
  probe makes ort panic (caught inside `cuda_available`, so nothing failed —
  but a panic banner on `import bobine` reads like a bug). No library means
  no CUDA lane to prepare, so the prep is skipped: `dylib=None`,
  `cuda_dirs=[]`, no loader call, `onnxruntime` still out of `sys.modules`.
- **Release plumbing aligns with the rest of the stack.** The wheel matrix
  is now cp310–cp314 × {manylinux_2_28 x86_64, windows x64, macos arm64} —
  the three platforms embroider builds on, so every platform that ships a
  bobine wheel can host the whole stack — and the workflow comment records
  why each skipped leg stays skipped (musllinux, now aarch64 Linux too).
  The PyPI job gains the tag-vs-`pyproject` guard the crates.io job already
  had (same parse, no reliance on a `python` on PATH), and
  `actions/setup-python` moves to v6 to match `ci.yml`. A new test parses
  `requires-python` and the workflow matrix and refuses to let them drift.
  **The Linux aarch64 wheel is cut** (15 wheels + sdist from 0.9.1 on): the
  stack could not use it — embroider ships no aarch64 wheel, so okfgraph
  cannot install on arm64 Linux either — and it was the only leg CI never
  execute-tested. arm64 Linux installs from the sdist and needs a Rust
  toolchain; 0.9.0's aarch64 wheels stay on PyPI.

## 0.9.0 — 2026-11-11

- **Warm converter: `HybridConverter.ingest_document`.** The pipeline
  body moved out of the free function and onto the converter
  (`src/pipeline.rs` → `ingest_with_converter`), so a caller that holds one
  `HybridConverter` runs the full convert → stage → lint pipeline on it and
  the layout/OCR/formula sessions stay open between documents. Three files
  in one command now build the models once, not three times. `close()` (and
  `with`) releases them, idempotently; a closed converter refuses work
  instead of silently reloading, so the caller always knows whether it paid
  a reload. `bobine.ingest_document` keeps its one-shot behaviour (build,
  use, drop) with a docstring note.
- **`python -m bobine.serve`**, the host: one converter per canonical
  settings key, kept warm, released after `--idle-seconds` (default 300;
  `0` = after every conversion). Routes `GET /health`, `GET /v1/models`
  (cache status plus warm keys with `last_used`/`documents`/`describe()`)
  and `POST /v1/convert` (NDJSON progress per page, then the result). One
  document per converter at a time — a second request for a busy key
  waits. 400 for a bad request or unusable settings, and a conversion
  failure is a final `{"error", "path"}` line — the text a consumer maps
  onto its own conversion error. The conversion work stays native; the
  module is the same pool-and-HTTP shell embroider's host uses.

- **`device` / `precision`, the stack vocabulary.** `ConverterConfig`
  accepts `device="auto|cpu|cuda"` and `precision="auto|fp32|fp16|int8"`,
  the words embroider and okfgraph use, parsed through embroider's
  `DeviceReq` so the three cannot disagree. `auto` keeps every measured
  slot policy (layout/OCR take CUDA when it registers, the table slots stay
  CPU-pinned); `cpu` and `cuda` override it, with `cuda` deliberately
  overriding the table pin. `precision` maps onto
  `model_precision`/`model_quantization` and is authoritative when set —
  setting both is refused. `q8` is refused **by name** (bobine has no q8
  artifact; `int8` is the compact pair), and the accepted words are
  exported as `bobine.DEVICES` / `bobine.PRECISIONS` so callers validate
  against the source. The mapping lives in Rust
  (`ConverterConfig::runtime_plan`, pure and table-tested; the CUDA state is
  an argument), and `HybridConverter.describe()` reports it per pass:
  `providers`, `policy`, `precision`, `landed` — answerable before the
  first conversion, concrete once a session opens. Per-pass provider lists
  still win as the expert override. `ModelQuantization` is now exported
  from the package (it was only in `_native`).

- **One runtime locator; `import bobine` no longer imports
  `onnxruntime`.** The old `_ensure_ort_dylib` / `_warm_gpu_dlls` pair
  imported the Python `onnxruntime` module at import time to find
  `capi/onnxruntime.dll` and call `preload_dlls()` — which loads a second
  copy of the runtime into any host process (okfgraph, Silk) and made
  bobine a second resolver in a stack that has a canonical one. The
  decision now lives in Rust (`src/runtime.rs`) over
  `embroider::diag::locate_runtime` + `prepare_cuda_dirs`, the same code
  every embroider model open and okfgraph run: dist metadata instead of an
  import, one library for the process. `bobine.ORT_DYLIB_PATH` stays, and
  `bobine.runtime_info()` reports `{dylib, source, version, set_by,
  cuda_dirs}` — `source` is `env` / `pip:<distribution>` / `os`, `set_by`
  names who chose. The Python layer is a thin wrapper: it passes
  `sys.path` and mirrors the choice into `os.environ` (a C-level
  `setenv` is invisible to it), because Python code and child processes
  read that.
- **embroider 0.14 → 0.15** (`Cargo.toml` + lockfile). Zero code changes:
  the surface bobine uses is intact, 184 lib + office/excel/golden/
  converter suites green, no golden re-baseline.
- New bindings tests (`python/tests/`, standard library `unittest`, no
  pytest dependency): a fresh interpreter keeps `onnxruntime` out of
  `sys.modules`, an explicit `ORT_DYLIB_PATH` wins and reports
  `set_by="env"`, and a missing runtime is data rather than an error.

## 0.8.1 — 2026-11-10

- **ONNX Runtime extras 1.29.0 → 1.31.1.** `bobine[cpu]` / `bobine[gpu]`
  now pin the same binary as embroider 0.14.1 and okfgraph 0.12
  (`onnxruntime==1.31.1`, `onnxruntime-gpu[cuda,cudnn]==1.31.1`).
  Installing `bobine[cpu]` next to `okfgraph[cpu]` no longer fails to
  resolve or downgrades the shared runtime. CI downloads the 1.31.1 CPU
  build; README, quickref and the site follow. No code changes.

## 0.8.0 — 2026-11-08

- **embroider 0.12 → 0.14.1.** Requirement bump (`Cargo.toml`) + lockfile;
  zero code changes (used surface — `apply_providers`/`report`/
  `cache_info_files`/`fetch_repo_file`/`parse_owner_name`/
  `save_runtime_report`/`SessionPolicy`/`CacheReport` — intact), 181
  lib + office/golden/rapid-table/bench suites green, ext-module clean.
  Resolver confirms Rust 1.85 MSRV still holds.

- **Option C: version-scoped render-health gate (pdf_oxide < 0.3.79).** New
  `src/render_gate.rs` + `RenderHealthOpts` (`render_gate_enabled=true`,
  `render_gate_min_layer_words=30`, `render_gate_min_jaccard=0.35`,
  `render_gate_salvage_inline_math=false`, Python mirrors + getters): per
  page, before the expensive arms, OCR↔text-layer word-Jaccard below
  threshold on a substantial layer means corrupt render — discard the ONNX
  output, emit fast-path markdown, stay loud (`tracing::warn` per fire +
  `RenderGateStats` on the converter, appended to the P-D bench
  `report.md`). Suppression-first math (TexTeller spans on fired pages
  dropped) with opt-in inline `$…$` salvage. `build.rs` reads the resolved
  pdf_oxide version from `Cargo.lock` and only emits
  `pdf_oxide_pre_0_3_79` below the 0.3.79 cutoff — the dep bump
  deactivates the shim at compile time (registry fallback: assume old,
  stay safe). Unit-tested pure logic (tokens/Jaccard/decision/version
  scope) + no-model converter tests (disabled/thin-layer fail-open); all
  goldens unchanged. Filed upstream as #3098.

- **POTATR P2: option-A routing with claim/suppress + e2e golden.** Page-level
  pre-pass claims tables (`score>=0.8`, `>=2` words in rect, cell fill >=
  `potatr_min_text_fill`=0.2) and suppresses overlapping layout regions
  (IoU>0.5 plus caption/footer cover rule); each table emits anchored
  markdown, unclaimed regions use the existing arms (SLANet fallback
  intact). New `tests/fixtures/potatr_table.pdf` →
  `tests/golden/potatr_table_potatr.golden.md` (ignored
  `BOBINE_POTATR_PARITY=1` gate, full 20-cell GFM table) plus the
  Never-mode `tests/golden/potatr_table.golden.md`. Incidental fixes
  routing depended on: DETR `scale_factor` ones (3-4x box inflation),
  `flip_chars_topdown` (bottom-up chars vs top-down boxes), `figure_title`
  as caption, `<html>` wrapper strip + self-closing td/th, cover rule.
  Default stays `Slanet` — no behavior change unless opted in.
- **POTATR P1: postprocess port + parity gate.** `src/rapid_potatr.rs` ports
  `postprocess.py` (objects → structures → cells, rotations, NMS family),
  `metrics.cells_to_html` (thead/th + tbody/td, ET-faithful empty elements +
  escaping), and `inference` edge-linking/`tables_from_outputs`. Four
  reference unit tests ported green; ignored `tests/test_potatr_parity.rs`
  (`BOBINE_POTATR_PARITY=1`) reproduces the torch reference on chem-olive p5
  with byte-exact HTML (21 cells), caption, and grid — box drift 0.054px.
  No routing yet — behavior unchanged.
- **POTATR P0: model slot + preprocess (opt-in).** New `src/rapid_potatr.rs`
  (`POTATR_REPO`/`REV=e7f1ce67…` — `opticsWolf/potatr-onnx`, `download_potatr`,
  `Potatr::load`/`forward`, exact eval-preprocess replication with
  `PotatrGeometry`); `OnnxEngine` lazy `potatr` slot + `set_potatr_model` +
  CPU-pinned providers; `TableBackend::{Slanet,Potatr,Auto}` (default
  `Slanet`) + thresholds + `potatr_ort_providers` in config, Python
  bindings, and `tests/test_potatr.rs` preprocess parity vs the reference
  transform (max|d| 0.0175 ≤ 0.03). No routing yet — behavior unchanged.

The 0.7.5 development line (TexTeller fp32 default, variant matrix)
was never tagged; it ships here together with the serving-stack
renewal (PP-OCRv5, PP-DocLayout_plus-L, first-party mirrors), then the
0.7.5 line:

- **fp16 parity gate.** New `tests/test_tex_teller_parity.rs` (ignored
  by default, `BOBINE_TEX_PARITY=1`): loads fp32 + fp16 from the unified
  repo and asserts raw-decode fp16==fp32 parity >= 27/30 over the labeled
  eval set. Measured 28/30 CPU, matching the documented matrix.
- **Bench harness precision tiers.** `tests/test_bench_ocr.rs` takes
  `BOBINE_BENCH_QUANT=fp32|int8|fp16` (outputs namespaced to
  `target/bench_ocr/<quant>/`); int8-vs-fp32 over the 196 ikat displays:
  195/196 identical outcomes, both tiers starved equally by the CID
  text-layer corruption (withheld per standing rule).
- **PP-OCRv5 server tier evaluated and rejected.** 88.1 + 84.5 MB
  (8x mobile), 3.1x slower (6.95 vs 2.23 s CPU on solitons p.0),
  quality at parity (40/178 differing line-slots, wins split both
  ways). Not mirrored; mobile pair stands.
- **Layout upgraded to PP-DocLayout_plus-L.** New first-party serving
  repo `opticsWolf/pp-doclayout-plus-l-onnx` (RT-DETR-L, 20 classes,
  Apache-2.0, byte-identical to the official PaddlePaddle export).
  `RapidLayout` detects the backend from the input signature (YOLO path
  kept for custom models; DETR path: direct 800x800 resize, /255,
  three inputs, `[class,score,x0,y0,x1,y1]` in original coords,
  threshold 0.5). The 20-class taxonomy maps onto the existing
  substring routing (`doc_title`/`paragraph_title`→headings,
  `formula`→math, `chart`/`seal`→figure crops); econ-tax p.0:
  13 overlapping YOLO boxes → 11 tight DETR regions, 477ms → 297ms
  CPU. Supersedes `opticsWolf/doclayout-yolo-onnx` (YOLO-lineage
  review closed by replacement).
- **OCR upgraded to PP-OCRv5.** New first-party serving repo
  `opticsWolf/rapidocr-ppocrv5-onnx` (det + rec + `ppocrv5_dict.txt`,
  Apache-2.0, byte-identical to the official PaddlePaddle exports).
  The rec export carries no charset metadata, so the dict travels with
  the weights (18,383 lines → 18,385 classes via blank+space
  alignment); `RapidOcr::load` takes an optional dict path, and the det
  output lookup is generation-robust (`sigmoid*` else first output).
  Formula fixture: v4 `RN/y` → v5 `x2/y2` with higher confidences.
  Supersedes `opticsWolf/rapidocr-onnx` (PP-OCRv4, still on the Hub).

- **TexTeller now defaults to fp32.** `ModelOpts::default()` and the Python
  bindings select `ModelQuantization::Fp32` on both CPU and CUDA. int8 is now
  the opt-in CPU speed tier (≈1.9× faster, occasional decode drift) and fp16
  the opt-in CUDA tier (≈1.2× faster, 29/30 exact parity). A warning now
  fires for fp16 without a CUDA provider, mirroring the existing int8+CUDA
  warning.
- **TexTeller fp16 decode fixed.** The fp16 merged decoder hoists its
  entry Casts outside the `If`, so ONNX Runtime requires every
  `past_key_values.*` input even on the prefill step. The KV loop used to
  omit them (fp32/int8 tolerate that) and failed with `Missing Input:
  past_key_values.0.decoder.key`. Prefill now feeds empty
  `[1,16,0,64]` caches — valid for all three merged exports and ignored
  by the no-past branch. fp16 reproduces the fp32 LaTeX on the reference
  fixture.
- **TexTeller variant benchmark.** `bench_texteller` now covers
  fp32 / fp16 / q8 / int8 (`--all`), can run the matrix in one process,
  and scores predictions against a labeled eval set (`--eval`). The set
  is built by the new `gen_texteller_eval` example from the ikat
  ground-truth displays rendered with `pdflatex` (30 formulas, exact GT).
  q8 stays benchmark-only: the serving surface still has no q8
  constructor, and the repo's parity gate continues to reject it.
- **Variant matrix measured** (30 labeled formulas, CPU + CUDA). fp16
  matches fp32 on 28/30 CPU and 29/30 CUDA, differing only in `\,`
  placement. int8 matches on 10/30 — mostly stylistic drift, but one
  formula collapses — and is 1.9× faster than fp32 on CPU, 1.8× slower on
  CUDA. q8 matches on 4/30 and degenerates into a 2318-character
  repetition loop on one formula. int8 output also varies by provider
  (15/30 identical across CPU and CUDA).

## 0.7.4 — 2026-10-31

- `embroider` 0.3.3 → 0.12.0 (nine minors, all new model slots;
  zero source changes — our six call sites are API-stable).
- Converter weights pinned: every live weight (TexTeller fp32/int8,
  RapidLayout, RapidOCR det/rec, SLANet-plus) carries a `*_REV` hub SHA
  next to its repo constant; probe and download both resolve the pin.
  Download arm delegated to `embroider::fetch_repo_file`.
- TexTeller fp32 + int8 → first-party unified serving repo
  `opticsWolf/texteller3-onnx` (both upstreams proven weight-identical;
  int8 byte-verified sha256 against the former Ji-Ha blobs). The unified
  repo also builds the `*_fp16` pair the upstreams lack, so
  `ModelPrecision::Fp16` filenames resolve (numerics gate open — the
  repo's own parity table has fp16 exact 3/3 on its sample; bobine-side
  measurement deferred to the next release, as is the int8-vs-fp32
  parity gate over the GT displays).
- Bench harness saves `runtime.json` (machine inventory) next to
  `report.md`/`mismatches.md`. New ignored guard test
  `unified_repo_fp32_loads` (download + session build).
- q8 deliberately not adopted: fails the repo's parity gate.

## 0.7.3 — 2026-10-29

- `office_oxide` 0.1.10 → 0.1.16 (read-path fidelity + resource-bound
  hardening upstream). One source-compat fix (`xlsx::Cell.formula` is a
  method now) plus new `Option` IR fields on struct literals. Office
  output strictly improved — blank-line structure, correct ordered-list
  numbering, footnote/caption text populated, deck bullets recovered,
  xlsx formulas emitted (goldens regenerated and reviewed hunk-by-hunk).
  Also fixed en route: `chem_olive_golden_stable` normalized CRLF
  checkouts (pre-existing autocrlf failure, blob is LF-only).

## 0.7.2 — 2026-10-29

- Full wheel matrix (packaging only, no code changes): CPython
  3.10–3.14 × {manylinux x86_64 + aarch64, windows x64, macOS arm64}
  (20 wheels + sdist). 0.7.1 shipped one wheel per platform, forcing
  sdist builds on 3.10/3.11/3.13. Deliberate skips, documented in
  `.github/workflows/release.yml`: macOS x86_64 (no Intel runners),
  musllinux (action runs container setup on the host — proven CI
  failure, sdist fallback stands), cp39 and older. `requires-python`
  floor raised 3.9 → 3.10 (3.9 EOL Oct 2025).

## 0.7.1 — 2026-10-28

- Deferred media trio (proposal_media_tables): `ImageMode::{Link,
  EmbedBase64}` + `max_embed_bytes` cap (default 256 KiB, MIME-sniffed
  data URIs; over-cap figures stay links) threaded through all three
  figure paths (ONNX branch, crop path, fast-path interleave + gallery
  with embed-aware dedup); `preserve_layout` fast-path mode (strict
  visual order, no heading/table merging); side-by-side caption fix
  (vertical-overlap gate was dead code — now co-extent + small-gap
  checked first, unit-pinned). Mirrored in Python
  (`ImageMode`, `image_mode`, `max_embed_bytes`, `preserve_layout`).
- P-D OCR benchmark harness: `tests/test_bench_ocr.rs` (`#[ignore]`-gated,
  Always mode, order alignment, normalized exact match, `report.md` +
  `mismatches.md`, rescore mode) — accuracy table WITHHELD: the ikat
  corpus (PLOS ONE CID fonts) renders glyph-corrupted under pdf_oxide
  0.3.78, so Always-mode OCR inherits the corruption (analysis +
  solitons counter-proof in `docs/benchmarks.md`). Also fixed en
  route: RapidOCR `rec_input` normalization now `(x/255-0.5)/0.5` per
  the PP-OCRv4 spec. GPU path validated (RTX 3090, ORT 1.28.1
  cuda13 + cuDNN 9.24).

## 0.7.0 — 2026-10-28

- JATS input adapter (proposal P-B): `HybridConverter::convert_jats` +
  `JatsDocument { md_path, title, n_formulas, n_figures, n_tables }` —
  publisher full-text XML to GFM via `mml.rs` (inline `$…$` fused with
  `merge_math`, display `$$tex \tag{N}$$`), real JATS tables, figures
  as `![alt](href)` (remote URLs preserved), sections as headings.
  No ONNX needed; `.xml`/`.jats` now route to it in `convert()`.
  Python: `bobine.convert_jats` + `converter.convert_jats` +
  `JatsDocument` + stubs.
- `mml.rs` (proposal P-A, 0.7.0-alpha): verbatim MathML→LaTeX port with
  692-fixture byte-parity gate vs the shimmed Python reference.

## 0.6.1 — 2026-10-28

- Post-OCR LaTeX sanitizer (proposal P-C): `sanitize_latex` repair pass
  over TexTeller output at all three OCR call sites (hybrid refinement,
  whole-region fallback, surgical splice) — command splitting (`\inL` →
  `\in L`, longest-known-prefix so `\infty}` is never shredded),
  unclosed-fence fixup (`\left` imbalance → `\right.`), same-level
  script separation (`x^a^b` → `x^a{}^b`), brace-balance hard-fail back
  to raw text. Gated by new `text.sanitize_ocr` (default true, mirrored
  in `ConverterConfig(..., sanitize_ocr=...)` + stubs). New `sanitize`
  module; `mml.rs` (P-A) will reuse `split_cmds` directly.

## 0.6.0 — 2026-10-06

- Hub-cache alignment (cache-alignment plan Phase 2): converter models
  fetch through the standard HuggingFace hub cache in cache-mode — no
  more `local_dir` side-copies into `<output>/.cache`. `cache_dir`
  parameters now mean the **hub-cache root** (override); `ingest_document`
  takes an optional `cache_dir` (`None` = env-resolved standard cache),
  so okfgraph's default temp-dir ingest downloads once per machine
  instead of per document. The first fetch after upgrading re-downloads
  once (the old flat layout is not reused); repeats never re-download
  (blob reuse after a cheap HEAD).
- `OnnxEngine::model_status()` — one `embroider::CacheReport` per family
  (TexTeller variant, layout, OCR det+rec, SLANet-plus) via embroider's
  shared `cache_info_files` (floor now `embroider>=0.3.3,<0.4`);
  `ensure_models` logs the per-family cached/missing preflight. Python:
  `bobine.model_status(cache_dir=None)` with the same dict keys as
  okfgraph's `model_info`.
- Removed `rapid_table::slanet_plus_dest` (the flat destination no longer
  exists) and the `texteller_int8/` subdir (the int8 repo's own hub
  folder isolates variants). Fixed a stale doc: the default formula
  quantization is `Int8` (was documented as `Fp32`).

## 0.5.13 — 2026-10-03

- ONNX plumbing on `embroider >=0.3, <0.4` (same floor as okfgraph;
  policy API unchanged, full suite green against 0.3.1).
- Docs: implementation plans removed (superseded), README restructured
  with Performance overview, embroider ownership boundary documented.

## 0.5.12

- ONNX plumbing on `embroider 0.2` (`SessionPolicy`, `apply_providers`,
  EP-availability CUDA probe; plan-onnx-only Phase 2).
- ONNX Runtime extras pinned to `==1.29.0`, the single binary shared with
  okfgraph (`cpu` XOR `gpu`; plan-onnx-only Phase 3).
- Engine startup logs the shared-runtime report (resolved dylib, CUDA
  usability) via `embroider::report()`.
- Vision slots run the untuned `ort_defaults()` policy — pinned by the
  `vision_slots_never_use_text_policy` test; shared `parse_owner_name`
  validation for HF fetches (plan-onnx-only Phase 4).
- No conversion changes: golden outputs byte-identical to 0.5.11.
