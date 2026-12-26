# bobine
### Standalone PDF / Office / text → Markdown ingestion engine — a pure-Rust core with Python bindings.

[![Crates.io](https://img.shields.io/crates/v/bobine)](https://crates.io/crates/bobine)
[![docs.rs](https://img.shields.io/docsrs/bobine)](https://docs.rs/bobine)
[![PyPI](https://img.shields.io/pypi/v/bobine)](https://pypi.org/project/bobine/)
[![Python](https://img.shields.io/badge/python-3.10+-blue?logo=python&logoColor=white)](https://pypi.org/project/bobine/)
[![Rust](https://img.shields.io/badge/rust-1.88%2B-orange?logo=rust)](https://www.rust-lang.org)
[![onnxruntime](https://img.shields.io/badge/onnxruntime-%E2%89%A51.28-blue)](https://onnxruntime.ai)
[![CI](https://github.com/opticsWolf/bobine/actions/workflows/ci.yml/badge.svg)](https://github.com/opticsWolf/bobine/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0_OR_MIT-green)](https://github.com/opticsWolf/bobine/blob/main/LICENSE)
[![Website](https://img.shields.io/badge/website-bobine-blue)](https://opticswolf.github.io/bobine/)

## Contents

- [Why bobine?](#why-bobine)
- [Installation](#installation) · [Runtime: ONNX Runtime](#runtime-onnx-runtime)
- [Quick start](#quick-start-python) (Python · Rust)
- [Routing modes](#routing-modes) · [Figure extraction (0.13.1)](#figure-extraction-0131)
- [Performance](#performance) (CPU vs CUDA vs quantization) · [0.13 OCR model](#013-ocr-model) · [0.12 model-path performance](#012-model-path-performance)
- [Formula OCR](#formula-ocr) · [OCR batching](#ocr-batching)
- [Office documents](#office-documents) · [Output contract](#output-contract)
- [Format detection](#format-detection)
- [Document IR (0.11.0)](#document-ir-0110) · [Exporters (0.11.0)](#exporters-0110) · [CLI](#cli-optional-cli-feature)
- [Module layout](#module-layout) · [Testing](#testing)
- [Docs](#docs) · [License](#license)

## What it is

Runs on a single `onnxruntime` shared library with no CUDA-version
coupling: `pdf_oxide` for fast native PDF text extraction, ONNX models
(TexTeller formula OCR, PP-DocLayout_plus-L layout analysis, PP-OCRv6
det+rec) for the heavy passes.

**No torch, no optimum, no opencv** — not even on the Python side.

Dual-licensed under the terms of either the MIT License or the Apache License,
Version 2.0 — you may choose either (see [LICENSE](https://github.com/opticsWolf/bobine/blob/main/LICENSE)).

## Why bobine?

The ingestion pipeline was originally entangled with the knowledge-graph
project it served (`OKFgraph`). This crate moves conversion into its own
package so any consumer — a graph, a CLI, an MCP server, a batch tool — can
reuse it without importing a database stack.

The v0.3.0 rewrite ports the whole pipeline to Rust: same routing
heuristics and output contract as the proven Python implementation
(preserved under [`legacy/`](https://github.com/opticsWolf/bobine/tree/main/legacy)),
with native speed and no Python ML dependencies.

## Installation

```bash
# Python package (wheels: CPython 3.10–3.14; manylinux x86_64, windows x64,
# macOS arm64 — no Rust toolchain needed for these; arm64 Linux uses the
# sdist and needs a Rust toolchain)
pip install bobine

# Rust library (crates.io, no Python involved)
cargo add bobine

# ...or build from source (repo root)
pip install maturin && maturin develop --release
```

## Runtime: ONNX Runtime

The heavy passes need an ONNX Runtime library — or nothing at all
(Office/text/fast-path PDF work needs no models):

```bash
pip install bobine[cpu]   # adds onnxruntime == 1.31.1 (CPU)
# or: pip install bobine[gpu]   # onnxruntime-gpu (self-contained CUDA)
```

### Library discovery

`import bobine` finds the library with embroider's locator — the same one
every embroider model open and okfgraph use — reading the installed
dist's metadata instead of importing `onnxruntime` (importing it would
load a second runtime into the process). An already-set `ORT_DYLIB_PATH`
always wins (e.g. a custom CUDA build), and `bobine.runtime_info()` reports
what was found and who chose it. With no runtime at all the answer is
`dylib=None` and nothing else happens — no probe, no loader call — so the
fast Office/text paths still work and a stale system copy is never touched:

```bash
export ORT_DYLIB_PATH=/path/to/onnxruntime.dll   # e.g. <venv>/Lib/site-packages/onnxruntime/capi/onnxruntime.dll
```

### Version rules

`ort` loads the library dynamically (`load-dynamic`, no CUDA-version
coupling) and refuses runtimes older than 1.28 (`BadVersion`). Since 0.13.2
(embroider 0.17.2), every model open also preflights the library before
`ort` sees it and returns a clear error naming the file, its version, and
the minimum instead of panicking when the runtime is missing or too old.
The extras pin exactly `1.31.1`, the one runtime shared with
okfgraph/embroider (embroider `docs/compat.md`). Never install both
`onnxruntime` and `onnxruntime-gpu` (same module name, they clobber each
other).

## Quick start (Python)

```python
import bobine

conv = bobine.HybridConverter(
    bobine.ConverterConfig(routing_mode=bobine.RoutingMode.Surgical),
    cache_dir="~/.cache/bobine",       # hub-cache root (models shared machine-wide)
)

md = conv.convert_pdf("paper.pdf", work_dir="/tmp/out")
latex = conv.recognize_formula("crop.png")          # r"\frac{1}{2}"

# Markdown and the run's report in one call (0.11): "markdown" beside every
# key last_report() returns — status, page counters, issues, stage timings.
out = conv.convert_document("paper.pdf", work_dir="/tmp/out")
if out["status"] != "success":
    log(out["status"], out["issues"])
md = out["markdown"]

# Many documents on one converter (0.9): the ONNX sessions stay warm.
for pdf in ["a.pdf", "b.pdf", "c.pdf"]:
    doc = conv.ingest_document(pdf, "/tmp/out/" + pdf[:-4])   # .md_path, .page_count
conv.close()                    # or: with bobine.HybridConverter(...) as conv:

# Out of process, one converter per settings key stays warm:
#   python -m bobine.serve --port 8757 --idle-seconds 300

# one-shot helper
md = bobine.convert_to_markdown(
    "paper.pdf", bobine.ConverterConfig(), work_dir="/tmp/out",
    cache_dir="~/.cache/bobine",
)

# Text documents need no models at all
md = conv.convert("notes.txt", work_dir="/tmp/out")
# Binary files under text-ish extensions fail fast (v0.5.11+):
# UnsupportedFormat("binary file, not text: …") instead of a raw
# "invalid UTF-8" I/O error — content-sniffed, extension-agnostic.
```

### Routing modes

`HybridConverter` routes pages through four modes:

| Mode      | Behaviour                                                                 | Models loaded |
|-----------|---------------------------------------------------------------------------|---------------|
| `Never`   | Fast path only (pdf_oxide). No ONNX models loaded.                        | none |
| `Auto` *(default)* | Heuristics per page → full ONNX layout + OCR on flagged pages.   | TexTeller + layout + OCR (table lazy) |
| `Surgical`| Formula crops via TexTeller only; full pipeline just for scans.           | TexTeller only |
| `Always`  | Every page through the full ONNX layout + OCR pipeline; on born-digital pages, formula regions are refined against text-layer math boxes (v0.4.8) and output matches `Surgical`. | TexTeller + layout + OCR (table lazy) |

RapidLayout and RapidOCR weights also auto-download from HuggingFace on
first use (PP-DocLayout_plus-L ~130 MB, PP-OCRv6 small det+rec+dict
~31 MB; medium tier ~139 MB opt-in via `ocr_model_tier`); explicit local
paths can override them. Missing/broken heavy models degrade gracefully to
the fast path per page — a conversion never fails because of them.

### Figure extraction (0.13.1)

- Embedded bitmap asset boxes are converted from PDF bottom-up points to
  top-down points once at asset construction, and image interleaving flips
  text-layer characters before matching anchor lines and captions. Bitmaps
  now stay next to their own caption instead of landing above the wrong line
  or replacing a mirrored-height figure in `Always` (issue #2).
- On the `Auto` fast path, when `extract_images` is enabled, bobine reads
  vector drawing subpaths via `PdfSource::drawings`, clusters nearby paths
  (filtering page backgrounds, isolated rules, and table grids), crops
  clusters attached to figure captions from a single page render, and
  interleaves them alongside embedded bitmaps as `p{page}/fig{k}.png`
  (issue #3). `PdfSource::drawings` defaults to empty for custom sources.
- When a page has figure captions or substantial non-table vector drawings
  (≥15 primitives) but emits no picture, the run records an
  `IssueKind::MissingFigure` (`"missing_figure"`) page issue and finishes as
  `partial_success` instead of silently dropping figures. `extract_images =
  false` disables image extraction and suppresses this warning.
- `min_figure_area_pts` applies consistently to embedded images, vector
  figure clusters, and gallery sources (which previously used a fixed 100).

Converter models live in the standard HuggingFace hub cache (0.6.0+):
`cache_dir` is the hub-cache root — an override of the env-resolved
default, shared machine-wide, never a per-output sidecar. The first
fetch after upgrading downloads once; repeats reuse the blob (a cached
file costs zero network, logged as "using cached").
`bobine.model_status(cache_dir=None)` reports per-family status offline
(same dict keys as okfgraph's `model_info`); `ingest_document` accepts
an optional `cache_dir` (`None` = standard cache).

## Quick start (Rust)

```rust
use bobine::{ConverterConfig, HybridConverter, ProgressHooks, RenderOpts, RoutingMode};

// Config groups are `#[non_exhaustive]` (0.11): build them with the `with_*`
// setters. Fields stay `pub`, so direct mutation works too.
let mut config = ConverterConfig::default()
    .with_routing_mode(RoutingMode::Surgical)
    .with_render(RenderOpts::default().with_extract_images(false));
config.text.promote_title = false;

let mut conv = HybridConverter::new(config, std::path::Path::new("~/.cache/bobine"));

// Optional phase progress: (phase, event) around reading the source, the
// page loop, model loading and assembly — see `Phase` for the contract.
let hooks = ProgressHooks::default().with_on_phase(|phase, event| {
    eprintln!("{} {}", phase.as_str(), event.as_str());
});

// Markdown and the run's report in one call (0.11). `out.report` is the same
// value `conv.last_report()` gives afterwards.
let out = conv.convert_document(
    std::path::Path::new("paper.pdf"),
    std::path::Path::new("/tmp/out"),
    &hooks,
)?;
println!("{} pages, {:?}", out.report.pages_done, out.report.status);
let md = out.markdown;
```

### Device and precision

`ConverterConfig` takes the stack-wide vocabulary — `device="auto|cpu|cuda"`
and `precision="auto|fp32|fp16|int8"`, the same words embroider and
okfgraph accept (`bobine.DEVICES` / `bobine.PRECISIONS` list them).
`auto` keeps each slot's measured policy; `cuda` puts every pass on the
GPU, including the table slots that are CPU-pinned by default.
`conv.describe()` (Python; Rust `HybridConverter::runtime_report()`) reports
the resolved plan per pass.

`document_timeout_secs` (Rust `RuntimeOpts::with_document_timeout_secs`,
Python `ConverterConfig(document_timeout_secs=...)`) caps one PDF run: once it
has passed, the run stops at the next page boundary and reports
`partial_success` with a `timeout` issue. `None` is the default (no limit);
office documents, JATS and text convert in one step and are never interrupted.

## Format detection

One decision picks the parser: `bobine::InputFormat` (Python:
`bobine.detect_format(path)`), shared by `convert()`, `is_supported()`, the
ingest pipeline and `convert_bytes()`. Content first, extension as the
tie-breaker: a file that opens with `%PDF-` is a PDF whatever it is
called; a ZIP is `.docx` / `.xlsx` / `.pptx` and an OLE2 compound file is
`.doc` / `.xls` / `.ppt`; `.xml` / `.jats` is JATS when the root element is
`<article>`; everything else is read as UTF-8 text unless it is binary, which
is refused with `UnsupportedFormat` instead of an "invalid UTF-8" I/O error.
Unknown text keeps converting — a `.rs`, `.csv`, `.json` or `.html` file, or a
file with no extension, is `Text`. A `.pdf` whose magic is missing keeps the
PDF route so the backend can report its own parse error.

`bobine::InputFormat` also feeds `HybridConverter::convert_bytes(name, bytes,
work_dir, hooks)` for input that arrives in memory: JATS and text convert from
bytes today, every other format asks for a path.

## Module layout

```
src/
├── lib.rs            crate root & re-exports
├── config.rs         ConverterConfig · RoutingMode · Device/Precision · runtime_plan
├── engine.rs         OnnxEngine (lazy model manager: TexTeller/Layout/OCR/Table/POTATR + OCR cache)
├── converter.rs      HybridConverter (core PDF/Office pipeline + binary-sniffed text fallback)
├── format.rs         InputFormat — magic/ZIP/OLE2/JATS detection, the one dispatch decision
├── report.rs         RunStatus · IssueKind · Stage · StageTiming · ConversionReport · ConvertedOutput
├── ir.rs             ConvertedIr · Node · NodeId · Item · Provenance · BBox · PageRender
├── export/           Exporters over the IR: markdown.rs (byte-exact renderer), json.rs (bobine-ir envelope), chunks.rs
├── cli.rs            Optional `bobine convert` binary (feature `cli`)
├── tex_teller.rs     TexTeller ONNX — ViT encoder → RoBERTa decoder
├── rapid_layout.rs   PP-DocLayout_plus-L page layout analysis (RT-DETR)
├── rapid_ocr.rs      PaddleOCR det + rec (DBNet / CRNN, CTC decode)
├── rapid_table.rs    SLANet-plus table-structure recognition (default backend)
├── rapid_potatr.rs   POTATR page-table recognition (opt-in `table_backend`)
├── render_gate.rs    Render-health gate (Option C: OCR↔layer agreement, version-scoped to pdf_oxide < 0.3.79)
├── sanitize.rs       Post-OCR LaTeX repair (split_cmds, fence fixup, script split)
├── mml.rs            MathML → LaTeX (verbatim port, fixture-parity gated)
├── math_source.rs    Tagged formula spans, source provenance and warnings
├── pdf_math_raw.rs   Bounded raw-object lookup for formula /AF and attributes
├── math_render.rs    Optional KaTeX validation / HTML and MathML export
├── input_limits.rs   Shared 256 MiB source-file limit
├── jats.rs           JATS XML → GFM (formulas/tables/figures, no ONNX needed)
├── pdf_source.rs     PdfSource trait — page text without a real PDF file
├── tables.rs         HTML table → GFM pipe-table converter
├── excel.rs          Excel workbooks → per-sheet csv/json/md
├── office_images.rs  Office picture staging (IR walk + package fallback)
├── assets.rs         okf-asset:// staging store
├── documents.rs      ConvertedDocument + frontmatter
├── runtime.rs        ONNX Runtime discovery (embroider's locator, once per process) + execution_providers() probe
├── hub_cache.rs      Pinned HuggingFace hub-cache fetch/cache probe (embroider shared surface)
├── pipeline.rs       ingest_document / ingest_with_converter (warm) / convert_directory
├── progress.rs       Phase / PhaseEvent — the (phase, event) progress contract
├── error.rs          BobineError
└── py_bindings.rs    PyO3 surface (behind the extension-module feature)
python/bobine/        Python shim + type stubs + serve.py (import bobine / python -m bobine.serve)
legacy/               frozen pure-Python bobine v0.2.0 (reference implementation)
```

## Performance

Reference box: RTX 3090, ORT 1.28.1 (benches predate the 1.31.1 pin —
ratios, not absolutes, are the takeaway). Full tables, fixtures, and
repro commands in
[docs/benchmarks.md](https://github.com/opticsWolf/bobine/blob/main/docs/benchmarks.md).

| Workload | CPU | CUDA (RTX 3090) | Routing |
|---|---|---|---|
| Layout (PP-DocLayout_plus-L, 1024²) | 320 ms | **44.6 ms (~7.2×)** | CUDA auto-enabled |
| OCR det+rec (PP-OCRv5 baseline, 1024²) | 143 ms | **38.0 ms (~3.8×)** | CUDA auto-enabled |
| OCR 47-line page (batched) | 0.79 s | **0.32 s (6.3× vs per-line)** | CUDA + chunked rec |
| Table (SLANet-plus, 700×400) | **28.8 ms** | 49 ms (0.6× — slower) | Pinned to CPU |
| Table (SLANet-plus, 1024²) | **133 ms** | 893 ms (0.15× — much slower) | Pinned to CPU |
| TexTeller fp32 + KV-cache | 1.00 s | **0.42 s (2.4×)** | Default (CPU + CUDA) |
| TexTeller fp16 | 2.96 s | 0.53 s | CUDA alternative |
| TexTeller int8 | **0.54 s** | 1.07 s (0.5× — slower) | CPU alternative |

Takeaways:

- **CUDA wins big on layout + OCR** (7.2× / 3.8×) — auto-enabled, zero config.
- **Tables stay on CPU by design** — SLANet fragments across devices (2–9× slower on CUDA).
- **Quantization is hardware-dependent**: fp32 is the default on both CPU and
  CUDA. On CPU, int8 is the speed alternative — 1.9× faster than fp32 at a
  quarter of the weights (~303 MB vs ~1.19 GB), but it decodes differently on
  some formulas. On CUDA, fp16 is the alternative — half the weights, 1.2×
  faster, and 29/30 exact parity with fp32. int8 + CUDA is 1.8× slower
  (dequant/memcpy overhead) and warned against.
- **Batching is provider-gated**: chunked rec is 6.3× faster on CUDA but was measured 4.8× *slower* on CPU — CPU sessions keep the exact single-line path (byte-identical tensors).
- The OCR rows above are the 0.12 PP-OCRv5 mobile baseline. The 0.13 default
  is PP-OCRv6 small (medium opt-in via `ocr_model_tier`); see
  [docs/plan_0.13_ppocrv6.md](docs/plan_0.13_ppocrv6.md) for the model
  inventory and verification notes.

### 0.13 OCR model

0.13.0 switches the default OCR stack to **PP-OCRv6 small** from the
first-party mirror
[`opticsWolf/rapidocr-ppocrv6-onnx`](https://huggingface.co/opticsWolf/rapidocr-ppocrv6-onnx)
at pinned revision `e6d613f639d843527101f570972931704baf07ea`
(byte-identical official PaddlePaddle ONNX files + extracted dictionaries):

- **small** (default): 7.7M params, ~31 MB, 18,708-char dictionary / 18,710
  CTC classes. **medium** (opt-in): 34.5M params, ~139 MB, same dictionary,
  selected with `ocr_model_tier=OcrModelTier.Medium` (Rust/Python). The mirror
  also carries tiny's 6,904-char dictionary but tiny is not exposed as a tier.
- BGR preprocessing, PP-OCRv6 DB thresholds (`0.2 / 0.45 / 1.4`, max 3000
  candidates), and the CTC-only v6 inference output (`fetch_name_0`) are
  handled by `rapid_ocr.rs`; local metadata-less models can use
  `OnnxEngine::set_ocr_models_with_dict`.
- Warm `scanned_page` Auto + Surgical goldens match in 8.96 s CPU (0.12 v5
  pair: 8.60 s), with the v5 misread `× squared` fixed to `x squared`;
  the `2608.05540` Auto golden also recovers the figure axis label
  `-- 1st Order 10-6 10-2 Time step τ` (202 s cold CPU run).
- Medium was smoke-tested end-to-end on `scanned_page`; the model mirror
  includes all three official ONNX tiers for future use.

### 0.12 model-path performance

Single-run CPU timings on the 5-page `2608.05540` fixture (ORT 1.28.1, same
config as the model goldens; models + conversion included):

| Mode | 0.10.4 baseline | 0.12.0 |
|---|---:|---:|
| Surgical | 994 s | **~203 s** |
| Auto | 385 s | **~199 s** |

- Surgical and refined TexTeller crops use area-scaled decode budgets
  (48–192 tokens), early repetition-loop rejection, plausibility gating and
  in-memory crops instead of per-crop PNG round-trips.
- Decoder KV-cache `present.*` `DynValue` handles are chained directly into
  the next step's `past_key_values.*` inputs rather than copied through host
  arrays every token.
- OCR runs one page-level detection + recognition pass per rendered page;
  overlapping regions claim recognized lines once by geometry, and scanned
  tables reuse the same page lines in crop-local coordinates.
- `OnnxEngine::ocr_lines` has a bounded content-hash LRU cache
  (`ocr_cache_max_entries=32`, `ocr_cache_max_bytes=8 MiB`; set entries `0`
  to disable), keyed by image content plus OCR language/model paths.
- TensorRT joins embroider's CUDA/ROCm/DirectML/OpenVINO/CoreML provider map;
  non-registerable accelerators log and fall back to CPU.
  `bobine::runtime::execution_providers()` probes the loaded runtime.

Full numbers and deliberate golden changes are in
[docs/benchmarks.md](https://github.com/opticsWolf/bobine/blob/main/docs/benchmarks.md)
and [CHANGELOG.md](https://github.com/opticsWolf/bobine/blob/main/CHANGELOG.md).

## Formula OCR

Formulas are recognized by **TexTeller** (80M training pairs), decoded with
KV-cache over a ViT encoder → RoBERTa decoder ONNX graph — roughly 5× faster
per crop than the RapidLaTeXOCR backend used by the legacy Python package,
with markedly better accuracy.

### Model choice

By default bobine downloads the fp32 pair (~1.19 GB total, HF
`opticsWolf/texteller3-onnx`, pinned revision) into the converter's cache dir
on first use. Two opt-ins:

- `model_quantization=ModelQuantization::Int8` — dynamic-int8 pair (~303 MB).
  The fastest CPU option, at the cost of occasional decode drift.
- `model_precision=ModelPrecision::Fp16` — half-precision pair (~598 MB).
  The fastest CUDA option; numerically equivalent to fp32.

Preprocessing matches upstream TexTeller exactly, including its
normalize-before-pad order (v0.4.4 fixed black pad fill, which measurably
degraded recognition).

Quantization is not free. On the 30-formula ikat eval set, int8 matches fp32
exactly on 10/30 (mean similarity 0.83); fp16 matches on 28–29/30
(0.998–1.000, differing only in thin-space placement). int8 drift is mostly
stylistic, but a small number of formulas decode differently, and its output
also varies by execution provider. Measured on that set, int8 is 1.9× faster
than fp32 on CPU, while fp16 is 1.2× faster on CUDA. See
[docs/benchmarks.md](docs/benchmarks.md) for the full matrix.

### GPU

On NVIDIA GPUs, point `ORT_DYLIB_PATH` at a GPU onnxruntime build —
v0.4.9+ auto-enables CUDA for the layout and OCR slots when the loaded
library exposes a usable CUDA execution provider (EP-availability probe,
shared embroider crate since v0.5.10).

Zero config needed; explicit per-slot overrides: `layout_ort_providers`,
`ocr_ort_providers`, `table_ort_providers`, `encoder_ort_providers`,
`decoder_ort_providers`. Provider lists accept `cuda`, `tensorrt`/`trt`,
`rocm`, `directml`, `openvino`, `coreml` and `cpu`; non-CUDA accelerators
are opt-in and fall back to CPU if the loaded ONNX Runtime library cannot
register them. `bobine::runtime::execution_providers()` reports what the
loaded runtime supports. To also run fp32 formula decode on the GPU, set
`ort_providers=["CUDAExecutionProvider", "CPUExecutionProvider"]` (the
default); for the CUDA speed tier add `model_precision=ModelPrecision::Fp16`.
Int8 + CUDA is discouraged and warned against; so is fp16 without CUDA.

### Formula regions

Formula regions come from the PDF text layer (TeX math fonts such as
`cmmi`/`cmsy`/`cmex`, plus unicode math codepoints), merged **line-aware** so
multi-line display equations become one crop while separate equations,
columns and prose stay apart. For text-layer-hostile PDFs (Word/InDesign/OCR
output without math fonts), set `formula_layout_fallback=True` to ask the
layout model for equation regions instead (off by default).

Tagged PDFs can provide formula MathML through the structure tree or an
associated MathML file (`/AF`). Bobine converts these sources to LaTeX,
places them by page position, and suppresses only overlapping formula OCR
candidates. `/Alt` remains descriptive text, not formula input. The latest
conversion's source counts and warnings are available from
`HybridConverter.math_source_report()`; `last_report()` says how the latest
run went (`success`, `partial_success` or `cancelled`, pages per routing path,
a per-page issue for every ONNX fallback, image-extraction failure,
unreadable tagged math or document timeout, and per-stage timings for the page
stages that ran), and `gate_stats()` gives the render-gate counters. Rust
callers who want Markdown, report and IR at once use `convert_document(...)`
(`ConvertedOutput { markdown, report, ir }`; Python `convert_document` returns
the report plus the selected outputs as one dict); `last_report()` stays the way
to ask again afterwards.
All of them describe the most recent run only. KaTeX validation is enabled in the
published Python wheels; it is opt-in for Rust builds with `math-validate`.
Rust callers can opt into `math-export` and use `render_math_markup` to render
HTML, MathML, or both. The default Rust build includes neither feature.

Bobine rejects path-based input files larger than 256 MiB before parsing.
Embedded document sources have a 16 MiB per-file parsing cap, formula-linked
attachments a 1 MiB per-file cap, and base64 image embedding a 4 MiB cap.
These attachment caps are checked after `pdf_oxide` decodes the streams, so
they do not bound peak decompression memory; there is no aggregate attachment
count or byte cap yet. The HTTP server independently caps request bodies at
256 MiB.

### OCR batching

OCR recognition runs line crops in chunks of 32 on accelerators (6.3x faster
on CUDA, measured) while CPU-only sessions keep the exact single-line path —
provider-gated batching, byte-identical tensors on CPU (v0.4.28, see
[benchmarks](https://github.com/opticsWolf/bobine/blob/main/docs/benchmarks.md)).
Since 0.12.0, text/layout regions share one page-level detection +
recognition pass instead of re-cropping per region, and `ocr_lines` results
are cached in a bounded content-hash LRU (`ocr_cache_max_entries` /
`ocr_cache_max_bytes`). PP-OCRv6 (0.13) adds BGR preprocessing, v6 DB
thresholds, the v6 18,710-class CTC charset, and the `small` default /
`medium` opt-in tier selector.

## Office documents

`.docx` / `.xlsx` / `.pptx` plus legacy `.doc` / `.xls` / `.ppt` convert to
markdown via `office_oxide` (`HybridConverter::convert_office(path)` or the
`convert()` dispatcher — no models needed). Excel workbooks additionally export per-sheet
csv/json (`convert_excel`, `<stem>.<sheet>.csv` + `<stem>.json` siblings).
Embedded pictures stage into `<work_dir>/assets/office/` and rewrite to staged
files, promoted to `okf-asset://` by `ingest_document` — see §12 of the
[architecture doc](https://github.com/opticsWolf/bobine/blob/main/docs/architecture.md).
PPTX pictures stay with the slide content they belong to; unreferenced images
are gallery-appended when extraction is enabled.

## Structured sources (JATS)

Publisher full-text XML (`.xml` / `.jats` whose root element is `<article>`)
routes to `convert_jats` (no ONNX needed): presentation MathML → LaTeX via
`mml.rs` (fused `$…$` inline, `$$tex \tag{N}$$` display), real JATS tables →
GFM pipes, figures as `![alt](href)` with remote URLs preserved, sections as
headings. Returns `JatsDocument { md_path, title, n_formulas, n_figures,
n_tables }`; Python: `bobine.convert_jats` / `converter.convert_jats`. Folder
ingest picks up `.xml` / `.jats` files whose root element is `<article>` and
skips other XML (a non-article `.xml` converts as UTF-8 text through
`convert()`). See the
[proposal](https://github.com/opticsWolf/bobine/blob/main/docs/proposal_jats_mml.md)
for the design notes and fixture history.

## Document IR (0.11.0)

Every conversion builds a structured `ConvertedIr` alongside the Markdown
string. Fast, surgical, attached-JATS and non-PDF routes emit one
`Item::PageText` per page/document; the full-structure path emits typed
`Text` / `Caption` / `Table` / `Formula` / `Picture` nodes with page + bbox
provenance. Rust callers read it from `ConvertedOutput::ir` or
`HybridConverter::last_ir()`, and `bobine::export::markdown::render_markdown`
projects it back to the exact Markdown that `convert*` returns (including page
joins, galleries, embedded-math tail and title promotion). `NodeId`s serialize
as per-kind pointers such as `#/texts/3`, `#/tables/0`; the IR round-trips
through `serde_json`.

```rust
use bobine::{ConverterConfig, HybridConverter, ProgressHooks, render_markdown};

let mut conv = HybridConverter::new(ConverterConfig::default(), std::path::Path::new("/tmp/cache"));
let out = conv.convert_document(
    std::path::Path::new("paper.pdf"),
    std::path::Path::new("/tmp/out"),
    &ProgressHooks::default(),
)?;
assert_eq!(render_markdown(&out.ir), out.markdown);
```

## Exporters (0.11.0)

Three projections of the same IR ship in `bobine::export` (also re-exported
at the crate root):

- **Markdown** — `export::markdown::render_markdown(&ir)` stays the byte-exact
  renderer used by every conversion.
- **JSON** — `export::json::to_json(&ir)` / `to_json_string(&ir, pretty)`
  emit a versioned `bobine-ir` envelope (`schema`, `version`, `ir`) with the
  `#/kind/n` ids; `from_json(&Value)` / `from_json_str(&str)` round-trip it
  and refuse an unknown schema or version. See
  [`docs/ir_json.md`](docs/ir_json.md) for the shape and an example.
- **Chunks** — `export::chunks::to_chunks(&ir, &ChunkOpts::default())`
  returns Markdown chunks (`Chunk { text, heading_path, pages, source }`)
  with ATX heading paths from `Text` nodes and parsed `PageText` blocks
  (ignoring headings inside code fences and `$$` math), provenance pages,
  and contributing `NodeId`s. `ChunkOpts` has `max_chars` (soft target,
  default 2000) and `split_on_headings` (default true), with `with_*`
  setters. Tables, fenced code, `$$` math and single paragraphs are never
  split; oversized blocks become their own chunk; the concatenated chunk
  text preserves every non-whitespace character of the rendered Markdown in
  order.

Python: `convert_document(..., outputs=...)` (method or module function)
selects `"markdown"` (the default when `outputs` is None, keeping the
markdown-only call cheap), `"ir"` (the JSON envelope as a dict) and
`"chunks"` (list of chunk dicts):

```python
out = bobine.convert_document("paper.pdf", "/tmp/out",
                              outputs=("markdown", "ir", "chunks"))
print(out["ir"]["schema"], len(out["chunks"]))
```

### CLI (optional `cli` feature)

```bash
cargo install bobine --features cli
bobine convert paper.pdf --to md,json,chunks -o out/ [--config config.toml]
```

`--to` takes a comma-separated subset of `md`, `json`, `chunks` (default
`md`) and writes `<stem>.md`, `<stem>.json` and `<stem>.chunks.jsonl` (one
chunk JSON object per line) into `-o/--out-dir`. `--config` accepts a
`ConverterConfig` JSON or TOML file (format chosen by extension, else either
is tried). It uses `HybridConverter::convert_document` and the standard hub
cache dir, prints `bobine: status=… pages=… issues=…` to stderr, and exits
non-zero on error and zero on `success` or `partial_success` (documented in
`--help`). The `cli` feature is the only place `clap` (derive) is compiled;
the default crate build and the Python wheel never pull it in.

## Output contract

`convert_pdf` returns one markdown string: inline `$…$` / display `$$…$$`
LaTeX spliced in place, GFM pipe tables, fenced code blocks from monospaced
font runs, embedded images written to `work_dir`, plus an `okf-asset://` staging store
for unreferenced figures. Figure extraction writes embedded images as
`assets/p{page}/img{k}.{ext}` and `Auto`-mode vector figure crops as
`assets/p{page}/fig{k}.png`; pages that appear to contain captioned figures
but emit no picture are reported with a `missing_figure` issue. Office docs
additionally stage pictures into
`<work_dir>/assets/office/`; workbooks yield `<stem>.<sheet>.csv` +
`<stem>.json` siblings. For document-level workflows use
`ingest_document` / `convert_directory`, which return versioned
`ConvertedDocument`s with frontmatter and lint hooks.

## Testing

```bash
cargo test                # 279 lib tests passed / 2 ignored (ORT_DYLIB_PATH required — no dylib = abort)
cargo test --test test_office --test test_excel --test test_golden   # no models needed
cargo test --features cli --test test_cli                           # CLI binary exports
ORT_DYLIB_PATH=... cargo test --test test_converter                 # incl. full-paper AUTO run
maturin develop && python -c "import bobine"   # bindings smoke test
```

Fixtures: trimmed CC BY 4.0 arXiv papers + a generated scanned page +
generated OOXML fixtures — see `tests/fixtures/SOURCES.md` for provenance.

### Bindings tests

`python/tests/` is standard-library `unittest` — no pytest, no models:

```bash
maturin develop
python -m unittest discover -s python/tests
```

88 tests covering the runtime decision (a fresh interpreter keeps
`onnxruntime` out of `sys.modules`), the device/precision vocabulary, the
warm converter's reuse and release, the host's pool and routes, format
detection and `convert_bytes`, `convert_document` outputs and phase hooks,
OCR cache configuration, that `__init__.pyi` still describes the real object,
and that the site's version matches `Cargo.toml`. CI runs it in the linux
wheel job.

## Docs

- [**Quick reference**](https://github.com/opticsWolf/bobine/blob/main/docs/quickref.md) — install, API, config, common tasks
- [**Architecture**](https://github.com/opticsWolf/bobine/blob/main/docs/architecture.md) — modules, data flow, coordinate spaces, model acquisition
- [**IR JSON schema**](https://github.com/opticsWolf/bobine/blob/main/docs/ir_json.md) — `bobine-ir` envelope, fields and example
- [**Benchmarks & test results**](https://github.com/opticsWolf/bobine/blob/main/docs/benchmarks.md) - full CPU vs CUDA tables, TexTeller fp32/fp16/q8/int8 speed and parity, OCR batching analysis, environment setup
- [**Proposal: figures/tables/layout**](https://github.com/opticsWolf/bobine/blob/main/docs/proposal_media_tables.md) — plan for reading-order image placement and structured table extraction
- [**Proposal: JATS/MathML formulas**](https://github.com/opticsWolf/bobine/blob/main/docs/proposal_jats_mml.md) — `mml_to_tex` in Rust, JATS input adapter, OCR sanitizer + benchmark, okfgraph/gossamer phases
- [**Proposal: POTATR page tables**](https://github.com/opticsWolf/bobine/blob/main/docs/proposal_potatr.md) — opt-in `table_backend`, triple-gate Auto flip
- [**CID render blocker**](https://github.com/opticsWolf/bobine/blob/main/docs/cid_render_blocker.md) — pdf_oxide Type0 defect (upstream #3098), render-health gate, P-D numbers withheld
- [**Lessons from Docling — implementation plan**](https://github.com/opticsWolf/bobine/blob/main/docs/docling_lessons_implementation_plan.md) — CodeRadar-backed plan for a source/format registry, structured IR, named stages, exporters, and result diagnostics

## License

Apache-2.0 **OR** MIT (dual, choose either). Test fixtures are CC BY 4.0
(attribution in `tests/fixtures/SOURCES.md`). `legacy/` keeps the original
Python release's licensing.
