# Release plan: 0.10.4, then the ladder to 0.11.0

Companion to `docs/docling_lessons_implementation_plan.md`. That document says
*where* Bobine should go; this one says *in which order*, split by what can ship
without breaking anyone.

Every claim below was checked against the code on `dev_0.11` (base 0.10.3,
`1a5b8bd`) with CodeRadar and a source read.

---

## Ground rules

**What "non-breaking" means here.** No public Rust struct in the crate is
`#[non_exhaustive]`, and callers build `ConverterConfig`, the `*Opts` groups and
`ProgressHooks` with struct literals. So in 0.10.4:

- No new `pub` field on any existing public struct (that breaks literals).
- No new variant on an existing public enum (that breaks exhaustive matches).
- No signature change on existing `pub fn`s.
- New public types, functions and methods are fine. New types are born
  `#[non_exhaustive]`, so they can grow in later patches.
- Python: new methods and new keyword arguments with defaults are fine;
  existing return shapes stay the same.
- Markdown output stays the same on the golden corpus. Bug fixes that change
  *which files* get converted are allowed, and are called out in the changelog.

**Gate for the release:** `cargo semver-checks check-release --baseline-version
0.10.3` passes, all `tests/` pass, the Python stub (`python/bobine/__init__.pyi`)
only gains lines.

---

## 0.10.4, Phase 1: bug fixes and test footing

No public API changes at all in this phase.

### 1.1 Folder ingest skips JATS files

`convert()` routes `.xml`/`.jats` to the JATS converter, but `is_supported()`
(used by `collect_sources` for folder ingest) only checks
`SUPPORTED_EXTENSIONS` + `TEXT_EXTS`, neither of which lists them. A folder of
JATS articles ingests as nothing.

Fix:
- Add one private `fn route_for(path) -> Route` in `converter.rs` (or a small
  private `src/routing_table.rs`) that both `convert()` and `is_supported()` use.
- `.xml`/`.jats` count as supported **only when the root element is
  `<article>`**. Non-JATS XML still makes `convert_jats_str` fail with
  "not a JATS article", so blindly adding `.xml` would turn every stray
  config XML in a folder into an ingest error. Reuse `looks_like_jats_article`.
- Leave the `pub const SUPPORTED_EXTENSIONS` contents unchanged (callers may
  filter with it); add a doc comment saying it is the extension list only and
  `is_supported` is authoritative.

Test: `tests/test_pipeline_sources.rs` with a temp folder holding one JATS
article, one non-JATS `.xml`, one `.pdf`; expect two sources.

### 1.2 `gate_stats()` accumulates across documents

`gate_stats()` is documented as "for the last conversion run", but
`RenderGateStats` is only set in the constructor. `math_source_report` is reset
at the top of `convert_pdf_source` (`converter.rs:1504`); the gate stats are not.

Fix: reset `self.gate_stats` next to the math report. Test: convert two fixtures
on one converter and check the second run's stats don't include the first.

### 1.3 Duplicated dispatch in `convert_to_markdown_with`

It checks for `.pdf` itself (to pass hooks), then calls `convert()`, which
checks extensions again. Collapse both into a private
`convert_with(path, work_dir, hooks)` built on `route_for`. Behaviour stays the
same: hooks still only take effect on PDFs. One place decides the route.

### 1.4 Ingest opens every PDF twice

`ingest_with_converter` re-opens the PDF with `pdf_oxide::api::Pdf::open` just
to read the page count after conversion. Record the page count in a private
converter field during `convert_pdf_source` and read it from there. Saves one
full PDF parse per document, no API change.

### 1.5 Test footing for 0.11 (no shipped code)

The golden suite runs only `RoutingMode::Never` with whitespace normalised, so
it never exercises `full_structure_page_markdown` or `surgical_page_markdown`,
the code 0.11 restructures. Before 0.10.4 ships, add:

- `tests/test_golden_models.rs`: Auto and Surgical goldens for
  `scanned_page.pdf`, `potatr_table.pdf`, `2608.05540.pdf`. Skipped with a
  printed reason (not failed) when the model files are absent, like the
  existing parity tests. Goldens recorded on Windows and Linux where they
  differ, following the `ruled_table.linux.golden.md` precedent.
- A baseline appendix in `docs/benchmarks.md`: per-fixture timings, peak RSS,
  model loads per document.
- A CodeRadar baseline in this file (below), re-run at every rung.

---

## 0.10.4, Phase 2: additive API

New types and methods only. Every new type is `#[non_exhaustive]` and derives
`Default`, `Clone`, `Debug`, `serde::Serialize`.

### 2.1 `ConversionReport`: say when a run degraded

Today a page whose model path fails logs `warn!` and quietly falls back to the
fast path (`converter.rs:1856`, `:1878`); cancellation `break`s and returns
`Ok` with whatever pages finished. A caller can't tell any of that apart from a
clean run.

New public types (in a new `src/report.rs`):

```rust
#[non_exhaustive]
pub enum RunStatus { Success, PartialSuccess, Cancelled }

#[non_exhaustive]
pub enum IssueKind { ModelFallback, StructuredMathUnreadable, ImageExtraction, Cancelled }

#[non_exhaustive]
pub struct PageIssue { pub page: usize, pub kind: IssueKind, pub message: String }

#[non_exhaustive]
pub struct ConversionReport {
    pub status: RunStatus,
    pub pages_total: usize,
    pub pages_done: usize,
    pub pages_fast: usize,
    pub pages_surgical: usize,
    pub pages_full_structure: usize,
    pub issues: Vec<PageIssue>,
}
```

New method: `HybridConverter::last_report(&self) -> &ConversionReport`, reset
at the start of each run like the math report. The existing `warn!` lines stay;
each also pushes a `PageIssue`. Return types of `convert*` are unchanged.

Python: `HybridConverter.last_report() -> dict`, stub added to `.pyi`.

### 2.2 Python parity for diagnostics

`gate_stats()` exists in Rust but not in the Python stub; `math_source_report`
does. Add `HybridConverter.gate_stats() -> dict`.

### 2.3 (Optional) public format detection

`bobine::detect_input_format(path) -> Option<InputFormat>` with a new
`#[non_exhaustive] enum InputFormat`, backed by the private `route_for` from
1.1. It gives Python and Rust callers the same answer the converter uses, and
lays the surface 0.11's registry grows into. Skip it if we would rather design
`InputFormat` once, in 0.11.

### 0.10.4 release checklist

- [ ] Phase 1 and Phase 2 done on a `dev_0.10.4` branch cut from `main`
      (today identical to `dev_0.11`), released, then merged into `dev_0.11`
      so the ladder starts from the released code.
- [ ] `cargo semver-checks` against 0.10.3 is clean.
- [ ] `cargo test` (all features we ship) and Python tests pass on Windows + Linux.
- [ ] Golden corpus unchanged; model goldens recorded.
- [ ] Version 0.10.4 in `Cargo.toml` and `pyproject.toml`; CHANGELOG entry
      lists the JATS folder-ingest fix as a behaviour change.
- [ ] Docs site shows 0.10.4.

---

## Ladder to 0.11.0

Each rung merges on its own, keeps all goldens (fast and model) green, and
records a CodeRadar delta. Breaking changes are batched into rung 1 so the rest
of the ladder can grow additively again.

### Rung 1: one-time breaking cleanups

- Mark `ConverterConfig`, every `*Opts` group, `ProgressHooks` and
  `ConvertedDocument` `#[non_exhaustive]`; give each a `Default` and builder-style
  setters so callers stop needing literals.
- `ProgressHooks` gains an optional `on_phase` hook directly, instead of the
  parallel `PhaseHooks` type the Docling plan proposed.
- Fold `ConversionReport` issue kinds into the final shape (rename if needed,
  now is the time).

Exit: migration notes in the CHANGELOG; examples and Python bindings updated.

### Rung 2: format registry

- `InputFormat` (from 2.3, or new) drives every dispatch: `convert`,
  `convert_to_markdown_with`, `is_supported`, `write_excel_siblings`, page count.
- Detection: magic bytes for PDF, ZIP (OOXML by suffix), OLE2 (`D0 CF 11 E0`)
  for `.doc/.xls/.ppt`, `<article>` root for JATS.
- **Unknown text keeps falling back to `convert_text`.** The Docling plan's
  detector returns `Unknown` → error for `.rs`, `.csv`, `.json`, HTML and
  anything starting with `<`; all of those convert today.
- In-memory byte input only for formats whose backend accepts bytes today
  (JATS, text). PDF bytes wait until `pdf_oxide` can open from memory.

Exit: `rg "extension\(\)" src/` finds no dispatch outside the registry; new
`tests/test_source.rs` covers each signature plus binary-under-`.txt`.

### Rung 3: named page stages, still producing Markdown

Split `full_structure_page_markdown` (complexity 22, 248 lines, 22 callees)
into private stage functions: prepare, gate, layout + glyph ownership,
structured math, table prepass, region dispatch, assemble. Same for
`math_blocks` (complexity 28, 208 lines), which the Docling plan missed, and
`surgical_page_markdown`. Output type stays `String`, so model goldens prove
nothing moved. Per-stage timings go into `ConversionReport`.

No `PageStage` trait yet: plain functions first; a trait only if a second
implementation appears.

Exit: no function in the stage chain above complexity 12; model goldens
byte-identical.

### Rung 4: result-returning API

- `HybridConverter::convert_document(path, work_dir, hooks)
  -> Result<ConvertedOutput>` where `ConvertedOutput { markdown, report }`.
  `convert_to_markdown_with` becomes a thin wrapper around it;
  `convert` / `convert_bytes` / `convert_text` / `convert_pdf*` keep their
  current guards (size check only) and gain a doc line pointing at
  `convert_document`.
- `RuntimeOpts::document_timeout_secs: Option<f64>` (possible now that the
  struct is `#[non_exhaustive]`); timeout ends the loop like cancellation and
  reports `PartialSuccess`.
- Python `bobine.convert_document(...) -> dict` with `markdown`, `status`,
  `issues`, the page counters and the stage timings.
  **Key name decided (rung 4a): `stage_timings`, not `timings`** — the dict
  is documented as "every key of `last_report()`", so one name for one
  thing; `timings` would have been a second name for the same list and would
  have to be kept in step by hand.

### Rung 5: IR skeleton

- `src/ir.rs` with `ConvertedIr`, `Node`, `Item`, `Provenance`, `BBox`.
  Numeric node ids internally; `#/texts/3`-style ids only in JSON output.
- **An `Item::PageText` block** carries a whole page of Markdown, so the fast
  path (pdf_oxide's page string plus text-search splicing), the surgical path
  and the attached-JATS early return join the IR without a rewrite.
- Only the full-structure path emits typed nodes (text, caption, table,
  formula, picture) from rung 3's region-dispatch stage.
- Markdown renderer compared against the old path **side by side in the same
  test run** on every fixture, not only against stored snapshots.

Exit: every fixture produces an IR; JSON round-trips; Markdown identical.

### Rung 6: exporters (0.11.0 cut)

- `export::markdown` (the renderer from rung 5), `export::json`,
  `export::chunks` (heading path + page + source per chunk).
- Optional `cli` feature with `bobine convert --to md,json,chunks`.

**0.11.0 ships after rung 6.** Rungs 1–4 alone are a coherent 0.11.0 if the
IR slips; the IR and exporters then become 0.12.

### 0.11.0 release checklist

- [x] Version `0.11.0` in `Cargo.toml`, `pyproject.toml` and `Cargo.lock`
      (commit `c2a2167`); no further version bump.
- [x] `CHANGELOG.md` `## 0.11.0 — 2026-12-18` release summary; internal
      ladder/rung wording removed; migration section checked against the
      code and the semver-checks output.
- [x] `README.md`, `docs/quickref.md`, `docs/architecture.md`,
      `docs/ir_json.md` and `pages/index.html` state `0.11.0` and match the
      shipped API (examples checked against the code).
- [x] `cargo fmt --check`.
- [x] `cargo clippy -j 4 --all-targets --features cli -- -D warnings` exits 0;
      `--features extension-module` is clean too.
- [x] Clippy step added to `.github/workflows/ci.yml` matching the test job's
      `--features cli`.
- [x] `cargo semver-checks check-release --baseline-version 0.10.4
      --release-type minor`: the only failing lint is
      `struct_marked_non_exhaustive` on the 11 config/hook/result structs,
      all listed in the CHANGELOG migration section. (Without
      `--release-type minor` the 0.10.4 → 0.11.0 0.x minor bump is treated as
      a major update and all checks are skipped.)
- [x] `cargo test -j 4 --release --features cli`: 325 passed, 0 failed,
      8 ignored (2 lib, 1 bench, 2 model-golden, 2 POTATR-parity, 1 TexTeller-parity).
- [x] Model goldens (`cargo test -j 4 --release --test test_golden_models --
      --ignored --test-threads=1` with `ORT_DYLIB_PATH` and `ikat-corpus`):
      2 passed (Auto + Surgical), 0 failed, 1256.68 s.
- [x] Golden files unchanged; no golden regenerated.
- [x] Python tests in a throwaway `.venv-test`: `pytest python/tests` gives
      85 passed, 1 skipped; installed package metadata reports `0.11.0`
      (the package does not expose `__version__`).
- [x] Packaging sanity: `cargo package --list --allow-dirty` lists 131 files
      with `tests/fixtures/` and `tests/golden/` excluded; `cargo publish
      --dry-run --allow-dirty` succeeds; `maturin build --release` builds
      `bobine-0.11.0-cp313-cp313-win_amd64.whl` (not installed).
- [ ] Merge `dev_0.11` (or the reviewed release branch) into `main`.
- [ ] Tag `v0.11.0` and push.
- [ ] Publish to crates.io and PyPI, and deploy the docs site (trigger
      `release.yml` / `pages.yml` from the tag on `main`).

### After 0.11 (from the Docling plan, unchanged)

Outline-based heading levels, extracted reading order, script runs,
form fields, aggregate attachment caps and ZIP limits, presets, HTML backend.
Each behind a feature where it adds dependencies.

---

## CodeRadar baseline (dev_0.11, 2026-12-06)

| Function | Complexity | Lines | Callees |
|---|---:|---:|---:|
| `mml::tex` | 59 | 231 | 11 |
| `converter::math_blocks` | 28 | 208 | 8 |
| `HybridConverter.extract_embedded_math_sources` | 25 | 137 | 6 |
| `HybridConverter.full_structure_page_markdown` | 22 | 248 | 22 |
| `HybridConverter.surgical_page_markdown` | 15 | 115 | 13 |

After rung 3 (2026-12-09): `math_blocks` 28 → 4, `full_structure_page_markdown`
22 → 4, `surgical_page_markdown` 15 → 3, `repair_seams` 13 → below 10; every new
stage function and helper is 11 or below (`fs_region_dispatch` 11). Rungs 1–2
changed the API, not these numbers. Still above 12 in `converter.rs`, outside
the rung-3 scope: `extract_embedded_math_sources` 25, `split_section_prefix` 19,
`math_boxes_from_chars` 18 (a callee of the structured-math and surgical box
stages), `structured_math_for_page` 17, `interleave_images` 16,
`convert_pdf_source` 16.

After rung 4 (2026-12-10): no function moved. The new entry points stay at 3
or below (`convert_document` 1 in Rust, 3 in the Python binding; `report_dict`
3; `stop_before_page` 2, `deadline_passed` 2, `validate_document_timeout_secs`
3), and `convert_pdf_source` holds at 16 because the cancel and timeout checks
moved into `stop_before_page`.

After rung 5 (2026-12-17): no existing function's complexity rose. The new
functions are all at 7 or below: `ir::Item.family_index` 7,
`export::markdown::apply_page_render` 6, `gallery_sources` 6,
`structured_math_ops` 5, `export::markdown::page_chunks` 4,
`apply_structured_math` 3,
`record_page_ir`/`record_text_page_ir`/`routed_full_page`/`append_gallery`
3, `render_markdown` 2, and the remaining `ir`/converter/`export::markdown`
helpers 1–2. `convert_pdf_source` 16, `fs_region_dispatch` 11 and
`route_page_inner` 11 hold; `merge_structured_math` 7 → 1 and `route_page`
4 → 3. New-code functions stay far below 12.

After rung 6 (2026-12-18): no existing function's complexity rose; the top 30
above 12 is unchanged (`tex` 59, `extract_embedded_math_sources` 25,
`split_section_prefix` 19, `math_boxes_from_chars` 18,
`structured_math_for_page` 17, `interleave_images` 16, `convert_pdf_source`
16, `fs_region_dispatch` 11, `route_page_inner` 11). New exporter functions
are all at 6 or below: `export::chunks::Parser.feed` 6,
`ChunkBuilder.push` 6, `Parser.feed_normal` 6, `to_chunks` 6,
`apply_title_promotion` 5, `collect_blocks` 5, `parse_atx_heading` 5,
`collect_group` 4, `export::json::check_envelope` 3,
`push_node_blocks` 3, `Parser.flush` 3, `from_json`/`to_json` 1–2,
`render_page_chunk` 2, and the rest 1–2. Python binding additions are under
12 too: `json_to_py` 11, `parse_outputs` 7, `document_dict` 4, module
`convert_document` 3, method `convert_document` 1. The CLI binary
(`src/cli.rs`, `[[bin]] name = "bobine"`) is also small: `convert` 7,
`main` 4, `load_config` 4, `parse_either_config` 3, `chunks_jsonl` 2 and
`write_file` 1. `cargo fmt` clean.

Re-run after each rung:

```bash
coderadar query 'functions select complexity, line_count, callee_count where file_path starts_with "src/" order by complexity desc limit 25'
```

Run it from Bash, not PowerShell 5.1: PowerShell strips the inner double
quotes and the query fails to parse.
