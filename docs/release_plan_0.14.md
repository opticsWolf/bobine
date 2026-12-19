# Implementation plan — 0.14.0 (Docling follow-ups)

Status: proposed 2026-12-19
Branch: `dev_0.14` (cut from `main` after 0.13.0)
Target: **0.14.0** — additive IR-quality, hardening and UX release

Baseline documents:

- `docs/docling_lessons_implementation_plan.md` — long-term architecture
  plan (M0–M8). **Update it in parallel with implementation** (see
  "Parallel documentation" below).
- `docs/release_plan_0.12.md` §"Workstream 2 — remaining Docling-plan items"
  — the open checklist carried out of 0.12. 0.13.0 was OCR-only and did not
  touch these.
- The prioritization guide reproduced in "Priority baseline" below.

## Priority baseline (from the 0.14 guide)

With the IR, staged pipeline, CLI, and `ChunkExporter` already shipped, the
highest-value remaining items multiply the quality of the existing IR or close
production-readiness gaps at low cost.

| Priority | Item | Value | Cost | Core reason |
| --- | --- | --- | --- | --- |
| **1** | **Outline-based heading hierarchy (#2)** | Very high | Medium | Fixes `heading_path` in `ChunkExporter` and Markdown structure without an ML model. |
| **2** | **Reading order extraction (#1, rule-based)** | Very high | Low | Fixes multi-column/layout ordering bugs across all exporters and sets up the model seam. |
| **3** | **Resource limits (#5)** | High | Low | Closes a documented DoS/zip-bomb gap (aggregate attachment and archive caps) for untrusted inputs. |
| **4** | **Converter presets (#6)** | High | Very low | High UX payoff (`fast`, `balanced`, `math`, `scanned`) for little code; pairs with the CLI. |
| **5** | **Text-run script position (#3)** | Medium-high | Low | High fidelity for scientific/math PDFs using existing glyph bboxes. |
| **6** | **Token-aware chunking (#8 partial)** | Medium-high | Medium | Makes `ChunkExporter` production-ready for RAG pipelines. |
| **7** | **AcroForm form fields (#4)** | Corpus-dependent | Medium | Critical for business/government/medical PDFs; low value for academic papers. |
| **8** | **HTML backend (#7) & HTML/text exporters (#8)** | Corpus-dependent | Medium-high | Wait for an actual HTML corpus or UI preview consumer. |
| **9** | **Complexity cleanup (#9)** | Internal | Medium | Pay down opportunistically when touching `extract_embedded_math_sources` or parsers. |

### Scope for 0.14.0

Committed: **#2 + #1 (rule-based) + #5 + #6** — Tier 1 plus the high-ROI Tier 2
items. This finishes the IR quality story, hardens untrusted input handling,
and polishes CLI/API ergonomics without adding any default dependency.

Stretch: **#3** (text-run script position) if the committed work lands cleanly.

Deferred to a later release (Tier 3, pull only when a consumer demands it):

- #8 split: **token-aware chunking** behind a feature flag if RAG becomes a
  primary use case; `text.rs` exporter can be bundled as a quick win when
  that lands. HTML export waits for a browser/preview consumer.
- #4 AcroForm form fields — only when the target corpus includes filled forms.
- #7 HTML backend — gated behind actual corpus demand; ODF/email backends
  remain non-goals until demanded.
- #9 standalone complexity sprint — do not refactor `mml::tex`,
  `parse_simple_table`, or `table_structure_to_cells` without active bugs;
  clean up `extract_embedded_math_sources` opportunistically alongside #5.

Explicit non-goals remain those of the Docling plan: no torch/transformers
default stack, no 40-format backend explosion, no dynamic plugin loading, no
full `DoclingDocument` schema clone, no model-backed reading-order model in
0.14 (preserve the trait seam only), and no default-dependency additions.
Every new format, parser, or tokenizer integration stays feature-gated.

## Work items

### 1. Outline-based heading hierarchy (#2, priority 1)

- Add an optional `PdfSource::outline()` (default empty, so existing
  implementors keep compiling) returning `OutlineItem { title, level, page }`
  and wire `pdf_oxide`'s bookmark/outline surface into `PdfSource`.
- Add a heading stage (`HeadingStage`) that matches outline entries to text
  nodes by page and title similarity, setting `TextKind::SectionHeader` and
  `level` without replacing existing pattern-based promotion.
- Feed the resolved hierarchy into Markdown rendering, IR heading fields, and
  `ChunkExporter`'s `heading_path`. Keep a documented fallback to the existing
  heuristic path when a PDF has no outline or matching fails.
- Decide and document whether outline-driven promotion is default-on or
  configurable; any default-visible Markdown/chunk changes require deliberate
  golden updates and CHANGELOG notes.
- Tests: outline fixture, nested levels, missing/mismatched outlines, chunk
  `heading_path` coverage, Python stub/config coverage if a knob is added.

### 2. Rule-based reading order (+ model seam) (#1, priority 2)

- Extract the current rule-based ordering (`sorted.sort_by(y0, x0)`,
  `claim_ranks`, `assign_glyph_owners`, `assign_region_lines`,
  `repair_seams`) into a dedicated, configurable ordering stage with
  `rule_based_reading_order(regions)` as the public seam.
- Make the stage configurable for column/multi-column edge cases while
  preserving existing output on current goldens unless a bug fix is deliberate.
- Keep the `ReadingOrder` trait/stage seam for a future model-backed
  implementation, but do **not** add an ML model or new dependency in 0.14.
- Tests: multi-column pages, sidebars, figure captions, reading-order unit
  tests independent of OCR/layout models; verify all exporters consume the same
  ordering.

### 3. Resource limits (#5, priority 3)

- Add aggregate resource caps for untrusted inputs:
  `max_attachments`, `max_total_attachment_bytes`, `max_archive_members`, and
  `max_archive_expanded_bytes`, alongside the existing source-byte
  (`input_limits.rs`) and per-embedded-file caps.
- Apply archive checks to member count and expanded size, including path
  traversal rejection (`!absolute` and no `..` components), matching Docling's
  checks.
- Surface limit violations as clear errors/issues rather than silent truncation;
  document the README's "no aggregate attachment cap" note as closed.
- Use this change as the natural moment to split
  `extract_embedded_math_sources` (complexity 25) into smaller helpers (#9
  opportunistic cleanup), keeping the CodeRadar delta recorded.
- Tests: many small attachments, total-byte overflow, zip-bomb/expanded-size
  limit, excessive member count, traversal paths, and default behavior
  unchanged for ordinary PDFs.

### 4. Converter presets (#6, priority 4)

- Add `ConverterConfig::preset(name)` for `fast`, `balanced`, `math`, and
  `scanned` (plus a clear error for unknown names), matching the Docling plan's
  starting definitions:
  - `fast`: ONNX routing off / `RoutingMode::Never`, no image extraction;
  - `balanced`: `RoutingMode::Auto`, heading promotion on;
  - `math`: `RoutingMode::Surgical`, prefer/validate structured math;
  - `scanned`: `RoutingMode::Always`, scanned-text threshold 0.
- Expose presets in Rust, Python (constructor/class helper with stub), and the
  CLI (e.g. `--preset`), keeping explicit flags/fields able to override preset
  values. No breaking change to the flattened config wire format.
- Tests: each preset's resolved config, CLI override precedence, Python stub
  parity, serde/config round-trip unchanged.

### 5. Stretch — text-run script position (#3, priority 5)

Only after the committed scope is green. Detect raised/lowered glyph baselines
from `SourceChar.bbox`, attach `Script::Sup` / `Script::Sub` to text runs/IR,
and let Markdown/HTML exporters choose the representation. Add geometric unit
tests and deliberate golden updates for superscript/subscript citations,
footnotes, units, and formulas.

### Deferred Tier 3 (not in 0.14 committed scope)

Document as follow-ups rather than implementing now: token-aware chunking
behind a feature gate, plain-text exporter, HTML exporter, HTML backend,
AcroForm form fields, picture classification/description/charts, and
`enable_remote_services`-style URL fetching. Each stays feature-gated and
additive when pulled by a real corpus/consumer.

## Parallel documentation requirement

**`docs/docling_lessons_implementation_plan.md` must be updated in parallel
while implementing, not at the end.** For every work item or PR that lands:

- Update the plan's status/implementation notes (and relevant workstream or
  milestone section, e.g. M6 enrichments / M8 presets) to record what landed,
  what remains open, and any deviations from the original design.
- Update `docs/release_plan_0.14.md` checkboxes and the verification record
  in the same change.
- Keep `CHANGELOG.md`, `README.md`, `docs/quickref.md`, `docs/architecture.md`,
  `docs/ir_json.md` (if schema-visible), `pages/index.html` and Python `.pyi`
  stubs in sync with user-visible 0.14 changes; update deliberate goldens and
  record them in the CHANGELOG.
- Update the Docling checklist in this plan and the parallel copy in
  `docs/release_plan_0.12.md` (or link to this plan as the active owner) so
  no completed item stays listed as open.

## Verification and release policy

- Keep changes additive; preserve existing config wire formats and public
  APIs. Run `cargo semver-checks --baseline-version 0.13.0` before release.
- Targeted tests during iteration; full verification once before tagging:
  `cargo fmt --all -- --check`, clippy with `--features cli` and
  `--features extension-module`, Rust lib/integration tests, Python suite
  (`python/tests`, 88 tests plus new preset/outline coverage).
- Golden policy: no model-golden run unless output changes are deliberate;
  then run `test_golden_models -- --ignored --test-threads=1` with
  `BOBINE_GOLDEN_FIXTURES=<fixture>` and record the evidence in this file.
- Benchmarks are 10-sample runs for iteration and only the long matrix for
  final release evidence; record only targeted measurements for this release.
- Use `-j 4` for Rust builds/tests; never write into `ikat-corpus`; never touch
  the user's main virtualenv.

## Release checklist (0.14.0 cut)

- [ ] Cut `dev_0.14` from `main` after 0.13.0.
- [ ] Land #2 outline headings, #1 rule-based reading order, #5 resource
      limits, #6 converter presets; decide on #3 stretch.
- [ ] Keep `docs/docling_lessons_implementation_plan.md` updated in parallel
      after each item (status, implementation notes, remaining open list).
- [ ] Update CHANGELOG, README, quickref, architecture, IR doc, site and
      Python stubs; record deliberate golden changes.
- [ ] Bump version to `0.14.0` in `Cargo.toml`, `pyproject.toml`, `Cargo.lock`.
- [ ] Run semver-checks against 0.13.0, targeted tests, clippy, Python suite,
      packaging dry-run and any deliberate model-golden runs; record results.
- [ ] Merge to `main`, tag `v0.14.0`, publish, deploy docs.

### 0.14.0 verification record

- Pending implementation.
