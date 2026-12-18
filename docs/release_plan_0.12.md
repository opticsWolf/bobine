# Release plan — 0.12.0

Companion documents:

- `docs/improvement_plan_surgical_ocr.md` — root-cause analysis and detailed
  workstreams for Surgical, TexTeller and OCR.
- `docs/docling_lessons_implementation_plan.md` — long-term architecture
  backlog; the items left after 0.11.0 are listed below.

## Scope

0.12.0 is primarily a **performance and correctness release** for the model
paths, with the remaining Docling-plan features included only where they are
additive and well-scoped. The version is 0.12.0 rather than 0.11.1 because the
OCR pipeline/provider work changes defaults and adds config surface; the small
P0 fixes may still ship early as 0.11.1 if that is useful.

Non-goals: no new document formats beyond the planned HTML backend, no dynamic
plugin loading, no torch/transformers default stack, no full Docling schema
clone.

## Workstream 1 — Surgical/TexTeller/OCR performance (P0 first)

Detailed root causes and design are in `docs/improvement_plan_surgical_ocr.md`.
This is the first implementation track.

### P0 — safe fixes, no public API break

1. **Bound Surgical decodes.** Use area-scaled `crop_decode_budget` (not the
   hard-coded 1024 cap), add early repetition/runaway detection, and apply the
   plausibility filter before splicing.
2. **Tighten Surgical crops.** Avoid 4 pt padding bleeding prose into the crop;
   tighten cluster joins and evaluate inline-vs-display gating.
3. **Fix clipped OCR line starts.** Reproduce on `scanned_page`, correct the
   crop/padding geometry, and update the model golden deliberately.
4. **In-memory TexTeller crops.** Add an image/tensor recognition path so
   formula crops do not round-trip through PNG files.
5. **Chain KV-cache values directly.** Pass `SessionOutputs::remove("present...")`
   `DynValue` handles back as `past_key_values.*` inputs instead of copying
   every cache tensor to host and rebuilding it per token. Precompute names and
   reuse the one-token input buffer.

### P1 — pipeline and provider work

1. **Page-level OCR pass.** Detect once per rendered page, recognize all line
   crops in width-bucketed batches (32 on accelerators, CPU batch 1 unless
   measured otherwise), and assign lines to layout regions/table cells.
2. **OCR caching.** Cache page detections for the conversion and add a bounded
   content-hash crop OCR cache; keep sessions warm on the converter.
3. **TexTeller provider paths.** Test CUDA and encoder/decoder splits; probe
   and document TensorRT/OpenVINO/DirectML/ROCm/CoreML where the loaded ORT
   dylib supports them, with CPU fallback.
4. **Batched TexTeller (research).** Evaluate dynamic-batch encoder/decoder
   exports; only adopt if output parity and EOS handling hold.

### P2 — deferred research

Native-resolution/optimal crop experiments, decoder-only model export with
last-token logits, quantized OCR artifacts, and multi-crop decoder batching.

## Workstream 2 — remaining Docling-plan items

Tracked against `docs/docling_lessons_implementation_plan.md`; the 0.11 ladder
already delivered the format registry, IR, named stages, result/report model,
exporters, CLI and baseline.

- [ ] Extracted/configurable reading order and optional model-backed stage.
- [ ] Outline-based heading hierarchy (`PdfSource::outline` + heading stage).
- [ ] Text-run script position (`Sup`/`Sub` from glyph baselines).
- [ ] AcroForm form fields (`PdfSource::widgets` + IR/markdown).
- [ ] Aggregate attachment limits and archive member/expanded-size limits.
- [ ] Converter presets (`fast`, `balanced`, `math`, `scanned`).
- [ ] HTML backend (and demand-driven ODF/email backends later).
- [ ] Plain-text and HTML exporters; token-aware chunking behind a feature.
- [ ] Remaining complexity cleanup (`extract_embedded_math_sources` and peers).

## Implementation status (in progress on `dev_0.12`)

- P0 complete: bounded/gated Surgical decodes, repetition early stop,
  budget-without-EOS rejection, tight 0 pt Surgical crops, in-memory
  TexTeller crop path, direct `DynValue` KV-cache chaining, scanned-page
  OCR coordinate fix + reading-order row grouping. Goldens updated
  deliberately (`2608.05540.surgical` 61 blocks -> 14; `2608.05540.auto`
  243 -> 237 after six repetition-loop blocks, plus OCR-recovered lines;
  scanned page full text, correct title order, no duplicate equation).
- P1 complete: page-level OCR pass (single detection + width-bucketed
  batched recognition per page; geometric line-to-region/table assignment),
  bounded content-hash OCR LRU cache (`ocr_cache_max_entries` /
  `ocr_cache_max_bytes`), TensorRT provider mapping + EP probe
  (`runtime::execution_providers()`), fallback/split tests, docs/stub
  updates.
- P1.4 (batched TexTeller export research) and P2 research remain deferred;
  no dynamic-batch export was available to evaluate. Non-CUDA EPs other
  than CUDA are documented as opt-in and CPU-fallback-tested, not measured
  on this machine.
- Workstream 2 Docling items remain open; they are not part of the
  Surgical/TexTeller/OCR focus.

## Verification and benchmarking policy

Keep review/implementation loops short:

- Run targeted unit/integration tests for touched areas, not the full suite on
  every edit.
- Do not run the ignored model-golden tests (`test_golden_models -- --ignored`,
  ~20 minutes) unless output changes require new goldens; run them in the
  foreground with `ORT_DYLIB_PATH` and `--test-threads=1`, once per deliberate
  golden change.
- Benchmarks use **10 samples** by default for iteration (not the older
  30/200-run matrices); only use the long matrix for final release evidence.
- Baseline comparison target on `2608.05540` (CPU): Surgical clearly faster
  than Auto; no decode exceeds its budget; scanned-page OCR no longer clips
  line starts.
- Every functional change keeps `cargo fmt --check`, clippy with `--features
  cli` and `--features extension-module`, targeted tests and the Python suite
  green; full release verification happens once before tagging.

## Release checklist (fill in near the cut)

- [ ] Version `0.12.0` in `Cargo.toml`, `pyproject.toml`, `Cargo.lock`.
- [ ] CHANGELOG entry with migration/behaviour notes (OCR and Surgical golden
      changes listed explicitly).
- [ ] README, quickref, architecture, IR JSON doc and site updated.
- [ ] `cargo semver-checks --baseline-version 0.11.0 --release-type minor`.
- [ ] Short benchmark table + deliberate model-golden verification recorded.
- [ ] Packaging (`cargo package --list`, dry-run) and wheel build.
- [ ] Merge to `main`, tag `v0.12.0`, publish, deploy docs.
