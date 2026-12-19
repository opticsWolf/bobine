# Release plan — 0.13.0 (PP-OCRv6)

Companion document: `docs/plan_0.13_ppocrv6.md` (full design, model
inventory, work items and risks).

## Scope

0.13.0 is an additive OCR-model release:

- Default OCR moves from PP-OCRv5 mobile to **PP-OCRv6 small**.
- **Medium** is opt-in via `ModelOpts.ocr_model_tier` (Rust) /
  `ConverterConfig(ocr_model_tier=bobine.OcrModelTier.Medium)` (Python),
  with serde words `small` / `medium` and default `small`.
- Model weights come from the first-party HuggingFace mirror
  [`opticsWolf/rapidocr-ppocrv6-onnx`](https://huggingface.co/opticsWolf/rapidocr-ppocrv6-onnx)
  at pinned revision `e6d613f639d843527101f570972931704baf07ea`.
- No public API break; no `embroider` change is needed (generic ORT
  plumbing only; bobine owns model files, preprocessing, dictionaries and
  cache/status keys).

Non-goals: no tiny tier exposure (mirrored only), no quantized OCR artifact,
no Granite Docling V2 / CodeFormulaV2 integration, no other 0.13 scope.

## Implementation status

- [x] `ModelOpts.ocr_model_tier` / `OcrModelTier::{Small, Medium}` added
  (serde default `small`; additive builder `with_ocr_model_tier`; Python
  enum/getter/constructor parameter and `.pyi` stubs).
- [x] `src/engine.rs`: PP-OCRv6 mirror constants, tier filenames, pinned
  revision, tier-aware `model_status()` and OCR cache key (tier + dict path),
  `set_ocr_models_with_dict()` for local metadata-less models.
- [x] `src/rapid_ocr.rs`: BGR preprocessing for det/rec, PP-OCRv6 DB
  thresholds (`0.2 / 0.45 / 1.4`, max candidates 3000), v6 charset
  comments/tests (18,708-char shared dict → 18,710 classes; tiny 6,904 →
  6,906), single `fetch_name_0` output handled by existing first-output
  fallback.
- [x] Mirror contents: `ppocrv6_{tiny,small,medium}_{det,rec}.onnx` +
  per-tier dictionaries + README/LICENSE, byte-identical official PaddlePaddle
  ONNX files; small/medium dict 18,708 lines, tiny 6,904 lines.
- [x] Deliberate golden updates: `scanned_page.{auto,surgical}` (`× squared`
  → `x squared`); `2608.05540.auto` figure-axis line
  (`-- 1st Order 10-6 10-2 Time step τ`).
- [x] Docs updated: README, quickref, architecture, benchmarks, IR doc,
  site (`pages/index.html`), CHANGELOG, plan doc.

## Release checklist (0.13.0 cut)

- [x] Version `0.13.0` in `Cargo.toml`, `pyproject.toml`, `Cargo.lock`.
- [x] CHANGELOG entry with additive/migration notes and deliberate golden
      changes.
- [x] README, quickref, architecture, benchmarks, IR doc and site updated
      (`pages/index.html` badge/stack match `Cargo.toml`).
- [x] Python `.pyi`/package exports updated for `OcrModelTier`.
- [x] Targeted Rust lib + extension-module check/clippy + Python suite run
      (recorded below).
- [x] Targeted model-golden verification on `scanned_page` and
      `2608.05540.auto` (recorded below).
- [ ] Optional final release evidence: `cargo semver-checks`, full
      integration suite, `cargo package`/publish dry-run, wheel metadata.
- [ ] Merge to `main`, tag `v0.13.0`, publish, deploy docs.

### 0.13.0 verification record

- `cargo fmt --all -- --check`: clean.
- `cargo test --release --lib -j 4` (ORT 1.28.1 CPU): **275 passed, 0
  failed, 2 ignored**.
- `cargo check --release --features extension-module -j 4`: passes.
- `cargo clippy --release --features extension-module --all-targets`:
  clean apart from pre-existing `package.homepage` / unused `toml` manifest
  warnings.
- Python wheel built from the tree, installed in throwaway venv:
  `python -m unittest discover -s python/tests -q`: **88 tests, 2 skipped,
  OK** (includes new `OcrModelTier` default/medium test).
- Targeted model goldens (CPU, ORT 1.28.1, `BOBINE_UPDATE_GOLDENS=1`):
  - `scanned_page` Auto + Surgical: 8.96 s warm (0.12 PP-OCRv5 pair 8.60 s);
    both match, output improves `× squared` → `x squared`.
  - `2608.05540` Auto: 202.24 s cold; one improved figure-axis line.
- Medium tier smoke on `scanned_page`: loads the ~139 MB medium pair from
  the mirror and produces matching output (24.56 s cold including download).
- `cargo update -p embroider --precise 0.17.1`: lockfile-only bump inside
  `>=0.15, <0.18` (Windows MSVC CRT fix; same ORT rc.13 pin). Post-update
  `cargo check --release -j 4` passes.
- Mirror verification: public repo `opticsWolf/rapidocr-ppocrv6-onnx`,
  revision `e6d613f639d843527101f570972931704baf07ea`, all 9 model/dict
  files present; SHA-256 of `.onnx` files matches official PaddlePaddle
  LFS oids.
