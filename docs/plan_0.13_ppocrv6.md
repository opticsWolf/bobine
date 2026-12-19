# 0.13 plan — switch OCR to PP-OCRv6

Status: implemented and versioned as **0.13.0** (2026-12-19); release tag/publish pending
Target: **0.13.0** (default OCR model change; behaviour/golden changes included)

Release record / verification: `docs/release_plan_0.13.md`.

Implementation note: the plan below was adopted as written for the two-tier
scope — **small is the default, medium is opt-in** via `ModelOpts.ocr_model_tier`
(Rust) / `ConverterConfig(ocr_model_tier=OcrModelTier.Small|Medium)` (Python).
The model mirror is published at
<https://huggingface.co/opticsWolf/rapidocr-ppocrv6-onnx> at revision
`e6d613f639d843527101f570972931704baf07ea` (tiny/small/medium det+rec and
dicts; tiny remains mirrored but is not exposed as a tier). All `.onnx`
files are byte-identical to the official PaddlePaddle ONNX exports; the
small/medium dictionaries are 18,708 chars, tiny's is 6,904. Warm
`scanned_page` Auto + Surgical goldens now match in 8.96 s CPU (0.12 v5
pair was 8.60 s); golden changes are `× squared` → `x squared` on
`scanned_page` and a corrected figure-axis line on `2608.05540.auto`
(`1stOrder ... t` → `-- 1st Order ... τ`; Auto run 202 s cold).
`embroider` needs no code change — see "Do we need to amend embroider?" below.

## Recommendation

Replace the default PP-OCRv5 mobile detector + recognizer in `src/engine.rs`
and `src/rapid_ocr.rs` with **PP-OCRv6 small det + rec**:

- PP-OCRv6 is the official PaddleOCR successor (PaddleOCR 3.7.0,
  2026-06-11, technical report `arXiv:2606.13108`).
- **small** is the best default for bobine: 7.7M params total, ~31 MB of
  ONNX files, and a large accuracy jump over PP-OCRv5 mobile on both
  detection and recognition (see table below).
- **medium** (~138.6 MB, 34.5M params) is a possible opt-in server tier;
  **tiny** (~6.2 MB, 1.5M params) uses a different compact dictionary and is
  a possible low-memory tier, not the default.
- Keep the existing PP-OCRv5 mirror/code path intact as a local-override
  option; do not remove v5 support in 0.13 unless a separate cleanup is
  explicitly scoped.

No public API break is required for the small-only switch. Adding a model
tier selector would be additive on the `#[non_exhaustive]` config group.

---

## Available PP-OCRv6 ONNX weights

Official Apache-2.0 ONNX exports are published by PaddlePaddle on
HuggingFace. Each repo contains `inference.onnx`, `inference.yml`,
`inference.json`, and `README.md`; the `inference.yml` contains the
`character_dict` used by CTC decoding.

| Tier | Official ONNX repos | Detector params / file | Recognizer params / file | Total ONNX | Dict classes | Reported PP-OCRv6 quality |
|---|---|---:|---:|---:|---:|---|
| **tiny** | `PaddlePaddle/PP-OCRv6_tiny_det_onnx`<br>`PaddlePaddle/PP-OCRv6_tiny_rec_onnx` | 0.43M / 1.78 MB | 1.1M / 4.46 MB | **6.24 MB** | **6,904** (compact dict; 6,906 output classes) | det avg 80.6; rec W-Avg 73.5 |
| **small** | `PaddlePaddle/PP-OCRv6_small_det_onnx`<br>`PaddlePaddle/PP-OCRv6_small_rec_onnx` | 2.48M / 9.88 MB | 5.2M / 21.16 MB | **31.04 MB** | **18,708** (18,710 output classes) | det avg 84.1; rec W-Avg 81.3 |
| **medium** | `PaddlePaddle/PP-OCRv6_medium_det_onnx`<br>`PaddlePaddle/PP-OCRv6_medium_rec_onnx` | 15.5M / 62.03 MB | 19M / 76.55 MB | **138.59 MB** | **18,708** (18,710 output classes) | det avg 86.2; rec W-Avg 83.2 |

For comparison, the current PP-OCRv5 mobile bundle is ~22 MB total; its
model-card reference points are det avg 75.2 and rec W-Avg 73.7. Small
therefore costs ~9 MB more download for roughly +9 detection / +7.6
recognition points, while medium costs ~6.3× more than small for only
~+2 points. Tiny is slightly smaller than v5 mobile but uses the reduced
dictionary and is not a clear accuracy upgrade for the default.

The model cards report 49 languages for tiny and 50 for small/medium
(the overview copy also says 48 in one place; verify the exact list before
documenting). The dictionary covers Chinese simplified/traditional,
Japanese, English and Latin-script languages, plus symbols/emoji; it is
not a Cyrillic, Arabic or Korean OCR model.

There are also official `*_safetensors` and Paddle checkpoints, but those
are training/export sources, not serving artifacts. No official quantized
ONNX variants are published; only the fp32 official ONNX files exist.
Community mirrors exist, but bobine should source from the official
PaddlePaddle repos (or record byte-identical copies in a first-party mirror).

### Observed ONNX graph shape

Inspected from the official tiny and small ONNX files (medium has the same
interface in its model card/yml):

- Detection input: `x` `[N, 3, H, W]`, dynamic f32.
- Detection output: single `fetch_name_0` `[N, 1, H, W]` probability map.
- Recognition input: `x` `[N, 3, 48, W]`, dynamic width, f32.
- Recognition output: single `fetch_name_0` `[N, T, C]`, with `C = 6906`
  for tiny and `C = 18710` for small/medium.
- PP-OCRv6 has a CTC + NRTR multi-head decoder during training, but
  **inference evaluates only the CTC branch**; NRTR is discarded. This is
  still a greedy CTC decode, not a new decoder dependency.
- Both models expect BGR input per `inference.yml` (`DecodeImage:
  img_mode: BGR`). The current bobine path constructs RGB tensors; verify
  this against upstream and decide whether to switch before changing
  thresholds/goldens.

Official `inference.yml` detection postprocess values:

| Tier | `thresh` | `box_thresh` | `unclip_ratio` | `max_candidates` |
|---|---:|---:|---:|---:|
| tiny | 0.2 | 0.4 | 1.4 | 3000 |
| small / medium | 0.2 | 0.45 | 1.4 | 3000 |

The recognizer yml uses `RecResizeImg` height 48, width 320 reference,
aspect-preserving dynamic width, normalization `(x/255 - 0.5)/0.5`, and
right zero-padding for batches—close to the existing `rapid_ocr.rs`
preprocessing, apart from the BGR question.

---

## What needs to be done

### 1. Model acquisition and pinning

Files: `src/engine.rs`, `examples/bench_rapid.rs`, tests.

- Decide the acquisition layout. Recommended: publish/use a first-party
  mirror such as `opticsWolf/rapidocr-ppocrv6-onnx` containing byte-identical
  official PaddlePaddle ONNX files plus extracted plain-text dictionaries
  (`ppocrv6_small_det.onnx`, `ppocrv6_small_rec.onnx`,
  `ppocrv6_small_dict.txt`), pinned to one hub revision. This keeps
  bobine's existing three-file fetch contract and avoids parsing YAML in
  Rust.
  - Alternative: fetch the official `PaddlePaddle/PP-OCRv6_*_onnx` repos
    directly, but then add a dictionary extractor for `inference.yml`
    (or ship a separate dict file) because the official repos do not
    publish a standalone `.txt`.
- Record source repo, source commit/revision and SHA-256 of each official
  ONNX file in the mirror/commit message.
- Update `OCR_REPO`, `OCR_DET_FILENAME`, `OCR_REC_FILENAME`,
  `OCR_DICT_FILENAME`, and `OCR_REV` in `src/engine.rs`; the OCR cache key
  already includes repo + revision, so bumping these invalidates old cached
  results cleanly.
- Update `model_status()` and its tests (which currently assert the v5
  repo/filenames), and the hard-coded cache paths in `examples/bench_rapid.rs`.
- Keep `set_ocr_models()` local-path support working; see the dictionary
  note below.

### 2. Dictionary / charset handling

Files: `src/rapid_ocr.rs`, `src/engine.rs`, mirror scripts/docs.

- Extract the official `character_dict` entries correctly into plain text:
  **small/medium share the 18,708-entry dictionary; tiny has a separate
  6,904-entry dictionary.** Do not mix them.
- Verify `align_charset` for both `num_classes = dict_len + 2`
  (18,710 and 6,906) and include the leading blank + trailing space rule.
  Add pure unit tests with realistic dictionary lengths and Unicode/CJK
  content.
- Ensure local model overrides still get a dictionary. Currently
  `set_ocr_models(det, rec)` has no dict argument and falls back to ONNX
  metadata or ASCII; official v6 ONNX files likely carry no `character`
  metadata. Add an additive `set_ocr_models_with_dict(...)` or optional
  dict path/config field, or document that local v6 users must use a model
  with embedded metadata. The auto-downloaded path must never silently use
  the ASCII fallback with a v6 model.

### 3. Detector preprocessing and postprocessing

Files: `src/rapid_ocr.rs`.

- Align constants with PP-OCRv6 yml: default small/medium
  `thresh=0.2`, `box_thresh=0.45`, `unclip_ratio=1.4`; account for tiny's
  `box_thresh=0.4` if tiny is exposed. Current constants are v5 values
  (`0.3`, `0.5`, `1.6`).
- Evaluate whether the current `DET_LIMIT_SIDE_LEN = 960` and the
  1000-box cap are still appropriate; v6 supports dynamic shapes up to
  4000 and yml lists `max_candidates=3000`. Keep the cap unless measured
  behavior or a dense-page fixture needs it; raise it deliberately if so.
- Confirm BGR vs RGB. Upstream expects BGR; current code feeds RGB. Match
  upstream or document why not, and add a regression fixture before
  changing golden output.
- Confirm the generic output selection still works: v6 names the single
  output `fetch_name_0`, so the current `sigmoid*`/first-output fallback
  already picks it; add an explicit test/comment rather than relying on
  the fallback accidentally.

### 4. Recognizer preprocessing and decoding

Files: `src/rapid_ocr.rs`.

- Verify v6 aspect-preserving resize to height 48, normalization, dynamic
  width behavior, and right zero-padding match PaddleOCR/RapidOCR for
  single-line and batched inputs. Existing `rec_input`/`pad_rec_batch` are
  close; test long lines and CPU batch-1 vs accelerator batch behavior.
- Confirm whether the `fetch_name_0` output is softmax probability or
  logits and keep confidence calculation semantics consistent; argmax CTC
  decoding itself is unchanged.
- No NRTR decode is needed (inference uses CTC only).
- Update stale v4/v5 comments in `rapid_ocr.rs` to describe the active
  model generation and dictionary assumptions.

### 5. Model tiers (implemented)

- **Small is the default; medium is opt-in** via the additive
  `ModelOpts.ocr_model_tier` field (`OcrModelTier::{Small, Medium}`,
  serde/words `small` / `medium`) and the matching Python
  `OcrModelTier` enum / `ConverterConfig(ocr_model_tier=...)` / getter.
- Medium uses the same dictionary and graph interface as small.
- Tiny is mirrored (`ppocrv6_tiny_{det,rec}.onnx` + separate 6,904-entry
  dict) but is **not** exposed as a tier in 0.13; it has materially lower
  handwritten/general recognition accuracy.
- Cache key includes the tier (not just repo/revision), `model_status()`
  reports the selected tier's filenames, and local overrides can use the
  additive `OnnxEngine::set_ocr_models_with_dict(det, rec, dict)` helper
  for metadata-less v6 ONNX files.

### 6. Tests, goldens and benchmarks

- Unit tests: dictionary alignment, CTC decode, threshold constants,
  det/rec output fallback, cache invalidation on revision change, model
  status filenames.
- Model smoke test / short benchmark on `tests/fixtures/scanned_page.pdf`
  (Auto + Surgical) comparing PP-OCRv5 mobile vs PP-OCRv6 small:
  recognized text, boxes, table/formula regions, CPU and CUDA latency,
  peak memory, download size.
- Add or reuse a dense-page/table sample if available; keep benchmarks to
  the 10-sample policy in `docs/release_plan_0.12.md` and avoid long corpus
  runs unless final release evidence is needed.
- Golden impact: `tests/golden/models/scanned_page.*` will almost certainly
  change (better/more accurate OCR and possibly different boxes/ordering);
  review any other OCR-dependent goldens (e.g. Auto on formula fixtures)
  deliberately. Update goldens only from a reviewed model run, not by
  hand-editing.
- Acceptance criteria:
  - v6 small text on `scanned_page` is equal or better than v5 mobile;
    line starts/reading order remain correct.
  - No missing-model regression: a failed download still degrades per the
    existing page-level fallback contract.
  - CPU latency is measured and acceptable relative to v5 mobile; CUDA
    and provider fallback behavior is unchanged.
  - `OCR cache` misses cleanly when switching from v5 to v6.

### 7. Documentation and release housekeeping

- Update `README.md`, `docs/quickref.md`, `docs/architecture.md`,
  `docs/benchmarks.md`, `pages/index.html`, and `CHANGELOG.md` with:
  the active PP-OCRv6 tier, pinned source/mirror, size, dictionary, and
  any tier selector.
- Bump to `0.13.0` in `Cargo.toml`, `pyproject.toml`, `Cargo.lock`; add
  migration notes (first download fetches new model; optional local v5
  paths remain supported; golden changes listed explicitly).
- Run `cargo fmt --check`, clippy for `cli` and `extension-module`,
  targeted tests, Python tests, semver-checks (`0.12.0` baseline), wheel
  build, and release verification per the 0.12 policy.
- Record release verification in a `docs/release_plan_0.13.md` (or a
  status section here) when implementation starts.

---

## Do we need to amend embroider?

**No.** `embroider` is generic ONNX plumbing: `SessionPolicy`, provider
mapping/fallback, the CUDA availability probe, the runtime locator/CUDA DLL
setup, and the shared `cache_info_files` / `fetch_repo_file` hub-cache
surface. It does not know model architectures, filenames, tiers, or
dictionaries. PP-OCRv6 uses the same `x` input / single first-output ONNX
contract and the same ORT session path as v5; the mirror, tier selection,
charset files, preprocessing and golden updates all live in bobine. The
only provider note is unrelated and pre-existing: bobine maps TensorRT
locally because embroider 0.17 does not include it yet; that does not need
changing for PP-OCRv6.

## Risks / open questions

- **Tiny dictionary:** 6,904 entries is a reduced vocabulary; it may not
  cover every rare CJK/symbol case that the 18,708-entry dictionary does.
- **Language count:** PaddleOCR copy says 50 languages in some places and
  48 in others; confirm coverage for bobine's documented OCR languages.
- **BGR vs RGB:** existing code feeds RGB while v6 yml specifies BGR;
  switching could change recognition output and golden snapshots.
- **Detection thresholds:** v6's lower thresholds/unclip may change box
  geometry and thus layout-region assignment and table OCR behavior.
- **No official quantized artifacts:** only official fp32 ONNX files are
  available; do not add an int8/fp16 v6 tier without an export/parity
  test.
- **Local model overrides:** official v6 ONNX has no standalone dict and
  likely no embedded charset metadata; the override API needs an explicit
  dictionary path or documented limitation.
