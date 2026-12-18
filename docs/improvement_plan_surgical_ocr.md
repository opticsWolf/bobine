# Improvement plan: Surgical, TexTeller and OCR performance

Status: proposed after 0.11.0 (2026-12-18); P0 and P1.1-P1.3 implemented
on `dev_0.12` (see `docs/release_plan_0.12.md` and `CHANGELOG.md`), P1.4 /
P2 research deferred
Target: **0.12.0** for the full plan; a small P0 patch may ship as **0.11.1**

## Context

The 0.10.4 baseline (`docs/benchmarks.md`, CPU-only machine, 5-page
`2608.05540`) shows:

| Mode | Convert time | What ran |
|---|---:|---|
| `Never` | 0.22 s | Text layer only |
| `Auto` | 382.72 s | 243 display formulas through layout + OCR + TexTeller |
| `Surgical` | 992.41 s | 61 formula clusters through text-layer boxes + TexTeller |

Two open observations from that baseline are still visible in 0.11.0:

- Surgical is **2.6x slower than Auto** despite doing fewer formula decodes.
- The scanned-page OCR goldens clip the start of lines:
  `"# d optical character recognition for aluate the approach..."` and
  `"erformed by..."`.

Neither is caused by reloading TexTeller per crop. `OnnxEngine` keeps one
`Option<TexTeller>` session per `HybridConverter`; `ensure_tex_teller()` loads it
once and `recognize_formula_capped()` reuses it until `close()` or drop. Model
load is the ~2 s fixed preload, not a per-crop cost.

## Root causes

### 1. Surgical has unbounded, unfiltered TexTeller decodes

- `surgical_recognize()` calls `recognize_formula()` (hard-coded 1024-token
  budget). Auto's refined/whole-region paths call
  `recognize_formula_capped(..., crop_decode_budget(...))`, which scales with
  crop area and clamps at 64-512 tokens.
- Surgical has no `gated_math_members` display-only gate, no
  `plausible_display_latex` rejection, and uses padded crops
  (`formula_pad_pts = 4.0`) whereas Auto's tight cluster crop uses 0 pt.
- Surgical clusters can merge loose fragments across wide gaps.
- Autoregressive repetition loops therefore run to the 1024-token cap. The
  Surgical golden contains blocks of 3,092, 2,104 and 2,063 chars with repeated
  `\not\!\!/`, `\mbox{...}` and spacing tokens; Auto's largest block is 231
  chars. At CPU decoder speed a runaway decode costs ~16 s, matching the
  994 s / 61 clusters average.
- Auto only gates/rejects *after* a decode has already run, so even its
  filtered-out candidates pay the full cost.

### 2. Per-token KV-cache copying dominates long TexTeller decodes

`src/tex_teller.rs::autoregressive_decode_kv` / `harvest_kv`:

- Every cached step extracts all 24 decoder `present.*` tensors to host
  `ndarray`s (`try_extract_array(...).to_owned()`) and rebuilds a `Tensor` for
  each one.
- The decoder self-cache grows with sequence length: 12 layers x 2 (K/V) x
  16 heads x 64 head dim x f32 = `~98 KiB * seq_len` per token copied out and
  back. At seq 256 that is ~24 MiB per token; over a 1024-token decode the
  cumulative traffic is tens of GiB. On GPU it also forces device->host->device
  transfers and a synchronization point every token.
- Input construction allocates a fresh `Vec<(String, SessionInputValue)>` and
  formats/clones ~50 names per token; `input_ids` allocates a new `Array2` per
  step.

### 3. Sequential decoding and provider defaults

- TexTeller decoding is one encoder pass plus one decoder session run per
  token, with no batching across crops.
- With `device = "auto"` (default), encoder/decoder use the base
  `ort_providers` default `["CPUExecutionProvider"]`; only layout and OCR
  auto-enable CUDA. The 0.10.4 baseline was CPU-only.
- CUDA helps long TexTeller decodes far less than short ones (median 1.35x on
  the 30-formula eval vs 2.4x on the short fixture) because the autoregressive
  loop is launch-latency bound. fp16/fp32 speed differences are small; int8
  on CPU is ~1.9x faster at the median but has measured output drift
  (10/30 exact parity).

### 4. OCR work is repeated per region

- `text_block` and `table_block` call `engine.ocr_lines(&crop)` per region,
  running detection on each crop and recognition only for that region's lines.
  On a scanned page this means repeated detection on overlapping/adjacent
  region crops and small recognition batches.
- `rec_batch_size()` is 32 on accelerators but deliberately 1 on CPU (CPU
  batching measured 4.8x slower on a dense page). CPU OCR is therefore
  line-by-line.
- The scanned-page clipping is a separate correctness bug (crop/padding or
  region-crop coordinate handling), not a performance issue; fixing it may
  change the scanned-page model goldens.

## Workstreams

### P0 — strict performance and correctness fixes (0.11.1 candidate)

No public API break; behaviour changes are bug fixes and may update the
Surgical/scanned model goldens deliberately.

1. **Bound Surgical decodes**
   - Call `recognize_formula_capped` with an area-scaled budget (reuse
     `crop_decode_budget`; consider a lower cap for inline/small crops).
   - Add an early stop for autoregressive repetition (repeated token n-grams
     or repeated LaTeX fragments) and return `None` instead of consuming the
     whole budget.
   - Apply `plausible_display_latex` (or a shared surgical variant) before
     splicing, and decide explicitly whether `\mbox{`/prose output is dropped.
   - Tighten Surgical crops/merges: evaluate 0-1 pt padding instead of 4 pt,
     and review `cluster_math_boxes` horizontal/vertical join windows.
   - Gate inline vs display clusters deliberately; if inline keeps changing,
     add a config knob in 0.12 rather than silently changing defaults.

2. **Fix clipped OCR line starts**
   - Reproduce on `tests/fixtures/scanned_page.pdf`; inspect the `text_block`
     crop geometry and render-points scaling.
   - Prefer a page-level OCR pass (see P1) or at minimum add safe crop padding
     and a regression test that pins full line starts.
   - Record the resulting golden change explicitly; do not hand-edit goldens.

3. **Remove per-crop disk/preprocess overhead for TexTeller**
   - Add an internal/`TexTeller` method accepting a `DynamicImage` (or a
     preprocessed tensor) so Surgical/refined crops do not save `_formula_*`
     PNGs and immediately reopen/decode them.
   - Keep the existing path-based public API as a thin wrapper.

4. **Chain KV-cache values directly instead of copying**
   - In `autoregressive_decode_kv`, use `SessionOutputs::remove("present...")`
     to obtain `DynValue` handles and feed them straight back as
     `past_key_values.*` inputs; keep them in two swapped cache vectors.
   - Precompute all static input/output names outside the loop; build
     `SessionInputs::ValueMap` with borrowed `Cow` names (no per-token `String`
     allocations).
   - Reuse a fixed one-token `input_ids` buffer via `TensorRef` or a
     preallocated tensor; avoid `Array2` allocation per cached step.
   - Keep encoder cross-attention caches as owned values harvested once at
     prefill; pass them as `&Value` views each step.
   - Verify identical output on the 30-formula eval and fixture; measure before
     and after on CPU and CUDA.

5. **Verification**
   - `examples/baseline_timings` or an updated bench report: total convert
     time, per-crop decode time, token count distribution, count of rejected
     decodes, peak RSS.
   - Acceptance targets: Surgical clearly faster than Auto on `2608.05540`
     (target < 385 s on the reference CPU baseline, ideally ~100-150 s once
     runaway decodes are gone); no Surgical decode exceeds its budget; the
     scanned-page OCR fixtures no longer clip line starts.
   - Re-run `cargo test --release --features cli`, Python tests and the
     ignored model goldens after deliberate golden review.

### P1 — OCR pipeline, providers and caching (0.12.0)

These change default output/pipeline shape or add public configuration; keep
them out of a patch release.

1. **Page-level OCR pass**
   - Run PP-OCR detection once per rendered page instead of once per region;
     collect all text-line boxes and run recognition in one width-bucketed,
     batched pass (chunks of 32 on accelerators).
   - Assign OCR lines to layout regions / table cells by geometry; reuse the
     same page OCR lines for `text_block`, `table_block` and table structure
     inputs instead of re-OCR'ing crops.
   - Keep CPU batch size 1 unless a new provider/measurement justifies another
     setting; preserve the existing CPU accuracy path.
   - Add width-bucket quantisation so padding inside accelerator chunks is
     smaller, and measure batch-size/accuracy tradeoffs.

2. **OCR caches**
   - Cache per-page rendered image + detections for the duration of a
     conversion.
   - Add a bounded content-hash LRU cache for crop OCR results (keyed by crop
     hash + OCR config/model version), useful for repeated headers, spans,
     tables and warm-server workloads.
   - Keep OCR sessions warm on `HybridConverter` (already true); add tests for
     cache hit/miss, invalidation on config change, and memory bounds.

3. **TexTeller provider paths**
   - Make the provider choice explicit and measurable:
     - `device = "cuda"` / per-slot `encoder_ort_providers` and
       `decoder_ort_providers`; test GPU encoder + CPU decoder split.
     - Probe and document non-CUDA EPs already compiled in `ort`
       (`TensorRT`, `OpenVINO`, `DirectML`, `ROCm`, `CoreML`); keep fallback to
       CPU when the loaded ORT dylib does not register the EP.
     - Evaluate TensorRT/OpenVINO for the encoder and decoder, with caching of
       compiled engines where applicable; do not make any EP the default
       without measurements and fallback tests.
   - Keep fp32 as the accuracy reference; int8/fp16 remain opt-in tiers.

4. **TexTeller batching (larger change)**
   - Export an encoder variant with a dynamic batch dimension and batch
     multiple formula crops per encoder run.
   - Evaluate a batched decoder (batch > 1 with per-sequence padded KV
     caches); only adopt if it preserves outputs and EOS handling, and if the
     model export is maintainable.

5. **Public/config surface**
   - New settings (inline-formula gating, OCR cache bounds, provider knobs)
     need `#[non_exhaustive]` config fields/builders, stub updates, CHANGELOG
     migration notes and semver-checks review.

## Release recommendation

**Full plan: 0.12.0.** The P1 items add provider/caching/config surface and
change the default OCR pipeline and golden outputs; 0.12.0 is the honest
place for that scope.

**Optional 0.11.1 patch:** ship only P0's bounded Surgical decode,
repetition/plausibility guard, tight crop, in-memory crop path, KV-value
chaining and the OCR clipping fix. P0 should not add public API or change
unrelated defaults. If any P0 change cannot avoid a public behaviour decision
or a default-output change beyond a bug fix, move that item to 0.12.0.

Recommendation in one line: **plan the full improvement as 0.12.0; use 0.11.1
only for the urgent, non-breaking Surgical/OCR P0 fixes if an early patch is
wanted.**
