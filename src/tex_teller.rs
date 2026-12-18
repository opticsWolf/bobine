// TexTeller ONNX formula recognition engine.
//
// Architecture: ViT encoder → RoBERTa decoder (autoregressive).
// Models from the first-party unified serving repo
// `opticsWolf/texteller3-onnx` on HuggingFace, downloaded via hf-hub.

use std::borrow::Cow;
use std::path::Path;

use image::DynamicImage;
use ndarray::Array4;
use ort::{inputs, session::Session};
use tokenizers::Tokenizer;
use tracing::info;

use crate::config::ModelPrecision;
use crate::error::{BobineError, Result};

// ---------------------------------------------------------------------------
// Constants (from TexTeller Python source)
// ---------------------------------------------------------------------------

const FIXED_IMG_SIZE: u32 = 448;
const IMAGE_MEAN: f32 = 0.9545467;
const IMAGE_STD: f32 = 0.15394445;
pub(crate) const MAX_TOKENS: usize = 1024;

/// Depth of the TexTeller RoBERTa decoder (drives the 48 past/present KV IOs).
const LAYERS: usize = 12;

/// Decoder attention heads and per-head width, as declared by the merged
/// KV-cache exports. The past/present KV tensors are
/// `[batch, heads, seq, head_dim]`.
const DECODER_HEADS: usize = 16;
const HEAD_DIM: usize = 64;

/// Argmax over one logit row; `fallback` (usually EOS) when the row is empty.
/// Pure helper so the decode policy is unit-testable without a model.
fn argmax_next_token(last: ndarray::ArrayView1<'_, f32>, fallback: i64) -> i64 {
    last.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(idx, _)| idx as i64)
        .unwrap_or(fallback)
}

/// Runaway-repetition guard: stop a decode whose suffix is a short token
/// cycle repeated several times, or whose last 64 tokens contain a token
/// repeated 16+ times / a 4-token n-gram repeated 6+ times (near-periodic
/// loops where spacing tokens vary). Pure helper so the decode policy is
/// unit-testable without a model.
fn has_repetition_loop<T: PartialEq>(tokens: &[T]) -> bool {
    const MAX_PERIOD: usize = 32;
    let n = tokens.len();
    if n < 8 {
        return false;
    }
    for period in 1..=MAX_PERIOD.min(n / 4) {
        let cycles = if period == 1 { 8 } else { 4 };
        if n < period * cycles {
            continue;
        }
        let start = n - period * cycles;
        let cycle = &tokens[start..start + period];
        if (1..cycles).all(|k| {
            let a = start + k * period;
            &tokens[a..a + period] == cycle
        }) {
            return true;
        }
    }
    let window = &tokens[n.saturating_sub(64)..];
    if window.len() >= 16 {
        for i in 0..window.len() {
            let count = window[i..].iter().filter(|t| *t == &window[i]).count();
            if count >= 16 {
                return true;
            }
        }
    }
    if window.len() >= 24 {
        for i in 0..=window.len() - 4 {
            let pat = &window[i..i + 4];
            let mut count = 1;
            for j in i + 1..=window.len() - 4 {
                if &window[j..j + 4] == pat {
                    count += 1;
                    if count >= 6 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Take one `present.*` output as an owned `DynValue` handle (zero-copy Arc
/// clone, not a host tensor extraction) for the next decode step.
fn take_present(
    outputs: &mut ort::session::SessionOutputs<'_>,
    present_names: &[String],
) -> Result<Vec<ort::value::DynValue>> {
    let mut values = Vec::with_capacity(present_names.len());
    for name in present_names {
        let value = outputs
            .remove(name.as_str())
            .ok_or_else(|| BobineError::Ort(format!("{name}: missing decoder output")))?;
        values.push(value);
    }
    Ok(values)
}

/// Full TexTeller pipeline: encoder + decoder + tokenizer.
///
/// Hub-cache alignment: `cache_dir` on every constructor below is the
/// hub-cache root — files resolve into the shared `models--*` layout
/// (no flat copies, no `texteller_int8/` subdir: the int8 variant's own
/// repo gives it its own hub folder, so variants cannot collide).
/// The filename lists are shared with [`crate::engine::OnnxEngine::model_status`]
/// (structural test pins status names == fetch names).
pub struct TexTeller {
    /// Decode step budget (defaults to MAX_TOKENS). Callers may lower it
    /// for small crops: a crop physically cannot contain more math than
    /// its area admits, and the cap stops runaway decodes on garbage
    /// input (measured: a mis-cropped sliver once decoded 2606 chars).
    pub max_tokens: usize,
    encoder: Session,
    decoder: Session,
    tokenizer: Tokenizer,
    bos_token_id: u32,
    eos_token_id: u32,
    /// `true` when the decoder export carries past_key_values/use_cache_branch
    /// inputs (fp32 merged graph); `false` for the int8 community export,
    /// which decodes by full-sequence recompute.
    kv_cache: bool,
}

/// Canonical TexTeller repo (fp32/fp16 single-repo layout).
/// Canonical TexTeller repo: first-party unified serving export
/// (`opticsWolf/texteller3-onnx`) — TexTeller3 files canonical plus
/// OleehyO's merged decoder verbatim (both upstreams proven
/// weight-identical: 480/480 torch tensors equal, ONNX hashes equal).
/// This repo also builds the fp16 pair the upstreams lack, so
/// `ModelPrecision::Fp16` filenames resolve here.
pub(crate) const TEX_TELLER_REPO: &str = "opticsWolf/texteller3-onnx";
/// Pinned hub revision of the unified repo (sha256 manifest in-repo;
/// same HEAD serves fp32, fp16 and int8).
pub(crate) const TEX_TELLER_REV: &str = "5f817336d600ae880205362e16092994aecd01e1";
/// Shared tokenizer filename (fetched per-variant, never shared across
/// repos — each variant reads its own repo root).
pub(crate) const TEX_TELLER_TOKENIZER: &str = "tokenizer.json";
/// Int8 variant: dynamic-int8 pair from the unified serving repo
/// (byte-identical to the Ji-Ha files — sha256-verified against the
/// previously cached blobs). KV-cache interface retained, same as the
/// fp32 merged graph.
pub(crate) const TEX_TELLER_INT8_REPO: &str = "opticsWolf/texteller3-onnx";
/// Pinned hub revision of the unified repo (same HEAD as fp32).
pub(crate) const TEX_TELLER_INT8_REV: &str = "5f817336d600ae880205362e16092994aecd01e1";
/// Int8 variant files (encoder, decoder, tokenizer) — root-level
/// dynamic-int8 pair, no `onnx/` subfolder.
pub(crate) const TEX_TELLER_INT8_FILES: [&str; 3] = [
    "encoder_model_dynamic-int8.onnx",
    "decoder_model_merged_dynamic-int8.onnx",
    "tokenizer.json",
];

/// TexTeller (encoder, decoder, tokenizer) filenames for a precision
/// tier — the single source of truth for fetch and status.
pub(crate) fn texteller_filenames(precision: ModelPrecision) -> [String; 3] {
    let suffix = match precision {
        ModelPrecision::Fp16 => "_fp16",
        ModelPrecision::Fp32 => "",
    };
    [
        format!("encoder_model{suffix}.onnx"),
        format!("decoder_model_merged{suffix}.onnx"),
        TEX_TELLER_TOKENIZER.to_string(),
    ]
}

impl TexTeller {
    /// Download models from HuggingFace Hub and load.
    ///
    /// * `repo` — e.g. `"OleehyO/TexTeller"`
    /// * `cache_dir` — hub-cache root (shared `models--*` layout)
    /// * `precision` — `Fp32` or `Fp16`
    pub fn from_pretrained(
        repo: &str,
        cache_dir: &Path,
        precision: ModelPrecision,
        providers: &[String],
    ) -> Result<Self> {
        Self::from_pretrained_split(repo, cache_dir, precision, None, providers)
    }

    /// Like [`from_pretrained`] but with a separate provider list for the
    /// encoder session (see [`Self::load_with_provider_split`]).
    pub fn from_pretrained_split(
        repo: &str,
        cache_dir: &Path,
        precision: ModelPrecision,
        encoder_providers: Option<&[String]>,
        decoder_providers: &[String],
    ) -> Result<Self> {
        let (owner, name) =
            embroider::parse_owner_name(repo).map_err(|e| BobineError::Ort(e.to_string()))?;

        // Cache-mode fetch through the shared hub cache (no local_dir
        // side-copies, no destination probes): a cached file returns its
        // snapshot path with zero network ("using cached").
        let [enc_name, dec_name, tok_name] = texteller_filenames(precision);
        // Pinned revision for the canonical repo; custom repos float
        // (their SHAs are the caller's business, not ours).
        let revision = (repo == TEX_TELLER_REPO).then_some(TEX_TELLER_REV);
        let encoder_path = crate::hub_cache::hub_fetch(
            cache_dir,
            &owner,
            &name,
            &enc_name,
            "TexTeller encoder",
            revision,
        )?;
        let decoder_path = crate::hub_cache::hub_fetch(
            cache_dir,
            &owner,
            &name,
            &dec_name,
            "TexTeller decoder",
            revision,
        )?;
        let tokenizer_path = crate::hub_cache::hub_fetch(
            cache_dir,
            &owner,
            &name,
            &tok_name,
            "TexTeller tokenizer",
            revision,
        )?;

        Self::load_with_provider_split(
            &encoder_path,
            &decoder_path,
            &tokenizer_path,
            true,
            encoder_providers,
            decoder_providers,
        )
    }

    /// Load the int8 quantized TexTeller exports from the unified serving
    /// repo (~303 MB total). Byte-identical to the former Ji-Ha files
    /// (sha256-verified), and the merged decoder retains the full KV-cache
    /// interface (past_key_values / use_cache_branch / present), so
    /// decoding uses the fast cached path.
    ///
    /// Measured on the 30-formula eval set: ~1.9x faster than fp32 at the
    /// CPU median, at one quarter the download/RAM. Math content survives on
    /// most formulas, but only 10/30 match fp32 exactly; the rest carry
    /// stylistic drift and one collapsed. Do not pair with CUDA (~1.8x
    /// slower than fp32 there).
    pub fn from_pretrained_int8(cache_dir: &Path, providers: &[String]) -> Result<Self> {
        Self::from_pretrained_int8_split(cache_dir, None, providers)
    }

    /// Like [`from_pretrained_int8`] but with a separate provider list for
    /// the encoder session (see [`Self::load_with_provider_split`]).
    pub fn from_pretrained_int8_split(
        cache_dir: &Path,
        encoder_providers: Option<&[String]>,
        decoder_providers: &[String],
    ) -> Result<Self> {
        let (owner, name) = TEX_TELLER_INT8_REPO
            .split_once('/')
            .expect("int8 repo constant is owner/name");

        // Same hub-cache fetch as fp32/fp16 (no `texteller_int8/` subdir:
        // the variant's own repo isolates it in the hub layout).
        let [enc_name, dec_name, tok_name] = TEX_TELLER_INT8_FILES;
        let encoder_path = crate::hub_cache::hub_fetch(
            cache_dir,
            owner,
            name,
            enc_name,
            "TexTeller int8 encoder",
            Some(TEX_TELLER_INT8_REV),
        )?;
        let decoder_path = crate::hub_cache::hub_fetch(
            cache_dir,
            owner,
            name,
            dec_name,
            "TexTeller int8 decoder",
            Some(TEX_TELLER_INT8_REV),
        )?;

        // Tokenizer comes from THIS repository root - never share tokenizer
        // files across model variants.
        let tokenizer_path = crate::hub_cache::hub_fetch(
            cache_dir,
            owner,
            name,
            tok_name,
            "TexTeller int8 tokenizer",
            Some(TEX_TELLER_INT8_REV),
        )?;

        Self::load_with_provider_split(
            &encoder_path,
            &decoder_path,
            &tokenizer_path,
            true,
            encoder_providers,
            decoder_providers,
        )
    }

    /// Load from specific ONNX + tokenizer file paths (merged fp32 graph
    /// with KV-cache support).
    pub fn load_from_paths(
        encoder_path: &Path,
        decoder_path: &Path,
        tokenizer_path: &Path,
        providers: &[String],
    ) -> Result<Self> {
        Self::load_with_provider_split(
            encoder_path,
            decoder_path,
            tokenizer_path,
            true,
            None,
            providers,
        )
    }

    /// Load from explicit paths with per-session execution-provider
    /// selection. `encoder_providers` overrides the providers used for the
    /// ViT encoder session only (`None` = same as `decoder_providers`) —
    /// useful to offload the compute-bound encoder to a GPU while keeping
    /// the latency-bound autoregressive decoder on CPU.
    pub fn load_with_provider_split(
        encoder_path: &Path,
        decoder_path: &Path,
        tokenizer_path: &Path,
        kv_cache: bool,
        encoder_providers: Option<&[String]>,
        decoder_providers: &[String],
    ) -> Result<Self> {
        info!("Loading TexTeller encoder from {}", encoder_path.display());
        let enc_prov = encoder_providers.unwrap_or(decoder_providers);
        let encoder = crate::engine::session_builder(enc_prov)?
            .commit_from_file(encoder_path)
            .map_err(|e| BobineError::Ort(e.to_string()))?;

        info!("Loading TexTeller decoder from {}", decoder_path.display());
        let decoder = crate::engine::session_builder(decoder_providers)?
            .commit_from_file(decoder_path)
            .map_err(|e| BobineError::Ort(e.to_string()))?;

        info!(
            "Loading TexTeller tokenizer from {}",
            tokenizer_path.display()
        );
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| BobineError::Tokenizer(format!("tokenizer load: {e}")))?;

        let bos_token_id = tokenizer
            .token_to_id("<s>")
            .ok_or_else(|| BobineError::Tokenizer("BOS token <s> not found".into()))?;
        let eos_token_id = tokenizer
            .token_to_id("</s>")
            .ok_or_else(|| BobineError::Tokenizer("EOS token </s> not found".into()))?;

        info!(
            bos = bos_token_id,
            eos = eos_token_id,
            vocab = tokenizer.get_vocab_size(true),
            "TexTeller ready"
        );

        Ok(Self {
            encoder,
            decoder,
            tokenizer,
            bos_token_id,
            eos_token_id,
            kv_cache,
            max_tokens: MAX_TOKENS,
        })
    }

    /// Convert a single formula crop image file → LaTeX string.
    pub fn recognize(&mut self, image_path: &Path) -> Result<String> {
        let img =
            image::open(image_path).map_err(|e| BobineError::Ort(format!("image open: {e}")))?;
        self.recognize_image(&img)
    }

    /// Convert an in-memory formula crop → LaTeX string (no PNG round-trip).
    pub fn recognize_image(&mut self, image: &DynamicImage) -> Result<String> {
        self.recognize_image_checked(image)?.ok_or_else(|| {
            BobineError::Ort("TexTeller decode aborted: repetition loop detected".into())
        })
    }

    /// Like [`Self::recognize_image`], but `Ok(None)` when the decoder hit a
    /// repetition loop and was aborted early instead of burning its budget.
    pub(crate) fn recognize_image_checked(
        &mut self,
        image: &DynamicImage,
    ) -> Result<Option<String>> {
        let array = Self::preprocess(image)?;

        // Encode (scoped to release &mut self.encoder before decoder)
        let encoder_hidden = {
            let pixel_value = ort::value::Tensor::from_array(array)
                .map_err(|e| BobineError::Ort(format!("build pixel_values: {e}")))?;
            let encoder_outputs = self
                .encoder
                .run(inputs!["pixel_values" => pixel_value])
                .map_err(|e| BobineError::Ort(e.to_string()))?;
            let enc = encoder_outputs["last_hidden_state"]
                .try_extract_array::<f32>()
                .map_err(|e| BobineError::Ort(format!("encoder output: {e}")))?;
            enc.to_owned()
        };

        let Some(token_ids) = self.autoregressive_decode(&encoder_hidden)? else {
            return Ok(None);
        };
        let latex = self
            .tokenizer
            .decode(&token_ids, true)
            .map_err(|e| BobineError::Tokenizer(format!("tokenizer decode: {e}")))?;
        Ok(Some(latex))
    }

    // ------------------------------------------------------------------
    // Preprocessing
    // ------------------------------------------------------------------

    fn preprocess(img: &DynamicImage) -> Result<Array4<f32>> {
        let rgb = img.to_rgb8();
        let trimmed = Self::trim_white_border_rgb(&rgb);
        let gray = image::imageops::grayscale(&trimmed);

        let (w, h) = gray.dimensions();
        let scale = FIXED_IMG_SIZE as f32 / w.max(h) as f32;
        let new_w = (w as f32 * scale) as u32;
        let new_h = (h as f32 * scale) as u32;

        let resized =
            image::imageops::resize(&gray, new_w, new_h, image::imageops::FilterType::CatmullRom);

        // Match upstream TexTeller: Normalize runs BEFORE padding, so the
        // pad fill must be 0.0 in NORMALIZED space (raw ~243, background
        // white) — not raw black. Array4::zeros already provides that fill;
        // we only write normalized pixels inside the resized content region.
        let mut arr =
            Array4::<f32>::zeros((1, 1, FIXED_IMG_SIZE as usize, FIXED_IMG_SIZE as usize));
        for y in 0..new_h as usize {
            for x in 0..new_w as usize {
                let p = resized.get_pixel(x as u32, y as u32);
                let val = p.0[0] as f32 / 255.0;
                arr[[0, 0, y, x]] = (val - IMAGE_MEAN) / IMAGE_STD;
            }
        }
        Ok(arr)
    }

    fn trim_white_border_rgb(img: &image::RgbImage) -> image::RgbImage {
        let (w, h) = img.dimensions();
        if w == 0 || h == 0 {
            return img.clone();
        }
        let bg = img.get_pixel(0, 0);
        let threshold: i32 = 15;
        let mut min_x = w;
        let mut min_y = h;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        for y in 0..h {
            for x in 0..w {
                let p = img.get_pixel(x, y);
                let dr = (p.0[0] as i32 - bg.0[0] as i32).abs();
                let dg = (p.0[1] as i32 - bg.0[1] as i32).abs();
                let db = (p.0[2] as i32 - bg.0[2] as i32).abs();
                if dr > threshold || dg > threshold || db > threshold {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
            }
        }
        if max_x <= min_x || max_y <= min_y {
            return img.clone();
        }
        let crop_w = max_x - min_x + 1;
        let crop_h = max_y - min_y + 1;
        image::imageops::crop_imm(img, min_x, min_y, crop_w, crop_h).to_image()
    }

    // ------------------------------------------------------------------
    // Autoregressive decode
    // ------------------------------------------------------------------

    fn autoregressive_decode(
        &mut self,
        encoder_hidden: &ndarray::ArrayD<f32>,
    ) -> Result<Option<Vec<u32>>> {
        if self.kv_cache {
            self.autoregressive_decode_kv(encoder_hidden)
        } else {
            self.autoregressive_decode_full(encoder_hidden)
        }
    }

    /// Full-sequence recompute decode for exports without KV-cache inputs
    /// (int8 community export): every step re-runs the whole prefix.
    fn autoregressive_decode_full(
        &mut self,
        encoder_hidden: &ndarray::ArrayD<f32>,
    ) -> Result<Option<Vec<u32>>> {
        use ort::value::{Tensor, TensorRef};

        let enc_value = Tensor::from_array(encoder_hidden.clone())
            .map_err(|e| BobineError::Ort(format!("build encoder states: {e}")))?;
        let mut token_ids: Vec<i64> = vec![self.bos_token_id as i64];
        let mut finished = false;

        for _step in 0..self.max_tokens {
            let ids_ref =
                TensorRef::from_array_view(([1i64, token_ids.len() as i64], token_ids.as_slice()))
                    .map_err(|e| BobineError::Ort(format!("build input_ids: {e}")))?;
            let inputs: Vec<(Cow<'_, str>, ort::session::SessionInputValue<'_>)> = vec![
                (Cow::Borrowed("input_ids"), ids_ref.into()),
                (Cow::Borrowed("encoder_hidden_states"), (&enc_value).into()),
            ];
            let mut outputs = self
                .decoder
                .run(inputs)
                .map_err(|e| BobineError::Ort(e.to_string()))?;

            let logits_val = outputs
                .remove("logits")
                .ok_or_else(|| BobineError::Ort("decoder output: missing logits".into()))?;
            let logits = logits_val
                .try_extract_array::<f32>()
                .map_err(|e| BobineError::Ort(format!("decoder output: {e}")))?;
            let seq_len = logits.shape()[1];
            let next_token = argmax_next_token(
                logits.slice(ndarray::s![0, seq_len - 1, ..]),
                self.eos_token_id as i64,
            );

            token_ids.push(next_token);
            if next_token == self.eos_token_id as i64 {
                finished = true;
                break;
            }
            if has_repetition_loop(&token_ids) {
                return Ok(None);
            }
        }
        if !finished {
            return Ok(None);
        }
        Ok(Some(token_ids.into_iter().map(|t| t as u32).collect()))
    }

    /// KV-cache decode (fp32 merged graph). Prefill runs with the false
    /// branch and captures the cross-attention caches; cached steps chain
    /// the decoder's `present.*` `DynValue` handles straight back as the next
    /// `past_key_values.*` inputs without extracting or copying to host.
    fn autoregressive_decode_kv(
        &mut self,
        encoder_hidden: &ndarray::ArrayD<f32>,
    ) -> Result<Option<Vec<u32>>> {
        use ort::value::{DynValue, Tensor, TensorRef};

        // KV-cache decode via decoder_model_merged.onnx:
        //
        // Step 0 (prefill): feed the whole prompt with empty past and
        // `use_cache_branch=false`; the graph computes every position from
        // scratch AND emits `present.*` caches. The empty past tensors are
        // mandatory for the fp16 export (hoisted entry Casts), harmless
        // for fp32/int8.
        //
        // Steps 1..: feed only the newest token plus the previous `present.*`
        // as `past_key_values.*` with `use_cache_branch=true` — O(1) per step
        // instead of re-running the whole prefix.

        // Static names: 24 decoder + 24 encoder entries, built once per crop
        // (not formatted per token). Input and output names pair by index.
        let mut dec_past_names = Vec::with_capacity(LAYERS * 2);
        let mut dec_present_names = Vec::with_capacity(LAYERS * 2);
        let mut enc_past_names = Vec::with_capacity(LAYERS * 2);
        let mut enc_present_names = Vec::with_capacity(LAYERS * 2);
        let mut all_past_names = Vec::with_capacity(LAYERS * 4);
        for i in 0..LAYERS {
            for kv in ["key", "value"] {
                let dec_past = format!("past_key_values.{i}.decoder.{kv}");
                let dec_present = format!("present.{i}.decoder.{kv}");
                let enc_past = format!("past_key_values.{i}.encoder.{kv}");
                let enc_present = format!("present.{i}.encoder.{kv}");
                all_past_names.push(dec_past.clone());
                all_past_names.push(enc_past.clone());
                dec_past_names.push(dec_past);
                dec_present_names.push(dec_present);
                enc_past_names.push(enc_past);
                enc_present_names.push(enc_present);
            }
        }

        // Encoder hidden states never change across steps: build once and
        // borrow every step (the old code re-copied ~2.4 MB per step).
        let enc_value = Tensor::from_array(encoder_hidden.clone())
            .map_err(|e| BobineError::Ort(format!("build encoder states: {e}")))?;
        let true_flag = Tensor::from_array(ndarray::arr1(&[true]))
            .map_err(|e| BobineError::Ort(format!("build flag: {e}")))?;
        let false_flag = Tensor::from_array(ndarray::arr1(&[false]))
            .map_err(|e| BobineError::Ort(format!("build flag: {e}")))?;

        // The one-token input buffer is reused every step (prefill feeds
        // BOS, cached steps feed the newest token).
        let mut ids_buf = ndarray::arr2(&[[self.bos_token_id as i64]]);
        let mut token_ids: Vec<u32> = vec![self.bos_token_id];

        // CAUTION (verified against the real model): the true branch emits a
        // *broken* encoder cache (zero-batch tensors) — cross-attention K/V
        // are therefore captured from the false-branch prefill ONCE and
        // pinned for the whole decode; only the decoder self-attention caches
        // roll forward step by step.
        let mut dec_cache: Vec<DynValue> = Vec::with_capacity(LAYERS * 2);
        let mut enc_cache: Vec<DynValue> = Vec::with_capacity(LAYERS * 2);
        let mut finished = false;

        for step in 0..self.max_tokens {
            let prefill = step == 0;
            let mut inputs: Vec<(Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
                Vec::with_capacity(3 + LAYERS * 4);
            {
                let ids_ref = TensorRef::from_array_view(ids_buf.view())
                    .map_err(|e| BobineError::Ort(format!("build input_ids: {e}")))?;
                inputs.push((Cow::Borrowed("input_ids"), ids_ref.into()));
                inputs.push((Cow::Borrowed("encoder_hidden_states"), (&enc_value).into()));
                inputs.push((
                    Cow::Borrowed("use_cache_branch"),
                    if prefill {
                        (&false_flag).into()
                    } else {
                        (&true_flag).into()
                    },
                ));
            }

            if prefill {
                // Every merged export declares all 48 past_key_values.* as
                // inputs; feed empty `[1, heads, 0, head_dim]` caches.
                for name in &all_past_names {
                    let empty = Tensor::from_array(ndarray::Array4::<f32>::zeros((
                        1,
                        DECODER_HEADS,
                        0,
                        HEAD_DIM,
                    )))
                    .map_err(|e| BobineError::Ort(format!("build empty past cache: {e}")))?;
                    inputs.push((Cow::Borrowed(name.as_str()), empty.into()));
                }
            } else {
                // Encoder caches are pinned read-only views; decoder caches
                // are moved ownership-free into the session run as `DynValue`s.
                for (name, value) in enc_past_names.iter().zip(enc_cache.iter()) {
                    inputs.push((Cow::Borrowed(name.as_str()), value.into()));
                }
                let old_dec = std::mem::take(&mut dec_cache);
                for (name, value) in dec_past_names.iter().zip(old_dec) {
                    inputs.push((Cow::Borrowed(name.as_str()), value.into()));
                }
            }

            let mut outputs = self
                .decoder
                .run(inputs)
                .map_err(|e| BobineError::Ort(e.to_string()))?;

            let logits_val = outputs
                .remove("logits")
                .ok_or_else(|| BobineError::Ort("decoder output: missing logits".into()))?;
            let next_token = {
                let logits = logits_val
                    .try_extract_array::<f32>()
                    .map_err(|e| BobineError::Ort(format!("decoder output: {e}")))?;
                let seq_len = logits.shape()[1];
                argmax_next_token(
                    logits.slice(ndarray::s![0, seq_len - 1, ..]),
                    self.eos_token_id as i64,
                )
            };

            token_ids.push(next_token as u32);
            if next_token == self.eos_token_id as i64 {
                finished = true;
                break;
            }
            if has_repetition_loop(&token_ids) {
                return Ok(None);
            }
            if step + 1 >= self.max_tokens {
                break;
            }

            // Chain present.* handles into the next step. The encoder caches
            // are captured once from prefill (see note above).
            dec_cache = take_present(&mut outputs, &dec_present_names)?;
            if prefill {
                enc_cache = take_present(&mut outputs, &enc_present_names)?;
            }
            ids_buf[[0, 0]] = next_token;
        }
        if !finished {
            // Budget exhausted without EOS: treat as a failed/runaway decode
            // rather than splicing a truncated prefix.
            return Ok(None);
        }
        Ok(Some(token_ids))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Create a minimal test image (white 100x100, draws a black rectangle)
    fn test_image() -> image::DynamicImage {
        let mut img = image::RgbImage::new(100, 100);
        for y in 0..100 {
            for x in 0..100 {
                img.put_pixel(x, y, image::Rgb([255, 255, 255]));
            }
        }
        // Draw a black formula-like rectangle
        for y in 20..80 {
            for x in 10..90 {
                img.put_pixel(x, y, image::Rgb([0, 0, 0]));
            }
        }
        image::DynamicImage::ImageRgb8(img)
    }

    #[test]
    fn preprocess_output_shape() {
        let img = test_image();
        let tensor = TexTeller::preprocess(&img).unwrap();
        assert_eq!(tensor.shape(), &[1, 1, 448, 448]);
    }

    #[test]
    fn preprocess_values_in_range() {
        let img = test_image();
        let tensor = TexTeller::preprocess(&img).unwrap();
        for v in tensor.iter() {
            assert!(*v > -10.0 && *v < 10.0, "normalized value {v} out of range");
        }
    }

    #[test]
    fn repetition_loop_detects_periodic_and_near_periodic_suffixes() {
        // Four repeats of a 3-token cycle is a runaway decode.
        let looped: Vec<u32> = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3].to_vec();
        assert!(has_repetition_loop(&looped));
        // Single-token loops need eight repeats (matrices can repeat `\\` a
        // few times legitimately).
        assert!(!has_repetition_loop(&[7; 7]));
        assert!(has_repetition_loop(&[7; 8]));
        // Near-periodic loop where one token varies each cycle (the Surgical
        // `\mbox{s}\mbox{\not\!\!\!/}` golden runaway).
        let variants = [8u32, 5049, 7067];
        let mut near = Vec::new();
        for k in 0..10 {
            near.extend_from_slice(&[667, 2587, 880, 9660, variants[k % 3]]);
        }
        assert!(has_repetition_loop(&near));
        // Normal formula token runs are not loops.
        let normal = [0, 12, 4, 91, 12, 4, 7, 33, 44, 55, 66, 77, 88, 99];
        assert!(!has_repetition_loop(&normal));
        assert!(!has_repetition_loop(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
    }

    #[test]
    fn trim_white_border_crops() {
        let mut img = image::RgbImage::new(200, 200);
        for y in 0..200 {
            for x in 0..200 {
                img.put_pixel(x, y, image::Rgb([255, 255, 255]));
            }
        }
        // Black blob in center
        for y in 50..150 {
            for x in 50..150 {
                img.put_pixel(x, y, image::Rgb([0, 0, 0]));
            }
        }
        let trimmed = TexTeller::trim_white_border_rgb(&img);
        assert!(trimmed.width() < 200);
        assert!(trimmed.height() < 200);
        assert!(trimmed.width() >= 100);
        assert!(trimmed.height() >= 100);
    }

    #[test]
    fn trim_white_border_all_white() {
        let mut img = image::RgbImage::new(50, 50);
        for y in 0..50 {
            for x in 0..50 {
                img.put_pixel(x, y, image::Rgb([255, 255, 255]));
            }
        }
        let trimmed = TexTeller::trim_white_border_rgb(&img);
        assert_eq!(trimmed.width(), 50); // unchanged when all same color
        assert_eq!(trimmed.height(), 50);
    }

    #[test]
    fn argmax_next_token_picks_max_or_fallback() {
        let logits = ndarray::arr2(&[[0.1f32, 2.0, 0.5]]);
        assert_eq!(argmax_next_token(logits.slice(ndarray::s![0, ..]), -1), 1);
        let empty = ndarray::Array1::<f32>::zeros(0);
        assert_eq!(argmax_next_token(empty.view(), 7), 7);
    }

    /// Guard for repo moves: loads the fp32 serving trio from the pinned
    /// unified repo (`TEX_TELLER_REPO` @ `TEX_TELLER_REV`) — download +
    /// session build, no inference. Ignored by default: downloads ~1.3GB
    /// once per machine (honors `BOBINE_TEX_TELLER_CACHE`, else the shared
    /// hub cache) and needs the ORT dylib like every other model test.
    /// Run: `ORT_DYLIB_PATH=<ort> cargo test --lib -- --ignored
    /// unified_repo_fp32_loads`.
    #[test]
    #[ignore = "downloads ~1.3GB once; guards TexTeller repo moves"]
    fn unified_repo_fp32_loads() {
        let cache = std::env::var("BOBINE_TEX_TELLER_CACHE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| hf_hub::resolve_cache_dir());
        let cpu = vec!["CPUExecutionProvider".to_string()];
        let tt = TexTeller::from_pretrained(TEX_TELLER_REPO, &cache, ModelPrecision::Fp32, &cpu)
            .expect("fp32 trio loads from the unified repo");
        // Construction succeeded (sessions built, tokenizer loaded):
        // the serving path is intact.
        assert!(tt.max_tokens > 0);
    }
}
