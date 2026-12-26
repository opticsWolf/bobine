// HybridConverter — pdf_oxide fast path + ONNX heavy passes.
//
// Matches Python `bobine/converter.py` line-for-line where possible.

use std::path::Path;

use base64::Engine as _;
use image::DynamicImage;
use pdf_oxide::geometry::Rect;
use tracing::{info, warn};

use crate::config::{ConverterConfig, ImageMode, RoutingMode, TableBackend};
use crate::engine::OnnxEngine;
use crate::error::{BobineError, Result};
use crate::format::{InputFormat, looks_like_jats_article};
use crate::ir::{
    BBox, ConvertedIr, Item, MathSplice, Node, NodeDraft, NodeId, PageRender, Provenance,
    display_latex_from_markdown, picture_src_from_markdown,
};
use crate::math_source::{EmbeddedFile, MathOrigin, MathSourceReport, MathSpan};
use crate::pdf_source::{PdfDocumentSource, PdfSource, SourceChar, SourceDrawing};
use crate::progress::{Phase, PhaseEvent};
use crate::rapid_layout::LayoutRegion;
use crate::rapid_ocr::OcrLine;
use crate::render_gate::{
    GateAction, RenderGateStats, gate_tokens, render_gate_decision, version_in_scope, word_jaccard,
};
use crate::report::{ConversionReport, ConvertedOutput, IssueKind, PageIssue, RunStatus, Stage};

/// Progress, cancellation and phase hooks for long-running conversions.
///
/// Build it with [`ProgressHooks::new`] (or [`Default`]) and the `with_*`
/// methods. `#[non_exhaustive]` since 0.11, so a new hook is not a breaking
/// release; the fields stay `pub` for reading and replacing.
///
/// - `should_continue`: return `false` to stop after the current page.
/// - `on_page`: called as `(page_index, page_count)` (0-based index).
/// - `on_phase`: called as `(phase, event)` around each phase of the run —
///   see [`Phase`] for the exact contract.
#[non_exhaustive]
pub struct ProgressHooks<'a> {
    /// Cancellation gate, asked before every page.
    pub should_continue: Box<dyn Fn() -> bool + 'a>,
    /// Per-page progress callback.
    pub on_page: Box<dyn Fn(usize, usize) + 'a>,
    /// Coarse phase callback ([`Phase`] + [`PhaseEvent`]).
    pub on_phase: Box<dyn Fn(Phase, PhaseEvent) + 'a>,
}

impl Default for ProgressHooks<'_> {
    fn default() -> Self {
        Self {
            should_continue: Box::new(|| true),
            on_page: Box::new(|_, _| {}),
            on_phase: Box::new(|_, _| {}),
        }
    }
}

impl<'a> ProgressHooks<'a> {
    /// Hooks that observe nothing and never cancel — the same as
    /// [`Default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the cancellation gate.
    pub fn with_should_continue(mut self, f: impl Fn() -> bool + 'a) -> Self {
        self.should_continue = Box::new(f);
        self
    }

    /// Replace the per-page callback.
    pub fn with_on_page(mut self, f: impl Fn(usize, usize) + 'a) -> Self {
        self.on_page = Box::new(f);
        self
    }

    /// Replace the phase callback.
    pub fn with_on_phase(mut self, f: impl Fn(Phase, PhaseEvent) + 'a) -> Self {
        self.on_phase = Box::new(f);
        self
    }
}

/// Emit one phase event through the caller's `on_phase` hook.
fn emit_phase(hooks: &ProgressHooks<'_>, phase: Phase, event: PhaseEvent) {
    (hooks.on_phase)(phase, event);
}

/// Per-run state of the [`Phase::LoadModels`] pair.
///
/// Models load lazily on the first page that takes the ONNX path, so the pair
/// is emitted from there and only once per run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum ModelsPhase {
    /// Nothing emitted yet in this run.
    #[default]
    Pending,
    /// `Started` emitted; waiting for the load that completes it.
    Started,
    /// Pair emitted; the run reuses the sessions from here on.
    Done,
}

// ---------------------------------------------------------------------------
// Constants

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const MATH_FONT_KEYWORDS: &[&str] = &[
    "cmmi", "cmsy", "cmex", "msam", "msbm", "math", "symbol", "mathjax", "stix", "xits", "asana",
    "euclid",
];

const MATH_UNICODE_RANGES: &[(u32, u32)] = &[
    (0x0370, 0x03FF),
    (0x2200, 0x22FF),
    (0x2A00, 0x2AFF),
    (0x27C0, 0x27EF),
    (0x2980, 0x29FF),
    (0x1D400, 0x1D7FF),
];

const MONO_FONT_KEYWORDS: &[&str] = &[
    "mono",
    "courier",
    "consol",
    "menlo",
    "inconsolata",
    "sourcecode",
    "dejavu sans mono",
    "fixed",
    "terminal",
];

/// Region claiming priority for overlap dedup: lower claims first, so
/// specific routing wins the text under overlapping boxes. Must mirror the
/// routing order in `full_structure_page_markdown` (caption checked before
/// table/math, so `table_caption`/`formula_caption` route to plain text).
const CLAIM_MATH: u8 = 0;
const CLAIM_TABLE: u8 = 1;
const CLAIM_CAPTION: u8 = 2;
const CLAIM_TEXT: u8 = 3;
const CLAIM_NONE: u8 = 9; // figure/image: emits crops, never claims text

fn region_claim_priority(label: &str) -> u8 {
    let l = label.to_lowercase();
    if l.contains("caption") || l.contains("footnote") {
        CLAIM_CAPTION
    } else if l.contains("figure_title") || l.contains("table_title") {
        // Caption line of a figure/table (PP-DocLayout_plus-L taxonomy),
        // not a figure: owns glyphs, emits text, suppressible by claims.
        CLAIM_CAPTION
    } else if l.contains("table") {
        CLAIM_TABLE
    } else if MATH_LAYOUT_LABELS.iter().any(|k| l.contains(k)) {
        CLAIM_MATH
    } else if l.contains("figure")
        || l.contains("image")
        || l.contains("chart")
        || l.contains("seal")
    {
        CLAIM_NONE
    } else {
        CLAIM_TEXT
    }
}

const MATH_LAYOUT_LABELS: &[&str] = &[
    "equation",
    "display_formula",
    "inline_formula",
    "isolate_formula",
    "formula",
];

// ---------------------------------------------------------------------------
// Glyph ownership (extracted from `full_structure_page_markdown`)
//
// Overlap dedup happens at GLYPH level, not rectangle level: every
// character of the page is assigned to exactly one owning region — the
// region with the largest overlap over that glyph, ties broken by claim
// priority (specific routing before generic: math > table > caption >
// text), then reading order. Figure regions never own glyphs: they emit
// crops, not text. See the longer rationale at the call site.
// ---------------------------------------------------------------------------

/// Claim order + rank lookup for a sorted region list.
/// Earlier claim_order position = more specific routing = wins ties.
fn claim_ranks(sorted: &[crate::rapid_layout::LayoutRegion]) -> (Vec<usize>, Vec<usize>) {
    let mut claim_order: Vec<usize> = (0..sorted.len()).collect();
    claim_order.sort_by(|&a, &b| {
        region_claim_priority(&sorted[a].label)
            .cmp(&region_claim_priority(&sorted[b].label))
            .then_with(|| {
                sorted[a]
                    .y0
                    .partial_cmp(&sorted[b].y0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        sorted[a]
                            .x0
                            .partial_cmp(&sorted[b].x0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            })
    });
    let mut rank = vec![0usize; sorted.len()];
    for (pos, &i) in claim_order.iter().enumerate() {
        rank[i] = pos;
    }
    (claim_order, rank)
}

/// Each char belongs to its argmax-overlap non-figure region; ties break
/// toward the earlier claim_order position (`rank`). Layout coords are
/// render pixels; char boxes are scaled up by `scale` (dpi / 72).
/// pdf_oxide reports char boxes in PDF-native bottom-up points, but the
/// render, layout regions, crop bounds, and POTATR boxes are all top-down.
/// Flip once per page so every render-space comparison below agrees.
/// (Verified 2026-11-07 on PyMuPDF/PLOS/arxiv PDFs: a top-of-page title
/// glyph reports y=692 on a 792pt page. pdf_oxide-writer files report the
/// same bottom-up convention.)
/// Convert a PDF-native bottom-up rectangle (points) to top-down points.
fn flip_rect_topdown(rect: Rect, page_h: f32) -> Rect {
    Rect::new(
        rect.x,
        page_h - rect.y - rect.height,
        rect.width,
        rect.height,
    )
}

fn flip_chars_topdown(chars: &mut [SourceChar], page_h: f32) {
    for c in chars.iter_mut() {
        c.bbox = flip_rect_topdown(c.bbox, page_h);
    }
}

fn assign_glyph_owners(
    page_chars: &[SourceChar],
    sorted: &[crate::rapid_layout::LayoutRegion],
    rank: &[usize],
    scale: f32,
) -> Vec<Option<usize>> {
    let mut glyph_owner: Vec<Option<usize>> = vec![None; page_chars.len()];
    for (ci, c) in page_chars.iter().enumerate() {
        let mut best: Option<(f32, usize)> = None; // (overlap area px², region idx)
        for (ri, region) in sorted.iter().enumerate() {
            if region_claim_priority(&region.label) == CLAIM_NONE {
                continue;
            }
            let iw =
                region.x1.min((c.bbox.x + c.bbox.width) * scale) - region.x0.max(c.bbox.x * scale);
            if iw <= 0.0 {
                continue;
            }
            let ih =
                region.y1.min((c.bbox.y + c.bbox.height) * scale) - region.y0.max(c.bbox.y * scale);
            if ih <= 0.0 {
                continue;
            }
            let area = iw * ih;
            let take = match best {
                None => true,
                Some((ba, bri)) => {
                    area > ba || ((area - ba).abs() <= ba * 1e-6 && rank[ri] < rank[bri])
                }
            };
            if take {
                best = Some((area, ri));
            }
        }
        if let Some((_, ri)) = best {
            glyph_owner[ci] = Some(ri);
        }
    }
    glyph_owner
}

// ---------------------------------------------------------------------------
// Region dispatch context (P0 follow-up)
//
// The per-region arms (`caption/figure/text/table/math_block`) all read the
// same page-level inputs. Bundling the immutable ones here drops the
// 10–14 parameter lists to 2–4; the mutable handles (`engine`, `pdf`,
// `page_math_boxes`, `page_ocr`, `blocks`) stay explicit parameters so
// the borrow checker — and the reader — can see the mutation surface.
// ---------------------------------------------------------------------------
struct RegionCtx<'a> {
    config: &'a ConverterConfig,
    page_chars: &'a [SourceChar],
    sorted: &'a [LayoutRegion],
    region_lines: &'a [Vec<Vec<usize>>],
    scale: f32,
    img: &'a DynamicImage,
    dpi: u32,
    work_dir: &'a Path,
    page_index: usize,
    assets: &'a [EmbeddedAsset],
    median_char_h: f32,
    line_height: f32,
}

/// Layout region rectangle (render pixels) → PDF points.
fn layout_region_rect_pts(region: &LayoutRegion, scale: f32) -> Rect {
    Rect::new(
        region.x0 / scale,
        region.y0 / scale,
        (region.x1 - region.x0) / scale,
        (region.y1 - region.y0) / scale,
    )
}

/// Caption/footnote pre-route (extracted from the dispatch loop).
/// Caption labels describe OTHER regions, so they always render as plain
/// text. Returns `Some(text)` when the region owns non-empty text (caller
/// pushes it and `continue`s); `None` lets dispatch fall through to the
/// label chain — this preserves the inline behavior, including the edge
/// case where an empty caption (e.g. `table_caption`) still reaches the
/// table arm below. The check must precede the math/table/figure routes
/// because e.g. "formula" substring-matches "formula_caption".
fn caption_block(page_chars: &[SourceChar], lines: &[Vec<usize>], lab: &str) -> Option<String> {
    // `figure_title` is the caption line of a figure (PP-DocLayout_plus-L
    // taxonomy), not a figure: it owns glyphs and emits text.
    if !(lab.contains("caption")
        || lab.contains("footnote")
        || lab.contains("figure_title")
        || lab.contains("table_title"))
    {
        return None;
    }
    let text = region_lines_to_text(page_chars, lines);
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Resolve a work-dir-relative figure path to its markdown src: plain
/// link by default, or a `data:` URI when `ImageMode::EmbedBase64`
/// and the file fits `max_embed_bytes` (larger figures stay links —
/// data URIs bloat/diff badly). Unit-tested (no ONNX).
fn figure_src(work_dir: &Path, rel: &str, render: &crate::config::RenderOpts) -> String {
    if render.image_mode != ImageMode::EmbedBase64 {
        return rel.to_string();
    }
    // `/`-joined rel paths resolve fine on Windows too.
    let path = work_dir.join(rel);
    let bytes = std::fs::read(&path).unwrap_or_default();
    if bytes.is_empty() || bytes.len() > render.max_embed_bytes {
        return rel.to_string();
    }
    let mime = match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("svg") => "image/svg+xml",
        _ => "image/png",
    };
    format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&bytes)
    )
}
/// Figure/image arm (extracted from the dispatch loop). Returns the markdown
/// image link (`Some`) or `None` when neither an embedded raster nor a
/// render crop could be produced. Terminal: no fall-through — `None` simply
/// emits nothing for this region.
fn figure_block(ctx: &RegionCtx<'_>, bbox: Rect, block_no: usize) -> Option<String> {
    // Caption association: the nearest caption region (below or above
    // within ~3 line heights) becomes the alt text.
    let cap_alt = nearby_caption_text(
        ctx.sorted,
        ctx.region_lines,
        ctx.page_chars,
        &bbox,
        ctx.scale,
        3.0 * ctx.median_char_h,
    )
    .and_then(|t| caption_alt(&t, 120));
    let mk_img = |src: &str| match &cap_alt {
        Some(a) => format!("![{}]({})", a, src),
        None => format!("![]({})", src),
    };
    let mk_img_src = |rel: &str| mk_img(&figure_src(ctx.work_dir, rel, &ctx.config.render));
    // Prefer the ORIGINAL embedded raster when this region covers it
    // (≥ 60% of the raster inside the box): lossless bytes at native
    // resolution beat a 300-dpi render crop that bakes in surrounding
    // content. Crops remain for vector/mixed art. Decoration-sized
    // assets are excluded from matching.
    let matched = best_embedded_match(&bbox, ctx.assets, 0.6)
        .and_then(|ai| ctx.assets.get(ai))
        .filter(|a| {
            a.bbox_pts.is_some_and(|b| {
                (b.width as f64) * (b.height as f64) >= ctx.config.render.min_figure_area_pts
            })
        });
    if let Some(a) = matched {
        info!(
            "page {}: figure → embedded asset {}",
            ctx.page_index + 1,
            a.rel_path
        );
        return Some(mk_img_src(&a.rel_path));
    }
    if let Some(crop) = crop_image(ctx.img, bbox, ctx.dpi, 0.0) {
        // Page-scoped structured name: every page restarts its block
        // counter and all pages share one asset tree.
        let p = ctx
            .work_dir
            .join(&ctx.config.render.image_output_dir)
            .join(format!("p{}", ctx.page_index))
            .join(format!("crop{}.png", block_no));
        std::fs::create_dir_all(p.parent().unwrap()).ok();
        if crop.save(&p).is_ok() {
            let rel = format!(
                "{}/p{}/{}",
                ctx.config.render.image_output_dir,
                ctx.page_index,
                p.file_name().unwrap().to_string_lossy()
            );
            return Some(mk_img_src(&rel));
        }
    }
    None
}

/// Page-level OCR state: detection + recognition run once on the full
/// rendered page on first need; lines are then assigned to regions/table
/// crops by geometry, each claimed at most once.
#[derive(Default)]
struct PageOcr {
    lines: Option<Vec<OcrLine>>,
    claimed: Vec<bool>,
}

impl PageOcr {
    /// Lazily run OCR on the full page image (once per page).
    fn ensure_lines(&mut self, img: &DynamicImage, engine: &mut OnnxEngine, page_index: usize) {
        if self.lines.is_some() {
            return;
        }
        match engine.ocr_lines(img) {
            Ok(lines) => {
                self.claimed = vec![false; lines.len()];
                self.lines = Some(lines);
            }
            Err(e) => {
                warn!("page {}: page OCR failed ({e})", page_index + 1);
                self.claimed.clear();
                self.lines = Some(Vec::new());
            }
        }
    }

    /// OCR lines whose boxes belong to `region` (render-pixel coordinates),
    /// in page reading order, marking them claimed.
    fn take_lines_for_region(&mut self, region: &LayoutRegion) -> Vec<OcrLine> {
        let Some(lines) = self.lines.as_ref() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            if !self.claimed[i] && ocr_line_belongs_to_region(line, region) {
                self.claimed[i] = true;
                out.push(line.clone());
            }
        }
        out
    }
}

/// Axis-aligned bounding box of a detected OCR line.
fn ocr_line_bbox(line: &OcrLine) -> (f32, f32, f32, f32) {
    let x0 = line
        .box_points
        .iter()
        .map(|p| p[0])
        .fold(f32::MAX, f32::min);
    let y0 = line
        .box_points
        .iter()
        .map(|p| p[1])
        .fold(f32::MAX, f32::min);
    let x1 = line
        .box_points
        .iter()
        .map(|p| p[0])
        .fold(f32::NEG_INFINITY, f32::max);
    let y1 = line
        .box_points
        .iter()
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max);
    (x0, y0, x1, y1)
}

/// A line belongs to a layout region when at least half its bbox overlaps
/// the region or its center falls inside it.
fn ocr_line_belongs_to_region(line: &OcrLine, region: &LayoutRegion) -> bool {
    let (x0, y0, x1, y1) = ocr_line_bbox(line);
    let area = ((x1 - x0) * (y1 - y0)).max(1e-6);
    let ix0 = x0.max(region.x0);
    let iy0 = y0.max(region.y0);
    let ix1 = x1.min(region.x1);
    let iy1 = y1.min(region.y1);
    if ix1 > ix0 && iy1 > iy0 && ((ix1 - ix0) * (iy1 - iy0)) / area >= 0.5 {
        return true;
    }
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    cx >= region.x0 && cx <= region.x1 && cy >= region.y0 && cy <= region.y1
}

/// Text arm (extracted from the dispatch loop): prefer the PDF text layer,
/// fall back to page-level OCR for scanned pages. Returns the block text
/// (`Some`) or `None` when the region yields nothing. Terminal: no
/// fall-through.
fn text_block(
    ctx: &RegionCtx<'_>,
    engine: &mut OnnxEngine,
    ri: usize,
    page_ocr: &mut PageOcr,
) -> Option<String> {
    let lines = &ctx.region_lines[ri];
    let region = &ctx.sorted[ri];
    let lab = region.label.to_lowercase();
    let text = region_lines_to_text(ctx.page_chars, lines);
    if !text.trim().is_empty() {
        let mut t = text;
        if lab.contains("title") {
            t = format!("## {}", t);
        }
        return Some(t);
    }
    // OCR fallback for scanned pages (no text layer → no glyph ownership).
    page_ocr.ensure_lines(ctx.img, engine, ctx.page_index);
    let ocr_lines = page_ocr.take_lines_for_region(region);
    let t: String = ocr_lines
        .into_iter()
        .map(|l| l.text)
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if !t.trim().is_empty() {
        let mut t = t;
        if lab.contains("title") {
            t = format!("## {}", t);
        }
        return Some(t);
    }
    None
}

/// Table arm (extracted from the dispatch loop). Always returns exactly one
/// block: structured text-layer extraction → unstructured line dump →
/// scanned OCR + SLANet-plus → `[table: …]` placeholder.
/// One anchored POTATR table: markdown emitted in place of a suppressed region.
#[derive(Debug, Default)]
struct PotatrPrepass {
    /// Claimed tables (score ≥ `potatr_node_threshold`), top-to-bottom.
    tables: Vec<crate::rapid_potatr::PotatrTable>,
    /// Regions skipped in dispatch (IoU > `potatr_suppress_iou` vs a claim).
    suppressed: Vec<bool>,
    /// Per region: table indices emitted in its place (top-to-bottom).
    anchors: Vec<Vec<usize>>,
    /// Tables with no overlapping region: appended after seam repair.
    trailing: Vec<usize>,
}

/// POTATR page pre-pass (P2). Returns claims, or an empty pre-pass when the
/// backend, the word gate, or the forward pass says not to.
// Eight stage inputs are threaded from region dispatch; grouping them would
// add a struct just for this call, for a pure style lint.
#[allow(clippy::too_many_arguments)]
fn potatr_prepass(
    config: &ConverterConfig,
    engine: &mut OnnxEngine,
    img: &DynamicImage,
    page_chars: &[SourceChar],
    sorted: &[LayoutRegion],
    glyph_owner: &[Option<usize>],
    scale: f32,
    page_index: usize,
) -> PotatrPrepass {
    let empty = || PotatrPrepass {
        suppressed: vec![false; sorted.len()],
        anchors: vec![Vec::new(); sorted.len()],
        ..Default::default()
    };
    if !config.routing.use_onnx {
        return empty();
    }
    if !matches!(
        config.models.table_backend,
        TableBackend::Potatr | TableBackend::Auto
    ) {
        return empty();
    }
    let tokens = potatr_page_tokens(page_chars, sorted, glyph_owner, scale);
    if tokens.len() < crate::rapid_potatr::POTATR_MIN_WORDS {
        return empty();
    }
    let outputs = match engine.recognize_page_tables(img) {
        Ok(o) => o,
        Err(e) => {
            warn!(
                "page {}: potatr forward failed ({e}); falling back to region arms",
                page_index + 1
            );
            return empty();
        }
    };
    let mut tables = crate::rapid_potatr::tables_from_outputs(
        &outputs.node_logits,
        &outputs.boxes,
        &outputs.edge_logits,
        &tokens,
        outputs.geometry.orig_w as f32,
        outputs.geometry.orig_h as f32,
        config.models.potatr_edge_threshold,
    );
    // Final claim filter (internal refinement keeps the reference 0.8
    // fixed for fidelity; see `class_threshold`).
    tables.retain(|t| t.score >= config.models.potatr_node_threshold);
    // Claim-quality gate: a table is only as good as its words. Tables with
    // no structure, too few words in the rect (text-layer holes on
    // CID-corrupt papers), or too little cell text fall back to the region
    // arms (OCR dump / SLANet) instead of suppressing them — suppressing a
    // textless claim destroys content (P2 chem-olive diagnosis).
    tables.retain(|t| {
        if t.cells.is_empty() {
            return false;
        }
        let in_rect = tokens
            .iter()
            .filter(|tok| crate::rapid_potatr::iob(&tok.bbox, &t.bbox) >= 0.5)
            .count();
        if in_rect < crate::rapid_potatr::POTATR_MIN_TABLE_WORDS {
            return false;
        }
        let filled = t
            .cells
            .iter()
            .filter(|c| !c.cell_text.trim().is_empty())
            .count();
        filled as f32 / t.cells.len() as f32 >= config.models.potatr_min_text_fill
    });
    if tables.is_empty() {
        return empty();
    }
    // Top-to-bottom claim order for deterministic emission.
    tables.sort_by(|a, b| {
        a.bbox[1]
            .partial_cmp(&b.bbox[1])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    info!(
        "page {}: potatr claims {} table(s) ({} words)",
        page_index + 1,
        tables.len(),
        tokens.len()
    );
    let iou_t = config.models.potatr_suppress_iou;
    let mut out = empty();
    let (suppressed, anchors, trailing) = potatr_route_claims(&tables, sorted, iou_t);
    out.suppressed = suppressed;
    out.anchors = anchors;
    out.trailing = trailing;
    out.tables = tables;
    out
}

/// Pure claim routing (option A): regions with IoU > threshold against any
/// claim box (table + linked caption/footer) are suppressed; each table
/// anchors to the suppressed region with the best table-box IoU.
/// Unit-testable without models.
fn potatr_route_claims(
    tables: &[crate::rapid_potatr::PotatrTable],
    sorted: &[LayoutRegion],
    iou_t: f32,
) -> (Vec<bool>, Vec<Vec<usize>>, Vec<usize>) {
    let region_boxes: Vec<[f32; 4]> = sorted.iter().map(|r| [r.x0, r.y0, r.x1, r.y1]).collect();
    let mut suppressed = vec![false; sorted.len()];
    let mut anchors: Vec<Vec<usize>> = vec![Vec::new(); sorted.len()];
    let mut trailing = Vec::new();
    for (ti, table) in tables.iter().enumerate() {
        let mut claim: Vec<[f32; 4]> = vec![table.bbox];
        claim.extend(table.caption_parts.iter().map(|p| p.bbox));
        claim.extend(table.footer_parts.iter().map(|p| p.bbox));
        // Caption/footer parts are thin lines inside loose object boxes, so
        // box-vs-region IoU systematically under-reads (measured 0.490 on
        // the e2e fixture vs a 0.5 threshold). A region covered by a part
        // is claimed too. Table bodies stay IoU-only: a loose body must
        // not swallow neighboring prose via one-sided cover.
        let part_boxes: Vec<[f32; 4]> = table
            .caption_parts
            .iter()
            .chain(table.footer_parts.iter())
            .map(|p| p.bbox)
            .collect();
        let mut best: Option<(f32, usize)> = None;
        for (ri, rb) in region_boxes.iter().enumerate() {
            let iou = claim
                .iter()
                .map(|b| crate::rapid_potatr::rect_iou(b, rb))
                .fold(0.0f32, f32::max);
            let cover = part_boxes
                .iter()
                .map(|b| crate::rapid_potatr::iob(rb, b))
                .fold(0.0f32, f32::max);
            if iou > iou_t || cover > iou_t {
                suppressed[ri] = true;
                let anchor_iou = crate::rapid_potatr::rect_iou(&table.bbox, rb);
                if best.is_none_or(|(bi, _)| anchor_iou > bi) {
                    best = Some((anchor_iou, ri));
                }
            }
        }
        match best {
            Some((_, ri)) => anchors[ri].push(ti),
            None => trailing.push(ti),
        }
    }
    (suppressed, anchors, trailing)
}

/// Build page word tokens for the post-processor from the text layer:
/// page-wide line clusters (`cluster_lines`, which already splits column
/// gutters), word-split on the `line_string` 0.25-advance gap rule,
/// block = owning region (else `sorted.len()`), all boxes in render pixels.
fn potatr_page_tokens(
    page_chars: &[SourceChar],
    sorted: &[LayoutRegion],
    glyph_owner: &[Option<usize>],
    scale: f32,
) -> Vec<crate::rapid_potatr::PotatrObject> {
    let all: Vec<usize> = (0..page_chars.len()).collect();
    let mut tokens = Vec::new();
    for (line_num, line) in cluster_lines(page_chars, &all).iter().enumerate() {
        let mut idxs = line.clone();
        idxs.sort_by(|&a, &b| {
            page_chars[a]
                .bbox
                .x
                .partial_cmp(&page_chars[b].bbox.x)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut words: Vec<Vec<usize>> = vec![Vec::new()];
        let mut prev_end = f32::NAN;
        for &i in &idxs {
            let g = &page_chars[i].bbox;
            if page_chars[i].char.is_whitespace() {
                continue;
            }
            if !prev_end.is_nan() && g.x - prev_end > g.width * 0.25 {
                words.push(Vec::new());
            }
            words.last_mut().expect("word").push(i);
            prev_end = g.x + g.width;
        }
        for (span_num, word) in words.iter().enumerate() {
            if word.is_empty() {
                continue;
            }
            let (mut x0, mut y0) = (f32::INFINITY, f32::INFINITY);
            let (mut x1, mut y1) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            let mut text = String::new();
            for &i in word {
                let b = &page_chars[i].bbox;
                x0 = x0.min(b.x);
                y0 = y0.min(b.y);
                x1 = x1.max(b.x + b.width);
                y1 = y1.max(b.y + b.height);
                text.push(page_chars[i].char);
            }
            let block = word
                .iter()
                .filter_map(|&i| glyph_owner[i])
                .next()
                .unwrap_or(sorted.len()) as i64;
            tokens.push(crate::rapid_potatr::PotatrObject::token(
                &text,
                [x0 * scale, y0 * scale, x1 * scale, y1 * scale],
                block,
                line_num as i64,
                span_num as i64,
            ));
        }
    }
    tokens
}

/// One claimed table as markdown: caption, table (GFM when enabled),
/// footer — edge-linked text ships with the table, never as free prose.
fn potatr_table_markdown(
    config: &ConverterConfig,
    table: &crate::rapid_potatr::PotatrTable,
) -> String {
    let mut parts = Vec::new();
    if !table.caption.trim().is_empty() {
        parts.push(table.caption.clone());
    }
    parts.push(if config.text.convert_html_tables {
        crate::tables::html_tables_to_gfm(&table.html)
    } else {
        table.html.clone()
    });
    if !table.footer.trim().is_empty() {
        parts.push(table.footer.clone());
    }
    parts.join("\n\n")
}

fn table_block(
    ctx: &RegionCtx<'_>,
    pdf: &mut dyn PdfSource,
    engine: &mut OnnxEngine,
    ri: usize,
    bbox: Rect,
    page_ocr: &mut PageOcr,
) -> String {
    let lines = &ctx.region_lines[ri];
    let region_label = ctx.sorted[ri].label.as_str();
    // Stage 1 — structured extraction from the text layer: Tagged-PDF
    // structure tree or ruled-grid detection scoped to this region.
    // Preserves cell/column structure that a plain glyph dump destroys
    // (borderless tables fall through — the spatial detector rejects
    // prose-shaped candidates).
    if ctx.config.text.structured_tables {
        match pdf.tables_in_rect(ctx.page_index, bbox) {
            Ok(tables) => {
                let md: Vec<String> = tables
                    .iter()
                    .filter(|t| crate::tables::is_plausible_table(t))
                    .filter_map(crate::tables::source_table_markdown)
                    .collect();
                if !md.is_empty() {
                    info!(
                        "page {}: {} structured table(s) in region",
                        ctx.page_index + 1,
                        md.len()
                    );
                    return md.join("\n\n");
                }
            }
            Err(e) => {
                tracing::warn!(
                    "page {}: structured table probe failed: {e}",
                    ctx.page_index + 1
                )
            }
        }
    }
    // Stage 2 — unstructured dump of the region's text lines.
    let text = region_lines_to_text(ctx.page_chars, lines);
    if !text.trim().is_empty() {
        return if ctx.config.text.convert_html_tables {
            crate::tables::html_tables_to_gfm(&text)
        } else {
            text
        };
    }
    if let Some((crop, left, top)) = crop_image_with_origin(ctx.img, bbox, ctx.dpi, 0.0) {
        // Scanned table: reuse the page-level OCR lines assigned to this
        // region, translated into crop-local pixel coordinates, then
        // SLANet-plus structure.
        page_ocr.ensure_lines(ctx.img, engine, ctx.page_index);
        let lines: Vec<OcrLine> = page_ocr
            .take_lines_for_region(&ctx.sorted[ri])
            .into_iter()
            .map(|mut line| {
                for p in &mut line.box_points {
                    p[0] -= left;
                    p[1] -= top;
                }
                line
            })
            .collect();
        if let Ok(Some(html)) = engine.recognize_table(&crop, &lines) {
            info!(
                "page {}: table recognized ({}px crop)",
                ctx.page_index + 1,
                crop.width()
            );
            return if ctx.config.text.convert_html_tables {
                crate::tables::html_tables_to_gfm(&html)
            } else {
                html
            };
        }
    }
    format!("[table: {}]", region_label)
}

/// One cluster of same-line adjacent math boxes, decoded as a single crop.
///
/// `bounds` is the union rect to crop; `members` are the constituent refined
/// boxes in x order. The first member's needle receives the merged LaTeX;
/// the other members' needles are deleted — a cluster never spans prose
/// (see `cluster_math_boxes`), so surrounding text keeps its position.
#[derive(Debug)]
struct MathCluster {
    bounds: Rect,
    members: Vec<Rect>,
}

/// Group refined boxes so each cluster costs one TexTeller decode instead
/// of one per box. A box joins the current cluster on either axis:
/// - same row — y-centers within half a line height, horizontal gap in
///   `[0, 3 × line_height]` (wider than the char clusterer's 2.5x window,
///   which is why these survivors exist at all);
/// - stacked display lines — horizontal overlap, vertical gap in
///   `[0, 1 × line_height]`;
/// - and in both cases an EMPTY gap (see `gap_empty`).
///
/// The gap rules are the positioning guarantee: merged boxes are fragments
/// of one visual equation row with nothing between them, so decoding the
/// union crop and splicing the result at the first member's needle (deleting
/// the others') preserves reading order and loses no prose. Boxes separated
/// by text, distance, or a line break stay separate decodes.
///
/// Input order is preserved: boxes arrive (y, x)-sorted from
/// `math_boxes_from_chars` and clusters follow that order, so with no
/// merges the decode sequence is byte-identical to the unclustered path.
/// Greedy over that order — an interleaved band restarts the run, costing
/// an extra decode but never an incorrect merge.
fn cluster_math_boxes(boxes: &[Rect], chars: &[SourceChar], line_height: f32) -> Vec<MathCluster> {
    // NOTE: no re-sort — cluster order follows input order (see above).
    let sorted = boxes.to_vec();
    // The char clusterer already joins same-line math within 2.5x glyph
    // height, so same-row survivors are FARTHER apart than that: the join
    // window here must exceed it, with the empty-gap rule as the safety
    // net instead of distance alone.
    let max_hgap = 3.0 * line_height;
    // Stacked display lines sit ~1 line apart; anything farther is a
    // separate paragraph, not a continued equation.
    let max_vgap = 1.0 * line_height;
    let mut out: Vec<MathCluster> = Vec::new();
    for b in sorted {
        let mut absorbed = false;
        if let Some(cur) = out.last_mut() {
            let cb = cur.bounds;
            let dcy = ((b.y + b.height / 2.0) - (cb.y + cb.height / 2.0)).abs();
            let hgap = b.x - (cb.x + cb.width);
            let vgap = b.y - (cb.y + cb.height);
            // Same row: shared band, bounded empty horizontal gap.
            let row_join = dcy <= 0.5 * line_height
                && hgap >= 0.0
                && hgap <= max_hgap
                && gap_empty(
                    chars,
                    cb.x + cb.width,
                    b.y.min(cb.y),
                    b.x,
                    (cb.y + cb.height).max(b.y + b.height),
                );
            // Stacked display lines: horizontal overlap, bounded empty
            // vertical gap. The union is the full multi-line equation —
            // decoding it once beats per-line decodes that lose the
            // alignment context (and costs one decode, not N).
            let ox0 = cb.x.max(b.x);
            let ox1 = (cb.x + cb.width).min(b.x + b.width);
            let stack_join = ox1 > ox0
                && vgap >= 0.0
                && vgap <= max_vgap
                && gap_empty(chars, ox0, cb.y + cb.height, ox1, b.y);
            if row_join || stack_join {
                let nx = cb.x.min(b.x);
                let ny = cb.y.min(b.y);
                let nx1 = (cb.x + cb.width).max(b.x + b.width);
                let ny1 = (cb.y + cb.height).max(b.y + b.height);
                cur.bounds = Rect::new(nx, ny, nx1 - nx, ny1 - ny);
                cur.members.push(b);
                absorbed = true;
            }
        }
        if !absorbed {
            out.push(MathCluster {
                bounds: b,
                members: vec![b],
            });
        }
    }
    out
}

/// True when no glyph center falls strictly inside the given rect (PDF
/// points). The merge-safety net: a glyph between two boxes means prose or
/// math the union decode would absorb AND duplicate, since that text also
/// stays in the region's text layer.
fn gap_empty(chars: &[SourceChar], x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
    !chars.iter().any(|c| {
        let cx = c.bbox.x + c.bbox.width / 2.0;
        let cy = c.bbox.y + c.bbox.height / 2.0;
        cx > x0 && cx < x1 && cy >= y0 && cy <= y1
    })
}

/// Math/formula arm (extracted from the dispatch loop). Returns the blocks
/// to append (0..N: hybrid refinement can emit prose + several equations).
/// Consumes refined text-layer math boxes from `page_math_boxes` so
/// overlapping regions cannot re-emit them.
/// Post-OCR repair (proposal P-C): normalize shredded commands, close
/// stray fences, split same-level scripts. Returns `None` on brace
/// imbalance — the caller falls back to the raw text layer (or skips the
/// span when no text layer exists, e.g. scans).
fn sanitize_ocr_latex(config: &ConverterConfig, latex: &str) -> Option<String> {
    if !config.text.sanitize_ocr {
        return Some(latex.to_string());
    }
    match crate::sanitize::sanitize_latex(latex) {
        Some(o) => {
            if o.fences_closed > 0 || o.scripts_split > 0 {
                tracing::debug!(
                    fences_closed = o.fences_closed,
                    scripts_split = o.scripts_split,
                    "sanitize_ocr repaired span"
                );
            }
            Some(o.latex)
        }
        None => {
            tracing::warn!("sanitize_ocr: brace-imbalanced OCR span dropped");
            None
        }
    }
}

// Eight stage inputs are threaded from region dispatch; grouping them would
// change the stage signature for a pure style lint.
#[allow(clippy::too_many_arguments)]
fn math_blocks(
    ctx: &RegionCtx<'_>,
    pdf: &mut dyn PdfSource,
    engine: &mut OnnxEngine,
    ri: usize,
    bbox: Rect,
    block_no: usize,
    page_math_boxes: &mut Vec<Rect>,
    ocr_spans: &mut usize,
) -> Result<Vec<String>> {
    let page_h_px = ctx.img.height() as f64;
    let page_px = ctx.img.width() as f64 * page_h_px;
    // region coords are already render pixels - no extra scale
    let (w_px, h_px) = region_size_px(&ctx.sorted[ri]);
    let plausible = formula_region_plausible(w_px, h_px, page_px, page_h_px);

    // Hybrid refinement (born-digital pages): intersect the layout formula
    // region with text-layer math boxes. The layout model localizes
    // formulas only at paragraph granularity; glyph geometry pins the
    // actual equation strips. Region prose is kept and formulas are
    // spliced in, mirroring SURGICAL mode.
    let refined = refined_math_boxes(page_math_boxes, bbox);
    debug_math_boxes(ctx.page_index, bbox, page_math_boxes, &refined);
    if !refined.is_empty()
        && let Some(blocks) =
            refined_strip_blocks(ctx, pdf, engine, ri, block_no, &refined, ocr_spans)?
    {
        return Ok(blocks);
    }

    // Fallback (scans / no text layer): TexTeller on the whole region crop,
    // unless the box is implausibly large - a full autoregressive decode of
    // body text costs tens of seconds and yields garbage LaTeX.
    if !plausible {
        return Ok(implausible_region_blocks(ctx, ri, w_px, h_px, page_px));
    }
    if let Some(blocks) = whole_region_blocks(ctx, engine, ri, bbox, ocr_spans)? {
        return Ok(blocks);
    }
    Ok(Vec::new())
}

/// Extent of one layout region in render pixels. Region coords carry the
/// render scale already, so no extra scale factor applies.
fn region_size_px(region: &LayoutRegion) -> (f64, f64) {
    (
        (region.x1 - region.x0) as f64,
        (region.y1 - region.y0) as f64,
    )
}

/// A formula region is worth a whole-crop autoregressive decode only when it
/// is at most a quarter of the page height and covers at most 15% of the page
/// area - anything larger is body text the layout model mislabeled.
fn formula_region_plausible(w_px: f64, h_px: f64, page_px: f64, page_h_px: f64) -> bool {
    h_px <= 0.25 * page_h_px && w_px * h_px <= 0.15 * page_px
}

/// Slack (points) around the layout region in which a text-layer math box
/// center still counts as belonging to that region.
const MATH_BOX_MARGIN_PTS: f32 = 6.0;

/// Text-layer math boxes whose centers fall inside `bbox` grown by
/// `MATH_BOX_MARGIN_PTS`. Claimed boxes are consumed from `page_math_boxes`
/// so overlapping regions cannot re-emit them.
fn refined_math_boxes(page_math_boxes: &mut Vec<Rect>, bbox: Rect) -> Vec<Rect> {
    let refined: Vec<Rect> = page_math_boxes
        .iter()
        .copied()
        .filter(|b| math_box_belongs(b, bbox, MATH_BOX_MARGIN_PTS))
        .collect();
    if !refined.is_empty() {
        // consume so overlapping regions cannot re-emit them
        let taken = refined.clone();
        page_math_boxes.retain(|b| !taken.iter().any(|t| t.x == b.x && t.y == b.y));
    }
    refined
}

/// True when the box center lies inside the region box grown by `margin`.
fn math_box_belongs(b: &Rect, bbox: Rect, margin: f32) -> bool {
    let cx = b.x + b.width / 2.0;
    let cy = b.y + b.height / 2.0;
    cx >= bbox.x - margin
        && cx <= bbox.x + bbox.width + margin
        && cy >= bbox.y - margin
        && cy <= bbox.y + bbox.height + margin
}

/// `BOB_DEBUG_HYBRID` trace of the refinement: the region box, how many
/// text-layer math boxes are left on the page after consumption, how many
/// this region claimed, and the first few survivors.
fn debug_math_boxes(page_index: usize, bbox: Rect, page_math_boxes: &[Rect], refined: &[Rect]) {
    if std::env::var("BOB_DEBUG_HYBRID").is_err() {
        return;
    }
    eprintln!(
        "HYBRID p{} region pt=({:.0},{:.0},{:.0},{:.0}) mathboxes={} refined={}",
        page_index + 1,
        bbox.x,
        bbox.y,
        bbox.width,
        bbox.height,
        page_math_boxes.len(),
        refined.len()
    );
    for b in page_math_boxes.iter().take(10) {
        eprintln!(
            "  mb x={:.0} y={:.0} w={:.0} h={:.0}",
            b.x, b.y, b.width, b.height
        );
    }
}

/// Refined-strip path: gate the region's text-layer math boxes, cluster the
/// survivors so each cluster costs one decode, decode the crops and splice the
/// LaTeX into the region's prose. `None` when nothing was decoded, so the
/// caller can fall through to the whole-region paths.
fn refined_strip_blocks(
    ctx: &RegionCtx<'_>,
    pdf: &mut dyn PdfSource,
    engine: &mut OnnxEngine,
    ri: usize,
    block_no: usize,
    refined: &[Rect],
    ocr_spans: &mut usize,
) -> Result<Option<Vec<String>>> {
    let line_height = ctx.line_height;
    let page_index = ctx.page_index;
    let mut reps: Vec<(String, String)> = Vec::new();
    // Fewer, better crops: gate members first (unchanged semantics —
    // nothing previously skipped gets decoded), then cluster
    // same-line whitespace-separated survivors so each cluster costs
    // one decode. The first member's needle takes the merged LaTeX;
    // absorbed members' needles are deleted (the merged decode covers
    // them); inter-box prose never enters a cluster, so positioning
    // is preserved.
    let gated = gated_math_members(
        refined,
        line_height,
        ctx.config.text.formula_inline_max_width_pts as f32,
    );
    for cluster in cluster_math_boxes(&gated, ctx.page_chars, line_height) {
        let strip_no = block_no + reps.len();
        let Some(latex) = recognize_cluster_latex(ctx, engine, &cluster, strip_no)? else {
            continue;
        };
        if let Some((first, rest)) = cluster.members.split_first() {
            let needle = region_text(pdf, page_index, *first);
            reps.push((needle, format!("$$\n{}\n$$", latex)));
            *ocr_spans += 1;
            for m in rest {
                reps.push((region_text(pdf, page_index, *m), String::new()));
            }
        }
    }
    Ok(splice_refined_text(ctx, ri, reps))
}

/// Emit the refined strip: the region's prose with the decoded formulas
/// spliced in, or - when the region has no text layer at all - the bare
/// LaTeX blocks. `None` when there is neither prose nor LaTeX.
fn splice_refined_text(
    ctx: &RegionCtx<'_>,
    ri: usize,
    reps: Vec<(String, String)>,
) -> Option<Vec<String>> {
    let text = region_lines_to_text(ctx.page_chars, &ctx.region_lines[ri]);
    if !text.trim().is_empty() {
        return Some(vec![splice(&text, &reps)]);
    }
    if reps.is_empty() {
        return None;
    }
    Some(reps.into_iter().map(|(_, wrapped)| wrapped).collect())
}

/// Gate the refined members before cropping: gate 1 skips labels ("(4)"),
/// artifacts and tiny inline fragments - splicing them is pure noise; gate 2
/// keeps display-style boxes only.
fn gated_math_members(refined: &[Rect], line_height: f32, inline_max_width: f32) -> Vec<Rect> {
    refined
        .iter()
        .copied()
        .filter(|rb| display_math_member(rb, line_height, inline_max_width))
        .collect()
}

/// Boxes taller than ~3 lines are merged blobs of display equations
/// interleaved with inline-math prose lines, and cropping them yields
/// garbage; boxes never wider than the inline-math threshold and no taller
/// than 1.6 lines are inline fragments, not display strips.
fn display_math_member(rb: &Rect, line_height: f32, inline_max_width: f32) -> bool {
    if rb.width < 40.0 {
        return false;
    }
    let display = rb.height > 1.6 * line_height || rb.width > inline_max_width;
    display && rb.height <= 3.0 * line_height
}

/// Crop, decode and sanitize one clustered formula strip. `None` when the
/// crop is unusable, the decode is empty, sanitizing drops it, the decoder
/// aborted on a repetition loop, or the LaTeX is implausible (prose
/// hallucinated from a garbage crop).
fn recognize_cluster_latex(
    ctx: &RegionCtx<'_>,
    engine: &mut OnnxEngine,
    cluster: &MathCluster,
    strip_no: usize,
) -> Result<Option<String>> {
    let t_rec = std::time::Instant::now();
    let Some((crop, budget)) = crop_cluster(ctx, cluster, strip_no) else {
        return Ok(None);
    };
    let Some(latex) = engine.recognize_formula_image_capped(&crop, budget)? else {
        return Ok(None);
    };
    let Some(latex) = sanitize_ocr_latex(ctx.config, &latex) else {
        return Ok(None);
    };
    if std::env::var("BOB_DEBUG_HYBRID").is_ok() {
        eprintln!(
            "HYBRID-ocr p{} {} chars in {:?}",
            ctx.page_index + 1,
            latex.len(),
            t_rec.elapsed()
        );
    }
    if plausible_display_latex(&latex) {
        return Ok(Some(latex));
    }
    if std::env::var("BOB_DEBUG_HYBRID").is_ok() {
        eprintln!("HYBRID-reject p{} {:?}", ctx.page_index + 1, latex);
    }
    Ok(None)
}

/// Glyph-tight cluster crop (no padding, which would only bleed neighbouring
/// text lines into the crop) and the decode budget its area allows. Kept in
/// memory so TexTeller does not reopen a just-written PNG.
fn crop_cluster(
    ctx: &RegionCtx<'_>,
    cluster: &MathCluster,
    strip_no: usize,
) -> Option<(DynamicImage, usize)> {
    let crop_res = crop_image(ctx.img, cluster.bounds, ctx.dpi, 0.0);
    if std::env::var("BOB_DEBUG_HYBRID").is_ok() {
        eprintln!(
            "HYBRID-crop p{} strip={} w={:.0} h={:.0} (lh={:.1}) members={}",
            ctx.page_index + 1,
            strip_no,
            cluster.bounds.width,
            cluster.bounds.height,
            ctx.line_height,
            cluster.members.len(),
        );
    }
    let crop = crop_res?;
    if crop.width() < 4 || crop.height() < 4 {
        return None;
    }
    Some((crop, crop_decode_budget(cluster.bounds)))
}

/// Token budget proportional to crop area: a mis-cropped sliver cannot
/// contain a large equation, and the cap turns runaway decodes (measured:
/// 2600 chars / 28 s from a 153x30pt fragment) into fast failures. The
/// 48-192 range keeps legitimate display formulas intact while cutting the
/// CPU cost of garbage Surgical clusters; decodes that exhaust their budget
/// without EOS are rejected in the decoder rather than spliced truncated.
fn crop_decode_budget(bounds: Rect) -> usize {
    ((bounds.width * bounds.height) / 80.0).clamp(48.0, 192.0) as usize
}

/// Implausibly large formula box: a full autoregressive decode of body text
/// costs tens of seconds and yields garbage LaTeX, so warn and treat the
/// region as text instead.
fn implausible_region_blocks(
    ctx: &RegionCtx<'_>,
    ri: usize,
    w_px: f64,
    h_px: f64,
    page_px: f64,
) -> Vec<String> {
    tracing::warn!(
        "page {}: implausible {} region ({:.0}x{:.0}px, {:.0}% of page); treating as text",
        ctx.page_index + 1,
        ctx.sorted[ri].label,
        w_px,
        h_px,
        100.0 * (w_px * h_px) / page_px
    );
    let text = region_lines_to_text(ctx.page_chars, &ctx.region_lines[ri]);
    if text.trim().is_empty() {
        Vec::new()
    } else {
        vec![text]
    }
}

/// Whole-region path: TexTeller on the padded region crop, or the region's
/// text layer when it has one. `None` when neither exists.
fn whole_region_blocks(
    ctx: &RegionCtx<'_>,
    engine: &mut OnnxEngine,
    ri: usize,
    bbox: Rect,
    ocr_spans: &mut usize,
) -> Result<Option<Vec<String>>> {
    // Born-digital shortcut: if the text layer has content here but the
    // heuristic found no math boxes, the region provably contains no
    // equation - do not spend a multi-second decode on prose. TexTeller
    // only when the text layer is empty (scans, image-only equations),
    // and even then the decode is budgeted by crop area.
    let text = region_lines_to_text(ctx.page_chars, &ctx.region_lines[ri]);
    if !text.trim().is_empty() {
        return Ok(Some(vec![text]));
    }
    let Some((crop, budget)) = crop_region(ctx, bbox) else {
        return Ok(None);
    };
    let Some(latex) = engine.recognize_formula_image_capped(&crop, budget)? else {
        return Ok(None);
    };
    let Some(latex) = sanitize_ocr_latex(ctx.config, &latex) else {
        return Ok(None);
    };
    *ocr_spans += 1;
    Ok(Some(vec![format!("$$\n{}\n$$", latex)]))
}

/// Padded whole-region crop kept in memory, with the decode budget its area
/// allows.
fn crop_region(ctx: &RegionCtx<'_>, bbox: Rect) -> Option<(DynamicImage, usize)> {
    let crop = crop_image(ctx.img, bbox, ctx.dpi, ctx.config.text.formula_pad_pts)?;
    if crop.width() < 4 || crop.height() < 4 {
        return None;
    }
    Some((crop, crop_decode_budget(bbox)))
}

/// Convert a `pdf_oxide` rect to the IR's `[x0, y0, x1, y1]` PDF points.
fn bbox_from_rect(rect: Rect) -> BBox {
    BBox {
        x0: rect.x,
        y0: rect.y,
        x1: rect.x + rect.width,
        y1: rect.y + rect.height,
    }
}

/// Bounding box of one glyph line (top-down PDF points), when it has glyphs.
fn line_bbox(page_chars: &[SourceChar], line: &[usize]) -> Option<BBox> {
    let mut rects = line.iter().map(|&i| page_chars[i].bbox);
    let first = rects.next()?;
    let bbox = rects.fold(bbox_from_rect(first), |mut acc, r| {
        let b = bbox_from_rect(r);
        acc.x0 = acc.x0.min(b.x0);
        acc.y0 = acc.y0.min(b.y0);
        acc.x1 = acc.x1.max(b.x1);
        acc.y1 = acc.y1.max(b.y1);
        acc
    });
    Some(bbox)
}

/// Push one Markdown block and its typed IR node in lockstep, so block order
/// and node order can never drift.
fn push_typed_block(
    blocks: &mut Vec<String>,
    nodes: &mut Vec<NodeDraft>,
    markdown: String,
    item: Item,
    bbox: Option<BBox>,
) {
    nodes.push(NodeDraft { item, bbox });
    blocks.push(markdown);
}

/// Push a math region's blocks as `Item::Formula` nodes in the same order.
fn push_math_blocks(
    blocks: &mut Vec<String>,
    nodes: &mut Vec<NodeDraft>,
    region_blocks: Vec<String>,
    bbox: Rect,
) {
    for markdown in region_blocks {
        let item = Item::Formula {
            latex: display_latex_from_markdown(&markdown),
            markdown: markdown.clone(),
        };
        push_typed_block(blocks, nodes, markdown, item, Some(bbox_from_rect(bbox)));
    }
}

fn picture_item(markdown: String) -> Item {
    let src = picture_src_from_markdown(&markdown);
    Item::Picture { markdown, src }
}

/// POTATR table box (render pixels) converted to PDF points.
fn potatr_table_bbox(table: &crate::rapid_potatr::PotatrTable, scale: f32) -> BBox {
    let b = table.bbox;
    BBox {
        x0: b[0] / scale,
        y0: b[1] / scale,
        x1: b[2] / scale,
        y1: b[3] / scale,
    }
}

/// Seam repair: glyphs covered by NO emitting region (seams between
/// layout boxes, dropped by argmax ownership) are clustered into lines
/// and offered to the nearest region whose padded box contains them.
/// Only truly homeless lines are appended to `blocks` directly.
///
/// NOTE (behavior quirk, preserved): this runs AFTER the per-region
/// dispatch loop, so lines adopted into `region_lines` here are never
/// re-emitted into `blocks` — only homeless lines reach the output.
/// Moving this before dispatch would change output (goldens); do that
/// as a deliberate behavior fix, not a refactor.
// Stage inputs are threaded from region dispatch; grouping them would
// change the stage signature for a pure style lint.
#[allow(clippy::too_many_arguments)]
fn repair_seams(
    page_chars: &[SourceChar],
    sorted: &[crate::rapid_layout::LayoutRegion],
    glyph_owner: &[Option<usize>],
    region_lines: &mut [Vec<Vec<usize>>],
    blocks: &mut Vec<String>,
    nodes: &mut Vec<NodeDraft>,
    scale: f32,
    page_index: usize,
) {
    let unowned: Vec<usize> = (0..page_chars.len())
        .filter(|&i| glyph_owner[i].is_none())
        .collect();
    if unowned.is_empty() {
        return;
    }
    let pad_px = 8.0 * scale; // tolerance around each layout box (px)
    let mut homeless = 0usize;
    for line in cluster_lines(page_chars, &unowned) {
        let (cx, cy) = line_center_px(page_chars, &line, scale);
        match nearest_seam_region(sorted, cx, cy, pad_px) {
            Some(ri) => {
                region_lines[ri].push(line);
                // Re-sort this region's lines back into reading order.
                region_lines[ri].sort_by(|a, b| {
                    line_top(page_chars, a)
                        .partial_cmp(&line_top(page_chars, b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            None => {
                homeless += line.len();
                let bbox = line_bbox(page_chars, &line);
                let t = region_lines_to_text(page_chars, &[line]);
                if !t.trim().is_empty() {
                    let item = Item::Text {
                        markdown: t.clone(),
                    };
                    push_typed_block(blocks, nodes, t, item, bbox);
                }
            }
        }
    }
    if homeless > 0 {
        info!(
            "page {}: {} chars outside every layout region (appended)",
            page_index + 1,
            homeless
        );
    }
}

/// Topmost glyph edge of a line (page points): the reading-order sort key.
fn line_top(page_chars: &[SourceChar], line: &[usize]) -> f32 {
    line.iter()
        .map(|&i| page_chars[i].bbox.y)
        .fold(f32::INFINITY, f32::min)
}

/// Center of a line's glyph bounding box, in render pixels.
fn line_center_px(page_chars: &[SourceChar], line: &[usize], scale: f32) -> (f32, f32) {
    let x0 = line
        .iter()
        .map(|&i| page_chars[i].bbox.x)
        .fold(f32::INFINITY, f32::min);
    let y0 = line_top(page_chars, line);
    let x1 = line
        .iter()
        .map(|&i| page_chars[i].bbox.x + page_chars[i].bbox.width)
        .fold(f32::NEG_INFINITY, f32::max);
    let y1 = line
        .iter()
        .map(|&i| page_chars[i].bbox.y + page_chars[i].bbox.height)
        .fold(f32::NEG_INFINITY, f32::max);
    ((x0 + x1) * 0.5 * scale, (y0 + y1) * 0.5 * scale)
}

/// The claiming region whose box, padded by `pad_px`, contains the point
/// `(cx, cy)`; the nearest vertical edge wins (seams are mostly horizontal
/// slivers), and the first region wins a tie.
fn nearest_seam_region(
    sorted: &[crate::rapid_layout::LayoutRegion],
    cx: f32,
    cy: f32,
    pad_px: f32,
) -> Option<usize> {
    let mut best: Option<(f32, usize)> = None;
    for (ri, region) in sorted.iter().enumerate() {
        if region_claim_priority(&region.label) == CLAIM_NONE {
            continue;
        }
        let inside = cx >= region.x0 - pad_px
            && cx <= region.x1 + pad_px
            && cy >= region.y0 - pad_px
            && cy <= region.y1 + pad_px;
        if !inside {
            continue;
        }
        let d = if cy < region.y0 {
            region.y0 - cy
        } else if cy > region.y1 {
            cy - region.y1
        } else {
            0.0
        };
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, ri));
        }
    }
    best.map(|(_, ri)| ri)
}

/// Assign WHOLE LINES, not glyphs: cluster all owned glyphs into visual
/// lines first, then give each line to its majority owner. Per-glyph
/// ownership alone can switch regions mid-line where two model boxes
/// disagree, shredding words across output blocks. Lines come back in
/// reading order within each region.
fn assign_region_lines(
    page_chars: &[SourceChar],
    glyph_owner: &[Option<usize>],
    rank: &[usize],
    num_regions: usize,
) -> Vec<Vec<Vec<usize>>> {
    let owned: Vec<usize> = (0..page_chars.len())
        .filter(|&i| glyph_owner[i].is_some())
        .collect();
    let mut region_lines: Vec<Vec<Vec<usize>>> = vec![Vec::new(); num_regions];
    for line in cluster_lines(page_chars, &owned) {
        let mut tally: std::collections::HashMap<usize, usize> = Default::default();
        for &i in &line {
            // `owned` only holds `Some` indices, but never panic on a
            // corrupt page — skip instead of shredding the line.
            let Some(owner) = glyph_owner[i] else {
                continue;
            };
            *tally.entry(owner).or_default() += 1;
        }
        let winner = tally
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| rank[b.0].cmp(&rank[a.0])));
        if let Some((ri, _)) = winner {
            region_lines[ri].push(line);
        }
    }
    for rl in region_lines.iter_mut() {
        rl.sort_by(|a, b| {
            let ay = a
                .iter()
                .map(|&i| page_chars[i].bbox.y)
                .fold(f32::INFINITY, f32::min);
            let by = b
                .iter()
                .map(|&i| page_chars[i].bbox.y)
                .fold(f32::INFINITY, f32::min);
            ay.partial_cmp(&by).unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    region_lines
}

// ---------------------------------------------------------------------------
// HybridConverter
// ---------------------------------------------------------------------------

/// Which passes hold an ONNX session right now (`describe()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LoadedPasses {
    pub formula: bool,
    pub layout: bool,
    pub ocr: bool,
    pub table: bool,
    pub potatr: bool,
}

impl LoadedPasses {
    pub fn any(&self) -> bool {
        self.formula || self.layout || self.ocr || self.table || self.potatr
    }
}

/// One pass in the runtime report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassReport {
    /// The provider list the pass opens with; `None` while the answer
    /// depends on the loaded library (auto-CUDA) and nothing has opened yet.
    pub providers: Option<Vec<String>>,
    /// Why the list is what it is (`explicit`, `auto-cuda`, `auto-cpu`,
    /// `cpu-pinned`, `cpu`, `cuda`).
    pub policy: &'static str,
    /// The precision this pass loads.
    pub precision: &'static str,
    /// Whether a session for this pass is already open.
    pub landed: bool,
}

/// What `describe()` reports: what was asked for, and what each pass will
/// do (concrete once a session exists).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeReport {
    pub device_requested: &'static str,
    pub precision_requested: &'static str,
    /// `(slot, pass)` in a stable order: encoder, decoder, layout, ocr,
    /// table, potatr.
    pub passes: Vec<(&'static str, PassReport)>,
}

/// Which path produced a page (0.10.4 report detail).
///
/// Private: the public vocabulary is [`crate::report::ConversionReport`]'s
/// three counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PagePath {
    Fast,
    Surgical,
    FullStructure,
}

/// One page's conversion result plus the material needed to record its IR.
struct RoutedPage {
    markdown: String,
    path: PagePath,
    ir: PageIr,
}

/// How a page is represented in the IR (built alongside the Markdown).
enum PageIr {
    /// One [`Item::PageText`] carrying the final per-page Markdown (fast and
    /// surgical paths, or a full-structure page that ended on the fast path).
    Text,
    /// Typed region nodes plus the page-level transforms still to apply.
    Typed {
        nodes: Vec<NodeDraft>,
        math_splices: Vec<MathSplice>,
        unplaced_math: Vec<String>,
        promote_headings: bool,
        code_blocks: Vec<String>,
    },
}

impl RoutedPage {
    fn text(markdown: String, path: PagePath) -> Self {
        Self {
            markdown,
            path,
            ir: PageIr::Text,
        }
    }

    /// Apply pattern heading promotion to the page and record it for typed
    /// IR pages (PageText already carries the promoted Markdown).
    fn apply_promote_headings(&mut self) {
        self.markdown = promote_headings(&self.markdown);
        if let PageIr::Typed {
            promote_headings, ..
        } = &mut self.ir
        {
            *promote_headings = true;
        }
    }

    /// Append code-block fences after the page and record them for typed IR
    /// pages.
    fn append_code_blocks(&mut self, blocks: Vec<String>) {
        for block in &blocks {
            self.markdown.push_str("\n\n");
            self.markdown.push_str(block);
        }
        if let PageIr::Typed { code_blocks, .. } = &mut self.ir {
            code_blocks.extend(blocks);
        }
    }
}

/// Result of the full-structure page function: Markdown plus typed nodes
/// (`None` for the gate-salvage fast-path exit).
struct FullStructurePage {
    markdown: String,
    nodes: Option<Vec<NodeDraft>>,
}

pub struct HybridConverter {
    #[allow(dead_code)]
    pub config: ConverterConfig,
    pub engine: OnnxEngine,
    /// Render-health gate counters (Option C). Accumulated across pages;
    /// read after `convert_pdf` / `convert_pdf_source` (bench harness
    /// appends them to `report.md`).
    pub gate_stats: RenderGateStats,
    /// Provenance and validation counters from the most recent PDF pass.
    math_source_report: MathSourceReport,
    /// Total page count of the document the last PDF pass opened (0 before
    /// any pass, or when the source could not report one). Private: the
    /// pipeline reads it instead of opening the PDF a second time.
    last_page_count: usize,
    /// Diagnostics for the last conversion run (0.10.4), read through
    /// [`HybridConverter::last_report`]. Reset per run; a run that attaches a
    /// JATS document and returns early reports `Success` with every page
    /// done and no path counters.
    last_report: ConversionReport,
    /// Set by [`HybridConverter::close`]; a closed converter refuses work.
    closed: bool,
    /// Where this run's [`Phase::LoadModels`] pair stands (0.11).
    models_phase: ModelsPhase,
    /// Document IR for the last conversion run (0.11.0), read through
    /// [`HybridConverter::last_ir`]. Reset per run like `last_report`.
    last_ir: ConvertedIr,
    /// Per-family [`NodeId`] counters for `last_ir` (reset with it).
    ir_counters: [u32; 6],
}

impl HybridConverter {
    pub fn new(config: ConverterConfig, cache_dir: &Path) -> Self {
        let engine = OnnxEngine::new(&config, cache_dir);
        Self {
            config,
            engine,
            gate_stats: RenderGateStats::default(),
            math_source_report: MathSourceReport::default(),
            last_page_count: 0,
            last_report: ConversionReport::default(),
            closed: false,
            models_phase: ModelsPhase::default(),
            last_ir: ConvertedIr::default(),
            ir_counters: [0; 6],
        }
    }

    /// What this converter will do, per pass (0.9 vocabulary).
    ///
    /// Answerable before the first conversion: the requested words are
    /// always there, `landed` is `false`, and an auto-CUDA slot reports
    /// `providers = None` with its policy — probing CUDA would load the
    /// runtime just to describe a future load. Once a pass has opened, the
    /// answer is concrete.
    pub fn runtime_report(&self) -> RuntimeReport {
        let loaded = self.engine.loaded();
        let cuda = if loaded.any() {
            Some(embroider::cuda_available())
        } else {
            None
        };
        let plan = self.config.runtime_plan(cuda);
        let pass = |p: &crate::config::PassPlan, landed: bool| PassReport {
            providers: p.providers.clone(),
            policy: p.policy,
            precision: p.precision,
            landed,
        };
        RuntimeReport {
            device_requested: self.config.runtime.device.as_str(),
            precision_requested: self.config.runtime.precision.as_str(),
            passes: vec![
                ("encoder", pass(&plan.encoder, loaded.formula)),
                ("decoder", pass(&plan.decoder, loaded.formula)),
                ("layout", pass(&plan.layout, loaded.layout)),
                ("ocr", pass(&plan.ocr, loaded.ocr)),
                ("table", pass(&plan.table, loaded.table)),
                ("potatr", pass(&plan.potatr, loaded.potatr)),
            ],
        }
    }

    /// Convert one document and return its markdown together with the run's
    /// report (0.11.0).
    ///
    /// The canonical entry point: the pipeline entry-point guards (an open
    /// converter, an existing source inside the size limit, `work_dir`
    /// created), one dispatch by [`InputFormat::detect`], and the
    /// [`ConversionReport`] that dispatch wrote. `report` is the same value
    /// [`Self::last_report`] returns after the call, captured with the
    /// markdown so a caller needs one call instead of a convert and a
    /// follow-up question.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use bobine::{ConverterConfig, HybridConverter, ProgressHooks};
    ///
    /// let mut conv = HybridConverter::new(
    ///     ConverterConfig::default(),
    ///     std::path::Path::new("/tmp/cache"),
    /// );
    /// let out = conv.convert_document(
    ///     std::path::Path::new("paper.pdf"),
    ///     std::path::Path::new("/tmp/out"),
    ///     &ProgressHooks::default(),
    /// )?;
    /// println!("{} pages, {:?}", out.report.pages_done, out.report.status);
    /// # Ok::<(), bobine::BobineError>(())
    /// ```
    pub fn convert_document(
        &mut self,
        path: &Path,
        work_dir: &Path,
        hooks: &ProgressHooks<'_>,
    ) -> Result<ConvertedOutput> {
        self.verify_source(path)?;
        let format = InputFormat::detect(path)?;
        std::fs::create_dir_all(work_dir)?;
        let markdown = self.convert_format(path, format, work_dir, hooks)?;
        Ok(ConvertedOutput {
            markdown,
            report: self.last_report.clone(),
            ir: self.last_ir.clone(),
        })
    }

    /// Convert one document to markdown on this converter.
    ///
    /// The body of the pipeline's free function, on an object the caller
    /// holds: dispatch by [`InputFormat::detect`] (PDF → the ONNX slots,
    /// Office → office_oxide, JATS → its parser, text → read as UTF-8) and
    /// reuse every session this converter already has open. That is what
    /// makes a second file cheap instead of a model reload.
    ///
    /// A thin wrapper over [`Self::convert_document`] that keeps only the
    /// markdown; call that one to get the run's report as well.
    pub fn convert_to_markdown_with(
        &mut self,
        path: &std::path::Path,
        work_dir: &std::path::Path,
        hooks: &ProgressHooks<'_>,
    ) -> crate::error::Result<String> {
        self.convert_document(path, work_dir, hooks)
            .map(|output| output.markdown)
    }

    /// [`Self::convert_to_markdown_with`] on a format the caller detected.
    ///
    /// Crate-internal: the ingest pipeline detects once and passes the answer
    /// on, so one run reads the source prefix once instead of twice.
    pub(crate) fn convert_to_markdown_as(
        &mut self,
        path: &std::path::Path,
        format: crate::format::InputFormat,
        work_dir: &std::path::Path,
        hooks: &ProgressHooks<'_>,
    ) -> crate::error::Result<String> {
        self.verify_source(path)?;
        std::fs::create_dir_all(work_dir)?;
        self.convert_format(path, format, work_dir, hooks)
    }

    /// The pipeline entry-point guards: an open converter, an existing source
    /// inside the size limit.
    fn verify_source(&self, path: &Path) -> crate::error::Result<()> {
        self.ensure_open()?;
        if !path.is_file() {
            return Err(crate::error::BobineError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Document not found: {}", path.display()),
            )));
        }
        crate::input_limits::ensure_input_file_size(path)
    }

    /// The full ingestion pipeline on this converter (0.9, plan B4).
    ///
    /// Convert → write `<stem>.md` → stage images into the asset store and
    /// rewrite their links → Excel sheet siblings → optional lint hook.
    /// Sessions opened by this call stay open, so the next document reuses
    /// them; [`Self::close`] releases them and the caller owns that
    /// lifetime.
    pub fn ingest_document(
        &mut self,
        path: &std::path::Path,
        output_dir: &std::path::Path,
        lint_fn: Option<&crate::pipeline::LintFn<'_>>,
        hooks: &ProgressHooks<'_>,
    ) -> crate::error::Result<crate::pipeline::ConvertedDocument> {
        self.ensure_open()?;
        crate::pipeline::ingest_with_converter(self, path, output_dir, lint_fn, hooks)
    }

    /// Whether [`Self::close`] has been called.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Release every ONNX session this converter holds.
    ///
    /// Idempotent. After it, the converter refuses work: construct a new one
    /// (a closed converter is not silently rebuilt — a caller that wanted
    /// the sessions back would not know it paid a reload). Dropping the
    /// object releases them too; this is the deterministic way to say so.
    pub fn close(&mut self) {
        self.engine.close();
        self.closed = true;
    }

    fn ensure_open(&self) -> crate::error::Result<()> {
        if self.closed {
            return Err(crate::error::BobineError::Other(
                "converter was closed; construct a new HybridConverter".to_string(),
            ));
        }
        Ok(())
    }

    /// Render-health gate counters for the last conversion run.
    pub fn gate_stats(&self) -> &RenderGateStats {
        &self.gate_stats
    }

    /// Source counts and validation warnings from the most recent PDF pass.
    pub fn math_source_report(&self) -> &MathSourceReport {
        &self.math_source_report
    }

    /// What the last conversion run did: status, page counters, page issues.
    ///
    /// Answers "did this run degrade, and where": a partial conversion, a
    /// cancelled one, or pages that fell back from ONNX. Always populated —
    /// a non-PDF run reports [`RunStatus::Success`] with zero pages — and
    /// reset at the start of every run, so a warm converter describes its
    /// most recent document only.
    pub fn last_report(&self) -> &ConversionReport {
        &self.last_report
    }

    /// The document IR of the last conversion run (0.11.0).
    ///
    /// Built alongside the Markdown on every route: one
    /// [`Item::PageText`](crate::ir::Item::PageText) per page on the fast and
    /// surgical PDF paths and per document on non-PDF routes, or typed region
    /// nodes on the full-structure path. Reset at the start of every run
    /// alongside [`Self::last_report`]. Use
    /// [`crate::export::markdown::render_markdown`] to project it back to the
    /// returned Markdown.
    pub fn last_ir(&self) -> &ConvertedIr {
        &self.last_ir
    }

    /// Total page count of the document the last PDF pass opened.
    ///
    /// Zero for non-PDF work or when the source reported no count. Lets the
    /// ingest pipeline report `page_count` without re-opening the PDF.
    pub(crate) fn last_page_count(&self) -> usize {
        self.last_page_count
    }

    /// Reset the IR for a new run (same point as `last_report`).
    fn reset_ir(&mut self, promote_title: bool) {
        self.last_ir = ConvertedIr {
            promote_title,
            ..Default::default()
        };
        self.ir_counters = [0; 6];
    }

    /// Append one node to `last_ir`, assigning its per-kind id.
    fn push_ir_node(&mut self, item: Item, provenance: Option<Provenance>) -> NodeId {
        let kind = item.family_index();
        let index = self.ir_counters[kind];
        self.ir_counters[kind] += 1;
        let id = NodeId::from_parts(kind, index);
        self.last_ir.nodes.push(Node {
            id,
            item,
            provenance,
        });
        id
    }

    /// Record a non-PDF document as one `Item::PageText`.
    fn record_document_ir(&mut self, markdown: &str) {
        let item = Item::PageText {
            markdown: markdown.to_string(),
        };
        self.push_ir_node(item, None);
    }

    /// Record the attached-JATS early return as one `Item::PageText` (before
    /// title promotion, which the renderer applies from `promote_title`).
    fn record_attached_jats_ir(&mut self, markdown: &str) {
        let item = Item::PageText {
            markdown: markdown.to_string(),
        };
        let provenance = Some(Provenance {
            page: 0,
            bbox: None,
        });
        self.push_ir_node(item, provenance);
    }

    /// Record one PDF page's IR (page text or typed nodes + page ops) and its
    /// gallery tail.
    fn record_page_ir(&mut self, page: usize, ir: PageIr, markdown: &str, gallery: &[String]) {
        match ir {
            PageIr::Text => self.record_text_page_ir(page, markdown, gallery),
            PageIr::Typed {
                nodes,
                math_splices,
                unplaced_math,
                promote_headings,
                code_blocks,
            } => self.record_typed_page_ir(
                page,
                nodes,
                PageRender {
                    page,
                    math_splices,
                    unplaced_math,
                    promote_headings,
                    code_blocks,
                    gallery: gallery.to_vec(),
                },
            ),
        }
    }

    fn record_text_page_ir(&mut self, page: usize, markdown: &str, gallery: &[String]) {
        let item = Item::PageText {
            markdown: markdown.to_string(),
        };
        let provenance = Some(Provenance { page, bbox: None });
        self.push_ir_node(item, provenance);
        if !gallery.is_empty() {
            self.last_ir.page_render.push(PageRender {
                page,
                gallery: gallery.to_vec(),
                ..Default::default()
            });
        }
    }

    fn record_typed_page_ir(&mut self, page: usize, nodes: Vec<NodeDraft>, render: PageRender) {
        for draft in nodes {
            let provenance = Some(Provenance {
                page,
                bbox: draft.bbox,
            });
            self.push_ir_node(draft.item, provenance);
        }
        self.last_ir.page_render.push(render);
    }

    // ==================================================================
    // Top-level dispatch
    // ==================================================================

    /// Convert one source to markdown, dispatch by [`InputFormat::detect`].
    ///
    /// The size guard only: no `ensure_open`, no `create_dir_all`. That
    /// behaviour is frozen for direct callers; [`Self::convert_document`] is
    /// the preferred call, and the report-returning one.
    pub fn convert(&mut self, input: &Path, work_dir: &Path) -> Result<String> {
        crate::input_limits::ensure_input_file_size(input)?;
        self.convert_with(input, work_dir, &ProgressHooks::default())
    }

    /// [`Self::convert`] with caller hooks (the Python binding's `convert`).
    ///
    /// Same size-guard-only behaviour; [`Self::convert_document`] is the
    /// preferred call.
    #[cfg(feature = "extension-module")]
    pub(crate) fn convert_with_hooks(
        &mut self,
        input: &Path,
        work_dir: &Path,
        hooks: &ProgressHooks<'_>,
    ) -> Result<String> {
        crate::input_limits::ensure_input_file_size(input)?;
        self.convert_with(input, work_dir, hooks)
    }

    /// Route one source to its parser, hooks included.
    ///
    /// The single dispatch point behind [`Self::convert`] (default hooks) and
    /// `convert_to_markdown_with` (caller hooks). It runs no checks of its
    /// own: `convert` keeps its size guard and stays without `ensure_open`
    /// or `create_dir_all`, which belong to the pipeline entry points. The
    /// format comes from [`InputFormat::detect`], the one detection.
    fn convert_with(
        &mut self,
        path: &Path,
        work_dir: &Path,
        hooks: &ProgressHooks<'_>,
    ) -> Result<String> {
        let format = InputFormat::detect(path)?;
        self.convert_format(path, format, work_dir, hooks)
    }

    /// Dispatch one source as a format the caller already detected.
    ///
    /// Split from [`Self::convert_with`] so the ingest pipeline can detect
    /// once and reuse the answer for the page count and the Excel siblings.
    pub(crate) fn convert_format(
        &mut self,
        path: &Path,
        format: InputFormat,
        work_dir: &Path,
        hooks: &ProgressHooks<'_>,
    ) -> Result<String> {
        // Covers every format: a non-PDF run reports Success with zero pages.
        self.last_report = ConversionReport::default();
        self.reset_ir(false);
        match format {
            InputFormat::Pdf => self.convert_pdf_with(path, work_dir, hooks),
            InputFormat::Docx
            | InputFormat::Xlsx
            | InputFormat::Pptx
            | InputFormat::Doc
            | InputFormat::Xls
            | InputFormat::Ppt => {
                let md = self.convert_office_staged(path, format, work_dir, hooks)?;
                self.record_document_ir(&md);
                Ok(md)
            }
            // Structured source beats the text fallback: JATS carries
            // MathML/table/figure structure that plain UTF-8 reading
            // would flatten into tag soup.
            InputFormat::Jats => {
                emit_phase(hooks, Phase::Source, PhaseEvent::Started);
                let doc = self.convert_jats(path, work_dir)?;
                emit_phase(hooks, Phase::Source, PhaseEvent::Completed);
                emit_phase(hooks, Phase::Assemble, PhaseEvent::Started);
                let md = std::fs::read_to_string(&doc.md_path).map_err(BobineError::Io)?;
                emit_phase(hooks, Phase::Assemble, PhaseEvent::Completed);
                self.record_document_ir(&md);
                Ok(md)
            }
            InputFormat::Text => {
                emit_phase(hooks, Phase::Source, PhaseEvent::Started);
                let md = self.convert_text(path)?;
                emit_phase(hooks, Phase::Source, PhaseEvent::Completed);
                // The read is the whole conversion, but the pair stays so
                // every non-PDF route reports the same two phases.
                emit_phase(hooks, Phase::Assemble, PhaseEvent::Started);
                emit_phase(hooks, Phase::Assemble, PhaseEvent::Completed);
                self.record_document_ir(&md);
                Ok(md)
            }
        }
    }

    /// Convert an in-memory document, when its backend takes bytes.
    ///
    /// `name` supplies the extension hint for [`InputFormat::detect_bytes`] and
    /// the `<stem>.md` name JATS stages under `work_dir`; `bytes` is the whole
    /// source, under the same size limit as a file. JATS and text convert
    /// today — every other format refuses with
    /// [`BobineError::UnsupportedFormat`] instead of writing `bytes` to a
    /// temporary file behind the caller's back (PDF bytes wait until
    /// `pdf_oxide` can open from memory).
    ///
    /// Emits the same phase pairs as the path routes ([`Phase::Source`] and
    /// [`Phase::Assemble`]) and resets [`Self::last_report`], so a caller sees
    /// one run either way. For markdown and report in one call, convert a
    /// path with [`Self::convert_document`].
    pub fn convert_bytes(
        &mut self,
        name: &str,
        bytes: &[u8],
        work_dir: &Path,
        hooks: &ProgressHooks<'_>,
    ) -> Result<String> {
        crate::input_limits::ensure_input_bytes_size(name, bytes.len() as u64)?;
        let format = InputFormat::detect_bytes(name, bytes)?;
        self.last_report = ConversionReport::default();
        self.reset_ir(false);
        match format {
            InputFormat::Jats => {
                emit_phase(hooks, Phase::Source, PhaseEvent::Started);
                let xml = std::str::from_utf8(bytes).map_err(|e| {
                    BobineError::UnsupportedFormat(format!(
                        "{name}: JATS input is not valid UTF-8: {e}"
                    ))
                })?;
                let out = crate::jats::convert_jats_str(xml)?;
                // Same staging as the path route: the markdown lands in
                // `work_dir`, which is also where extracted assets go.
                std::fs::create_dir_all(work_dir)?;
                let stem = Path::new(name)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("document");
                let md_path = work_dir.join(format!("{stem}.md"));
                emit_phase(hooks, Phase::Source, PhaseEvent::Completed);
                emit_phase(hooks, Phase::Assemble, PhaseEvent::Started);
                std::fs::write(&md_path, &out.markdown)?;
                emit_phase(hooks, Phase::Assemble, PhaseEvent::Completed);
                self.record_document_ir(&out.markdown);
                Ok(out.markdown)
            }
            InputFormat::Text => {
                emit_phase(hooks, Phase::Source, PhaseEvent::Started);
                let md = std::str::from_utf8(bytes)
                    .map_err(|e| {
                        BobineError::UnsupportedFormat(format!(
                            "{name}: text input is not valid UTF-8: {e}"
                        ))
                    })?
                    .to_string();
                emit_phase(hooks, Phase::Source, PhaseEvent::Completed);
                emit_phase(hooks, Phase::Assemble, PhaseEvent::Started);
                emit_phase(hooks, Phase::Assemble, PhaseEvent::Completed);
                self.record_document_ir(&md);
                Ok(md)
            }
            other => Err(BobineError::UnsupportedFormat(format!(
                "{name}: converting {other} from bytes is not supported yet; pass a path"
            ))),
        }
    }

    /// Text fallback for extensions without a dedicated parser. It rejects known
    /// binary extensions and content classified as binary before reading the full
    /// file as UTF-8.
    ///
    /// [`InputFormat::detect`] applies the same check before it reports
    /// [`InputFormat::Text`], so the dispatcher only gets here for text; the
    /// guard stays for direct callers. [`Self::convert_document`] is the
    /// preferred call.
    pub fn convert_text(&mut self, input: &Path) -> Result<String> {
        crate::input_limits::ensure_input_file_size(input)?;
        if binaryornot_rs::check::is_binary(input, true).map_err(BobineError::Io)? {
            return Err(BobineError::UnsupportedFormat(format!(
                "binary file, not text: {}",
                input.display()
            )));
        }
        std::fs::read_to_string(input).map_err(BobineError::Io)
    }

    // ==================================================================
    // PDF conversion
    // ==================================================================

    /// Convert a PDF to markdown, fast path and ONNX passes per the config.
    ///
    /// [`Self::convert_document`] is the preferred call (markdown plus the
    /// run's report in one hand-back).
    pub fn convert_pdf(&mut self, path: &Path, work_dir: &Path) -> Result<String> {
        self.convert_pdf_with(path, work_dir, &ProgressHooks::default())
    }

    /// Like [`convert_pdf`] but with progress/cancellation hooks.
    pub fn convert_pdf_with(
        &mut self,
        path: &Path,
        work_dir: &Path,
        hooks: &ProgressHooks<'_>,
    ) -> Result<String> {
        let mut pdf = PdfDocumentSource::open(path)?;
        self.convert_pdf_source(&mut pdf, work_dir, hooks)
    }

    /// Convert an already-opened document. Generic over any [`PdfSource`] —
    /// pass a `PdfDocumentSource`, or a custom source for testing / alternative
    /// PDF backends. The source trait remains backend-neutral.
    pub fn convert_pdf_source<S: PdfSource>(
        &mut self,
        pdf: &mut S,
        work_dir: &Path,
        hooks: &ProgressHooks<'_>,
    ) -> Result<String> {
        let started = std::time::Instant::now();
        self.math_source_report = MathSourceReport::default();
        // Every report here is documented "for the last conversion run": a
        // warm converter must not carry the previous document's counters.
        self.gate_stats = RenderGateStats::default();
        self.last_report = ConversionReport::default();
        self.reset_ir(self.config.text.promote_title);
        self.last_page_count = 0;
        self.models_phase = ModelsPhase::Pending;

        emit_phase(hooks, Phase::Source, PhaseEvent::Started);
        let n_pages = pdf.page_count()?;
        self.last_page_count = n_pages;
        self.last_report.pages_total = n_pages;

        let (attached_jats, embedded_math) = if self.config.math.allow_embedded_sources {
            self.extract_embedded_math_sources(pdf)
        } else {
            (None, Vec::new())
        };
        emit_phase(hooks, Phase::Source, PhaseEvent::Completed);
        if let Some(markdown) = attached_jats {
            // The document's own JATS carried the text: every page is done,
            // no per-page path ran, and nothing degraded.
            emit_phase(hooks, Phase::Assemble, PhaseEvent::Started);
            self.last_report.pages_done = n_pages;
            self.record_attached_jats_ir(&markdown);
            let md = if self.config.text.promote_title {
                promote_document_title(&markdown)
            } else {
                markdown
            };
            emit_phase(hooks, Phase::Assemble, PhaseEvent::Completed);
            return Ok(md);
        }

        std::fs::create_dir_all(work_dir)?;
        let mut blocks: Vec<String> = Vec::with_capacity(n_pages);

        emit_phase(hooks, Phase::Pages, PhaseEvent::Started);
        for i in 0..n_pages {
            if self.stop_before_page(hooks, started, i, n_pages) {
                break;
            }
            (hooks.on_page)(i, n_pages);
            // Embedded-image inventory: built once per page so the fast-path
            // interleave, the figure branch and the gallery tail all see the
            // same placements. Paths come straight from the pre-pass (which
            // picks the extension), bboxes from the same extraction order.
            let assets = if self.config.render.extract_images {
                match self.extract_page_images(pdf, i, work_dir) {
                    Ok(paths) => {
                        let page_h = page_media_box(pdf, i)
                            .ok()
                            .map(|m| m[3])
                            .filter(|&h| h > 0.0);
                        let infos = pdf.images(i).unwrap_or_default();
                        paths
                            .into_iter()
                            .zip(infos)
                            .map(|(path, im)| EmbeddedAsset {
                                rel_path: format!(
                                    "{}/p{}/{}",
                                    self.config.render.image_output_dir,
                                    i,
                                    path.file_name()
                                        .map(|n| n.to_string_lossy().into_owned())
                                        .unwrap_or_default()
                                ),
                                bbox_pts: im.bbox.map(|b| match page_h {
                                    Some(h) => flip_rect_topdown(b, h),
                                    None => b,
                                }),
                            })
                            .collect()
                    }
                    Err(e) => {
                        warn!("image extraction failed on page {}: {e}", i + 1);
                        self.last_report.issues.push(PageIssue::new(
                            i,
                            IssueKind::ImageExtraction,
                            e.to_string(),
                        ));
                        Vec::new()
                    }
                }
            } else {
                Vec::new()
            };
            let RoutedPage {
                markdown: page_md,
                path,
                ir: page_ir,
            } = self.route_page(pdf, i, work_dir, &assets, hooks)?;
            let gallery = if self.config.render.extract_images
                && self.config.render.append_unreferenced_images
            {
                gallery_sources(&page_md, &assets, &self.config.render, work_dir)
            } else {
                Vec::new()
            };
            self.record_page_ir(i, page_ir, &page_md, &gallery);
            let final_md = append_gallery_markdown(page_md, &gallery);
            if self.config.render.extract_images
                && !final_md.contains("![")
                && let Some(reason) = missing_figure_reason(pdf, i, &self.config.render)
            {
                warn!("page {}: {}", i + 1, reason);
                self.last_report
                    .issues
                    .push(PageIssue::new(i, IssueKind::MissingFigure, reason));
            }
            blocks.push(final_md);
            match path {
                PagePath::Fast => self.last_report.pages_fast += 1,
                PagePath::Surgical => self.last_report.pages_surgical += 1,
                PagePath::FullStructure => self.last_report.pages_full_structure += 1,
            }
            self.last_report.pages_done += 1;
        }

        emit_phase(hooks, Phase::Pages, PhaseEvent::Completed);
        emit_phase(hooks, Phase::Assemble, PhaseEvent::Started);
        let mut joined = blocks.join("\n\n---\n\n");
        if !embedded_math.is_empty() {
            if !joined.trim().is_empty() {
                joined.push_str("\n\n");
            }
            joined.push_str(&embedded_math.join("\n\n"));
        }
        self.last_ir.embedded_math_tail = embedded_math;
        self.finish_report();
        let md = if self.config.text.promote_title {
            promote_document_title(&joined)
        } else {
            joined
        };
        emit_phase(hooks, Phase::Assemble, PhaseEvent::Completed);
        Ok(md)
    }

    /// Should the run stop before converting page `index`?
    ///
    /// Two stops, tried in this order: the caller's cancellation hook (which
    /// wins when both apply, so a cancelled page keeps reporting
    /// `Cancelled`), then the configured document timeout. Each records its
    /// own issue and status. Kept out of the page loop so that loop's
    /// complexity does not grow with the timeout.
    fn stop_before_page(
        &mut self,
        hooks: &ProgressHooks<'_>,
        started: std::time::Instant,
        index: usize,
        n_pages: usize,
    ) -> bool {
        if !(hooks.should_continue)() {
            info!("conversion cancelled at page {} of {}", index + 1, n_pages);
            self.last_report.status = RunStatus::Cancelled;
            self.last_report.issues.push(PageIssue::new(
                index,
                IssueKind::Cancelled,
                format!("cancelled at page {} of {}", index + 1, n_pages),
            ));
            return true;
        }
        self.deadline_passed(started, index, n_pages)
    }

    /// Has the configured document timeout passed by the time page `index`
    /// is about to be converted?
    ///
    /// Records the stop on `true`: a `Timeout` issue on the page that was not
    /// started and `PartialSuccess`, the way a degraded page does. The check
    /// happens between pages only, so a single slow page can overrun the
    /// budget; and with no timeout configured it costs an `Option` test.
    fn deadline_passed(
        &mut self,
        started: std::time::Instant,
        index: usize,
        n_pages: usize,
    ) -> bool {
        let Some(limit) = self.config.runtime.document_timeout_secs else {
            return false;
        };
        let elapsed = started.elapsed().as_secs_f64();
        if elapsed <= limit {
            return false;
        }
        info!(
            "document timeout of {limit}s reached at page {} of {} (elapsed {elapsed:.3}s)",
            index + 1,
            n_pages
        );
        self.last_report.status = RunStatus::PartialSuccess;
        self.last_report.issues.push(PageIssue::new(
            index,
            IssueKind::Timeout,
            format!(
                "document timeout of {limit}s reached at page {} of {n_pages}",
                index + 1
            ),
        ));
        true
    }

    /// Settle the per-run report once every page is done.
    ///
    /// A cancelled run keeps `Cancelled`; otherwise any degraded page (or a
    /// document timeout) makes the run `PartialSuccess`. Every finished page
    /// must have been counted on exactly one path.
    fn finish_report(&mut self) {
        debug_assert_eq!(
            self.last_report.pages_fast
                + self.last_report.pages_surgical
                + self.last_report.pages_full_structure,
            self.last_report.pages_done,
            "each finished page is counted on exactly one path"
        );
        if self.last_report.status != RunStatus::Cancelled {
            let degraded = self.last_report.issues.iter().any(|issue| {
                matches!(
                    issue.kind,
                    IssueKind::ModelFallback
                        | IssueKind::ImageExtraction
                        | IssueKind::StructuredMathUnreadable
                        | IssueKind::Timeout
                        | IssueKind::MissingFigure
                )
            });
            self.last_report.status = if degraded {
                RunStatus::PartialSuccess
            } else {
                RunStatus::Success
            };
        }
    }

    fn extract_embedded_math_sources<S: PdfSource>(
        &mut self,
        pdf: &mut S,
    ) -> (Option<String>, Vec<String>) {
        let associated_formula_files = if self.config.math.prefer_structured_math {
            match pdf.associated_formula_files_with_limit(self.config.math.max_struct_nodes) {
                Ok(files) => files,
                Err(error) => {
                    self.math_source_report.warnings.push(format!(
                        "formula-associated file lookup failed; document-level MathML may include duplicates: {error}"
                    ));
                    std::collections::HashSet::new()
                }
            }
        } else {
            std::collections::HashSet::new()
        };
        let files = match pdf.embedded_files() {
            Ok(files) => files,
            Err(error) => {
                self.math_source_report.validation_skipped += 1;
                self.math_source_report
                    .warnings
                    .push(format!("embedded file extraction failed: {error}"));
                return (None, Vec::new());
            }
        };
        if files.is_empty() {
            return (None, Vec::new());
        }
        self.math_source_report.warnings.push(
            "pdf_oxide decodes embedded-file streams before Bobine applies max_embedded_bytes; the configured cap limits downstream parsing, not peak decompression memory".to_string(),
        );

        let mut markdown = Vec::new();
        for file in files {
            if associated_formula_files.contains(&file.filename) {
                continue;
            }
            if file.bytes.len() > self.config.math.max_embedded_bytes {
                self.math_source_report.validation_skipped += 1;
                self.math_source_report.warnings.push(format!(
                    "embedded source {} is {} bytes and exceeds max_embedded_bytes ({})",
                    file.filename,
                    file.bytes.len(),
                    self.config.math.max_embedded_bytes
                ));
                continue;
            }
            let extension = Path::new(&file.filename)
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if extension == "jats" {
                if self.config.math.prefer_embedded_jats
                    && let Some(jats) = self.embedded_jats(&file)
                {
                    return (Some(jats), Vec::new());
                }
                continue;
            }
            if !matches!(extension.as_str(), "mml" | "mathml" | "xml") {
                // `.tex` and unrecognized files remain available through
                // PdfSource::embedded_files(), but are never executed.
                continue;
            }
            let Ok(xml) = std::str::from_utf8(&file.bytes) else {
                self.math_source_report.validation_failed += 1;
                self.math_source_report
                    .warnings
                    .push(format!("embedded MathML {} is not UTF-8", file.filename));
                continue;
            };
            if extension == "xml" && !looks_like_jats_article(xml) {
                // Generic XML is only a formula source when it contains
                // MathML; other XML attachments do not alter PDF output.
                if !xml.contains("<math") && !xml.contains(":math") {
                    continue;
                }
            } else if extension == "xml" && looks_like_jats_article(xml) {
                if self.config.math.prefer_embedded_jats
                    && let Some(jats) = self.embedded_jats(&file)
                {
                    return (Some(jats), Vec::new());
                }
                continue;
            }
            match roxmltree::Document::parse(xml) {
                Ok(document) => {
                    for math in document
                        .descendants()
                        .filter(|node| node.is_element() && node.tag_name().name() == "math")
                    {
                        match crate::math_source::math_node_to_latex(math) {
                            Ok(latex) => {
                                let display = math.attribute("display") == Some("block")
                                    || math.ancestors().any(|ancestor| {
                                        matches!(
                                            ancestor.tag_name().name(),
                                            "disp-formula" | "display-formula"
                                        )
                                    });
                                if let Some(latex) = self.prepare_math_latex(
                                    &file.filename,
                                    latex,
                                    display,
                                    MathOrigin::EmbeddedSource,
                                ) {
                                    self.math_source_report.embedded_source_spans += 1;
                                    markdown.push(format_math_block(
                                        &latex,
                                        display,
                                        self.config.math.emit_provenance_comments,
                                        MathOrigin::EmbeddedSource,
                                    ));
                                }
                            }
                            Err(reason) => {
                                self.math_source_report.validation_failed += 1;
                                self.math_source_report
                                    .warnings
                                    .push(format!("embedded MathML {}: {reason}", file.filename));
                            }
                        }
                    }
                }
                Err(error) => {
                    self.math_source_report.validation_failed += 1;
                    self.math_source_report.warnings.push(format!(
                        "embedded MathML {} parse failed: {error}",
                        file.filename
                    ));
                }
            }
        }
        (None, markdown)
    }

    fn embedded_jats(&mut self, file: &EmbeddedFile) -> Option<String> {
        let xml = match std::str::from_utf8(&file.bytes) {
            Ok(xml) => xml,
            Err(error) => {
                self.math_source_report.validation_failed += 1;
                self.math_source_report.warnings.push(format!(
                    "embedded JATS {} is not UTF-8: {error}",
                    file.filename
                ));
                return None;
            }
        };
        match crate::jats::convert_jats_str(xml) {
            Ok(converted) if !converted.markdown.trim().is_empty() => {
                self.math_source_report.embedded_source_spans += converted.n_formulas;
                if self.config.math.validate_math && converted.n_formulas > 0 {
                    self.math_source_report.validation_skipped += converted.n_formulas;
                    self.math_source_report.warnings.push(
                        "KaTeX validation is not applied to formulas converted inside an embedded JATS document".to_string(),
                    );
                }
                Some(converted.markdown)
            }
            Ok(_) => None,
            Err(error) => {
                self.math_source_report.validation_failed += 1;
                self.math_source_report
                    .warnings
                    .push(format!("embedded JATS {} failed: {error}", file.filename));
                None
            }
        }
    }

    fn prepare_math_latex(
        &mut self,
        source: &str,
        latex: String,
        display: bool,
        origin: MathOrigin,
    ) -> Option<String> {
        let sanitized = match crate::sanitize::sanitize_latex(&latex) {
            Some(out) => {
                if out.latex != latex {
                    self.math_source_report.validation_repaired += 1;
                }
                out.latex
            }
            None => {
                self.math_source_report.validation_failed += 1;
                self.math_source_report.warnings.push(format!(
                    "{source}: LaTeX sanitizer rejected an unbalanced formula"
                ));
                return None;
            }
        };
        if self.config.math.validate_math {
            #[cfg(feature = "math-validate")]
            {
                if let Err(error) = crate::math_render::validate_latex(&sanitized, display) {
                    self.math_source_report.validation_failed += 1;
                    self.math_source_report.warnings.push(format!(
                        "{source}: KaTeX could not render {origin:?} LaTeX: {error}"
                    ));
                    return None;
                }
            }
            #[cfg(not(feature = "math-validate"))]
            {
                let _ = (display, origin);
                self.math_source_report.validation_skipped += 1;
                self.math_source_report.warnings.push(
                    "validate_math is enabled but bobine was built without the math-validate feature".to_string(),
                );
            }
        }
        Some(sanitized)
    }

    // ==================================================================
    // Per-page routing
    // ==================================================================

    fn route_page(
        &mut self,
        pdf: &mut dyn PdfSource,
        index: usize,
        work_dir: &Path,
        assets: &[EmbeddedAsset],
        hooks: &ProgressHooks<'_>,
    ) -> Result<RoutedPage> {
        let mut routed = self.route_page_inner(pdf, index, work_dir, assets, hooks)?;
        // Pattern-based section-heading promotion runs on every mode's output
        // (font heuristics miss numbered sections in all of them).
        if self.config.text.promote_headings {
            routed.apply_promote_headings();
        }
        // Code-block detection is a pure char scan — no ONNX needed. It only
        // appends to the page the path above produced, so the path is kept.
        if self.config.text.detect_code_blocks {
            let blocks = wrap_code_blocks(pdf, index);
            routed.append_code_blocks(blocks);
        }
        Ok(routed)
    }

    /// Body of [`Self::route_page`]: pick the page's converter path.
    ///
    /// Returns the markdown and which path produced it, so the run report can
    /// say how much of the document took the expensive route.
    fn route_page_inner(
        &mut self,
        pdf: &mut dyn PdfSource,
        index: usize,
        work_dir: &Path,
        assets: &[EmbeddedAsset],
        hooks: &ProgressHooks<'_>,
    ) -> Result<RoutedPage> {
        let structured = self.structured_math_for_page(pdf, index);
        if !self.config.routing.use_onnx || self.config.routing.routing_mode == RoutingMode::Never {
            let md = self.fast_markdown_placed(pdf, index, work_dir, assets)?;
            return Ok(RoutedPage::text(
                self.merge_structured_math(pdf, index, md, &structured),
                PagePath::Fast,
            ));
        }

        if self.config.routing.routing_mode == RoutingMode::Surgical {
            if is_scanned(pdf, index, self.config.text.scanned_text_threshold) {
                self.begin_models_phase(hooks);
                let loaded = self.engine.ensure_models();
                self.finish_models_phase(hooks, loaded.is_ok());
                loaded?;
                match self.full_structure_page_markdown(
                    pdf,
                    index,
                    work_dir,
                    assets,
                    &structured,
                    hooks,
                ) {
                    Ok(Some(page)) if !page.markdown.trim().is_empty() => {
                        info!("page {}: scanned → ONNX layout+OCR", index + 1);
                        return Ok(self.routed_full_page(pdf, index, page, &structured));
                    }
                    Err(e) => {
                        warn!(
                            "page {}: ONNX full-structure failed ({}); falling back to fast path",
                            index + 1,
                            e
                        );
                        self.last_report.issues.push(PageIssue::new(
                            index,
                            IssueKind::ModelFallback,
                            e.to_string(),
                        ));
                    }
                    _ => {}
                }
                let md = self.fast_markdown_placed(pdf, index, work_dir, assets)?;
                return Ok(RoutedPage::text(
                    self.merge_structured_math(pdf, index, md, &structured),
                    PagePath::Fast,
                ));
            }
            let md = self.surgical_page_markdown(pdf, index, work_dir, &structured, hooks)?;
            let md = interleave_images(pdf, index, &self.config.render, &md, work_dir, assets);
            return Ok(RoutedPage::text(
                self.merge_structured_math(pdf, index, md, &structured),
                PagePath::Surgical,
            ));
        }

        // AUTO / ALWAYS
        if needs_onnx(pdf, index, &self.config) {
            let full =
                self.full_structure_page_markdown(pdf, index, work_dir, assets, &structured, hooks);
            match full {
                Ok(Some(page)) if !page.markdown.trim().is_empty() => {
                    info!("page {} → ONNX layout+OCR", index + 1);
                    return Ok(self.routed_full_page(pdf, index, page, &structured));
                }
                Err(e) => {
                    warn!(
                        "page {}: ONNX full-structure failed ({}); falling back to fast path",
                        index + 1,
                        e
                    );
                    self.last_report.issues.push(PageIssue::new(
                        index,
                        IssueKind::ModelFallback,
                        e.to_string(),
                    ));
                }
                _ => {}
            }
        }

        let md = self.fast_markdown_placed(pdf, index, work_dir, assets)?;
        Ok(RoutedPage::text(
            self.merge_structured_math(pdf, index, md, &structured),
            PagePath::Fast,
        ))
    }

    /// Combine a successful full-structure page with structured-math merging
    /// and the matching IR representation (typed nodes when region dispatch
    /// produced them, otherwise a `PageText` fallback).
    fn routed_full_page(
        &self,
        pdf: &mut dyn PdfSource,
        index: usize,
        page: FullStructurePage,
        structured: &[MathSpan],
    ) -> RoutedPage {
        let (replacements, unplaced) = self.structured_math_ops(pdf, index, structured);
        let markdown = apply_structured_math(page.markdown, &replacements, &unplaced);
        if let Some(nodes) = page.nodes.filter(|nodes| !nodes.is_empty()) {
            let math_splices = replacements
                .into_iter()
                .map(|(needle, replacement)| MathSplice {
                    needle,
                    replacement,
                })
                .collect();
            return RoutedPage {
                markdown,
                path: PagePath::FullStructure,
                ir: PageIr::Typed {
                    nodes,
                    math_splices,
                    unplaced_math: unplaced,
                    promote_headings: false,
                    code_blocks: Vec::new(),
                },
            };
        }
        RoutedPage::text(markdown, PagePath::FullStructure)
    }

    fn structured_math_for_page(&mut self, pdf: &mut dyn PdfSource, index: usize) -> Vec<MathSpan> {
        if !self.config.math.prefer_structured_math {
            return Vec::new();
        }
        let mut spans = match pdf.structured_math_with_limits(
            index,
            self.config.math.max_struct_nodes,
            self.config.math.max_formula_attachment_bytes,
        ) {
            Ok(spans) => spans,
            Err(error) => {
                self.math_source_report.validation_skipped += 1;
                self.math_source_report.warnings.push(format!(
                    "page {} tagged math could not be read: {error}",
                    index + 1
                ));
                // Logged and swallowed otherwise: the page converts, its
                // tagged math does not.
                self.last_report.issues.push(PageIssue::new(
                    index,
                    IssueKind::StructuredMathUnreadable,
                    error.to_string(),
                ));
                return Vec::new();
            }
        };
        let mut accepted = Vec::with_capacity(spans.len());
        for mut span in spans.drain(..) {
            if span.page != index {
                self.math_source_report.warnings.push(format!(
                    "structured math source returned page {} while reading page {}",
                    span.page, index
                ));
                continue;
            }
            for warning in &span.warnings {
                let warning = format!("page {} structured math: {warning}", index + 1);
                if !self.math_source_report.warnings.contains(&warning) {
                    self.math_source_report.warnings.push(warning);
                }
            }
            match span.origin {
                MathOrigin::TaggedMathMl => self.math_source_report.tagged_spans += 1,
                MathOrigin::AssociatedFile => self.math_source_report.associated_file_spans += 1,
                MathOrigin::EmbeddedSource => self.math_source_report.embedded_source_spans += 1,
                MathOrigin::OcrTexTeller => self.math_source_report.ocr_spans += 1,
                MathOrigin::TextLayer => self.math_source_report.text_layer_spans += 1,
                MathOrigin::AltDescription => {
                    self.math_source_report.alt_only_spans += 1;
                    continue;
                }
            }
            if span.latex.trim().is_empty() {
                self.math_source_report.validation_failed += 1;
                continue;
            }
            let Some(latex) = self.prepare_math_latex(
                "tagged PDF formula",
                span.latex.clone(),
                span.display,
                span.origin,
            ) else {
                continue;
            };
            if latex != span.latex {
                span.confidence *= 0.95;
                span.warnings
                    .push("LaTeX sanitizer repaired the formula".into());
            }
            span.latex = latex;
            accepted.push(span);
        }
        if !accepted.is_empty() {
            self.math_source_report.pages_with_structured_math += 1;
        }
        accepted
    }

    fn merge_structured_math(
        &self,
        pdf: &mut dyn PdfSource,
        index: usize,
        markdown: String,
        spans: &[MathSpan],
    ) -> String {
        let (replacements, unplaced) = self.structured_math_ops(pdf, index, spans);
        apply_structured_math(markdown, &replacements, &unplaced)
    }

    /// Collect structured-math replacement pairs and unplaced fallback blocks
    /// without mutating the page Markdown (shared by the String path and the
    /// typed IR path).
    fn structured_math_ops(
        &self,
        pdf: &mut dyn PdfSource,
        index: usize,
        spans: &[MathSpan],
    ) -> (Vec<(String, String)>, Vec<String>) {
        let mut replacements = Vec::new();
        let mut unplaced = Vec::new();
        for span in spans {
            if span.origin == MathOrigin::AltDescription || span.latex.trim().is_empty() {
                continue;
            }
            let block = format_math_block(
                &span.latex,
                span.display,
                self.config.math.emit_provenance_comments,
                span.origin,
            );
            if let Some(bbox) = span.bbox {
                let needle = region_text(pdf, index, bbox);
                if needle.trim().is_empty() {
                    unplaced.push(block);
                } else {
                    replacements.push((needle, block));
                }
            } else {
                unplaced.push(block);
            }
        }
        (replacements, unplaced)
    }

    fn suppress_structured_ocr_boxes(&mut self, boxes: &mut Vec<Rect>, spans: &[MathSpan]) {
        let before = boxes.len();
        boxes.retain(|bbox| {
            !spans.iter().any(|span| {
                span.origin != MathOrigin::AltDescription
                    && span
                        .bbox
                        .is_some_and(|math_bbox| overlap_of_smaller_rect(bbox, &math_bbox) >= 0.35)
            })
        });
        self.math_source_report.suppressed_ocr_spans += before.saturating_sub(boxes.len());
    }

    /// Fast-path markdown with embedded figures interleaved at their visual
    /// positions. With `preserve_layout`, text comes from strict visual
    /// order (no heading promotion, no column merge, no table detection).
    fn fast_markdown_placed(
        &mut self,
        pdf: &mut dyn PdfSource,
        index: usize,
        work_dir: &Path,
        assets: &[EmbeddedAsset],
    ) -> Result<String> {
        let md = if self.config.render.preserve_layout {
            visual_order_page_markdown(pdf, index)?
        } else {
            fast_page_markdown(pdf, index)?
        };
        if self.config.routing.routing_mode == RoutingMode::Auto
            && self.config.render.extract_images
        {
            let vector_assets =
                extract_vector_figures(pdf, index, &self.config.render, work_dir, assets);
            if !vector_assets.is_empty() {
                let mut combined = Vec::with_capacity(assets.len() + vector_assets.len());
                combined.extend_from_slice(assets);
                combined.extend(vector_assets);
                return Ok(interleave_images(
                    pdf,
                    index,
                    &self.config.render,
                    &md,
                    work_dir,
                    &combined,
                ));
            }
        }
        Ok(interleave_images(
            pdf,
            index,
            &self.config.render,
            &md,
            work_dir,
            assets,
        ))
    }

    // ==================================================================
    // SURGICAL pipeline
    // ==================================================================

    /// Surgical page: fast text layer + formula crops → TexTeller → splice.
    ///
    /// The stages are [`Stage::SurgicalTextLayer`],
    /// [`Stage::SurgicalFormulaBoxes`], [`Stage::SurgicalCrops`],
    /// [`Stage::SurgicalRecognize`] and [`Stage::SurgicalSplice`], each
    /// measured into [`ConversionReport::stage_timings`]. State travels in a
    /// [`SurgicalWork`]; the two "nothing to do, keep the fast text" exits are
    /// where they were before the split.
    fn surgical_page_markdown(
        &mut self,
        pdf: &mut dyn PdfSource,
        index: usize,
        _work_dir: &Path,
        structured: &[MathSpan],
        hooks: &ProgressHooks<'_>,
    ) -> Result<String> {
        let fast_md = self.timed(Stage::SurgicalTextLayer, |_| {
            fast_page_markdown(&mut *pdf, index)
        })?;
        let mut work = SurgicalWork {
            fast_md,
            boxes: Vec::new(),
            dpi: self.config.render.formula_dpi,
            line_height: 0.0,
            clusters: Vec::new(),
            crops: Vec::new(),
        };
        self.timed(Stage::SurgicalFormulaBoxes, |s| {
            s.surgical_formula_boxes(&mut *pdf, index, structured, hooks, &mut work)
        });
        if work.boxes.is_empty() {
            return Ok(work.fast_md);
        }
        if !self.timed(Stage::SurgicalCrops, |s| {
            s.surgical_crops(&mut *pdf, index, &mut work)
        })? {
            return Ok(work.fast_md);
        }
        let replacements = self.timed(Stage::SurgicalRecognize, |s| {
            s.surgical_recognize(&mut *pdf, index, hooks, &work)
        })?;
        Ok(self.timed(Stage::SurgicalSplice, |_| {
            splice(&work.fast_md, &replacements)
        }))
    }

    /// [`Stage::SurgicalFormulaBoxes`]: math-font boxes from the text layer,
    /// with the layout model as fallback, minus what tagged math covers.
    ///
    /// Empty `work.boxes` is the "no formula on this page" exit; the caller
    /// keeps the fast text.
    fn surgical_formula_boxes(
        &mut self,
        pdf: &mut dyn PdfSource,
        index: usize,
        structured: &[MathSpan],
        hooks: &ProgressHooks<'_>,
        work: &mut SurgicalWork,
    ) {
        work.boxes = math_boxes_from_chars(
            pdf,
            index,
            self.config.text.min_formula_math_chars,
            1.5,
            1.5,
        );
        if work.boxes.is_empty() && self.config.text.formula_layout_fallback {
            // P2 fallback: use RapidLayout to find equations when text-layer
            // has no math fonts (Word/InDesign/OCR output).
            if let Ok(img) = render_page_image(pdf, index, work.dpi) {
                let scale = work.dpi as f32 / 72.0;
                self.begin_models_phase(hooks);
                let regions = self.engine.layout_regions(&img);
                self.finish_models_phase(hooks, regions.is_ok());
                if let Ok(regions) = regions {
                    work.boxes = regions
                        .into_iter()
                        .filter(|r| {
                            MATH_LAYOUT_LABELS
                                .iter()
                                .any(|k| r.label.to_lowercase().contains(k))
                        })
                        .map(|r| {
                            Rect::new(
                                r.x0 / scale,
                                r.y0 / scale,
                                (r.x1 - r.x0) / scale,
                                (r.y1 - r.y0) / scale,
                            )
                        })
                        .collect();
                }
            }
        }
        self.suppress_structured_ocr_boxes(&mut work.boxes, structured);
    }

    /// [`Stage::SurgicalCrops`]: render the page, cluster the boxes and crop
    /// one in-memory image per cluster.
    ///
    /// `Ok(false)` is the "nothing croppable" exit: the caller keeps the fast
    /// text and no model ran.
    fn surgical_crops(
        &mut self,
        pdf: &mut dyn PdfSource,
        index: usize,
        work: &mut SurgicalWork,
    ) -> Result<bool> {
        let dpi = work.dpi;
        let img = render_page_image(pdf, index, dpi)?;
        let media = page_media_box(pdf, index)?;
        let page_h = media[3];

        work.line_height = estimate_line_height(pdf, index, page_h);

        // Fewer, better crops: the tight char gaps above (1.5x) fragment
        // more than the full-structure path, so cluster same-line/stacked
        // fragments (see `cluster_math_boxes`) — each cluster costs one
        // decode, positioned at its first member's needle.
        let mut chars = pdf.chars(index).unwrap_or_default();
        flip_chars_topdown(&mut chars, page_h);
        work.clusters = cluster_math_boxes(&work.boxes, &chars, work.line_height);

        // Glyph-tight crop (no padding): text-layer math boxes already hug
        // the formula; the old 4 pt pad bled surrounding prose into the
        // crop and fed garbage to TexTeller.
        for (j, cluster) in work.clusters.iter().enumerate() {
            if let Some(crop) = crop_image(&img, cluster.bounds, dpi, 0.0)
                && crop.width() >= 4
                && crop.height() >= 4
            {
                work.crops.push((j, crop));
            }
        }
        Ok(!work.crops.is_empty())
    }

    /// [`Stage::SurgicalRecognize`]: one budgeted TexTeller decode per crop,
    /// and the needle/replacement pairs that carry the result into the text
    /// layer. Implausible decodes are dropped instead of spliced.
    fn surgical_recognize(
        &mut self,
        pdf: &mut dyn PdfSource,
        index: usize,
        hooks: &ProgressHooks<'_>,
        work: &SurgicalWork,
    ) -> Result<Vec<(String, String)>> {
        info!(
            "page {}: {} formula cluster(s) → OCR ({} boxes)",
            index + 1,
            work.crops.len(),
            work.boxes.len(),
        );

        let mut replacements: Vec<(String, String)> = Vec::new();
        self.begin_models_phase(hooks);
        for (j, crop) in &work.crops {
            let cluster = &work.clusters[*j];
            let budget = crop_decode_budget(cluster.bounds);
            let latex = self.engine.recognize_formula_image_capped(crop, budget);
            self.finish_models_phase(hooks, latex.is_ok());
            if let Some(latex) = latex? {
                let Some(latex) = sanitize_ocr_latex(&self.config, &latex) else {
                    continue;
                };
                if !plausible_display_latex(&latex) {
                    continue;
                }
                let display = cluster.bounds.height > 1.6 * work.line_height
                    || cluster.bounds.width > self.config.text.formula_inline_max_width_pts as f32;
                let wrapped = if display {
                    format!("$$\n{}\n$$", latex)
                } else {
                    format!("${}$", latex)
                };
                if let Some((first, rest)) = cluster.members.split_first() {
                    replacements.push((region_text(pdf, index, *first), wrapped));
                    self.math_source_report.ocr_spans += 1;
                    // Absorbed members' text is covered by the merged
                    // decode — delete it so it isn't duplicated.
                    for m in rest {
                        replacements.push((region_text(pdf, index, *m), String::new()));
                    }
                }
            }
        }
        Ok(replacements)
    }

    // ==================================================================
    // Helpers
    // ==================================================================

    fn extract_page_images(
        &self,
        pdf: &mut dyn PdfSource,
        index: usize,
        dir: &Path,
    ) -> Result<Vec<std::path::PathBuf>> {
        // Structured layout: <work>/<image_output_dir>/p{page}/img{k}.{ext}
        let out_dir = dir
            .join(&self.config.render.image_output_dir)
            .join(format!("p{}", index));
        pdf.extract_image_files(index, &out_dir, "img")
    }

    /// Whether this run's ONNX work still has a session to open.
    ///
    /// Sessions are lazy, so this is the honest "will a load actually happen"
    /// question at the moment a page takes the heavy path: the slots the
    /// routing mode uses, minus what this converter already holds.
    fn models_pending(&self) -> bool {
        let loaded = self.engine.loaded();
        match self.config.routing.routing_mode {
            RoutingMode::Never => false,
            RoutingMode::Surgical => {
                !loaded.formula || (self.config.text.formula_layout_fallback && !loaded.layout)
            }
            RoutingMode::Auto | RoutingMode::Always => {
                !loaded.formula || !loaded.layout || !loaded.ocr
            }
        }
    }

    /// Open the run's [`Phase::LoadModels`] pair if this page's ONNX work is
    /// about to load a session for the first time.
    fn begin_models_phase(&mut self, hooks: &ProgressHooks<'_>) {
        if self.models_phase == ModelsPhase::Pending && self.models_pending() {
            self.models_phase = ModelsPhase::Started;
            emit_phase(hooks, Phase::LoadModels, PhaseEvent::Started);
        }
    }

    /// Close the pair once a load has landed, so a run that loads nothing
    /// emits no `LoadModels` event at all and a failed load emits no
    /// `Completed`.
    fn finish_models_phase(&mut self, hooks: &ProgressHooks<'_>, load_ok: bool) {
        if load_ok && self.models_phase == ModelsPhase::Started && self.engine.loaded().any() {
            self.models_phase = ModelsPhase::Done;
            emit_phase(hooks, Phase::LoadModels, PhaseEvent::Completed);
        }
    }

    /// Convert an Office document to markdown via office_oxide.
    ///
    /// Associated function: uses no converter state, config, or models.
    /// Image links are returned as upstream renders them (relationship ids
    /// for docx, dropped for pptx/xlsx drawings) — use [`Self::convert`]
    /// (the extension dispatcher) to stage pictures into the work dir and
    /// rewrite links to staged files.
    pub fn convert_office(path: &Path) -> Result<String> {
        crate::input_limits::ensure_input_file_size(path)?;
        use office_oxide::Document;
        let doc =
            Document::open(path).map_err(|e| BobineError::OfficeOxide(format!("open: {e}")))?;
        Ok(doc.to_markdown())
    }

    /// Dispatcher-facing Office conversion: markdown plus staged pictures.
    ///
    /// Honors `render.extract_images` (off → upstream markdown untouched).
    /// Pictures stage into `<work_dir>/<image_output_dir>/office/` and links
    /// rewrite to those relative paths, so the ingest pipeline's
    /// `stage_images` pass promotes them to `okf-asset://` like PDF figures.
    /// Parsing is [`Phase::Source`]; the staging is [`Phase::Assemble`].
    fn convert_office_staged(
        &self,
        path: &Path,
        format: InputFormat,
        work_dir: &Path,
        hooks: &ProgressHooks<'_>,
    ) -> Result<String> {
        use office_oxide::Document;
        emit_phase(hooks, Phase::Source, PhaseEvent::Started);
        let doc =
            Document::open(path).map_err(|e| BobineError::OfficeOxide(format!("open: {e}")))?;
        let md = doc.to_markdown();
        emit_phase(hooks, Phase::Source, PhaseEvent::Completed);

        emit_phase(hooks, Phase::Assemble, PhaseEvent::Started);
        let md = self.stage_office_images(path, format, work_dir, &doc, md)?;
        emit_phase(hooks, Phase::Assemble, PhaseEvent::Completed);
        Ok(md)
    }

    /// The [`Phase::Assemble`] half of [`Self::convert_office_staged`]:
    /// collect the package pictures, write them beside the markdown and
    /// rewrite the links. No-op when `render.extract_images` is off.
    fn stage_office_images(
        &self,
        path: &Path,
        format: InputFormat,
        work_dir: &Path,
        doc: &office_oxide::Document,
        md: String,
    ) -> Result<String> {
        if !self.config.render.extract_images {
            return Ok(md);
        }
        if format == InputFormat::Pptx {
            let pptx = office_oxide::pptx::PptxDocument::open(path)
                .map_err(|e| BobineError::OfficeOxide(format!("open pptx images: {e}")))?;
            let slides = crate::office_images::collect_pptx_slide_images(&pptx);
            let dest = work_dir
                .join(&self.config.render.image_output_dir)
                .join("office");
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("document");
            return crate::office_images::splice_pptx_images_by_slide(&md, &slides, &dest, stem);
        }
        let images = {
            let ir_images = crate::office_images::collect_office_images(&doc.to_ir());
            if ir_images.is_empty() {
                // xlsx drawings do not reach the IR — scan package media.
                crate::office_images::collect_package_images(path)
            } else {
                ir_images
            }
        };
        if images.is_empty() {
            return Ok(md);
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("document");
        let dest = work_dir
            .join(&self.config.render.image_output_dir)
            .join("office");
        crate::office_images::splice_office_images(&md, &images, &dest, stem)
    }
}

// ======================================================================
// Free functions
// ======================================================================

/// Pick the gallery of UNREFERENCED embedded images for a page.
///
/// Unlike the previous all-or-nothing rule (any `![` suppressed the whole
/// gallery, losing figures that the layout model missed), each asset is now
/// judged individually: assets already referenced inline are skipped, and
/// decoration-sized placements (below `min_figure_area_pts`) are dropped.
/// Assets without a known bbox cannot be size-judged and stay candidates —
/// they may be content the source could not localize.
///
/// Returns the image sources in order; the Markdown projection and the IR
/// record both use them.
fn gallery_sources(
    md: &str,
    assets: &[EmbeddedAsset],
    render: &crate::config::RenderOpts,
    work_dir: &Path,
) -> Vec<String> {
    let mut sources = Vec::new();
    for a in assets {
        // Inline references take two shapes: plain links carry the
        // rel path, embed-mode spans carry the deterministic data URI
        // (same bytes → same base64), so probe for whichever applies.
        let src = figure_src(work_dir, &a.rel_path, render);
        let referenced = if src == a.rel_path {
            md.contains(&format!("({src})"))
        } else {
            md.contains(src.as_str())
        };
        if referenced {
            continue; // already referenced inline by figure branch / interleave
        }
        if let Some(b) = a.bbox_pts
            && f64::from(b.width) * f64::from(b.height) < render.min_figure_area_pts
        {
            continue; // decoration (logo/rule/bullet)
        }
        sources.push(src);
    }
    sources
}

/// Append the IR's gallery sources to a page as `![](src)` lines.
fn append_gallery_markdown(md: String, sources: &[String]) -> String {
    if sources.is_empty() {
        return md;
    }
    let mut gallery = String::new();
    for src in sources {
        gallery.push_str(&format!("![]({src})\n"));
    }
    format!("{}\n\n{}", md, gallery)
}

// ======================================================================
// Fast-path image interleaving
// ======================================================================

/// Collapse runs of whitespace so md text and char-line text compare equal
/// despite reflow; returns the normalized string plus the original byte
/// offset of every surviving char.
fn normalize_with_offsets(s: &str) -> (String, Vec<usize>) {
    let mut norm = String::with_capacity(s.len());
    let mut offsets = Vec::with_capacity(s.len());
    let mut last_ws = true; // skip leading
    for (i, ch) in s.char_indices() {
        if ch.is_whitespace() {
            if !last_ws {
                norm.push(' ');
                offsets.push(i);
            }
            last_ws = true;
        } else {
            norm.push(ch);
            offsets.push(i);
            last_ws = false;
        }
    }
    while norm.ends_with(' ') {
        norm.pop();
        offsets.pop();
    }
    (norm, offsets)
}

/// Insert inline-image links into fast-path markdown at their visual
/// positions.
///
/// Anchoring works on the TEXT LAYER, not the markdown: chars are clustered
/// into lines with [`cluster_lines`], each asset is placed before the first
/// line that starts below its bbox bottom, and that line's text is located
/// in the markdown with a monotone substring search (pdf_oxide emits text in
/// reading order, so line order and markdown order agree). Lines whose text
/// can't be found — e.g. swallowed by paragraph reflow or table detection —
/// are skipped entirely — [`maybe_append_gallery`] is the single tail
/// fallback for them (and for unplaced assets).
///
/// Limitation: on multi-column pages an anchor may resolve into the other
/// column's same-height text. Acceptable v1 trade-off vs. losing placement
/// entirely.
/// If `text` looks like a figure/table caption ("Figure 3: …", "Fig. S1 …",
/// "Table 2 …"), return a collapsed, truncated single-line version suitable
/// for image alt text. Non-captions yield `None` — empty alt is better than
/// a wrong one.
fn caption_alt(text: &str, max_chars: usize) -> Option<String> {
    caption_alt_kind(text, max_chars, true, true)
}

fn figure_caption_alt(text: &str, max_chars: usize) -> Option<String> {
    caption_alt_kind(text, max_chars, true, false)
}

fn table_caption_alt(text: &str, max_chars: usize) -> Option<String> {
    caption_alt_kind(text, max_chars, false, true)
}

fn caption_alt_kind(
    text: &str,
    max_chars: usize,
    allow_figure: bool,
    allow_table: bool,
) -> Option<String> {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut words = collapsed.split(' ');
    let first = words.next()?.trim_end_matches(['.', ':']).to_lowercase();
    let is_fig = matches!(first.as_str(), "figure" | "fig" | "abb" | "plate");
    let is_tab = first == "table";
    if !((allow_figure && is_fig) || (allow_table && is_tab)) {
        return None;
    }
    let rest = words.next()?;
    if rest.is_empty() {
        return None;
    }
    // The token after the keyword should identify the figure: a number,
    // a supplementary tag ("S1"), or nothing but punctuation.
    // (`rest` is non-empty per the check above; `map_or` avoids an unwrap
    // on untrusted caption text.)
    if !rest.chars().next().is_some_and(|c| c.is_ascii_digit())
        && !rest.chars().any(|c| c.is_ascii_alphanumeric())
    {
        return None;
    }
    let mut out = String::new();
    for w in collapsed.split(' ') {
        if out.len() + w.len() + 1 > max_chars {
            out.push('…');
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(w);
    }
    // Alt-text syntax: square brackets would terminate the ![...] run.
    Some(out.replace(['[', ']'], ""))
}

// ======================================================================
// Heading promotion (pattern-based scholarly outline)
// ======================================================================

/// Promote scholarly section headings that font heuristics leave as bold or
/// plain text ("I. INTRODUCTION", "**3.1** **Encoder** **and** **Decoder**
/// **Stacks**") to markdown headings. Applied to every mode's output —
/// pdf_oxide's `detect_headings` only catches display titles, and DocLayout's
/// single `title` class gives no hierarchy.
pub(crate) fn promote_headings(md: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut in_fence = false;
    for line in md.split('\n') {
        let t = line.trim();
        if t.starts_with("```") {
            in_fence = !in_fence;
            out.push(line.to_string());
            continue;
        }
        if !in_fence && let Some(h) = promote_heading_line(t) {
            out.push(h);
            continue;
        }
        out.push(line.to_string());
    }
    out.join("\n")
}

/// Promote a single line if it matches a guarded section-heading pattern.
fn promote_heading_line(t: &str) -> Option<String> {
    // Reject list/quote/table/image lines; note "**" bold runs are fine,
    // only single-star bullets are excluded.
    if t.starts_with(['#', '|', '>', '-', '!']) || t.starts_with("* ") || t == "*" {
        return None;
    }
    let bare = t.replace("**", "");
    let bare = bare.trim();
    let (level, rest, list_risk) = split_section_prefix(bare)?;
    // Uppercase/bold headings pass outright; otherwise accept short,
    // title-like remainders ("Encoder and Decoder Stacks"). Single-number
    // prefixes ("1.") are excluded from that relaxation because they are
    // indistinguishable from markdown ordered-list items.
    let ok =
        plausible_heading_text(rest) || bold_dominant(t) || (!list_risk && short_title_like(rest));
    if !ok {
        return None;
    }
    Some(format!("{} {}", "#".repeat(level), rest))
}

/// Split a leading section-number/letter prefix from the heading text:
/// roman ("I." → H2), decimal ("3.1" → H3, "3.1.1" → H4), plain number
/// ("3." → H2, flagged as list-risky), capital letter ("A." → H3).
fn split_section_prefix(s: &str) -> Option<(usize, &str, bool)> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    // Decimal / numbered sections.
    if b[0].is_ascii_digit() {
        let mut i = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let mut parts = 1;
        loop {
            if i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
                parts += 1;
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            } else {
                break;
            }
        }
        if i < b.len() && b[i] == b'.' {
            i += 1;
        }
        if i < b.len() && (b[i] == b' ' || b[i] == b'\t') {
            let rest = s[i..].trim();
            // Section numbering starts at 1 — "0 H" is figure-axis junk.
            let leading_ok = s[..i]
                .trim_end_matches('.')
                .parse::<u32>()
                .map_or(true, |v| v > 0);
            if !rest.is_empty() && leading_ok {
                let level = match parts {
                    1 => 2,
                    2 => 3,
                    _ => 4,
                };
                // "1. item" is exactly ordered-list syntax — list-risky.
                return Some((level, rest, parts == 1));
            }
        }
        return None;
    }
    // Roman numerals, longest first.
    const ROMANS: [&str; 12] = [
        "XII", "XI", "IX", "VIII", "VII", "VI", "IV", "X", "V", "III", "II", "I",
    ];
    for r in ROMANS {
        if let Some(after_dot) = s.strip_prefix(r).and_then(|x| x.strip_prefix(". ")) {
            let rest = after_dot.trim();
            if !rest.is_empty() {
                return Some((2, rest, true));
            }
        }
    }
    // Single capital letter.
    let c = b[0] as char;
    if c.is_ascii_uppercase()
        && let Some(after_dot) = s[1..].strip_prefix(". ")
    {
        let rest = after_dot.trim();
        if !rest.is_empty() {
            return Some((3, rest, false));
        }
    }
    None
}

/// Short, title-shaped remainder: few words (≤8), starts capitalized, no
/// commas or trailing sentence punctuation.
fn short_title_like(rest: &str) -> bool {
    if rest.ends_with(['.', ',', ';', ':']) || rest.contains(',') || rest.contains('=') {
        return false;
    }
    // Numeric tokens ("0.00", "5000") smell of axis labels, not titles.
    if rest.split_whitespace().any(|w| w.parse::<f64>().is_ok()) {
        return false;
    }
    let starts_capital = match rest.split_whitespace().next() {
        Some(w) => w.chars().next().is_some_and(|c| c.is_uppercase()),
        None => false,
    };
    starts_capital && rest.split_whitespace().count() <= 8
}

/// Text guards against promoting prose: short, few words, no trailing
/// sentence punctuation, and either mostly uppercase or (checked separately)
/// predominantly bold-wrapped by the source markdown.
fn plausible_heading_text(rest: &str) -> bool {
    if rest.is_empty() || rest.len() > 100 {
        return false;
    }
    if rest.ends_with(['.', ',', ';', '!']) {
        return false;
    }
    if rest.split_whitespace().count() > 14 {
        return false;
    }
    // Axis labels and equation debris ("Time t = 0.00", "H") are not
    // headings.
    if rest.contains('=') {
        return false;
    }
    if rest.split_whitespace().any(|w| w.parse::<f64>().is_ok()) {
        return false;
    }
    let letters = rest.chars().filter(|c| c.is_ascii_alphabetic()).count();
    if letters < 3 {
        return false;
    }
    let upper = rest.chars().filter(|c| c.is_ascii_uppercase()).count();
    upper * 10 >= letters * 7
}

/// True when >60% of the line's non-whitespace chars sit inside `**…**`
/// runs — pdf_oxide wraps heading-font text in bold markers.
fn bold_dominant(line: &str) -> bool {
    let segs: Vec<&str> = line.split("**").collect();
    if segs.len() < 3 {
        return false;
    }
    let nsw = |x: &str| x.chars().filter(|c| !c.is_whitespace()).count();
    let total: usize = segs.iter().map(|x| nsw(x)).sum();
    let bold: usize = segs
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == 1)
        .map(|(_, x)| nsw(x))
        .sum();
    total > 0 && bold * 10 >= total * 6
}

/// Document-level title promotion: if the very first content block is a short
/// non-sentence line, make it the `#` title; otherwise promote the first
/// heading found near the top of the document to level 1.
pub(crate) fn promote_document_title(md: &str) -> String {
    let lines: Vec<&str> = md.split('\n').collect();
    let is_content = |l: &str| {
        let t = l.trim();
        !t.is_empty() && t != "---"
    };
    // Case 1: first content line is itself title-like and not yet a heading.
    if let Some(i) = lines.iter().position(|l| is_content(l)) {
        let t = lines[i].trim();
        if !t.starts_with('#') && title_like(t) && !t.ends_with(['.', ',', ';']) {
            let mut out: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
            out[i] = format!("# {t}");
            return out.join("\n");
        }
    }
    // Case 2: first title-like heading on PAGE 1 (before the first page
    // separator) → level 1. Page scoping beats a line-count window: ONNX
    // reading order can scramble blocks, and the document title always
    // lives on the first page.
    let mut out: Option<Vec<String>> = None;
    for (i, l) in lines.iter().enumerate() {
        if l.trim() == "---" {
            break;
        }
        if !is_content(l) {
            continue;
        }
        let t = l.trim_start();
        let hashes = t.chars().take_while(|&c| c == '#').count();
        // Layout models sometimes label email/prose fragments "title" —
        // require actual title shape.
        if hashes >= 2 && title_like(t[hashes..].trim()) {
            let mut o: Vec<String> = lines.iter().map(|x| x.to_string()).collect();
            o[i] = format!("# {}", t[hashes..].trim());
            out = Some(o);
            break;
        }
    }
    if let Some(o) = out {
        return o.join("\n");
    }
    md.to_string()
}

/// Sanity gate for document-title promotion: rejects bullet/equation debris
/// ("∗ yiping.ma@… Here we focus on … o = O …") while accepting real titles.
fn title_like(t: &str) -> bool {
    if t.starts_with(['*', '•', '\u{2217}', '\u{2212}', '-']) {
        return false;
    }
    if t.contains('=') || t.contains('+') || t.contains(")(") || t.contains('@') {
        return false;
    }
    // Author lists (≥2 commas) and dates ("August 7, 2026" — bare numeric
    // tokens) are not titles.
    if t.matches(',').count() >= 2 {
        return false;
    }
    if t.split_whitespace()
        .any(|w| w.trim_end_matches(',').parse::<f64>().is_ok())
    {
        return false;
    }
    t.len() <= 120 && t.split_whitespace().count() <= 25
}

/// Text of the caption region nearest to figure rect `fig` (both in PDF
/// points): below or above within `max_gap_pts`, with some horizontal
/// overlap. Deterministic counterpart of the interleave path's caption
/// heuristic — DocLayout emits separate `figure_caption` regions.
fn nearby_caption_text(
    sorted: &[crate::rapid_layout::LayoutRegion],
    region_lines: &[Vec<Vec<usize>>],
    chars: &[SourceChar],
    fig: &Rect,
    scale: f32,
    max_gap_pts: f32,
) -> Option<String> {
    let mut best: Option<(f32, usize)> = None;
    for (j, r) in sorted.iter().enumerate() {
        if !r.label.to_lowercase().contains("caption") {
            continue;
        }
        let cr = Rect::new(
            r.x0 / scale,
            r.y0 / scale,
            (r.x1 - r.x0) / scale,
            (r.y1 - r.y0) / scale,
        );
        let vertically_overlapping = cr.y < fig.y + fig.height && fig.y < cr.y + cr.height;
        let gap = if vertically_overlapping {
            // SIDE-BY-SIDE caption (wide two-column figures sometimes
            // carry the caption beside them): no horizontal overlap is
            // expected, so require substantial vertical co-extent and
            // small horizontal separation instead — lest we steal
            // another figure's caption.
            let hgap = if cr.x >= fig.x + fig.width {
                cr.x - (fig.x + fig.width)
            } else if fig.x >= cr.x + cr.width {
                fig.x - (cr.x + cr.width)
            } else {
                0.0 // horizontally inside the figure box — caption on the image
            };
            let vov0 = fig.y.max(cr.y);
            let vov1 = (fig.y + fig.height).min(cr.y + cr.height);
            let voverlap = (vov1 - vov0).max(0.0);
            if hgap <= max_gap_pts * 2.0 && voverlap >= 0.5 * fig.height.min(cr.height) {
                hgap
            } else {
                continue;
            }
        } else {
            // Below/above: horizontal overlap required (≥ 30% of the
            // narrower box) so stacked-column text is not misread.
            let ix0 = fig.x.max(cr.x);
            let ix1 = (fig.x + fig.width).min(cr.x + cr.width);
            let min_w = fig.width.min(cr.width);
            if ix1 - ix0 < 0.3 * min_w {
                continue;
            }
            if cr.y >= fig.y + fig.height {
                cr.y - (fig.y + fig.height) // caption below figure
            } else {
                fig.y - (cr.y + cr.height) // caption above figure
            }
        };
        if gap <= max_gap_pts && best.is_none_or(|(bg, _)| gap < bg) {
            best = Some((gap, j));
        }
    }
    best.and_then(|(_, j)| {
        let t = region_lines_to_text(chars, &region_lines[j]);
        if t.trim().is_empty() { None } else { Some(t) }
    })
}

const VECTOR_CLUSTER_GAP_PTS: f32 = 12.0;
const VECTOR_MIN_EXTENT_PTS: f32 = 20.0;
const VECTOR_CROP_PAD_PTS: f32 = 4.0;
const VECTOR_CAPTION_BELOW_PTS: f32 = 65.0;
const VECTOR_CAPTION_ABOVE_PTS: f32 = 45.0;
const VECTOR_CAPTION_X_MARGIN_PTS: f32 = 120.0;
const MANY_DRAWING_PRIMITIVES: usize = 15;

#[derive(Debug, Clone)]
struct DrawingCluster {
    bbox: Rect,
    is_axis_aligned: bool,
    primitives: usize,
}

fn rect_intersection_area(a: &Rect, b: &Rect) -> f32 {
    let ix = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
    let iy = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);
    if ix <= 0.0 || iy <= 0.0 { 0.0 } else { ix * iy }
}

fn rects_union(a: &Rect, b: &Rect) -> Rect {
    let x0 = a.x.min(b.x);
    let y0 = a.y.min(b.y);
    let x1 = (a.x + a.width).max(b.x + b.width);
    let y1 = (a.y + a.height).max(b.y + b.height);
    Rect::new(x0, y0, x1 - x0, y1 - y0)
}

fn rects_within_gap(a: &Rect, b: &Rect, gap: f32) -> bool {
    !(a.x + a.width + gap < b.x
        || b.x + b.width + gap < a.x
        || a.y + a.height + gap < b.y
        || b.y + b.height + gap < a.y)
}

/// Group nearby top-down vector drawing subpaths into connected clusters.
/// Full-page background frames and zero-extent entries are excluded first.
fn cluster_drawings(
    drawings: &[SourceDrawing],
    page_w: f32,
    page_h: f32,
    gap: f32,
) -> Vec<DrawingCluster> {
    let page_area = page_w * page_h;
    let mut items: Vec<DrawingCluster> = drawings
        .iter()
        .filter_map(|d| {
            let b = flip_rect_topdown(d.bbox, page_h);
            let w = b.width.max(0.0);
            let h = b.height.max(0.0);
            if w <= 0.0 && h <= 0.0 {
                return None;
            }
            if page_area > 0.0
                && ((w >= 0.9 * page_w && h >= 0.9 * page_h) || w * h >= 0.85 * page_area)
            {
                return None;
            }
            Some(DrawingCluster {
                bbox: Rect::new(b.x, b.y, w, h),
                is_axis_aligned: d.is_axis_aligned,
                primitives: d.primitives.max(1),
            })
        })
        .collect();
    if items.is_empty() {
        return Vec::new();
    }

    items.sort_by(|a, b| {
        a.bbox
            .x
            .partial_cmp(&b.bbox.x)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let n = items.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for i in 0..n {
        let max_x = items[i].bbox.x + items[i].bbox.width + gap;
        for j in (i + 1)..n {
            if items[j].bbox.x > max_x {
                break;
            }
            if rects_within_gap(&items[i].bbox, &items[j].bbox, gap) {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }

    let mut groups: std::collections::BTreeMap<usize, DrawingCluster> =
        std::collections::BTreeMap::new();
    for (i, item) in items.into_iter().enumerate() {
        let root = find(&mut parent, i);
        groups
            .entry(root)
            .and_modify(|g| {
                g.bbox = rects_union(&g.bbox, &item.bbox);
                g.is_axis_aligned &= item.is_axis_aligned;
                g.primitives += item.primitives;
            })
            .or_insert(item);
    }
    groups.into_values().collect()
}

struct TextLineBox {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    text: String,
}

fn topdown_text_lines(pdf: &mut dyn PdfSource, index: usize, page_h: f32) -> Vec<TextLineBox> {
    let Ok(mut chars) = pdf.chars(index) else {
        return Vec::new();
    };
    if chars.is_empty() {
        return Vec::new();
    }
    if page_h > 0.0 {
        flip_chars_topdown(&mut chars, page_h);
    }
    let all: Vec<usize> = (0..chars.len()).collect();
    let mut lines: Vec<TextLineBox> = cluster_lines(&chars, &all)
        .into_iter()
        .map(|l| {
            let x0 = l
                .iter()
                .map(|&i| chars[i].bbox.x)
                .fold(f32::INFINITY, f32::min);
            let y0 = l
                .iter()
                .map(|&i| chars[i].bbox.y)
                .fold(f32::INFINITY, f32::min);
            let x1 = l
                .iter()
                .map(|&i| chars[i].bbox.x + chars[i].bbox.width)
                .fold(f32::NEG_INFINITY, f32::max);
            let y1 = l
                .iter()
                .map(|&i| chars[i].bbox.y + chars[i].bbox.height)
                .fold(f32::NEG_INFINITY, f32::max);
            TextLineBox {
                x0,
                y0,
                x1,
                y1,
                text: line_string(&chars, &l),
            }
        })
        .collect();
    lines.sort_by(|a, b| a.y0.partial_cmp(&b.y0).unwrap_or(std::cmp::Ordering::Equal));
    lines
}

/// Best matching caption line for a cluster. Returns `(line_index, score, below)`.
fn nearest_caption_for_cluster(
    cluster: &Rect,
    lines: &[TextLineBox],
    predicate: impl Fn(&str) -> bool,
) -> Option<(usize, f32, bool)> {
    let cx0 = cluster.x;
    let cx1 = cluster.x + cluster.width;
    let cy0 = cluster.y;
    let cy1 = cluster.y + cluster.height;
    let mut best: Option<(usize, f32, bool)> = None;
    for (li, line) in lines.iter().enumerate() {
        if !predicate(&line.text) {
            continue;
        }
        if line.x0 >= cx1 + VECTOR_CAPTION_X_MARGIN_PTS
            || line.x1 <= cx0 - VECTOR_CAPTION_X_MARGIN_PTS
        {
            continue;
        }
        let candidate = if line.y0 >= cy1 - 4.0 && line.y0 - cy1 <= VECTOR_CAPTION_BELOW_PTS {
            Some((li, (line.y0 - cy1).max(0.0), true))
        } else if cy0 >= line.y1 - 4.0 && cy0 - line.y1 <= VECTOR_CAPTION_ABOVE_PTS {
            // Slight bias toward captions below figures (standard convention).
            Some((li, (cy0 - line.y1).max(0.0) + 20.0, false))
        } else {
            None
        };
        if let Some(cand) = candidate
            && best.is_none_or(|b| cand.1 < b.1)
        {
            best = Some(cand);
        }
    }
    best
}

/// Detect captioned vector-drawing figures on the fast path (`Auto` mode),
/// crop them from a single page render, and return them as top-down
/// [`EmbeddedAsset`] entries ready for [`interleave_images`].
fn extract_vector_figures(
    pdf: &mut dyn PdfSource,
    index: usize,
    render: &crate::config::RenderOpts,
    work_dir: &Path,
    embedded_assets: &[EmbeddedAsset],
) -> Vec<EmbeddedAsset> {
    let Ok(media) = page_media_box(pdf, index) else {
        return Vec::new();
    };
    let (page_w, page_h) = (media[2], media[3]);
    if page_w <= 0.0 || page_h <= 0.0 {
        return Vec::new();
    }
    let lines = topdown_text_lines(pdf, index, page_h);
    if !lines
        .iter()
        .any(|l| figure_caption_alt(&l.text, 120).is_some())
    {
        return Vec::new();
    }
    let drawings = pdf.drawings(index).unwrap_or_default();
    if drawings.is_empty() {
        return Vec::new();
    }

    let clusters = cluster_drawings(&drawings, page_w, page_h, VECTOR_CLUSTER_GAP_PTS);
    let page_area = page_w * page_h;
    // Group matched clusters by caption index so multi-panel drawings sharing
    // one caption merge into a single crop.
    let mut by_caption: std::collections::BTreeMap<usize, (Rect, bool)> =
        std::collections::BTreeMap::new();
    for c in clusters {
        let area = f64::from(c.bbox.width) * f64::from(c.bbox.height);
        if c.bbox.width < VECTOR_MIN_EXTENT_PTS
            || c.bbox.height < VECTOR_MIN_EXTENT_PTS
            || area < render.min_figure_area_pts
        {
            continue;
        }
        // Skip clusters already covered by an embedded bitmap (avoid duplicate crops).
        let covered_by_bitmap = embedded_assets.iter().any(|a| {
            let Some(ab) = a.bbox_pts else { return false };
            let c_area = (c.bbox.width * c.bbox.height).max(0.0);
            c_area > 0.0 && rect_intersection_area(&c.bbox, &ab) / c_area >= 0.6
        });
        if covered_by_bitmap {
            continue;
        }
        let Some((cap_idx, fig_score, below)) =
            nearest_caption_for_cluster(&c.bbox, &lines, |t| figure_caption_alt(t, 120).is_some())
        else {
            continue;
        };
        if c.is_axis_aligned {
            let table_closer = nearest_caption_for_cluster(&c.bbox, &lines, |t| {
                table_caption_alt(t, 120).is_some()
            })
            .is_some_and(|(_, t_score, _)| t_score < fig_score);
            if table_closer {
                continue;
            }
            let bu_bbox = flip_rect_topdown(c.bbox, page_h);
            if pdf
                .tables_in_rect(index, bu_bbox)
                .is_ok_and(|ts| !ts.is_empty())
            {
                continue;
            }
        }
        by_caption
            .entry(cap_idx)
            .and_modify(|(existing, existing_below)| {
                let merged = rects_union(existing, &c.bbox);
                if merged.width * merged.height < 0.75 * page_area {
                    *existing = merged;
                    *existing_below = below;
                }
            })
            .or_insert((c.bbox, below));
    }
    if by_caption.is_empty() {
        return Vec::new();
    }

    let Ok(img) = render_page_image(pdf, index, render.render_dpi) else {
        warn!(
            "page {}: failed to render page for vector figures",
            index + 1
        );
        return Vec::new();
    };
    let mut out = Vec::new();
    for (k, (cap_idx, (raw, below))) in by_caption.into_iter().enumerate() {
        let cap = &lines[cap_idx];
        let x0 = (raw.x - VECTOR_CROP_PAD_PTS).max(0.0);
        let x1 = (raw.x + raw.width + VECTOR_CROP_PAD_PTS).min(page_w);
        let mut y0 = (raw.y - VECTOR_CROP_PAD_PTS).max(0.0);
        let mut y1 = (raw.y + raw.height + VECTOR_CROP_PAD_PTS).min(page_h);
        if below {
            y1 = y1.min((cap.y0 - 1.0).max(raw.y + 1.0));
        } else {
            y0 = y0.max((cap.y1 + 1.0).min(raw.y + raw.height - 1.0));
        }
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let bbox = Rect::new(x0, y0, x1 - x0, y1 - y0);
        let Some(crop) = crop_image(&img, bbox, render.render_dpi, 0.0) else {
            continue;
        };
        if crop.width() == 0 || crop.height() == 0 {
            continue;
        }
        let path = work_dir
            .join(&render.image_output_dir)
            .join(format!("p{index}"))
            .join(format!("fig{k}.png"));
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if crop.save(&path).is_ok() {
            let rel_path = format!("{}/p{}/fig{k}.png", render.image_output_dir, index);
            out.push(EmbeddedAsset {
                rel_path,
                bbox_pts: Some(bbox),
            });
        }
    }
    out.sort_by(|a, b| {
        let ay = a.bbox_pts.map_or(0.0, |r| r.y);
        let by = b.bbox_pts.map_or(0.0, |r| r.y);
        ay.partial_cmp(&by).unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// Explain why a page with no emitted picture likely lost a figure, or `None`
/// when neither figure captions nor substantial vector drawings are present.
fn missing_figure_reason(
    pdf: &mut dyn PdfSource,
    index: usize,
    render: &crate::config::RenderOpts,
) -> Option<String> {
    let (page_w, page_h) = page_media_box(pdf, index)
        .ok()
        .map(|m| (m[2], m[3]))
        .unwrap_or((0.0, 0.0));
    let lines = topdown_text_lines(pdf, index, page_h);
    let fig_captions = lines
        .iter()
        .filter(|l| figure_caption_alt(&l.text, 120).is_some())
        .count();
    let drawings = pdf.drawings(index).unwrap_or_default();
    let clusters = if page_w > 0.0 && page_h > 0.0 {
        cluster_drawings(&drawings, page_w, page_h, VECTOR_CLUSTER_GAP_PTS)
    } else {
        Vec::new()
    };
    let drawing_primitives: usize = clusters
        .iter()
        .filter(|c| {
            let area = f64::from(c.bbox.width) * f64::from(c.bbox.height);
            if c.bbox.width < VECTOR_MIN_EXTENT_PTS
                || c.bbox.height < VECTOR_MIN_EXTENT_PTS
                || area < render.min_figure_area_pts
            {
                return false;
            }
            if c.is_axis_aligned {
                let bu_bbox = flip_rect_topdown(c.bbox, page_h);
                if pdf
                    .tables_in_rect(index, bu_bbox)
                    .is_ok_and(|ts| !ts.is_empty())
                {
                    return false;
                }
            }
            true
        })
        .map(|c| c.primitives)
        .sum();
    if fig_captions > 0 && drawing_primitives > 0 {
        Some(format!(
            "page has {fig_captions} figure caption(s) and {drawing_primitives} drawing primitive(s), but no picture was emitted"
        ))
    } else if fig_captions > 0 {
        Some(format!(
            "page has {fig_captions} figure caption(s), but no picture was emitted"
        ))
    } else if drawing_primitives >= MANY_DRAWING_PRIMITIVES {
        Some(format!(
            "page has {drawing_primitives} vector drawing primitive(s), but no picture was emitted"
        ))
    } else {
        None
    }
}

fn interleave_images(
    pdf: &mut dyn PdfSource,
    index: usize,
    render: &crate::config::RenderOpts,
    md: &str,
    work_dir: &Path,
    assets: &[EmbeddedAsset],
) -> String {
    // Candidates: placed, content-sized, not already referenced.
    let min_area_pts = render.min_figure_area_pts;
    let mut candidates: Vec<&EmbeddedAsset> = assets
        .iter()
        .filter(|a| {
            a.bbox_pts.is_some()
                && a.area_pts() >= min_area_pts
                && !md.contains(&format!("({})", a.rel_path))
        })
        .collect();
    if candidates.is_empty() {
        return md.to_string();
    }
    candidates.sort_by(|a, b| {
        let ay = a.bbox_pts.map_or(0.0, |b2| b2.y);
        let by = b.bbox_pts.map_or(0.0, |b2| b2.y);
        ay.partial_cmp(&by).unwrap_or(std::cmp::Ordering::Equal)
    });

    // Text-layer lines in reading order (y ascending, top-down).
    let Ok(mut chars) = pdf.chars(index) else {
        return md.to_string();
    };
    if chars.is_empty() {
        return md.to_string();
    }
    if let Ok(media) = page_media_box(pdf, index)
        && media[3] > 0.0
    {
        flip_chars_topdown(&mut chars, media[3]);
    }
    let all: Vec<usize> = (0..chars.len()).collect();
    let mut lines: Vec<(f32, f32, String)> = cluster_lines(&chars, &all)
        .into_iter()
        .map(|l| {
            let y0 = l
                .iter()
                .map(|&i| chars[i].bbox.y)
                .fold(f32::INFINITY, f32::min);
            let y1 = l
                .iter()
                .map(|&i| chars[i].bbox.y + chars[i].bbox.height)
                .fold(f32::NEG_INFINITY, f32::max);
            (y0, y1, line_string(&chars, &l))
        })
        .collect();
    lines.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let (norm, offsets) = normalize_with_offsets(md);
    let mut insertions: Vec<(usize, String)> = Vec::new(); // (orig byte pos, link)
    let mut cursor = 0usize; // index into `norm`
    let mut line_i = 0usize;

    for asset in &candidates {
        // Candidates are pre-filtered by `bbox_pts.is_some()`, but re-assert
        // rather than unwrap: a future filter change must not panic on
        // unplaced assets (gallery picks them up instead).
        let Some(b) = asset.bbox_pts else { continue };
        let bottom = b.y + b.height;
        // Index of the first line starting below the asset's bottom edge.
        let anchor = (line_i..lines.len()).find(|&li| lines[li].0 >= bottom - 0.5);
        let Some(li) = anchor else {
            continue; // below all text lines — gallery will pick it up
        };
        line_i = li + 1;
        // Captions sit under (sometimes over) the figure, and rasters often
        // include whitespace padding, so scan a small window of lines that
        // STRADDLES the bbox bottom and take the caption-pattern line whose
        // edge is closest to it.
        let lo = li.saturating_sub(4);
        let hi = (li + 2).min(lines.len());
        let mut alt: Option<String> = None;
        let mut best_dist = f32::INFINITY;
        for line in &lines[lo..hi] {
            let Some(c) = caption_alt(&line.2, 120) else {
                continue;
            };
            let dist = if line.0 >= bottom {
                line.0 - bottom
            } else {
                bottom - line.1
            };
            if dist < best_dist {
                best_dist = dist;
                alt = Some(c);
            }
        }
        let src = figure_src(work_dir, &asset.rel_path, render);
        let link = match alt {
            Some(a) => format!("\n\n![{}]({})\n\n", a, src),
            None => format!("\n\n![]({})\n\n", src),
        };
        // Locate that line's text in the markdown after the previous anchor.
        let needle_full = normalize_with_offsets(&lines[li].2).0;
        let words: Vec<&str> = needle_full.split(' ').collect();
        let try8 = words
            .iter()
            .take(8)
            .copied()
            .collect::<Vec<&str>>()
            .join(" ");
        let try4 = words
            .iter()
            .take(4)
            .copied()
            .collect::<Vec<&str>>()
            .join(" ");
        let tries = [needle_full.as_str(), try8.as_str(), try4.as_str()];
        let mut hit: Option<(usize, usize)> = None; // (norm pos, matched len)
        for needle in tries.iter() {
            if needle.is_empty() {
                continue;
            }
            if let Some(pos) = norm[cursor..].find(needle) {
                hit = Some((cursor + pos, needle.len()));
                break;
            }
        }
        if let Some((pos, matched_len)) = hit {
            // Original byte offset of the match start, snapped to the
            // beginning of its markdown line.
            let orig = offsets.get(pos).copied().unwrap_or(0);
            let line_start = md[..orig].rfind('\n').map_or(0, |p| p + 1);
            insertions.push((line_start, link));
            cursor = pos + matched_len;
        }
    }

    if insertions.is_empty() {
        return md.to_string();
    }
    let mut out = String::with_capacity(md.len() + 128 * insertions.len());
    let mut last = 0usize;
    for (pos, link) in insertions {
        out.push_str(&md[last..pos]);
        out.push_str(&link);
        last = pos;
    }
    out.push_str(&md[last..]);
    out
}

fn fast_page_markdown(pdf: &mut dyn PdfSource, index: usize) -> Result<String> {
    match pdf.page_markdown(index) {
        Ok(md) => Ok(md),
        Err(_) => {
            let r = Rect::new(0.0, 0.0, f32::MAX, f32::MAX);
            Ok(pdf.text_in_rect(index, r).unwrap_or_default())
        }
    }
}

/// Strict visual-order text for `preserve_layout`: y-banded char lines
/// (gutter splits kept — columns stay intact, never interleaved),
/// space-joined in line, top-to-bottom across lines. No heading
/// promotion, no table detection, no reflow of any kind.
fn visual_order_page_markdown(pdf: &mut dyn PdfSource, index: usize) -> Result<String> {
    let chars = pdf.chars(index).unwrap_or_default();
    let ids: Vec<usize> = (0..chars.len()).collect();
    Ok(region_lines_to_text(&chars, &cluster_lines(&chars, &ids)))
}

fn render_page_image(pdf: &mut dyn PdfSource, index: usize, dpi: u32) -> Result<DynamicImage> {
    let png = pdf.render_png(index, dpi)?;
    image::load_from_memory(&png).map_err(|e| BobineError::Ort(format!("decode render: {e}")))
}

fn page_media_box(pdf: &mut dyn PdfSource, index: usize) -> Result<[f32; 4]> {
    pdf.media_box(index)
}

fn estimate_line_height(pdf: &mut dyn PdfSource, index: usize, page_h: f32) -> f32 {
    if let Ok(chars) = pdf.chars(index) {
        let mut heights: Vec<f32> = chars
            .iter()
            .map(|c| c.bbox.height)
            .filter(|&h| h > 0.0)
            .collect();
        heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if !heights.is_empty() {
            return heights[heights.len() / 2];
        }
    }
    page_h / 50.0
}

// ======================================================================
// Math / scan detection
// ======================================================================

fn is_math_unicode(ch: char) -> bool {
    let cp = ch as u32;
    MATH_UNICODE_RANGES
        .iter()
        .any(|&(lo, hi)| cp >= lo && cp <= hi)
}

/// Heuristic quality gate for TexTeller output on hybrid-refined crops.
/// Fragment/prose crops produce recognizable garbage: English words,
/// mbox/text wrappers, or single symbol-free tokens. Real display
/// equations carry structure (operators, sub/superscripts, fractions).
fn plausible_display_latex(latex: &str) -> bool {
    let l = latex.to_lowercase();
    if l.contains("\\mbox{") || l.contains("\\text{") {
        return false;
    }
    if l.contains(" the ") || l.contains(" with ") || l.contains(" and ") {
        return false;
    }
    // Degenerate repetition (e.g. \mathscr{M} repeated 13x) is a classic
    // autoregressive hallucination on garbage crops.
    let words: std::collections::HashMap<&str, usize> =
        l.split_whitespace().fold(Default::default(), |mut m, w| {
            *m.entry(w).or_default() += 1;
            m
        });
    if words.values().any(|&c| c > 4) {
        return false;
    }
    ["=", "+", "^", "_", "\\frac", "\\sum", "\\int", "\\sqrt"]
        .iter()
        .any(|m| l.contains(m))
}

fn is_math_font(font_name: &str) -> bool {
    let lower = font_name.to_lowercase();
    MATH_FONT_KEYWORDS.iter().any(|k| lower.contains(k))
}

fn page_math_signal(pdf: &mut dyn PdfSource, index: usize) -> (usize, usize) {
    let chars = match pdf.chars(index) {
        Ok(c) => c,
        Err(_) => return (0, 0),
    };
    let total = chars.len();
    let math = chars
        .iter()
        .filter(|c| is_math_font(&c.font_name) || is_math_unicode(c.char))
        .count();
    (math, total)
}

fn is_scanned(pdf: &mut dyn PdfSource, index: usize, threshold: usize) -> bool {
    let chars = match pdf.chars(index) {
        Ok(c) => c,
        Err(_) => return false,
    };
    let has_images = pdf.image_count(index).unwrap_or(0) > 0;
    chars.len() < threshold && has_images
}

fn needs_onnx(pdf: &mut dyn PdfSource, index: usize, config: &ConverterConfig) -> bool {
    if !config.routing.use_onnx || config.routing.routing_mode == RoutingMode::Never {
        return false;
    }
    if config.routing.routing_mode == RoutingMode::Always {
        return true;
    }
    let (math, total) = page_math_signal(pdf, index);
    if math > config.text.math_char_threshold && (total == 0 || math as f64 / total as f64 > 0.02) {
        return true;
    }
    is_scanned(pdf, index, config.text.scanned_text_threshold)
}

// ======================================================================
// Formula box detection
// ======================================================================

#[allow(clippy::too_many_arguments)]
fn math_boxes_from_chars(
    pdf: &mut dyn PdfSource,
    index: usize,
    min_chars: usize,
    hgap_mult: f32,
    vgap_mult: f32,
) -> Vec<Rect> {
    let chars = match pdf.chars(index) {
        Ok(c) => c,
        Err(_) => return vec![],
    };

    let items: Vec<&SourceChar> = chars
        .iter()
        .filter(|c| is_math_font(&c.font_name) || is_math_unicode(c.char))
        .collect();

    if items.is_empty() {
        return vec![];
    }

    let mut heights: Vec<f32> = items.iter().map(|c| c.bbox.height).collect();
    heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_h = heights[heights.len() / 2].max(10.0);
    let line_tol = 0.8 * med_h;
    let hgap = hgap_mult * med_h;
    let vgap_max = vgap_mult * med_h;

    // Group by baseline
    let mut sorted: Vec<&&SourceChar> = items.iter().collect();
    sorted.sort_by(|a, b| {
        (a.bbox.y + a.bbox.height / 2.0)
            .partial_cmp(&(b.bbox.y + b.bbox.height / 2.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut lines: Vec<Vec<Rect>> = vec![];
    for c in sorted {
        let r = c.bbox;
        let cy = r.y + r.height / 2.0;
        if let Some(last) = lines.last() {
            let last_cy = last[0].y + last[0].height / 2.0;
            if (cy - last_cy).abs() <= line_tol {
                lines.last_mut().unwrap().push(r);
                continue;
            }
        }
        lines.push(vec![r]);
    }

    // Horizontal merge per line
    let mut boxes: Vec<(Rect, usize)> = vec![];
    for ln in &lines {
        let mut sorted_ln = ln.clone();
        sorted_ln.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal));
        let mut runs: Vec<(Rect, usize)> = vec![];
        for r in &sorted_ln {
            let mut merged = false;
            for (run_r, count) in &mut runs {
                if r.x <= run_r.x + run_r.width + hgap && r.x + r.width >= run_r.x - hgap {
                    let new_x = run_r.x.min(r.x);
                    let new_y = run_r.y.min(r.y);
                    let new_x1 = (run_r.x + run_r.width).max(r.x + r.width);
                    let new_y1 = (run_r.y + run_r.height).max(r.y + r.height);
                    *run_r = Rect::new(new_x, new_y, new_x1 - new_x, new_y1 - new_y);
                    *count += 1;
                    merged = true;
                    break;
                }
            }
            if !merged {
                runs.push((*r, 1));
            }
        }
        boxes.extend(runs);
    }

    // Vertical merge
    boxes.sort_by(|(a, _), (b, _)| {
        a.y.partial_cmp(&b.y)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut changed = true;
    while changed {
        changed = false;
        let mut out: Vec<(Rect, usize)> = vec![];
        for (b, n) in &boxes {
            let mut merged = false;
            for (u, count) in &mut out {
                let hx = !(b.x > u.x + u.width + hgap || b.x + b.width < u.x - hgap);
                if !hx {
                    continue;
                }
                let gap = (b.y - (u.y + u.height))
                    .max(u.y - (b.y + b.height))
                    .max(0.0);
                if gap > vgap_max {
                    continue;
                }
                let new_x = u.x.min(b.x);
                let new_y = u.y.min(b.y);
                let new_x1 = (u.x + u.width).max(b.x + b.width);
                let new_y1 = (u.y + u.height).max(b.y + b.height);
                *u = Rect::new(new_x, new_y, new_x1 - new_x, new_y1 - new_y);
                *count += n;
                merged = true;
                changed = true;
                break;
            }
            if !merged {
                out.push((*b, *n));
            }
        }
        boxes = out;
    }

    boxes
        .into_iter()
        .filter(|(_, n)| *n >= min_chars)
        .map(|(r, _)| r)
        .collect()
}

// ======================================================================
// Image cropping
// ======================================================================

/// An embedded raster asset extracted for a page, with its placement.
#[derive(Debug, Clone)]
pub(crate) struct EmbeddedAsset {
    /// Work-dir-relative link target with forward slashes
    /// (`assets/p{n}/img{k}.{ext}`) — safe to embed in markdown on any OS.
    pub rel_path: String,
    /// Placement bbox in top-down PDF points (None when not localizable).
    pub bbox_pts: Option<Rect>,
}

impl EmbeddedAsset {
    fn area_pts(&self) -> f64 {
        self.bbox_pts
            .map_or(0.0, |b| f64::from(b.width) * f64::from(b.height))
    }
}

fn rect_iou(a: &Rect, b: &Rect) -> f32 {
    let ix0 = a.x.max(b.x);
    let iy0 = a.y.max(b.y);
    let ix1 = (a.x + a.width).min(b.x + b.width);
    let iy1 = (a.y + a.height).min(b.y + b.height);
    let iw = (ix1 - ix0).max(0.0);
    let ih = (iy1 - iy0).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let union = a.width * a.height + b.width * b.height - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn overlap_of_smaller_rect(a: &Rect, b: &Rect) -> f32 {
    let ix = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
    let iy = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);
    if ix <= 0.0 || iy <= 0.0 {
        return 0.0;
    }
    let intersection = ix * iy;
    let area = (a.width * a.height).min(b.width * b.height);
    if area <= 0.0 {
        0.0
    } else {
        intersection / area
    }
}

/// The embedded raster best covered by `region`, if any.
///
/// Uses COVERAGE (intersection / raster area) rather than symmetric IoU:
/// DocLayout figure boxes are routinely coarser or offset from the true
/// bitmap placement, so we only ask "does the figure region subsume this
/// raster?" before preferring its original bytes over a render crop.
/// Decoration-sized assets are filtered by the caller via area thresholds.
fn best_embedded_match(
    region: &Rect,
    assets: &[EmbeddedAsset],
    min_coverage: f32,
) -> Option<usize> {
    let mut best: Option<(f32, usize)> = None;
    for (i, a) in assets.iter().enumerate() {
        let Some(b) = a.bbox_pts else { continue };
        let ix0 = region.x.max(b.x);
        let iy0 = region.y.max(b.y);
        let ix1 = (region.x + region.width).min(b.x + b.width);
        let iy1 = (region.y + region.height).min(b.y + b.height);
        let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
        let area = b.width * b.height;
        if area <= 0.0 {
            continue;
        }
        let cov = inter / area;
        if cov >= min_coverage && best.is_none_or(|(bv, _)| cov > bv) {
            best = Some((cov, i));
        }
    }
    best.map(|(_, i)| i)
}

fn is_figure_label(label: &str) -> bool {
    let l = label.to_lowercase();
    l.contains("figure") || l.contains("image")
}

/// Drop figure regions that heavily overlap an earlier figure region — the
/// layout model sometimes draws two boxes over one figure, and each box
/// would emit a near-identical render crop. Text/table/caption regions are
/// never dropped here: their duplication is handled by glyph ownership.
fn dedup_figure_regions(
    regions: Vec<crate::rapid_layout::LayoutRegion>,
) -> Vec<crate::rapid_layout::LayoutRegion> {
    let mut kept: Vec<crate::rapid_layout::LayoutRegion> = Vec::with_capacity(regions.len());
    for r in regions {
        let dup = is_figure_label(&r.label)
            && kept.iter().any(|k| {
                is_figure_label(&k.label)
                    && rect_iou(
                        &Rect::new(k.x0, k.y0, k.x1 - k.x0, k.y1 - k.y0),
                        &Rect::new(r.x0, r.y0, r.x1 - r.x0, r.y1 - r.y0),
                    ) >= 0.5
            });
        if !dup {
            kept.push(r);
        }
    }
    kept
}

fn crop_bounds_px(bbox: Rect, dpi: u32, pad_pts: f64) -> Option<(u32, u32, u32, u32)> {
    let s = dpi as f32 / 72.0;
    let pad = pad_pts as f32;
    let left = ((bbox.x - pad) * s).max(0.0) as u32;
    let right = ((bbox.x + bbox.width + pad) * s) as u32;
    let top = ((bbox.y - pad) * s).max(0.0) as u32;
    let bottom = ((bbox.y + bbox.height + pad) * s) as u32;
    (right > left && bottom > top).then_some((left, top, right, bottom))
}

fn crop_image(img: &DynamicImage, bbox: Rect, dpi: u32, pad_pts: f64) -> Option<DynamicImage> {
    let (left, top, right, bottom) = crop_bounds_px(bbox, dpi, pad_pts)?;
    Some(img.crop_imm(left, top, right - left, bottom - top))
}

/// Like [`crop_image`], plus the crop's origin in page pixels (for translating
/// page-level OCR coordinates into the crop's coordinate space).
fn crop_image_with_origin(
    img: &DynamicImage,
    bbox: Rect,
    dpi: u32,
    pad_pts: f64,
) -> Option<(DynamicImage, f32, f32)> {
    let (left, top, right, bottom) = crop_bounds_px(bbox, dpi, pad_pts)?;
    Some((
        img.crop_imm(left, top, right - left, bottom - top),
        left as f32,
        top as f32,
    ))
}

// ======================================================================
// Region text
// ======================================================================

fn region_text(pdf: &mut dyn PdfSource, index: usize, bbox: Rect) -> String {
    pdf.text_in_rect(index, bbox).unwrap_or_default()
}

/// Assemble text from a region's OWNED glyphs (indices into `chars`).
///
/// Glyph ownership is resolved once per page (see the dedup block in
/// `full_structure_page_markdown`): each character belongs to exactly one
/// region, so lines can be emitted whole without any duplicate or shredded
/// fragments — which per-piece `text_in_rect` extraction could not
/// guarantee (pdf_oxide filters at *span* granularity under `Intersects`,
/// so words straddling a boundary were emitted by both sides).
fn line_string(chars: &[SourceChar], idxs: &[usize]) -> String {
    let mut idxs = idxs.to_vec();
    idxs.sort_by(|&a, &b| {
        chars[a]
            .bbox
            .x
            .partial_cmp(&chars[b].bbox.x)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut text = String::new();
    let mut prev_end = f32::NAN;
    for &i in &idxs {
        let g = &chars[i].bbox;
        // Insert a space when the gap between glyphs is wide relative to the
        // glyph's own advance (~0.25x) — cheap word segmentation without a
        // full layout pass.
        if !prev_end.is_nan() && g.x - prev_end > g.width * 0.25 {
            text.push(' ');
        }
        text.push(chars[i].char);
        prev_end = g.x + g.width;
    }
    text.trim().to_string()
}

/// Cluster glyphs into visual lines by centre-y. Tolerance is the median
/// advance (heights are noisy due to ascenders/descenders).
fn cluster_lines(chars: &[SourceChar], glyph_ids: &[usize]) -> Vec<Vec<usize>> {
    if glyph_ids.is_empty() {
        return vec![];
    }
    let gyc = |i: usize| chars[i].bbox.y + chars[i].bbox.height / 2.0;
    let mut ws: Vec<f32> = glyph_ids.iter().map(|&i| chars[i].bbox.width).collect();
    ws.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let tol = ws[ws.len() / 2].max(0.5);

    let mut order = glyph_ids.to_vec();
    order.sort_by(|&a, &b| {
        gyc(a)
            .partial_cmp(&gyc(b))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                chars[a]
                    .bbox
                    .x
                    .partial_cmp(&chars[b].bbox.x)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    let mut lines: Vec<Vec<usize>> = vec![vec![]];
    let mut line_y = gyc(order[0]);
    for &i in &order {
        if (gyc(i) - line_y).abs() > tol {
            lines.push(vec![]);
            line_y = gyc(i);
        }
        // Split at wide horizontal gaps (column gutters): same-y glyphs from
        // adjacent text columns must not join one line, or the assembler
        // would interleave the columns.
        if let Some(&last) = lines.last().unwrap().last() {
            let gap = chars[i].bbox.x - (chars[last].bbox.x + chars[last].bbox.width);
            if gap > (chars[i].bbox.width * 2.0).max(12.0) {
                lines.push(vec![]);
            }
        }
        lines.last_mut().unwrap().push(i);
    }
    lines
}

/// Assemble text from a region's OWNED lines (each pre-clustered, glyph
/// indices into `chars`). Lines are emitted top-to-bottom.
///
/// Ownership is resolved once per page at LINE granularity (see the dedup
/// block in `full_structure_page_markdown`): each visual line belongs to
/// exactly one region, so lines are emitted whole — never duplicated and
/// never shredded mid-word, which per-piece `text_in_rect` extraction could
/// not guarantee (pdf_oxide filters at *span* granularity under
/// `Intersects`, so words straddling a strip boundary were emitted by both
/// sides).
fn region_lines_to_text(chars: &[SourceChar], lines: &[Vec<usize>]) -> String {
    let mut out = String::new();
    for line in lines {
        let t = line_string(chars, line);
        if !t.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&t);
        }
    }
    out
}
/// `base` minus the union of `subs`, as a set of disjoint rectangles
/// (standard strip decomposition). Degenerate pieces are dropped; if the
/// piece count runs away (pathological overlap) the whole base is kept.
///
/// No longer used by the region-dedup path (glyph ownership replaced rect
/// subtraction — see `full_structure_page_markdown`); kept for the geometry
/// unit tests and any future per-rectangle work.
#[cfg(test)]
fn rect_subtract(base: Rect, subs: &[Rect]) -> Vec<Rect> {
    const EPS: f32 = 1e-3;
    let mut pieces: Vec<Rect> = vec![base];
    for s in subs {
        if s.width <= 0.0 || s.height <= 0.0 {
            continue;
        }
        let mut next: Vec<Rect> = Vec::with_capacity(pieces.len() + 4);
        for p in pieces.drain(..) {
            if s.x >= p.x + p.width - EPS
                || s.x + s.width <= p.x + EPS
                || s.y >= p.y + p.height - EPS
                || s.y + s.height <= p.y + EPS
            {
                next.push(p);
                continue;
            }
            // Top strip: full width above `s`
            if s.y > p.y + EPS {
                next.push(Rect::new(p.x, p.y, p.width, s.y - p.y));
            }
            // Bottom strip: full width below `s`
            if s.y + s.height < p.y + p.height - EPS {
                next.push(Rect::new(
                    p.x,
                    s.y + s.height,
                    p.width,
                    p.y + p.height - s.y - s.height,
                ));
            }
            // Left/right strips only within `s`'s y-span (no corner overlap)
            let sy0 = s.y.max(p.y);
            let sy1 = (s.y + s.height).min(p.y + p.height);
            if s.x > p.x + EPS {
                next.push(Rect::new(p.x, sy0, s.x - p.x, sy1 - sy0));
            }
            if s.x + s.width < p.x + p.width - EPS {
                let x0 = (s.x + s.width).max(p.x);
                next.push(Rect::new(x0, sy0, p.x + p.width - x0, sy1 - sy0));
            }
        }
        pieces = next
            .into_iter()
            .filter(|r| r.width > 0.5 && r.height > 0.5)
            .collect();
        if pieces.len() > 64 {
            return vec![base];
        }
    }
    pieces
}

// ======================================================================
// Text splicing
// ======================================================================

fn ws_replace(md: &str, needle: &str, block: &str) -> Option<String> {
    let tokens: Vec<&str> = needle
        .split_whitespace()
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() {
        return None;
    }
    let escaped: Vec<String> = tokens.iter().map(|t| regex::escape(t)).collect();
    let pattern = escaped.join(r"\s+");
    let re = regex::Regex::new(&pattern).ok()?;
    re.find(md).map(|m| {
        let mut s = String::with_capacity(md.len());
        s.push_str(&md[..m.start()]);
        s.push_str(block);
        s.push_str(&md[m.end()..]);
        s
    })
}

pub(crate) fn splice(md: &str, replacements: &[(String, String)]) -> String {
    let mut result = md.to_string();
    let mut leftovers: Vec<&str> = vec![];
    for (needle, block) in replacements {
        let needle = needle.trim();
        if !needle.is_empty() && result.contains(needle) {
            result = result.replacen(needle, block, 1);
            continue;
        }
        if !needle.is_empty()
            && let Some(new) = ws_replace(&result, needle, block)
        {
            result = new;
            continue;
        }
        leftovers.push(block);
    }
    if !leftovers.is_empty() {
        result.push_str("\n\n");
        result.push_str(&leftovers.join("\n\n"));
    }
    result
}

/// Apply structured-math replacements and append unplaced fallback blocks.
fn apply_structured_math(
    markdown: String,
    replacements: &[(String, String)],
    unplaced: &[String],
) -> String {
    let mut merged = splice(&markdown, replacements);
    if !unplaced.is_empty() {
        if !merged.trim().is_empty() {
            merged.push_str("\n\n");
        }
        merged.push_str(&unplaced.join("\n\n"));
    }
    merged
}

fn math_origin_name(origin: MathOrigin) -> &'static str {
    match origin {
        MathOrigin::TaggedMathMl => "tagged_math_ml",
        MathOrigin::AssociatedFile => "associated_file",
        MathOrigin::EmbeddedSource => "embedded_source",
        MathOrigin::OcrTexTeller => "ocr_texteller",
        MathOrigin::TextLayer => "text_layer",
        MathOrigin::AltDescription => "alt_description",
    }
}

fn format_math_block(
    latex: &str,
    display: bool,
    emit_provenance_comment: bool,
    origin: MathOrigin,
) -> String {
    let math = if display {
        format!("$$\n{latex}\n$$")
    } else {
        format!("${latex}$")
    };
    if emit_provenance_comment {
        format!(
            "<!-- bobine math source: {} -->\n{math}",
            math_origin_name(origin)
        )
    } else {
        math
    }
}

// ======================================================================
// Full ONNX structure page (AUTO / ALWAYS modes)
// ======================================================================

impl HybridConverter {
    /// Render-health gate probe (Option C). Returns `Fire` when the page
    /// has a substantial text layer whose OCR↔layer word-Jaccard falls
    /// below threshold — the render is corrupt (upstream #3098) and the
    /// ONNX output must be discarded for this page.
    ///
    /// Fail-open everywhere except the fire itself: gate disabled, version
    /// out of scope, thin/scanned layer, OCR failure, or empty token sets
    /// all pass through to the normal path. Only loud on fire.
    #[allow(clippy::too_many_arguments)]
    fn render_gate_check(
        &mut self,
        pdf: &mut dyn PdfSource,
        index: usize,
        page_chars: &[SourceChar],
        img: &DynamicImage,
        math_boxes: &[Rect],
        line_height: f32,
    ) -> Result<GateAction> {
        if !self.config.health.render_gate_enabled || !version_in_scope() {
            return Ok(GateAction::Pass);
        }
        let layer_text: String = page_chars.iter().map(|c| c.char).collect();
        let layer_count = layer_text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .count();
        if layer_count < self.config.health.render_gate_min_layer_words {
            return Ok(GateAction::Pass);
        }
        self.gate_stats.pages_checked += 1;
        let ocr_text = match self.engine.ocr_lines(img) {
            Ok(lines) => lines
                .into_iter()
                .map(|l| l.text)
                .collect::<Vec<_>>()
                .join(" "),
            Err(e) => {
                warn!(
                    "page {}: render-health gate skipped (page OCR failed: {})",
                    index + 1,
                    e
                );
                return Ok(GateAction::Pass);
            }
        };
        let j = word_jaccard(&gate_tokens(&layer_text), &gate_tokens(&ocr_text));
        if !render_gate_decision(
            layer_count,
            j,
            self.config.health.render_gate_min_layer_words,
            self.config.health.render_gate_min_jaccard,
        ) {
            return Ok(GateAction::Pass);
        }
        // FIRE: corrupt render. Discard ONNX output for the page; the
        // caller falls back to the fast path (or appends salvage below).
        self.gate_stats.pages_fired += 1;
        warn!(
            "page {}: render-health gate FIRED (pdf_oxide < {}): layer_words={} ocr_words={} jaccard={:.3} < {:.3} — discarding ONNX output, fast-path fallback",
            index + 1,
            crate::render_gate::RENDER_GATE_CUTOFF,
            layer_count,
            ocr_text
                .split(|c: char| !c.is_alphanumeric())
                .filter(|t| !t.is_empty())
                .count(),
            j.unwrap_or(-1.0),
            self.config.health.render_gate_min_jaccard,
        );
        if !self.config.health.render_gate_salvage_inline_math {
            self.gate_stats.math_spans_suppressed += math_boxes.len() as u64;
            return Ok(GateAction::Fire {
                salvaged: Vec::new(),
            });
        }
        // Opt-in salvage: inline-only boxes from the text layer as `$…$`.
        // Best-effort — corrupt layers salvage garbage, hence off default.
        let mut salvaged = Vec::new();
        for b in math_boxes {
            let inline = b.height <= 1.6 * line_height
                && b.width <= self.config.text.formula_inline_max_width_pts as f32;
            if !inline {
                continue;
            }
            let t = region_text(pdf, index, *b);
            if !t.trim().is_empty() {
                salvaged.push(format!("${}$", t.trim()));
            }
        }
        self.gate_stats.math_spans_salvaged += salvaged.len() as u64;
        Ok(GateAction::Fire { salvaged })
    }

    /// Full-structure page: layout + OCR + per-region rendering.
    ///
    /// A sequence of stages (0.11.0), each measured into
    /// [`ConversionReport::stage_timings`]: [`Stage::Prepare`],
    /// [`Stage::StructuredMath`], [`Stage::Gate`], [`Stage::Layout`],
    /// [`Stage::TablePrepass`], [`Stage::RegionDispatch`], and
    /// [`Stage::Assemble`]. Page state travels in a [`PageWork`]; every early
    /// exit (`Ok(None)`, gate fire, fast-path fallback) stays where it was
    /// before the split, so the Markdown is unchanged.
    fn full_structure_page_markdown(
        &mut self,
        pdf: &mut dyn PdfSource,
        index: usize,
        work_dir: &Path,
        assets: &[EmbeddedAsset],
        structured: &[MathSpan],
        hooks: &ProgressHooks<'_>,
    ) -> Result<Option<FullStructurePage>> {
        let Some(mut page) = self.timed(Stage::Prepare, |s| s.fs_prepare(&mut *pdf, index))? else {
            return Ok(None);
        };
        self.timed(Stage::StructuredMath, |s| {
            s.fs_structured_math(&mut *pdf, index, structured, &mut page)
        })?;
        match self.timed(Stage::Gate, |s| {
            s.fs_gate(&mut *pdf, index, work_dir, assets, &mut page)
        })? {
            PageGate::Pass => {}
            PageGate::Done(out) => return Ok(out),
        }
        if !self.timed(Stage::Layout, |s| s.fs_layout(hooks, &mut page))? {
            return Ok(None);
        }
        self.timed(Stage::TablePrepass, |s| s.fs_table_prepass(&mut page));
        self.timed(Stage::RegionDispatch, |s| {
            s.fs_region_dispatch(&mut *pdf, work_dir, assets, &mut page)
        })?;
        self.timed(Stage::Assemble, |s| s.fs_assemble(&mut page))
    }

    /// Run one page stage and fold its wall-clock seconds into the run report.
    ///
    /// The clock covers the stage call itself, errors included: a stage that
    /// opened a session and then failed did run, and the next page measures
    /// again. Negligible against the ONNX work it wraps.
    fn timed<T>(&mut self, stage: Stage, run: impl FnOnce(&mut Self) -> T) -> T {
        let started = std::time::Instant::now();
        let out = run(self);
        self.last_report
            .record_stage(stage, started.elapsed().as_secs_f64());
        out
    }

    /// [`Stage::Prepare`]: render the page image, then read its media box.
    ///
    /// `Ok(None)` is the page's "no render, no page" exit.
    fn fs_prepare(&mut self, pdf: &mut dyn PdfSource, index: usize) -> Result<Option<PageWork>> {
        let dpi = self.config.render.render_dpi;
        let img = match render_page_image(pdf, index, dpi) {
            Ok(i) => i,
            Err(_) => return Ok(None),
        };
        let media = page_media_box(pdf, index)?;
        Ok(Some(PageWork {
            page_index: index,
            dpi,
            scale: dpi as f32 / 72.0,
            page_h: media[3],
            img,
            line_height: 0.0,
            page_chars: Vec::new(),
            page_math_boxes: Vec::new(),
            sorted: Vec::new(),
            region_lines: Vec::new(),
            glyph_owner: Vec::new(),
            potatr: PotatrPrepass::default(),
            median_char_h: 0.0,
            blocks: Vec::new(),
            pending_nodes: Vec::new(),
            ocr: PageOcr::default(),
            dbg_blocks: false,
        }))
    }

    /// [`Stage::StructuredMath`]: structured/tagged math for the page.
    ///
    /// Text-layer math boxes (hybrid formula refinement). On born-digital
    /// pages these localize display equations far more precisely than the
    /// layout model, whose formula head only draws paragraph-sized blobs on
    /// dense math pages. Boxes are consumed by the first region that contains
    /// them so overlapping regions cannot emit duplicates.
    /// hgap 2.5: TeX `\quad` spacing inside display equations fragments runs
    /// at 1.5; vgap 0.9: never merge math from adjacent text lines.
    ///
    /// Boxes the tagged math already covers are dropped here (see
    /// [`Self::suppress_structured_ocr_boxes`]).
    fn fs_structured_math(
        &mut self,
        pdf: &mut dyn PdfSource,
        index: usize,
        structured: &[MathSpan],
        page: &mut PageWork,
    ) -> Result<()> {
        page.page_math_boxes = math_boxes_from_chars(
            pdf,
            index,
            self.config.text.min_formula_math_chars,
            2.5,
            0.9,
        );
        self.suppress_structured_ocr_boxes(&mut page.page_math_boxes, structured);
        Ok(())
    }

    /// [`Stage::Gate`]: the page's text layer and line height, then the
    /// render-health gate that judges them.
    ///
    /// One `chars()` pass for the whole page (glyph-exact region extraction
    /// later + the render-health gate). Chars arrive bottom-up (see
    /// [`flip_chars_topdown`]); regions, crops, and POTATR boxes are top-down,
    /// so flip before anything compares.
    ///
    /// The gate (Option C, version-scoped to pdf_oxide < 0.3.79) judges
    /// BEFORE the expensive arms: outcome-equivalent to checking after (a fire
    /// discards everything anyway) but skips layout/table/TexTeller cost on
    /// corrupt pages. On fire the page falls back to the fast path via
    /// `Ok(None)` (suppression-first: math spans go with it); opt-in salvage
    /// appends inline `$…$`.
    fn fs_gate(
        &mut self,
        pdf: &mut dyn PdfSource,
        index: usize,
        work_dir: &Path,
        assets: &[EmbeddedAsset],
        page: &mut PageWork,
    ) -> Result<PageGate> {
        page.line_height = estimate_line_height(pdf, index, page.page_h);
        page.page_chars = pdf.chars(index).unwrap_or_default();
        flip_chars_topdown(&mut page.page_chars, page.page_h);

        let action = self.render_gate_check(
            pdf,
            index,
            &page.page_chars,
            &page.img,
            &page.page_math_boxes,
            page.line_height,
        )?;
        let salvaged = match action {
            GateAction::Pass => return Ok(PageGate::Pass),
            GateAction::Fire { salvaged } => salvaged,
        };
        if salvaged.is_empty() {
            return Ok(PageGate::Done(None));
        }
        let mut fast = self.fast_markdown_placed(pdf, index, work_dir, assets)?;
        for s in &salvaged {
            fast.push_str("\n\n");
            fast.push_str(s);
        }
        Ok(PageGate::Done(Some(FullStructurePage {
            markdown: fast,
            nodes: None,
        })))
    }

    /// [`Stage::Layout`]: layout analysis, reading order and glyph ownership.
    ///
    /// `Ok(false)` is the page's "layout found no region" exit (`Ok(None)`
    /// before the split).
    fn fs_layout(&mut self, hooks: &ProgressHooks<'_>, page: &mut PageWork) -> Result<bool> {
        // Layout analysis
        self.begin_models_phase(hooks);
        let regions = self.engine.layout_regions(&page.img);
        self.finish_models_phase(hooks, regions.is_ok());
        let regions = regions?;
        if regions.is_empty() {
            return Ok(false);
        }

        // Sort by reading order: top-to-bottom, left-to-right
        let mut sorted = regions.clone();
        sorted.sort_by(|a, b| {
            a.y0.partial_cmp(&b.y0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.x0.partial_cmp(&b.x0).unwrap_or(std::cmp::Ordering::Equal))
        });
        // The layout model sometimes draws two heavily-overlapping boxes over
        // one figure; each box used to emit its own near-identical render crop.
        sorted = dedup_figure_regions(sorted);

        // Overlap dedup: the layout model emits heavily overlapping regions
        // (giant pseudo-formula boxes over text columns), and every text-route
        // region used to emit its whole rectangle — on a dense math paper each
        // character was emitted up to 4 times.
        //
        // Dedup happens at GLYPH level, not rectangle level: every character
        // of the page is assigned to exactly one owning region — the region
        // with the largest overlap over that glyph, ties broken by claim
        // priority (specific routing before generic: math > table > caption >
        // text), then reading order. Figure regions never own glyphs: they
        // emit crops, not text.
        //
        // Earlier revisions subtracted claimed rectangles from later regions
        // (strip decomposition) and extracted text per piece. That fragments
        // columns into slivers whose line-level extraction either duplicated
        // lines (span-granularity `Intersects` filtering in pdf_oxide bleeds
        // across shared strip edges) or shredded them mid-word (glyph-centre
        // rules on thin strips). Owning glyphs directly keeps every emitted
        // line intact while guaranteeing each glyph is emitted once.
        // Glyph ownership is resolved once per page (see `claim_ranks` /
        // `assign_glyph_owners` / `assign_region_lines` above for the
        // rationale). `owners` was removed: nothing ever read it.
        let (_claim_order, rank) = claim_ranks(&sorted);
        page.glyph_owner = assign_glyph_owners(&page.page_chars, &sorted, &rank, page.scale);
        page.region_lines =
            assign_region_lines(&page.page_chars, &page.glyph_owner, &rank, sorted.len());
        page.sorted = sorted;
        Ok(true)
    }

    /// [`Stage::TablePrepass`]: POTATR page-level table pre-pass, plus the
    /// caption-association distance budget dispatch needs.
    ///
    /// Claims table (+caption/footer) boxes up front when the backend selects
    /// POTATR and the page has words; suppressed layout regions are skipped in
    /// the dispatch stage, each table's markdown emitted in place of its
    /// best-matching region. Unclaimed regions flow through the existing arms
    /// (SLANet fallback intact).
    fn fs_table_prepass(&mut self, page: &mut PageWork) {
        page.potatr = potatr_prepass(
            &self.config,
            &mut self.engine,
            &page.img,
            &page.page_chars,
            &page.sorted,
            &page.glyph_owner,
            page.scale,
            page.page_index,
        );

        // Median glyph height ≈ line height — used as the caption-association
        // distance budget.
        let mut char_heights: Vec<f32> = page.page_chars.iter().map(|c| c.bbox.height).collect();
        char_heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        page.median_char_h = char_heights
            .get(char_heights.len() / 2)
            .copied()
            .unwrap_or(11.0);
    }

    /// [`Stage::RegionDispatch`]: per-region handling — caption, table,
    /// formula, figure, text — and seam repair for the lines no region took.
    ///
    /// The only stage that borrows `self` mutably on purpose: `engine` and
    /// `math_source_report` are handed to the arms as separate mutable
    /// handles, so a page's side effects stay visible in one place.
    fn fs_region_dispatch(
        &mut self,
        pdf: &mut dyn PdfSource,
        work_dir: &Path,
        assets: &[EmbeddedAsset],
        page: &mut PageWork,
    ) -> Result<()> {
        let index = page.page_index;
        // Shared immutable dispatch context (see `RegionCtx`); mutable
        // handles are passed per-arm so mutation stays visible.
        let ctx = RegionCtx {
            config: &self.config,
            page_chars: &page.page_chars,
            sorted: &page.sorted,
            region_lines: &page.region_lines,
            scale: page.scale,
            img: &page.img,
            dpi: page.dpi,
            work_dir,
            page_index: index,
            assets,
            median_char_h: page.median_char_h,
            line_height: page.line_height,
        };

        page.dbg_blocks = std::env::var("BOB_DEBUG_BLOCKS").is_ok();
        let dbg_blocks = page.dbg_blocks;
        let potatr = &page.potatr;
        for (ri, region) in page.sorted.iter().enumerate() {
            if dbg_blocks {
                eprintln!(
                    "DBG p{} region[{}] {:?} prio={} eff_pieces={}",
                    index + 1,
                    ri,
                    region.label,
                    region_claim_priority(&region.label),
                    page.region_lines[ri].len()
                );
            }
            // Convert layout coords (render pixels) → PDF points
            let bbox = layout_region_rect_pts(region, page.scale);
            // POTATR-suppressed regions: emit anchored table markdown
            // instead (option A — POTATR wins its claim set), else skip.
            if potatr.suppressed[ri] {
                for &ti in &potatr.anchors[ri] {
                    let md = potatr_table_markdown(&self.config, &potatr.tables[ti]);
                    let item = Item::Table {
                        markdown: md.clone(),
                    };
                    push_typed_block(
                        &mut page.blocks,
                        &mut page.pending_nodes,
                        md,
                        item,
                        Some(bbox_from_rect(bbox)),
                    );
                }
                continue;
            }
            let lab = region.label.to_lowercase();
            if let Some(text) = caption_block(&page.page_chars, &page.region_lines[ri], &lab) {
                let item = Item::Caption {
                    markdown: text.clone(),
                };
                push_typed_block(
                    &mut page.blocks,
                    &mut page.pending_nodes,
                    text,
                    item,
                    Some(bbox_from_rect(bbox)),
                );
                continue;
            }

            if lab.contains("table") {
                let md = table_block(&ctx, pdf, &mut self.engine, ri, bbox, &mut page.ocr);
                let item = Item::Table {
                    markdown: md.clone(),
                };
                push_typed_block(
                    &mut page.blocks,
                    &mut page.pending_nodes,
                    md,
                    item,
                    Some(bbox_from_rect(bbox)),
                );
            } else if MATH_LAYOUT_LABELS.iter().any(|k| lab.contains(k)) {
                let blocks = math_blocks(
                    &ctx,
                    pdf,
                    &mut self.engine,
                    ri,
                    bbox,
                    page.blocks.len(),
                    &mut page.page_math_boxes,
                    &mut self.math_source_report.ocr_spans,
                )?;
                push_math_blocks(&mut page.blocks, &mut page.pending_nodes, blocks, bbox);
            } else if lab.contains("figure") || lab.contains("image") {
                if let Some(link) = figure_block(&ctx, bbox, page.blocks.len()) {
                    let item = picture_item(link.clone());
                    push_typed_block(
                        &mut page.blocks,
                        &mut page.pending_nodes,
                        link,
                        item,
                        Some(bbox_from_rect(bbox)),
                    );
                }
            } else if let Some(t) = text_block(&ctx, &mut self.engine, ri, &mut page.ocr) {
                let item = Item::Text {
                    markdown: t.clone(),
                };
                push_typed_block(
                    &mut page.blocks,
                    &mut page.pending_nodes,
                    t,
                    item,
                    Some(bbox_from_rect(bbox)),
                );
            }
        }

        // Seam repair (see `repair_seams`): homeless glyph lines are
        // appended; region-adopted lines rejoin `region_lines`.
        repair_seams(
            &page.page_chars,
            &page.sorted,
            &page.glyph_owner,
            &mut page.region_lines,
            &mut page.blocks,
            &mut page.pending_nodes,
            page.scale,
            index,
        );
        Ok(())
    }

    /// [`Stage::Assemble`]: trailing POTATR tables, block join, final cleanup.
    ///
    /// `Ok(None)` is the "page produced nothing" exit, unchanged from before
    /// the split.
    fn fs_assemble(&self, page: &mut PageWork) -> Result<Option<FullStructurePage>> {
        // POTATR tables with no overlapping region (no anchor): appended
        // after seam repair. Should not happen when layout finds the table;
        // the fallback keeps tables lossless, not silent.
        for &ti in &page.potatr.trailing {
            let md = potatr_table_markdown(&self.config, &page.potatr.tables[ti]);
            let item = Item::Table {
                markdown: md.clone(),
            };
            let bbox = potatr_table_bbox(&page.potatr.tables[ti], page.scale);
            push_typed_block(
                &mut page.blocks,
                &mut page.pending_nodes,
                md,
                item,
                Some(bbox),
            );
        }

        let md = page.blocks.join("\n\n");
        if page.dbg_blocks {
            for (bi, b) in page.blocks.iter().enumerate() {
                eprintln!(
                    "DBG p{} block[{}] {:?}...",
                    page.page_index + 1,
                    bi,
                    b.chars().take(60).collect::<String>()
                );
            }
        }
        if md.trim().is_empty() {
            Ok(None)
        } else {
            Ok(Some(FullStructurePage {
                markdown: md,
                nodes: Some(std::mem::take(&mut page.pending_nodes)),
            }))
        }
    }
}

// ======================================================================
// Full-structure page state
// ======================================================================

/// What one page carries between the full-structure stages.
///
/// Owns what a stage produces and the next one consumes, so the split does
/// not thread a dozen parameters through seven functions. The stages fill it
/// in the same order the single function used to, which is what keeps the
/// Markdown byte-identical.
struct PageWork {
    page_index: usize,
    dpi: u32,
    /// Render pixels per PDF point.
    scale: f32,
    page_h: f32,
    img: DynamicImage,
    line_height: f32,
    page_chars: Vec<SourceChar>,
    page_math_boxes: Vec<Rect>,
    sorted: Vec<LayoutRegion>,
    region_lines: Vec<Vec<Vec<usize>>>,
    glyph_owner: Vec<Option<usize>>,
    potatr: PotatrPrepass,
    median_char_h: f32,
    blocks: Vec<String>,
    /// Typed nodes corresponding one-to-one with `blocks`.
    pending_nodes: Vec<NodeDraft>,
    /// Page-level OCR cache (detections + recognized lines) for this page.
    ocr: PageOcr,
    /// `BOB_DEBUG_BLOCKS` for this page, read once by the dispatch stage.
    dbg_blocks: bool,
}

/// What the full-structure gate stage decided for the page.
enum PageGate {
    /// The gate passed (or is disabled/out of scope): run the heavy stages.
    Pass,
    /// The page ends here; the payload is what the page function returns.
    Done(Option<FullStructurePage>),
}

/// What one page carries between the surgical stages.
///
/// `fast_md` is the text layer the formulas are spliced into; it is also the
/// answer when no formula survives (`boxes` empty, no crop written).
struct SurgicalWork {
    fast_md: String,
    boxes: Vec<Rect>,
    dpi: u32,
    line_height: f32,
    clusters: Vec<MathCluster>,
    /// `(cluster index, in-memory crop)` — no PNG round-trip before decode.
    crops: Vec<(usize, DynamicImage)>,
}

// ======================================================================
// Code block detection (monospace font runs)
// ======================================================================

#[allow(dead_code)]
fn wrap_code_blocks(pdf: &mut dyn PdfSource, index: usize) -> Vec<String> {
    let chars = match pdf.chars(index) {
        Ok(c) => c,
        Err(_) => return vec![],
    };
    let mut lines: std::collections::BTreeMap<i32, String> = std::collections::BTreeMap::new();
    for c in &chars {
        if is_mono_font(&c.font_name) {
            let y_key = (c.bbox.y * 10.0) as i32;
            lines.entry(y_key).or_default().push(c.char);
        }
    }
    let mut blocks: Vec<String> = vec![];
    for text in lines.values() {
        let trimmed: String = text.chars().collect();
        if trimmed.len() > 4 {
            blocks.push(format!("```\n{}\n```", trimmed));
        }
    }
    blocks
}

fn is_mono_font(font_name: &str) -> bool {
    let lower = font_name.to_lowercase();
    MONO_FONT_KEYWORDS.iter().any(|k| lower.contains(k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RoutingOpts;
    use crate::pdf_source::fake::{FakePage, FakePdf};
    use std::path::PathBuf;

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bobine_conv_{}", name));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    // ==================================================================
    // Text fallback: binary sniff guards the no-parser path
    // ==================================================================

    #[test]
    fn binary_file_under_text_extension_fails_fast() {
        let d = temp_dir("bin_sniff");
        let p = d.join("looks_like_text.md");
        // PNG magic signature: a genuinely binary payload in text clothing.
        std::fs::write(&p, b"\x89PNG\r\n\x1a\n\x00\x01\x02\x03binary blob").unwrap();
        let mut conv =
            HybridConverter::new(ConverterConfig::default(), &temp_dir("bin_sniff_cache"));
        let err = conv.convert(&p, &d).unwrap_err();
        match err {
            BobineError::UnsupportedFormat(msg) => {
                assert!(msg.contains("binary file, not text"), "{msg}");
            }
            other => panic!("expected UnsupportedFormat, got {other}"),
        }
    }

    #[test]
    fn tagged_and_ocr_math_candidates_remain_local_to_their_boxes() {
        let mut conv =
            HybridConverter::new(ConverterConfig::default(), &temp_dir("tagged_ocr_math"));
        let tagged = MathSpan {
            page: 0,
            bbox: Some(Rect::new(0.0, 700.0, 48.0, 16.0)),
            latex: "x=1".to_string(),
            display: true,
            origin: MathOrigin::TaggedMathMl,
            confidence: 0.98,
            tag: Some("Formula".to_string()),
            warnings: Vec::new(),
            description: None,
            structure_namespace: None,
            structure_attributes: None,
            associated_filename: None,
            associated_relationship: None,
            associated_mime_type: None,
        };
        let mut candidates = vec![
            Rect::new(0.0, 700.0, 48.0, 16.0),
            Rect::new(200.0, 700.0, 48.0, 16.0),
        ];
        conv.suppress_structured_ocr_boxes(&mut candidates, std::slice::from_ref(&tagged));
        assert_eq!(candidates, vec![Rect::new(200.0, 700.0, 48.0, 16.0)]);
        assert_eq!(conv.math_source_report().suppressed_ocr_spans, 1);

        let mut pdf = FakePdf::new(vec![
            FakePage::from_text("TAGGED_FORMULA OCR_CANDIDATE", "Helvetica")
                .with_region(Rect::new(0.0, 700.0, 48.0, 16.0), "TAGGED_FORMULA"),
        ]);
        let merged = conv.merge_structured_math(
            &mut pdf,
            0,
            "TAGGED_FORMULA OCR_CANDIDATE".to_string(),
            std::slice::from_ref(&tagged),
        );
        let output = splice(
            &merged,
            &[("OCR_CANDIDATE".to_string(), "$$y=2$$".to_string())],
        );
        assert!(output.contains("x=1"), "{output}");
        assert!(output.contains("y=2"), "{output}");
    }

    #[test]
    fn flip_chars_topdown_maps_bottom_up_to_render_space() {
        // pdf_oxide reports PDF-native bottom-up points; the render and
        // all region/POTATR boxes are top-down. A glyph box at PDF y=692
        // h=16 on a 792pt page renders at y=84 from the top.
        let mut chars = vec![SourceChar::new('S', 72.0, 692.0, 11.0, 16.0, "H")];
        flip_chars_topdown(&mut chars, 792.0);
        assert!((chars[0].bbox.y - 84.0).abs() < 1e-3, "{:?}", chars[0].bbox);
    }

    #[test]
    fn figure_title_routes_as_caption() {
        // PP-DocLayout_plus-L `figure_title` is a caption line, not a
        // figure: it owns glyphs and emits text (never a crop).
        assert_eq!(region_claim_priority("figure_title"), CLAIM_CAPTION);
        let chars = vec![
            SourceChar::new('T', 0.0, 0.0, 7.0, 10.0, "H"),
            SourceChar::new('a', 7.0, 0.0, 7.0, 10.0, "H"),
        ];
        let lines = vec![vec![0usize, 1usize]];
        let text = caption_block(&chars, &lines, "figure_title").expect("caption");
        assert!(text.contains("Ta"), "{text}");
    }

    #[test]
    fn render_gate_disabled_passes_without_models() {
        // Gate disabled: probe passes without touching the engine (no
        // models needed) and leaves stats idle.
        let mut config = ConverterConfig::default();
        config.health.render_gate_enabled = false;
        let mut conv = HybridConverter::new(config, &temp_dir("gate_off_cache"));
        let mut pdf = FakePdf::default();
        let chars: Vec<SourceChar> = "word "
            .repeat(100)
            .chars()
            .map(|c| SourceChar::new(c, 0.0, 0.0, 7.0, 10.0, "H"))
            .collect();
        let img = image::DynamicImage::new_rgb8(8, 8);
        let action = conv
            .render_gate_check(&mut pdf, 0, &chars, &img, &[], 12.0)
            .unwrap();
        assert!(matches!(action, crate::render_gate::GateAction::Pass));
        assert_eq!(conv.gate_stats().pages_checked, 0);
        assert_eq!(conv.gate_stats().pages_fired, 0);
    }

    #[test]
    fn gate_stats_describe_last_run_only() {
        // `gate_stats()` is documented "for the last conversion run": a warm
        // converter must not accumulate across documents (0.10.4). Reference
        // is a fresh converter converting the same document.
        let never = || ConverterConfig {
            routing: RoutingOpts {
                routing_mode: RoutingMode::Never,
                ..Default::default()
            },
            ..Default::default()
        };
        let doc = || FakePdf::new(vec![FakePage::from_text("page words here", "Helvetica")]);
        let dir = temp_dir("gate_reset");

        let mut reused = HybridConverter::new(never(), &temp_dir("gate_reset_cache"));
        let mut first = doc();
        reused
            .convert_pdf_source(&mut first, &dir, &ProgressHooks::default())
            .unwrap();
        // Pretend run one fired hard: nothing of it may survive run two.
        reused.gate_stats.pages_checked = 9;
        reused.gate_stats.pages_fired = 4;
        reused.gate_stats.math_spans_suppressed = 3;
        reused.gate_stats.math_spans_salvaged = 2;

        let mut second = doc();
        reused
            .convert_pdf_source(&mut second, &dir, &ProgressHooks::default())
            .unwrap();

        let mut fresh = HybridConverter::new(never(), &temp_dir("gate_reset_fresh_cache"));
        let mut baseline = doc();
        fresh
            .convert_pdf_source(&mut baseline, &dir, &ProgressHooks::default())
            .unwrap();

        let (got, want) = (reused.gate_stats(), fresh.gate_stats());
        assert_eq!(got.pages_checked, want.pages_checked);
        assert_eq!(got.pages_fired, want.pages_fired);
        assert_eq!(got.math_spans_suppressed, want.math_spans_suppressed);
        assert_eq!(got.math_spans_salvaged, want.math_spans_salvaged);
    }

    #[test]
    fn render_gate_thin_layer_passes_without_models() {
        // Enabled gate + scanned-like thin layer: passes before any OCR
        // read (fail-open ordering), so no models are required.
        let mut conv =
            HybridConverter::new(ConverterConfig::default(), &temp_dir("gate_thin_cache"));
        assert!(conv.config.health.render_gate_enabled);
        let mut pdf = FakePdf::default();
        let chars: Vec<SourceChar> = "a b c"
            .chars()
            .map(|c| SourceChar::new(c, 0.0, 0.0, 7.0, 10.0, "H"))
            .collect();
        let img = image::DynamicImage::new_rgb8(8, 8);
        let action = conv
            .render_gate_check(&mut pdf, 0, &chars, &img, &[], 12.0)
            .unwrap();
        assert!(matches!(action, crate::render_gate::GateAction::Pass));
        assert_eq!(conv.gate_stats().pages_checked, 0);
    }

    #[test]
    fn text_file_with_unknown_extension_still_converts() {
        let d = temp_dir("txt_sniff");
        let p = d.join("notes.weirdext");
        std::fs::write(&p, "# Notes\n\nplain markdown body\n").unwrap();
        let mut conv =
            HybridConverter::new(ConverterConfig::default(), &temp_dir("txt_sniff_cache"));
        let md = conv.convert(&p, &d).unwrap();
        assert!(md.contains("plain markdown body"), "{md}");
    }

    #[test]
    fn empty_file_converts_to_empty_string() {
        // is_binary_string(empty) == false (text) — an empty file stays a
        // valid (empty) conversion, not a sniff failure.
        let d = temp_dir("empty_sniff");
        let p = d.join("empty.md");
        std::fs::write(&p, b"").unwrap();
        let mut conv =
            HybridConverter::new(ConverterConfig::default(), &temp_dir("empty_sniff_cache"));
        assert_eq!(conv.convert(&p, &d).unwrap(), "");
    }

    // ==================================================================
    // PdfSource seam end-to-end routing (legacy test_converter_flow port)
    // ==================================================================

    #[test]
    fn never_mode_joins_pages_and_fires_hooks() {
        let mut pdf = FakePdf::new(vec![
            FakePage::from_text("Page one text", "Helvetica"),
            FakePage::from_text("Page two text", "Helvetica"),
            FakePage::from_text("Page three text", "Helvetica"),
        ]);
        let mut conv = HybridConverter::new(
            ConverterConfig {
                routing: RoutingOpts {
                    routing_mode: RoutingMode::Never,
                    ..Default::default()
                },
                ..Default::default()
            },
            &temp_dir("never"),
        );
        let pages = std::cell::RefCell::new(0usize);
        let hooks = ProgressHooks::default().with_on_page(|_, _| *pages.borrow_mut() += 1);
        let out = conv
            .convert_pdf_source(&mut pdf, Path::new("/tmp"), &hooks)
            .unwrap();
        assert_eq!(*pages.borrow(), 3);
        assert_eq!(out.matches("\n\n---\n\n").count(), 2);
        assert!(out.contains("Page one text"));
        assert!(out.contains("Page three text"));
    }

    #[test]
    fn cancellation_stops_mid_document() {
        let mut pdf = FakePdf::new(vec![
            FakePage::from_text("first page words", "Helvetica"),
            FakePage::from_text("second page words", "Helvetica"),
            FakePage::from_text("third page words", "Helvetica"),
        ]);
        let mut conv = HybridConverter::new(
            ConverterConfig {
                routing: RoutingOpts {
                    routing_mode: RoutingMode::Never,
                    ..Default::default()
                },
                ..Default::default()
            },
            &temp_dir("cancel"),
        );
        let n = std::cell::Cell::new(0usize);
        let hooks = ProgressHooks::default()
            .with_should_continue(|| n.get() < 2) // stop before page 3
            .with_on_page(|_, _| n.set(n.get() + 1));
        let out = conv
            .convert_pdf_source(&mut pdf, Path::new("/tmp"), &hooks)
            .unwrap();
        assert_eq!(n.get(), 2);
        assert!(out.contains("first page"));
        assert!(out.contains("second page"));
        assert!(!out.contains("third page"));
    }

    #[test]
    fn last_page_count_reports_total_pages() {
        // The ingest pipeline reads this instead of re-opening the PDF, so it
        // must be the document's page count, not the pages processed.
        let mut conv = HybridConverter::new(
            ConverterConfig {
                routing: RoutingOpts {
                    routing_mode: RoutingMode::Never,
                    ..Default::default()
                },
                ..Default::default()
            },
            &temp_dir("page_count"),
        );
        assert_eq!(conv.last_page_count(), 0);
        let mut pdf = FakePdf::new(vec![
            FakePage::from_text("first page words", "Helvetica"),
            FakePage::from_text("second page words", "Helvetica"),
            FakePage::from_text("third page words", "Helvetica"),
        ]);
        let n = std::cell::Cell::new(0usize);
        let hooks = ProgressHooks::default()
            .with_should_continue(|| n.get() < 1) // stop after page one
            .with_on_page(|_, _| n.set(n.get() + 1));
        conv.convert_pdf_source(&mut pdf, &temp_dir("page_count_work"), &hooks)
            .unwrap();
        assert_eq!(n.get(), 1);
        assert_eq!(conv.last_page_count(), 3);
    }

    // ==================================================================
    // ConversionReport (0.10.4)
    // ==================================================================

    fn never_config() -> ConverterConfig {
        ConverterConfig {
            routing: RoutingOpts {
                routing_mode: RoutingMode::Never,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn page_words(words: &str) -> FakePage {
        FakePage::from_text(words, "Helvetica")
    }

    #[test]
    fn report_describes_a_clean_never_run() {
        let mut conv = HybridConverter::new(never_config(), &temp_dir("report_clean_cache"));
        let mut pdf = FakePdf::new(vec![
            page_words("first page words"),
            page_words("second page words"),
            page_words("third page words"),
        ]);
        conv.convert_pdf_source(
            &mut pdf,
            &temp_dir("report_clean"),
            &ProgressHooks::default(),
        )
        .unwrap();

        let report = conv.last_report();
        assert_eq!(report.status, RunStatus::Success);
        assert_eq!(report.pages_total, 3);
        assert_eq!(report.pages_done, 3);
        assert_eq!(report.pages_fast, 3);
        assert_eq!(report.pages_surgical, 0);
        assert_eq!(report.pages_full_structure, 0);
        assert!(report.issues.is_empty(), "{:?}", report.issues);
    }

    #[test]
    fn report_marks_a_cancelled_run() {
        let mut conv = HybridConverter::new(never_config(), &temp_dir("report_cancel_cache"));
        let mut pdf = FakePdf::new(vec![
            page_words("first page words"),
            page_words("second page words"),
            page_words("third page words"),
        ]);
        let n = std::cell::Cell::new(0usize);
        let hooks = ProgressHooks::default()
            .with_should_continue(|| n.get() < 1) // stop after page one
            .with_on_page(|_, _| n.set(n.get() + 1));
        conv.convert_pdf_source(&mut pdf, &temp_dir("report_cancel"), &hooks)
            .unwrap();

        let report = conv.last_report();
        assert_eq!(report.status, RunStatus::Cancelled);
        assert_eq!(report.pages_total, 3);
        assert_eq!(report.pages_done, 1);
        assert_eq!(report.pages_fast, 1);
        assert_eq!(report.issues.len(), 1, "{:?}", report.issues);
        assert_eq!(report.issues[0].page, 1);
        assert_eq!(report.issues[0].kind, IssueKind::Cancelled);
        assert!(
            report.issues[0].message.contains("page 2 of 3"),
            "{}",
            report.issues[0].message
        );
    }

    /// `never_config` plus a document timeout (`None` = no limit).
    fn timeout_config(secs: Option<f64>) -> ConverterConfig {
        never_config()
            .with_runtime(crate::config::RuntimeOpts::default().with_document_timeout_secs(secs))
    }

    #[test]
    fn report_marks_a_timed_out_run() {
        // A budget this small has always passed by the time page one is
        // reached; the per-page delay keeps the gap real instead of racing
        // the clock.
        let mut conv = HybridConverter::new(timeout_config(Some(1e-9)), &temp_dir("timeout_cache"));
        let mut pdf = FakePdf::new(vec![
            page_words("first page words"),
            page_words("second page words"),
            page_words("third page words"),
        ])
        .with_page_delay(std::time::Duration::from_millis(2));
        let md = conv
            .convert_pdf_source(&mut pdf, &temp_dir("timeout"), &ProgressHooks::default())
            .unwrap();

        let report = conv.last_report();
        assert_eq!(report.status, RunStatus::PartialSuccess, "not cancelled");
        assert_eq!(report.pages_total, 3);
        assert!(report.pages_done < 3, "the run stopped early: {report:?}");
        assert!(
            !md.contains("third page words"),
            "no page after the stop: {md}"
        );
        assert_eq!(report.issues.len(), 1, "{:?}", report.issues);
        assert_eq!(report.issues[0].kind, IssueKind::Timeout);
        assert_eq!(report.issues[0].page, report.pages_done);
        assert!(
            report.issues[0].message.contains("document timeout of"),
            "{}",
            report.issues[0].message
        );
        assert!(
            report.issues[0]
                .message
                .contains(&format!("page {} of 3", report.pages_done + 1)),
            "{}",
            report.issues[0].message
        );
    }

    #[test]
    fn deadline_passes_only_after_the_budget() {
        // The between-pages check in isolation, so the boundary does not
        // depend on how fast the fake pages are.
        let mut conv =
            HybridConverter::new(timeout_config(Some(0.05)), &temp_dir("deadline_cache"));
        let recent = std::time::Instant::now();
        assert!(!conv.deadline_passed(recent, 0, 2));
        assert_eq!(conv.last_report().status, RunStatus::Success);
        assert!(conv.last_report().issues.is_empty());

        let stale = std::time::Instant::now() - std::time::Duration::from_millis(60);
        assert!(conv.deadline_passed(stale, 1, 2));
        assert_eq!(conv.last_report().status, RunStatus::PartialSuccess);
        assert_eq!(conv.last_report().issues.len(), 1);
        assert_eq!(conv.last_report().issues[0].kind, IssueKind::Timeout);
        assert_eq!(conv.last_report().issues[0].page, 1);
    }

    #[test]
    fn no_document_timeout_converts_every_page() {
        let mut conv = HybridConverter::new(timeout_config(None), &temp_dir("no_timeout_cache"));
        let mut pdf = FakePdf::new(vec![
            page_words("first page words"),
            page_words("second page words"),
            page_words("third page words"),
        ])
        .with_page_delay(std::time::Duration::from_millis(2));
        let md = conv
            .convert_pdf_source(&mut pdf, &temp_dir("no_timeout"), &ProgressHooks::default())
            .unwrap();

        let report = conv.last_report();
        assert_eq!(report.status, RunStatus::Success);
        assert_eq!(report.pages_done, 3);
        assert!(report.issues.is_empty(), "{:?}", report.issues);
        assert!(md.contains("third page words"), "{md}");
    }

    #[test]
    fn a_cancel_hook_still_wins_over_a_document_timeout() {
        // Both apply on page 0: the caller's hook runs first, so the run is
        // `Cancelled`, never `PartialSuccess` with a timeout issue.
        let mut conv = HybridConverter::new(
            timeout_config(Some(1e-9)),
            &temp_dir("timeout_cancel_cache"),
        );
        let mut pdf = FakePdf::new(vec![
            page_words("first page words"),
            page_words("second page words"),
        ]);
        let hooks = ProgressHooks::default().with_should_continue(|| false);
        conv.convert_pdf_source(&mut pdf, &temp_dir("timeout_cancel"), &hooks)
            .unwrap();

        let report = conv.last_report();
        assert_eq!(report.status, RunStatus::Cancelled);
        assert_eq!(report.issues.len(), 1, "{:?}", report.issues);
        assert_eq!(report.issues[0].kind, IssueKind::Cancelled);
        assert_eq!(report.issues[0].page, 0);
    }

    #[test]
    fn report_resets_between_runs() {
        // A warm converter describes its most recent document only.
        let mut conv = HybridConverter::new(never_config(), &temp_dir("report_reset_cache"));
        let dir = temp_dir("report_reset");

        let mut cancelled_pdf = FakePdf::new(vec![
            page_words("first page words"),
            page_words("second page words"),
        ]);
        let n = std::cell::Cell::new(0usize);
        let hooks = ProgressHooks::default()
            .with_should_continue(|| n.get() < 1)
            .with_on_page(|_, _| n.set(n.get() + 1));
        conv.convert_pdf_source(&mut cancelled_pdf, &dir, &hooks)
            .unwrap();
        assert_eq!(conv.last_report().status, RunStatus::Cancelled);
        assert_eq!(conv.last_report().issues.len(), 1);

        let mut clean_pdf = FakePdf::new(vec![page_words("only page")]);
        conv.convert_pdf_source(&mut clean_pdf, &dir, &ProgressHooks::default())
            .unwrap();

        let report = conv.last_report();
        assert_eq!(report.status, RunStatus::Success);
        assert_eq!(report.pages_total, 1);
        assert_eq!(report.pages_done, 1);
        assert_eq!(report.pages_fast, 1);
        assert!(report.issues.is_empty(), "{:?}", report.issues);
    }

    #[test]
    fn report_marks_image_extraction_failure() {
        // A file where the per-page image directory belongs makes extraction
        // fail while the page itself still converts.
        let mut conv = HybridConverter::new(never_config(), &temp_dir("report_image_cache"));
        let dir = temp_dir("report_image");
        let image_dir = dir.join(&conv.config.render.image_output_dir);
        let blocker = image_dir.join("p0");
        std::fs::create_dir_all(&image_dir).unwrap();
        std::fs::write(&blocker, b"not a directory").unwrap();

        let page =
            page_words("page with a picture").with_image(image::DynamicImage::new_rgb8(4, 4));
        let mut pdf = FakePdf::new(vec![page]);
        let md = conv
            .convert_pdf_source(&mut pdf, &dir, &ProgressHooks::default())
            .unwrap();
        assert!(md.contains("page with a picture"), "{md}");

        let report = conv.last_report();
        assert_eq!(report.status, RunStatus::PartialSuccess);
        assert_eq!(report.pages_done, 1);
        assert_eq!(report.pages_fast, 1);
        assert_eq!(report.issues.len(), 1, "{:?}", report.issues);
        assert_eq!(report.issues[0].page, 0);
        assert_eq!(report.issues[0].kind, IssueKind::ImageExtraction);
    }

    #[test]
    fn report_records_no_stage_timings_on_the_fast_path() {
        // The fast path runs no page stage, so a clean `Never` run has an
        // empty per-stage table rather than zeroed entries.
        let mut conv = HybridConverter::new(never_config(), &temp_dir("stages_fast_cache"));
        let mut pdf = FakePdf::new(vec![
            page_words("first page words"),
            page_words("second page words"),
        ]);
        conv.convert_pdf_source(
            &mut pdf,
            &temp_dir("stages_fast"),
            &ProgressHooks::default(),
        )
        .unwrap();

        let report = conv.last_report();
        assert_eq!(report.pages_fast, 2);
        assert!(
            report.stage_timings.is_empty(),
            "{:?}",
            report.stage_timings
        );
    }

    #[test]
    fn report_records_the_surgical_stages() {
        // Surgical on a text page with no math fonts: the text-layer and
        // box-detection stages run, the crop/recognize/splice stages do not
        // (nothing to decode), and no model is needed for either.
        let mut conv = HybridConverter::new(
            ConverterConfig {
                routing: RoutingOpts {
                    routing_mode: RoutingMode::Surgical,
                    ..Default::default()
                },
                ..Default::default()
            },
            &temp_dir("stages_surgical_cache"),
        );
        let mut pdf = FakePdf::new(vec![
            FakePage::from_text("plain body prose only", "Helvetica"),
            FakePage::from_text("a second page of prose", "Helvetica"),
        ]);
        conv.convert_pdf_source(
            &mut pdf,
            &temp_dir("stages_surgical"),
            &ProgressHooks::default(),
        )
        .unwrap();

        let report = conv.last_report();
        let stages: Vec<(Stage, usize)> = report
            .stage_timings
            .iter()
            .map(|timing| (timing.stage, timing.calls))
            .collect();
        assert_eq!(
            stages,
            vec![
                (Stage::SurgicalTextLayer, 2),
                (Stage::SurgicalFormulaBoxes, 2),
            ],
            "one call per page, in first-run order"
        );
        assert!(
            report
                .stage_timings
                .iter()
                .all(|timing| timing.seconds >= 0.0),
            "{:?}",
            report.stage_timings
        );
    }

    #[test]
    fn timed_folds_repeated_calls_into_one_entry() {
        let mut conv = HybridConverter::new(never_config(), &temp_dir("stages_timed_cache"));
        assert_eq!(conv.timed(Stage::Prepare, |_| 7u32), 7);
        assert_eq!(conv.timed(Stage::Gate, |_| 8u32), 8);
        assert_eq!(conv.timed(Stage::Prepare, |_| 9u32), 9);

        let timings = &conv.last_report().stage_timings;
        assert_eq!(timings.len(), 2);
        assert_eq!(timings[0].stage, Stage::Prepare);
        assert_eq!(timings[0].calls, 2);
        assert_eq!(timings[1].stage, Stage::Gate);
        assert_eq!(timings[1].calls, 1);
    }

    #[test]
    fn rect_iou_basics() {
        let a = Rect::new(0.0, 0.0, 10.0, 10.0);
        assert!((rect_iou(&a, &a) - 1.0).abs() < 1e-6);
        let b = Rect::new(5.0, 5.0, 10.0, 10.0); // 25 overlap, 175 union
        assert!((rect_iou(&a, &b) - 25.0 / 175.0).abs() < 1e-6);
        let c = Rect::new(100.0, 100.0, 5.0, 5.0);
        assert_eq!(rect_iou(&a, &c), 0.0);
    }

    #[test]
    fn embedded_match_prefers_best_coverage() {
        let region = Rect::new(100.0, 100.0, 200.0, 100.0);
        let assets = vec![
            EmbeddedAsset {
                rel_path: "weak.png".to_string(),
                bbox_pts: Some(Rect::new(90.0, 90.0, 40.0, 30.0)), // mostly outside
            },
            EmbeddedAsset {
                rel_path: "strong.png".to_string(),
                bbox_pts: Some(Rect::new(105.0, 105.0, 190.0, 92.0)), // ~92% covered
            },
            EmbeddedAsset {
                rel_path: "unplaced.png".to_string(),
                bbox_pts: None,
            },
        ];
        let hit = best_embedded_match(&region, &assets, 0.6).unwrap();
        assert_eq!(assets[hit].rel_path, "strong.png");
        // No match at all when nothing is sufficiently covered.
        let far = Rect::new(500.0, 500.0, 50.0, 50.0);
        assert!(best_embedded_match(&far, &assets, 0.6).is_none());
        // Coverage (not IoU): a region that fully subsumes a small raster
        // matches even though symmetric overlap would be low.
        let big_region = Rect::new(0.0, 0.0, 400.0, 300.0);
        let small = vec![EmbeddedAsset {
            rel_path: "small.png".to_string(),
            bbox_pts: Some(Rect::new(10.0, 10.0, 30.0, 20.0)), // IoU ≈ 0.005
        }];
        assert!(best_embedded_match(&big_region, &small, 0.6).is_some());
    }

    #[test]
    fn figure_region_dedup_drops_overlap_keeps_text() {
        use crate::rapid_layout::LayoutRegion;
        let mk = |x0: f32, y0: f32, x1: f32, y1: f32, label: &str| LayoutRegion {
            x0,
            y0,
            x1,
            y1,
            label: label.into(),
            confidence: 0.9,
        };
        let regions = vec![
            mk(50.0, 50.0, 250.0, 250.0, "figure"),
            mk(55.0, 55.0, 255.0, 255.0, "figure"), // IoU ≈ 0.82 with first
            mk(300.0, 50.0, 500.0, 200.0, "plain text"), // overlaps nothing
            mk(310.0, 60.0, 510.0, 210.0, "plain text"), // text dup: NOT dropped here
        ];
        let kept = dedup_figure_regions(regions);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept.iter().filter(|r| r.label == "figure").count(), 1);
    }

    #[test]
    fn gallery_appends_unreferenced_images() {
        let img = image::DynamicImage::new_rgb8(4, 4);
        let with_img = FakePage::from_text("caption-less page", "Helvetica").with_image(img);
        let dir = temp_dir("gallery");
        let mut conv = HybridConverter::new(ConverterConfig::default(), &dir);
        let mut pdf = FakePdf::new(vec![with_img]);
        let out = conv
            .convert_pdf_source(&mut pdf, &dir.join("work"), &ProgressHooks::default())
            .unwrap();
        assert!(out.contains("![](assets/p0/img0.png)"), "{}", out);
        assert!(out.contains("assets"), "structured path expected: {}", out);

        // a page already referencing an image inline still gets its OTHER
        // embedded images appended (per-asset rule, not all-or-nothing)
        let md_page = FakePage::from_text("", "Helvetica")
            .with_markdown("![inline](x.png)")
            .with_image(image::DynamicImage::new_rgb8(4, 4));
        let dir2 = temp_dir("gallery2");
        let mut pdf2 = FakePdf::new(vec![md_page]);
        let out2 = conv
            .convert_pdf_source(&mut pdf2, &dir2.join("work"), &ProgressHooks::default())
            .unwrap();
        assert!(out2.contains("![inline](x.png)"), "{}", out2);
        assert!(out2.contains("![](assets/p0/img0.png)"), "{}", out2);

        // a page that already references ALL its images gets no gallery tail
        let md_page3 = FakePage::from_text("", "Helvetica")
            .with_markdown("see ![](assets/p0/img0.png) above")
            .with_image(image::DynamicImage::new_rgb8(4, 4));
        let dir3 = temp_dir("gallery3");
        let mut pdf3 = FakePdf::new(vec![md_page3]);
        let out3 = conv
            .convert_pdf_source(&mut pdf3, &dir3.join("work"), &ProgressHooks::default())
            .unwrap();
        assert_eq!(out3.matches("img0.png").count(), 1, "{}", out3);
    }

    #[test]
    fn promote_headings_patterns() {
        let md = "**I.** **INTRODUCTION**\n\nsome prose paragraph.\n\n**3.1** **Encoder** **and** **Decoder** **Stacks**\n\n3.1.1 Sub-sub section title\n\nA. Setup details";
        let out = promote_headings(md);
        assert!(out.contains("## INTRODUCTION"), "{out}");
        assert!(out.contains("### Encoder and Decoder Stacks"), "{out}");
        assert!(out.contains("#### Sub-sub section title"), "{out}");
        assert!(out.contains("### Setup details"), "{out}");
        // Prose must not be touched.
        assert!(out.contains("some prose paragraph."));
    }

    #[test]
    fn promote_headings_guards() {
        // Numbered list items in sentence case stay untouched.
        let md = "1. Set up the environment before running.\n2. Install dependencies";
        assert_eq!(promote_headings(md), md);
        // Tables, existing headings, code fences untouched.
        let md = "| a | b |\n### already\n```\nI. NOT A HEADING\n```";
        assert_eq!(promote_headings(md), md);
        // Long sentence-case line after a number → prose, not heading.
        let md = "4. We now turn to the analysis of the general case with several more words following it here";
        assert_eq!(promote_headings(md), md);
    }

    #[test]
    fn promote_document_title_cases() {
        // Case 1: first block is a bare title line.
        let md = "Vector Edge Solitons and Domain Walls\n\nDavid Snee\n\n## I. Intro";
        let out = promote_document_title(md);
        assert!(
            out.starts_with("# Vector Edge Solitons and Domain Walls"),
            "{out}"
        );
        // Case 2: junk first (ends with '.'), first heading promoted to #.
        let md = "Provided proper attribution is provided, Google grants permission.\n\n## Attention Is All You Need\n\ntext";
        let out = promote_document_title(md);
        assert!(out.contains("# Attention Is All You Need"), "{out}");
        // No promotion when the candidate heading sits beyond page 1.
        let md = "Long introductory prose sentence ends here.\n\nbody continues\n\nmore prose.\n\n---\n\nmore pages follow here.\n\n### Deep heading";
        assert_eq!(promote_document_title(md), md);
        // Layout-model junk labelled "title" (email + equation debris) must
        // NOT be promoted.
        let md = "## \u{2217} yiping.ma@northumbria.ac.uk Here we focus on high-frequ\n\n## Vector Edge Solitons and Domain Walls";
        let out = promote_document_title(md);
        assert!(out.starts_with("## \u{2217}"), "{out}");
    }

    #[test]
    fn caption_alt_detection() {
        assert_eq!(
            caption_alt("Figure 1: Temporal L2 error at time T=1", 120).as_deref(),
            Some("Figure 1: Temporal L2 error at time T=1")
        );
        assert_eq!(
            caption_alt("Fig. S1  setup", 120).as_deref(),
            Some("Fig. S1 setup")
        );
        assert_eq!(
            caption_alt("Table 2: results", 120).as_deref(),
            Some("Table 2: results")
        );
        // Non-captions → None (empty alt is better than a wrong one).
        assert_eq!(caption_alt("We show that the scheme converges.", 120), None);
        assert_eq!(caption_alt("configuration of the model", 120), None);
        // Truncation at word boundary with ellipsis.
        let long = caption_alt(
            "Figure 3: a very long caption that keeps going and going beyond the limit",
            40,
        )
        .unwrap();
        assert!(long.ends_with('…') && long.chars().count() <= 41, "{long}");
        // Square brackets stripped for ![...] syntax safety.
        assert_eq!(
            caption_alt("Figure 4: [normalized] error", 120).as_deref(),
            Some("Figure 4: normalized error")
        );
        // Whitespace collapsed.
        assert_eq!(
            caption_alt("Figure   5:\ttitle", 120).as_deref(),
            Some("Figure 5: title")
        );
    }

    #[test]
    fn interleave_places_asset_between_text_bands() {
        // Coordinates are PDF-native bottom-up points (page height 792),
        // matching what pdf_oxide supplies:
        //   top-down y=100, h=11 -> bottom-up y=681
        //   top-down y=150, h=100 -> bottom-up y=542 (top-down bottom=250)
        //   top-down y=255, h=11 -> bottom-up y=526
        //   top-down y=300, h=11 -> bottom-up y=481
        let page_h = 792.0f32;
        let mut page = FakePage {
            media_box: [0.0, 0.0, 612.0, page_h],
            md: Some(
                "First paragraph text.

Figure 1: Test caption here

Second paragraph text."
                    .into(),
            ),
            ..FakePage::default()
        };
        for (i, ch) in "First paragraph text".chars().enumerate() {
            page.chars.push(SourceChar::new(
                ch,
                50.0 + i as f32 * 8.0,
                page_h - 100.0 - 11.0,
                7.0,
                11.0,
                "Helvetica",
            ));
        }
        for (i, ch) in "Figure 1: Test caption here".chars().enumerate() {
            page.chars.push(SourceChar::new(
                ch,
                50.0 + i as f32 * 8.0,
                page_h - 255.0 - 11.0,
                7.0,
                11.0,
                "Helvetica",
            ));
        }
        for (i, ch) in "Second paragraph text".chars().enumerate() {
            page.chars.push(SourceChar::new(
                ch,
                50.0 + i as f32 * 8.0,
                page_h - 300.0 - 11.0,
                7.0,
                11.0,
                "Helvetica",
            ));
        }
        let img = image::DynamicImage::new_rgb8(10, 10);
        page.images.push(img);
        page.image_bboxes
            .push(Some(Rect::new(50.0, page_h - 150.0 - 100.0, 200.0, 100.0)));
        let dir = temp_dir("interleave");
        let mut conv = HybridConverter::new(ConverterConfig::default(), &dir);
        let mut pdf = FakePdf::new(vec![page]);
        let out = conv
            .convert_pdf_source(&mut pdf, &dir.join("work"), &ProgressHooks::default())
            .unwrap();
        let first = out.find("First paragraph").unwrap();
        let link = out.find("![").unwrap();
        let second = out.find("Second paragraph").unwrap();
        assert!(
            first < link && link < second,
            "link must sit between bands: {out}"
        );
        // The caption line below the asset becomes the alt text.
        assert!(
            out.contains("![Figure 1: Test caption here](assets/p0/img0.png)"),
            "alt text expected: {out}"
        );
    }

    #[test]
    fn bottom_up_bitmap_does_not_match_mirrored_figure_region() {
        // Mirrors issue #2: page height 842, Figure 1 top-down y=180..300,
        // Figure 3 bitmap top-down y=560..680 (bottom-up y=162..282).
        let page_h = 842.0f32;
        let fig1_topdown = Rect::new(100.0, 180.0, 200.0, 120.0);
        let fig3_bottom_up = Rect::new(100.0, page_h - 560.0 - 120.0, 200.0, 120.0);
        let asset = EmbeddedAsset {
            rel_path: "assets/p0/img0.png".to_string(),
            bbox_pts: Some(flip_rect_topdown(fig3_bottom_up, page_h)),
        };
        assert!(
            best_embedded_match(&fig1_topdown, std::slice::from_ref(&asset), 0.6).is_none(),
            "bottom bitmap must not match Figure 1 region after flip"
        );
        let fig3_topdown = Rect::new(100.0, 560.0, 200.0, 120.0);
        assert_eq!(
            best_embedded_match(&fig3_topdown, std::slice::from_ref(&asset), 0.6),
            Some(0)
        );
    }

    #[test]
    fn gallery_respects_min_figure_area_pts() {
        let dir = temp_dir("gallery_min_area");
        let assets = vec![EmbeddedAsset {
            rel_path: "assets/p0/small.png".to_string(),
            bbox_pts: Some(Rect::new(10.0, 10.0, 20.0, 20.0)), // 400 pt²
        }];
        let render_default = crate::config::RenderOpts::default(); // min=100
        assert_eq!(
            gallery_sources("plain text", &assets, &render_default, &dir).len(),
            1
        );
        let render_high = crate::config::RenderOpts {
            min_figure_area_pts: 500.0,
            ..render_default
        };
        assert!(
            gallery_sources("plain text", &assets, &render_high, &dir).is_empty(),
            "400 pt² image must be skipped when min_figure_area_pts=500"
        );
    }

    fn make_solid_png(w: u32, h: u32) -> Vec<u8> {
        let img = image::DynamicImage::new_rgb8(w, h);
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        buf
    }

    fn push_line_chars(page: &mut FakePage, text: &str, x0: f32, top_y: f32, page_h: f32) {
        let ch_h = 10.0f32;
        for (i, ch) in text.chars().enumerate() {
            page.chars.push(SourceChar::new(
                ch,
                x0 + i as f32 * 5.0,
                page_h - top_y - ch_h,
                5.0,
                ch_h,
                "Helvetica",
            ));
        }
    }

    #[test]
    fn auto_mode_emits_vector_only_figures_with_captions() {
        let page_h = 842.0f32;
        let mut page = FakePage {
            media_box: [0.0, 0.0, 595.0, page_h],
            md: Some(
                "Intro body text long enough for a normal page.\n\n\
Figure 1. A lens drawn with lines and curves.\n\n\
Figure 2. A plot drawn with lines.\n\n\
Closing body text."
                    .into(),
            ),
            rendered: make_solid_png(595, 842), // 72 dpi = 1 px/pt
            ..FakePage::default()
        };
        push_line_chars(
            &mut page,
            "Intro body text long enough for a normal page.",
            60.0,
            60.0,
            page_h,
        );
        push_line_chars(
            &mut page,
            "Figure 1. A lens drawn with lines and curves.",
            60.0,
            315.0,
            page_h,
        );
        push_line_chars(
            &mut page,
            "Figure 2. A plot drawn with lines.",
            60.0,
            515.0,
            page_h,
        );
        push_line_chars(&mut page, "Closing body text.", 60.0, 560.0, page_h);

        // Two vector figures in bottom-up PDF coordinates.
        page.drawings.push(SourceDrawing {
            bbox: Rect::new(90.0, page_h - 300.0, 310.0, 120.0), // top-down y=180..300
            is_axis_aligned: false,
            primitives: 12,
        });
        page.drawings.push(SourceDrawing {
            bbox: Rect::new(100.0, page_h - 500.0, 320.0, 130.0), // top-down y=370..500
            is_axis_aligned: false,
            primitives: 20,
        });

        let dir = temp_dir("auto_vec_only");
        let cfg = ConverterConfig::default().with_render(crate::config::RenderOpts {
            render_dpi: 72,
            ..Default::default()
        });
        let mut conv = HybridConverter::new(cfg, &dir);
        let mut pdf = FakePdf::new(vec![page]);
        let out = conv
            .convert_pdf_source(&mut pdf, &dir.join("work"), &ProgressHooks::default())
            .unwrap();
        let p1 = out
            .find("![Figure 1. A lens drawn with lines and curves.](assets/p0/fig0.png)")
            .expect("fig0 link missing");
        let c1 = out.find("\nFigure 1.").unwrap();
        let p2 = out
            .find("![Figure 2. A plot drawn with lines.](assets/p0/fig1.png)")
            .expect("fig1 link missing");
        let c2 = out.find("\nFigure 2.").unwrap();
        assert!(p1 < c1 && c1 < p2 && p2 < c2, "wrong order:\n{out}");
        assert!(
            conv.last_report().issues.is_empty(),
            "{:?}",
            conv.last_report().issues
        );
        assert_eq!(conv.last_report().status, RunStatus::Success);
    }

    #[test]
    fn auto_mode_skips_table_grid_and_warns_when_no_picture_emitted() {
        let page_h = 842.0f32;
        // Case 1: axis-aligned drawing next to a Table caption is not cropped,
        // and does not trigger MissingFigure.
        let mut table_page = FakePage {
            media_box: [0.0, 0.0, 595.0, page_h],
            md: Some("Table 1. Summary.\n\nBody text.".into()),
            rendered: make_solid_png(595, 842),
            ..FakePage::default()
        };
        push_line_chars(&mut table_page, "Table 1. Summary.", 60.0, 315.0, page_h);
        push_line_chars(&mut table_page, "Body text.", 60.0, 360.0, page_h);
        table_page.drawings.push(SourceDrawing {
            bbox: Rect::new(80.0, page_h - 300.0, 400.0, 120.0),
            is_axis_aligned: true,
            primitives: 10,
        });
        let dir1 = temp_dir("auto_table_skip");
        let cfg = ConverterConfig::default().with_render(crate::config::RenderOpts {
            render_dpi: 72,
            ..Default::default()
        });
        let mut conv1 = HybridConverter::new(cfg.clone(), &dir1);
        let mut pdf1 = FakePdf::new(vec![table_page]);
        let out1 = conv1
            .convert_pdf_source(&mut pdf1, &dir1.join("work"), &ProgressHooks::default())
            .unwrap();
        assert!(!out1.contains("!["), "table must not be cropped: {out1}");
        assert!(
            conv1.last_report().issues.is_empty(),
            "{:?}",
            conv1.last_report().issues
        );

        // Case 2: figure caption with no emitted picture records MissingFigure.
        let mut cap_page = FakePage {
            media_box: [0.0, 0.0, 595.0, page_h],
            md: Some("Figure 1. Missing drawing.\n\nBody text.".into()),
            ..FakePage::default()
        };
        push_line_chars(
            &mut cap_page,
            "Figure 1. Missing drawing.",
            60.0,
            315.0,
            page_h,
        );
        push_line_chars(&mut cap_page, "Body text.", 60.0, 360.0, page_h);
        let dir2 = temp_dir("missing_fig_cap");
        let mut conv2 = HybridConverter::new(cfg.clone(), &dir2);
        let mut pdf2 = FakePdf::new(vec![cap_page]);
        let _ = conv2
            .convert_pdf_source(&mut pdf2, &dir2.join("work"), &ProgressHooks::default())
            .unwrap();
        assert_eq!(conv2.last_report().status, RunStatus::PartialSuccess);
        assert!(
            conv2
                .last_report()
                .issues
                .iter()
                .any(|i| i.kind == IssueKind::MissingFigure),
            "{:?}",
            conv2.last_report().issues
        );

        // Case 3: many vector drawing primitives with no caption and no picture
        // records MissingFigure.
        let mut draw_page = FakePage {
            media_box: [0.0, 0.0, 595.0, page_h],
            md: Some("Body text with an uncaptioned diagram.".into()),
            ..FakePage::default()
        };
        push_line_chars(
            &mut draw_page,
            "Body text with an uncaptioned diagram.",
            60.0,
            60.0,
            page_h,
        );
        draw_page.drawings.push(SourceDrawing {
            bbox: Rect::new(100.0, page_h - 400.0, 250.0, 180.0),
            is_axis_aligned: false,
            primitives: 25,
        });
        let dir3 = temp_dir("missing_fig_draw");
        let mut conv3 = HybridConverter::new(cfg, &dir3);
        let mut pdf3 = FakePdf::new(vec![draw_page]);
        let _ = conv3
            .convert_pdf_source(&mut pdf3, &dir3.join("work"), &ProgressHooks::default())
            .unwrap();
        assert_eq!(conv3.last_report().status, RunStatus::PartialSuccess);
        assert!(
            conv3
                .last_report()
                .issues
                .iter()
                .any(|i| i.kind == IssueKind::MissingFigure),
            "{:?}",
            conv3.last_report().issues
        );

        // Case 4: extract_images=false suppresses MissingFigure warning.
        let dir4 = temp_dir("missing_fig_disabled");
        let mut conv4 =
            HybridConverter::new(ConverterConfig::default().with_extract_images(false), &dir4);
        let mut cap_page2 = FakePage {
            media_box: [0.0, 0.0, 595.0, page_h],
            md: Some("Figure 1. Intentionally skipped.".into()),
            ..FakePage::default()
        };
        push_line_chars(
            &mut cap_page2,
            "Figure 1. Intentionally skipped.",
            60.0,
            315.0,
            page_h,
        );
        let mut pdf4 = FakePdf::new(vec![cap_page2]);
        let _ = conv4
            .convert_pdf_source(&mut pdf4, &dir4.join("work"), &ProgressHooks::default())
            .unwrap();
        assert!(conv4.last_report().issues.is_empty());
        assert_eq!(conv4.last_report().status, RunStatus::Success);
    }

    #[test]
    fn surgical_without_math_returns_fast_markdown() {
        let mut pdf = FakePdf::new(vec![FakePage::from_text(
            "plain body prose only",
            "Helvetica",
        )]);
        let mut conv = HybridConverter::new(
            ConverterConfig {
                routing: RoutingOpts {
                    routing_mode: RoutingMode::Surgical,
                    ..Default::default()
                },
                ..Default::default()
            },
            &temp_dir("surgical_plain"),
        );
        let work_dir = temp_dir("surgical_plain_output");
        let out = conv
            .convert_pdf_source(&mut pdf, &work_dir, &ProgressHooks::default())
            .unwrap();
        assert!(out.contains("plain body prose"), "{}", out);
    }

    #[test]
    fn auto_mode_plain_ascii_page_stays_on_fast_path() {
        let mut pdf = FakePdf::new(vec![FakePage::from_text(
            "just regular sentences here",
            "Helvetica",
        )]);
        let mut conv = HybridConverter::new(ConverterConfig::default(), &temp_dir("auto_plain"));
        let work_dir = temp_dir("auto_plain_output");
        let out = conv
            .convert_pdf_source(&mut pdf, &work_dir, &ProgressHooks::default())
            .unwrap();
        assert!(out.contains("regular sentences"), "{}", out);
    }

    #[test]
    fn fast_path_falls_back_to_char_join_when_md_errors() {
        let mut page = FakePage::from_text("fallback chars", "Helvetica");
        page.md = None; // simulate to_markdown failure
        let mut pdf = FakePdf::new(vec![page]);
        let mut conv = HybridConverter::new(
            ConverterConfig {
                routing: RoutingOpts {
                    routing_mode: RoutingMode::Never,
                    ..Default::default()
                },
                ..Default::default()
            },
            &temp_dir("fallback"),
        );
        let out = conv
            .convert_pdf_source(&mut pdf, Path::new("/tmp"), &ProgressHooks::default())
            .unwrap();
        assert!(out.contains("fallback chars"), "{}", out);
    }

    // ==================================================================
    // math_boxes_from_chars grouping (free fn, no ONNX)
    // ==================================================================

    #[test]
    fn math_boxes_group_lines_and_respect_min_chars() {
        // one line of 6 math-font chars at y=100
        let mut chars: Vec<SourceChar> = (0..6)
            .map(|i| SourceChar::new('x', 10.0 + i as f32 * 8.0, 100.0, 7.0, 11.0, "cmmi"))
            .collect();
        // a second math line just below -> merges vertically into the same box
        for i in 0..4 {
            chars.push(SourceChar::new(
                'y',
                12.0 + i as f32 * 8.0,
                112.0,
                7.0,
                11.0,
                "msam",
            ));
        }
        // body-font chars elsewhere are ignored entirely
        for i in 0..20 {
            chars.push(SourceChar::new(
                'a',
                10.0 + i as f32 * 8.0,
                400.0,
                7.0,
                11.0,
                "Helvetica",
            ));
        }
        let mut fake = FakePdf::default();
        fake.pages[0].chars = chars;

        let boxes = math_boxes_from_chars(&mut fake, 0, 5, 1.5, 1.5);
        assert_eq!(boxes.len(), 1, "{boxes:?}");
        let b = boxes[0];
        assert!(b.y <= 100.0 && b.y + b.height >= 123.0, "{b:?}");

        // raising min_chars above both line sizes filters everything
        let none = math_boxes_from_chars(&mut fake, 0, 11, 1.5, 1.5);
        assert!(none.is_empty());
    }

    // ==================================================================
    // is_math_unicode / is_math_font
    // ==================================================================

    #[test]
    fn greek_is_math() {
        assert!(is_math_unicode('α'));
        assert!(is_math_unicode('β'));
        assert!(is_math_unicode('Σ'));
    }

    #[test]
    fn math_operator_is_math() {
        assert!(is_math_unicode('∀')); // U+2200
        assert!(is_math_unicode('∫')); // U+222B
        assert!(is_math_unicode('∑')); // U+2211
    }

    #[test]
    fn ascii_letter_not_math() {
        assert!(!is_math_unicode('a'));
        assert!(!is_math_unicode('Z'));
        assert!(!is_math_unicode('5'));
    }

    #[test]
    fn math_font_keyword_match() {
        assert!(is_math_font("cmmi10"));
        assert!(is_math_font("STIXMath"));
        assert!(is_math_font("XITS Math"));
    }

    #[test]
    fn body_font_not_math() {
        assert!(!is_math_font("Times New Roman"));
        assert!(!is_math_font("Arial"));
        assert!(!is_math_font("cmr10")); // cmr is roman, not math
    }

    #[test]
    fn mono_font_keyword_match() {
        assert!(is_mono_font("Courier New"));
        assert!(is_mono_font("Consolas"));
        assert!(is_mono_font("DejaVu Sans Mono"));
    }

    #[test]
    fn proportional_font_not_mono() {
        assert!(!is_mono_font("Times New Roman"));
        assert!(!is_mono_font("Helvetica"));
    }

    // ==================================================================
    // ws_replace
    // ==================================================================

    #[test]
    fn ws_replace_simple() {
        let result = ws_replace("Hello   world", "Hello world", "Goodbye");
        assert_eq!(result, Some("Goodbye".into()));
    }

    #[test]
    fn ws_replace_preserves_surrounding() {
        let result = ws_replace("aa hello  world bb", "hello world", "X");
        assert_eq!(result, Some("aa X bb".into()));
    }

    #[test]
    fn ws_replace_not_found() {
        let result = ws_replace("hello world", "goodbye", "X");
        assert!(result.is_none());
    }

    #[test]
    fn ws_replace_empty_needle() {
        assert!(ws_replace("text", "   ", "X").is_none());
    }

    // ==================================================================
    // splice
    // ==================================================================

    #[test]
    fn splice_exact_match() {
        let md = "The formula is x = y";
        let repls = vec![("x = y".into(), "$x = y$".into())];
        assert_eq!(splice(md, &repls), "The formula is $x = y$");
    }

    #[test]
    fn splice_ws_tolerant() {
        let md = "The formula is x   =   y";
        let repls = vec![("x = y".into(), "$x = y$".into())];
        assert_eq!(splice(md, &repls), "The formula is $x = y$");
    }

    #[test]
    fn splice_leftover_appended() {
        let md = "some text";
        let repls = vec![("not found".into(), "replacement".into())];
        let result = splice(md, &repls);
        assert!(result.contains("some text"));
        assert!(result.contains("replacement"));
    }

    #[test]
    fn splice_empty_needle_appends() {
        let md = "base";
        let repls = vec![("".into(), "extra".into())];
        let result = splice(md, &repls);
        assert!(result.contains("base"));
        assert!(result.contains("extra"));
    }

    #[test]
    fn needs_onnx_flags_scanned_pages_in_auto_mode() {
        let scanned_page = FakePage::from_text("tiny", "Helvetica") // < threshold chars
            .with_image(image::DynamicImage::new_rgb8(2, 2));
        let mut scanned = FakePdf::new(vec![scanned_page]);
        let cfg = ConverterConfig::default();
        assert!(needs_onnx(&mut scanned, 0, &cfg));

        let textual_page = FakePage::from_text("word word word word word word", "Helvetica");
        let mut textual = FakePdf::new(vec![textual_page]);
        assert!(!needs_onnx(&mut textual, 0, &cfg));

        // Always overrides everything; Never suppresses everything
        let cfg_always = ConverterConfig {
            routing: RoutingOpts {
                routing_mode: RoutingMode::Always,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(needs_onnx(&mut textual, 0, &cfg_always));
        let cfg_never = ConverterConfig {
            routing: RoutingOpts {
                routing_mode: RoutingMode::Never,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(!needs_onnx(&mut scanned, 0, &cfg_never));
    }

    #[test]
    fn wrap_code_blocks_emits_fence_for_mono_lines() {
        let mut page = FakePage::from_text("", "Helvetica");
        page.chars.clear();
        for (i, ch) in "let x = 42;".chars().enumerate() {
            page.chars.push(SourceChar::new(
                ch,
                50.0 + i as f32 * 8.0,
                300.0,
                7.0,
                11.0,
                "Consolas",
            ));
        }
        let mut fake = FakePdf::new(vec![page]);
        let blocks = wrap_code_blocks(&mut fake, 0);
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].starts_with("```"), "{}", blocks[0]);
        assert!(blocks[0].contains("let x = 42;"));

        // proportional font means no block
        let prop = FakePage::from_text("hello world", "Georgia");
        let mut prop_doc = FakePdf::new(vec![prop]);
        assert!(wrap_code_blocks(&mut prop_doc, 0).is_empty());
    }

    // ==================================================================
    // Math box clustering: merge same-line fragments, keep the rest
    // ==================================================================

    fn math_rect(x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect::new(x, y, w, h)
    }

    #[test]
    fn math_clusters_merge_same_line_empty_gap() {
        let boxes = vec![
            math_rect(10.0, 100.0, 50.0, 12.0),
            math_rect(70.0, 100.0, 50.0, 12.0),
        ];
        let out = cluster_math_boxes(&boxes, &[], 12.0);
        assert_eq!(out.len(), 1, "{out:?}");
        assert_eq!(out[0].members.len(), 2);
        assert!((out[0].bounds.width - 110.0).abs() < 1e-3);
    }

    #[test]
    fn math_clusters_split_on_gap_text() {
        let boxes = vec![
            math_rect(10.0, 100.0, 50.0, 12.0),
            math_rect(70.0, 100.0, 50.0, 12.0),
        ];
        // prose glyph sitting in the gap: merging would absorb + duplicate it
        let chars = vec![SourceChar::new('a', 62.0, 100.0, 6.0, 11.0, "Helvetica")];
        let out = cluster_math_boxes(&boxes, &chars, 12.0);
        assert_eq!(out.len(), 2, "{out:?}");
    }

    #[test]
    fn math_clusters_split_on_band_and_distance() {
        // different bands
        let boxes = vec![
            math_rect(10.0, 100.0, 50.0, 12.0),
            math_rect(70.0, 130.0, 50.0, 12.0),
        ];
        assert_eq!(cluster_math_boxes(&boxes, &[], 12.0).len(), 2);
        // same band but gap (50pt) beyond 3 line heights (36pt)
        let boxes = vec![
            math_rect(10.0, 100.0, 50.0, 12.0),
            math_rect(110.0, 100.0, 50.0, 12.0),
        ];
        assert_eq!(cluster_math_boxes(&boxes, &[], 12.0).len(), 2);
    }

    #[test]
    fn math_clusters_merge_stacked_display_lines() {
        // two display lines, overlapping x, 6pt vertical gap, nothing between
        let boxes = vec![
            math_rect(10.0, 100.0, 120.0, 12.0),
            math_rect(10.0, 118.0, 120.0, 12.0),
        ];
        let out = cluster_math_boxes(&boxes, &[], 12.0);
        assert_eq!(out.len(), 1, "stacked lines must merge");
        assert_eq!(out[0].members.len(), 2);
        assert!((out[0].bounds.height - 30.0).abs() < 1e-3);
    }

    #[test]
    fn math_clusters_split_stack_on_gap_text_or_distance() {
        // prose line between the display lines blocks the merge
        let boxes = vec![
            math_rect(10.0, 100.0, 120.0, 12.0),
            math_rect(10.0, 118.0, 120.0, 12.0),
        ];
        let chars = vec![SourceChar::new('w', 20.0, 112.0, 6.0, 8.0, "Helvetica")];
        assert_eq!(cluster_math_boxes(&boxes, &chars, 12.0).len(), 2);
        // vertical gap (20pt) beyond 1 line height stays separate
        let boxes = vec![
            math_rect(10.0, 100.0, 120.0, 12.0),
            math_rect(10.0, 132.0, 120.0, 12.0),
        ];
        assert_eq!(cluster_math_boxes(&boxes, &[], 12.0).len(), 2);
        // stacked but no horizontal overlap stays separate
        let boxes = vec![
            math_rect(10.0, 100.0, 40.0, 12.0),
            math_rect(100.0, 118.0, 40.0, 12.0),
        ];
        assert_eq!(cluster_math_boxes(&boxes, &[], 12.0).len(), 2);
    }

    // ==================================================================
    // Overlap dedup: rect_subtract + claim priority
    // ==================================================================

    #[test]
    fn rect_subtract_no_overlap_returns_base() {
        let base = Rect::new(0.0, 0.0, 100.0, 100.0);
        let subs = vec![Rect::new(200.0, 200.0, 10.0, 10.0)];
        let out = rect_subtract(base, &subs);
        assert_eq!(out.len(), 1);
        assert!((out[0].x - 0.0).abs() < 1e-6);
        assert!((out[0].width - 100.0).abs() < 1e-6);
        assert!((out[0].height - 100.0).abs() < 1e-6);
    }

    #[test]
    fn rect_subtract_full_cover_is_empty() {
        let base = Rect::new(10.0, 10.0, 50.0, 50.0);
        let subs = vec![Rect::new(0.0, 0.0, 100.0, 100.0)];
        let out = rect_subtract(base, &subs);
        assert!(out.is_empty());
    }

    #[test]
    fn rect_subtract_central_hole_yields_four_pieces() {
        let base = Rect::new(0.0, 0.0, 100.0, 100.0);
        let subs = vec![Rect::new(40.0, 40.0, 20.0, 20.0)];
        let out = rect_subtract(base, &subs);
        assert_eq!(out.len(), 4);
        let area: f32 = out.iter().map(|r| r.width * r.height).sum();
        assert!((area - 9600.0).abs() < 1e-3, "area {area}");
        // No piece overlaps the hole
        for r in &out {
            let overlaps = !(r.x >= 60.0 - 1e-3
                || r.x + r.width <= 40.0 + 1e-3
                || r.y >= 60.0 - 1e-3
                || r.y + r.height <= 40.0 + 1e-3);
            assert!(!overlaps, "piece {:?} overlaps hole", r);
        }
    }

    #[test]
    fn rect_subtract_left_third_strips_to_one_piece() {
        let base = Rect::new(0.0, 0.0, 90.0, 30.0);
        let subs = vec![Rect::new(0.0, 0.0, 30.0, 30.0)];
        let out = rect_subtract(base, &subs);
        assert_eq!(out.len(), 1);
        assert!((out[0].x - 30.0).abs() < 1e-6);
        assert!((out[0].width - 60.0).abs() < 1e-6);
        assert!((out[0].height - 30.0).abs() < 1e-6);
    }

    #[test]
    fn rect_subtract_two_subs_preserves_area() {
        // Base 100x100; sub A = full-height left quarter; sub B = 20x20
        // hole in the remaining 3/4. Area must be 10000 - 2500 - 400.
        let base = Rect::new(0.0, 0.0, 100.0, 100.0);
        let subs = vec![
            Rect::new(0.0, 0.0, 25.0, 100.0),
            Rect::new(60.0, 40.0, 20.0, 20.0),
        ];
        let out = rect_subtract(base, &subs);
        let area: f32 = out.iter().map(|r| r.width * r.height).sum();
        assert!((area - 7100.0).abs() < 1e-3, "area {area}");
        // Pieces are pairwise disjoint
        for i in 0..out.len() {
            for j in (i + 1)..out.len() {
                let (a, b) = (&out[i], &out[j]);
                let disjoint = a.x >= b.x + b.width - 1e-3
                    || b.x >= a.x + a.width - 1e-3
                    || a.y >= b.y + b.height - 1e-3
                    || b.y >= a.y + a.height - 1e-3;
                assert!(disjoint, "pieces {i} and {j} overlap");
            }
        }
    }

    #[test]
    fn claim_priority_mirrors_routing() {
        assert_eq!(region_claim_priority("isolate_formula"), CLAIM_MATH);
        assert_eq!(region_claim_priority("formula"), CLAIM_MATH);
        assert_eq!(region_claim_priority("equation"), CLAIM_MATH);
        // Caption substring wins over the math/table substrings
        assert_eq!(region_claim_priority("formula_caption"), CLAIM_CAPTION);
        assert_eq!(region_claim_priority("table_caption"), CLAIM_CAPTION);
        assert_eq!(region_claim_priority("table_footnote"), CLAIM_CAPTION);
        assert_eq!(region_claim_priority("table"), CLAIM_TABLE);
        assert_eq!(region_claim_priority("plain text"), CLAIM_TEXT);
        assert_eq!(region_claim_priority("title"), CLAIM_TEXT);
        assert_eq!(region_claim_priority("figure"), CLAIM_NONE);
        assert_eq!(region_claim_priority("image"), CLAIM_NONE);
    }

    // ==================================================================
    // Media trio: embed_base64, side-by-side captions, preserve_layout
    // ==================================================================

    fn render_opts_embed() -> crate::config::RenderOpts {
        crate::config::RenderOpts::default()
            .with_image_mode(crate::config::ImageMode::EmbedBase64)
            .with_max_embed_bytes(1024)
    }

    #[test]
    fn figure_src_link_mode_passes_through() {
        let r = crate::config::RenderOpts::default();
        assert_eq!(r.image_mode, crate::config::ImageMode::Link);
        assert_eq!(r.max_embed_bytes, 4 * 1024 * 1024);
        assert!(!r.preserve_layout);
        assert_eq!(
            figure_src(Path::new("/work"), "assets/p0/img0.png", &r),
            "assets/p0/img0.png"
        );
    }

    #[test]
    fn figure_src_embeds_small_files_and_links_large_ones() {
        use base64::Engine as _;
        let d = temp_dir("embed");
        let tiny = d.join("tiny.png");
        std::fs::write(&tiny, b"\x89PNG-fake-bytes").unwrap();
        let big = d.join("big.png");
        std::fs::write(&big, vec![0u8; 2048]).unwrap();
        let r = render_opts_embed();
        let got = figure_src(&d, "tiny.png", &r);
        assert!(got.starts_with("data:image/png;base64,"), "{got:.40}");
        let payload = got.trim_start_matches("data:image/png;base64,");
        let raw = base64::engine::general_purpose::STANDARD
            .decode(payload)
            .unwrap();
        assert_eq!(raw, b"\x89PNG-fake-bytes");
        // Over the cap stays a link; missing files stay links too.
        assert_eq!(figure_src(&d, "big.png", &r), "big.png");
        assert_eq!(figure_src(&d, "nope.png", &r), "nope.png");
        // MIME sniff follows the extension.
        let jpg = d.join("p.jpg");
        std::fs::write(&jpg, b"fake-jpg").unwrap();
        assert!(figure_src(&d, "p.jpg", &r).starts_with("data:image/jpeg;base64,"));
    }

    fn caption_region(x0: f32, y0: f32, x1: f32, y1: f32) -> crate::rapid_layout::LayoutRegion {
        crate::rapid_layout::LayoutRegion {
            x0,
            y0,
            x1,
            y1,
            label: "figure_caption".to_string(),
            confidence: 0.9,
        }
    }

    // ==================================================================
    // POTATR P2 routing (option A)
    // ==================================================================

    fn potatr_region(x0: f32, y0: f32, x1: f32, y1: f32, label: &str) -> LayoutRegion {
        LayoutRegion {
            x0,
            y0,
            x1,
            y1,
            label: label.into(),
            confidence: 0.9,
        }
    }

    fn potatr_table(bbox: [f32; 4], caption_box: [f32; 4]) -> crate::rapid_potatr::PotatrTable {
        crate::rapid_potatr::PotatrTable {
            html: "<html><table><thead><tr><th>H</th></tr></thead>\
                     <tbody><tr><td>x</td></tr></tbody></table></html>"
                .to_string(),
            caption: "Table 1. Demo".to_string(),
            footer: String::new(),
            caption_parts: vec![crate::rapid_potatr::LinkedText {
                text: "Table 1. Demo".to_string(),
                bbox: caption_box,
                score: 0.99,
                edge_score: 0.99,
            }],
            footer_parts: Vec::new(),
            label: "table".to_string(),
            bbox,
            score: 0.99,
            ..Default::default()
        }
    }

    #[test]
    fn potatr_route_claims_suppresses_and_anchors() {
        // Table + caption regions claimed; a text region elsewhere untouched.
        let sorted = vec![
            potatr_region(100.0, 100.0, 400.0, 300.0, "table"),
            potatr_region(100.0, 60.0, 400.0, 90.0, "table_caption"),
            potatr_region(100.0, 400.0, 400.0, 500.0, "plain text"),
        ];
        let tables = vec![potatr_table(
            [105.0, 105.0, 395.0, 295.0],
            [105.0, 62.0, 395.0, 88.0],
        )];
        let (suppressed, anchors, trailing) = potatr_route_claims(&tables, &sorted, 0.5);
        assert_eq!(suppressed, vec![true, true, false]);
        assert_eq!(anchors[0], vec![0]);
        assert!(anchors[1].is_empty() && anchors[2].is_empty());
        assert!(trailing.is_empty());
    }

    #[test]
    fn potatr_route_claims_trailing_when_no_overlap() {
        // A claim far from every region suppresses nothing and trails.
        let sorted = vec![potatr_region(100.0, 100.0, 400.0, 300.0, "plain text")];
        let tables = vec![potatr_table(
            [600.0, 600.0, 900.0, 800.0],
            [600.0, 560.0, 900.0, 590.0],
        )];
        let (suppressed, anchors, trailing) = potatr_route_claims(&tables, &sorted, 0.5);
        assert_eq!(suppressed, vec![false]);
        assert!(anchors[0].is_empty());
        assert_eq!(trailing, vec![0]);
    }

    #[test]
    fn potatr_table_markdown_joins_caption_table_footer() {
        let config = ConverterConfig::default();
        let mut table = potatr_table([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 5.0]);
        table.footer = "Totals below.".to_string();
        let md = potatr_table_markdown(&config, &table);
        let ci = md.find("Table 1. Demo").expect("caption");
        let fi = md.find("Totals below.").expect("footer");
        assert!(ci < fi, "caption before footer");
        assert!(md.contains('x'), "cell text survives GFM conversion");
    }

    #[test]
    fn potatr_page_tokens_groups_words() {
        // "Hi yo": one line, two words on the gap rule; boxes in render px.
        let chars = vec![
            SourceChar::new('H', 0.0, 0.0, 7.0, 10.0, "H"),
            SourceChar::new('i', 7.5, 0.0, 3.0, 10.0, "H"),
            SourceChar::new('y', 30.0, 0.0, 7.0, 10.0, "H"),
            SourceChar::new('o', 38.0, 0.0, 7.0, 10.0, "H"),
        ];
        let sorted = vec![potatr_region(0.0, 0.0, 100.0, 50.0, "plain text")];
        let owner = vec![Some(0), Some(0), Some(0), Some(0)];
        let tokens = potatr_page_tokens(&chars, &sorted, &owner, 2.0);
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens[0].text, "Hi");
        assert_eq!(tokens[1].text, "yo");
        assert_eq!((tokens[0].block_num, tokens[0].line_num), (0, 0));
        // The 19.5pt gap trips cluster_lines' column-gutter split, so "yo"
        // is its own line (same as the text arm sees it).
        assert_eq!((tokens[1].line_num, tokens[1].span_num), (1, 0));
        // Render pixels (scale 2.0): "Hi" spans x 0..10.5pt → 0..21px.
        assert_eq!(tokens[0].bbox, [0.0, 0.0, 21.0, 20.0]);
    }

    #[test]
    fn nearby_caption_accepts_side_by_side_placement() {
        // Figure box (points) with a caption region directly to its
        // right: vertically co-extensive, small horizontal gap.
        let fig = pdf_oxide::geometry::Rect::new(50.0, 100.0, 200.0, 120.0);
        let cap = caption_region(260.0, 105.0, 400.0, 215.0);
        let chars = vec![
            SourceChar::new('F', 262.0, 110.0, 7.0, 11.0, "H"),
            SourceChar::new('i', 270.0, 110.0, 4.0, 11.0, "H"),
            SourceChar::new('g', 275.0, 110.0, 7.0, 11.0, "H"),
        ];
        let lines = vec![vec![vec![0, 1, 2]]];
        let got = nearby_caption_text(&[cap], &lines, &chars, &fig, 1.0, 33.0);
        assert_eq!(got.as_deref(), Some("Fig"));
    }

    #[test]
    fn nearby_caption_rejects_far_side_text() {
        // Same geometry but the caption sits a full column away: must
        // not steal another figure's caption.
        let fig = pdf_oxide::geometry::Rect::new(50.0, 100.0, 200.0, 120.0);
        let cap = caption_region(400.0, 105.0, 540.0, 215.0);
        let chars = vec![SourceChar::new('F', 402.0, 110.0, 7.0, 11.0, "H")];
        let lines = vec![vec![vec![0]]];
        assert_eq!(
            nearby_caption_text(&[cap], &lines, &chars, &fig, 1.0, 33.0),
            None
        );
    }

    #[test]
    fn visual_order_keeps_columns_intact() {
        // Two columns at the same baseline: visual order must not
        // interleave their glyphs (the reflow path would column-merge).
        let mut page = crate::pdf_source::fake::FakePage {
            md: None,
            ..Default::default()
        };
        let mut push = |ch: char, x: f32| {
            page.chars
                .push(SourceChar::new(ch, x, 700.0, 7.0, 11.0, "H"));
        };
        for (i, ch) in "LEFT".chars().enumerate() {
            push(ch, 50.0 + i as f32 * 8.0);
        }
        for (i, ch) in "RIGHT".chars().enumerate() {
            push(ch, 350.0 + i as f32 * 8.0);
        }
        let mut pdf = FakePdf::new(vec![page]);
        let md = visual_order_page_markdown(&mut pdf, 0).unwrap();
        assert_eq!(md, "LEFT\nRIGHT");
    }

    // ==================================================================
    // Formula regions: refinement against text-layer math boxes
    // ==================================================================

    #[test]
    fn math_boxes_refine_to_the_region_and_are_consumed() {
        // Points. The region box grows by MATH_BOX_MARGIN_PTS on each side
        // and a box qualifies on its center; claimed boxes leave the page
        // list so overlapping regions cannot re-emit them.
        let mut boxes = vec![
            Rect::new(100.0, 200.0, 60.0, 20.0),
            Rect::new(500.0, 600.0, 60.0, 20.0),
        ];
        let region = Rect::new(100.0, 195.0, 120.0, 40.0);
        let refined = refined_math_boxes(&mut boxes, region);
        assert_eq!(refined.len(), 1);
        assert_eq!((refined[0].x, refined[0].y), (100.0, 200.0));
        assert_eq!(boxes.len(), 1);
        assert_eq!((boxes[0].x, boxes[0].y), (500.0, 600.0));
        // Consumed: the same region can no longer claim that box.
        assert!(refined_math_boxes(&mut boxes, region).is_empty());
        assert_eq!(boxes.len(), 1);
    }

    #[test]
    fn math_box_belongs_uses_the_center_and_the_margin() {
        let bbox = Rect::new(100.0, 200.0, 100.0, 40.0);
        // Grown box: x in [94, 206], y in [194, 246].
        let corner = Rect::new(206.0, 246.0, 0.0, 0.0);
        let past_right = Rect::new(206.5, 210.0, 0.0, 0.0);
        let above_top = Rect::new(150.0, 193.0, 0.0, 0.0);
        assert!(math_box_belongs(&corner, bbox, MATH_BOX_MARGIN_PTS));
        assert!(!math_box_belongs(&past_right, bbox, MATH_BOX_MARGIN_PTS));
        assert!(!math_box_belongs(&above_top, bbox, MATH_BOX_MARGIN_PTS));
        // The center decides, not the origin: a wide box starting left of
        // the region still belongs when its center lands inside.
        let wide = Rect::new(60.0, 210.0, 80.0, 10.0);
        assert!(math_box_belongs(&wide, bbox, MATH_BOX_MARGIN_PTS));
    }

    #[test]
    fn formula_region_plausible_gates_by_height_and_area() {
        // 1000 x 1400 render pixels: a quarter of the height is 350 px and
        // 15% of the page area is 210_000 px^2.
        let (page_h_px, page_px) = (1400.0, 1_400_000.0);
        // Both budgets met exactly at the boundary.
        assert!(formula_region_plausible(600.0, 350.0, page_px, page_h_px));
        // One pixel taller than a quarter page.
        assert!(!formula_region_plausible(600.0, 351.0, page_px, page_h_px));
        // Short enough but over the area budget (601 * 350 > 210_000).
        assert!(!formula_region_plausible(601.0, 350.0, page_px, page_h_px));
        // Area fits (100 * 360) yet the box spans more than a quarter page.
        assert!(!formula_region_plausible(100.0, 360.0, page_px, page_h_px));
    }

    #[test]
    fn display_math_member_gates_labels_blobs_and_inline_fragments() {
        let line_height = 20.0;
        let inline_max = 200.0;
        // Display strip: wider than the inline threshold, under three lines.
        let strip = Rect::new(10.0, 10.0, 250.0, 24.0);
        // Label "(4)": too narrow, whatever its height.
        let label = Rect::new(20.0, 10.0, 30.0, 40.0);
        // Merged blob: display wide but taller than three lines.
        let blob = Rect::new(30.0, 10.0, 250.0, 61.0);
        // Inline fragment: narrow and no taller than 1.6 lines.
        let inline = Rect::new(40.0, 10.0, 150.0, 30.0);
        assert!(display_math_member(&strip, line_height, inline_max));
        assert!(!display_math_member(&label, line_height, inline_max));
        assert!(!display_math_member(&blob, line_height, inline_max));
        assert!(!display_math_member(&inline, line_height, inline_max));
        let gated = gated_math_members(&[strip, label, blob, inline], line_height, inline_max);
        assert_eq!(gated.len(), 1);
        assert_eq!((gated[0].x, gated[0].height), (strip.x, strip.height));
    }

    #[test]
    fn page_ocr_assigns_overlapping_regions_without_duplicates() {
        let line = |text: &str, x: f32, y: f32, w: f32, h: f32| OcrLine {
            box_points: [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            text: text.to_string(),
            confidence: 0.9,
        };
        let mut page = PageOcr {
            lines: Some(vec![
                line("first", 10.0, 10.0, 100.0, 20.0),
                line("second", 10.0, 40.0, 100.0, 20.0),
                line("third", 10.0, 60.0, 100.0, 20.0),
            ]),
            claimed: vec![false; 3],
        };
        let upper = LayoutRegion {
            x0: 0.0,
            y0: 0.0,
            x1: 200.0,
            y1: 55.0,
            label: "text".into(),
            confidence: 0.9,
        };
        let lower_overlapping = LayoutRegion {
            x0: 0.0,
            y0: 30.0,
            x1: 200.0,
            y1: 100.0,
            label: "text".into(),
            confidence: 0.9,
        };
        let first: Vec<String> = page
            .take_lines_for_region(&upper)
            .into_iter()
            .map(|l| l.text)
            .collect();
        let second: Vec<String> = page
            .take_lines_for_region(&lower_overlapping)
            .into_iter()
            .map(|l| l.text)
            .collect();
        assert_eq!(first, ["first", "second"]);
        assert_eq!(second, ["third"]);
        // Nothing left for a repeat of the same region.
        assert!(page.take_lines_for_region(&upper).is_empty());
    }

    #[test]
    fn crop_image_with_origin_reports_page_origin_in_pixels() {
        let img = DynamicImage::new_rgb8(200, 200);
        // 144 dpi = 2 px/pt; rect starts at (10, 20) pt.
        let (crop, left, top) =
            crop_image_with_origin(&img, Rect::new(10.0, 20.0, 30.0, 40.0), 144, 0.0).unwrap();
        assert_eq!((left, top), (20.0, 40.0));
        assert_eq!((crop.width(), crop.height()), (60, 80));
    }

    #[test]
    fn layout_region_rect_converts_render_pixels_to_points() {
        // Regression for scanned-page OCR clipping: layout coords are render
        // pixels (300 dpi = 4.1667 px/pt) and must be divided by scale before
        // `crop_image` multiplies them back.
        let region = LayoutRegion {
            x0: 257.1,
            y0: 424.3,
            x1: 2342.9,
            y1: 1757.3,
            label: "text".into(),
            confidence: 0.9,
        };
        let scale = 300.0 / 72.0;
        let rect = layout_region_rect_pts(&region, scale);
        assert!((rect.x - 61.704).abs() < 0.01, "x={}", rect.x);
        assert!((rect.y - 101.832).abs() < 0.01, "y={}", rect.y);
        assert!((rect.width - 500.592).abs() < 0.01, "w={}", rect.width);
        assert!((rect.height - 319.92).abs() < 0.01, "h={}", rect.height);
    }

    #[test]
    fn crop_decode_budget_scales_with_area_and_clamps() {
        assert_eq!(crop_decode_budget(Rect::new(0.0, 0.0, 0.0, 0.0)), 48);
        assert_eq!(crop_decode_budget(Rect::new(0.0, 0.0, 200.0, 100.0)), 192);
        // 153 x 30 pt fragment: 4590 px^2 / 80 = 57.375 -> 57.
        assert_eq!(crop_decode_budget(Rect::new(0.0, 0.0, 153.0, 30.0)), 57);
        assert_eq!(crop_decode_budget(Rect::new(0.0, 0.0, 400.0, 400.0)), 192);
    }
}
