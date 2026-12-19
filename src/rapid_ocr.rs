// RapidOCR — minimal text detection + recognition via PaddleOCR ONNX models.
//
// Models: PP-OCRv6 det (DBNet) + rec (CTC; LR/CRNN case classification is
// not needed at inference). PP-OCRv5 local overrides remain compatible.
// Preprocessing: BGR, resize to multiple-of-32 (det) / height 48 (rec),
// normalize ((x/255 - 0.5)/0.5 for rec, ImageNet mean/std for det)
// Postprocessing: threshold the segmentation map, find contours, CTC decode

use std::path::Path;

use image::DynamicImage;
use ndarray::{Array3, Array4};
use ort::{inputs, session::Session};
use tracing::info;

use crate::error::{BobineError, Result};

// ---------------------------------------------------------------------------
// DB postprocess geometry helpers
// ---------------------------------------------------------------------------

fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Andrew's monotone chain convex hull.
fn convex_hull(mut pts: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    pts.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap()
            .then(a.1.partial_cmp(&b.1).unwrap())
    });
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut lower: Vec<(f32, f32)> = Vec::new();
    for p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 0.0 {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper: Vec<(f32, f32)> = Vec::new();
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 0.0 {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Minimum-area enclosing rectangle of the hull via rotating calipers.
/// Returns corners ordered clockwise from top-left plus (width, height).
fn min_area_rect(hull: &[(f32, f32)]) -> Option<([[f32; 2]; 4], f32, f32)> {
    if hull.len() < 3 {
        return None;
    }
    let mut best_area = f32::INFINITY;
    let mut best: Option<([[f32; 2]; 4], f32, f32)> = None;
    for i in 0..hull.len() {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % hull.len()];
        let len = dist([p0.0, p0.1], [p1.0, p1.1]);
        if len < 1e-6 {
            continue;
        }
        let dx = (p1.0 - p0.0) / len;
        let dy = (p1.1 - p0.1) / len;
        let (mut min_u, mut max_u, mut min_v, mut max_v) =
            (f32::MAX, f32::NEG_INFINITY, f32::MAX, f32::NEG_INFINITY);
        for p in hull {
            let u = p.0 * dx + p.1 * dy;
            let v = -p.0 * dy + p.1 * dx;
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let area = (max_u - min_u) * (max_v - min_v);
        if area < best_area {
            best_area = area;
            // Corner positions in rotated frame.
            let cs = [
                [min_u, min_v],
                [max_u, min_v],
                [max_u, max_v],
                [min_u, max_v],
            ];
            let mut corners = [[0.0f32; 2]; 4];
            for (c, s) in corners.iter_mut().zip(cs.iter()) {
                c[0] = s[0] * dx - s[1] * dy;
                c[1] = s[0] * dy + s[1] * dx;
            }
            best = Some((order_clockwise(corners), max_u - min_u, max_v - min_v));
        }
    }
    best
}

/// Order 4 corners as [TL, TR, BR, BL] (clockwise from top-left),
/// mirroring cv2 minAreaRect's boxPoints convention used by RapidOCR.
fn order_clockwise(mut pts: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    pts.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap()
            .then(a[1].partial_cmp(&b[1]).unwrap())
    });
    let (l0, l1) = (pts[0], pts[1]); // two leftmost
    let (r0, r1) = (pts[2], pts[3]); // two rightmost
    let tl_bl = if l0[1] <= l1[1] { (l0, l1) } else { (l1, l0) };
    let tr_br = if r0[1] <= r1[1] { (r0, r1) } else { (r1, r0) };
    [tl_bl.0, tr_br.0, tr_br.1, tl_bl.1]
}

/// Offset each edge of an axis-aligned-in-own-frame rectangle outward by `delta`.
fn expand_rect(corners: [[f32; 2]; 4], delta: f32) -> [[f32; 2]; 4] {
    // Unit vectors along top and left edges from TL (=corners[0]).
    let w = dist(corners[0], corners[1]);
    let h = dist(corners[3], corners[0]);
    if w < 1e-6 || h < 1e-6 {
        return corners;
    }
    let ux = [
        (corners[1][0] - corners[0][0]) / w,
        (corners[1][1] - corners[0][1]) / w,
    ];
    let uy = [
        (corners[3][0] - corners[0][0]) / h,
        (corners[3][1] - corners[0][1]) / h,
    ];
    [
        [
            corners[0][0] + (-ux[0] - uy[0]) * delta,
            corners[0][1] + (-ux[1] - uy[1]) * delta,
        ], // TL
        [
            corners[1][0] + (ux[0] - uy[0]) * delta,
            corners[1][1] + (ux[1] - uy[1]) * delta,
        ], // TR
        [
            corners[2][0] + (ux[0] + uy[0]) * delta,
            corners[2][1] + (ux[1] + uy[1]) * delta,
        ], // BR
        [
            corners[3][0] + (-ux[0] + uy[0]) * delta,
            corners[3][1] + (-ux[1] + uy[1]) * delta,
        ], // BL
    ]
}

/// Bilinear sample of an Rgb8 buffer at float coordinates.
fn bilinear_sample(img: &image::RgbImage, x: f32, y: f32) -> image::Rgb<u8> {
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let px = |xx: u32, yy: u32| {
        img.get_pixel(xx.min(img.width() - 1), yy.min(img.height() - 1))
            .0
    };
    let p00 = px(x0, y0);
    let p10 = px(x0 + 1, y0);
    let p01 = px(x0, y0 + 1);
    let p11 = px(x0 + 1, y0 + 1);
    let mut out = [0u8; 3];
    for c in 0..3 {
        let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
        let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
        out[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
    }
    image::Rgb(out)
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const DET_LIMIT_SIDE_LEN: u32 = 960;
const DET_MEAN: [f32; 3] = [0.485, 0.456, 0.406]; // ImageNet-style (BGR order)
const DET_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// PP-OCRv6 small/medium DBPostProcess defaults (tiny uses box_thresh 0.4;
/// tiny is not an exposed tier yet).
const DET_THRESH: f32 = 0.2;
const DET_BOX_THRESH: f32 = 0.45;
/// DB postprocess: min side of the mini-box before unclip.
const DET_MIN_SIZE: f32 = 3.0;
/// DB polygon offset ratio (PP-OCRv6 yml).
const DET_UNCLIP_RATIO: f32 = 1.4;
/// Upper bound on emitted detection boxes (PP-OCRv6 yml max_candidates).
const DET_MAX_CANDIDATES: usize = 3000;
/// Rotations below this angle are treated as axis-aligned when cropping.
const CROP_ROTATION_TOLERANCE: f32 = 0.05; // ≈ 2.9°
const REC_IMG_H: u32 = 48;
const REC_IMG_C: u32 = 3;
/// Max recognition lines per session run. Batching turns N per-line runs
/// into ceil(N / REC_BATCH) runs with zero-padded width — exactly what
/// PaddleOCR's own batch inference feeds the model.
const REC_BATCH: usize = 32;

/// One line crop preprocessed for the rec model: `[3, 48, w]` normalized
/// array (height → 48, aspect kept). `None` for degenerate crops — this is
/// the size gate formerly inline in `recognize_text`.
fn rec_input(crop: &DynamicImage) -> Option<Array3<f32>> {
    let (h, w) = (crop.height(), crop.width());
    if h < 4 || w < 4 {
        return None;
    }
    let new_h = REC_IMG_H;
    let ratio = new_h as f32 / h as f32;
    let new_w = (w as f32 * ratio).round() as u32;
    let resized =
        image::imageops::resize(crop, new_w, new_h, image::imageops::FilterType::Triangle);
    let mut rgb = image::RgbImage::new(new_w, new_h);
    for y in 0..new_h {
        for x in 0..new_w {
            let p = resized.get_pixel(x, y);
            rgb.put_pixel(x, y, image::Rgb([p.0[0], p.0[1], p.0[2]]));
        }
    }
    // Normalize: (x/255 - 0.5) / 0.5 (PaddleOCR rec spec: [-1, 1]), BGR
    // channel order per PP-OCRv6 `inference.yml` (`DecodeImage: BGR`).
    // A missing /0.5 halves the dynamic range and the rec model
    // degrades to near-gibberish (P-D benchmark finding).
    let mut arr = Array3::<f32>::zeros((REC_IMG_C as usize, new_h as usize, new_w as usize));
    for y in 0..new_h as usize {
        for x in 0..new_w as usize {
            let p = rgb.get_pixel(x as u32, y as u32);
            arr[[0, y, x]] = (p.0[2] as f32 / 255.0 - 0.5) / 0.5;
            arr[[1, y, x]] = (p.0[1] as f32 / 255.0 - 0.5) / 0.5;
            arr[[2, y, x]] = (p.0[0] as f32 / 255.0 - 0.5) / 0.5;
        }
    }
    Some(arr)
}

/// Recognition batch size for the given provider list: 1 (exact
/// per-line path) on CPU-only sessions, `REC_BATCH` anywhere an
/// accelerator may serve the rec session. Pure: unit-tested.
fn rec_batch_size(providers: &[String]) -> usize {
    let cpu_only = providers.iter().all(|p| {
        let l = p.to_lowercase();
        l == "cpu" || l == "cpuexecutionprovider"
    });
    if cpu_only { 1 } else { REC_BATCH }
}

/// Pad a set of `[3, 48, w]` rec inputs into one `[B, 3, 48, Wmax]` batch
/// tensor (zeros beyond each row's width). Single-item batches get
/// `Wmax == own width`, i.e. byte-identical input to the old per-line path.
fn pad_rec_batch(items: &[Array3<f32>]) -> Array4<f32> {
    let wmax = items
        .iter()
        .map(|a| a.shape()[2])
        .max()
        .unwrap_or(32)
        .max(32);
    let mut arr = Array4::<f32>::zeros((items.len(), REC_IMG_C as usize, REC_IMG_H as usize, wmax));
    for (r, a) in items.iter().enumerate() {
        let w = a.shape()[2];
        arr.slice_mut(ndarray::s![r, .., .., 0..w]).assign(a);
    }
    arr
}

/// Greedy CTC decode of one logit row `[T, C]` → `(text, avg_conf)`.
/// `None` when nothing decodable. Pure function so the decode policy is
/// unit-testable without a model; `characters` must already be charset-
/// aligned (blank at index 0).
fn ctc_greedy_decode(
    row: ndarray::ArrayView2<'_, f32>,
    characters: &[String],
) -> Option<(String, f32)> {
    let (timesteps, num_classes) = (row.shape()[0], row.shape()[1]);
    let mut prev = num_classes; // blank
    let mut text = String::new();
    let mut total_conf = 0.0f32;
    let mut count = 0u32;
    for t in 0..timesteps {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for c in 0..num_classes {
            let v = row[[t, c]];
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }
        if best_idx != prev && best_idx < characters.len() {
            let ch = &characters[best_idx];
            if ch != " " || !text.ends_with(' ') {
                text.push_str(ch);
            }
            total_conf += best_val;
            count += 1;
        }
        prev = best_idx;
    }
    if text.trim().is_empty() {
        return None;
    }
    let avg_conf = if count > 0 {
        total_conf / count as f32
    } else {
        0.0
    };
    Some((text.trim().to_string(), avg_conf))
}

/// Sort detected lines into reading order: cluster lines into visual rows by
/// y-center (tolerance half a line height), rows top-to-bottom, and lines
/// within a row left-to-right by their left x.
fn sort_lines_reading_order(lines: &mut Vec<OcrLine>) {
    if lines.len() < 2 {
        return;
    }
    let metrics = |l: &OcrLine| {
        let min_x = l.box_points.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
        let min_y = l.box_points.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let max_y = l
            .box_points
            .iter()
            .map(|p| p[1])
            .fold(f32::NEG_INFINITY, f32::max);
        let cy = 0.5 * (min_y + max_y);
        let h = (max_y - min_y).abs().max(1.0);
        (min_x, cy, h)
    };
    let m: Vec<(f32, f32, f32)> = lines.iter().map(metrics).collect();
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by(|&a, &b| {
        m[a].1
            .partial_cmp(&m[b].1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // Greedy row assignment: a line joins an existing row when its y-center
    // is within half the smaller line height.
    let mut rows: Vec<(f32, f32, Vec<usize>)> = Vec::new(); // (cy, h, indices)
    for &i in &order {
        let (_, cy, h) = m[i];
        let reuse = rows
            .iter()
            .rposition(|(rcy, rh, _)| (cy - rcy).abs() <= 0.5 * rh.min(h));
        match reuse {
            Some(rid) => rows[rid].2.push(i),
            None => rows.push((cy, h, vec![i])),
        }
    }
    // Rows are top-to-bottom; within each row sort by left x.
    let mut slots: Vec<Option<OcrLine>> = lines.drain(..).map(Some).collect();
    let mut out: Vec<OcrLine> = Vec::with_capacity(slots.len());
    for (_, _, mut row) in rows {
        row.sort_by(|&a, &b| {
            m[a].0
                .partial_cmp(&m[b].0)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for i in row {
            if let Some(line) = slots[i].take() {
                out.push(line);
            }
        }
    }
    *lines = out;
}

/// A detected text region.
#[derive(Debug, Clone)]
pub struct OcrLine {
    /// Box as [x0, y0, x1, y1, x2, y2, x3, y3] (4 corners, clockwise from top-left)
    pub box_points: [[f32; 2]; 4],
    pub text: String,
    pub confidence: f32,
}

/// Minimal RapidOCR engine (text detection + recognition).
pub struct RapidOcr {
    det_session: Session,
    rec_session: Session,
    /// Character list for CTC decoding (defaults to English charset)
    characters: Vec<String>,
    /// Whether `characters` has been aligned to the model's class count.
    charset_aligned: bool,
    /// Recognition lines per session run. Batching pays off where kernel
    /// launch overhead dominates (accelerators); on CPU the padding FLOPs
    /// tax exceeds the savings, so CPU-only sessions use 1 — which is
    /// exactly the historical per-line path (no padding possible).
    rec_batch: usize,
}

/// CTC charset fallback when the rec model has no `character` metadata.
///
/// Only English/Latin is embedded; other languages rely on the model's
/// metadata (RapidAI ONNX exports embed their dict) and otherwise degrade
/// to ASCII with a warning at load time.
fn fallback_charset(lang: &str) -> Vec<String> {
    match lang.to_lowercase().as_str() {
        "en" | "latin" | "" => (b' '..=b'~').map(|b| String::from(b as char)).collect(),
        other => {
            tracing::warn!(
                lang = other,
                "no embedded charset for this language; \
                 relying on rec-model metadata (falling back to ASCII if absent)"
            );
            (b' '..=b'~').map(|b| String::from(b as char)).collect()
        }
    }
}

/// Crop a (possibly rotated) quad from the image; near-axis boxes take
/// the cheap axis-aligned path.
fn crop_quad(img: &DynamicImage, bbox: &[[f32; 2]; 4]) -> Option<DynamicImage> {
    let w = dist(bbox[0], bbox[1]);
    let h = dist(bbox[1], bbox[2]);
    if w < 4.0 || h < 4.0 {
        return None;
    }

    // Top-edge angle; near-axis boxes take the cheap path.
    let angle = (bbox[1][1] - bbox[0][1]).atan2(bbox[1][0] - bbox[0][0]);
    if angle.abs() < CROP_ROTATION_TOLERANCE {
        let x0 = bbox.iter().map(|p| p[0]).fold(f32::MAX, f32::min).max(0.0) as u32;
        let y0 = bbox.iter().map(|p| p[1]).fold(f32::MAX, f32::min).max(0.0) as u32;
        let x1 = bbox
            .iter()
            .map(|p| p[0])
            .fold(0.0, f32::max)
            .min(img.width() as f32) as u32;
        let y1 = bbox
            .iter()
            .map(|p| p[1])
            .fold(0.0, f32::max)
            .min(img.height() as f32) as u32;
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        return Some(img.crop_imm(x0, y0, x1 - x0, y1 - y0));
    }

    // Rotated box: inverse-map each upright pixel into the source quad.
    let rgb = img.to_rgb8();
    let (iw, ih) = (rgb.width() as i32, rgb.height() as i32);
    let (w, h) = (w.round().max(4.0) as u32, h.round().max(4.0) as u32);
    let ex = ((angle.cos()), (angle.sin())); // unit vector TL→TR
    let ey = (-angle.sin(), angle.cos()); // unit vector TL→BL
    let mut out = image::RgbImage::new(w, h);
    for v in 0..h {
        for u in 0..w {
            let sx = bbox[0][0] + ex.0 * u as f32 + ey.0 * v as f32;
            let sy = bbox[0][1] + ex.1 * u as f32 + ey.1 * v as f32;
            if sx < 0.0 || sy < 0.0 || sx >= (iw - 1) as f32 || sy >= (ih - 1) as f32 {
                out.put_pixel(u, v, image::Rgb([255, 255, 255]));
                continue;
            }
            out.put_pixel(u, v, bilinear_sample(&rgb, sx, sy));
        }
    }
    Some(DynamicImage::ImageRgb8(out))
}

impl RapidOcr {
    pub fn load(
        det_model: &Path,
        rec_model: &Path,
        dict_path: Option<&Path>,
        ocr_lang: &str,
        providers: &[String],
    ) -> Result<Self> {
        info!("Loading RapidOCR det from {}", det_model.display());
        let det_session = crate::engine::session_builder(providers)?
            .commit_from_file(det_model)
            .map_err(|e| BobineError::Ort(e.to_string()))?;

        info!("Loading RapidOCR rec from {}", rec_model.display());
        let rec_session = crate::engine::session_builder(providers)?
            .commit_from_file(rec_model)
            .map_err(|e| BobineError::Ort(e.to_string()))?;

        // Charset: explicit dict file first (PP-OCRv6 ONNX exports carry no
        // charset metadata; the mirror ships one character per line), then
        // model metadata, then language fallback. Small/medium dicts have
        // 18,708 lines and align to 18,710 classes via the blank+space rule
        // in `align_charset`; tiny uses a separate 6,904-line dict.
        let characters: Vec<String> = dict_path
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|c| c.lines().map(|s| s.to_string()).collect())
            .or_else(|| {
                rec_session
                    .metadata()
                    .ok()
                    .and_then(|m| m.custom("character"))
                    .map(|c| c.lines().map(|s| s.to_string()).collect())
            })
            .unwrap_or_else(|| fallback_charset(ocr_lang));

        info!(num_chars = characters.len(), "RapidOCR ready");

        Ok(Self {
            det_session,
            rec_session,
            characters,
            charset_aligned: false,
            rec_batch: rec_batch_size(providers),
        })
    }

    /// Run OCR on an image → text lines with bounding boxes.
    pub fn detect_and_recognize(&mut self, img: &DynamicImage) -> Result<Vec<OcrLine>> {
        // 1. Text detection
        let boxes = self.detect_text(img)?;
        if boxes.is_empty() {
            return Ok(vec![]);
        }

        // 2. Text recognition, batched: one session run per REC_BATCH
        // lines instead of one per line (identical per-row decode).
        let (job_idx, job_crops): (Vec<usize>, Vec<DynamicImage>) = boxes
            .iter()
            .enumerate()
            .filter_map(|(i, b)| self.crop_box(img, b).map(|c| (i, c)))
            .unzip();
        let results = self.batch_recognize(&job_crops)?;
        let mut lines: Vec<OcrLine> = Vec::new();
        for (k, r) in results.into_iter().enumerate() {
            if let Some((text, conf)) = r {
                lines.push(OcrLine {
                    box_points: boxes[job_idx[k]],
                    text,
                    confidence: conf,
                });
            }
        }

        // Sort by reading order (rows top-to-bottom, x left-to-right within a
        // row). Grouping by y-center keeps slightly-skewed words of one line
        // together; sorting raw min-y scrambled e.g. large title words.
        sort_lines_reading_order(&mut lines);

        Ok(lines)
    }

    // ------------------------------------------------------------------
    // Text detection
    // ------------------------------------------------------------------

    fn detect_text(&mut self, img: &DynamicImage) -> Result<Vec<[[f32; 2]; 4]>> {
        let (h, w) = (img.height(), img.width());

        // Resize to multiple of 32, limit long side
        let ratio = DET_LIMIT_SIDE_LEN as f32 / w.max(h) as f32;
        let new_w = ((w as f32 * ratio) as u32 / 32 * 32).max(32);
        let new_h = ((h as f32 * ratio) as u32 / 32 * 32).max(32);

        let resized =
            image::imageops::resize(img, new_w, new_h, image::imageops::FilterType::Triangle);

        // Normalize: (x/255 - mean) / std, CHW, BGR per PP-OCRv6 yml.
        let mut arr = Array4::<f32>::zeros((1, 3, new_h as usize, new_w as usize));
        for y in 0..new_h as usize {
            for x in 0..new_w as usize {
                let p = resized.get_pixel(x as u32, y as u32);
                arr[[0, 0, y, x]] = (p.0[2] as f32 / 255.0 - DET_MEAN[0]) / DET_STD[0];
                arr[[0, 1, y, x]] = (p.0[1] as f32 / 255.0 - DET_MEAN[1]) / DET_STD[1];
                arr[[0, 2, y, x]] = (p.0[0] as f32 / 255.0 - DET_MEAN[2]) / DET_STD[2];
            }
        }

        let input = ort::value::Tensor::from_array(arr)
            .map_err(|e| BobineError::Ort(format!("det input: {e}")))?;
        let outputs = self
            .det_session
            .run(inputs!["x" => input])
            .map_err(|e| BobineError::Ort(format!("det run: {e}")))?;

        // Output: [1, 1, H, W] probability map. Paddle exports name the
        // single output differently across generations (sigmoid_0.tmp_0,
        // fetch_name_0, ...) — same robust rule as the rec side: first
        // output whose name starts with "sigmoid", else the first output.
        let prob_view = outputs
            .iter()
            .find(|(k, _)| k.starts_with("sigmoid"))
            .or_else(|| outputs.iter().next())
            .map(|(_, v)| v)
            .ok_or_else(|| BobineError::Ort("det model has no outputs".into()))?;
        let prob = prob_view
            .try_extract_array::<f32>()
            .map_err(|e| BobineError::Ort(format!("det output: {e}")))?;

        let prob_h = prob.shape()[2];
        let prob_w = prob.shape()[3];

        // Build binary mask and find boxes
        let boxes = Self::extract_boxes_from_prob(&prob, prob_h, prob_w, new_w, new_h, w, h);

        Ok(boxes)
    }

    /// DB-style box extraction: threshold → connected components →
    /// convex hull → min-area rect (rotating calipers) → probability score →
    /// polygon unclip. Handles rotated text, unlike plain bounding boxes.
    fn extract_boxes_from_prob(
        prob: &ndarray::ArrayViewD<f32>,
        ph: usize,
        pw: usize,
        rw: u32,
        rh: u32,
        ow: u32,
        oh: u32,
    ) -> Vec<[[f32; 2]; 4]> {
        let scale_x = ow as f32 / rw as f32;
        let scale_y = oh as f32 / rh as f32;

        let mut visited = vec![vec![false; pw]; ph];
        let mut boxes: Vec<[[f32; 2]; 4]> = vec![];

        let at = |x: usize, y: usize| prob[[0, 0, y, x]];

        for cy in 0..ph {
            for cx in 0..pw {
                if visited[cy][cx] || at(cx, cy) <= DET_THRESH {
                    continue;
                }

                // Flood fill: collect component pixels + probability mass.
                let mut pixels: Vec<(u32, u32)> = Vec::new();
                let mut prob_sum = 0.0f32;
                let mut stack = vec![(cx as u32, cy as u32)];
                visited[cy][cx] = true;
                while let Some((x, y)) = stack.pop() {
                    pixels.push((x, y));
                    prob_sum += at(x as usize, y as usize);
                    for (nx, ny) in [
                        (x.wrapping_sub(1), y),
                        (x + 1, y),
                        (x, y.wrapping_sub(1)),
                        (x, y + 1),
                    ] {
                        if nx < pw as u32
                            && ny < ph as u32
                            && !visited[ny as usize][nx as usize]
                            && at(nx as usize, ny as usize) > DET_THRESH
                        {
                            visited[ny as usize][nx as usize] = true;
                            stack.push((nx, ny));
                        }
                    }
                }

                if pixels.len() < 50 {
                    continue; // noise
                }

                // Mean probability inside the region (box_score_fast analog).
                let score = prob_sum / pixels.len() as f32;
                if score < DET_BOX_THRESH {
                    continue;
                }

                let hull =
                    convex_hull(pixels.iter().map(|(x, y)| (*x as f32, *y as f32)).collect());
                let Some((corners, bw, bh)) = min_area_rect(&hull) else {
                    continue;
                };
                if bw.min(bh) < DET_MIN_SIZE {
                    continue;
                }

                // DB unclip: offset each edge outward by δ = area·r/perimeter.
                let delta = (bw * bh) * DET_UNCLIP_RATIO / (2.0 * (bw + bh));
                if (bw + 2.0 * delta).min(bh + 2.0 * delta) < DET_MIN_SIZE + 2.0 {
                    continue;
                }
                let expanded = expand_rect(corners, delta);

                // Scale back to original image coordinates (round + clamp).
                let mut out = [[0.0f32; 2]; 4];
                for (o, p) in out.iter_mut().zip(expanded.iter()) {
                    o[0] = ((p[0] * scale_x).round()).clamp(0.0, ow as f32);
                    o[1] = ((p[1] * scale_y).round()).clamp(0.0, oh as f32);
                }
                if boxes.len() < DET_MAX_CANDIDATES {
                    boxes.push(out);
                }
            }
        }

        boxes
    }

    // ------------------------------------------------------------------
    // Box cropping (rotation-aware)
    // ------------------------------------------------------------------

    fn crop_box(&self, img: &DynamicImage, bbox: &[[f32; 2]; 4]) -> Option<DynamicImage> {
        crop_quad(img, bbox)
    }

    // ------------------------------------------------------------------
    // Text recognition
    // ------------------------------------------------------------------

    /// Align the decode charset with the model's output classes once.
    /// PaddleOCR exports vary in whether the metadata charset includes the
    /// leading blank class and/or trailing space class. Takes the fields
    /// explicitly (rather than `&mut self`) so it can run while a session
    /// output borrow is live.
    fn align_charset(characters: &mut Vec<String>, aligned: &mut bool, num_classes: usize) {
        if *aligned {
            return;
        }
        let l = characters.len();
        if num_classes == l + 2 {
            characters.insert(0, String::new()); // blank
            characters.push(" ".to_string()); // space
        } else if num_classes == l + 1 {
            characters.insert(0, String::new()); // blank
        }
        *aligned = true;
    }

    /// Recognize a batch of line crops → per-crop results aligned with the
    /// input order. One session run per `rec_batch` chunk (32 on
    /// accelerators, 1 on CPU where batching is exactly the old path);
    /// the per-row greedy decode is unchanged.
    fn batch_recognize(&mut self, crops: &[DynamicImage]) -> Result<Vec<Option<(String, f32)>>> {
        let mut out: Vec<Option<(String, f32)>> = vec![None; crops.len()];
        let prepped: Vec<Option<Array3<f32>>> = crops.iter().map(rec_input).collect();
        let mut valid: Vec<usize> = prepped
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.as_ref().map(|_| i))
            .collect();
        // Bucket by width so padding inside each chunk is minimal: padded
        // context participates in attention, so less padding means closer
        // to single-line output. Index mapping keeps results aligned; the
        // caller restores reading order afterwards.
        valid.sort_by_key(|&i| prepped[i].as_ref().map(|a| a.shape()[2]).unwrap_or(0));
        for chunk in valid.chunks(self.rec_batch) {
            // Cloned into the padded batch (one memcpy per row — noise
            // next to a session run).
            let items: Vec<Array3<f32>> =
                chunk.iter().map(|&i| prepped[i].clone().unwrap()).collect();
            let input = ort::value::Tensor::from_array(pad_rec_batch(&items))
                .map_err(|e| BobineError::Ort(format!("rec input: {e}")))?;
            let outputs = self
                .rec_session
                .run(inputs!["x" => input])
                .map_err(|e| BobineError::Ort(format!("rec run: {e}")))?;
            // Output: [B, T, num_classes] CTC output (softmax probabilities
            // in PP-OCRv6; v5 exports were log-probabilities, argmax is the
            // same). Paddle2ONNX names the output differently across export
            // versions: PP-OCRv6 uses single output `fetch_name_0`, older
            // exports use `softmax_0.tmp_0` etc. Pick the first
            // `softmax*` output, else the first output, and align the
            // charset from the actual class count.
            let logits_view = outputs
                .iter()
                .find(|(k, _)| k.starts_with("softmax"))
                .or_else(|| outputs.iter().next())
                .map(|(_, v)| v)
                .ok_or_else(|| BobineError::Ort("rec model has no outputs".into()))?;
            let logits = logits_view
                .try_extract_array::<f32>()
                .map_err(|e| BobineError::Ort(format!("rec output: {e}")))?;
            // Greedy CTC decode. PaddleOCR exports vary in whether the
            // metadata charset includes the leading blank class and/or
            // trailing space class - align once using the actual output
            // class count.
            let num_classes = logits.shape()[2];
            Self::align_charset(&mut self.characters, &mut self.charset_aligned, num_classes);
            for (r, &i) in chunk.iter().enumerate() {
                out[i] = ctc_greedy_decode(logits.slice(ndarray::s![r, .., ..]), &self.characters);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array4;

    fn run_extract(prob: Array4<f32>, ph: usize, pw: usize) -> Vec<[[f32; 2]; 4]> {
        let view = prob.view().into_dyn();
        extract_boxes_from_prob_for_test(&view, ph, pw, pw as u32, ph as u32, pw as u32, ph as u32)
    }

    // Thin wrapper so tests can call the associated fn without a session.
    fn extract_boxes_from_prob_for_test(
        prob: &ndarray::ArrayViewD<f32>,
        ph: usize,
        pw: usize,
        rw: u32,
        rh: u32,
        ow: u32,
        oh: u32,
    ) -> Vec<[[f32; 2]; 4]> {
        RapidOcr::extract_boxes_from_prob(prob, ph, pw, rw, rh, ow, oh)
    }

    #[test]
    fn test_axis_aligned_blob() {
        let (ph, pw) = (64usize, 64usize);
        let mut prob = Array4::<f32>::zeros((1, 1, ph, pw));
        for y in 10..30 {
            for x in 8..40 {
                prob[[0, 0, y, x]] = 0.9;
            }
        }
        let boxes = run_extract(prob, ph, pw);
        assert_eq!(boxes.len(), 1);
        let b = boxes[0];
        // Unclip legitimately expands beyond the blob; the box must *contain*
        // it (with a small tolerance) rather than hug its bounds.
        assert!(b[0][0] <= 9.0, "x0={}", b[0][0]);
        assert!(b[0][1] <= 11.0, "y0={}", b[0][1]);
        assert!(b[2][0] >= 38.5, "x2={} (unclip expands)", b[2][0]);
        assert!(b[2][1] >= 29.5, "y2={}", b[2][1]);
    }

    #[test]
    fn test_rotated_blob_detected_with_angle() {
        let (ph, pw) = (80usize, 80usize);
        let mut prob = Array4::<f32>::zeros((1, 1, ph, pw));
        let theta = 15.0f32.to_radians();
        let (cx, cy) = (40.0f32, 40.0f32);
        for y in 0..ph {
            for x in 0..pw {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                // rotate point into rect frame
                let ru = dx * theta.cos() + dy * theta.sin();
                let rv = -dx * theta.sin() + dy * theta.cos();
                if ru.abs() < 20.0 && rv.abs() < 4.0 {
                    prob[[0, 0, y, x]] = 0.95;
                }
            }
        }
        let boxes = run_extract(prob, ph, pw);
        assert_eq!(boxes.len(), 1);
        let b = boxes[0];
        // top edge angle should be ≈ 15°
        let angle = ((b[1][1] - b[0][1]).atan2(b[1][0] - b[0][0])).to_degrees();
        assert!(angle.abs() > 10.0 && angle.abs() < 20.0, "angle={}", angle);
        // width along rotated axis ≈ 40+ before unclip expansion
        let w = dist(b[0], b[1]);
        assert!(w > 38.0, "w={}", w);
    }

    #[test]
    fn test_low_probability_filtered() {
        let (ph, pw) = (64usize, 64usize);
        let mut prob = Array4::<f32>::zeros((1, 1, ph, pw));
        for y in 10..30 {
            for x in 8..40 {
                prob[[0, 0, y, x]] = 0.35; // above thresh, below box_thresh
            }
        }
        assert!(run_extract(prob, ph, pw).is_empty());
    }

    #[test]
    fn test_tiny_component_filtered() {
        let (ph, pw) = (64usize, 64usize);
        let mut prob = Array4::<f32>::zeros((1, 1, ph, pw));
        for y in 30..34 {
            for x in 30..34 {
                prob[[0, 0, y, x]] = 0.9; // 16 px < 50 px noise floor
            }
        }
        assert!(run_extract(prob, ph, pw).is_empty());
    }

    #[test]
    fn test_order_clockwise() {
        let pts = [
            [10.0, 12.0],
            [30.0, 10.0],
            [32.0, 30.0],
            [12.0, 32.0], // jumbled quad
        ];
        let ordered = order_clockwise(pts);
        assert_eq!(ordered[0], [10.0, 12.0]); // TL
        assert_eq!(ordered[1], [30.0, 10.0]); // TR
        assert_eq!(ordered[2], [32.0, 30.0]); // BR
        assert_eq!(ordered[3], [12.0, 32.0]); // BL
    }

    #[test]
    fn test_expand_rect_grows_uniformly() {
        let rect = [[10.0, 10.0], [30.0, 10.0], [30.0, 20.0], [10.0, 20.0]];
        let e = expand_rect(rect, 3.0);
        assert!((e[0][0] - 7.0).abs() < 1e-4 && (e[0][1] - 7.0).abs() < 1e-4);
        assert!((e[2][0] - 33.0).abs() < 1e-4 && (e[2][1] - 23.0).abs() < 1e-4);
    }

    #[test]
    fn test_convex_hull_square() {
        let mut pts: Vec<(f32, f32)> = Vec::new();
        for y in 0..10 {
            for x in 0..10 {
                pts.push((x as f32, y as f32));
            }
        }
        let hull = convex_hull(pts);
        assert_eq!(hull.len(), 4);
        // all four square corners present
        for c in [(0.0, 0.0), (9.0, 0.0), (9.0, 9.0), (0.0, 9.0)] {
            assert!(hull.contains(&c), "{:?} not in {:?}", c, hull);
        }
    }

    #[test]
    fn test_rotation_aware_crop() {
        // 100x100 image with a white diagonal stripe on black; rotate-crop an
        // angled box aligned to the stripe and expect mostly-white output.
        let mut img = image::RgbImage::from_pixel(100, 100, image::Rgb([0, 0, 0]));
        let theta = 20.0f32.to_radians();
        let cx = 50.0f32;
        for y in 0..100u32 {
            for x in 0..100u32 {
                let dx = x as f32 - cx;
                let dy = y as f32 - cx;
                let rv = -dx * theta.sin() + dy * theta.cos();
                if rv.abs() < 5.0 {
                    img.put_pixel(x, y, image::Rgb([255, 255, 255]));
                }
            }
        }
        // Center the 8px-tall quad on the stripe (shift up by half height).
        let tl = [
            cx - 30.0 * theta.cos() + 4.0 * theta.sin(),
            cx - 30.0 * theta.sin() - 4.0 * theta.cos(),
        ];
        let bbox = [
            tl,
            [tl[0] + 60.0 * theta.cos(), tl[1] + 60.0 * theta.sin()],
            [
                tl[0] + 60.0 * theta.cos() + 8.0 * (-theta.sin()),
                tl[1] + 60.0 * theta.sin() + 8.0 * theta.cos(),
            ],
            [tl[0] + 8.0 * (-theta.sin()), tl[1] + 8.0 * theta.cos()],
        ];
        let crop = crop_quad(&DynamicImage::ImageRgb8(img), &bbox).unwrap();
        assert_eq!(crop.width(), 60);
        let rgb = crop.to_rgb8();
        let white = rgb.pixels().filter(|p| p.0[0] > 200).count();
        let total = (crop.width() * crop.height()) as usize;
        assert!(
            white > total * 70 / 100,
            "white fraction {}/{}",
            white,
            total
        );
    }

    #[test]
    fn rec_batch_size_splits_by_device() {
        // CPU-only (including empty/default) → exact single-line path.
        assert_eq!(rec_batch_size(&[]), 1);
        assert_eq!(rec_batch_size(&["CPUExecutionProvider".into()]), 1);
        assert_eq!(rec_batch_size(&["cpu".into()]), 1);
        // Any accelerator in the mix → full batches.
        assert_eq!(
            rec_batch_size(&[
                "CUDAExecutionProvider".into(),
                "CPUExecutionProvider".into()
            ]),
            REC_BATCH
        );
        assert_eq!(rec_batch_size(&["DirectML".into()]), REC_BATCH);
    }

    #[test]
    fn rec_input_keeps_aspect_and_normalizes_bgr() {
        let img = image::RgbImage::from_pixel(20, 10, image::Rgb([255, 255, 255]));
        let crop = image::DynamicImage::ImageRgb8(img);
        let a = rec_input(&crop).expect("valid crop");
        assert_eq!(a.shape(), &[3, 48, 96]); // 20 * 48/10
        assert!((a[[0, 0, 0]] - 1.0).abs() < 1e-6); // (255/255 - 0.5)/0.5
        // RGB [10, 20, 30] becomes BGR channels [30, 20, 10].
        let mut color = image::RgbImage::new(8, 8);
        color.put_pixel(0, 0, image::Rgb([10, 20, 30]));
        let c = rec_input(&image::DynamicImage::ImageRgb8(color)).unwrap();
        assert!((c[[0, 0, 0]] - (30.0 / 255.0 - 0.5) / 0.5).abs() < 1e-6);
        assert!((c[[1, 0, 0]] - (20.0 / 255.0 - 0.5) / 0.5).abs() < 1e-6);
        assert!((c[[2, 0, 0]] - (10.0 / 255.0 - 0.5) / 0.5).abs() < 1e-6);
        let tiny = image::DynamicImage::ImageRgb8(image::RgbImage::new(2, 2));
        assert!(rec_input(&tiny).is_none());
    }

    #[test]
    fn align_charset_handles_v6_class_counts() {
        let mut characters: Vec<String> = (0..6904).map(|i| format!("c{i}")).collect();
        let mut aligned = false;
        RapidOcr::align_charset(&mut characters, &mut aligned, 6906);
        assert_eq!(characters.len(), 6906);
        assert_eq!(characters[0], "");
        assert_eq!(characters[6905], " ");
        // Alignment is idempotent once the flag is set.
        RapidOcr::align_charset(&mut characters, &mut aligned, 6906);
        assert_eq!(characters.len(), 6906);

        let mut full: Vec<String> = (0..18708).map(|i| format!("c{i}")).collect();
        let mut aligned = false;
        RapidOcr::align_charset(&mut full, &mut aligned, 18710);
        assert_eq!(full.len(), 18710);
        assert_eq!(full[18709], " ");
    }

    #[test]
    fn pad_rec_batch_pads_to_max_width_with_zeros() {
        let a = ndarray::Array3::<f32>::ones((3, 48, 40));
        let b = ndarray::Array3::<f32>::ones((3, 48, 64)) * 2.0;
        let batch = pad_rec_batch(&[a, b]);
        assert_eq!(batch.shape(), &[2, 3, 48, 64]);
        assert_eq!(batch[[0, 0, 0, 0]], 1.0);
        assert_eq!(batch[[0, 0, 0, 40]], 0.0); // zero padding
        assert_eq!(batch[[1, 2, 47, 63]], 2.0);
    }

    #[test]
    fn reading_order_groups_same_row_before_sorting_by_x() {
        let line = |text: &str, x: f32, y: f32, w: f32, h: f32| OcrLine {
            box_points: [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            text: text.to_string(),
            confidence: 0.9,
        };
        // Slightly different y offsets: raw min-y sorting would put "Page"
        // first; row grouping keeps the title's word order.
        let mut lines = vec![
            line("Page", 200.0, 99.5, 40.0, 20.0),
            line("Example", 40.0, 101.0, 60.0, 20.0),
            line("Scanned", 120.0, 100.5, 60.0, 20.0),
            line("An", 0.0, 100.0, 20.0, 20.0),
            line("second row", 0.0, 140.0, 80.0, 20.0),
        ];
        sort_lines_reading_order(&mut lines);
        let texts: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, ["An", "Example", "Scanned", "Page", "second row"]);
    }

    #[test]
    fn ctc_greedy_decode_collapses_repeats_and_blanks() {
        let chars = vec![
            "".to_string(),
            "a".to_string(),
            "b".to_string(),
            " ".to_string(),
        ];
        // frames: a a blank b b | space space a  →  "ab a"
        let seq = [1usize, 1, 0, 2, 2, 3, 3, 1];
        let mut logits = ndarray::Array2::<f32>::zeros((seq.len(), 4));
        for (i, &c) in seq.iter().enumerate() {
            logits[[i, c]] = 10.0;
        }
        let (text, conf) = ctc_greedy_decode(logits.view(), &chars).expect("decodes");
        assert_eq!(text, "ab a");
        assert!((conf - 10.0).abs() < 1e-3);
        // all-blank decodes to nothing
        let blank = ndarray::Array2::<f32>::zeros((4, 4));
        assert!(ctc_greedy_decode(blank.view(), &chars).is_none());
    }
}
