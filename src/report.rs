//! What the last conversion run actually did (0.10.4).
//!
//! A run that degraded used to be visible only in logs: a page whose ONNX
//! pass failed fell back to the fast path, an image extraction failed, or a
//! tagged formula could not be read. Callers that never read logs could not
//! tell a partial conversion from a clean one, nor a cancelled run from a
//! short document.
//!
//! [`ConversionReport`] is that answer, read through
//! [`HybridConverter::last_report`](crate::converter::HybridConverter::last_report).
//! It describes the last run only, is always populated (a non-PDF run reports
//! [`RunStatus::Success`] with zero pages), and never changes the Markdown or
//! the return type of a conversion.
//!
//! The types are `#[non_exhaustive]`: fields and variants may be added
//! without a breaking release. Downstream code constructs [`PageIssue`] with
//! [`PageIssue::new`], and [`RunStatus`]/[`IssueKind`] names are frozen by
//! [`RunStatus::as_str`]/[`IssueKind::as_str`] (serde emits the same words).

use crate::ir::ConvertedIr;

/// How the last conversion run ended.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    /// Every page took its intended path and nothing degraded.
    #[default]
    Success,
    /// The document converted, but at least one page degraded: an ONNX pass
    /// failed and fell back, an image could not be extracted, tagged math
    /// could not be read, or the document timeout stopped the run before the
    /// last page.
    PartialSuccess,
    /// A progress/cancellation hook stopped the run before the last page.
    Cancelled,
}

impl RunStatus {
    /// Snake-case name (`"success"`, `"partial_success"`, `"cancelled"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            RunStatus::Success => "success",
            RunStatus::PartialSuccess => "partial_success",
            RunStatus::Cancelled => "cancelled",
        }
    }
}

/// What went wrong on one page.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IssueKind {
    /// An ONNX pass failed and the page fell back to the fast path.
    #[default]
    ModelFallback,
    /// Tagged/structured math on the page could not be read.
    StructuredMathUnreadable,
    /// Embedded images on the page could not be extracted.
    ImageExtraction,
    /// A cancellation hook stopped the run on this page.
    Cancelled,
    /// The document timeout stopped the run before this page.
    Timeout,
    /// The page has figure captions or many drawing paths, but no picture was
    /// emitted.
    MissingFigure,
}

impl IssueKind {
    /// Snake-case name (`"model_fallback"`, `"structured_math_unreadable"`,
    /// `"image_extraction"`, `"cancelled"`, `"timeout"`, `"missing_figure"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            IssueKind::ModelFallback => "model_fallback",
            IssueKind::StructuredMathUnreadable => "structured_math_unreadable",
            IssueKind::ImageExtraction => "image_extraction",
            IssueKind::Cancelled => "cancelled",
            IssueKind::Timeout => "timeout",
            IssueKind::MissingFigure => "missing_figure",
        }
    }
}

/// One measured stage of the page pipeline (0.11.0).
///
/// The full-structure page function is a sequence of `prepare`,
/// `structured_math`, `gate`, `layout`, `table_prepass`, `region_dispatch` and
/// `assemble`; the surgical one is `surgical_text_layer`,
/// `surgical_formula_boxes`, `surgical_crops`, `surgical_recognize` and
/// `surgical_splice`. Only stages that actually ran on a page appear in
/// [`ConversionReport::stage_timings`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Full-structure: render the page and read its media box.
    Prepare,
    /// Full-structure: the render-health gate, with the page text layer and
    /// line height it judges.
    Gate,
    /// Full-structure: text-layer math boxes, minus what tagged math covers.
    StructuredMath,
    /// Full-structure: layout regions, figure dedup, glyph ownership.
    Layout,
    /// Full-structure: POTATR page-level table pre-pass.
    TablePrepass,
    /// Full-structure: per-region dispatch (caption, table, formula, figure,
    /// text) and seam repair.
    RegionDispatch,
    /// Full-structure: trailing tables, block join, final cleanup.
    Assemble,
    /// Surgical: the fast text layer the formulas are spliced into.
    SurgicalTextLayer,
    /// Surgical: formula-box detection (math fonts, layout fallback).
    SurgicalFormulaBoxes,
    /// Surgical: formula crop rendering.
    SurgicalCrops,
    /// Surgical: formula recognition.
    SurgicalRecognize,
    /// Surgical: splice the recognized formulas into the text layer.
    SurgicalSplice,
}

impl Stage {
    /// Snake-case name (`"prepare"`, `"surgical_text_layer"`, …) — the same
    /// words serde emits.
    pub fn as_str(&self) -> &'static str {
        match self {
            Stage::Prepare => "prepare",
            Stage::Gate => "gate",
            Stage::StructuredMath => "structured_math",
            Stage::Layout => "layout",
            Stage::TablePrepass => "table_prepass",
            Stage::RegionDispatch => "region_dispatch",
            Stage::Assemble => "assemble",
            Stage::SurgicalTextLayer => "surgical_text_layer",
            Stage::SurgicalFormulaBoxes => "surgical_formula_boxes",
            Stage::SurgicalCrops => "surgical_crops",
            Stage::SurgicalRecognize => "surgical_recognize",
            Stage::SurgicalSplice => "surgical_splice",
        }
    }
}

/// How long one stage took in the last run, summed over the pages it ran on.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct StageTiming {
    /// Which stage.
    pub stage: Stage,
    /// Wall-clock seconds spent in it across the run.
    pub seconds: f64,
    /// How many times it ran (one call per page that reached it).
    pub calls: usize,
}

/// One page-level issue from the last run.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct PageIssue {
    /// Page number, 0-based (the message usually says `page + 1`).
    pub page: usize,
    /// What kind of degradation this was.
    pub kind: IssueKind,
    /// The underlying error text, or the cancellation sentence.
    pub message: String,
}

impl PageIssue {
    /// Build an issue; the struct is `#[non_exhaustive]`, so downstream code
    /// constructs it through here.
    pub fn new(page: usize, kind: IssueKind, message: impl Into<String>) -> Self {
        Self {
            page,
            kind,
            message: message.into(),
        }
    }
}

/// Summary of the last conversion run.
///
/// Populated on every run (see the module docs), read via
/// [`HybridConverter::last_report`](crate::converter::HybridConverter::last_report).
#[non_exhaustive]
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ConversionReport {
    /// How the run ended.
    pub status: RunStatus,
    /// Pages the source reported (0 for non-PDF work).
    pub pages_total: usize,
    /// Pages actually produced.
    pub pages_done: usize,
    /// Pages produced by the fast (text-layer/geometry) path.
    pub pages_fast: usize,
    /// Pages produced by the surgical path.
    pub pages_surgical: usize,
    /// Pages produced by the full-structure (layout + OCR) path.
    pub pages_full_structure: usize,
    /// Page-level issues, in page order.
    pub issues: Vec<PageIssue>,
    /// Per-stage wall-clock totals (0.11): one entry per stage that ran,
    /// summed over pages, in the order the stages first ran. Empty for a run
    /// that never reached a stage (a fast-path run, a text file, an attached
    /// JATS document).
    pub stage_timings: Vec<StageTiming>,
}

impl ConversionReport {
    /// Fold one stage call's elapsed time into the run totals: the entry for
    /// `stage` gains the seconds and one call, or a new entry is appended.
    ///
    /// Crate-internal — the report is written by the converter only.
    pub(crate) fn record_stage(&mut self, stage: Stage, seconds: f64) {
        match self
            .stage_timings
            .iter_mut()
            .find(|timing| timing.stage == stage)
        {
            Some(timing) => {
                timing.seconds += seconds;
                timing.calls += 1;
            }
            None => self.stage_timings.push(StageTiming {
                stage,
                seconds,
                calls: 1,
            }),
        }
    }
}

/// One conversion's Markdown together with the report it produced and its
/// document IR (0.11.0).
///
/// Returned by
/// [`HybridConverter::convert_document`](crate::converter::HybridConverter::convert_document),
/// the entry point for a caller that wants all three: the markdown is what
/// [`convert_to_markdown_with`](crate::converter::HybridConverter::convert_to_markdown_with)
/// returns for the same source, `report` is the same value
/// [`last_report`](crate::converter::HybridConverter::last_report) returns
/// after the call, and `ir` is the same value
/// [`last_ir`](crate::converter::HybridConverter::last_ir) returns. They are
/// captured together so one call cannot describe another run.
#[non_exhaustive]
#[derive(Debug, Clone, serde::Serialize)]
pub struct ConvertedOutput {
    /// The converted document.
    pub markdown: String,
    /// What the run that produced `markdown` did: status, page counters,
    /// page issues and per-stage timings.
    pub report: ConversionReport,
    /// The document IR the markdown was rendered from (0.11.0).
    pub ir: ConvertedIr,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_the_serialized_words() {
        assert_eq!(RunStatus::Success.as_str(), "success");
        assert_eq!(RunStatus::PartialSuccess.as_str(), "partial_success");
        assert_eq!(RunStatus::Cancelled.as_str(), "cancelled");
        assert_eq!(IssueKind::ModelFallback.as_str(), "model_fallback");
        assert_eq!(
            IssueKind::StructuredMathUnreadable.as_str(),
            "structured_math_unreadable"
        );
        assert_eq!(IssueKind::ImageExtraction.as_str(), "image_extraction");
        assert_eq!(IssueKind::Cancelled.as_str(), "cancelled");
        assert_eq!(IssueKind::Timeout.as_str(), "timeout");
        assert_eq!(serde_json::to_value(IssueKind::Timeout).unwrap(), "timeout");
        assert_eq!(IssueKind::MissingFigure.as_str(), "missing_figure");
        assert_eq!(
            serde_json::to_value(IssueKind::MissingFigure).unwrap(),
            "missing_figure"
        );

        let issue = PageIssue::new(3, IssueKind::ImageExtraction, "boom");
        let json = serde_json::to_value(&issue).unwrap();
        assert_eq!(json["page"], 3);
        assert_eq!(json["kind"], "image_extraction");
        assert_eq!(json["message"], "boom");

        let report = ConversionReport {
            status: RunStatus::PartialSuccess,
            pages_total: 2,
            pages_done: 2,
            pages_fast: 1,
            ..Default::default()
        };
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["status"], "partial_success");
        assert_eq!(json["pages_fast"], 1);
        assert!(json["issues"].is_array());
    }

    #[test]
    fn defaults_are_a_clean_run() {
        let report = ConversionReport::default();
        assert_eq!(report.status, RunStatus::Success);
        assert_eq!(report.pages_total, 0);
        assert!(report.issues.is_empty());
        assert!(report.stage_timings.is_empty());
        assert_eq!(RunStatus::default().as_str(), "success");
        assert_eq!(IssueKind::default().as_str(), "model_fallback");
    }

    #[test]
    fn stage_names_match_the_serialized_words() {
        let stages = [
            (Stage::Prepare, "prepare"),
            (Stage::Gate, "gate"),
            (Stage::StructuredMath, "structured_math"),
            (Stage::Layout, "layout"),
            (Stage::TablePrepass, "table_prepass"),
            (Stage::RegionDispatch, "region_dispatch"),
            (Stage::Assemble, "assemble"),
            (Stage::SurgicalTextLayer, "surgical_text_layer"),
            (Stage::SurgicalFormulaBoxes, "surgical_formula_boxes"),
            (Stage::SurgicalCrops, "surgical_crops"),
            (Stage::SurgicalRecognize, "surgical_recognize"),
            (Stage::SurgicalSplice, "surgical_splice"),
        ];
        for (stage, word) in stages {
            assert_eq!(stage.as_str(), word);
            assert_eq!(serde_json::to_value(stage).unwrap(), word);
        }
        let timing = StageTiming {
            stage: Stage::Layout,
            seconds: 1.5,
            calls: 2,
        };
        let json = serde_json::to_value(timing).unwrap();
        assert_eq!(json["stage"], "layout");
        assert_eq!(json["seconds"], 1.5);
        assert_eq!(json["calls"], 2);
    }

    #[test]
    fn record_stage_sums_per_stage_in_first_run_order() {
        let mut report = ConversionReport::default();
        report.record_stage(Stage::Prepare, 0.25);
        report.record_stage(Stage::Gate, 0.5);
        report.record_stage(Stage::Prepare, 0.75);

        assert_eq!(
            report.stage_timings,
            vec![
                StageTiming {
                    stage: Stage::Prepare,
                    seconds: 1.0,
                    calls: 2,
                },
                StageTiming {
                    stage: Stage::Gate,
                    seconds: 0.5,
                    calls: 1,
                },
            ],
            "one entry per stage, summed, in first-run order"
        );
        assert!(
            report.stage_timings[0].seconds > report.stage_timings[1].seconds,
            "totals accumulate, they do not overwrite"
        );
    }

    #[test]
    fn converted_output_serializes_markdown_beside_the_report() {
        let out = ConvertedOutput {
            markdown: "# Hi\n".to_string(),
            report: ConversionReport {
                status: RunStatus::Cancelled,
                pages_total: 3,
                pages_done: 1,
                ..Default::default()
            },
            ir: ConvertedIr::default(),
        };
        let json = serde_json::to_value(&out).unwrap();
        assert_eq!(json["markdown"], "# Hi\n");
        assert_eq!(json["report"]["status"], "cancelled");
        assert_eq!(json["report"]["pages_done"], 1);
        assert!(json["ir"]["nodes"].is_array());
        // The report is carried whole, not summarized.
        assert!(json["report"]["stage_timings"].is_array());
    }
}
