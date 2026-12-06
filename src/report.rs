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

/// How the last conversion run ended.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    /// Every page took its intended path and nothing degraded.
    #[default]
    Success,
    /// The document converted, but at least one page degraded: an ONNX pass
    /// failed and fell back, an image could not be extracted, or tagged math
    /// could not be read.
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
}

impl IssueKind {
    /// Snake-case name (`"model_fallback"`, `"structured_math_unreadable"`,
    /// `"image_extraction"`, `"cancelled"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            IssueKind::ModelFallback => "model_fallback",
            IssueKind::StructuredMathUnreadable => "structured_math_unreadable",
            IssueKind::ImageExtraction => "image_extraction",
            IssueKind::Cancelled => "cancelled",
        }
    }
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
        assert_eq!(RunStatus::default().as_str(), "success");
        assert_eq!(IssueKind::default().as_str(), "model_fallback");
    }
}
