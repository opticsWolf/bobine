//! Coarse progress phases for a conversion run (0.11).
//!
//! [`Phase`] and [`PhaseEvent`] are what the optional
//! [`ProgressHooks::on_phase`](crate::converter::ProgressHooks::on_phase)
//! callback receives: a started/completed pair per phase, so a caller can
//! report "loading models", "reading the source", "converting pages 1..N" and
//! "assembling the document" instead of only per-page counters. They are
//! observation only — emitting a phase never changes the Markdown, the report
//! or the return type of a conversion.
//!
//! # Contract
//!
//! Every phase emits [`PhaseEvent::Started`] before its work and
//! [`PhaseEvent::Completed`] after it returns. **On an error, no `Completed` is
//! emitted for that phase** (the conversion returns `Err` and the phase stays
//! open), and phases are never nested except as stated below.
//!
//! - **PDF route** ([`HybridConverter::convert_pdf`](crate::converter::HybridConverter::convert_pdf)
//!   and its `*_source` / `*_with` variants):
//!   - [`Phase::LoadModels`] wraps ONNX session loading. Loading is lazy — the
//!     first page that takes the heavy path opens the sessions it needs — so
//!     the pair is emitted around the run's first model load and therefore
//!     *inside* [`Phase::Pages`]. A run that loads nothing emits no
//!     `LoadModels` events at all: the fast path (`RoutingMode::Never`,
//!     `use_onnx = false`, or a text-only document) and a warm converter that
//!     already holds every session it needs. `Completed` is emitted right after
//!     the first load that succeeds; later sessions (a mode that opens layout
//!     on one page and TexTeller on another) load without a second pair. If a
//!     load fails and the page falls back to the fast path, the conversion
//!     goes on but `LoadModels` gets no `Completed` (the failure is in
//!     [`ConversionReport`](crate::ConversionReport) as a `ModelFallback`).
//!   - [`Phase::Source`] wraps opening the document and reading the page
//!     count (plus embedded-source extraction).
//!   - [`Phase::Pages`] wraps the per-page loop. `Completed` is also emitted
//!     when a cancellation hook stopped the loop early.
//!   - [`Phase::Assemble`] wraps the post-loop assembly: joining the pages,
//!     the embedded-math tail, `finish_report` and the title promotion.
//! - **Office / JATS / text routes**: [`Phase::Source`] (read or parse) and
//!   [`Phase::Assemble`] only. No models load on these routes, so no
//!   `LoadModels` and no `Pages`.
//!
//! Both enums are `#[non_exhaustive]`: a later phase or event can be added
//! without a breaking release, so a `match` on them needs a `_` arm.

/// One stage of a conversion run.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// ONNX sessions are loading (PDF route only, and only when a load
    /// actually happens in this run).
    LoadModels,
    /// The source is being opened / parsed / read into memory.
    Source,
    /// The per-page loop is running (PDF route only).
    Pages,
    /// Pages are being joined, reported on and finished.
    Assemble,
}

impl Phase {
    /// Snake-case name (`"load_models"`, `"source"`, `"pages"`, `"assemble"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Phase::LoadModels => "load_models",
            Phase::Source => "source",
            Phase::Pages => "pages",
            Phase::Assemble => "assemble",
        }
    }
}

/// Where a [`Phase`] is in its lifecycle.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseEvent {
    /// The phase's work is starting.
    Started,
    /// The phase's work finished successfully.
    Completed,
}

impl PhaseEvent {
    /// Snake-case name (`"started"`, `"completed"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            PhaseEvent::Started => "started",
            PhaseEvent::Completed => "completed",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_the_serialized_words() {
        assert_eq!(Phase::LoadModels.as_str(), "load_models");
        assert_eq!(Phase::Source.as_str(), "source");
        assert_eq!(Phase::Pages.as_str(), "pages");
        assert_eq!(Phase::Assemble.as_str(), "assemble");
        assert_eq!(PhaseEvent::Started.as_str(), "started");
        assert_eq!(PhaseEvent::Completed.as_str(), "completed");

        assert_eq!(
            serde_json::to_string(&Phase::LoadModels).unwrap(),
            "\"load_models\""
        );
        assert_eq!(
            serde_json::to_string(&PhaseEvent::Completed).unwrap(),
            "\"completed\""
        );
    }
}
