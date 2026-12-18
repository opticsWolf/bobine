//! `convert_document`: markdown and report in one call (0.11, rung 4).
//!
//! The old shape was two steps — convert, then ask `last_report()`. The new
//! one returns both, so these tests pin that it is the *same* pair: the
//! markdown equals what `convert_to_markdown_with` produces for the source,
//! and the report equals what `last_report()` says after the run. They also
//! pin the guards (a missing path, a closed converter) and that a cancelled
//! PDF run still hands back the pages it produced.
//!
//! Every route here is cheap: text and JATS need no models, and the PDF case
//! runs the fast path (`RoutingMode::Never`), so no ONNX session opens.

use std::cell::Cell;
use std::path::{Path, PathBuf};

use bobine::{ConverterConfig, HybridConverter, ProgressHooks, RoutingMode, RunStatus};

mod common;

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "bobine_convert_document_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn never_converter(cache: &Path) -> HybridConverter {
    HybridConverter::new(
        ConverterConfig::default().with_routing_mode(RoutingMode::Never),
        cache,
    )
}

/// The report `convert_document` returned is the one `last_report()` holds.
///
/// `ConversionReport` is not `PartialEq`, so compare the serialized form: it
/// is the public shape of the value (every field, snake_case).
fn assert_same_report(report: &bobine::ConversionReport, after: &bobine::ConversionReport) {
    assert_eq!(
        serde_json::to_value(report).unwrap(),
        serde_json::to_value(after).unwrap(),
        "the returned report must be the value last_report() gives"
    );
}

#[test]
fn text_file_returns_its_markdown_and_a_success_report() {
    let dir = temp_dir("text");
    let source = dir.join("notes.txt");
    std::fs::write(&source, "# Hi\n\nBody text.\n").unwrap();
    let work = dir.join("work");
    let mut conv = never_converter(&dir.join("cache"));

    let out = conv
        .convert_document(&source, &work, &ProgressHooks::default())
        .unwrap();
    common::assert_ir_consistency(&out.ir, &out.markdown);
    assert_eq!(out.markdown, "# Hi\n\nBody text.\n");
    assert_eq!(out.report.status, RunStatus::Success);
    assert_eq!(out.report.pages_total, 0, "a text file has no pages");
    assert_same_report(&out.report, conv.last_report());

    // The wrapper keeps producing exactly that markdown.
    let wrapped = conv
        .convert_to_markdown_with(&source, &work, &ProgressHooks::default())
        .unwrap();
    assert_eq!(wrapped, out.markdown);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn jats_file_returns_its_markdown_and_a_success_report() {
    let dir = temp_dir("jats");
    let source = dir.join("paper.xml");
    std::fs::write(
        &source,
        "<article><front><article-meta><title-group><article-title>Test paper</article-title>\
         </title-group></article-meta></front><body><sec><title>Intro</title>\
         <p>Hello from JATS.</p></sec></body></article>",
    )
    .unwrap();
    let work = dir.join("work");
    let mut conv = never_converter(&dir.join("cache"));

    let out = conv
        .convert_document(&source, &work, &ProgressHooks::default())
        .unwrap();
    common::assert_ir_consistency(&out.ir, &out.markdown);
    assert!(out.markdown.starts_with("# Test paper"), "{}", out.markdown);
    assert!(out.markdown.contains("## Intro"));
    assert!(
        out.report.status == RunStatus::Success,
        "{:?}",
        out.report.status
    );
    assert_same_report(&out.report, conv.last_report());

    let wrapped = conv
        .convert_to_markdown_with(&source, &work, &ProgressHooks::default())
        .unwrap();
    assert_eq!(wrapped, out.markdown);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_missing_source_is_an_error_not_an_empty_document() {
    let dir = temp_dir("missing");
    let mut conv = never_converter(&dir.join("cache"));

    let err = conv
        .convert_document(
            &dir.join("nope.txt"),
            &dir.join("work"),
            &ProgressHooks::default(),
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("Document not found"),
        "expected the pipeline's not-found error, got {err}"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_closed_converter_refuses_convert_document() {
    let dir = temp_dir("closed");
    let source = dir.join("notes.txt");
    std::fs::write(&source, "# Hi\n").unwrap();
    let mut conv = never_converter(&dir.join("cache"));
    conv.close();

    let err = conv
        .convert_document(&source, &dir.join("work"), &ProgressHooks::default())
        .unwrap_err();
    assert!(
        err.to_string().contains("converter was closed"),
        "expected the closed-converter error, got {err}"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_cancelled_pdf_returns_the_pages_it_made_with_status_cancelled() {
    let dir = temp_dir("cancel");
    let source = fixture("solitons.pdf");
    assert!(source.is_file(), "{}", source.display());
    let mut conv = never_converter(&dir.join("cache"));

    // Stop before the second page: the first one is already converted, so the
    // run is a cancellation, not a failure, and the caller still gets its
    // markdown.
    let pages = Cell::new(0usize);
    let hooks = ProgressHooks::default()
        .with_should_continue(|| pages.get() < 1)
        .with_on_page(|_, _| pages.set(pages.get() + 1));
    let out = conv
        .convert_document(&source, &dir.join("work"), &hooks)
        .unwrap();

    common::assert_ir_consistency(&out.ir, &out.markdown);
    assert_eq!(pages.get(), 1, "one page converted, then stopped");
    assert_eq!(out.report.status, RunStatus::Cancelled);
    assert!(
        out.report.pages_total > 1,
        "the fixture must have pages left to cancel on: {}",
        out.report.pages_total
    );
    assert_eq!(out.report.pages_done, 1);
    assert_eq!(
        out.report.issues.len(),
        1,
        "one cancellation issue: {:?}",
        out.report.issues
    );
    assert_eq!(out.report.issues[0].kind, bobine::IssueKind::Cancelled);
    assert!(!out.markdown.trim().is_empty(), "page one still converts");
    assert_same_report(&out.report, conv.last_report());

    std::fs::remove_dir_all(&dir).unwrap();
}
