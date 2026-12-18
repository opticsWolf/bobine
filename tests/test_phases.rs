// Phase hook contract (0.11).
//
// `ProgressHooks::on_phase` reports a `Started`/`Completed` pair per phase so a
// caller can show coarse progress. This pins the order the two cheap routes
// produce — a text file (`Source` + `Assemble`) and a fast-path PDF
// (`Source` + `Pages` + `Assemble`, no model load) — and that a cancellation
// still completes the `Pages` phase.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use bobine::{ConverterConfig, HybridConverter, Phase, PhaseEvent, ProgressHooks};

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "bobine_phases_{}_{}_{}",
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

type PhaseLog = Rc<RefCell<Vec<(&'static str, &'static str)>>>;

/// Record `(phase, event)` pairs as the snake_case names the hook reports.
fn recorder() -> (PhaseLog, impl Fn(Phase, PhaseEvent) + 'static) {
    let seen = Rc::new(RefCell::new(Vec::new()));
    let hook = {
        let seen = Rc::clone(&seen);
        move |phase: Phase, event: PhaseEvent| {
            seen.borrow_mut().push((phase.as_str(), event.as_str()));
        }
    };
    (seen, hook)
}

#[test]
fn text_file_reports_source_then_assemble() {
    let dir = temp_dir("text");
    let src = dir.join("notes.txt");
    std::fs::write(&src, "# Notes\n\nbody\n").unwrap();

    let (seen, hook) = recorder();
    let mut conv = HybridConverter::new(ConverterConfig::default(), &dir.join("cache"));
    let hooks = ProgressHooks::default().with_on_phase(hook);
    let md = conv
        .convert_to_markdown_with(&src, &dir.join("work"), &hooks)
        .unwrap();
    assert!(md.contains("Notes"));

    assert_eq!(
        seen.borrow().as_slice(),
        [
            ("source", "started"),
            ("source", "completed"),
            // No assembly work on the text route: the pair still comes.
            ("assemble", "started"),
            ("assemble", "completed"),
        ],
        "text route phases"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fast_pdf_reports_source_pages_then_assemble_and_loads_no_models() {
    let dir = temp_dir("pdf");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ruled_table.pdf");
    assert!(fixture.is_file(), "{}", fixture.display());

    let (seen, hook) = recorder();
    // Never: the fast path, so nothing loads and no `LoadModels` is reported.
    let config = ConverterConfig::default().with_routing_mode(bobine::RoutingMode::Never);
    let mut conv = HybridConverter::new(config, &dir.join("cache"));
    let hooks = ProgressHooks::default().with_on_phase(hook);
    let md = conv
        .convert_to_markdown_with(&fixture, &dir.join("work"), &hooks)
        .unwrap();
    assert!(!md.trim().is_empty());

    assert_eq!(
        seen.borrow().as_slice(),
        [
            ("source", "started"),
            ("source", "completed"),
            ("pages", "started"),
            ("pages", "completed"),
            ("assemble", "started"),
            ("assemble", "completed"),
        ],
        "fast-path PDF phases (no model load on this route)"
    );
    assert!(
        !seen
            .borrow()
            .iter()
            .any(|(phase, _)| *phase == "load_models"),
        "a fast-path run must not claim a model load"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cancelled_pdf_run_still_completes_the_pages_phase() {
    let dir = temp_dir("cancel");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ruled_table.pdf");
    assert!(fixture.is_file(), "{}", fixture.display());

    let (seen, hook) = recorder();
    let config = ConverterConfig::default().with_routing_mode(bobine::RoutingMode::Never);
    let mut conv = HybridConverter::new(config, &dir.join("cache"));
    let hooks = ProgressHooks::default()
        .with_should_continue(|| false)
        .with_on_phase(hook);
    conv.convert_to_markdown_with(&fixture, &dir.join("work"), &hooks)
        .unwrap();
    assert_eq!(conv.last_report().status, bobine::RunStatus::Cancelled);

    assert_eq!(
        seen.borrow().as_slice(),
        [
            ("source", "started"),
            ("source", "completed"),
            ("pages", "started"),
            // Cancellation ends the loop, it does not abort the phase.
            ("pages", "completed"),
            ("assemble", "started"),
            ("assemble", "completed"),
        ],
        "cancelled run phases"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}
