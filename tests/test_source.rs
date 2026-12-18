// Format registry (0.11, rung 2).
//
// `InputFormat::detect` is the one decision every dispatch point asks, so
// these tests pin the signature table itself (PDF magic wherever it is, ZIP
// and OLE2 containers by extension, a JATS `<article>` root, everything else
// text unless it is binary), that detection on a path and on a buffer agree,
// and that the dispatcher turns the answer into the right parser.

use std::path::{Path, PathBuf};

use bobine::pipeline::is_supported;
use bobine::{ConverterConfig, HybridConverter, InputFormat};

mod common;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "bobine_source_{}_{}_{}",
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

fn write(dir: &Path, name: &str, body: impl AsRef<[u8]>) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, body).unwrap();
    p
}

fn converter(dir: &Path) -> HybridConverter {
    HybridConverter::new(ConverterConfig::default(), &dir.join("cache"))
}

const ARTICLE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front><article-meta><title-group><article-title>Fixture</article-title></title-group></article-meta></front>
  <body><p>Body text.</p></body>
</article>
"#;

/// A JATS article from the ikat corpus, the same fixture `test_jats.rs` reads.
fn corpus_article() -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("ikat-corpus/jats/chem-olive-2024.xml");
    p.is_file().then_some(p)
}

// ======================================================================
// The signature table
// ======================================================================

#[test]
fn one_case_per_signature() {
    let docx = fixtures().join("office/basic.docx");
    let dir = temp_dir("signatures");
    let ole2 = {
        let mut v = vec![0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];
        v.extend_from_slice(b"\0\0\0\0legacy office body");
        v
    };

    // PDF: magic bytes, whatever the extension.
    assert_eq!(
        InputFormat::detect(&fixtures().join("ruled_table.pdf")).unwrap(),
        InputFormat::Pdf
    );
    // ZIP container + OOXML extension.
    assert_eq!(InputFormat::detect(&docx).unwrap(), InputFormat::Docx);
    assert_eq!(
        InputFormat::detect(&fixtures().join("office/types.xlsx")).unwrap(),
        InputFormat::Xlsx
    );
    assert_eq!(
        InputFormat::detect(&fixtures().join("office/deck.pptx")).unwrap(),
        InputFormat::Pptx
    );
    // OLE2 + legacy extension.
    let doc = write(&dir, "old.doc", &ole2);
    assert_eq!(InputFormat::detect(&doc).unwrap(), InputFormat::Doc);
    // JATS article.
    let article = write(&dir, "article.xml", ARTICLE);
    assert_eq!(InputFormat::detect(&article).unwrap(), InputFormat::Jats);
    // Non-article XML: text.
    let config = write(
        &dir,
        "config.xml",
        "<config><setting key=\"a\"/></config>\n",
    );
    assert_eq!(InputFormat::detect(&config).unwrap(), InputFormat::Text);
    // Plain text, a source file and a file with no extension: all text.
    let notes = write(&dir, "notes.txt", "# Notes\n\nbody\n");
    assert_eq!(InputFormat::detect(&notes).unwrap(), InputFormat::Text);
    let rust = write(&dir, "main.rs", "fn main() {}\n");
    assert_eq!(InputFormat::detect(&rust).unwrap(), InputFormat::Text);
    let bare = write(&dir, "README", "just some words\n");
    assert_eq!(InputFormat::detect(&bare).unwrap(), InputFormat::Text);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn content_beats_a_misleading_extension() {
    let dir = temp_dir("content_first");
    let pdf_bytes = std::fs::read(fixtures().join("ruled_table.pdf")).unwrap();

    let disguised = write(&dir, "paper.txt", &pdf_bytes);
    assert_eq!(
        InputFormat::detect(&disguised).unwrap(),
        InputFormat::Pdf,
        "a PDF under .txt is still a PDF"
    );
    let nameless = write(&dir, "paper", &pdf_bytes);
    assert_eq!(InputFormat::detect(&nameless).unwrap(), InputFormat::Pdf);

    // Binary under a text extension: refuse, do not read it as text.
    let png = write(&dir, "picture.txt", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR");
    assert!(InputFormat::detect(&png).is_err());
    // A ZIP that no extension names as OOXML is refused too.
    let zip = write(&dir, "archive.txt", b"PK\x03\x04rest of the package");
    assert!(InputFormat::detect(&zip).is_err());
    // As is an OLE2 file under no legacy name.
    let ole2 = write(
        &dir,
        "mystery.bin.doc.txt",
        [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1],
    );
    assert!(InputFormat::detect(&ole2).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_broken_pdf_stays_a_pdf_and_the_backend_reports_it() {
    let dir = temp_dir("broken_pdf");
    let broken = write(&dir, "truncated.pdf", b"this is not a pdf at all\n");
    // Rule 4: the extension keeps its format so the backend can explain itself.
    assert_eq!(InputFormat::detect(&broken).unwrap(), InputFormat::Pdf);

    let mut conv = converter(&dir);
    let err = conv
        .convert(&broken, &dir.join("work"))
        .expect_err("garbage PDF bytes must fail in the PDF backend");
    assert!(
        !err.to_string().contains("binary file, not text"),
        "the text fallback must not answer for a .pdf: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn detect_bytes_agrees_with_detect() {
    let dir = temp_dir("parity");
    let mut paths = vec![
        fixtures().join("ruled_table.pdf"),
        fixtures().join("office/basic.docx"),
        fixtures().join("office/types.xlsx"),
        fixtures().join("office/deck.pptx"),
        write(&dir, "article.xml", ARTICLE),
        write(&dir, "config.xml", "<config><x/></config>\n"),
        write(&dir, "notes.txt", "# Notes\n"),
        write(&dir, "main.rs", "fn main() {}\n"),
        write(&dir, "README", "just some words\n"),
        write(&dir, "page.html", "<html><body>hi</body></html>\n"),
    ];
    if let Some(article) = corpus_article() {
        paths.push(article);
    }

    for path in &paths {
        let name = path.file_name().unwrap().to_string_lossy();
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(
            InputFormat::detect(path).unwrap(),
            InputFormat::detect_bytes(&name, &bytes).unwrap(),
            "detect and detect_bytes disagree on {name}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn non_article_xml_converts_as_text() {
    let dir = temp_dir("xml_text");
    let config = write(
        &dir,
        "config.xml",
        "<config><setting key=\"a\"/></config>\n",
    );
    let mut conv = converter(&dir);
    let md = conv.convert(&config, &dir.join("work")).unwrap();
    assert_eq!(md, "<config><setting key=\"a\"/></config>\n");
    common::assert_ir_consistency(conv.last_ir(), &md);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn folder_support_keeps_its_meaning() {
    let dir = temp_dir("support");
    // Every non-text format is supported; text only for TEXT_EXTS.
    assert!(is_supported(&fixtures().join("office/basic.docx")));
    assert!(is_supported(&write(&dir, "article.xml", ARTICLE)));
    assert!(is_supported(&write(&dir, "notes.txt", "# Notes\n")));
    assert!(!is_supported(&write(&dir, "main.rs", "fn main() {}\n")));
    assert!(!is_supported(&write(&dir, "data.json", "{\"a\": 1}\n")));
    assert!(!is_supported(&write(&dir, "data.csv", "a,b\n1,2\n")));
    assert!(!is_supported(&dir.join("missing.txt")));
    assert!(!is_supported(&write(
        &dir,
        "picture.txt",
        b"\x89PNG\r\n\x1a\n"
    )));

    let _ = std::fs::remove_dir_all(&dir);
}

// ======================================================================
// In-memory input
// ======================================================================

#[test]
fn convert_bytes_handles_text() {
    let dir = temp_dir("bytes_text");
    let mut conv = converter(&dir);
    let md = conv
        .convert_bytes(
            "notes.txt",
            b"# Notes\n\nbody\n",
            &dir.join("work"),
            &Default::default(),
        )
        .unwrap();
    assert_eq!(md, "# Notes\n\nbody\n");
    common::assert_ir_consistency(conv.last_ir(), &md);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn convert_bytes_handles_jats() {
    let dir = temp_dir("bytes_jats");
    let article = corpus_article();
    let (name, bytes) = match &article {
        Some(path) => (
            path.file_name().unwrap().to_string_lossy().into_owned(),
            std::fs::read(path).unwrap(),
        ),
        None => ("article.xml".to_string(), ARTICLE.as_bytes().to_vec()),
    };

    let mut conv = converter(&dir);
    let work = dir.join("work");
    let md = conv
        .convert_bytes(&name, &bytes, &work, &Default::default())
        .unwrap();
    assert!(
        md.starts_with('#'),
        "JATS markdown starts with a title: {md}"
    );
    common::assert_ir_consistency(conv.last_ir(), &md);
    // Same staging as the path route: the markdown lands in `work_dir`.
    let staged = work.join(format!("{}.md", name.trim_end_matches(".xml")));
    assert_eq!(std::fs::read_to_string(staged).unwrap(), md);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn convert_bytes_refuses_formats_it_cannot_read_from_memory() {
    let dir = temp_dir("bytes_refuse");
    let mut conv = converter(&dir);
    let pdf = std::fs::read(fixtures().join("ruled_table.pdf")).unwrap();
    let err = conv
        .convert_bytes("paper.pdf", &pdf, &dir.join("work"), &Default::default())
        .expect_err("PDF bytes are not supported yet");
    assert!(
        err.to_string()
            .contains("from bytes is not supported yet; pass a path"),
        "unexpected refusal: {err}"
    );
    assert!(!dir.join("work/paper.md").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn convert_bytes_emits_the_same_phases_as_a_file() {
    use std::cell::RefCell;
    use std::rc::Rc;

    use bobine::{Phase, PhaseEvent, ProgressHooks};

    let dir = temp_dir("bytes_phases");
    let seen = Rc::new(RefCell::new(Vec::new()));
    let hook = {
        let seen = Rc::clone(&seen);
        move |phase: Phase, event: PhaseEvent| {
            seen.borrow_mut().push((phase.as_str(), event.as_str()));
        }
    };
    let hooks = ProgressHooks::default().with_on_phase(hook);
    let mut conv = converter(&dir);
    conv.convert_bytes("notes.txt", b"# Notes\n", &dir.join("work"), &hooks)
        .unwrap();
    assert_eq!(
        seen.borrow().as_slice(),
        [
            ("source", "started"),
            ("source", "completed"),
            ("assemble", "started"),
            ("assemble", "completed"),
        ]
    );

    let _ = std::fs::remove_dir_all(&dir);
}
