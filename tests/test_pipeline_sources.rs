// Folder ingest must see JATS articles (0.10.4).
//
// `pipeline::collect_sources` gates on `is_supported`, which used to be a
// pure extension check: a folder of `.xml`/`.jats` articles ingested as
// nothing even though `HybridConverter::convert` routes them to the JATS
// parser. `is_supported` now sniffs the root element, so "supported" and
// "the converter parses it" agree.

use std::path::{Path, PathBuf};

use bobine::pipeline::is_supported;

const ARTICLE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front><article-meta><title-group><article-title>T</article-title></title-group></article-meta></front>
  <body><p>hi</p></body>
</article>
"#;

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "bobine_pipeline_sources_{}_{}_{}",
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

fn write(dir: &Path, name: &str, body: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, body).unwrap();
    p
}

/// One JATS `.xml` article, one JATS `.jats` article, one non-JATS
/// `config.xml`, one plain text file, one image and one real PDF fixture.
fn populate(dir: &Path) -> Vec<PathBuf> {
    let article = write(dir, "a.xml", ARTICLE);
    let jats = write(dir, "b.jats", ARTICLE);
    let config = write(dir, "config.xml", "<config><x/></config>\n");
    let notes = write(dir, "notes.txt", "# Notes\n");
    let image = dir.join("plot.png");
    std::fs::write(&image, b"\x89PNG\r\n\x1a\n").unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ruled_table.pdf");
    let pdf = dir.join("ruled_table.pdf");
    std::fs::copy(&fixture, &pdf).unwrap();
    vec![article, jats, config, notes, image, pdf]
}

#[test]
fn is_supported_accepts_jats_articles_only() {
    let dir = temp_dir("per_file");
    let paths = populate(&dir);

    assert!(
        is_supported(&paths[0]),
        "JATS .xml article must be supported"
    );
    assert!(
        is_supported(&paths[1]),
        "JATS .jats article must be supported"
    );
    assert!(
        !is_supported(&paths[2]),
        "generic <config> XML is not a document"
    );
    assert!(is_supported(&paths[3]), "plain text stays supported");
    assert!(!is_supported(&paths[4]), "images are assets, not documents");
    assert!(is_supported(&paths[5]), "PDF fixture must be supported");

    // Unreadable / non-UTF-8 / malformed XML: skipped, never a hard error.
    assert!(!is_supported(&dir.join("missing.xml")));
    let bad = dir.join("bad.xml");
    std::fs::write(&bad, b"\xff\xfe\x00<article>").unwrap();
    assert!(!is_supported(&bad), "non-UTF-8 XML must not be ingested");
    let broken = write(&dir, "broken.jats", "<article><front></article>");
    assert!(!is_supported(&broken), "malformed XML must not be ingested");
    let empty = write(&dir, "empty.xml", "");
    assert!(!is_supported(&empty));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn folder_ingest_sees_jats_articles_beside_other_documents() {
    let dir = temp_dir("folder");
    populate(&dir);

    // Same filter `collect_sources` applies (no recursion needed here), with
    // the real `is_supported` gate: 6 files in the folder, 4 documents —
    // two JATS articles, the PDF fixture and the text file.
    let mut sources: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_file() && is_supported(p))
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    sources.sort();
    assert_eq!(sources, ["a.xml", "b.jats", "notes.txt", "ruled_table.pdf"]);

    let _ = std::fs::remove_dir_all(&dir);
}
