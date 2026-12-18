//! Input format detection: the one place that decides how a source is parsed.
//!
//! Before this module the decision was made twice — an extension match in
//! `converter.rs` (`route_for`) and an extension-plus-`<article>`-sniff match
//! in `pipeline.rs` (`is_supported`) — so "supported" and "the converter will
//! parse it" could drift. [`InputFormat`] is the decision, and every dispatch
//! point asks it: [`HybridConverter::convert`](crate::converter::HybridConverter::convert),
//! [`is_supported`](crate::pipeline::is_supported),
//! [`HybridConverter::convert_bytes`](crate::converter::HybridConverter::convert_bytes),
//! the Excel sheet siblings and the ingest page count.
//!
//! # Rules
//!
//! Content first, extension as the tie-breaker:
//!
//! 1. A file that opens with `%PDF-` (after an optional BOM and whitespace) is
//!    a PDF, whatever the extension says. A source with no extension may also
//!    carry other junk before the header inside the first 1 KiB.
//! 2. A ZIP container (`PK\x03\x04`) is OOXML: `.docx`/`.xlsx`/`.pptx` name
//!    theirs, and any other extension is refused — text that happens to be a
//!    zip is not a document, and peeking inside would need a zip dependency.
//! 3. An OLE2 compound file (`D0 CF 11 E0 A1 B1 1A E1`) is a legacy Office
//!    document, named by `.doc`/`.xls`/`.ppt`; any other extension is refused.
//! 4. An extension that names a structured format (`.pdf`, the six Office
//!    ones) with no matching magic keeps that format: the backend reports its
//!    own parse error, which is more useful than "not text". A broken PDF does
//!    not silently become a Markdown file full of bytes.
//! 5. `.xml`/`.jats` is [`InputFormat::Jats`] when its root element is
//!    `<article>`, and otherwise falls through to the text rule.
//! 6. Everything else is [`InputFormat::Text`] when it looks like text, and
//!    [`BobineError::UnsupportedFormat`] when it looks binary. **Unknown text
//!    keeps converting**: `.rs`, `.csv`, `.json`, `.html` and files with no
//!    extension are text.

use std::path::Path;

use crate::error::{BobineError, Result};

/// Leading bytes detection reads for magic numbers.
pub(crate) const MAGIC_PROBE_BYTES: usize = 8 * 1024;

/// For a source with no extension, `%PDF-` is searched in this leading window:
/// a few producers emit junk before the header.
const PDF_HEADER_WINDOW: usize = 1024;

/// Bytes [`binaryornot_rs::check::is_binary_string`] classifies.
///
/// This is that crate's own `CHUNK_SIZE`, so the text/binary answer agrees with
/// [`HybridConverter::convert_text`](crate::converter::HybridConverter::convert_text)
/// (which reads the same 512 bytes from the file) on the same input.
const BINARY_PROBE_BYTES: usize = 512;

/// ZIP local-file header, the first bytes of every OOXML package.
const ZIP_MAGIC: &[u8] = b"PK\x03\x04";

/// OLE2 compound-file signature: `.doc`, `.xls`, `.ppt` and friends.
const OLE2_MAGIC: &[u8] = &[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

/// How a source is parsed.
///
/// `#[non_exhaustive]`: a later release can name a format (HTML, EPUB) without a
/// breaking release. Match with a `_` arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InputFormat {
    /// PDF (pdf_oxide).
    Pdf,
    /// Word OOXML (office_oxide).
    Docx,
    /// Excel OOXML — also gains per-sheet csv/json siblings.
    Xlsx,
    /// PowerPoint OOXML.
    Pptx,
    /// Word 97-2003 (OLE2).
    Doc,
    /// Excel 97-2003 (OLE2) — also gains per-sheet csv/json siblings.
    Xls,
    /// PowerPoint 97-2003 (OLE2).
    Ppt,
    /// Publisher JATS XML: formulas, tables and figures as structure.
    Jats,
    /// Plain text, read as UTF-8. The fallback for anything that is not
    /// binary.
    Text,
}

impl InputFormat {
    /// The stable snake_case name, the same string serde emits and Python's
    /// `detect_format` returns.
    pub fn as_str(self) -> &'static str {
        match self {
            InputFormat::Pdf => "pdf",
            InputFormat::Docx => "docx",
            InputFormat::Xlsx => "xlsx",
            InputFormat::Pptx => "pptx",
            InputFormat::Doc => "doc",
            InputFormat::Xls => "xls",
            InputFormat::Ppt => "ppt",
            InputFormat::Jats => "jats",
            InputFormat::Text => "text",
        }
    }

    /// True for the six Office formats (OOXML and legacy OLE2).
    pub fn is_office(self) -> bool {
        matches!(
            self,
            InputFormat::Docx
                | InputFormat::Xlsx
                | InputFormat::Pptx
                | InputFormat::Doc
                | InputFormat::Xls
                | InputFormat::Ppt
        )
    }

    /// True for the two workbook formats, the ones that also produce per-sheet
    /// csv/json siblings.
    pub fn is_spreadsheet(self) -> bool {
        matches!(self, InputFormat::Xlsx | InputFormat::Xls)
    }

    /// Detect the format of a file on disk.
    ///
    /// Applies the global input-size limit before reading anything, then reads
    /// at most the first 8 KiB for the magic numbers (a `.xml`/`.jats`
    /// candidate is read in full to see its root element — a size-checked
    /// read). [`BobineError::UnsupportedFormat`] means the content is not a
    /// document bobine can convert, [`BobineError::Io`] that it could not be
    /// read.
    pub fn detect(path: &Path) -> Result<InputFormat> {
        crate::input_limits::ensure_input_file_size(path)?;
        let head = read_head(path)?;
        classify(
            extension_of_path(path).as_deref(),
            &path.display().to_string(),
            &head,
            &mut || std::fs::read(path).map_err(BobineError::Io),
        )
    }

    /// [`detect`](Self::detect) for an in-memory buffer.
    ///
    /// `name` supplies the extension hint (a file name, a path tail or a bare
    /// `notes.txt`); the bytes supply the content, under the same rules and the
    /// same input-size limit as [`detect`](Self::detect).
    pub fn detect_bytes(name: &str, bytes: &[u8]) -> Result<InputFormat> {
        crate::input_limits::ensure_input_bytes_size(name, bytes.len() as u64)?;
        let head = &bytes[..bytes.len().min(MAGIC_PROBE_BYTES)];
        classify(extension_of_name(name).as_deref(), name, head, &mut || {
            Ok(bytes.to_vec())
        })
    }
}

impl std::fmt::Display for InputFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Lowercase extension of `name`, without the dot. `None` when there is none.
pub(crate) fn extension_of_name(name: &str) -> Option<String> {
    Path::new(name)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
}

/// [`extension_of_name`] for a path, the form the pipeline has in hand.
pub(crate) fn extension_of_path(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
}

/// The OOXML package a ZIP container holds, named by its extension.
///
/// Anything else — a plain `.zip`, a `.doc` holding docx bytes, a nameless
/// buffer — is refused: peeking inside the archive would mean a zip
/// dependency, and a zip that nobody named is not a document.
fn zip_package(ext: Option<&str>) -> Option<InputFormat> {
    match ext {
        Some("docx") => Some(InputFormat::Docx),
        Some("xlsx") => Some(InputFormat::Xlsx),
        Some("pptx") => Some(InputFormat::Pptx),
        _ => None,
    }
}

/// The legacy Office document an OLE2 compound file holds, named by its
/// extension. `.doc`/`.xls`/`.ppt` only, same reasoning as [`zip_package`].
fn ole2_document(ext: Option<&str>) -> Option<InputFormat> {
    match ext {
        Some("doc") => Some(InputFormat::Doc),
        Some("xls") => Some(InputFormat::Xls),
        Some("ppt") => Some(InputFormat::Ppt),
        _ => None,
    }
}

/// The format an extension names on its own, before any content is read.
///
/// The rule-4 fallback: a file that claims a structured format keeps it even
/// when its magic does not confirm it, so the backend reports the parse error.
fn format_named_by_extension(ext: Option<&str>) -> Option<InputFormat> {
    match ext.unwrap_or_default() {
        "pdf" => Some(InputFormat::Pdf),
        "docx" => Some(InputFormat::Docx),
        "xlsx" => Some(InputFormat::Xlsx),
        "pptx" => Some(InputFormat::Pptx),
        "doc" => Some(InputFormat::Doc),
        "xls" => Some(InputFormat::Xls),
        "ppt" => Some(InputFormat::Ppt),
        _ => None,
    }
}

/// Read at most [`MAGIC_PROBE_BYTES`] from the front of `path`.
fn read_head(path: &Path) -> Result<Vec<u8>> {
    use std::io::Read;

    let file = std::fs::File::open(path).map_err(BobineError::Io)?;
    let mut head = Vec::with_capacity(MAGIC_PROBE_BYTES);
    file.take(MAGIC_PROBE_BYTES as u64)
        .read_to_end(&mut head)
        .map_err(BobineError::Io)?;
    Ok(head)
}

/// The detection table itself, shared by the path and the in-memory entry
/// points.
///
/// `full` reads the whole source; it is only called for an `.xml`/`.jats`
/// candidate that reached the root-element rule.
fn classify(
    ext: Option<&str>,
    name: &str,
    head: &[u8],
    full: &mut dyn FnMut() -> Result<Vec<u8>>,
) -> Result<InputFormat> {
    // 1. A PDF header wins over the extension: a paper saved as `paper.txt`
    //    (or with no extension at all) is still a PDF.
    if has_pdf_header(ext, head) {
        return Ok(InputFormat::Pdf);
    }

    // 2. OOXML is a zip; the extension says which package it is.
    if head.starts_with(ZIP_MAGIC) {
        return zip_package(ext).ok_or_else(|| {
            unsupported(format!(
                "{name}: ZIP container, but the extension {:?} is not .docx/.xlsx/.pptx",
                ext.unwrap_or_default()
            ))
        });
    }

    // 3. Legacy Office is an OLE2 compound file, same rule.
    if head.starts_with(OLE2_MAGIC) {
        return ole2_document(ext).ok_or_else(|| {
            unsupported(format!(
                "{name}: OLE2 compound file, but the extension {:?} is not .doc/.xls/.ppt",
                ext.unwrap_or_default()
            ))
        });
    }

    // 4. A structured extension whose magic did not match keeps its format, so
    //    the backend reports the real parse error: `.pdf` is the interesting
    //    case, but a `.docx` that is not a zip lands here too.
    if let Some(format) = format_named_by_extension(ext) {
        return Ok(format);
    }

    // 5. JATS is decided by the root element, not the extension.
    if matches!(ext, Some("xml") | Some("jats")) {
        let all = full()?;
        if std::str::from_utf8(&all).is_ok_and(looks_like_jats_article) {
            return Ok(InputFormat::Jats);
        }
    }

    // 6. Text or binary. Unknown text keeps converting.
    let probe = &head[..head.len().min(BINARY_PROBE_BYTES)];
    let binary = ext.is_some_and(binaryornot_rs::extensions::has_binary_extension)
        || binaryornot_rs::check::is_binary_string(probe);
    if binary {
        return Err(unsupported(format!("binary file, not text: {name}")));
    }
    Ok(InputFormat::Text)
}

/// Whether `head` is a PDF by its header.
///
/// The header must open the file (after an optional UTF-8 BOM and
/// whitespace). Only a source with no extension may carry junk before it
/// inside the first 1 KiB, which some producers emit: for a named file that
/// search would turn every `.md` or `.rs` that *mentions* `%PDF-` near its
/// top into a PDF.
fn has_pdf_header(ext: Option<&str>, head: &[u8]) -> bool {
    const HEADER: &[u8] = b"%PDF-";
    let body = head.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(head);
    let start = body
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(body.len());
    if body[start..].starts_with(HEADER) {
        return true;
    }
    ext.is_none()
        && head[..head.len().min(PDF_HEADER_WINDOW)]
            .windows(HEADER.len())
            .any(|w| w == HEADER)
}

/// True when `xml` parses and its root element is JATS `<article>`.
///
/// A generic `<config>`, `<feed>` or HTML document is not a JATS article: it
/// takes the text fallback instead of failing in the JATS parser. Publisher
/// files almost always carry a `<!DOCTYPE article PUBLIC ...>` declaration,
/// which `roxmltree` rejects, so it is stripped exactly as the JATS parser
/// strips it — detection and parsing must agree on what an article is.
pub(crate) fn looks_like_jats_article(xml: &str) -> bool {
    let xml = crate::jats::strip_doctype(xml);
    roxmltree::Document::parse(&xml)
        .ok()
        .map(|document| document.root_element().tag_name().name() == "article")
        .unwrap_or(false)
}

fn unsupported(message: String) -> BobineError {
    BobineError::UnsupportedFormat(message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdf_magic_beats_the_extension() {
        let bytes = b"%PDF-1.7\n%...\n";
        assert_eq!(
            InputFormat::detect_bytes("paper.txt", bytes).unwrap(),
            InputFormat::Pdf
        );
        assert_eq!(
            InputFormat::detect_bytes("paper", bytes).unwrap(),
            InputFormat::Pdf
        );
        // Whitespace before the header is fine for any name ...
        let mut padded = vec![b'\n'; 30];
        padded.extend_from_slice(bytes);
        assert_eq!(
            InputFormat::detect_bytes("scan.txt", &padded).unwrap(),
            InputFormat::Pdf
        );
        // ... other junk only for a nameless source.
        let mut junk = b"HTTP/1.1 200 OK\r\n\r\n".to_vec();
        junk.extend_from_slice(bytes);
        assert_eq!(
            InputFormat::detect_bytes("scan", &junk).unwrap(),
            InputFormat::Pdf
        );
    }

    #[test]
    fn text_that_mentions_the_pdf_header_stays_text() {
        let doc = b"# PDF notes\n\nEvery PDF starts with `%PDF-1.7`.\n";
        for name in ["notes.md", "format.rs", "notes.txt"] {
            assert_eq!(
                InputFormat::detect_bytes(name, doc).unwrap(),
                InputFormat::Text,
                "{name}"
            );
        }
    }

    #[test]
    fn zip_and_ole2_containers_are_named_by_extension() {
        let zip = b"PK\x03\x04rest of the package";
        assert_eq!(
            InputFormat::detect_bytes("book.docx", zip).unwrap(),
            InputFormat::Docx
        );
        assert_eq!(
            InputFormat::detect_bytes("book.xlsx", zip).unwrap(),
            InputFormat::Xlsx
        );
        assert_eq!(
            InputFormat::detect_bytes("slides.pptx", zip).unwrap(),
            InputFormat::Pptx
        );
        assert!(InputFormat::detect_bytes("book.txt", zip).is_err());
        assert!(InputFormat::detect_bytes("book.zip", zip).is_err());
        // A zip is not the legacy format, even when the extension says so.
        assert!(InputFormat::detect_bytes("book.doc", zip).is_err());

        let mut ole2 = OLE2_MAGIC.to_vec();
        ole2.extend_from_slice(b"\0\0\0\0");
        assert_eq!(
            InputFormat::detect_bytes("old.doc", &ole2).unwrap(),
            InputFormat::Doc
        );
        assert_eq!(
            InputFormat::detect_bytes("old.xls", &ole2).unwrap(),
            InputFormat::Xls
        );
        assert_eq!(
            InputFormat::detect_bytes("old.ppt", &ole2).unwrap(),
            InputFormat::Ppt
        );
        // ... and an OLE2 file is not an OOXML one, or a PDF, either.
        assert!(InputFormat::detect_bytes("old.docx", &ole2).is_err());
        assert!(InputFormat::detect_bytes("old.pdf", &ole2).is_err());
    }

    #[test]
    fn a_structured_extension_survives_a_missing_magic() {
        // Rule 4: the backend reports its own parse error.
        for (name, expected) in [
            ("broken.pdf", InputFormat::Pdf),
            ("broken.docx", InputFormat::Docx),
            ("broken.xlsx", InputFormat::Xlsx),
            ("broken.pptx", InputFormat::Pptx),
            ("broken.doc", InputFormat::Doc),
            ("broken.xls", InputFormat::Xls),
            ("broken.ppt", InputFormat::Ppt),
        ] {
            assert_eq!(
                InputFormat::detect_bytes(name, b"not that kind of file\n").unwrap(),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn jats_needs_an_article_root() {
        let article = "<?xml version=\"1.0\"?>\n<article><front/></article>\n";
        assert_eq!(
            InputFormat::detect_bytes("a.xml", article.as_bytes()).unwrap(),
            InputFormat::Jats
        );
        assert_eq!(
            InputFormat::detect_bytes("a.jats", article.as_bytes()).unwrap(),
            InputFormat::Jats
        );
        assert_eq!(
            InputFormat::detect_bytes("config.xml", b"<config><x/></config>\n").unwrap(),
            InputFormat::Text
        );
        // Publisher files carry a DOCTYPE; the parser strips it, so detection
        // must too, or a real article would fall through to the text rule.
        let with_doctype = "<?xml version=\"1.0\"?>\n<!DOCTYPE article PUBLIC \"-//NLM//DTD JATS (Z39.96) Journal Publishing DTD v1.1 20151215//EN\" \"http://jats.nlm.nih.gov/publishing/1.1/JATS-journalpublishing1.dtd\">\n<article><front/></article>\n";
        assert_eq!(
            InputFormat::detect_bytes("publisher.xml", with_doctype.as_bytes()).unwrap(),
            InputFormat::Jats
        );
    }

    #[test]
    fn unknown_text_stays_text() {
        for name in [
            "notes.txt",
            "main.rs",
            "data.csv",
            "data.json",
            "page.html",
            "README",
            "notes.markdown",
        ] {
            assert_eq!(
                InputFormat::detect_bytes(name, b"# Heading\n\nsome prose\n").unwrap(),
                InputFormat::Text,
                "{name}"
            );
        }
        // A file that starts with `<` but is not XML-shaped is text too.
        assert_eq!(
            InputFormat::detect_bytes("snippet", b"<b>bold</b>\n").unwrap(),
            InputFormat::Text
        );
    }

    #[test]
    fn binary_is_refused() {
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
        assert!(InputFormat::detect_bytes("image.txt", png).is_err());
        assert!(InputFormat::detect_bytes("image.png", b"actually text\n").is_err());
    }

    #[test]
    fn names_and_classification() {
        assert_eq!(InputFormat::Pdf.as_str(), "pdf");
        assert_eq!(InputFormat::Jats.as_str(), "jats");
        assert_eq!(InputFormat::Text.as_str(), "text");
        assert!(InputFormat::Docx.is_office() && InputFormat::Ppt.is_office());
        assert!(!InputFormat::Jats.is_office() && !InputFormat::Text.is_office());
        assert!(InputFormat::Xls.is_spreadsheet() && InputFormat::Xlsx.is_spreadsheet());
        assert!(!InputFormat::Doc.is_spreadsheet());
        assert_eq!(
            serde_json::to_string(&InputFormat::Pptx).unwrap(),
            "\"pptx\""
        );
    }
}
