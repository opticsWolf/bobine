//! Shared integration-test assertions for the IR (0.11, rung 5–6).

use bobine::ConvertedIr;
use bobine::export::{chunks, json};

/// The IR renders byte-for-byte back to the converted Markdown, serializes to
/// the `bobine-ir` JSON envelope (string `#/kind/n` ids), deserializes to an
/// equal IR that renders the same Markdown, and chunks without losing content.
pub fn assert_ir_consistency(ir: &ConvertedIr, markdown: &str) {
    assert_eq!(
        bobine::export::markdown::render_markdown(ir),
        markdown,
        "render_markdown(ir) must equal the converted markdown"
    );
    let json = serde_json::to_value(ir).expect("IR serializes to JSON");
    assert_ids_are_pointer_strings(&json["nodes"]);
    let back: ConvertedIr = serde_json::from_value(json).expect("IR deserializes from JSON");
    assert_eq!(&back, ir, "IR JSON round trip must equal the original");

    let exported = json::to_json(ir);
    assert_eq!(exported["schema"], json::SCHEMA);
    assert_eq!(exported["version"], json::VERSION);
    assert_ids_are_pointer_strings(&exported["ir"]["nodes"]);
    let from_export = json::from_json(&exported).expect("bobine-ir JSON deserializes");
    assert_eq!(
        &from_export, ir,
        "from_json(to_json(ir)) must equal the original IR"
    );
    assert_eq!(
        bobine::export::markdown::render_markdown(&from_export),
        markdown,
        "render_markdown(from_json(to_json(ir))) must equal the markdown"
    );

    let expected: Vec<char> = markdown.chars().filter(|c| !c.is_whitespace()).collect();
    for opts in [
        chunks::ChunkOpts::default(),
        chunks::ChunkOpts::default()
            .with_max_chars(120)
            .with_split_on_headings(false),
    ] {
        let chunks = chunks::to_chunks(ir, &opts);
        let joined = chunks
            .iter()
            .map(|chunk| chunk.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let actual: Vec<char> = joined.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(
            actual, expected,
            "chunk content must preserve every non-whitespace char in order (max_chars={})",
            opts.max_chars
        );
    }
}

fn assert_ids_are_pointer_strings(nodes: &serde_json::Value) {
    let nodes = nodes.as_array().expect("IR nodes is an array");
    for (i, node) in nodes.iter().enumerate() {
        let id = node["id"]
            .as_str()
            .unwrap_or_else(|| panic!("node {i} id is not a JSON string: {}", node["id"]));
        let rest = id
            .strip_prefix("#/")
            .unwrap_or_else(|| panic!("node {i} id lacks #/ prefix: {id}"));
        let (family, index) = rest
            .split_once('/')
            .unwrap_or_else(|| panic!("node {i} id lacks family/index: {id}"));
        assert!(
            !family.is_empty()
                && !family.contains('/')
                && !index.is_empty()
                && index.chars().all(|c| c.is_ascii_digit()),
            "node {i} id is not #/kind/n: {id}"
        );
    }
}
