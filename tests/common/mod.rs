//! Shared integration-test assertions for the IR (0.11, rung 5).

use bobine::ConvertedIr;

/// The IR renders byte-for-byte back to the converted Markdown, serializes to
/// JSON with string `#/kind/n` ids, and deserializes to an equal IR.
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
