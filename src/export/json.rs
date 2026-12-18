//! JSON document exporter for the IR (0.11, rung 6).
//!
//! The exported document is a small versioned envelope: top-level `schema`
//! (`"bobine-ir"`) and `version` (`1`), then the [`ConvertedIr`] under `ir`.
//! Node ids use the rung-5 `#/kind/n` pointer strings. See
//! `docs/ir_json.md` for the shape and a complete example.

use serde_json::Value;

use crate::error::{BobineError, Result};
use crate::ir::ConvertedIr;

/// Name of the exported JSON document schema.
pub const SCHEMA: &str = "bobine-ir";

/// Version of the exported JSON document schema.
pub const VERSION: u64 = 1;

/// Wrap an IR in the versioned `bobine-ir` JSON envelope.
pub fn to_json(ir: &ConvertedIr) -> Value {
    let ir = serde_json::to_value(ir).expect("ConvertedIr serializes to JSON");
    serde_json::json!({
        "schema": SCHEMA,
        "version": VERSION,
        "ir": ir,
    })
}

/// Render an IR as a JSON string, compact when `pretty` is false.
pub fn to_json_string(ir: &ConvertedIr, pretty: bool) -> String {
    let value = to_json(ir);
    if pretty {
        serde_json::to_string_pretty(&value).expect("JSON value serializes")
    } else {
        serde_json::to_string(&value).expect("JSON value serializes")
    }
}

/// Read a `bobine-ir` JSON envelope back into a [`ConvertedIr`].
///
/// Unknown schemas and versions are refused with an error naming the expected
/// value, so a caller never silently interprets a different document shape.
pub fn from_json(value: &Value) -> Result<ConvertedIr> {
    check_envelope(value)?;
    let ir = value
        .get("ir")
        .ok_or_else(|| BobineError::Other("bobine-ir document is missing 'ir'".to_string()))?;
    serde_json::from_value(ir.clone())
        .map_err(|e| BobineError::Other(format!("invalid bobine-ir document: {e}")))
}

/// Read a `bobine-ir` JSON document from a string.
pub fn from_json_str(text: &str) -> Result<ConvertedIr> {
    let value: Value = serde_json::from_str(text)
        .map_err(|e| BobineError::Other(format!("invalid JSON in bobine-ir document: {e}")))?;
    from_json(&value)
}

fn check_envelope(value: &Value) -> Result<()> {
    let schema = value.get("schema").and_then(Value::as_str);
    if schema != Some(SCHEMA) {
        let got = schema.unwrap_or("<missing>");
        return Err(BobineError::Other(format!(
            "unsupported IR JSON schema '{got}' (expected '{SCHEMA}')"
        )));
    }
    let version = value.get("version").and_then(Value::as_u64);
    if version != Some(VERSION) {
        let got = version.map_or_else(|| "<missing>".to_string(), |v| v.to_string());
        return Err(BobineError::Other(format!(
            "unsupported bobine-ir version {got} (expected {VERSION})"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BBox, Item, MathSplice, Node, NodeId, PageRender, Provenance};

    fn sample_ir() -> ConvertedIr {
        let id = NodeId::parse_pointer("#/texts/0").unwrap();
        let table_id = NodeId::parse_pointer("#/tables/0").unwrap();
        ConvertedIr {
            nodes: vec![
                Node {
                    id,
                    item: Item::Text {
                        markdown: "# Intro\n\nHello".into(),
                    },
                    provenance: Some(Provenance {
                        page: 0,
                        bbox: Some(BBox {
                            x0: 1.0,
                            y0: 2.0,
                            x1: 3.0,
                            y1: 4.0,
                        }),
                    }),
                },
                Node {
                    id: table_id,
                    item: Item::Table {
                        markdown: "| a | b |\n|---|---|\n| 1 | 2 |".into(),
                    },
                    provenance: Some(Provenance {
                        page: 1,
                        bbox: None,
                    }),
                },
            ],
            page_separator: "\n\n---\n\n".into(),
            promote_title: false,
            embedded_math_tail: vec!["$$x=1$$".into()],
            page_render: vec![PageRender {
                page: 0,
                math_splices: vec![MathSplice {
                    needle: "x".into(),
                    replacement: "$x$".into(),
                }],
                ..Default::default()
            }],
        }
    }

    #[test]
    fn envelope_names_schema_and_version() {
        let value = to_json(&sample_ir());
        assert_eq!(value["schema"], "bobine-ir");
        assert_eq!(value["version"], 1);
        assert_eq!(value["ir"]["nodes"][0]["id"], "#/texts/0");
        assert_eq!(value["ir"]["nodes"][1]["id"], "#/tables/0");
    }

    #[test]
    fn json_round_trips_the_ir() {
        let ir = sample_ir();
        let back = from_json(&to_json(&ir)).unwrap();
        assert_eq!(back, ir);
        let text = to_json_string(&ir, false);
        assert!(!text.contains('\n'));
        let pretty = to_json_string(&ir, true);
        assert!(pretty.contains('\n'));
        assert_eq!(from_json_str(&pretty).unwrap(), ir);
    }

    #[test]
    fn unknown_schema_and_version_are_refused() {
        let ir = sample_ir();
        let mut value = to_json(&ir);
        value["schema"] = Value::String("something-else".into());
        let err = from_json(&value).unwrap_err().to_string();
        assert!(err.contains("unsupported IR JSON schema"), "{err}");
        assert!(err.contains("bobine-ir"), "{err}");

        let mut value = to_json(&ir);
        value["version"] = Value::from(2);
        let err = from_json(&value).unwrap_err().to_string();
        assert!(err.contains("unsupported bobine-ir version 2"), "{err}");
        assert!(err.contains("expected 1"), "{err}");

        let err = from_json(&serde_json::json!({})).unwrap_err().to_string();
        assert!(err.contains("schema"), "{err}");
    }

    #[test]
    fn missing_or_malformed_ir_is_refused() {
        let missing = serde_json::json!({"schema": "bobine-ir", "version": 1});
        let err = from_json(&missing).unwrap_err().to_string();
        assert!(err.contains("missing 'ir'"), "{err}");

        let bad = serde_json::json!({
            "schema": "bobine-ir",
            "version": 1,
            "ir": {"nodes": "nope"}
        });
        let err = from_json(&bad).unwrap_err().to_string();
        assert!(err.contains("invalid bobine-ir document"), "{err}");
    }
}
