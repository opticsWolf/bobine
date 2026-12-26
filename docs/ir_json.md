# `bobine-ir` JSON document (0.13.2)

Schema version 1 was introduced in 0.11.0 and is unchanged in 0.12.0, 0.13.0, 0.13.1, and 0.13.2.
`bobine::export::json` exports a `ConvertedIr` as a small versioned envelope:

```json
{
  "schema": "bobine-ir",
  "version": 1,
  "ir": {
    "nodes": [
      {
        "id": "#/texts/0",
        "item": {
          "Text": {
            "markdown": "# Intro\n\nHello"
          }
        },
        "provenance": {
          "page": 0,
          "bbox": {
            "x0": 72.0,
            "y0": 72.0,
            "x1": 540.0,
            "y1": 790.0
          }
        }
      }
    ],
    "page_separator": "\n\n---\n\n",
    "promote_title": false,
    "embedded_math_tail": [],
    "page_render": []
  }
}
```

## Envelope

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | Always `"bobine-ir"` (`export::json::SCHEMA`). |
| `version` | integer | Schema version, currently `1` (`export::json::VERSION`). |
| `ir` | object | The `ConvertedIr` serialization (`nodes`, `page_separator`, `promote_title`, `embedded_math_tail`, `page_render`). |

`export::json::from_json(&Value)` and `from_json_str(&str)` refuse an unknown
schema or version with a clear error instead of guessing a shape.

## IR fields

- **`nodes`** — reading-order list of `Node { id, item, provenance }`.
  `id` is a per-kind JSON pointer string (`#/pages/0`, `#/texts/3`,
  `#/captions/0`, `#/tables/0`, `#/formulas/1`, `#/pictures/2`); it
  deserializes back to the numeric Rust `NodeId`. `item` is externally tagged
  (`PageText`, `Text`, `Caption`, `Table`, `Formula`, `Picture`) and carries
  the Markdown fragment plus cheap structured fields where available
  (`Formula.latex`, `Picture.src`). `provenance` is `null` or
  `{ "page": 0-based, "bbox": { x0, y0, x1, y1 } | null }` in PDF points
  (top-left origin).
- **`page_separator`** — Markdown inserted between page groups
  (default `"\n\n---\n\n"`).
- **`promote_title`** — whether document-title promotion runs after joining.
- **`embedded_math_tail`** — Markdown blocks appended after the joined pages.
- **`page_render`** — per-page render operations: `page`, `math_splices`
  (`needle` → `replacement`), `unplaced_math`, `promote_headings`,
  `code_blocks` and `gallery` (unreferenced image sources).

`export::markdown::render_markdown(&from_json(&doc)?)` reproduces the
converted Markdown byte for byte, and the chunk exporter
(`export::chunks::to_chunks`) reads the same IR. The CLI writes the envelope
pretty-printed as `<stem>.json`.
