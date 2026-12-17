//! Document intermediate representation (0.11, rung 5).
//!
//! A conversion produces a [`ConvertedIr`]: a flat reading-order list of
//! [`Node`]s plus the small amount of document-level render data Markdown
//! needs (page separator, embedded-math tail, title promotion and per-page
//! post-processing). The fast, surgical and non-PDF routes contribute one
//! [`Item::PageText`] per page (or per document); the full-structure route
//! contributes typed nodes from region dispatch.
//!
//! The Markdown renderer lives in [`crate::export::markdown`]. Rung 6 adds
//! JSON and chunk exporters on top of this model; until then the Markdown
//! string remains the source of truth and the IR is built alongside it.

use serde::de;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A bounding box in PDF points with a **top-left origin** (x grows right,
/// y grows down) — the convention layout regions, emitted bboxes and
/// `PdfSource::text_in_rect` use.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    /// Left edge.
    pub x0: f32,
    /// Top edge.
    pub y0: f32,
    /// Right edge.
    pub x1: f32,
    /// Bottom edge.
    pub y1: f32,
}

/// Where a node came from: its 0-based PDF page and, when known, its box in
/// PDF points (top-left origin — see [`BBox`]).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    /// 0-based page index.
    pub page: usize,
    /// Region or asset box in PDF points, when known.
    pub bbox: Option<BBox>,
}

/// Stable per-kind node identifier.
///
/// Internally a plain numeric value (kind in the top three bits, per-kind
/// counter in the low 29 bits); in JSON it is a JSON-pointer-style string
/// such as `#/texts/3`, `#/tables/0`, `#/formulas/1` or `#/pictures/2`.
/// Rust code works with the numeric newtype; the string form exists only on
/// the serialization boundary (rung 6's JSON exporter).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(u32);

const FAMILIES: [&str; 6] = [
    "pages", "texts", "captions", "tables", "formulas", "pictures",
];
const KIND_SHIFT: u32 = 29;
const INDEX_MASK: u32 = (1 << KIND_SHIFT) - 1;

impl NodeId {
    pub(crate) fn from_parts(kind: usize, index: u32) -> Self {
        Self(((kind as u32) << KIND_SHIFT) | (index & INDEX_MASK))
    }

    fn kind_index(self) -> usize {
        (self.0 >> KIND_SHIFT) as usize
    }

    fn index(self) -> u32 {
        self.0 & INDEX_MASK
    }

    fn pointer_string(self) -> String {
        let family = FAMILIES.get(self.kind_index()).copied().unwrap_or("nodes");
        format!("#/{family}/{}", self.index())
    }

    pub(crate) fn parse_pointer(s: &str) -> Option<Self> {
        let rest = s.strip_prefix("#/")?;
        let (family, index) = rest.rsplit_once('/')?;
        let kind = FAMILIES.iter().position(|f| *f == family)?;
        let index: u32 = index.parse().ok()?;
        if index > INDEX_MASK {
            return None;
        }
        Some(Self::from_parts(kind, index))
    }
}

impl Serialize for NodeId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.pointer_string())
    }
}

impl<'de> Deserialize<'de> for NodeId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::parse_pointer(&raw)
            .ok_or_else(|| de::Error::custom(format!("invalid node id: {raw}")))
    }
}

/// One item in the document IR.
///
/// Every variant carries the Markdown fragment it currently renders to;
/// [`Formula`](Item::Formula) and [`Picture`](Item::Picture) also carry the
/// cheap structured field available at emission time.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Item {
    /// A whole page (fast/surgical paths) or a whole non-PDF document.
    #[non_exhaustive]
    PageText {
        /// Markdown fragment.
        markdown: String,
    },
    /// A text block.
    #[non_exhaustive]
    Text {
        /// Markdown fragment.
        markdown: String,
    },
    /// A caption/footnote block.
    #[non_exhaustive]
    Caption {
        /// Markdown fragment.
        markdown: String,
    },
    /// A table block (GFM pipe table or the arm's fallback text).
    #[non_exhaustive]
    Table {
        /// Markdown fragment.
        markdown: String,
    },
    /// A formula-region block.
    #[non_exhaustive]
    Formula {
        /// Markdown fragment.
        markdown: String,
        /// Extracted LaTeX when the fragment is a standalone display block.
        latex: Option<String>,
    },
    /// A figure/image block.
    #[non_exhaustive]
    Picture {
        /// Markdown fragment.
        markdown: String,
        /// Link target when it could be read from the emitted image link.
        src: Option<String>,
    },
}

impl Item {
    pub(crate) fn family_index(&self) -> usize {
        match self {
            Item::PageText { .. } => 0,
            Item::Text { .. } => 1,
            Item::Caption { .. } => 2,
            Item::Table { .. } => 3,
            Item::Formula { .. } => 4,
            Item::Picture { .. } => 5,
        }
    }
}

/// One node in reading order.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    /// Stable per-kind id.
    pub id: NodeId,
    /// Payload.
    pub item: Item,
    /// Page/bbox provenance, when the route has one.
    pub provenance: Option<Provenance>,
}

/// One structured-math replacement pair for a typed page.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MathSplice {
    /// Text-layer needle to replace.
    pub needle: String,
    /// Emitted math block.
    pub replacement: String,
}

/// Post-processing the Markdown renderer applies to one page.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PageRender {
    /// 0-based page index this entry applies to.
    pub page: usize,
    /// Tagged/structured math replacements, in order.
    pub math_splices: Vec<MathSplice>,
    /// Math blocks that could not be placed inline (appended after splices).
    pub unplaced_math: Vec<String>,
    /// Whether pattern-based heading promotion runs on the page.
    pub promote_headings: bool,
    /// Code fences appended after heading promotion.
    pub code_blocks: Vec<String>,
    /// Unreferenced image gallery sources, each rendered as `![](src)\n`.
    pub gallery: Vec<String>,
}

/// One converted document in IR form (0.11, rung 5).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvertedIr {
    /// Nodes in reading order, grouped by consecutive page provenance.
    pub nodes: Vec<Node>,
    /// Separator inserted between page groups in rendered Markdown.
    pub page_separator: String,
    /// Whether document-title promotion runs after joining pages and tail.
    pub promote_title: bool,
    /// Embedded-math blocks appended after the joined pages.
    pub embedded_math_tail: Vec<String>,
    /// Per-page render operations, in page order.
    pub page_render: Vec<PageRender>,
}

impl Default for ConvertedIr {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            page_separator: "\n\n---\n\n".to_string(),
            promote_title: false,
            embedded_math_tail: Vec::new(),
            page_render: Vec::new(),
        }
    }
}

/// Crate-private node payload before ids and provenance pages are attached.
pub(crate) struct NodeDraft {
    pub(crate) item: Item,
    pub(crate) bbox: Option<BBox>,
}

/// Display LaTeX from a standalone `$$…$$` Markdown block, when it is one.
pub(crate) fn display_latex_from_markdown(markdown: &str) -> Option<String> {
    if let Some(inner) = markdown
        .strip_prefix("$$\n")
        .and_then(|s| s.strip_suffix("\n$$"))
    {
        return Some(inner.to_string());
    }
    markdown
        .strip_prefix("$$")
        .and_then(|s| s.strip_suffix("$$"))
        .map(str::to_string)
}

/// Image link target from a Markdown image fragment (`![alt](src)`).
pub(crate) fn picture_src_from_markdown(markdown: &str) -> Option<String> {
    let (_, rest) = markdown.rsplit_once("](")?;
    rest.strip_suffix(')').map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_ids_serialize_as_kind_pointers_and_round_trip() {
        let text = NodeId::from_parts(1, 3);
        let table = NodeId::from_parts(3, 0);
        let formula = NodeId::from_parts(4, 1);
        let picture = NodeId::from_parts(5, 2);
        assert_eq!(
            serde_json::to_string(&text).unwrap(),
            "\"#/texts/3\"",
            "text id pointer"
        );
        assert_eq!(
            serde_json::to_string(&table).unwrap(),
            "\"#/tables/0\"",
            "table id pointer"
        );
        assert_eq!(
            serde_json::to_string(&formula).unwrap(),
            "\"#/formulas/1\"",
            "formula id pointer"
        );
        assert_eq!(
            serde_json::to_string(&picture).unwrap(),
            "\"#/pictures/2\"",
            "picture id pointer"
        );
        for id in [text, table, formula, picture] {
            let json = serde_json::to_string(&id).unwrap();
            let back: NodeId = serde_json::from_str(&json).unwrap();
            assert_eq!(back, id, "round trip {json}");
        }
        // Per-kind counters: same index, different families stay distinct.
        assert_ne!(NodeId::from_parts(1, 0), NodeId::from_parts(3, 0));
        assert_eq!(NodeId::from_parts(1, 0).index(), 0);
        assert_eq!(NodeId::from_parts(1, 0).kind_index(), 1);
    }

    #[test]
    fn invalid_node_id_pointers_are_refused() {
        let too_big = format!("#/texts/{}", INDEX_MASK as u64 + 1);
        let bad = [
            "texts/3",
            "#/unknown/0",
            "#/texts/x",
            "#/texts/",
            too_big.as_str(),
        ];
        for bad in bad {
            let err = serde_json::from_str::<NodeId>(&format!("\"{bad}\""));
            assert!(err.is_err(), "expected refusal for {bad}");
        }
    }

    #[test]
    fn item_structured_fields_extract_cheaply() {
        assert_eq!(
            display_latex_from_markdown("$$\nx = y\n$$").as_deref(),
            Some("x = y")
        );
        assert_eq!(display_latex_from_markdown("prose"), None);
        assert_eq!(
            picture_src_from_markdown("![Figure 1](assets/p0/crop0.png)").as_deref(),
            Some("assets/p0/crop0.png")
        );
        assert_eq!(picture_src_from_markdown("plain"), None);
    }

    #[test]
    fn default_ir_has_the_page_separator_and_no_nodes() {
        let ir = ConvertedIr::default();
        assert_eq!(ir.page_separator, "\n\n---\n\n");
        assert!(ir.nodes.is_empty());
        assert!(ir.embedded_math_tail.is_empty());
        assert!(ir.page_render.is_empty());
        assert!(!ir.promote_title);
    }
}
