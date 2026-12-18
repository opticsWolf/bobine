//! Markdown projection of the document IR (0.11, rung 5).
//!
//! [`render_markdown`] turns a [`ConvertedIr`] back into the exact Markdown
//! the conversion returned, including the document-level steps that used to
//! live in `converter.rs`: page joining, the embedded-math tail, image
//! galleries, structured-math splices and document-title promotion.

use crate::converter::{promote_document_title, promote_headings, splice};
use crate::ir::{ConvertedIr, Item, Node, PageRender};

/// Render an IR back to its Markdown string.
///
/// The render is byte-for-byte what the conversion returned: nodes on the
/// same page join with `"\n\n"`, consecutive pages join with
/// [`ConvertedIr::page_separator`], per-page operations run from
/// [`ConvertedIr::page_render`], the embedded-math tail is appended, and
/// title promotion runs last when [`ConvertedIr::promote_title`] is set.
pub fn render_markdown(ir: &ConvertedIr) -> String {
    let chunks = page_chunks(&ir.nodes);
    let pages: Vec<String> = chunks
        .iter()
        .map(|chunk| render_page_chunk(chunk, ir))
        .collect();
    let mut out = pages.join(&ir.page_separator);
    append_embedded_tail(&mut out, &ir.embedded_math_tail);
    if ir.promote_title {
        out = promote_document_title(&out);
    }
    out
}

/// One page's nodes (contiguous in reading order; `page` is `None` for a
/// non-PDF document node).
pub(crate) struct PageChunk<'a> {
    pub(crate) page: Option<usize>,
    pub(crate) nodes: Vec<&'a Node>,
}

pub(crate) fn node_page(node: &Node) -> Option<usize> {
    node.provenance.as_ref().map(|p| p.page)
}

pub(crate) fn page_chunks(nodes: &[Node]) -> Vec<PageChunk<'_>> {
    let mut chunks: Vec<PageChunk<'_>> = Vec::new();
    for node in nodes {
        let page = node_page(node);
        match chunks.last_mut() {
            Some(chunk) if chunk.page == page => chunk.nodes.push(node),
            _ => chunks.push(PageChunk {
                page,
                nodes: vec![node],
            }),
        }
    }
    chunks
}

fn item_markdown(item: &Item) -> &str {
    match item {
        Item::PageText { markdown }
        | Item::Text { markdown }
        | Item::Caption { markdown }
        | Item::Table { markdown }
        | Item::Formula { markdown, .. }
        | Item::Picture { markdown, .. } => markdown,
    }
}

pub(crate) fn render_page_chunk(chunk: &PageChunk<'_>, ir: &ConvertedIr) -> String {
    let mut md = chunk
        .nodes
        .iter()
        .map(|node| item_markdown(&node.item))
        .collect::<Vec<_>>()
        .join("\n\n");
    if let Some(render) = chunk
        .page
        .and_then(|page| ir.page_render.iter().find(|r| r.page == page))
    {
        md = apply_page_render(md, render);
    }
    md
}

fn apply_page_render(mut md: String, render: &PageRender) -> String {
    if !render.math_splices.is_empty() {
        let pairs: Vec<(String, String)> = render
            .math_splices
            .iter()
            .map(|s| (s.needle.clone(), s.replacement.clone()))
            .collect();
        md = splice(&md, &pairs);
    }
    if !render.unplaced_math.is_empty() {
        if !md.trim().is_empty() {
            md.push_str("\n\n");
        }
        md.push_str(&render.unplaced_math.join("\n\n"));
    }
    if render.promote_headings {
        md = promote_headings(&md);
    }
    for block in &render.code_blocks {
        md.push_str("\n\n");
        md.push_str(block);
    }
    append_gallery(&md, &render.gallery)
}

fn append_gallery(md: &str, sources: &[String]) -> String {
    if sources.is_empty() {
        return md.to_string();
    }
    let mut gallery = String::new();
    for src in sources {
        gallery.push_str(&format!("![]({src})\n"));
    }
    format!("{md}\n\n{gallery}")
}

fn append_embedded_tail(out: &mut String, tail: &[String]) {
    if tail.is_empty() {
        return;
    }
    if !out.trim().is_empty() {
        out.push_str("\n\n");
    }
    out.push_str(&tail.join("\n\n"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BBox, MathSplice, Node, NodeId, PageRender, Provenance};

    fn node(id: u32, item: Item, page: Option<usize>) -> Node {
        // IDs in unit tests only need to be distinct; production ids come
        // from the converter's per-kind counters.
        let id = NodeId::parse_pointer(&format!("#/texts/{id}")).unwrap();
        Node {
            id,
            item,
            provenance: page.map(|page| Provenance {
                page,
                bbox: Some(BBox {
                    x0: 1.0,
                    y0: 2.0,
                    x1: 3.0,
                    y1: 4.0,
                }),
            }),
        }
    }

    #[test]
    fn each_item_kind_renders_its_markdown_fragment() {
        let cases = [
            (
                0,
                Item::PageText {
                    markdown: "page".into(),
                },
                "page",
            ),
            (
                1,
                Item::Text {
                    markdown: "text".into(),
                },
                "text",
            ),
            (
                2,
                Item::Caption {
                    markdown: "cap".into(),
                },
                "cap",
            ),
            (
                3,
                Item::Table {
                    markdown: "| a |".into(),
                },
                "| a |",
            ),
            (
                4,
                Item::Formula {
                    markdown: "$$x$$".into(),
                    latex: Some("x".into()),
                },
                "$$x$$",
            ),
            (
                5,
                Item::Picture {
                    markdown: "![](a.png)".into(),
                    src: Some("a.png".into()),
                },
                "![](a.png)",
            ),
        ];
        for (id, item, expected) in cases {
            let ir = ConvertedIr {
                nodes: vec![node(id, item, Some(0))],
                ..Default::default()
            };
            assert_eq!(render_markdown(&ir), expected);
        }
    }

    #[test]
    fn pages_join_with_the_separator_and_nodes_join_with_blank_lines() {
        let ir = ConvertedIr {
            nodes: vec![
                node(
                    0,
                    Item::Text {
                        markdown: "a".into(),
                    },
                    Some(0),
                ),
                node(
                    1,
                    Item::Text {
                        markdown: "b".into(),
                    },
                    Some(0),
                ),
                node(
                    2,
                    Item::PageText {
                        markdown: "c".into(),
                    },
                    Some(1),
                ),
            ],
            ..Default::default()
        };
        assert_eq!(render_markdown(&ir), "a\n\nb\n\n---\n\nc");
    }

    #[test]
    fn page_render_applies_gallery_headings_code_and_math() {
        let ir = ConvertedIr {
            nodes: vec![node(
                0,
                Item::Text {
                    markdown: "1. Intro".into(),
                },
                Some(0),
            )],
            page_render: vec![PageRender {
                page: 0,
                math_splices: vec![MathSplice {
                    needle: "Intro".into(),
                    replacement: "$x$".into(),
                }],
                unplaced_math: vec!["$$y$$".into()],
                promote_headings: false,
                code_blocks: vec!["```\ncode\n```".into()],
                gallery: vec!["assets/p0/img0.png".into()],
            }],
            ..Default::default()
        };
        assert_eq!(
            render_markdown(&ir),
            "1. $x$\n\n$$y$$\n\n```\ncode\n```\n\n![](assets/p0/img0.png)\n"
        );
    }

    #[test]
    fn embedded_tail_and_title_promotion_run_after_the_pages() {
        let ir = ConvertedIr {
            nodes: vec![node(
                0,
                Item::PageText {
                    markdown: "A Bare Document Title\n\nbody".into(),
                },
                Some(0),
            )],
            embedded_math_tail: vec!["$$z$$".into()],
            promote_title: true,
            ..Default::default()
        };
        assert_eq!(
            render_markdown(&ir),
            "# A Bare Document Title\n\nbody\n\n$$z$$"
        );
    }
}
