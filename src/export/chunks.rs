//! Chunk exporter for the IR (0.11, rung 6).
//!
//! [`to_chunks`] turns a [`ConvertedIr`] into retrieval-sized Markdown chunks,
//! each carrying the heading path in force, the source page numbers and the
//! contributing IR node ids. Blocks are split on blank lines (never inside a
//! fenced code block, a `$$` display-math block, a table or a paragraph); an
//! oversized block becomes its own chunk instead of being cut mid-way.

use serde::{Deserialize, Serialize};

use crate::converter::promote_document_title;
use crate::ir::{ConvertedIr, Item, Node, NodeId};

use super::markdown::{node_page, page_chunks, render_page_chunk};

/// Options for [`to_chunks`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkOpts {
    /// Soft target for a chunk's text length in characters (default 2000).
    pub max_chars: usize,
    /// Start a new chunk at every ATX heading (default true).
    pub split_on_headings: bool,
}

impl Default for ChunkOpts {
    fn default() -> Self {
        Self {
            max_chars: 2000,
            split_on_headings: true,
        }
    }
}

impl ChunkOpts {
    /// Builder form of [`ChunkOpts::max_chars`].
    pub fn with_max_chars(mut self, max_chars: usize) -> Self {
        self.max_chars = max_chars;
        self
    }

    /// Builder form of [`ChunkOpts::split_on_headings`].
    pub fn with_split_on_headings(mut self, split_on_headings: bool) -> Self {
        self.split_on_headings = split_on_headings;
        self
    }
}

/// One chunk of document Markdown with its structural metadata.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    /// Markdown text of the chunk.
    pub text: String,
    /// Heading path in force at the start of the chunk (outermost first).
    pub heading_path: Vec<String>,
    /// Source page numbers (0-based), in encounter order and deduplicated.
    pub pages: Vec<usize>,
    /// Contributing IR node ids, in encounter order and deduplicated.
    pub source: Vec<NodeId>,
}

/// Split an IR into Markdown chunks with heading paths, pages and sources.
pub fn to_chunks(ir: &ConvertedIr, opts: &ChunkOpts) -> Vec<Chunk> {
    let blocks = collect_blocks(ir);
    let mut headings: Vec<(usize, String)> = Vec::new();
    let mut builder = ChunkBuilder::default();
    let mut chunks = Vec::new();
    for block in blocks {
        let heading = heading_of(&block);
        if let Some((level, title)) = heading.as_ref() {
            if opts.split_on_headings && !builder.is_empty() {
                builder.flush(&mut chunks);
            }
            update_heading_path(&mut headings, *level, title);
        }
        let len = block.text.chars().count();
        if !builder.is_empty() && builder.char_count + 2 + len > opts.max_chars {
            builder.flush(&mut chunks);
        }
        let oversized = len > opts.max_chars;
        builder.push(block, &headings);
        if oversized {
            builder.flush(&mut chunks);
        }
    }
    builder.flush(&mut chunks);
    chunks
}

fn update_heading_path(stack: &mut Vec<(usize, String)>, level: usize, title: &str) {
    while stack.last().is_some_and(|(l, _)| *l >= level) {
        stack.pop();
    }
    stack.push((level, title.to_string()));
}

fn heading_of(block: &Block) -> Option<(usize, String)> {
    if !block.heading_eligible {
        return None;
    }
    let first = block.text.lines().next()?;
    parse_atx_heading(first)
}

#[derive(Default)]
struct ChunkBuilder {
    texts: Vec<String>,
    heading_path: Vec<String>,
    pages: Vec<usize>,
    sources: Vec<NodeId>,
    char_count: usize,
}

impl ChunkBuilder {
    fn is_empty(&self) -> bool {
        self.texts.is_empty()
    }

    fn push(&mut self, block: Block, headings: &[(usize, String)]) {
        if self.texts.is_empty() {
            self.heading_path = headings.iter().map(|(_, title)| title.clone()).collect();
        }
        self.char_count += block.text.chars().count() + usize::from(!self.texts.is_empty()) * 2;
        self.texts.push(block.text);
        if let Some(page) = block.page {
            if !self.pages.contains(&page) {
                self.pages.push(page);
            }
        }
        for id in block.source {
            if !self.sources.contains(&id) {
                self.sources.push(id);
            }
        }
    }

    fn flush(&mut self, out: &mut Vec<Chunk>) {
        if self.texts.is_empty() {
            return;
        }
        let text = self.texts.join("\n\n");
        self.texts.clear();
        self.char_count = 0;
        out.push(Chunk {
            text,
            heading_path: std::mem::take(&mut self.heading_path),
            pages: std::mem::take(&mut self.pages),
            source: std::mem::take(&mut self.sources),
        });
    }
}

struct Block {
    text: String,
    page: Option<usize>,
    source: Vec<NodeId>,
    heading_eligible: bool,
}

fn collect_blocks(ir: &ConvertedIr) -> Vec<Block> {
    let mut blocks = Vec::new();
    for (index, group) in page_chunks(&ir.nodes).into_iter().enumerate() {
        if index > 0 {
            push_separator(&mut blocks, &ir.page_separator);
        }
        collect_group(ir, &group, &mut blocks);
    }
    for tail in &ir.embedded_math_tail {
        push_text_block(&mut blocks, tail, None, Vec::new(), false);
    }
    if ir.promote_title {
        apply_title_promotion(&mut blocks);
    }
    blocks
}

fn push_separator(blocks: &mut Vec<Block>, separator: &str) {
    let text = separator.trim();
    if text.is_empty() {
        return;
    }
    blocks.push(Block {
        text: text.to_string(),
        page: None,
        source: Vec::new(),
        heading_eligible: false,
    });
}

fn item_is_text(item: &Item) -> bool {
    matches!(item, Item::PageText { .. } | Item::Text { .. })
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

fn collect_group(
    ir: &ConvertedIr,
    group: &super::markdown::PageChunk<'_>,
    blocks: &mut Vec<Block>,
) {
    let has_render = group
        .page
        .is_some_and(|page| ir.page_render.iter().any(|r| r.page == page));
    if has_render {
        let markdown = render_page_chunk(group, ir);
        let eligible = group.nodes.iter().any(|node| item_is_text(&node.item));
        let sources: Vec<NodeId> = group.nodes.iter().map(|node| node.id).collect();
        for raw in parse_markdown_blocks(&markdown) {
            blocks.push(Block {
                text: raw.text,
                page: group.page,
                source: sources.clone(),
                heading_eligible: eligible && !raw.skip_headings,
            });
        }
        return;
    }
    for node in &group.nodes {
        push_node_blocks(blocks, node);
    }
}

fn push_node_blocks(blocks: &mut Vec<Block>, node: &Node) {
    let markdown = item_markdown(&node.item);
    let page = node_page(node);
    if item_is_text(&node.item) {
        for raw in parse_markdown_blocks(markdown) {
            blocks.push(Block {
                text: raw.text,
                page,
                source: vec![node.id],
                heading_eligible: !raw.skip_headings,
            });
        }
    } else {
        push_text_block(blocks, markdown, page, vec![node.id], false);
    }
}

fn push_text_block(
    blocks: &mut Vec<Block>,
    markdown: &str,
    page: Option<usize>,
    source: Vec<NodeId>,
    heading_eligible: bool,
) {
    let text = markdown.trim();
    if text.is_empty() {
        return;
    }
    blocks.push(Block {
        text: text.to_string(),
        page,
        source,
        heading_eligible,
    });
}

struct RawBlock {
    text: String,
    skip_headings: bool,
}

enum ScanState {
    Normal,
    Fence(char, usize),
    Math,
}

#[derive(Default)]
struct Parser {
    state: ScanState,
    current: Vec<String>,
    skip_headings: bool,
    blocks: Vec<RawBlock>,
}

impl Default for ScanState {
    fn default() -> Self {
        ScanState::Normal
    }
}

impl Parser {
    fn flush(&mut self) {
        if self.current.is_empty() {
            return;
        }
        let text = self.current.join("\n");
        let text = text.trim().to_string();
        self.current.clear();
        if !text.is_empty() {
            self.blocks.push(RawBlock {
                text,
                skip_headings: self.skip_headings,
            });
        }
        self.skip_headings = false;
    }

    fn push_line(&mut self, line: &str) {
        self.current.push(line.trim_end().to_string());
    }

    fn feed(&mut self, line: &str) {
        let trimmed = line.trim();
        match self.state {
            ScanState::Fence(ch, min) => {
                self.push_line(line);
                if fence_closes(trimmed, ch, min) {
                    self.state = ScanState::Normal;
                    self.flush();
                }
            }
            ScanState::Math => {
                self.push_line(line);
                if trimmed.contains("$$") {
                    self.state = ScanState::Normal;
                    self.flush();
                }
            }
            ScanState::Normal => self.feed_normal(line, trimmed),
        }
    }

    fn feed_normal(&mut self, line: &str, trimmed: &str) {
        if trimmed.is_empty() {
            self.flush();
            return;
        }
        if let Some((ch, len)) = fence_open(trimmed) {
            self.flush();
            self.skip_headings = true;
            self.push_line(line);
            self.state = ScanState::Fence(ch, len);
            return;
        }
        if trimmed.starts_with("$$") {
            self.flush();
            self.skip_headings = true;
            self.push_line(line);
            if math_closes_same_line(trimmed) {
                self.flush();
            } else {
                self.state = ScanState::Math;
            }
            return;
        }
        if parse_atx_heading(trimmed).is_some() {
            self.flush();
            self.push_line(line);
            self.flush();
            return;
        }
        self.push_line(line);
    }
}

fn parse_markdown_blocks(markdown: &str) -> Vec<RawBlock> {
    let mut parser = Parser::default();
    for line in markdown.lines() {
        parser.feed(line);
    }
    parser.flush();
    parser.blocks
}

fn fence_open(trimmed: &str) -> Option<(char, usize)> {
    let ch = trimmed.chars().next()?;
    if ch != '`' && ch != '~' {
        return None;
    }
    let len = trimmed.chars().take_while(|&c| c == ch).count();
    (len >= 3).then_some((ch, len))
}

fn fence_closes(trimmed: &str, ch: char, min: usize) -> bool {
    let len = trimmed.chars().take_while(|&c| c == ch).count();
    len >= min && trimmed[len..].trim().is_empty()
}

fn math_closes_same_line(trimmed: &str) -> bool {
    trimmed.len() > 2 && trimmed[2..].contains("$$")
}

fn parse_atx_heading(line: &str) -> Option<(usize, String)> {
    let trimmed = line.trim();
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.is_empty() && !rest.starts_with([' ', '\t']) {
        return None;
    }
    let mut title = rest.trim();
    if title.ends_with('#') {
        let without = title.trim_end_matches('#');
        if without.is_empty() || without.ends_with([' ', '\t']) {
            title = without.trim();
        }
    }
    Some((hashes, title.to_string()))
}

fn apply_title_promotion(blocks: &mut [Block]) {
    let joined = blocks
        .iter()
        .map(|block| block.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let promoted = promote_document_title(&joined);
    if promoted == joined {
        return;
    }
    let old_lines: Vec<&str> = joined.split('\n').collect();
    let new_lines: Vec<&str> = promoted.split('\n').collect();
    let Some(line_index) = old_lines
        .iter()
        .zip(new_lines.iter())
        .position(|(a, b)| a != b)
    else {
        return;
    };
    let mut base = 0usize;
    for block in blocks {
        let count = block.text.split('\n').count();
        if line_index >= base && line_index < base + count {
            let local = line_index - base;
            let mut lines: Vec<&str> = block.text.split('\n').collect();
            lines[local] = new_lines[line_index];
            block.text = lines.join("\n");
            if block.text.starts_with('#') {
                block.heading_eligible = true;
            }
            return;
        }
        base += count + 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::markdown::render_markdown;
    use crate::ir::{BBox, Provenance};

    fn node(id: usize, item: Item, page: Option<usize>) -> Node {
        let id = NodeId::parse_pointer(&format!("#/texts/{id}")).unwrap();
        Node {
            id,
            item,
            provenance: page.map(|page| Provenance {
                page,
                bbox: Some(BBox {
                    x0: 0.0,
                    y0: 0.0,
                    x1: 1.0,
                    y1: 1.0,
                }),
            }),
        }
    }

    fn page_text(markdown: &str, page: Option<usize>) -> Node {
        node(
            0,
            Item::PageText {
                markdown: markdown.to_string(),
            },
            page,
        )
    }

    fn non_ws(text: &str) -> Vec<char> {
        text.chars().filter(|c| !c.is_whitespace()).collect()
    }

    #[test]
    fn default_opts_are_the_documented_defaults() {
        let opts = ChunkOpts::default();
        assert_eq!(opts.max_chars, 2000);
        assert!(opts.split_on_headings);
        let opts = ChunkOpts::default()
            .with_max_chars(50)
            .with_split_on_headings(false);
        assert_eq!(opts.max_chars, 50);
        assert!(!opts.split_on_headings);
    }

    #[test]
    fn heading_paths_come_from_text_and_page_text_and_skip_code_math() {
        let ir = ConvertedIr {
            nodes: vec![page_text(
                "# Paper\n\n## Methods\n\nBody text.\n\n```md\n# Not a heading\n\nstill code\n```\n\n$$\n# not math heading\n\nx = 1\n$$\n\n### Deep\n\nTail.",
                Some(1),
            )],
            ..Default::default()
        };
        let chunks = to_chunks(&ir, &ChunkOpts::default());
        let paths: Vec<Vec<String>> = chunks
            .iter()
            .map(|chunk| chunk.heading_path.clone())
            .collect();
        assert_eq!(
            paths,
            vec![
                vec!["Paper".to_string()],
                vec!["Paper".to_string(), "Methods".to_string()],
                vec![
                    "Paper".to_string(),
                    "Methods".to_string(),
                    "Deep".to_string()
                ],
            ]
        );
        assert!(chunks.iter().all(|c| c.pages == vec![1]));
        assert!(chunks.iter().all(|c| !c.source.is_empty()));
        let joined: String = chunks
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        assert_eq!(non_ws(&joined), non_ws(&render_markdown(&ir)));
    }

    #[test]
    fn typed_text_nodes_track_heading_paths_pages_and_sources() {
        let ir = ConvertedIr {
            nodes: vec![
                node(
                    1,
                    Item::Text {
                        markdown: "# Intro".into(),
                    },
                    Some(0),
                ),
                node(
                    2,
                    Item::Text {
                        markdown: "First paragraph.".into(),
                    },
                    Some(0),
                ),
                node(
                    3,
                    Item::Text {
                        markdown: "## Next".into(),
                    },
                    Some(1),
                ),
                node(
                    4,
                    Item::Text {
                        markdown: "Second paragraph.".into(),
                    },
                    Some(1),
                ),
            ],
            ..Default::default()
        };
        let chunks = to_chunks(&ir, &ChunkOpts::default());
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].heading_path, vec!["Intro"]);
        assert_eq!(chunks[0].pages, vec![0]);
        assert_eq!(chunks[0].source.len(), 2);
        assert!(chunks[0].text.contains("First paragraph."));
        assert_eq!(
            chunks[1].heading_path,
            vec!["Intro".to_string(), "Next".to_string()]
        );
        assert_eq!(chunks[1].pages, vec![1]);
        assert!(chunks[1].text.contains("Second paragraph."));
    }

    #[test]
    fn no_split_inside_table_code_or_display_math() {
        let markdown = "| a | b |\n|---|---|\n| 1 | 2 |\n\n```rust\nlet a = 1;\n\nlet b = 2;\n```\n\n$$\nx = 1\n\ny = 2\n$$\n\nlast paragraph";
        let ir = ConvertedIr {
            nodes: vec![page_text(markdown, Some(0))],
            ..Default::default()
        };
        let opts = ChunkOpts::default()
            .with_max_chars(5)
            .with_split_on_headings(false);
        let chunks = to_chunks(&ir, &opts);
        assert_eq!(chunks.len(), 4, "{chunks:?}");
        assert!(chunks[0].text.contains("| 1 | 2 |"));
        assert!(chunks[1].text.contains("let a = 1;"));
        assert!(chunks[1].text.contains("let b = 2;"));
        assert!(chunks[2].text.contains("x = 1"));
        assert!(chunks[2].text.contains("y = 2"));
        assert_eq!(chunks[3].text, "last paragraph");
    }

    #[test]
    fn oversized_single_block_is_its_own_chunk() {
        let long = "word ".repeat(40);
        let long = long.trim();
        let ir = ConvertedIr {
            nodes: vec![page_text(
                &format!("small one\n\n{long}\n\nsmall two"),
                Some(0),
            )],
            ..Default::default()
        };
        let opts = ChunkOpts::default().with_max_chars(20);
        let chunks = to_chunks(&ir, &opts);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].text, "small one");
        assert_eq!(chunks[1].text, long);
        assert_eq!(chunks[2].text, "small two");
    }

    #[test]
    fn max_chars_is_a_soft_target_across_paragraphs() {
        let ir = ConvertedIr {
            nodes: vec![page_text("aaaa\n\nbbbb\n\ncccc", Some(0))],
            ..Default::default()
        };
        let chunks = to_chunks(&ir, &ChunkOpts::default().with_max_chars(12));
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, "aaaa\n\nbbbb");
        assert_eq!(chunks[1].text, "cccc");
    }

    #[test]
    fn separator_tail_title_and_page_render_preserve_content() {
        let ir = ConvertedIr {
            nodes: vec![
                page_text("A Bare Document Title\n\nbody", Some(0)),
                page_text("second page", Some(1)),
            ],
            promote_title: true,
            embedded_math_tail: vec!["$$z$$".into()],
            page_render: vec![crate::ir::PageRender {
                page: 0,
                math_splices: vec![crate::ir::MathSplice {
                    needle: "body".into(),
                    replacement: "$b$".into(),
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let rendered = render_markdown(&ir);
        for opts in [
            ChunkOpts::default(),
            ChunkOpts::default()
                .with_max_chars(6)
                .with_split_on_headings(false),
        ] {
            let chunks = to_chunks(&ir, &opts);
            let joined: String = chunks
                .iter()
                .map(|c| c.text.as_str())
                .collect::<Vec<_>>()
                .join("\n\n");
            assert_eq!(non_ws(&joined), non_ws(&rendered));
        }
        let chunks = to_chunks(&ir, &ChunkOpts::default());
        assert!(
            chunks[0].heading_path == vec!["A Bare Document Title"],
            "{chunks:?}"
        );
    }

    #[test]
    fn pages_collect_across_a_page_boundary() {
        let ir = ConvertedIr {
            nodes: vec![
                page_text("page zero", Some(0)),
                page_text("# Page one\n\nbody", Some(1)),
            ],
            ..Default::default()
        };
        let chunks = to_chunks(&ir, &ChunkOpts::default());
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].pages, vec![0]);
        assert_eq!(chunks[1].pages, vec![1]);
        assert_eq!(chunks[1].heading_path, vec!["Page one"]);
    }
}
