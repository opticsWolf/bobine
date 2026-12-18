//! CLI integration tests (feature `cli`).
//!
//! Runs the real `bobine` binary on a text fixture and a fast-path PDF
//! fixture, checks the three output files and the exit codes, and checks that
//! `--help` documents the flags.

#![cfg(feature = "cli")]

use std::path::{Path, PathBuf};
use std::process::Command;

use bobine::{ConverterConfig, RoutingMode};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bobine_cli_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_bobine")
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn fast_config() -> ConverterConfig {
    ConverterConfig::default()
        .with_routing_mode(RoutingMode::Never)
        .with_use_onnx(false)
        .with_extract_images(false)
}

fn check_export_files(out_dir: &Path, stem: &str) -> String {
    let md_path = out_dir.join(format!("{stem}.md"));
    let json_path = out_dir.join(format!("{stem}.json"));
    let chunks_path = out_dir.join(format!("{stem}.chunks.jsonl"));
    assert!(md_path.is_file(), "missing {}", md_path.display());
    assert!(json_path.is_file(), "missing {}", json_path.display());
    assert!(chunks_path.is_file(), "missing {}", chunks_path.display());

    let markdown = std::fs::read_to_string(&md_path).unwrap();
    assert!(!markdown.trim().is_empty());

    let json_text = std::fs::read_to_string(&json_path).unwrap();
    let value: serde_json::Value = serde_json::from_str(&json_text).unwrap();
    assert_eq!(value["schema"], "bobine-ir");
    assert_eq!(value["version"], 1);
    let ir = bobine::export::json::from_json(&value).unwrap();
    assert_eq!(bobine::render_markdown(&ir), markdown);

    let chunk_text = std::fs::read_to_string(&chunks_path).unwrap();
    let lines: Vec<&str> = chunk_text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    assert!(!lines.is_empty(), "chunks jsonl must have lines");
    let mut joined = String::new();
    for line in lines {
        let chunk: bobine::export::chunks::Chunk = serde_json::from_str(line).unwrap();
        assert!(!chunk.text.is_empty());
        joined.push_str(&chunk.text);
        joined.push('\n');
    }
    let expected: Vec<char> = markdown.chars().filter(|c| !c.is_whitespace()).collect();
    let actual: Vec<char> = joined.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(
        actual, expected,
        "CLI chunks must preserve document content"
    );
    markdown
}

#[test]
fn text_fixture_writes_all_three_files_with_toml_config() {
    let dir = temp_dir("text");
    let input = dir.join("notes.txt");
    std::fs::write(&input, b"# Title\n\nBody text.\n").unwrap();
    let config_path = dir.join("config.toml");
    std::fs::write(&config_path, toml::to_string(&fast_config()).unwrap()).unwrap();
    let out = dir.join("out");

    let output = Command::new(binary())
        .args(["convert"])
        .arg(&input)
        .args(["--to", "md,json,chunks", "-o"])
        .arg(&out)
        .arg("--config")
        .arg(&config_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let markdown = check_export_files(&out, "notes");
    assert_eq!(markdown, "# Title\n\nBody text.\n");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("status=success"), "{stderr}");
    assert!(stderr.contains("pages="), "{stderr}");
    assert!(stderr.contains("issues=0"), "{stderr}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fast_path_pdf_writes_all_three_files_with_json_config() {
    let source = fixture("ruled_table.pdf");
    assert!(source.is_file(), "{}", source.display());
    let dir = temp_dir("pdf");
    let config_path = dir.join("config.json");
    std::fs::write(&config_path, serde_json::to_string(&fast_config()).unwrap()).unwrap();
    let out = dir.join("out");

    let output = Command::new(binary())
        .args(["convert"])
        .arg(&source)
        .args(["--to", "md,json,chunks", "-o"])
        .arg(&out)
        .arg("--config")
        .arg(&config_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    check_export_files(&out, "ruled_table");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("status=success"), "{stderr}");
    assert!(stderr.contains("pages=1"), "{stderr}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn missing_input_exits_non_zero() {
    let dir = temp_dir("missing");
    let output = Command::new(binary())
        .args(["convert"])
        .arg(dir.join("nope.txt"))
        .arg("-o")
        .arg(dir.join("out"))
        .output()
        .unwrap();
    assert!(!output.status.success(), "missing input must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("Document not found"), "{stderr}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn help_documents_every_flag_and_partial_success_exit_code() {
    let top = Command::new(binary()).arg("--help").output().unwrap();
    assert!(top.status.success());
    let top_text = String::from_utf8_lossy(&top.stdout);
    assert!(top_text.contains("partial_success"), "{top_text}");
    assert!(top_text.contains("non-zero"), "{top_text}");

    let convert = Command::new(binary())
        .args(["convert", "--help"])
        .output()
        .unwrap();
    assert!(convert.status.success());
    let text = String::from_utf8_lossy(&convert.stdout);
    for needle in [
        "--to",
        "--out-dir",
        "-o",
        "--config",
        "md",
        "json",
        "chunks",
        "partial_success",
    ] {
        assert!(text.contains(needle), "help missing {needle}:\n{text}");
    }
}
