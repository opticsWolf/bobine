//! Optional `bobine` command-line binary (feature `cli`).
//!
//! `bobine convert <input> [--to md,json,chunks] [-o <out_dir>]
//! [--config <file.json|toml>]` converts one document with the same pipeline
//! as `HybridConverter::convert_document` and writes the selected exporters
//! into the output directory.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};

use bobine::{ConverterConfig, HybridConverter, ProgressHooks};

const EXIT_HELP: &str =
    "Exit status: 0 on success or partial_success (some pages degraded); non-zero on error.";

#[derive(Parser)]
#[command(
    name = "bobine",
    version,
    about = "PDF / Office / text to Markdown ingestion engine",
    after_help = EXIT_HELP
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Convert a document to Markdown, IR JSON and/or chunks
    #[command(after_help = EXIT_HELP)]
    Convert {
        /// Input document path (PDF, Office, JATS or text)
        input: PathBuf,
        /// Comma-separated outputs to write: md, json, chunks
        #[arg(
            long = "to",
            value_name = "FORMATS",
            value_delimiter = ',',
            default_value = "md"
        )]
        to: Vec<OutputKind>,
        /// Directory to write the output files into (created if missing)
        #[arg(short = 'o', long = "out-dir", value_name = "DIR", default_value = ".")]
        out_dir: PathBuf,
        /// ConverterConfig file in JSON or TOML (by extension; either if unknown)
        #[arg(long = "config", value_name = "FILE")]
        config: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum OutputKind {
    Md,
    Json,
    Chunks,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Convert {
            input,
            to,
            out_dir,
            config,
        } => convert(&input, &to, &out_dir, config.as_deref()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("bobine: error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn convert(
    input: &Path,
    formats: &[OutputKind],
    out_dir: &Path,
    config_path: Option<&Path>,
) -> Result<(), String> {
    let config = match config_path {
        Some(path) => load_config(path)?,
        None => ConverterConfig::default(),
    };
    let cache_dir = hf_hub::resolve_cache_dir();
    let mut converter = HybridConverter::new(config, &cache_dir);
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("cannot create output directory {}: {e}", out_dir.display()))?;
    let out = converter
        .convert_document(input, out_dir, &ProgressHooks::default())
        .map_err(|e| e.to_string())?;
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("input has no file stem: {}", input.display()))?;
    for format in formats {
        match format {
            OutputKind::Md => write_file(&out_dir.join(format!("{stem}.md")), &out.markdown)?,
            OutputKind::Json => {
                let mut json = bobine::export::json::to_json_string(&out.ir, true);
                json.push('\n');
                write_file(&out_dir.join(format!("{stem}.json")), &json)?;
            }
            OutputKind::Chunks => {
                let chunks = bobine::export::chunks::to_chunks(
                    &out.ir,
                    &bobine::export::chunks::ChunkOpts::default(),
                );
                let body = chunks_jsonl(&chunks)?;
                write_file(&out_dir.join(format!("{stem}.chunks.jsonl")), &body)?;
            }
        }
    }
    eprintln!(
        "bobine: status={} pages={} issues={}",
        out.report.status.as_str(),
        out.report.pages_done,
        out.report.issues.len()
    );
    Ok(())
}

fn chunks_jsonl(chunks: &[bobine::export::chunks::Chunk]) -> Result<String, String> {
    let mut body = String::new();
    for chunk in chunks {
        let line =
            serde_json::to_string(chunk).map_err(|e| format!("cannot serialize chunk: {e}"))?;
        body.push_str(&line);
        body.push('\n');
    }
    Ok(body)
}

fn write_file(path: &Path, content: &str) -> Result<(), String> {
    std::fs::write(path, content).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn load_config(path: &Path) -> Result<ConverterConfig, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read config {}: {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let config: ConverterConfig = match ext.as_str() {
        "json" => serde_json::from_str(&text)
            .map_err(|e| format!("invalid JSON config {}: {e}", path.display()))?,
        "toml" => toml::from_str(&text)
            .map_err(|e| format!("invalid TOML config {}: {e}", path.display()))?,
        _ => parse_either_config(&text, path)?,
    };
    config
        .validate()
        .map_err(|e| format!("invalid config {}: {e}", path.display()))?;
    Ok(config)
}

fn parse_either_config(text: &str, path: &Path) -> Result<ConverterConfig, String> {
    match serde_json::from_str::<ConverterConfig>(text) {
        Ok(config) => Ok(config),
        Err(json_err) => toml::from_str::<ConverterConfig>(text).map_err(|toml_err| {
            format!(
                "config {} is neither valid JSON ({json_err}) nor valid TOML ({toml_err})",
                path.display()
            )
        }),
    }
}
