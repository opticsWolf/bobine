// Model-routing golden corpus (`RoutingMode::Auto` / `RoutingMode::Surgical`).
//
// `test_golden` only ever runs `RoutingMode::Never`, so nothing pinned the
// output of the two paths that actually load ONNX sessions:
// `full_structure_page_markdown` (Auto, on pages `needs_onnx` flags) and
// `surgical_page_markdown` (Surgical, formula crops spliced into the text
// layer). These goldens exist so a refactor of those functions has to move
// the output deliberately.
//
// Mirrors `test_golden`'s helpers and golden layout; goldens live under
// `tests/golden/models/<stem>.<mode>.golden.md` (a `.linux.golden.md` sibling
// is read on Linux when present — same precedent as
// `tests/golden/ruled_table.linux.golden.md`).
//
// Requires ONNX Runtime and the model cache, and takes a long while — the
// 5-page arXiv paper alone is ~6 min in Auto and ~17 min in Surgical on a
// 16-core CPU — so both tests are `#[ignore]`d (run them with `--ignored`),
// and they skip, never fail, when `ORT_DYLIB_PATH` is unset or the models
// cannot be loaded. A page that falls back from ONNX to the fast path is a
// failure, not a match: `last_report()` must carry no `ModelFallback`.
//
// Check:
//   ORT_DYLIB_PATH=<onnxruntime.dll> \
//     cargo test --release --test test_golden_models -- --ignored --test-threads=1
// Record goldens after an *intentional* output change: add
// BOBINE_UPDATE_GOLDENS=1 to the line above. `BOBINE_GOLDEN_FIXTURES=scanned_page`
// (or comma-separated fixture names) restricts a run/update to specific fixtures.

use std::path::{Path, PathBuf};

use bobine::{
    BobineError, ConverterConfig, HybridConverter, IssueKind, ProgressHooks, RoutingMode, TextOpts,
};

mod common;

/// The model-routing corpus: one scanned raster (no text layer → layout+OCR),
/// one born-digital table (Auto routes it to the fast path, so its golden
/// pins the routing decision), and one arXiv paper (dense math → TexTeller in
/// both modes).
const FIXTURES: [&str; 3] = ["scanned_page", "potatr_table", "2608.05540"];

fn normalize(md: &str) -> String {
    md.replace("\r\n", "\n")
        .lines()
        .map(|l| l.trim_end())
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
        + "\n"
}

fn first_diff(expected: &str, normalized: &str) -> String {
    // First differing line for a useful failure message.
    expected
        .lines()
        .zip(normalized.lines())
        .position(|(a, b)| a != b)
        .map(|i| {
            format!(
                "line {}: expected {:?}, got {:?}",
                i + 1,
                expected.lines().nth(i).unwrap_or("<eof>"),
                normalized.lines().nth(i).unwrap_or("<eof>")
            )
        })
        .unwrap_or_else(|| "length mismatch".to_string())
}

/// Resolve the golden file for a fixture/mode pair.
///
/// Same precedent as `golden_path_for` in `test_golden`: a platform-divergent
/// golden ships a `.linux.golden.md` sibling and Linux reads that sibling.
/// The check is file-existence based rather than a scoped filename list, and
/// only redirects reads — a Linux `BOBINE_UPDATE_GOLDENS` run writes the
/// sibling, never the Windows baseline.
fn golden_path_for(golden_path: &Path) -> PathBuf {
    if cfg!(target_os = "linux") {
        let name = golden_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if let Some(linux_name) = name.strip_suffix(".golden.md") {
            let linux = golden_path.with_file_name(format!("{linux_name}.linux.golden.md"));
            if linux.exists() {
                return linux;
            }
        }
    }
    golden_path.to_path_buf()
}

/// Hub-cache root, as `hub_cache_dir()` in `test_potatr_parity`: an explicit
/// `BOBINE_CACHE_DIR` wins, then a HuggingFace-standard `$HF_HOME/hub`, then
/// the per-user default `~/.cache/huggingface/hub`.
fn cache_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("BOBINE_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    if let Some(hf_home) = std::env::var_os("HF_HOME") {
        return PathBuf::from(hf_home).join("hub");
    }
    let home = if cfg!(windows) {
        std::env::var_os("USERPROFILE")
    } else {
        std::env::var_os("HOME")
    };
    match home {
        Some(home) => PathBuf::from(home).join(".cache/huggingface/hub"),
        None => std::env::temp_dir().join("bobine_model_hub_cache"),
    }
}

/// A model-load failure, whichever layer raised it: session build/run
/// (`Ort`), a missing/undownloadable weight file (`ModelNotAvailable`), or
/// the tokenizer TexTeller needs (`Tokenizer`).
fn is_model_load_error(err: &BobineError) -> bool {
    matches!(
        err,
        BobineError::Ort(_) | BobineError::ModelNotAvailable(_) | BobineError::Tokenizer(_)
    )
}

fn mode_config(mode: RoutingMode) -> ConverterConfig {
    // Mirrors `test_golden`: no image extraction (goldens stay free of
    // asset paths) and no code-block detection (a pure char scan that
    // would blur what the model path owns).
    ConverterConfig::default()
        .with_routing_mode(mode)
        .with_extract_images(false)
        .with_text(TextOpts::default().with_detect_code_blocks(false))
}

enum Outcome {
    Recorded,
    Matched,
    Skipped(String),
}

fn check_fixture(
    tag: &str,
    name: &str,
    fixture: &Path,
    golden_path: &Path,
    config: &ConverterConfig,
    cache: &Path,
    update: bool,
) -> Result<Outcome, String> {
    let work = std::env::temp_dir().join(format!("bobine_golden_{tag}_{name}"));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).map_err(|e| format!("{name}: work dir: {e}"))?;

    let mut conv = HybridConverter::new(config.clone(), cache);
    // Load the routing mode's sessions up front so an unavailable runtime or
    // weight file reads as a skip instead of a conversion that silently
    // degrades to the fast path inside `route_page_inner`.
    if let Err(e) = conv.engine.ensure_models() {
        return Ok(Outcome::Skipped(format!(
            "{tag}/{name}: models unavailable: {e}"
        )));
    }

    let out = match conv.convert_document(fixture, &work, &ProgressHooks::default()) {
        Ok(out) => out,
        Err(e) if is_model_load_error(&e) => {
            return Ok(Outcome::Skipped(format!(
                "{tag}/{name}: conversion failed on model load: {e}"
            )));
        }
        Err(e) => return Err(format!("{tag}/{name}: conversion failed: {e}")),
    };
    common::assert_ir_consistency(&out.ir, &out.markdown);
    let md = out.markdown;
    // A model failure mid-document degrades to the fast path with only a
    // warn!; without this check such a run could match a golden by accident.
    let fallbacks: Vec<String> = conv
        .last_report()
        .issues
        .iter()
        .filter(|issue| issue.kind == IssueKind::ModelFallback)
        .map(|issue| format!("page {}: {}", issue.page + 1, issue.message))
        .collect();
    if !fallbacks.is_empty() {
        return Err(format!(
            "{tag}/{name}: model path fell back to the fast path:\n{}",
            fallbacks.join("\n")
        ));
    }
    let normalized = normalize(&md);
    let golden_path = golden_path_for(golden_path);

    if update || !golden_path.exists() {
        std::fs::write(&golden_path, &normalized)
            .map_err(|e| format!("{tag}/{name}: write golden: {e}"))?;
        println!("golden written: {}", golden_path.display());
        return Ok(Outcome::Recorded);
    }

    let expected = normalize(
        &std::fs::read_to_string(&golden_path)
            .map_err(|e| format!("{tag}/{name}: read golden: {e}"))?,
    );
    if expected != normalized {
        // Full actual (truncated) so CI logs capture platform-divergent
        // output — first_diff alone cannot show it.
        const CAP: usize = 4000;
        let shown = if normalized.len() > CAP {
            format!("{}…<{} bytes total>", &normalized[..CAP], normalized.len())
        } else {
            normalized.clone()
        };
        return Err(format!(
            "{tag}/{name}: {}\n--- actual ---\n{shown}",
            first_diff(&expected, &normalized)
        ));
    }
    Ok(Outcome::Matched)
}

fn run_mode(mode: RoutingMode, tag: &str) {
    if std::env::var("ORT_DYLIB_PATH")
        .unwrap_or_default()
        .is_empty()
    {
        eprintln!("skip: ORT_DYLIB_PATH not set");
        return;
    }

    let golden_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/models");
    std::fs::create_dir_all(&golden_dir).unwrap();
    let update = std::env::var("BOBINE_UPDATE_GOLDENS").is_ok();
    let config = mode_config(mode);
    let cache = cache_dir();

    // Optional comma-separated fixture filter for targeted golden runs/updates
    // (e.g. BOBINE_GOLDEN_FIXTURES=scanned_page), avoiding the slow full corpus.
    let only: Option<Vec<String>> = std::env::var("BOBINE_GOLDEN_FIXTURES").ok().map(|s| {
        s.split(',')
            .map(|n| n.trim().to_string())
            .filter(|n| !n.is_empty())
            .collect()
    });
    let mut mismatches: Vec<String> = Vec::new();
    for name in FIXTURES {
        if let Some(only) = &only
            && !only.iter().any(|n| n == name)
        {
            continue;
        }
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(format!("{name}.pdf"));
        let golden_path = golden_dir.join(format!("{name}.{tag}.golden.md"));
        match check_fixture(tag, name, &fixture, &golden_path, &config, &cache, update) {
            Ok(Outcome::Recorded) | Ok(Outcome::Matched) => {}
            Ok(Outcome::Skipped(reason)) => {
                eprintln!("skip: {reason}");
                return;
            }
            Err(mismatch) => mismatches.push(mismatch),
        }
    }

    assert!(
        mismatches.is_empty(),
        "{tag}-golden regressions detected ({}):\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

/// `full_structure_page_markdown` on the pages `needs_onnx` flags: the
/// synthetic raster (no text layer) and the dense arXiv paper (layout + OCR
/// + TexTeller).
///
/// `potatr_table` is born-digital and flags nothing, so its golden pins the
/// other half of Auto's contract — the decision to stay on the fast path.
/// Its table region never reaches SLANet in this mode; the Always-mode table
/// path is pinned by `test_potatr_parity::potatr_routing_matches_golden_on_clean_table`.
#[test]
#[ignore = "needs ORT dylib + model cache, ~10 min: --ignored"]
fn auto_corpus_matches_model_goldens() {
    run_mode(RoutingMode::Auto, "auto");
}

/// `surgical_page_markdown`: TexTeller formula crops spliced into the fast
/// text layer (the arXiv paper, 61 display formulas), and the full pipeline
/// only for scanned pages (the synthetic raster, whose golden matches Auto's
/// — both modes reach `full_structure_page_markdown` there).
///
/// `potatr_table` has no math-font glyphs and no layout fallback regions, so
/// both modes leave it byte-identical to `tests/golden/potatr_table.golden.md`.
#[test]
#[ignore = "needs ORT dylib + model cache, ~20 min: --ignored"]
fn surgical_corpus_matches_model_goldens() {
    run_mode(RoutingMode::Surgical, "surgical");
}
