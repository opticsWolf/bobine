//! Baseline timings for the 0.10.4 conversion paths (pre-0.11 refactor).
//!
//! One cell = one fixture × one routing mode. Run the whole matrix in one
//! process, or a single cell per process — the latter isolates peak RSS to
//! that cell, which is how the numbers in `docs/benchmarks.md` were taken:
//!
//! ```text
//! ORT_DYLIB_PATH=<onnxruntime.dll> cargo run --release --example baseline_timings
//! ORT_DYLIB_PATH=<onnxruntime.dll> cargo run --release --example baseline_timings -- 2608.05540 auto
//! ```
//!
//! `models` is the preload (`OnnxEngine::ensure_models`, i.e. the routing
//! mode's fixed slots); `convert` includes any lazily opened slot (SLANet,
//! POTATR) because those are loaded on first use inside the page pass.
//! "ONNX passes" comes from `HybridConverter::runtime_report()`: passes whose
//! session is open once the document is done. A session opens at most once
//! per converter, so this is the number of model loads the document caused.
//!
//! Exit status is non-zero if a conversion fails. Missing models are not
//! special-cased here: this harness measures, it does not gate.

use std::path::{Path, PathBuf};
use std::time::Instant;

use bobine::{ConverterConfig, HybridConverter, RenderOpts, RoutingMode, RoutingOpts, TextOpts};

const FIXTURES: [&str; 3] = ["scanned_page", "potatr_table", "2608.05540"];

const MODES: [(&str, RoutingMode); 3] = [
    ("never", RoutingMode::Never),
    ("surgical", RoutingMode::Surgical),
    ("auto", RoutingMode::Auto),
];

/// Hub-cache root: explicit `BOBINE_CACHE_DIR`, then `$HF_HOME/hub`, then the
/// per-user default (same precedence as `tests/test_golden_models.rs`).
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
        None => std::env::temp_dir().join("bobine_baseline_hub_cache"),
    }
}

/// Mirrors the golden tests' config so the timings describe the inputs those
/// goldens pin.
fn config_for(mode: RoutingMode) -> ConverterConfig {
    ConverterConfig {
        routing: RoutingOpts {
            routing_mode: mode,
            ..Default::default()
        },
        render: RenderOpts {
            extract_images: false,
            ..Default::default()
        },
        text: TextOpts {
            detect_code_blocks: false,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Peak resident set of this process, in MiB. On Windows this asks the OS for
/// its own `PeakWorkingSet64` counter, so no sampling is involved; on Linux it
/// reads `VmHWM` from `/proc/self/status`.
#[cfg(windows)]
fn peak_rss_mib() -> Option<f64> {
    let pid = std::process::id();
    let out = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            &format!("(Get-Process -Id {pid}).PeakWorkingSet64"),
        ])
        .output()
        .ok()?;
    let bytes: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(bytes as f64 / (1024.0 * 1024.0))
}

#[cfg(not(windows))]
fn peak_rss_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse::<f64>()
        .ok()?;
    Some(kib / 1024.0)
}

fn run_cell(
    fixture: &str,
    mode_name: &str,
    mode: RoutingMode,
) -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let pdf = root.join("tests/fixtures").join(format!("{fixture}.pdf"));
    let work = std::env::temp_dir().join(format!("bobine_baseline_{mode_name}_{fixture}"));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work)?;

    let mut conv = HybridConverter::new(config_for(mode), &cache_dir());
    let t_models = Instant::now();
    conv.engine.ensure_models()?;
    let models = t_models.elapsed().as_secs_f64();

    let t_convert = Instant::now();
    let md = conv.convert_pdf(&pdf, &work)?;
    let convert = t_convert.elapsed().as_secs_f64();

    let report = conv.runtime_report();
    let landed: Vec<&str> = report
        .passes
        .iter()
        .filter(|(_, pass)| pass.landed)
        .map(|(slot, _)| *slot)
        .collect();
    let peak = peak_rss_mib()
        .map(|mib| format!("{mib:.1}"))
        .unwrap_or_else(|| "n/a".to_string());

    println!(
        "| {fixture} | {mode_name} | {models:.2} | {convert:.2} | {:.2} | {} ({}) | {peak} | {} |",
        models + convert,
        landed.len(),
        if landed.is_empty() {
            "—".to_string()
        } else {
            landed.join(", ")
        },
        md.len()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cells: Vec<(String, &'static str, RoutingMode)> = if args.len() == 2 {
        let mode = MODES
            .iter()
            .find(|(name, _)| *name == args[1].as_str())
            .map(|(name, mode)| (*name, *mode))
            .ok_or_else(|| format!("unknown mode {:?} (never|surgical|auto)", args[1]))?;
        vec![(args[0].clone(), mode.0, mode.1)]
    } else if args.is_empty() {
        MODES
            .iter()
            .flat_map(|(mode_name, mode)| {
                FIXTURES
                    .iter()
                    .map(move |f| (f.to_string(), *mode_name, *mode))
            })
            .collect()
    } else {
        return Err("usage: baseline_timings [<fixture> never|surgical|auto]".into());
    };

    println!(
        "| fixture | mode | models (s) | convert (s) | total (s) | ONNX passes | peak RSS (MiB) | bytes out |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for (fixture, mode_name, mode) in cells {
        run_cell(&fixture, mode_name, mode)?;
    }
    Ok(())
}
