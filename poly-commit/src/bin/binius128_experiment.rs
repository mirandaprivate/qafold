//! Stable workspace entry point for the isolated Binius64 128-bit PCS benchmark.

use std::{env, path::PathBuf, process::Command};

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let benchmark_manifest = manifest_dir.join("binius2-bench/Cargo.toml");
    let status = Command::new("cargo")
        .args(["run", "--release", "--manifest-path"])
        .arg(&benchmark_manifest)
        .arg("--")
        .args(["--bit-width", "128"])
        .args(env::args_os().skip(1))
        .status()
        .unwrap_or_else(|error| {
            panic!(
                "failed to launch Binius64 128-bit PCS benchmark at {}: {error}",
                benchmark_manifest.display()
            )
        });

    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
}
