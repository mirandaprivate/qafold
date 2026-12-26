// Cargo entry point for the C++20 implementation and its reference checks.
use std::{env, process::Command};

fn main() {
    let args = env::args().skip(1).filter(|x| x != "--bench");
    let status = Command::new("python3")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["-B", "bench.py"])
        .args(args)
        .status()
        .expect("python3 is required");
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
}
