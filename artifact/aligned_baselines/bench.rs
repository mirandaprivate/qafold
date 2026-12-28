// Keep this launcher independent of the archived native Cargo lockfile.
use std::{env, process::Command};

fn main() {
    let args = env::args().skip(1).filter(|v| v != "--bench");
    let status = Command::new("python3")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["-B", "rerun.py"])
        .args(args)
        .status()
        .expect("python3 is required");
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
}
