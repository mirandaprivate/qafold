"""Reapply the recorded project integration to an externally obtained upstream tree."""
from pathlib import Path


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise ValueError(f"Unexpected integration anchor in {path.name}")
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def apply(source: Path, prepared_lock: Path) -> None:
    manifest = source / "poly_commit/Cargo.toml"
    replace_once(manifest, 'csv = "1.3.0"\n', '\n[dev-dependencies]\ncsv = "1.3.0"\n')
    replace_once(manifest, 'hp = { git = "https://github.com/EspressoSystems/hyperplonk.git", package = "subroutines" }\n', '')
    manifest.write_text(manifest.read_text(encoding="utf-8").rstrip() + "\n", encoding="utf-8", newline="\n")
    replace_once(source / "util/src/fiat_shamir.rs", "impl Proof {\n", "impl Proof {\n    pub fn rewind(&mut self) {\n        self.idx = 0;\n    }\n\n")
    replace_once(source / "arithmetic/src/field/goldilocks64.rs", "const EPSILON: u64 = (1 << 32) - 1;", '''#[inline(always)]
#[cfg(not(target_arch = "x86_64"))]
unsafe fn add_no_canonicalize_trashing_input(x: u64, y: u64) -> u64 {
    let (sum, carry) = x.overflowing_add(y);
    sum + if carry { EPSILON } else { 0 }
}

const EPSILON: u64 = (1 << 32) - 1;''')
    (source / "Cargo.lock").write_bytes(prepared_lock.read_bytes())
