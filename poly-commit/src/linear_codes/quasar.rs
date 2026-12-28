//! Quasar's BLAKE3 instance of the shared BaseFold protocol.
//!
//! Reuse the protocol source so the hash choice is fixed at compile time.
//! The separate parameter and proof types prevent mixing the two suites.
#[path = "basefold/quasar_hash.rs"]
mod basefold_hash;
#[path = "basefold/mod.rs"]
mod engine;
pub use engine::*;
#[path = "basefold/inline.rs"]
pub(super) mod inline;
pub use inline::{QuasarDigest, QuasarHasher};
