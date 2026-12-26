//! TensorSwitch efficiency-model primitives for linear-code commitments.
//!
//! This module owns the reusable query model, BLAKE2s Merkle commitments,
//! complete authentication paths, and direct terminal-vector verification.
//! Code-specific encoders remain adapters supplied by the caller.

mod merkle;
mod model;
mod tail;

pub use merkle::{
    authentication_bytes, commit_fields, open_paths, verify_path, TensorSwitchMerkleOpening,
    TensorSwitchMerkleTree,
};
pub use model::{
    tensor_switch_brakedown_counts, tensor_switch_counts_from_distance,
    TensorSwitchBrakedownCounts, BLAKE2S_DIGEST_BYTES, BRAKEDOWN_ALPHA_INV, BRAKEDOWN_BETA_INV,
    BRAKEDOWN_RATE_INV, MERSENNE127_FIELD_BYTES,
};
pub use tail::{TensorSwitchTailClaim, TensorSwitchTailProof};
