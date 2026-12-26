//! Brakefold polynomial commitment modules.

#![allow(missing_docs)]

pub mod accumulate;
pub mod brakefold;
pub mod code;
pub mod decide;
pub mod facs;
pub mod facs_pc;
pub mod facs_brakedown;
pub mod facs_qacode;
pub mod gen_reduce;
pub mod pc;
pub mod pc_brakedown;
#[path = "qafold/code/rank_one.rs"]
pub mod qafold;
#[path = "qafold/legacy/pcs.rs"]
pub mod qafold_pc;
#[path = "qafold/code/short.rs"]
pub mod qafold_short;
#[cfg(feature = "parallel")]
#[path = "qafold/encoding/row_major.rs"]
pub mod qafold_row_major;
#[path = "qafold/pcs/opening.rs"]
pub mod qafold_short_pc;
pub mod quasar;
/// Merged opening-plus-Decide short-field QAFold PCS (non-accumulated).
///
/// Prefer [`qafold_short_pc::ShortQaNonaccPC`] for external callers. This
/// module re-exports the same types for a stable `qafold_short_nonacc` path.
pub mod qafold_short_nonacc {
    pub use crate::qafold_short_pc::{
        ShortQaNonaccCommitment, ShortQaNonaccCommitmentCache, ShortQaNonaccPC,
        ShortQaNonaccParameters, ShortQaNonaccProof, ShortQaNonaccSetupCommitments,
    };
}
pub mod recursive;
pub(crate) mod rs_gen_reduce;
pub mod utils;

/// Single-instance opening with merged witness and generator code switching.
pub mod single_instance;
