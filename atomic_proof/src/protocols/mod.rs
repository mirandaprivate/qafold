//! Protocol implementations for atomic proofs
pub mod add;
pub mod concat;
pub mod eq;
pub mod hadamard;
pub mod hadamard_mat;
pub mod lincomb;
pub mod litebullet;
pub mod matip;
pub mod mul;
pub mod multi_eval;
pub mod sub;
pub mod tbv;
pub mod zero;

pub use add::MatAdd;
pub use concat::Concat;
pub use eq::MatEq;
pub use hadamard::Hadamard;
pub use hadamard_mat::HadamardMat;
pub use lincomb::LinComb;
pub use litebullet::LiteBullet;
pub use matip::MatIP;
pub use mul::MatMul;
pub use multi_eval::{
    EvalClaim, MultiEval, MultiEvalReduction, SegmentEvalClaim, SegmentedMultiEval,
};
pub use sub::MatSub;
pub use tbv::{Bucket, TBV};
pub use zero::EqZero;
