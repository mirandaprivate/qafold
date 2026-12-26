//! Atomic proof library for zero-knowledge proofs
pub mod arithmetic_expression;
pub mod atomic_protocol;
pub mod protocols;
pub mod utils;

pub use arithmetic_expression::{ArithmeticExpression, ConstraintSystemBuilder};
pub use atomic_protocol::{AtomicMatProtocolInput, MatOp};

pub use utils::{MatContainer, MatContainerMyInt, PointInfo, PointsContainer};

pub use protocols::{
    Concat, EqZero, EvalClaim, Hadamard, HadamardMat, LinComb, LiteBullet, MatAdd, MatEq, MatIP,
    MatMul, MatSub, MultiEval, MultiEvalReduction, SegmentEvalClaim, SegmentedMultiEval,
};
