//! Zero matrix reduction.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use fsproof::helper_trans::Transcript;
use mat::utils::matdef::DenseMatFieldCM;

use crate::atomic_protocol::{AtomicMatProtocolInput, EvalWithPointMat, MatOp, SingleMatReduction};

#[derive(Debug, Clone)]
pub struct EqZero<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize>
{
    pub protocol_input: AtomicMatProtocolInput<F>,
}

impl<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize> EqZero<F> {
    pub fn new(shape: (usize, usize)) -> Self {
        let protocol_input = AtomicMatProtocolInput {
            op: MatOp::EqZero,
            a: DenseMatFieldCM::new(shape.0, shape.1),
            b: DenseMatFieldCM::new(0, 0),
            hat_c: F::zero(),
            point_c: (Vec::new(), Vec::new()),
            shape_a: shape,
            shape_b: (0, 0),
            shape_c: shape,
        };
        Self { protocol_input }
    }

    pub fn clear(&mut self) {
        self.protocol_input.clear();
    }

    pub fn reduce_prover(&mut self, trans: &mut Transcript<F>) -> SingleMatReduction<F> {
        let point = sample_matrix_point(trans, self.protocol_input.shape_a);
        trans.push_response(F::zero());
        self.build_reduction(F::zero(), point)
    }

    pub fn verify_as_subprotocol(&mut self, trans: &mut Transcript<F>) -> SingleMatReduction<F> {
        let point = read_matrix_point(trans, self.protocol_input.shape_a);
        let value = trans.get_at_position(trans.pointer);
        trans.pointer += 1;
        self.build_reduction(value, point)
    }

    fn build_reduction(&self, value: F, point: (Vec<F>, Vec<F>)) -> SingleMatReduction<F> {
        SingleMatReduction {
            ok: value.is_zero(),
            a: EvalWithPointMat { value, point },
        }
    }
}

fn sample_matrix_point<
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
>(
    trans: &mut Transcript<F>,
    shape: (usize, usize),
) -> (Vec<F>, Vec<F>) {
    let row_point = (0..shape.0.ilog2())
        .map(|_| trans.gen_challenge())
        .collect();
    let col_point = (0..shape.1.ilog2())
        .map(|_| trans.gen_challenge())
        .collect();
    (row_point, col_point)
}

fn read_matrix_point<
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
>(
    trans: &mut Transcript<F>,
    shape: (usize, usize),
) -> (Vec<F>, Vec<F>) {
    let mut row_point = Vec::with_capacity(shape.0.ilog2() as usize);
    let mut col_point = Vec::with_capacity(shape.1.ilog2() as usize);
    for _ in 0..shape.0.ilog2() {
        row_point.push(trans.get_at_position(trans.pointer));
        trans.pointer += 1;
    }
    for _ in 0..shape.1.ilog2() {
        col_point.push(trans.get_at_position(trans.pointer));
        trans.pointer += 1;
    }
    (row_point, col_point)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr as BlsFr;

    #[test]
    fn test_eqzero_protocol_flow() {
        let shape = (8, 8);
        let mut prover = EqZero::<BlsFr>::new(shape);
        let mut trans = Transcript::new(BlsFr::from(0u64));
        let reduction = prover.reduce_prover(&mut trans);
        assert!(reduction.ok);

        let mut verifier = EqZero::<BlsFr>::new(shape);
        let mut verifier_trans = trans.clone();
        verifier_trans.reset_pointer();
        let verifier_reduction = verifier.verify_as_subprotocol(&mut verifier_trans);
        assert!(verifier_reduction.ok);
        assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());
    }
}
