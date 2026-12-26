//! Matrix subtraction reduction.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use fsproof::helper_trans::Transcript;
use mat::utils::matdef::DenseMatFieldCM;

use crate::atomic_protocol::{AtomicMatProtocolInput, BinaryMatReduction, EvalWithPointMat, MatOp};

#[derive(Debug, Clone)]
pub struct MatSub<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize>
{
    pub protocol_input: AtomicMatProtocolInput<F>,
}

impl<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize> MatSub<F> {
    pub fn new(
        hat_c: F,
        point_c: (Vec<F>, Vec<F>),
        shape_c: (usize, usize),
        shape_a: (usize, usize),
        shape_b: (usize, usize),
    ) -> Self {
        let protocol_input = AtomicMatProtocolInput {
            op: MatOp::Sub,
            a: DenseMatFieldCM::new(shape_a.0, shape_a.1),
            b: DenseMatFieldCM::new(shape_b.0, shape_b.1),
            hat_c,
            point_c,
            shape_a,
            shape_b,
            shape_c,
        };
        Self { protocol_input }
    }

    pub fn set_input(&mut self, mat_a: DenseMatFieldCM<F>, mat_b: DenseMatFieldCM<F>) {
        self.protocol_input.a = mat_a;
        self.protocol_input.b = mat_b;
    }

    pub fn clear(&mut self) {
        self.protocol_input.clear();
    }

    pub fn reduce_prover(&mut self, trans: &mut Transcript<F>) -> BinaryMatReduction<F> {
        let point = self.protocol_input.point_c.clone();
        let hat_a = self.protocol_input.a.proj_lr_challenges(&point.0, &point.1);
        let hat_b = self.protocol_input.b.proj_lr_challenges(&point.0, &point.1);
        trans.push_response(hat_a);
        trans.push_response(hat_b);
        self.build_reduction(hat_a, hat_b)
    }

    pub fn verify_as_subprotocol(&mut self, trans: &mut Transcript<F>) -> BinaryMatReduction<F> {
        let hat_a = trans.get_at_position(trans.pointer);
        trans.pointer += 1;
        let hat_b = trans.get_at_position(trans.pointer);
        trans.pointer += 1;
        self.build_reduction(hat_a, hat_b)
    }

    fn build_reduction(&self, hat_a: F, hat_b: F) -> BinaryMatReduction<F> {
        let point = self.protocol_input.point_c.clone();
        BinaryMatReduction {
            ok: hat_a - hat_b == self.protocol_input.hat_c,
            a: EvalWithPointMat {
                value: hat_a,
                point: point.clone(),
            },
            b: EvalWithPointMat {
                value: hat_b,
                point,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr as BlsFr;
    use ark_std::{test_rng, UniformRand};

    fn rand_mat(rows: usize, cols: usize) -> DenseMatFieldCM<BlsFr> {
        let mut rng = test_rng();
        DenseMatFieldCM::from_data(
            (0..cols)
                .map(|_| (0..rows).map(|_| BlsFr::rand(&mut rng)).collect())
                .collect(),
        )
    }

    #[test]
    fn test_sub_protocol_basic() {
        let mut rng = test_rng();
        let shape = (4, 4);
        let a = rand_mat(shape.0, shape.1);
        let b = rand_mat(shape.0, shape.1);
        let point = (
            (0..shape.0.ilog2())
                .map(|_| BlsFr::rand(&mut rng))
                .collect::<Vec<_>>(),
            (0..shape.1.ilog2())
                .map(|_| BlsFr::rand(&mut rng))
                .collect::<Vec<_>>(),
        );
        let hat_c =
            a.proj_lr_challenges(&point.0, &point.1) - b.proj_lr_challenges(&point.0, &point.1);

        let mut prover = MatSub::<BlsFr>::new(hat_c, point.clone(), shape, shape, shape);
        prover.set_input(a, b);
        let mut trans = Transcript::new(hat_c);
        let reduction = prover.reduce_prover(&mut trans);
        assert!(reduction.ok);

        let mut verifier = MatSub::<BlsFr>::new(hat_c, point, shape, shape, shape);
        let mut verifier_trans = trans.clone();
        verifier_trans.reset_pointer();
        let verifier_reduction = verifier.verify_as_subprotocol(&mut verifier_trans);
        assert!(verifier_reduction.ok);
        assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());
    }
}
