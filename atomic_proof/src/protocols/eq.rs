//! Matrix equality reduction.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use fsproof::helper_trans::Transcript;
use mat::utils::matdef::DenseMatFieldCM;

use crate::atomic_protocol::{AtomicMatProtocolInput, BinaryMatReduction, EvalWithPointMat, MatOp};

#[derive(Debug, Clone)]
pub struct MatEq<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize> {
    pub protocol_input: AtomicMatProtocolInput<F>,
}

impl<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize> MatEq<F> {
    pub fn new(shape: (usize, usize)) -> Self {
        let protocol_input = AtomicMatProtocolInput {
            op: MatOp::Eq,
            a: DenseMatFieldCM::new(shape.0, shape.1),
            b: DenseMatFieldCM::new(shape.0, shape.1),
            hat_c: F::zero(),
            point_c: (Vec::new(), Vec::new()),
            shape_a: shape,
            shape_b: shape,
            shape_c: shape,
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
        let point = sample_matrix_point(trans, self.protocol_input.shape_a);
        let hat_a = self.protocol_input.a.proj_lr_challenges(&point.0, &point.1);
        let hat_b = self.protocol_input.b.proj_lr_challenges(&point.0, &point.1);
        trans.push_response(hat_a);
        trans.push_response(hat_b);
        self.build_reduction(hat_a, hat_b, point)
    }

    pub fn verify_as_subprotocol(&mut self, trans: &mut Transcript<F>) -> BinaryMatReduction<F> {
        let point = read_matrix_point(trans, self.protocol_input.shape_a);
        let hat_a = trans.get_at_position(trans.pointer);
        trans.pointer += 1;
        let hat_b = trans.get_at_position(trans.pointer);
        trans.pointer += 1;
        self.build_reduction(hat_a, hat_b, point)
    }

    fn build_reduction(
        &self,
        hat_a: F,
        hat_b: F,
        point: (Vec<F>, Vec<F>),
    ) -> BinaryMatReduction<F> {
        BinaryMatReduction {
            ok: hat_a == hat_b,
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
    fn test_eq_protocol_basic() {
        let shape = (4, 4);
        let a = rand_mat(shape.0, shape.1);
        let mut prover = MatEq::<BlsFr>::new(shape);
        prover.set_input(a.clone(), a);
        let mut trans = Transcript::new(BlsFr::from(7u64));
        let reduction = prover.reduce_prover(&mut trans);
        assert!(reduction.ok);

        let mut verifier = MatEq::<BlsFr>::new(shape);
        let mut verifier_trans = trans.clone();
        verifier_trans.reset_pointer();
        let verifier_reduction = verifier.verify_as_subprotocol(&mut verifier_trans);
        assert!(verifier_reduction.ok);
        assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());
    }
}
