//! Matrix multiplication reduction.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use fsproof::helper_trans::Transcript;
use mat::utils::matdef::DenseMatFieldCM;

use crate::atomic_protocol::{AtomicMatProtocolInput, BinaryMatReduction, EvalWithPointMat, MatOp};
use crate::protocols::litebullet::LiteBullet;

#[derive(Debug, Clone)]
pub struct MatMul<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize>
{
    pub protocol_input: AtomicMatProtocolInput<F>,
    pub litebullet: LiteBullet<F>,
}

impl<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize> MatMul<F> {
    pub fn new(
        hat_c: F,
        point_c: (Vec<F>, Vec<F>),
        shape_c: (usize, usize),
        shape_a: (usize, usize),
        shape_b: (usize, usize),
    ) -> Self {
        let protocol_input = AtomicMatProtocolInput {
            op: MatOp::Mul,
            a: DenseMatFieldCM::new(shape_a.0, shape_a.1),
            b: DenseMatFieldCM::new(shape_b.0, shape_b.1),
            hat_c,
            point_c,
            shape_a,
            shape_b,
            shape_c,
        };
        let litebullet = LiteBullet::new(hat_c, shape_a.1);
        Self {
            protocol_input,
            litebullet,
        }
    }

    pub fn set_input(&mut self, mat_a: DenseMatFieldCM<F>, mat_b: DenseMatFieldCM<F>) {
        self.protocol_input.a = mat_a;
        self.protocol_input.b = mat_b;
    }

    pub fn clear(&mut self) {
        self.protocol_input.clear();
        self.litebullet.clear();
    }

    pub fn reduce_prover(&mut self, trans: &mut Transcript<F>) -> BinaryMatReduction<F> {
        let xl = self.protocol_input.point_c.0.clone();
        let xr = self.protocol_input.point_c.1.clone();
        let left_projection = self.protocol_input.a.proj_left_challenges(&xl);
        let right_projection = self.protocol_input.b.proj_right_challenges(&xr);
        self.litebullet.set_input(left_projection, right_projection);
        let reduction = self.litebullet.reduce_prover(trans);
        self.build_reduction(
            reduction.ok,
            reduction.a.value,
            reduction.b.value,
            reduction.a.point,
            reduction.b.point,
        )
    }

    pub fn verify_as_subprotocol(&mut self, trans: &mut Transcript<F>) -> BinaryMatReduction<F> {
        self.litebullet = LiteBullet::new(self.protocol_input.hat_c, self.protocol_input.shape_a.1);
        let reduction = self.litebullet.verify_as_subprotocol(trans);
        self.build_reduction(
            reduction.ok,
            reduction.a.value,
            reduction.b.value,
            reduction.a.point,
            reduction.b.point,
        )
    }

    fn build_reduction(
        &self,
        ok: bool,
        a_value: F,
        b_value: F,
        shared_point_a: Vec<F>,
        shared_point_b: Vec<F>,
    ) -> BinaryMatReduction<F> {
        let xl = self.protocol_input.point_c.0.clone();
        let xr = self.protocol_input.point_c.1.clone();
        BinaryMatReduction {
            ok,
            a: EvalWithPointMat {
                value: a_value,
                point: (xl, shared_point_a),
            },
            b: EvalWithPointMat {
                value: b_value,
                point: (shared_point_b, xr),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr as BlsFr;
    use ark_std::{test_rng, UniformRand};
    use mat::utils::linear;

    #[test]
    fn test_matmul_with_square_matrices() {
        let shape_a = (4usize, 4usize);
        let shape_b = (4usize, 4usize);
        let shape_c = (4usize, 4usize);
        let mut rng = test_rng();
        let point_c = (
            (0..shape_a.0.ilog2())
                .map(|_| BlsFr::rand(&mut rng))
                .collect::<Vec<_>>(),
            (0..shape_b.1.ilog2())
                .map(|_| BlsFr::rand(&mut rng))
                .collect::<Vec<_>>(),
        );

        let mat_a = DenseMatFieldCM::from_data(
            (0..shape_a.1)
                .map(|_| (0..shape_a.0).map(|_| BlsFr::rand(&mut rng)).collect())
                .collect(),
        );
        let mat_b = DenseMatFieldCM::from_data(
            (0..shape_b.1)
                .map(|_| (0..shape_b.0).map(|_| BlsFr::rand(&mut rng)).collect())
                .collect(),
        );
        let hat_c = linear::inner_product(
            &mat_a.proj_left_challenges(&point_c.0),
            &mat_b.proj_right_challenges(&point_c.1),
        );

        let mut prover = MatMul::new(hat_c, point_c.clone(), shape_c, shape_a, shape_b);
        prover.set_input(mat_a.clone(), mat_b.clone());
        let mut trans = Transcript::new(hat_c);
        let reduction = prover.reduce_prover(&mut trans);
        assert!(reduction.ok);
        assert_eq!(
            reduction.a.value,
            mat_a.proj_lr_challenges(&reduction.a.point.0, &reduction.a.point.1)
        );
        assert_eq!(
            reduction.b.value,
            mat_b.proj_lr_challenges(&reduction.b.point.0, &reduction.b.point.1)
        );

        let mut verifier = MatMul::new(hat_c, point_c, shape_c, shape_a, shape_b);
        let mut verifier_trans = trans.clone();
        verifier_trans.reset_pointer();
        let verifier_reduction = verifier.verify_as_subprotocol(&mut verifier_trans);
        assert!(verifier_reduction.ok);
        assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());
    }
}
