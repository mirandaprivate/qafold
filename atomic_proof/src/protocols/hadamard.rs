//! Hadamard product reduction through LiteBullet.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use fsproof::helper_trans::Transcript;
use mat::utils::matdef::DenseMatFieldCM;
use mat::utils::{linear, xi};
use rayon::prelude::*;
use std::time::Instant;

use crate::atomic_protocol::{AtomicMatProtocolInput, BinaryMatReduction, EvalWithPointMat, MatOp};
use crate::protocols::litebullet::LiteBullet;

#[derive(Debug, Clone)]
pub struct Hadamard<
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
> {
    pub protocol_input: AtomicMatProtocolInput<F>,
    pub litebullet: LiteBullet<F>,
}

impl<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize> Hadamard<F> {
    pub fn new(
        hat_c: F,
        point_c: (Vec<F>, Vec<F>),
        shape_c: (usize, usize),
        shape_a: (usize, usize),
        shape_b: (usize, usize),
    ) -> Self {
        let protocol_input = AtomicMatProtocolInput {
            op: MatOp::Hadamard,
            a: DenseMatFieldCM::new(shape_a.0, shape_a.1),
            b: DenseMatFieldCM::new(shape_b.0, shape_b.1),
            hat_c,
            point_c,
            shape_a,
            shape_b,
            shape_c,
        };

        let litebullet = LiteBullet::new(hat_c, shape_a.0 * shape_a.1);
        Self {
            protocol_input,
            litebullet,
        }
    }

    pub fn set_input(&mut self, mat_a: DenseMatFieldCM<F>, mat_b: DenseMatFieldCM<F>) {
        let total_timer = Instant::now();
        let mut step_timer = Instant::now();
        let mut timings = Vec::new();

        if mat_a.shape != self.protocol_input.shape_a || mat_b.shape != self.protocol_input.shape_b
        {
            panic!("Hadamard input matrix shape does not match protocol shape");
        }
        record_timing(&mut timings, &mut step_timer, "input validation");

        let xl = self.protocol_input.point_c.0.clone();
        let xr = self.protocol_input.point_c.1.clone();
        let xi_l = xi::xi_from_challenges::<F>(&xl);
        let xi_r = xi::xi_from_challenges::<F>(&xr);
        record_timing(&mut timings, &mut step_timer, "xi weights");

        let vec_a_prime = weighted_col_major_vec(mat_a, &xi_l, &xi_r);
        record_timing(&mut timings, &mut step_timer, "weighted a vector");
        let vec_b = into_col_major_vec(mat_b);
        record_timing(&mut timings, &mut step_timer, "b vector flatten");
        self.litebullet.set_input(vec_a_prime, vec_b);
        record_timing(&mut timings, &mut step_timer, "litebullet set_input");

        println!("Hadamard set_input internal timings");
        println!(
            "  shape_a={:?}, shape_b={:?}",
            self.protocol_input.shape_a, self.protocol_input.shape_b
        );
        for (label, seconds) in timings {
            println!("  {label}: {seconds:.6} s");
        }
        println!(
            "  total inside set_input: {:.6} s",
            total_timer.elapsed().as_secs_f64()
        );
    }

    pub fn clear(&mut self) {
        self.protocol_input.clear();
        self.litebullet.clear();
    }

    pub fn reduce_prover(&mut self, trans: &mut Transcript<F>) -> BinaryMatReduction<F> {
        let reduction = self.litebullet.reduce_prover(trans);
        self.matrix_reduction_from_litebullet(
            reduction.ok,
            reduction.a.value,
            reduction.b.value,
            reduction.challenges,
        )
    }

    pub fn verify_as_subprotocol(&mut self, trans: &mut Transcript<F>) -> BinaryMatReduction<F> {
        self.litebullet = LiteBullet::new(
            self.protocol_input.hat_c,
            self.protocol_input.shape_a.0 * self.protocol_input.shape_a.1,
        );
        let reduction = self.litebullet.verify_as_subprotocol(trans);
        self.matrix_reduction_from_litebullet(
            reduction.ok,
            reduction.a.value,
            reduction.b.value,
            reduction.challenges,
        )
    }

    fn matrix_reduction_from_litebullet(
        &self,
        ok: bool,
        a_value: F,
        b_value: F,
        challenges: Vec<F>,
    ) -> BinaryMatReduction<F> {
        let log_rows = self.protocol_input.point_c.0.len();
        let log_cols = self.protocol_input.point_c.1.len();
        if challenges.len() != log_rows + log_cols {
            return BinaryMatReduction {
                ok: false,
                a: EvalWithPointMat {
                    value: F::zero(),
                    point: (Vec::new(), Vec::new()),
                },
                b: EvalWithPointMat {
                    value: F::zero(),
                    point: (Vec::new(), Vec::new()),
                },
            };
        }

        let x = [
            self.protocol_input.point_c.1.as_slice(),
            self.protocol_input.point_c.0.as_slice(),
        ]
        .concat();
        let challenges_inv = challenges
            .iter()
            .map(|challenge| challenge.inverse().unwrap())
            .collect::<Vec<_>>();
        let x_prime = linear::vec_element_wise_mul(&x, &challenges_inv);

        let a_point = (x_prime[log_cols..].to_vec(), x_prime[..log_cols].to_vec());
        let b_point = (
            challenges[log_cols..].to_vec(),
            challenges[..log_cols].to_vec(),
        );

        BinaryMatReduction {
            ok,
            a: EvalWithPointMat {
                value: a_value,
                point: a_point,
            },
            b: EvalWithPointMat {
                value: b_value,
                point: b_point,
            },
        }
    }
}

fn weighted_col_major_vec<F>(
    matrix: DenseMatFieldCM<F>,
    row_weights: &[F],
    col_weights: &[F],
) -> Vec<F>
where
    F: PrimeField + Send + Sync,
{
    if matrix.shape.0 > row_weights.len() || matrix.shape.1 > col_weights.len() {
        panic!("Hadamard weight vector is shorter than the matrix shape");
    }

    let rows = matrix.shape.0;
    let cols = matrix.shape.1;
    let mut values = vec![F::zero(); rows * cols];
    values
        .par_chunks_mut(rows)
        .zip(matrix.data.into_par_iter().enumerate())
        .for_each(|(target_col, (col, source_col))| {
            let col_weight = col_weights[col];
            target_col
                .iter_mut()
                .zip(source_col)
                .enumerate()
                .for_each(|(row, (target, value))| {
                    *target = value * row_weights[row] * col_weight;
                });
        });

    values
}

fn into_col_major_vec<F>(matrix: DenseMatFieldCM<F>) -> Vec<F>
where
    F: PrimeField + Send + Sync,
{
    let rows = matrix.shape.0;
    let cols = matrix.shape.1;
    if cols == 0 {
        return Vec::new();
    }

    let mut values = vec![F::zero(); rows * cols];
    values
        .par_chunks_mut(rows)
        .zip(matrix.data.into_par_iter())
        .for_each(|(target_col, source_col)| {
            target_col
                .iter_mut()
                .zip(source_col)
                .for_each(|(target, value)| *target = value);
        });

    values
}

fn record_timing(
    timings: &mut Vec<(&'static str, f64)>,
    step_timer: &mut Instant,
    label: &'static str,
) {
    timings.push((label, step_timer.elapsed().as_secs_f64()));
    *step_timer = Instant::now();
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr as BlsFr;
    use ark_ff::Zero;
    use ark_std::{test_rng, UniformRand};

    fn random_matrix(rows: usize, cols: usize) -> DenseMatFieldCM<BlsFr> {
        let mut rng = test_rng();
        DenseMatFieldCM::from_data(
            (0..cols)
                .map(|_| (0..rows).map(|_| BlsFr::rand(&mut rng)).collect())
                .collect(),
        )
    }

    #[test]
    fn test_hadamard_new() {
        let mut rng = test_rng();
        let hat_c = BlsFr::rand(&mut rng);
        let point_c = (vec![BlsFr::rand(&mut rng)], vec![BlsFr::rand(&mut rng)]);
        let hadamard = Hadamard::<BlsFr>::new(hat_c, point_c.clone(), (2, 2), (2, 2), (2, 2));

        assert!(matches!(hadamard.protocol_input.op, MatOp::Hadamard));
        assert_eq!(hadamard.protocol_input.shape_a, (2, 2));
        assert_eq!(hadamard.protocol_input.hat_c, hat_c);
        assert_eq!(hadamard.protocol_input.point_c, point_c);
    }

    #[test]
    fn test_hadamard_protocol_flow() {
        let mut rng = test_rng();
        let shape = (4, 4);
        let mat_a = random_matrix(shape.0, shape.1);
        let mat_b = random_matrix(shape.0, shape.1);
        let mat_c = mat_a.hadamard_prod(&mat_b);
        let point_c = (
            (0..shape.0.ilog2())
                .map(|_| BlsFr::rand(&mut rng))
                .collect(),
            (0..shape.1.ilog2())
                .map(|_| BlsFr::rand(&mut rng))
                .collect(),
        );
        let hat_c = mat_c.proj_lr_challenges(&point_c.0, &point_c.1);

        let mut prover = Hadamard::<BlsFr>::new(hat_c, point_c, shape, shape, shape);
        prover.set_input(mat_a.clone(), mat_b.clone());
        let mut trans = Transcript::new(BlsFr::zero());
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

        let mut verifier = Hadamard::<BlsFr>::new(
            hat_c,
            prover.protocol_input.point_c.clone(),
            shape,
            shape,
            shape,
        );
        let mut verifier_trans = trans.clone();
        verifier_trans.reset_pointer();
        let verifier_reduction = verifier.verify_as_subprotocol(&mut verifier_trans);
        assert!(verifier_reduction.ok);
        assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());
    }
}
