//! Inner product protocol for Frobenius matrix inner products.
//!
//! The prover folds columns first and rows second, matching the transcript and
//! final claims that a col-major flattening would produce without allocating the
//! flattened vectors.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use std::mem;

use fsproof::helper_trans::{TransElem, Transcript};
use mat::utils::matdef::DenseMatFieldCM;
use rayon::prelude::*;

use crate::atomic_protocol::{AtomicMatProtocolInput, MatOp};

#[derive(Debug, Clone)]
pub struct MatIP<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize> {
    pub protocol_input: AtomicMatProtocolInput<F>,
}

#[derive(Debug, Clone)]
pub struct MatIPReduction<F: PrimeField> {
    pub ok: bool,
    pub hat_c: F,
    pub hat_a: F,
    pub hat_b: F,
    pub point_a: (Vec<F>, Vec<F>),
    pub point_b: (Vec<F>, Vec<F>),
    pub challenges: Vec<F>,
    pub responses: Vec<F>,
}

impl<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize> MatIP<F> {
    pub fn new(c: F, shape: (usize, usize)) -> Self {
        validate_power_of_two_shape(shape);
        let protocol_input = AtomicMatProtocolInput {
            op: MatOp::InnerProduct,
            a: DenseMatFieldCM::new(shape.0, shape.1),
            b: DenseMatFieldCM::new(shape.0, shape.1),
            hat_c: c,
            point_c: (Vec::new(), Vec::new()),
            shape_a: shape,
            shape_b: shape,
            shape_c: (1, 1),
        };

        Self { protocol_input }
    }

    pub fn set_input(&mut self, mat_a: DenseMatFieldCM<F>, mat_b: DenseMatFieldCM<F>) {
        if mat_a.shape != self.protocol_input.shape_a || mat_b.shape != self.protocol_input.shape_b
        {
            panic!("MatIP input matrix shape does not match protocol shape");
        }
        self.protocol_input.a = mat_a;
        self.protocol_input.b = mat_b;
    }

    pub fn clear(&mut self) {
        self.protocol_input.clear();
    }

    pub fn reduce_prover(&mut self, trans: &mut Transcript<F>) -> MatIPReduction<F> {
        self.reduce_prover_matrix_core(trans)
    }

    pub fn verify_as_subprotocol(&mut self, trans: &mut Transcript<F>) -> MatIPReduction<F> {
        self.verify_as_subprotocol_matrix_core(trans)
    }

    fn reduce_prover_matrix_core(&mut self, trans: &mut Transcript<F>) -> MatIPReduction<F> {
        let (rows, cols) = self.protocol_input.shape_a;
        let row_log = rows.ilog2() as usize;
        let col_log = cols.ilog2() as usize;
        let mut current_rows = rows;
        let mut current_cols = cols;
        let mut mat_a = mem::take(&mut self.protocol_input.a.data);
        let mut mat_b = mem::take(&mut self.protocol_input.b.data);

        let mut challenges = Vec::with_capacity(row_log + col_log);
        let mut challenges_inv = Vec::with_capacity(row_log + col_log);
        let mut l_vec = Vec::with_capacity(row_log + col_log);
        let mut r_vec = Vec::with_capacity(row_log + col_log);
        let mut rhs = F::zero();

        for _ in 0..col_log {
            let half_cols = current_cols / 2;
            let (l_tr, r_tr) = matrix_cols_cross_ips(&mat_a, &mat_b, current_rows, half_cols);
            push_round(
                trans,
                l_tr,
                r_tr,
                &mut l_vec,
                &mut r_vec,
                &mut challenges,
                &mut challenges_inv,
            );
            let x = *challenges.last().unwrap();
            let x_inv = *challenges_inv.last().unwrap();
            rhs += l_tr * x + r_tr * x_inv;

            fold_columns_in_place(&mut mat_a, current_rows, half_cols, x_inv);
            fold_columns_in_place(&mut mat_b, current_rows, half_cols, x);
            current_cols = half_cols;
        }

        for _ in 0..row_log {
            let half_rows = current_rows / 2;
            let (l_tr, r_tr) = matrix_rows_cross_ips(&mat_a, &mat_b, half_rows, current_rows);
            push_round(
                trans,
                l_tr,
                r_tr,
                &mut l_vec,
                &mut r_vec,
                &mut challenges,
                &mut challenges_inv,
            );
            let x = *challenges.last().unwrap();
            let x_inv = *challenges_inv.last().unwrap();
            rhs += l_tr * x + r_tr * x_inv;

            fold_rows_in_place(&mut mat_a, half_rows, x_inv);
            fold_rows_in_place(&mut mat_b, half_rows, x);
            current_rows = half_rows;
        }

        let a_reduce = mat_a[0][0];
        let b_reduce = mat_b[0][0];
        trans.push_response(a_reduce);
        trans.push_response(b_reduce);

        let col_a_point = challenges_inv[..col_log].to_vec();
        let row_a_point = challenges_inv[col_log..].to_vec();
        let col_b_point = challenges[..col_log].to_vec();
        let row_b_point = challenges[col_log..].to_vec();
        let response_values = [l_vec.as_slice(), r_vec.as_slice()].concat();

        MatIPReduction {
            ok: a_reduce * b_reduce - rhs == self.protocol_input.hat_c,
            hat_c: self.protocol_input.hat_c,
            hat_a: a_reduce,
            hat_b: b_reduce,
            point_a: (row_a_point, col_a_point),
            point_b: (row_b_point, col_b_point),
            challenges,
            responses: response_values,
        }
    }

    fn verify_as_subprotocol_matrix_core(&self, trans: &mut Transcript<F>) -> MatIPReduction<F> {
        let (rows, cols) = self.protocol_input.shape_a;
        let row_log = rows.ilog2() as usize;
        let col_log = cols.ilog2() as usize;
        let rounds = row_log + col_log;

        let mut flag = true;
        let mut challenges = Vec::with_capacity(rounds);
        let mut challenges_inv = Vec::with_capacity(rounds);
        let mut l_vec = Vec::with_capacity(rounds);
        let mut r_vec = Vec::with_capacity(rounds);
        let mut rhs = F::zero();

        for _ in 0..rounds {
            if trans.pointer + 2 >= trans.trans_seq.len() {
                flag = false;
                break;
            }
            let (
                TransElem::Response(l_tr),
                TransElem::Response(r_tr),
                TransElem::Challenge(x),
            ) = (
                &trans.trans_seq[trans.pointer],
                &trans.trans_seq[trans.pointer + 1],
                &trans.trans_seq[trans.pointer + 2],
            ) else {
                return empty_reduction();
            };
            let (l_tr, r_tr, x) = (*l_tr, *r_tr, *x);
            trans.pointer += 3;
            let Some(x_inv) = x.inverse() else { return empty_reduction(); };

            rhs += l_tr * x + r_tr * x_inv;
            l_vec.push(l_tr);
            r_vec.push(r_tr);
            challenges.push(x);
            challenges_inv.push(x_inv);
        }

        if !flag || trans.pointer + 1 >= trans.trans_seq.len() {
            return empty_reduction();
        }

        let (TransElem::Response(a_reduce), TransElem::Response(b_reduce)) =
            (&trans.trans_seq[trans.pointer], &trans.trans_seq[trans.pointer + 1])
        else { return empty_reduction(); };
        let (a_reduce, b_reduce) = (*a_reduce, *b_reduce);
        trans.pointer += 2;

        if a_reduce * b_reduce - rhs != self.protocol_input.hat_c {
            flag = false;
        }

        let response_values = [l_vec.as_slice(), r_vec.as_slice()].concat();

        MatIPReduction {
            ok: flag,
            hat_c: self.protocol_input.hat_c,
            hat_a: a_reduce,
            hat_b: b_reduce,
            point_a: (
                challenges_inv[col_log..].to_vec(),
                challenges_inv[..col_log].to_vec(),
            ),
            point_b: (
                challenges[col_log..].to_vec(),
                challenges[..col_log].to_vec(),
            ),
            challenges,
            responses: response_values,
        }
    }
}

fn validate_power_of_two_shape(shape: (usize, usize)) {
    if shape.0 == 0 || shape.1 == 0 || !shape.0.is_power_of_two() || !shape.1.is_power_of_two() {
        panic!("MatIP shape must have non-zero power-of-two dimensions");
    }
}

fn matrix_cols_cross_ips<F: PrimeField>(
    mat_a: &[Vec<F>],
    mat_b: &[Vec<F>],
    rows: usize,
    half_cols: usize,
) -> (F, F) {
    (0..half_cols)
        .into_par_iter()
        .map(|col| {
            (
                inner_product_serial(&mat_a[col][..rows], &mat_b[half_cols + col][..rows]),
                inner_product_serial(&mat_a[half_cols + col][..rows], &mat_b[col][..rows]),
            )
        })
        .reduce(
            || (F::zero(), F::zero()),
            |left, right| (left.0 + right.0, left.1 + right.1),
        )
}

fn matrix_rows_cross_ips<F: PrimeField>(
    mat_a: &[Vec<F>],
    mat_b: &[Vec<F>],
    half_rows: usize,
    current_rows: usize,
) -> (F, F) {
    mat_a
        .par_iter()
        .zip(mat_b.par_iter())
        .map(|(col_a, col_b)| {
            (
                inner_product_serial(&col_a[..half_rows], &col_b[half_rows..current_rows]),
                inner_product_serial(&col_a[half_rows..current_rows], &col_b[..half_rows]),
            )
        })
        .reduce(
            || (F::zero(), F::zero()),
            |left, right| (left.0 + right.0, left.1 + right.1),
        )
}

fn fold_columns_in_place<F: PrimeField + Send + Sync>(
    matrix: &mut Vec<Vec<F>>,
    rows: usize,
    half_cols: usize,
    challenge: F,
) {
    let (left, right) = matrix.split_at_mut(half_cols);
    left.par_iter_mut()
        .zip(right.par_iter())
        .for_each(|(left_col, right_col)| {
            for row in 0..rows {
                left_col[row] += right_col[row] * challenge;
            }
        });
    matrix.truncate(half_cols);
}

fn fold_rows_in_place<F: PrimeField + Send + Sync>(
    matrix: &mut [Vec<F>],
    half_rows: usize,
    challenge: F,
) {
    matrix.par_iter_mut().for_each(|col| {
        let (left, right) = col.split_at_mut(half_rows);
        for row in 0..half_rows {
            left[row] += right[row] * challenge;
        }
        col.truncate(half_rows);
    });
}

fn inner_product_serial<F: PrimeField>(left: &[F], right: &[F]) -> F {
    left.iter()
        .zip(right.iter())
        .map(|(left, right)| *left * right)
        .sum()
}

fn push_round<F>(
    trans: &mut Transcript<F>,
    l_tr: F,
    r_tr: F,
    l_vec: &mut Vec<F>,
    r_vec: &mut Vec<F>,
    challenges: &mut Vec<F>,
    challenges_inv: &mut Vec<F>,
) where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    trans.push_response(l_tr);
    l_vec.push(l_tr);

    trans.push_response(r_tr);
    r_vec.push(r_tr);

    let x = trans.gen_challenge();
    let x_inv = x.inverse().unwrap();
    challenges.push(x);
    challenges_inv.push(x_inv);
}

fn empty_reduction<F: PrimeField>() -> MatIPReduction<F> {
    MatIPReduction {
        ok: false,
        hat_c: F::zero(),
        hat_a: F::zero(),
        hat_b: F::zero(),
        point_a: (Vec::new(), Vec::new()),
        point_b: (Vec::new(), Vec::new()),
        challenges: Vec::new(),
        responses: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr;
    use ark_std::test_rng;
    use mat::utils::linear;

    fn random_matrix(rows: usize, cols: usize) -> DenseMatFieldCM<Fr> {
        let mut rng = test_rng();
        DenseMatFieldCM::from_data(
            (0..cols)
                .map(|_| (0..rows).map(|_| Fr::rand(&mut rng)).collect())
                .collect(),
        )
    }

    #[test]
    fn matrix_challenge_rejects_response_tag_zero_and_truncation() {
        let a = random_matrix(2, 2);
        let b = random_matrix(2, 2);
        let value = linear::inner_product_slice(&a.to_vec(), &b.to_vec());
        let mut protocol = MatIP::new(value, a.shape);
        protocol.set_input(a, b);
        let mut transcript = Transcript::new(value);
        assert!(protocol.reduce_prover(&mut transcript).ok);
        let index = transcript.trans_seq.iter().position(|e| matches!(e, TransElem::Challenge(_))).unwrap();
        let challenge = match transcript.trans_seq[index] {
            TransElem::Challenge(value) => value, _ => unreachable!(),
        };
        for element in [TransElem::Response(challenge), TransElem::Challenge(Fr::from(0u64))] {
            let mut invalid = transcript.clone();
            invalid.trans_seq[index] = element;
            invalid.reset_pointer();
            assert!(!protocol.verify_as_subprotocol(&mut invalid).ok);
        }
        for cut in 1..transcript.trans_seq.len() {
            let mut truncated = transcript.clone();
            truncated.trans_seq.truncate(cut);
            truncated.reset_pointer();
            assert!(!protocol.verify_as_subprotocol(&mut truncated).ok);
        }
    }

    #[test]
    fn test_matip_reduce_and_verify() {
        let mat_a = random_matrix(4, 2);
        let mat_b = random_matrix(4, 2);
        let c = linear::inner_product_slice(&mat_a.to_vec(), &mat_b.to_vec());

        let mut prover = MatIP::new(c, mat_a.shape);
        prover.set_input(mat_a.clone(), mat_b.clone());
        let mut trans = Transcript::new(c);
        let reduction = prover.reduce_prover(&mut trans);
        assert!(reduction.ok);

        let a_hat = reduction.hat_a;
        let a_point = reduction.point_a;
        let b_hat = reduction.hat_b;
        let b_point = reduction.point_b;
        assert_eq!(a_point.0.len(), mat_a.shape.0.ilog2() as usize);
        assert_eq!(a_point.1.len(), mat_a.shape.1.ilog2() as usize);
        assert_eq!(a_hat, mat_a.proj_lr_challenges(&a_point.0, &a_point.1));
        assert_eq!(b_hat, mat_b.proj_lr_challenges(&b_point.0, &b_point.1));

        let mut verifier = MatIP::new(c, mat_a.shape);
        let mut verifier_trans = trans.clone();
        verifier_trans.reset_pointer();
        let verifier_reduction = verifier.verify_as_subprotocol(&mut verifier_trans);
        assert!(verifier_reduction.ok);
        assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());
    }

    #[test]
    fn test_matip_returns_indices() {
        let mat_a = random_matrix(2, 2);
        let mat_b = random_matrix(2, 2);
        let c = linear::inner_product_slice(&mat_a.to_vec(), &mat_b.to_vec());

        let mut protocol = MatIP::new(c, mat_a.shape);
        protocol.set_input(mat_a, mat_b);
        let mut trans = Transcript::new(c);
        let reduction = protocol.reduce_prover(&mut trans);
        assert!(reduction.ok);
        assert_eq!(reduction.hat_c, c);
        assert_eq!(reduction.point_a.0.len(), 1);
        assert_eq!(reduction.point_a.1.len(), 1);
        assert_eq!(reduction.challenges.len(), 2);
        assert_eq!(reduction.responses.len(), 4);
        assert_eq!(trans.trans_seq.len(), 1 + 2 * 3 + 2);
    }
}
