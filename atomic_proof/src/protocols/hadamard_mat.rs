//! Matrix-native Hadamard product reduction.
//!
//! This protocol proves an opening of `A o B` by weighting `A` with the output
//! row and column tensors, then using the MatIP transcript over the virtual
//! padded matrices. It only expands the row and column tensors separately.

use std::mem;
use std::time::{Duration, Instant};

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use fsproof::helper_trans::Transcript;
use mat::utils::matdef::DenseMatFieldCM;
use mat::utils::xi;
use rayon::prelude::*;

use crate::atomic_protocol::{AtomicMatProtocolInput, BinaryMatReduction, EvalWithPointMat, MatOp};
use crate::protocols::matip::MatIP;

#[derive(Debug, Clone)]
pub struct HadamardMat<
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
> {
    pub protocol_input: AtomicMatProtocolInput<F>,
}

impl<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize>
    HadamardMat<F>
{
    pub fn new(
        hat_c: F,
        point_c: (Vec<F>, Vec<F>),
        shape_c: (usize, usize),
        shape_a: (usize, usize),
        shape_b: (usize, usize),
    ) -> Self {
        if shape_a != shape_b {
            panic!("HadamardMat input shapes must match");
        }
        if shape_c.0 < shape_a.0 || shape_c.1 < shape_a.1 {
            panic!("HadamardMat output shape must contain the input shape");
        }
        validate_power_of_two_shape(shape_c);
        validate_point_shape(&point_c, shape_c);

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

        Self { protocol_input }
    }

    pub fn set_input(&mut self, mat_a: DenseMatFieldCM<F>, mat_b: DenseMatFieldCM<F>) {
        if mat_a.shape != self.protocol_input.shape_a || mat_b.shape != self.protocol_input.shape_b
        {
            panic!("HadamardMat input matrix shape does not match protocol shape");
        }
        self.protocol_input.a = mat_a;
        self.protocol_input.b = mat_b;
    }

    pub fn clear(&mut self) {
        self.protocol_input.clear();
    }

    pub fn reduce_prover(&mut self, trans: &mut Transcript<F>) -> BinaryMatReduction<F> {
        self.reduce_prover_matrix_core(trans)
    }

    pub fn reduce_prover_with_ref_a(
        &self,
        mat_a: &DenseMatFieldCM<F>,
        mat_b: DenseMatFieldCM<F>,
        trans: &mut Transcript<F>,
    ) -> BinaryMatReduction<F> {
        if mat_a.shape != self.protocol_input.shape_a || mat_b.shape != self.protocol_input.shape_b
        {
            panic!("HadamardMat input matrix shape does not match protocol shape");
        }
        self.reduce_prover_matrix_ref_a_core(mat_a, mat_b, trans)
    }

    pub fn reduce_prover_with_refs(
        &self,
        mat_a: &DenseMatFieldCM<F>,
        mat_b: &DenseMatFieldCM<F>,
        trans: &mut Transcript<F>,
    ) -> BinaryMatReduction<F> {
        if mat_a.shape != self.protocol_input.shape_a || mat_b.shape != self.protocol_input.shape_b
        {
            panic!("HadamardMat input matrix shape does not match protocol shape");
        }
        self.reduce_prover_matrix_refs_core(mat_a, mat_b, trans)
    }

    pub fn verify_as_subprotocol(&self, trans: &mut Transcript<F>) -> BinaryMatReduction<F> {
        self.verify_as_subprotocol_matrix_core(trans)
    }

    fn reduce_prover_matrix_core(&mut self, trans: &mut Transcript<F>) -> BinaryMatReduction<F> {
        let mut timings = HadamardMatTimings::start();
        let source_shape = self.protocol_input.shape_a;
        let padded_shape = self.protocol_input.shape_c;
        let mut mat_a = mem::take(&mut self.protocol_input.a.data);
        let mat_b = mem::take(&mut self.protocol_input.b.data);
        timings.record("take input matrices");

        let row_weights =
            xi::xi_prefix_from_challenges(&self.protocol_input.point_c.0, source_shape.0);
        let col_weights =
            xi::xi_prefix_from_challenges(&self.protocol_input.point_c.1, source_shape.1);
        timings.record("prepare output weights");
        weight_matrix_in_place(&mut mat_a, &row_weights, &col_weights, source_shape);
        timings.record("weight A by output point");

        let result = reduce_weighted_hadamard_as_virtual_matip(
            self.protocol_input.hat_c,
            &self.protocol_input.point_c,
            padded_shape,
            mat_a,
            mat_b,
            &mut timings,
            trans,
        );
        timings.print(self.protocol_input.shape_a);
        result
    }

    fn reduce_prover_matrix_ref_a_core(
        &self,
        mat_a_ref: &DenseMatFieldCM<F>,
        mat_b: DenseMatFieldCM<F>,
        trans: &mut Transcript<F>,
    ) -> BinaryMatReduction<F> {
        let mut timings = HadamardMatTimings::start();
        let padded_shape = self.protocol_input.shape_c;
        timings.record("take input matrices");

        let row_weights =
            xi::xi_prefix_from_challenges(&self.protocol_input.point_c.0, mat_a_ref.shape.0);
        let col_weights =
            xi::xi_prefix_from_challenges(&self.protocol_input.point_c.1, mat_a_ref.shape.1);
        timings.record("prepare output weights");
        let mat_a = weighted_matrix_from_ref(mat_a_ref, &row_weights, &col_weights);
        timings.record("weight A by output point");

        let result = reduce_weighted_hadamard_as_virtual_matip(
            self.protocol_input.hat_c,
            &self.protocol_input.point_c,
            padded_shape,
            mat_a,
            mat_b.data,
            &mut timings,
            trans,
        );
        timings.print(self.protocol_input.shape_a);
        result
    }

    fn reduce_prover_matrix_refs_core(
        &self,
        mat_a_ref: &DenseMatFieldCM<F>,
        mat_b_ref: &DenseMatFieldCM<F>,
        trans: &mut Transcript<F>,
    ) -> BinaryMatReduction<F> {
        let mut timings = HadamardMatTimings::start();
        let padded_shape = self.protocol_input.shape_c;
        timings.record("take input matrices");

        let row_weights =
            xi::xi_prefix_from_challenges(&self.protocol_input.point_c.0, mat_a_ref.shape.0);
        let col_weights =
            xi::xi_prefix_from_challenges(&self.protocol_input.point_c.1, mat_a_ref.shape.1);
        timings.record("prepare output weights");
        let mat_a = weighted_matrix_from_ref(mat_a_ref, &row_weights, &col_weights);
        timings.record("weight A by output point");

        let result = reduce_weighted_hadamard_as_virtual_matip(
            self.protocol_input.hat_c,
            &self.protocol_input.point_c,
            padded_shape,
            mat_a,
            mat_b_ref.data.clone(),
            &mut timings,
            trans,
        );
        timings.print(self.protocol_input.shape_a);
        result
    }

    fn verify_as_subprotocol_matrix_core(
        &self,
        trans: &mut Transcript<F>,
    ) -> BinaryMatReduction<F> {
        let mut matip = MatIP::new(self.protocol_input.hat_c, self.protocol_input.shape_c);
        let matip_reduction = matip.verify_as_subprotocol(trans);
        matip_reduction_to_hadamard(
            matip_reduction.ok,
            matip_reduction.hat_a,
            matip_reduction.point_a,
            matip_reduction.hat_b,
            matip_reduction.point_b,
            &self.protocol_input.point_c,
        )
    }
}

fn reduce_weighted_hadamard_as_virtual_matip<F>(
    hat_c: F,
    point_c: &(Vec<F>, Vec<F>),
    padded_shape: (usize, usize),
    mut mat_a: Vec<Vec<F>>,
    mut mat_b: Vec<Vec<F>>,
    timings: &mut HadamardMatTimings,
    trans: &mut Transcript<F>,
) -> BinaryMatReduction<F>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    let row_log = padded_shape.0.ilog2() as usize;
    let col_log = padded_shape.1.ilog2() as usize;
    let mut current_rows = padded_shape.0;
    let mut current_cols = padded_shape.1;
    let mut challenges = Vec::with_capacity(row_log + col_log);
    let mut challenges_inv = Vec::with_capacity(row_log + col_log);
    let mut rhs = F::zero();

    for _ in 0..col_log {
        let half_cols = current_cols / 2;
        let (l_tr, r_tr) = virtual_cols_cross_ips(&mat_a, &mat_b, current_rows, half_cols);
        let (x, x_inv) = push_round(trans, l_tr, r_tr);
        rhs += l_tr * x + r_tr * x_inv;
        challenges.push(x);
        challenges_inv.push(x_inv);

        fold_columns_virtual_in_place(&mut mat_a, current_rows, half_cols, x_inv);
        fold_columns_virtual_in_place(&mut mat_b, current_rows, half_cols, x);
        current_cols = half_cols;
    }
    timings.record("fold columns");

    for _ in 0..row_log {
        let half_rows = current_rows / 2;
        let (l_tr, r_tr) = virtual_rows_cross_ips(&mat_a, &mat_b, half_rows, current_rows);
        let (x, x_inv) = push_round(trans, l_tr, r_tr);
        rhs += l_tr * x + r_tr * x_inv;
        challenges.push(x);
        challenges_inv.push(x_inv);

        fold_rows_virtual_in_place(&mut mat_a, half_rows, current_rows, x_inv);
        fold_rows_virtual_in_place(&mut mat_b, half_rows, current_rows, x);
        current_rows = half_rows;
    }
    timings.record("fold rows");

    let a_reduce = first_matrix_entry(&mat_a);
    let b_reduce = first_matrix_entry(&mat_b);
    trans.push_response(a_reduce);
    trans.push_response(b_reduce);
    timings.record("push final claims");

    let result = matip_reduction_to_hadamard(
        a_reduce * b_reduce - rhs == hat_c,
        a_reduce,
        (
            challenges_inv[col_log..].to_vec(),
            challenges_inv[..col_log].to_vec(),
        ),
        b_reduce,
        (
            challenges[col_log..].to_vec(),
            challenges[..col_log].to_vec(),
        ),
        point_c,
    );
    timings.record("build reduction result");
    result
}

fn weight_matrix_in_place<F: PrimeField + Send + Sync>(
    matrix: &mut [Vec<F>],
    row_weights: &[F],
    col_weights: &[F],
    source_shape: (usize, usize),
) {
    if source_shape.0 > row_weights.len() || source_shape.1 > col_weights.len() {
        panic!("HadamardMat weight dimensions do not match the source shape");
    }
    if matrix.len() != source_shape.1 {
        panic!("HadamardMat matrix column count does not match the source shape");
    }

    matrix.par_iter_mut().enumerate().for_each(|(col, values)| {
        if values.len() != source_shape.0 {
            panic!("HadamardMat matrix row count does not match the source shape");
        }
        let col_weight = col_weights[col];
        values
            .iter_mut()
            .zip(row_weights.iter())
            .for_each(|(value, row_weight)| {
                *value *= *row_weight * col_weight;
            });
    });
}

fn weighted_matrix_from_ref<F: PrimeField + Send + Sync>(
    matrix: &DenseMatFieldCM<F>,
    row_weights: &[F],
    col_weights: &[F],
) -> Vec<Vec<F>> {
    if matrix.shape.0 > row_weights.len() || matrix.shape.1 > col_weights.len() {
        panic!("HadamardMat weight dimensions do not match the source shape");
    }

    matrix
        .data
        .par_iter()
        .enumerate()
        .map(|(col, values)| {
            let col_weight = col_weights[col];
            values
                .iter()
                .zip(row_weights.iter())
                .map(|(value, row_weight)| *value * *row_weight * col_weight)
                .collect()
        })
        .collect()
}

fn virtual_cols_cross_ips<F: PrimeField + Send + Sync>(
    mat_a: &[Vec<F>],
    mat_b: &[Vec<F>],
    current_rows: usize,
    half_cols: usize,
) -> (F, F) {
    let active_cols = mat_a.len().max(mat_b.len());
    let cross_cols = half_cols.min(active_cols.saturating_sub(half_cols));
    (0..cross_cols)
        .into_par_iter()
        .map(|col| {
            (
                virtual_inner_product(mat_a.get(col), mat_b.get(half_cols + col), current_rows),
                virtual_inner_product(mat_a.get(half_cols + col), mat_b.get(col), current_rows),
            )
        })
        .reduce(
            || (F::zero(), F::zero()),
            |left, right| (left.0 + right.0, left.1 + right.1),
        )
}

fn virtual_rows_cross_ips<F: PrimeField + Send + Sync>(
    mat_a: &[Vec<F>],
    mat_b: &[Vec<F>],
    half_rows: usize,
    current_rows: usize,
) -> (F, F) {
    let cols = mat_a.len().max(mat_b.len());
    (0..cols)
        .into_par_iter()
        .map(|col| {
            virtual_row_halves(
                mat_a.get(col).map(Vec::as_slice),
                mat_b.get(col).map(Vec::as_slice),
                half_rows,
                current_rows,
            )
        })
        .reduce(
            || (F::zero(), F::zero()),
            |left, right| (left.0 + right.0, left.1 + right.1),
        )
}

fn virtual_inner_product<F: PrimeField>(
    left: Option<&Vec<F>>,
    right: Option<&Vec<F>>,
    len: usize,
) -> F {
    match (left, right) {
        (Some(left), Some(right)) => {
            let limit = len.min(left.len()).min(right.len());
            left[..limit]
                .iter()
                .zip(right[..limit].iter())
                .map(|(left, right)| *left * right)
                .sum()
        }
        _ => F::zero(),
    }
}

fn virtual_row_halves<F: PrimeField>(
    col_a: Option<&[F]>,
    col_b: Option<&[F]>,
    half_rows: usize,
    current_rows: usize,
) -> (F, F) {
    match (col_a, col_b) {
        (Some(col_a), Some(col_b)) => {
            let right_end_a = current_rows.min(col_a.len());
            let right_end_b = current_rows.min(col_b.len());
            let left_count = half_rows
                .min(col_a.len())
                .min(right_end_b.saturating_sub(half_rows));
            let right_count = half_rows
                .min(col_b.len())
                .min(right_end_a.saturating_sub(half_rows));

            let left = (0..left_count)
                .map(|row| col_a[row] * col_b[half_rows + row])
                .sum();
            let right = (0..right_count)
                .map(|row| col_a[half_rows + row] * col_b[row])
                .sum();
            (left, right)
        }
        _ => (F::zero(), F::zero()),
    }
}

fn fold_columns_virtual_in_place<F: PrimeField + Send + Sync>(
    matrix: &mut Vec<Vec<F>>,
    current_rows: usize,
    half_cols: usize,
    challenge: F,
) {
    let old_cols = matrix.len();
    if old_cols > half_cols {
        let (left, right) = matrix.split_at_mut(half_cols);
        left.par_iter_mut()
            .zip(right.par_iter())
            .for_each(|(left_col, right_col)| {
                add_scaled_prefix(left_col, right_col, current_rows, challenge);
            });
    }
    matrix.truncate(old_cols.min(half_cols));
}

fn fold_rows_virtual_in_place<F: PrimeField + Send + Sync>(
    matrix: &mut [Vec<F>],
    half_rows: usize,
    current_rows: usize,
    challenge: F,
) {
    matrix.par_iter_mut().for_each(|col| {
        if col.len() > half_rows {
            let right_end = current_rows.min(col.len());
            let (left, right) = col.split_at_mut(half_rows);
            left.iter_mut()
                .zip(right[..right_end - half_rows].iter())
                .for_each(|(left, right)| {
                    *left += *right * challenge;
                });
            col.truncate(half_rows);
        }
    });
}

fn add_scaled_prefix<F: PrimeField>(
    left: &mut Vec<F>,
    right: &[F],
    current_rows: usize,
    challenge: F,
) {
    let limit = current_rows.min(right.len());
    if left.len() < limit {
        left.resize(limit, F::zero());
    }
    left.iter_mut()
        .zip(right[..limit].iter())
        .for_each(|(left, right)| {
            *left += *right * challenge;
        });
}

fn push_round<F>(trans: &mut Transcript<F>, l_tr: F, r_tr: F) -> (F, F)
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    trans.push_response(l_tr);
    trans.push_response(r_tr);
    let x = trans.gen_challenge();
    let x_inv = x.inverse().unwrap();
    (x, x_inv)
}

fn first_matrix_entry<F: PrimeField>(matrix: &[Vec<F>]) -> F {
    matrix
        .first()
        .and_then(|col| col.first())
        .copied()
        .unwrap_or_else(F::zero)
}

fn matip_reduction_to_hadamard<F: PrimeField>(
    ok: bool,
    a_value: F,
    a_point: (Vec<F>, Vec<F>),
    b_value: F,
    b_point: (Vec<F>, Vec<F>),
    point_c: &(Vec<F>, Vec<F>),
) -> BinaryMatReduction<F> {
    let a_point = (
        point_c
            .0
            .iter()
            .zip(a_point.0.iter())
            .map(|(left, right)| *left * *right)
            .collect(),
        point_c
            .1
            .iter()
            .zip(a_point.1.iter())
            .map(|(left, right)| *left * *right)
            .collect(),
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

fn validate_power_of_two_shape(shape: (usize, usize)) {
    if shape.0 == 0 || shape.1 == 0 || !shape.0.is_power_of_two() || !shape.1.is_power_of_two() {
        panic!("HadamardMat shape must have non-zero power-of-two dimensions");
    }
}

fn validate_point_shape<F: PrimeField>(point: &(Vec<F>, Vec<F>), shape: (usize, usize)) {
    if point.0.len() != shape.0.ilog2() as usize || point.1.len() != shape.1.ilog2() as usize {
        panic!("HadamardMat point length does not match the matrix shape");
    }
}

struct HadamardMatTimings {
    total_start: Instant,
    stage_start: Instant,
    stages: Vec<(&'static str, Duration)>,
}

impl HadamardMatTimings {
    fn start() -> Self {
        let now = Instant::now();
        Self {
            total_start: now,
            stage_start: now,
            stages: Vec::new(),
        }
    }

    fn record(&mut self, label: &'static str) {
        let now = Instant::now();
        self.stages
            .push((label, now.duration_since(self.stage_start)));
        self.stage_start = now;
    }

    fn print(&self, shape: (usize, usize)) {
        println!("HadamardMat prover internal timings");
        println!("  shape: {shape:?}");
        for (label, duration) in &self.stages {
            println!("  {label}: {:.6} s", duration.as_secs_f64());
        }
        println!(
            "  total inside reduce_prover: {:.6} s",
            self.total_start.elapsed().as_secs_f64()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr;
    use ark_std::test_rng;

    fn random_matrix(rows: usize, cols: usize) -> DenseMatFieldCM<Fr> {
        let mut rng = test_rng();
        DenseMatFieldCM::from_data(
            (0..cols)
                .map(|_| (0..rows).map(|_| Fr::rand(&mut rng)).collect())
                .collect(),
        )
    }

    fn hadamard_opening(
        mat_a: &DenseMatFieldCM<Fr>,
        mat_b: &DenseMatFieldCM<Fr>,
        point: &(Vec<Fr>, Vec<Fr>),
    ) -> Fr {
        let row_weights = xi::xi_from_challenges(&point.0);
        let col_weights = xi::xi_from_challenges(&point.1);
        mat_a
            .data
            .par_iter()
            .zip(mat_b.data.par_iter())
            .enumerate()
            .map(|(col, (col_a, col_b))| {
                col_a
                    .iter()
                    .zip(col_b.iter())
                    .zip(row_weights.iter())
                    .map(|((a, b), row_weight)| *a * *b * *row_weight * col_weights[col])
                    .sum::<Fr>()
            })
            .sum()
    }

    #[test]
    fn test_hadamard_mat_reduce_and_verify() {
        let mat_a = random_matrix(3, 5);
        let mat_b = random_matrix(3, 5);
        let mut rng = test_rng();
        let point = (
            vec![Fr::rand(&mut rng), Fr::rand(&mut rng)],
            vec![Fr::rand(&mut rng), Fr::rand(&mut rng), Fr::rand(&mut rng)],
        );
        let c = hadamard_opening(&mat_a, &mat_b, &point);

        let mut prover = HadamardMat::new(c, point.clone(), (4, 8), mat_a.shape, mat_b.shape);
        prover.set_input(mat_a.clone(), mat_b.clone());
        let mut trans = Transcript::new(c);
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

        let verifier = HadamardMat::new(c, point, (4, 8), mat_a.shape, mat_b.shape);
        let mut verifier_trans = trans.clone();
        verifier_trans.reset_pointer();
        let verifier_reduction = verifier.verify_as_subprotocol(&mut verifier_trans);
        assert!(verifier_reduction.ok);
        assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());
    }
}
