//! Log-derivative lookup reduction for sparse MLE openings.
//!
//! This module intentionally stops at the protocol reduction layer. It does not
//! build proof-of-proof artifacts or synthesize constraints.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use atomic_proof::atomic_protocol::{EvalWithPointMat, EvalWithPointVec};
use atomic_proof::protocols::matip::MatIPReduction;
use atomic_proof::protocols::{LiteBullet, MatIP};
use fsproof::Transcript;
use mat::utils::matdef::DenseMatFieldCM;
use mat::utils::xi;
use rayon::prelude::*;
use std::time::Instant;

use crate::utils::matop::{
    compose_matrix_point, compose_vector_point, inverse_matrix_point, inverse_vector_point,
    log_len, padded_dim, parallel_batch_inversion, parallel_batch_inversion_columns,
    read_nonzero_challenge, read_nonzero_challenges, sample_nonzero_challenge,
    sample_nonzero_challenges, vector_mle_eval,
};

#[derive(Debug, Clone)]
pub struct LogUpProtocolInput<F: PrimeField> {
    pub target_values: DenseMatFieldCM<F>,
    pub table_values: Vec<F>,
    pub multiplicities: Vec<F>,
    pub ready: bool,
}

#[derive(Debug, Clone)]
pub struct LogUp<F: PrimeField> {
    pub protocol_input: LogUpProtocolInput<F>,
}

/// Witnesses produced by the LogUp commit phase. `target_inverse` = `P` and
/// `table_inverse` = `q`; both depend on the LogUp challenge `z`. These are the
/// `S_j` sub-blocks that must be committed before the post-commit reduction
/// challenges are sampled.
#[derive(Debug, Clone)]
pub struct LogUpWitness<F: PrimeField> {
    pub z: F,
    pub target_inverse: DenseMatFieldCM<F>,
    pub table_inverse: Vec<F>,
}

#[derive(Debug, Clone)]
pub struct LogUpReduction<F: PrimeField> {
    pub ok: bool,
    pub z: F,
    pub target_values: EvalWithPointMat<F>,
    pub target_indices: EvalWithPointMat<F>,
    pub target_inverse: EvalWithPointMat<F>,
    pub table_values: EvalWithPointVec<F>,
    pub table_multiplicities: EvalWithPointVec<F>,
    pub table_inverse: EvalWithPointVec<F>,
    pub target_inverse_witness: Option<DenseMatFieldCM<F>>,
    pub table_inverse_witness: Option<Vec<F>>,
}

impl<F: PrimeField> LogUpProtocolInput<F> {
    pub fn new() -> Self {
        Self {
            target_values: DenseMatFieldCM::new(0, 0),
            table_values: Vec::new(),
            multiplicities: Vec::new(),
            ready: false,
        }
    }

    pub fn set_input(
        &mut self,
        target_values: DenseMatFieldCM<F>,
        table_values: Vec<F>,
        multiplicities: Vec<F>,
    ) {
        if target_values.data.len() != target_values.shape.1 {
            panic!("LogUp target value matrix data does not match its shape");
        }
        if table_values.len() != multiplicities.len() {
            panic!("LogUp table value and multiplicity vectors must have the same length");
        }
        if table_values.is_empty() || !table_values.len().is_power_of_two() {
            panic!("LogUp table length must be a non-zero power of two");
        }

        self.target_values = target_values;
        self.table_values = table_values;
        self.multiplicities = multiplicities;
        self.ready = true;
    }
}

impl<F: PrimeField> LogUp<F> {
    pub fn new() -> Self {
        Self {
            protocol_input: LogUpProtocolInput::new(),
        }
    }

    pub fn set_input(
        &mut self,
        target_values: DenseMatFieldCM<F>,
        table_values: Vec<F>,
        multiplicities: Vec<F>,
    ) {
        self.protocol_input
            .set_input(target_values, table_values, multiplicities);
    }

    pub fn clear(&mut self) {
        self.protocol_input = LogUpProtocolInput::new();
    }

    pub fn take_target_values(&mut self) -> DenseMatFieldCM<F> {
        self.protocol_input.ready = false;
        std::mem::replace(
            &mut self.protocol_input.target_values,
            DenseMatFieldCM::new(0, 0),
        )
    }
}

impl<F> LogUp<F>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    /// Commit phase (prover): sample `z` and build the `P`/`q` witnesses. Pushes
    /// only the `z` challenge; no reduction challenge is drawn here, so the
    /// caller can commit `Enc(S_j)` immediately after this returns.
    pub fn commit_phase_prover(
        &self,
        target_indices: &DenseMatFieldCM<F>,
        trans: &mut Transcript<F>,
    ) -> LogUpWitness<F> {
        if !self.protocol_input.ready {
            panic!("LogUp input is not ready");
        }
        let target_values = &self.protocol_input.target_values;
        let table_values = &self.protocol_input.table_values;
        if target_values.shape != target_indices.shape {
            panic!("LogUp target value and index matrices must have the same shape");
        }
        if target_indices.data.len() != target_indices.shape.1 {
            panic!("LogUp target index matrix data does not match its shape");
        }

        let z = sample_nonzero_challenge(trans);
        let z_square = z * z;

        let mut target_inverse_data = target_values
            .data
            .par_iter()
            .zip(target_indices.data.par_iter())
            .map(|(value_col, index_col)| {
                value_col
                    .iter()
                    .zip(index_col.iter())
                    .map(|(value, index)| {
                        let denominator = F::one() - z * *value - z_square * *index;
                        if denominator.is_zero() {
                            panic!("LogUp target denominator is zero");
                        }
                        denominator
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        parallel_batch_inversion_columns(&mut target_inverse_data);
        let target_inverse = DenseMatFieldCM::from_data(target_inverse_data);

        let mut table_inverse = table_values
            .par_iter()
            .enumerate()
            .map(|(idx, value)| {
                let denominator = F::one() - z * *value - z_square * F::from(idx as u64);
                if denominator.is_zero() {
                    panic!("LogUp table denominator is zero");
                }
                denominator
            })
            .collect::<Vec<_>>();
        parallel_batch_inversion(&mut table_inverse);

        LogUpWitness {
            z,
            target_inverse,
            table_inverse,
        }
    }

    pub fn reduce_prover(
        &mut self,
        target_indices: &DenseMatFieldCM<F>,
        trans: &mut Transcript<F>,
    ) -> LogUpReduction<F> {
        let witness = self.commit_phase_prover(target_indices, trans);
        self.reduce_phase_prover(target_indices, witness, trans)
    }

    /// Reduce phase (prover): run the batched lookup-equation reduction using the
    /// `P`/`q` witnesses from [`commit_phase_prover`]. All reduction challenges
    /// are drawn here, so `Enc(S_j)` must already be committed.
    pub fn reduce_phase_prover(
        &mut self,
        target_indices: &DenseMatFieldCM<F>,
        witness: LogUpWitness<F>,
        trans: &mut Transcript<F>,
    ) -> LogUpReduction<F> {
        let total_timer = Instant::now();
        let mut step_timer = Instant::now();
        let mut timings = Vec::new();

        let LogUpWitness {
            z,
            target_inverse,
            table_inverse,
        } = witness;
        let z_square = z * z;

        let target_values = &self.protocol_input.target_values;
        let table_values = &self.protocol_input.table_values;
        let multiplicities = &self.protocol_input.multiplicities;
        record_timing(&mut timings, &mut step_timer, "input validation");

        let target_shape = (
            padded_dim(target_values.shape.0),
            padded_dim(target_values.shape.1),
        );
        record_timing(&mut timings, &mut step_timer, "target padding shape");

        let table_inverse_sum = table_inverse
            .par_iter()
            .zip(multiplicities.par_iter())
            .map(|(inverse, multiplicity)| *inverse * multiplicity)
            .sum();
        trans.push_response(table_inverse_sum);
        record_timing(
            &mut timings,
            &mut step_timer,
            "table inverse multiplicity sum",
        );

        let z_tilde = sample_nonzero_challenge(trans);
        let target_point = (
            sample_nonzero_challenges(trans, log_len(target_values.shape.0)),
            sample_nonzero_challenges(trans, log_len(target_values.shape.1)),
        );
        let table_point = sample_nonzero_challenges(trans, table_values.len().ilog2() as usize);
        record_timing(&mut timings, &mut step_timer, "sample batching points");

        let (target_row_weights, _, target_row_inverse_weights) =
            xi::xi_and_inverse_from_challenges(&target_point.0, "LogUp target challenge is zero");
        record_timing(
            &mut timings,
            &mut step_timer,
            "target row and inverse weights",
        );
        let (target_col_weights, _, target_col_inverse_weights) =
            xi::xi_and_inverse_from_challenges(&target_point.1, "LogUp target challenge is zero");
        record_timing(
            &mut timings,
            &mut step_timer,
            "target column and inverse weights",
        );
        let (target_inverse_lr, target_batched_denominator) = target_matip_input_matrices(
            &target_inverse,
            target_values,
            target_indices,
            target_shape,
            &target_row_weights,
            &target_col_weights,
            &target_row_inverse_weights,
            &target_col_inverse_weights,
            z,
            z_square,
            z_tilde,
        );
        record_timing(&mut timings, &mut step_timer, "target MatIP input matrices");
        let target_row_weight_sum = target_row_weights[..target_values.shape.0]
            .iter()
            .copied()
            .sum::<F>();
        let target_col_weight_sum = target_col_weights[..target_values.shape.1]
            .iter()
            .copied()
            .sum::<F>();
        let target_rhs =
            target_row_weight_sum * target_col_weight_sum + z_tilde * table_inverse_sum;
        record_timing(&mut timings, &mut step_timer, "target rhs");
        let mut target_product = MatIP::new(target_rhs, target_shape);
        target_product.set_input(target_inverse_lr, target_batched_denominator);
        record_timing(&mut timings, &mut step_timer, "target MatIP set_input");
        let target_product_reduction = target_product.reduce_prover(trans);
        record_timing(&mut timings, &mut step_timer, "target MatIP reduce_prover");

        let target_denominator_point = target_product_reduction.point_b.clone();
        let (target_values_eval, target_indices_eval) = matrix_pair_mle_eval_parallel(
            target_values,
            target_indices,
            &target_denominator_point.0,
            &target_denominator_point.1,
        );
        trans.push_response(target_values_eval);
        record_timing(
            &mut timings,
            &mut step_timer,
            "target values eval at denominator point",
        );
        trans.push_response(target_indices_eval);
        record_timing(
            &mut timings,
            &mut step_timer,
            "target indices eval at denominator point",
        );

        let (table_weights, table_point_inv, table_inverse_weights) =
            xi::xi_and_inverse_from_challenges(&table_point, "LogUp table challenge is zero");
        record_timing(
            &mut timings,
            &mut step_timer,
            "table weights and inverse weights",
        );
        let table_inverse_xi = table_inverse
            .par_iter()
            .zip(table_weights.par_iter())
            .map(|(inverse, weight)| *inverse * weight)
            .collect::<Vec<_>>();
        record_timing(
            &mut timings,
            &mut step_timer,
            "table weighted inverse vector",
        );
        let table_batched_denominator = table_batched_denominator_vector(
            table_values,
            multiplicities,
            &table_inverse_weights,
            z,
            z_square,
            z_tilde,
        );
        record_timing(
            &mut timings,
            &mut step_timer,
            "table batched denominator vector",
        );
        let table_weight_sum = table_weights.iter().copied().sum::<F>();
        let table_rhs = table_weight_sum + z_tilde * table_inverse_sum;
        record_timing(&mut timings, &mut step_timer, "table rhs");
        let table_product = LiteBullet::new(table_rhs, table_values.len());
        let table_product_reduction =
            table_product.reduce_prover_core(table_inverse_xi, table_batched_denominator, trans);
        record_timing(
            &mut timings,
            &mut step_timer,
            "table LiteBullet reduce_prover",
        );
        let table_inverse_eval = table_product_reduction.a.value;
        let table_inverse_weighted_point = table_product_reduction.a.point;
        let table_denominator_point = table_product_reduction.b.point;
        let table_values_eval = vector_mle_eval(table_values, &table_denominator_point);
        trans.push_response(table_values_eval);
        record_timing(
            &mut timings,
            &mut step_timer,
            "table values eval at denominator point",
        );
        let table_multiplicities_point =
            compose_vector_point(&table_point_inv, &table_denominator_point);
        record_timing(
            &mut timings,
            &mut step_timer,
            "table multiplicities composed point",
        );
        let table_multiplicities_eval =
            vector_mle_eval(multiplicities, &table_multiplicities_point);
        trans.push_response(table_multiplicities_eval);
        record_timing(&mut timings, &mut step_timer, "table multiplicities eval");

        let ok = target_product_reduction.ok && table_product_reduction.ok;

        let mut reduction = build_logup_reduction(
            ok,
            z,
            &target_product_reduction,
            table_inverse_eval,
            &table_inverse_weighted_point,
            &table_denominator_point,
            target_values_eval,
            target_indices_eval,
            table_values_eval,
            table_multiplicities_eval,
            &target_point,
            &table_point,
            &table_point_inv,
        );
        reduction.target_inverse_witness = Some(target_inverse);
        reduction.table_inverse_witness = Some(table_inverse);
        record_timing(&mut timings, &mut step_timer, "build reduction result");

        println!("LogUp prover internal timings");
        println!(
            "  target shape: {:?}, padded target shape: {:?}, table_len={}",
            target_values.shape,
            target_shape,
            table_values.len()
        );
        for (label, seconds) in timings {
            println!("  {label}: {seconds:.6} s");
        }
        println!(
            "  total inside reduce_prover: {:.6} s",
            total_timer.elapsed().as_secs_f64()
        );

        reduction
    }

    /// Commit phase (verifier): read the `z` challenge.
    pub fn commit_phase_verify(trans: &mut Transcript<F>) -> F {
        read_nonzero_challenge(trans, "LogUp challenge is zero")
    }

    pub fn verify_as_subprotocol(
        &mut self,
        target_shape: (usize, usize),
        table_len: usize,
        trans: &mut Transcript<F>,
    ) -> LogUpReduction<F> {
        let z = Self::commit_phase_verify(trans);
        self.reduce_phase_verify(target_shape, table_len, z, trans)
    }

    /// Reduce phase (verifier): replay the batched lookup-equation reduction
    /// given the `z` from [`commit_phase_verify`].
    pub fn reduce_phase_verify(
        &mut self,
        target_shape: (usize, usize),
        table_len: usize,
        z: F,
        trans: &mut Transcript<F>,
    ) -> LogUpReduction<F> {
        if target_shape.0 == 0 || target_shape.1 == 0 {
            panic!("LogUp target shape must be non-empty");
        }
        if table_len == 0 || !table_len.is_power_of_two() {
            panic!("LogUp table length must be a non-zero power of two");
        }

        let z_square = z * z;

        let table_inverse_sum = trans.get_at_position(trans.pointer);
        trans.pointer += 1;

        let z_tilde = read_nonzero_challenge(trans, "LogUp challenge is zero");
        let target_point = (
            read_nonzero_challenges(trans, log_len(target_shape.0), "LogUp challenge is zero"),
            read_nonzero_challenges(trans, log_len(target_shape.1), "LogUp challenge is zero"),
        );
        let table_point =
            read_nonzero_challenges(trans, table_len.ilog2() as usize, "LogUp challenge is zero");

        let padded_target_shape = (padded_dim(target_shape.0), padded_dim(target_shape.1));
        let target_point_inv =
            inverse_matrix_point(&target_point, "LogUp target challenge is zero");
        let target_row_weight_sum = xi_prefix_sum_from_challenges(&target_point.0, target_shape.0);
        let target_col_weight_sum = xi_prefix_sum_from_challenges(&target_point.1, target_shape.1);
        let target_rhs =
            target_row_weight_sum * target_col_weight_sum + z_tilde * table_inverse_sum;

        let mut target_product = MatIP::new(target_rhs, padded_target_shape);
        let target_product_reduction = target_product.verify_as_subprotocol(trans);
        let target_values_eval = trans.get_at_position(trans.pointer);
        trans.pointer += 1;
        let target_indices_eval = trans.get_at_position(trans.pointer);
        trans.pointer += 1;
        let target_denominator_point = target_product_reduction.point_b.clone();
        let inverse_target_weight_eval =
            xi::xi_ip_from_challenges(&target_point_inv.0, &target_denominator_point.0)
                * xi::xi_ip_from_challenges(&target_point_inv.1, &target_denominator_point.1);
        let target_denominator_one_eval = xi::xi_sum_from_challenges(&target_denominator_point.0)
            * xi::xi_sum_from_challenges(&target_denominator_point.1);
        let target_denominator_eval =
            target_denominator_one_eval - z * target_values_eval - z_square * target_indices_eval
                + z_tilde * inverse_target_weight_eval;
        let mut ok = target_product_reduction.ok
            && target_product_reduction.hat_b == target_denominator_eval;

        let table_point_inv = inverse_vector_point(&table_point, "LogUp table challenge is zero");
        let table_rhs = xi::xi_sum_from_challenges(&table_point) + z_tilde * table_inverse_sum;
        let table_product = LiteBullet::new(table_rhs, table_len);
        let table_product_reduction = table_product.verify_as_subprotocol_core(trans);
        let table_product_ok = table_product_reduction.ok;
        let table_inverse_eval = table_product_reduction.a.value;
        let table_inverse_weighted_point = table_product_reduction.a.point;
        let table_denominator_hat = table_product_reduction.b.value;
        let table_denominator_point = table_product_reduction.b.point;
        let table_values_eval = trans.get_at_position(trans.pointer);
        trans.pointer += 1;
        let table_multiplicities_eval = trans.get_at_position(trans.pointer);
        trans.pointer += 1;
        let table_denominator_one_eval = xi::xi_sum_from_challenges(&table_denominator_point);
        let table_index_eval = table_denominator_point
            .iter()
            .enumerate()
            .map(|(idx, challenge)| {
                let mut remaining_point = table_denominator_point[..idx].to_vec();
                remaining_point.extend_from_slice(&table_denominator_point[idx + 1..]);
                F::from(1u64 << (table_denominator_point.len() - idx - 1))
                    * *challenge
                    * xi::xi_sum_from_challenges(&remaining_point)
            })
            .sum::<F>();
        let table_denominator_eval =
            table_denominator_one_eval - z * table_values_eval - z_square * table_index_eval
                + z_tilde * table_multiplicities_eval;
        ok &= table_product_ok && table_denominator_hat == table_denominator_eval;

        build_logup_reduction(
            ok,
            z,
            &target_product_reduction,
            table_inverse_eval,
            &table_inverse_weighted_point,
            &table_denominator_point,
            target_values_eval,
            target_indices_eval,
            table_values_eval,
            table_multiplicities_eval,
            &target_point,
            &table_point,
            &table_point_inv,
        )
    }
}

fn build_logup_reduction<F>(
    ok: bool,
    z: F,
    target_product: &MatIPReduction<F>,
    table_inverse_eval: F,
    table_inverse_weighted_point: &[F],
    table_denominator_point: &[F],
    target_values_eval: F,
    target_indices_eval: F,
    table_values_eval: F,
    table_multiplicities_eval: F,
    target_point: &(Vec<F>, Vec<F>),
    table_point: &[F],
    table_point_inv: &[F],
) -> LogUpReduction<F>
where
    F: PrimeField,
{
    let target_denominator_point = target_product.point_b.clone();
    let target_inverse_point = compose_matrix_point(target_point, &target_product.point_a);
    let table_inverse_point = compose_vector_point(table_point, table_inverse_weighted_point);
    let table_multiplicities_point = compose_vector_point(table_point_inv, table_denominator_point);

    let target_values = EvalWithPointMat {
        value: target_values_eval,
        point: target_denominator_point.clone(),
    };
    let target_indices = EvalWithPointMat {
        value: target_indices_eval,
        point: target_denominator_point,
    };
    let target_inverse = EvalWithPointMat {
        value: target_product.hat_a,
        point: target_inverse_point,
    };
    let table_inverse = EvalWithPointVec {
        value: table_inverse_eval,
        point: table_inverse_point,
    };
    let table_values = EvalWithPointVec {
        value: table_values_eval,
        point: table_denominator_point.to_vec(),
    };
    let table_multiplicities = EvalWithPointVec {
        value: table_multiplicities_eval,
        point: table_multiplicities_point,
    };

    LogUpReduction {
        ok,
        z,
        target_values,
        target_indices,
        target_inverse,
        table_values,
        table_multiplicities,
        table_inverse,
        target_inverse_witness: None,
        table_inverse_witness: None,
    }
}

fn record_timing(
    timings: &mut Vec<(&'static str, f64)>,
    step_timer: &mut Instant,
    label: &'static str,
) {
    timings.push((label, step_timer.elapsed().as_secs_f64()));
    *step_timer = Instant::now();
}

fn matrix_pair_mle_eval_parallel<F>(
    left: &DenseMatFieldCM<F>,
    right: &DenseMatFieldCM<F>,
    row_point: &Vec<F>,
    col_point: &Vec<F>,
) -> (F, F)
where
    F: PrimeField + Send + Sync,
{
    if left.shape != right.shape {
        panic!("LogUp paired MLE inputs must have the same shape");
    }
    if left.shape.0 > (1usize << row_point.len()) {
        panic!("The length of the row challenge is not enough");
    }
    if left.shape.1 > (1usize << col_point.len()) {
        panic!("The length of the column challenge is not enough");
    }

    let row_weights = xi::xi_from_challenges(row_point);
    let col_weights = xi::xi_from_challenges(col_point);
    left.data
        .par_iter()
        .zip(right.data.par_iter())
        .enumerate()
        .map(|(col, (left_col, right_col))| {
            let mut left_eval = F::zero();
            let mut right_eval = F::zero();
            for row in 0..left_col.len() {
                let weight = row_weights[row];
                left_eval += left_col[row] * weight;
                right_eval += right_col[row] * weight;
            }
            let col_weight = col_weights[col];
            (left_eval * col_weight, right_eval * col_weight)
        })
        .reduce(
            || (F::zero(), F::zero()),
            |acc, item| (acc.0 + item.0, acc.1 + item.1),
        )
}

fn target_matip_input_matrices<F: PrimeField + Send + Sync>(
    inverse: &DenseMatFieldCM<F>,
    values: &DenseMatFieldCM<F>,
    indices: &DenseMatFieldCM<F>,
    padded_shape: (usize, usize),
    row_weights: &[F],
    col_weights: &[F],
    row_inverse_weights: &[F],
    col_inverse_weights: &[F],
    z: F,
    z_square: F,
    z_tilde: F,
) -> (DenseMatFieldCM<F>, DenseMatFieldCM<F>) {
    if values.shape != indices.shape || inverse.shape != values.shape {
        panic!("LogUp denominator inputs must have the same shape");
    }
    if padded_shape.0 < values.shape.0 || padded_shape.1 < values.shape.1 {
        panic!("LogUp padded shape is smaller than the source matrix");
    }
    if padded_shape.0 > row_weights.len()
        || padded_shape.1 > col_weights.len()
        || padded_shape.0 > row_inverse_weights.len()
        || padded_shape.1 > col_inverse_weights.len()
    {
        panic!("LogUp inverse weight vector is shorter than the matrix shape");
    }

    let paired = (0..padded_shape.1)
        .into_par_iter()
        .map(|col| {
            let col_weight = col_weights[col];
            let col_inverse_weight = col_inverse_weights[col];
            let mut inverse_col = Vec::with_capacity(padded_shape.0);
            let mut denominator_col = Vec::with_capacity(padded_shape.0);

            if col < values.shape.1 {
                for row in 0..values.shape.0 {
                    inverse_col.push(inverse.data[col][row] * row_weights[row] * col_weight);
                    denominator_col.push(
                        F::one() - z * values.data[col][row] - z_square * indices.data[col][row]
                            + z_tilde * row_inverse_weights[row] * col_inverse_weight,
                    );
                }
            }

            inverse_col.resize(padded_shape.0, F::zero());
            for row in denominator_col.len()..padded_shape.0 {
                denominator_col
                    .push(F::one() + z_tilde * row_inverse_weights[row] * col_inverse_weight);
            }
            (inverse_col, denominator_col)
        })
        .collect::<Vec<_>>();

    let (inverse_data, denominator_data): (Vec<_>, Vec<_>) = paired.into_iter().unzip();
    (
        DenseMatFieldCM::from_data(inverse_data),
        DenseMatFieldCM::from_data(denominator_data),
    )
}

fn table_batched_denominator_vector<F: PrimeField + Send + Sync>(
    values: &[F],
    multiplicities: &[F],
    inverse_weights: &[F],
    z: F,
    z_square: F,
    z_tilde: F,
) -> Vec<F> {
    if values.len() != multiplicities.len() || values.len() != inverse_weights.len() {
        panic!("LogUp table batched denominator length mismatch");
    }

    values
        .par_iter()
        .zip(multiplicities.par_iter())
        .zip(inverse_weights.par_iter())
        .enumerate()
        .map(|(idx, ((value, multiplicity), inverse_weight))| {
            F::one() - z * *value - z_square * F::from(idx as u64)
                + z_tilde * *multiplicity * *inverse_weight
        })
        .collect()
}

fn xi_prefix_sum_from_challenges<F: PrimeField>(point: &[F], len: usize) -> F {
    if len == 0 {
        return F::zero();
    }

    let full_len = 1usize << point.len();
    if len > full_len {
        panic!("LogUp xi prefix length exceeds the tensor length");
    }

    let mut result = F::zero();
    let mut scale = F::one();
    let mut remaining = len;

    for idx in 0..point.len() {
        let remaining_vars = point.len() - idx;
        let current_full_len = 1usize << remaining_vars;
        if remaining == current_full_len {
            return result + scale * xi::xi_sum_from_challenges(&point[idx..]);
        }

        let half_len = 1usize << (remaining_vars - 1);
        if remaining <= half_len {
            continue;
        }

        result += scale * xi::xi_sum_from_challenges(&point[idx + 1..]);
        scale *= point[idx];
        remaining -= half_len;
    }

    result + scale
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::matop::{
        pad_matrix, tensor_weighted_matrix_mle_eval, tensor_weighted_vector_mle_eval,
    };
    use ark_bls12_381::Fr;
    use ark_ff::Field;

    fn fr(value: u64) -> Fr {
        Fr::from(value)
    }

    #[test]
    fn test_tensor_weighted_vector_eval_uses_composed_point() {
        let values = vec![fr(2), fr(3), fr(5), fr(7), fr(11), fr(13), fr(17), fr(19)];
        let tensor_point = vec![fr(23), fr(29), fr(31)];
        let eval_point = vec![fr(37), fr(41), fr(43)];
        let tensor_weights = xi::xi_from_challenges(&tensor_point);
        let weighted_values = values
            .iter()
            .zip(tensor_weights.iter())
            .map(|(value, weight)| *value * weight)
            .collect::<Vec<_>>();

        assert_eq!(
            tensor_weighted_vector_mle_eval(&values, &tensor_point, &eval_point),
            vector_mle_eval(&weighted_values, &eval_point)
        );
    }

    #[test]
    fn test_tensor_weighted_matrix_eval_uses_composed_point() {
        let matrix = DenseMatFieldCM::from_data(vec![
            vec![fr(2), fr(3), fr(5)],
            vec![fr(7), fr(11), fr(13)],
            vec![fr(17), fr(19), fr(23)],
            vec![fr(29), fr(31), fr(37)],
        ]);
        let tensor_point = (vec![fr(41), fr(43)], vec![fr(47), fr(53)]);
        let eval_point = (vec![fr(59), fr(61)], vec![fr(67), fr(71)]);
        let row_weights = xi::xi_from_challenges(&tensor_point.0);
        let col_weights = xi::xi_from_challenges(&tensor_point.1);
        let weighted_matrix = DenseMatFieldCM::from_data(
            matrix
                .data
                .iter()
                .enumerate()
                .map(|(col, values)| {
                    values
                        .iter()
                        .enumerate()
                        .map(|(row, value)| *value * row_weights[row] * col_weights[col])
                        .collect()
                })
                .collect(),
        );

        assert_eq!(
            tensor_weighted_matrix_mle_eval(&matrix, &tensor_point, &eval_point),
            weighted_matrix.proj_lr_challenges(&eval_point.0, &eval_point.1)
        );
    }

    #[test]
    fn test_logup_reduction_on_valid_lookup() {
        let table_values = vec![
            fr(101),
            fr(103),
            fr(107),
            fr(109),
            fr(113),
            fr(127),
            fr(131),
            fr(137),
        ];
        let target_indices_usize = vec![vec![0, 3, 5], vec![2, 7, 1], vec![4, 0, 6], vec![3, 5, 2]];
        let target_values = target_values_from_table(&table_values, &target_indices_usize);
        let target_indices = indices_to_field_matrix(&target_indices_usize);
        let multiplicities = multiplicities_from_indices(table_values.len(), &target_indices_usize);

        let mut protocol = LogUp::new();
        protocol.set_input(
            target_values.clone(),
            table_values.clone(),
            multiplicities.clone(),
        );

        let mut trans = Transcript::new(fr(9));
        assert!(protocol.reduce_prover(&target_indices, &mut trans).ok);

        let mut verifier = LogUp::new();
        let mut verifier_trans = trans.clone();
        verifier_trans.reset_pointer();
        let reduction = verifier.verify_as_subprotocol(
            target_values.shape,
            table_values.len(),
            &mut verifier_trans,
        );
        assert!(reduction.ok);
        assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());

        let padded_target_shape = (
            padded_dim(target_values.shape.0),
            padded_dim(target_values.shape.1),
        );
        let padded_target_values = pad_matrix(target_values.clone(), padded_target_shape);
        let padded_target_indices = pad_matrix(target_indices.clone(), padded_target_shape);
        assert_eq!(
            reduction.target_values.value,
            padded_target_values.proj_lr_challenges(
                &reduction.target_values.point.0,
                &reduction.target_values.point.1,
            )
        );
        assert_eq!(
            reduction.table_values.value,
            vector_mle_eval(&table_values, &reduction.table_values.point)
        );

        let mut challenge_trans = trans.clone();
        challenge_trans.reset_pointer();
        let z = read_nonzero_challenge(&mut challenge_trans, "LogUp challenge is zero");
        let z_square = z * z;
        let target_inverse = DenseMatFieldCM::from_data(
            target_values
                .data
                .iter()
                .zip(target_indices.data.iter())
                .map(|(value_col, index_col)| {
                    value_col
                        .iter()
                        .zip(index_col.iter())
                        .map(|(value, index)| {
                            (fr(1) - z * *value - z_square * *index).inverse().unwrap()
                        })
                        .collect()
                })
                .collect(),
        );
        let padded_target_inverse = pad_matrix(target_inverse, padded_target_shape);
        let table_inverse = table_values
            .iter()
            .enumerate()
            .map(|(idx, value)| {
                (fr(1) - z * *value - z_square * Fr::from(idx as u64))
                    .inverse()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let target_inverse_eval = padded_target_inverse.proj_lr_challenges(
            &reduction.target_inverse.point.0,
            &reduction.target_inverse.point.1,
        );
        let table_inverse_eval = vector_mle_eval(&table_inverse, &reduction.table_inverse.point);
        let target_indices_eval = padded_target_indices.proj_lr_challenges(
            &reduction.target_indices.point.0,
            &reduction.target_indices.point.1,
        );
        let multiplicities_eval =
            vector_mle_eval(&multiplicities, &reduction.table_multiplicities.point);

        assert_eq!(reduction.target_inverse.value, target_inverse_eval);
        assert_eq!(reduction.table_inverse.value, table_inverse_eval);
        assert_eq!(reduction.target_indices.value, target_indices_eval);
        assert_eq!(reduction.table_multiplicities.value, multiplicities_eval);
    }

    fn target_values_from_table(
        table_values: &[Fr],
        target_indices_usize: &[Vec<usize>],
    ) -> DenseMatFieldCM<Fr> {
        DenseMatFieldCM::from_data(
            target_indices_usize
                .iter()
                .map(|col| col.iter().map(|idx| table_values[*idx]).collect())
                .collect(),
        )
    }

    fn indices_to_field_matrix(target_indices_usize: &[Vec<usize>]) -> DenseMatFieldCM<Fr> {
        DenseMatFieldCM::from_data(
            target_indices_usize
                .iter()
                .map(|col| col.iter().map(|idx| fr(*idx as u64)).collect())
                .collect(),
        )
    }

    fn multiplicities_from_indices(
        table_len: usize,
        target_indices_usize: &[Vec<usize>],
    ) -> Vec<Fr> {
        let mut multiplicities = vec![fr(0); table_len];
        for col in target_indices_usize {
            for idx in col {
                multiplicities[*idx] += fr(1);
            }
        }
        multiplicities
    }
}
