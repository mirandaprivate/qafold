//! Logarithmic-verifier reductions for foldable Circle-RS generator claims.
//!
//! The paper states the reduction for a scalar Vandermonde code. The
//! implementation packs two base-field coefficient vectors into one
//! quadratic-extension polynomial and stores the real and imaginary
//! evaluations as two base-field columns. This module applies the same
//! product-tree argument to that two-column representation. MLE claims on
//! public power vectors are evaluated directly from the geometric domain.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::{PrimeField, UniformRand};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use atomic_proof::{EvalClaim, HadamardMat, MultiEval};
use fsproof::helper_trans::Transcript;
use mat::{utils::matdef::DenseMatFieldCM, xi};
use poly_commit::{
    linear_codes::{circle_root_of_unity, CirclePoint},
    Error,
};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::recursive::{read_response, GeneratorMatrixClaim};

#[derive(Clone)]
struct ComplexMatrix<F: PrimeField> {
    real: Vec<F>,
    imaginary: Vec<F>,
}

impl<F: PrimeField> ComplexMatrix<F> {
    fn rows(&self) -> usize {
        self.real.len()
    }

    fn as_columns(&self) -> [&[F]; 2] {
        [&self.real, &self.imaginary]
    }

    fn as_dense(&self) -> DenseMatFieldCM<F> {
        DenseMatFieldCM::from_data(vec![self.real.clone(), self.imaginary.clone()])
    }

    fn one(rows: usize) -> Self {
        Self {
            real: vec![F::one(); rows],
            imaginary: vec![F::zero(); rows],
        }
    }

    fn multiply(&self, other: &Self) -> Self
    where
        F: Send + Sync,
    {
        debug_assert_eq!(self.rows(), other.rows());
        #[cfg(feature = "parallel")]
        let entries = self
            .real
            .par_iter()
            .zip(self.imaginary.par_iter())
            .zip(other.real.par_iter().zip(other.imaginary.par_iter()))
            .map(
                |((left_real, left_imaginary), (right_real, right_imaginary))| {
                    (
                        *left_real * *right_real - *left_imaginary * *right_imaginary,
                        *left_real * *right_imaginary + *left_imaginary * *right_real,
                    )
                },
            )
            .collect::<Vec<_>>();
        #[cfg(not(feature = "parallel"))]
        let entries = self
            .real
            .iter()
            .zip(self.imaginary.iter())
            .zip(other.real.iter().zip(other.imaginary.iter()))
            .map(
                |((left_real, left_imaginary), (right_real, right_imaginary))| {
                    (
                        *left_real * *right_real - *left_imaginary * *right_imaginary,
                        *left_real * *right_imaginary + *left_imaginary * *right_real,
                    )
                },
            )
            .collect::<Vec<_>>();
        let (real, imaginary) = entries.into_iter().unzip();
        Self { real, imaginary }
    }

    fn direct_products(&self, other: &Self) -> Self
    where
        F: Send + Sync,
    {
        debug_assert_eq!(self.rows(), other.rows());
        #[cfg(feature = "parallel")]
        let (real, imaginary) = rayon::join(
            || {
                self.real
                    .par_iter()
                    .zip(other.real.par_iter())
                    .map(|(left, right)| *left * *right)
                    .collect()
            },
            || {
                self.imaginary
                    .par_iter()
                    .zip(other.imaginary.par_iter())
                    .map(|(left, right)| *left * *right)
                    .collect()
            },
        );
        #[cfg(not(feature = "parallel"))]
        let real = self
            .real
            .iter()
            .zip(other.real.iter())
            .map(|(left, right)| *left * *right)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let imaginary = self
            .imaginary
            .iter()
            .zip(other.imaginary.iter())
            .map(|(left, right)| *left * *right)
            .collect();
        Self { real, imaginary }
    }

    fn cross_products(&self, other: &Self) -> Self
    where
        F: Send + Sync,
    {
        debug_assert_eq!(self.rows(), other.rows());
        #[cfg(feature = "parallel")]
        let (real, imaginary) = rayon::join(
            || {
                self.real
                    .par_iter()
                    .zip(other.imaginary.par_iter())
                    .map(|(left, right)| *left * *right)
                    .collect()
            },
            || {
                self.imaginary
                    .par_iter()
                    .zip(other.real.par_iter())
                    .map(|(left, right)| *left * *right)
                    .collect()
            },
        );
        #[cfg(not(feature = "parallel"))]
        let real = self
            .real
            .iter()
            .zip(other.imaginary.iter())
            .map(|(left, right)| *left * *right)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let imaginary = self
            .imaginary
            .iter()
            .zip(other.real.iter())
            .map(|(left, right)| *left * *right)
            .collect();
        Self { real, imaginary }
    }
}

#[derive(Copy, Clone)]
struct Factor<F: PrimeField> {
    coefficient: F,
    log_exponent: usize,
}

/// Proves one MLE claim on the rate-1/2 foldable Circle-RS generator matrix.
pub(crate) fn prove_generator_claim<F>(
    claim: &GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<(), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    validate_claim_shape(claim)?;
    if claim.point.1.is_empty() {
        return verify_repetition_claim(claim);
    }

    let message_log = claim.point.1.len();
    let rows = 1usize
        .checked_shl(message_log as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    let coefficient_split = claim.point.1[0];
    let output_split = claim.point.0[0];
    let root_claim = EvalClaim {
        value: claim.value,
        row_point: claim.point.0[1..].to_vec(),
        col_weight: vec![
            F::one() + output_split * coefficient_split,
            output_split - coefficient_split,
        ],
    };

    let factors = claim.point.1[1..]
        .iter()
        .copied()
        .enumerate()
        .map(|(index, coefficient)| Factor {
            coefficient,
            log_exponent: message_log - 2 - index,
        })
        .collect::<Vec<_>>();
    if factors.is_empty() {
        return verify_constant_complex_claim(&root_claim);
    }

    let root = circle_root_of_unity::<F>(message_log)?;
    let mut power_claims = Vec::with_capacity(factors.len());
    prove_factor_product_tree(
        rows,
        root,
        &factors,
        vec![root_claim],
        transcript,
        &mut power_claims,
    )?;
    verify_public_power_claims(rows, root, power_claims)
}

/// Verifies one MLE reduction on the foldable Circle-RS generator matrix.
pub(crate) fn verify_generator_claim<F>(
    claim: &GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<bool, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    validate_claim_shape(claim)?;
    if claim.point.1.is_empty() {
        return Ok(verify_repetition_claim(claim).is_ok());
    }

    let message_log = claim.point.1.len();
    let rows = 1usize
        .checked_shl(message_log as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    let coefficient_split = claim.point.1[0];
    let output_split = claim.point.0[0];
    let root_claim = EvalClaim {
        value: claim.value,
        row_point: claim.point.0[1..].to_vec(),
        col_weight: vec![
            F::one() + output_split * coefficient_split,
            output_split - coefficient_split,
        ],
    };
    let factors = claim.point.1[1..]
        .iter()
        .copied()
        .enumerate()
        .map(|(index, coefficient)| Factor {
            coefficient,
            log_exponent: message_log - 2 - index,
        })
        .collect::<Vec<_>>();
    if factors.is_empty() {
        return Ok(verify_constant_complex_claim(&root_claim).is_ok());
    }

    let root = circle_root_of_unity::<F>(message_log)?;
    let mut power_claims = Vec::with_capacity(factors.len());
    if !verify_factor_product_tree(
        rows,
        &factors,
        vec![root_claim],
        transcript,
        &mut power_claims,
    )? {
        return Ok(false);
    }
    Ok(verify_public_power_claims(rows, root, power_claims).is_ok())
}

fn prove_factor_product_tree<F>(
    rows: usize,
    root: CirclePoint<F>,
    factors: &[Factor<F>],
    claims: Vec<EvalClaim<F>>,
    transcript: &mut Transcript<F>,
    power_claims: &mut Vec<(usize, EvalClaim<F>)>,
) -> Result<(), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    if factors.len() == 1 {
        for claim in claims {
            if let Some(power_claim) = factor_claim_to_power_claim(&claim, factors[0].coefficient)?
            {
                power_claims.push((factors[0].log_exponent, power_claim));
            }
        }
        return Ok(());
    }

    let middle = factors.len() / 2;
    let left = factor_product_matrix(rows, root, &factors[..middle]);
    let right = factor_product_matrix(rows, root, &factors[middle..]);
    let claim = if claims.len() == 1 {
        claims.into_iter().next().ok_or(Error::InvalidCommitment)?
    } else {
        let product = left.multiply(&right);
        batch_claims_prover(&product, claims, transcript)?
    };
    let (left_claims, right_claims) = prove_complex_product(&claim, &left, &right, transcript)?;
    drop(left);
    drop(right);

    prove_factor_product_tree(
        rows,
        root,
        &factors[..middle],
        left_claims,
        transcript,
        power_claims,
    )?;
    prove_factor_product_tree(
        rows,
        root,
        &factors[middle..],
        right_claims,
        transcript,
        power_claims,
    )
}

fn verify_factor_product_tree<F>(
    rows: usize,
    factors: &[Factor<F>],
    claims: Vec<EvalClaim<F>>,
    transcript: &mut Transcript<F>,
    power_claims: &mut Vec<(usize, EvalClaim<F>)>,
) -> Result<bool, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    if factors.len() == 1 {
        for claim in claims {
            let power_claim = match factor_claim_to_power_claim(&claim, factors[0].coefficient) {
                Ok(claim) => claim,
                Err(_) => return Ok(false),
            };
            if let Some(power_claim) = power_claim {
                power_claims.push((factors[0].log_exponent, power_claim));
            }
        }
        return Ok(true);
    }

    let claim = if claims.len() == 1 {
        claims.into_iter().next().ok_or(Error::InvalidCommitment)?
    } else {
        batch_claims_verifier(rows, claims, transcript)?
    };
    let (ok, left_claims, right_claims) = verify_complex_product(rows, &claim, transcript)?;
    if !ok {
        return Ok(false);
    }
    let middle = factors.len() / 2;
    Ok(verify_factor_product_tree(
        rows,
        &factors[..middle],
        left_claims,
        transcript,
        power_claims,
    )? && verify_factor_product_tree(
        rows,
        &factors[middle..],
        right_claims,
        transcript,
        power_claims,
    )?)
}

fn verify_public_power_claims<F>(
    rows: usize,
    root: CirclePoint<F>,
    power_claims: Vec<(usize, EvalClaim<F>)>,
) -> Result<(), Error>
where
    F: PrimeField,
{
    for (log_exponent, claim) in power_claims {
        verify_public_power_claim(rows, root, log_exponent, &claim)?;
    }
    Ok(())
}

fn prove_complex_product<F>(
    claim: &EvalClaim<F>,
    left: &ComplexMatrix<F>,
    right: &ComplexMatrix<F>,
    transcript: &mut Transcript<F>,
) -> Result<(Vec<EvalClaim<F>>, Vec<EvalClaim<F>>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    validate_complex_claim(claim, left.rows())?;
    if left.rows() != right.rows() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let direct = left.direct_products(right);
    let cross = left.cross_products(right);
    let direct_claim = EvalClaim {
        value: evaluate_claim(
            &direct,
            &claim.row_point,
            &[claim.col_weight[0], -claim.col_weight[0]],
        )?,
        row_point: claim.row_point.clone(),
        col_weight: vec![claim.col_weight[0], -claim.col_weight[0]],
    };
    let cross_claim = EvalClaim {
        value: evaluate_claim(
            &cross,
            &claim.row_point,
            &[claim.col_weight[1], claim.col_weight[1]],
        )?,
        row_point: claim.row_point.clone(),
        col_weight: vec![claim.col_weight[1], claim.col_weight[1]],
    };
    transcript.push_response(direct_claim.value);
    transcript.push_response(cross_claim.value);
    if direct_claim.value + cross_claim.value != claim.value {
        return Err(Error::InvalidCommitment);
    }

    let mut left_claims = Vec::with_capacity(2);
    let mut right_claims = Vec::with_capacity(2);
    if !claim.col_weight[0].is_zero() {
        let normalized = normalize_claim_prover(&direct, direct_claim, transcript)?;
        let reduction = prove_hadamard(&normalized, left, right, transcript)?;
        left_claims.push(matrix_claim_to_eval_claim(reduction.a)?);
        right_claims.push(matrix_claim_to_eval_claim(reduction.b)?);
    } else if !direct_claim.value.is_zero() {
        return Err(Error::InvalidCommitment);
    }
    if !claim.col_weight[1].is_zero() {
        let normalized = normalize_claim_prover(&cross, cross_claim, transcript)?;
        let swapped_right = ComplexMatrix {
            real: right.imaginary.clone(),
            imaginary: right.real.clone(),
        };
        let reduction = prove_hadamard(&normalized, left, &swapped_right, transcript)?;
        left_claims.push(matrix_claim_to_eval_claim(reduction.a)?);
        right_claims.push(swapped_matrix_claim_to_eval_claim(reduction.b)?);
    } else if !cross_claim.value.is_zero() {
        return Err(Error::InvalidCommitment);
    }
    Ok((left_claims, right_claims))
}

fn verify_complex_product<F>(
    rows: usize,
    claim: &EvalClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<(bool, Vec<EvalClaim<F>>, Vec<EvalClaim<F>>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    validate_complex_claim(claim, rows)?;
    let direct_value = read_response(transcript)?;
    let cross_value = read_response(transcript)?;
    if direct_value + cross_value != claim.value {
        return Ok((false, Vec::new(), Vec::new()));
    }
    let direct_claim = EvalClaim {
        value: direct_value,
        row_point: claim.row_point.clone(),
        col_weight: vec![claim.col_weight[0], -claim.col_weight[0]],
    };
    let cross_claim = EvalClaim {
        value: cross_value,
        row_point: claim.row_point.clone(),
        col_weight: vec![claim.col_weight[1], claim.col_weight[1]],
    };

    let mut left_claims = Vec::with_capacity(2);
    let mut right_claims = Vec::with_capacity(2);
    if !claim.col_weight[0].is_zero() {
        let normalized = normalize_claim_verifier(rows, direct_claim, transcript)?;
        let reduction = verify_hadamard(rows, &normalized, transcript)?;
        if !reduction.ok {
            return Ok((false, Vec::new(), Vec::new()));
        }
        left_claims.push(matrix_claim_to_eval_claim(reduction.a)?);
        right_claims.push(matrix_claim_to_eval_claim(reduction.b)?);
    } else if !direct_value.is_zero() {
        return Ok((false, Vec::new(), Vec::new()));
    }
    if !claim.col_weight[1].is_zero() {
        let normalized = normalize_claim_verifier(rows, cross_claim, transcript)?;
        let reduction = verify_hadamard(rows, &normalized, transcript)?;
        if !reduction.ok {
            return Ok((false, Vec::new(), Vec::new()));
        }
        left_claims.push(matrix_claim_to_eval_claim(reduction.a)?);
        right_claims.push(swapped_matrix_claim_to_eval_claim(reduction.b)?);
    } else if !cross_value.is_zero() {
        return Ok((false, Vec::new(), Vec::new()));
    }
    Ok((true, left_claims, right_claims))
}

fn prove_hadamard<F>(
    claim: &EvalClaim<F>,
    left: &ComplexMatrix<F>,
    right: &ComplexMatrix<F>,
    transcript: &mut Transcript<F>,
) -> Result<atomic_proof::atomic_protocol::BinaryMatReduction<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    let column_point = tensor_column_point(claim)?;
    let shape = (left.rows(), 2);
    let protocol = HadamardMat::new(
        claim.value,
        (claim.row_point.clone(), column_point),
        shape,
        shape,
        shape,
    );
    let left_dense = left.as_dense();
    let right_dense = right.as_dense();
    let reduction = protocol.reduce_prover_with_refs(&left_dense, &right_dense, transcript);
    if !reduction.ok {
        return Err(Error::InvalidCommitment);
    }
    Ok(reduction)
}

fn verify_hadamard<F>(
    rows: usize,
    claim: &EvalClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<atomic_proof::atomic_protocol::BinaryMatReduction<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    let column_point = tensor_column_point(claim)?;
    let shape = (rows, 2);
    Ok(HadamardMat::new(
        claim.value,
        (claim.row_point.clone(), column_point),
        shape,
        shape,
        shape,
    )
    .verify_as_subprotocol(transcript))
}

fn normalize_claim_prover<F>(
    matrix: &ComplexMatrix<F>,
    claim: EvalClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<EvalClaim<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    let log_rows = matrix.rows().ilog2() as usize;
    let protocol = MultiEval::new(vec![claim], log_rows, 1);
    let columns = matrix.as_columns();
    let reduction = protocol.reduce_prover_with_borrowed_columns(&columns, transcript);
    if !reduction.ok || reduction.reduced.point.len() != log_rows + 1 {
        return Err(Error::InvalidCommitment);
    }
    Ok(reduced_claim_to_eval_claim(reduction.reduced, log_rows)?)
}

fn normalize_claim_verifier<F>(
    rows: usize,
    claim: EvalClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<EvalClaim<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    let log_rows = rows.ilog2() as usize;
    let reduction = MultiEval::new(vec![claim], log_rows, 1).verify_as_subprotocol(transcript);
    if !reduction.ok || reduction.reduced.point.len() != log_rows + 1 {
        return Err(Error::InvalidCommitment);
    }
    reduced_claim_to_eval_claim(reduction.reduced, log_rows)
}

fn batch_claims_prover<F>(
    matrix: &ComplexMatrix<F>,
    claims: Vec<EvalClaim<F>>,
    transcript: &mut Transcript<F>,
) -> Result<EvalClaim<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    if claims.is_empty() {
        return Err(Error::InvalidCommitment);
    }
    if claims.len() == 1 {
        return claims.into_iter().next().ok_or(Error::InvalidCommitment);
    }
    let log_rows = matrix.rows().ilog2() as usize;
    let protocol = MultiEval::new(claims, log_rows, 1);
    let columns = matrix.as_columns();
    let reduction = protocol.reduce_prover_with_borrowed_columns(&columns, transcript);
    if !reduction.ok || reduction.reduced.point.len() != log_rows + 1 {
        return Err(Error::InvalidCommitment);
    }
    reduced_claim_to_eval_claim(reduction.reduced, log_rows)
}

fn batch_claims_verifier<F>(
    rows: usize,
    claims: Vec<EvalClaim<F>>,
    transcript: &mut Transcript<F>,
) -> Result<EvalClaim<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    if claims.is_empty() {
        return Err(Error::InvalidCommitment);
    }
    if claims.len() == 1 {
        return claims.into_iter().next().ok_or(Error::InvalidCommitment);
    }
    let log_rows = rows.ilog2() as usize;
    let reduction = MultiEval::new(claims, log_rows, 1).verify_as_subprotocol(transcript);
    if !reduction.ok || reduction.reduced.point.len() != log_rows + 1 {
        return Err(Error::InvalidCommitment);
    }
    reduced_claim_to_eval_claim(reduction.reduced, log_rows)
}

fn factor_product_matrix<F>(
    rows: usize,
    root: CirclePoint<F>,
    factors: &[Factor<F>],
) -> ComplexMatrix<F>
where
    F: PrimeField + Send + Sync,
{
    factors
        .iter()
        .copied()
        .fold(ComplexMatrix::one(rows), |product, factor| {
            product.multiply(&factor_matrix(rows, root, factor))
        })
}

fn factor_matrix<F>(rows: usize, root: CirclePoint<F>, factor: Factor<F>) -> ComplexMatrix<F>
where
    F: PrimeField + Send + Sync,
{
    let mut matrix = power_matrix(rows, root, factor.log_exponent);
    #[cfg(feature = "parallel")]
    matrix
        .real
        .par_iter_mut()
        .zip(matrix.imaginary.par_iter_mut())
        .for_each(|(real, imaginary)| {
            *real = F::one() + factor.coefficient * *real;
            *imaginary *= factor.coefficient;
        });
    #[cfg(not(feature = "parallel"))]
    for (real, imaginary) in matrix.real.iter_mut().zip(matrix.imaginary.iter_mut()) {
        *real = F::one() + factor.coefficient * *real;
        *imaginary *= factor.coefficient;
    }
    matrix
}

fn power_matrix<F>(rows: usize, root: CirclePoint<F>, log_exponent: usize) -> ComplexMatrix<F>
where
    F: PrimeField + Send + Sync,
{
    let step = root.pow_power_of_two(log_exponent);
    let mut real = vec![F::zero(); rows];
    let mut imaginary = vec![F::zero(); rows];
    #[cfg(feature = "parallel")]
    {
        let chunk_size = (rows / (rayon::current_num_threads().max(1) * 4)).max(1);
        real.par_chunks_mut(chunk_size)
            .zip(imaginary.par_chunks_mut(chunk_size))
            .enumerate()
            .for_each(|(chunk_index, (real_chunk, imaginary_chunk))| {
                let start = chunk_index * chunk_size;
                let mut point = step.pow_u64(start as u64);
                for (real, imaginary) in real_chunk.iter_mut().zip(imaginary_chunk.iter_mut()) {
                    *real = point.re;
                    *imaginary = point.im;
                    point *= step;
                }
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut point = CirclePoint::one();
        for (real, imaginary) in real.iter_mut().zip(imaginary.iter_mut()) {
            *real = point.re;
            *imaginary = point.im;
            point *= step;
        }
    }
    ComplexMatrix { real, imaginary }
}

fn evaluate_claim<F: PrimeField>(
    matrix: &ComplexMatrix<F>,
    row_point: &[F],
    column_weights: &[F],
) -> Result<F, Error> {
    if matrix.rows() != (1usize << row_point.len()) || column_weights.len() != 2 {
        return Err(Error::InvalidNumberOfVariables);
    }
    let row_weights = xi::xi_from_challenges(row_point);
    let real = mat::utils::linear::inner_product_slice(&matrix.real, &row_weights);
    let imaginary = mat::utils::linear::inner_product_slice(&matrix.imaginary, &row_weights);
    Ok(column_weights[0] * real + column_weights[1] * imaginary)
}

fn factor_claim_to_power_claim<F: PrimeField>(
    claim: &EvalClaim<F>,
    coefficient: F,
) -> Result<Option<EvalClaim<F>>, Error> {
    if claim.col_weight.len() != 2 {
        return Err(Error::InvalidNumberOfVariables);
    }
    let constant_evaluation = claim.row_point.iter().fold(F::one(), |product, challenge| {
        product * (F::one() + *challenge)
    });
    let constant_term = claim.col_weight[0] * constant_evaluation;
    if coefficient.is_zero() {
        if claim.value == constant_term {
            return Ok(None);
        }
        return Err(Error::InvalidCommitment);
    }
    Ok(Some(EvalClaim {
        value: (claim.value - constant_term) * coefficient.inverse().ok_or(Error::EncodingError)?,
        row_point: claim.row_point.clone(),
        col_weight: claim.col_weight.clone(),
    }))
}

fn verify_public_power_claim<F: PrimeField>(
    rows: usize,
    root: CirclePoint<F>,
    log_exponent: usize,
    claim: &EvalClaim<F>,
) -> Result<(), Error> {
    validate_complex_claim(claim, rows)?;
    let step = root.pow_power_of_two(log_exponent);
    let mut value = CirclePoint::one();
    for (index, challenge) in claim.row_point.iter().enumerate() {
        let power = step.pow_power_of_two(claim.row_point.len() - 1 - index);
        value *= CirclePoint::one() + power * *challenge;
    }
    let expected = claim.col_weight[0] * value.re + claim.col_weight[1] * value.im;
    if expected == claim.value {
        Ok(())
    } else {
        Err(Error::InvalidCommitment)
    }
}

fn verify_constant_complex_claim<F: PrimeField>(claim: &EvalClaim<F>) -> Result<(), Error> {
    validate_complex_claim(claim, 1usize << claim.row_point.len())?;
    let sum = claim.row_point.iter().fold(F::one(), |product, challenge| {
        product * (F::one() + *challenge)
    });
    if claim.value == claim.col_weight[0] * sum {
        Ok(())
    } else {
        Err(Error::InvalidCommitment)
    }
}

fn verify_repetition_claim<F: PrimeField>(claim: &GeneratorMatrixClaim<F>) -> Result<(), Error> {
    if claim.point.0.len() != 1 || !claim.point.1.is_empty() {
        return Err(Error::InvalidNumberOfVariables);
    }
    if claim.value == F::one() + claim.point.0[0] {
        Ok(())
    } else {
        Err(Error::InvalidCommitment)
    }
}

fn validate_claim_shape<F: PrimeField>(claim: &GeneratorMatrixClaim<F>) -> Result<(), Error> {
    if claim.point.0.len() != claim.point.1.len() + 1 {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(())
}

fn validate_complex_claim<F: PrimeField>(claim: &EvalClaim<F>, rows: usize) -> Result<(), Error> {
    if !rows.is_power_of_two()
        || claim.row_point.len() != rows.ilog2() as usize
        || claim.col_weight.len() != 2
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(())
}

fn tensor_column_point<F: PrimeField>(claim: &EvalClaim<F>) -> Result<Vec<F>, Error> {
    if claim.col_weight.len() != 2 || claim.col_weight[0] != F::one() {
        return Err(Error::InvalidCommitment);
    }
    Ok(vec![claim.col_weight[1]])
}

fn reduced_claim_to_eval_claim<F: PrimeField>(
    reduced: atomic_proof::atomic_protocol::EvalWithPointVec<F>,
    log_rows: usize,
) -> Result<EvalClaim<F>, Error> {
    if reduced.point.len() != log_rows + 1 {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(EvalClaim {
        value: reduced.value,
        row_point: reduced.point[1..].to_vec(),
        col_weight: vec![F::one(), reduced.point[0]],
    })
}

fn matrix_claim_to_eval_claim<F: PrimeField>(
    claim: atomic_proof::atomic_protocol::EvalWithPointMat<F>,
) -> Result<EvalClaim<F>, Error> {
    if claim.point.1.len() != 1 {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(EvalClaim {
        value: claim.value,
        row_point: claim.point.0,
        col_weight: xi::xi_from_challenges(&claim.point.1),
    })
}

fn swapped_matrix_claim_to_eval_claim<F: PrimeField>(
    claim: atomic_proof::atomic_protocol::EvalWithPointMat<F>,
) -> Result<EvalClaim<F>, Error> {
    let mut claim = matrix_claim_to_eval_claim(claim)?;
    claim.col_weight.swap(0, 1);
    Ok(claim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{
        fields::{Fp128, MontBackend, MontConfig},
        One, Zero,
    };
    use fsproof::helper_trans::TransElem;
    use poly_commit::linear_codes::encode_foldable_circle_rs;

    #[derive(MontConfig)]
    #[modulus = "170141183460469231731687303715884105727"]
    #[generator = "43"]
    struct Mersenne127Config;

    type F = Fp128<MontBackend<Mersenne127Config, 2>>;

    fn field(value: u64) -> F {
        F::from(value)
    }

    fn honest_claim(message_log: usize) -> GeneratorMatrixClaim<F> {
        let right_point = (0..message_log)
            .map(|index| field(3 + index as u64))
            .collect::<Vec<_>>();
        let left_point = (0..message_log + 1)
            .map(|index| field(11 + 2 * index as u64))
            .collect::<Vec<_>>();
        let right = xi::xi_from_challenges(&right_point);
        let codeword = encode_foldable_circle_rs(&right).expect("Circle-RS encoding");
        let value =
            crate::utils::mle_eval_from_point(&codeword, &left_point).expect("generator MLE");
        GeneratorMatrixClaim {
            level: 1,
            value,
            point: (left_point, right_point),
        }
    }

    #[test]
    fn generator_reduction_matches_direct_encoding() {
        for message_log in 0..=6 {
            let claim = honest_claim(message_log);
            let mut transcript = Transcript::new(F::zero());
            prove_generator_claim(&claim, &mut transcript).unwrap_or_else(|error| {
                panic!("prover reduction failed for message_log={message_log}: {error:?}")
            });
            let mut verifier = transcript.clone();
            verifier.reset_pointer();
            assert!(verify_generator_claim(&claim, &mut verifier).expect("verifier reduction"));
            assert_eq!(verifier.pointer, verifier.trans_seq.len());
        }
    }

    #[test]
    fn two_coefficient_bridge_uses_homogeneous_tensor_weights() {
        let coefficient_split = field(7);
        let output_split = field(13);
        let row_split = field(17);
        let claim = GeneratorMatrixClaim {
            level: 1,
            value: (F::one() + row_split) * (F::one() + output_split * coefficient_split),
            point: (vec![output_split, row_split], vec![coefficient_split]),
        };
        let mut transcript = Transcript::new(F::zero());
        prove_generator_claim(&claim, &mut transcript).expect("base prover reduction");
        let mut verifier = transcript.clone();
        verifier.reset_pointer();
        assert!(verify_generator_claim(&claim, &mut verifier).expect("base verifier reduction"));
        assert_eq!(verifier.pointer, verifier.trans_seq.len());
    }

    #[test]
    fn generator_reduction_handles_zero_and_one_coordinates() {
        let mut claim = honest_claim(5);
        claim.point.0[0] = F::zero();
        claim.point.0[2] = F::one();
        claim.point.1[0] = F::one();
        claim.point.1[3] = F::zero();
        let right = xi::xi_from_challenges(&claim.point.1);
        let codeword = encode_foldable_circle_rs(&right).expect("Circle-RS encoding");
        claim.value =
            crate::utils::mle_eval_from_point(&codeword, &claim.point.0).expect("generator MLE");

        let mut transcript = Transcript::new(F::zero());
        prove_generator_claim(&claim, &mut transcript).expect("prover reduction");
        let mut verifier = transcript.clone();
        verifier.reset_pointer();
        assert!(verify_generator_claim(&claim, &mut verifier).expect("verifier reduction"));
    }

    #[test]
    fn public_power_claims_match_direct_mle_evaluations() {
        let message_log = 6;
        let rows = 1usize << message_log;
        let root = circle_root_of_unity::<F>(message_log).expect("circle root");
        let row_point = (0..message_log)
            .map(|index| field(19 + 3 * index as u64))
            .collect::<Vec<_>>();
        let col_weight = vec![field(5), field(7)];

        for log_exponent in 0..message_log {
            let matrix = power_matrix(rows, root, log_exponent);
            let value =
                evaluate_claim(&matrix, &row_point, &col_weight).expect("materialized power MLE");
            let claim = EvalClaim {
                value,
                row_point: row_point.clone(),
                col_weight: col_weight.clone(),
            };
            verify_public_power_claim(rows, root, log_exponent, &claim)
                .expect("direct public power MLE");

            let mut tampered = claim;
            tampered.value += F::one();
            assert!(
                verify_public_power_claim(rows, root, log_exponent, &tampered).is_err(),
                "tampered public power MLE must fail for exponent 2^{log_exponent}"
            );
        }
    }

    #[test]
    fn generator_reduction_rejects_tampering() {
        let claim = honest_claim(5);
        let mut transcript = Transcript::new(F::zero());
        prove_generator_claim(&claim, &mut transcript).expect("prover reduction");
        let response = transcript
            .trans_seq
            .iter_mut()
            .skip(1)
            .find(|element| matches!(element, TransElem::Response(_)))
            .expect("response");
        if let TransElem::Response(value) = response {
            *value += F::one();
        }
        let mut verifier = transcript;
        verifier.reset_pointer();
        assert!(
            !verify_generator_claim(&claim, &mut verifier).unwrap_or(false),
            "tampered generator reduction must fail"
        );
    }
}
