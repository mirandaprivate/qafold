//! Tensor-code and generator-index layer from the FACS construction.
//!
//! This module implements the concrete `t = 2` specialization of Section 7
//! of the FACS paper. The source code is `C = TC[B, 2]`, the indexer builds
//! `b = vec(G_B)` in row-major order, and tensor-generator evaluations reduce
//! to two evaluations of the setup-committed index polynomial `b`. No
//! SwitchFold sparse-generator reduction is used here.

use core::marker::PhantomData;

use ark_ff::PrimeField;
use ark_std::{format, vec, vec::Vec};
use atomic_proof::atomic_protocol::{EvalWithPointMat, EvalWithPointVec};
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Operations required from the base code of the two-wise FACS tensor code.
pub trait FacsBaseCode<F>: Sync
where
    F: PrimeField + Send + Sync,
{
    /// Returns the number of base-code message symbols.
    fn message_len(&self) -> usize;

    /// Returns the number of base-code codeword symbols.
    fn codeword_len(&self) -> Result<usize, Error>;

    /// Encodes one base-code message into a caller-owned output buffer.
    fn encode_into(&self, message: &[F], output: &mut [F]) -> Result<(), Error>;

    /// Returns the certified base-code relative distance at the requested security.
    fn relative_distance(&self, security_bits: usize) -> Result<f64, Error>;
}

/// Logical dimensions of `TC[B, 2]` in the flattened FACS representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FacsTensorDimensions {
    /// Message side length `k` of the base code.
    pub base_message_len: usize,
    /// Codeword side length `n` of the base code.
    pub base_codeword_len: usize,
    /// Tensor-code message length `k^2`.
    pub message_len: usize,
    /// Tensor-code codeword length `n^2`.
    pub codeword_len: usize,
}

impl FacsTensorDimensions {
    /// Builds and validates the square tensor dimensions used by FACS.
    fn new(base_message_len: usize, base_codeword_len: usize) -> Result<Self, Error> {
        if base_message_len == 0
            || base_codeword_len == 0
            || !base_message_len.is_power_of_two()
            || !base_codeword_len.is_power_of_two()
            || base_codeword_len < base_message_len
        {
            return Err(Error::InvalidParameters(
                "FACS requires non-zero power-of-two base-code dimensions".into(),
            ));
        }
        let message_len = base_message_len
            .checked_mul(base_message_len)
            .ok_or(Error::EncodingError)?;
        let codeword_len = base_codeword_len
            .checked_mul(base_codeword_len)
            .ok_or(Error::EncodingError)?;
        Ok(Self {
            base_message_len,
            base_codeword_len,
            message_len,
            codeword_len,
        })
    }
}

/// Index messages whose concatenation is the row-major vector `b = vec(G_B)`.
#[derive(Clone, Debug)]
pub struct FacsGeneratorIndex<F: PrimeField> {
    dimensions: FacsTensorDimensions,
    messages: Vec<Vec<F>>,
}

impl<F: PrimeField> FacsGeneratorIndex<F> {
    /// Transfers the full committed index to shared PCS storage without copying it.
    pub(crate) fn into_messages(self) -> Vec<Vec<F>> {
        self.messages
    }

    /// Returns the number `(n_B * k_B) / k_C = n_B / k_B` of index blocks.
    pub fn interleaving(&self) -> usize {
        self.messages.len()
    }

    /// Returns the target-code messages that form `vec(G_B)` when concatenated.
    pub fn messages(&self) -> &[Vec<F>] {
        &self.messages
    }

    /// Evaluates one base-generator claim through the indexed `b` blocks.
    fn evaluate_base_generator(&self, row_point: &[F], column_point: &[F]) -> Result<F, Error> {
        let (selector_point, message_point) =
            split_generator_index_point(self.dimensions, row_point, column_point)?;
        let block_values = self
            .messages
            .iter()
            .map(|message| boolean_mle_eval(message, &message_point))
            .collect::<Result<Vec<_>, _>>()?;
        boolean_mle_eval(&block_values, &selector_point)
    }

    /// Partially evaluates `b_hat(X, Y)` at one row point and all Boolean `Y`.
    fn fold_generator_rows(&self, row_point: &[F]) -> Result<Vec<F>, Error> {
        let n = self.dimensions.base_codeword_len;
        let k = self.dimensions.base_message_len;
        if row_point.len() != n.ilog2() as usize {
            return Err(Error::InvalidNumberOfVariables);
        }
        let row_weights = equality_tensor_weights(row_point);
        let mut folded = vec![F::zero(); k];
        for (row, row_weight) in row_weights.iter().enumerate() {
            for (column, target) in folded.iter_mut().enumerate() {
                let flat_index = row * k + column;
                let block = flat_index / self.dimensions.message_len;
                let offset = flat_index % self.dimensions.message_len;
                *target += *row_weight * self.messages[block][offset];
            }
        }
        Ok(folded)
    }

    /// Produces the DeInterleave message and block claims for one `b` evaluation.
    pub fn deinterleave_prover(
        &self,
        claim: &EvalWithPointMat<F>,
    ) -> Result<(FacsDeinterleaveMessage<F>, FacsDeinterleaveReduction<F>), Error> {
        let (selector_point, message_point) =
            split_generator_index_point(self.dimensions, &claim.point.0, &claim.point.1)?;
        let block_values = self
            .messages
            .iter()
            .map(|message| boolean_mle_eval(message, &message_point))
            .collect::<Result<Vec<_>, _>>()?;
        let message = FacsDeinterleaveMessage { block_values };
        let reduction = build_deinterleave_reduction(
            claim.value,
            selector_point,
            message_point,
            self.interleaving(),
            &message,
        )?;
        Ok((message, reduction))
    }
}

/// Prover values `tau_i = b_hat(r_i, s_i)` from Figure 8 of the FACS paper.
#[derive(Clone, Debug)]
pub struct FacsTensorGeneratorMessage<F: PrimeField> {
    /// The two base-generator evaluations for `t = 2`.
    pub factor_values: [F; 2],
}

/// Prover state for the two `e_i(Y) = b_hat(r_i, Y_i)` oracles in Figure 8.
#[derive(Clone, Debug)]
pub struct FacsGeneratorOracleState<F: PrimeField> {
    row_point: Vec<F>,
    messages: [Vec<F>; 2],
    codewords: [Vec<F>; 2],
}

impl<F: PrimeField> FacsGeneratorOracleState<F> {
    /// Returns the tensor-row point used before the `e_i` commitments.
    pub fn row_point(&self) -> &[F] {
        &self.row_point
    }

    /// Returns the two target-code messages for the polynomial oracles `e_i`.
    pub fn messages(&self) -> &[Vec<F>; 2] {
        &self.messages
    }

    /// Returns the two codewords sent before sampling the column point `s`.
    pub fn codewords(&self) -> &[Vec<F>; 2] {
        &self.codewords
    }
}

/// Pending MEP and IMEP claims produced by the tensor-generator reduction.
#[derive(Clone, Debug)]
pub struct FacsTensorGeneratorReduction<F: PrimeField> {
    /// Whether the two `tau_i` values multiply to the incoming tensor claim.
    pub ok: bool,
    /// MEP claims on the two prover-supplied `e_i` codewords.
    pub oracle_claims: [EvalWithPointVec<F>; 2],
    /// IMEP claims on the setup-committed index polynomial `b`.
    pub index_claims: [EvalWithPointMat<F>; 2],
}

/// Values sent by the DeInterleave prover for all committed `b` blocks.
#[derive(Clone, Debug)]
pub struct FacsDeinterleaveMessage<F: PrimeField> {
    /// Claimed evaluations of the `n_B / k_B` index messages at one common point.
    pub block_values: Vec<F>,
}

/// Reduction of one interleaved `b` claim to target-code message claims.
#[derive(Clone, Debug)]
pub struct FacsDeinterleaveReduction<F: PrimeField> {
    /// Whether the block evaluations reconstruct the incoming interleaved claim.
    pub ok: bool,
    /// Claims that remain to be opened against the setup commitments to `b''`.
    pub block_claims: Vec<EvalWithPointVec<F>>,
}

/// Distance and spot-check parameters for one FACS tensor source code.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FacsProximityParameters {
    /// Soundness target in bits.
    pub security_bits: usize,
    /// Certified relative distance `delta_B` of the base code.
    pub base_relative_distance: f64,
    /// Tensor-code relative distance `delta_C = delta_B^2`.
    pub tensor_relative_distance: f64,
    /// Distance loss `epsilon_b` reserved for the FACS Batch reduction.
    pub batch_distance_loss: f64,
    /// Proximity radius `epsilon` used by the consistency IOR.
    pub proximity_radius: f64,
    /// Number `ceil(-lambda / log2(1 - epsilon))` of source spot checks.
    pub query_count: usize,
}

impl FacsProximityParameters {
    /// Selects the midpoint of the admissible FACS proximity interval.
    pub fn new(
        security_bits: usize,
        base_relative_distance: f64,
        batch_distance_loss: f64,
    ) -> Result<Self, Error> {
        let tensor_relative_distance =
            validate_distances(security_bits, base_relative_distance, batch_distance_loss)?;
        let lower = tensor_relative_distance / 8.0;
        let upper = tensor_relative_distance / 3.0 - 2.0 * batch_distance_loss;
        if !(lower < upper) {
            return Err(Error::InvalidParameters(
                "FACS Batch distance loss leaves no admissible proximity radius".into(),
            ));
        }
        Self::with_radius(
            security_bits,
            base_relative_distance,
            batch_distance_loss,
            (lower + upper) / 2.0,
        )
    }

    /// Validates an explicitly selected FACS proximity radius.
    pub fn with_radius(
        security_bits: usize,
        base_relative_distance: f64,
        batch_distance_loss: f64,
        proximity_radius: f64,
    ) -> Result<Self, Error> {
        let tensor_relative_distance =
            validate_distances(security_bits, base_relative_distance, batch_distance_loss)?;
        let lower = tensor_relative_distance / 8.0;
        let upper = tensor_relative_distance / 3.0 - 2.0 * batch_distance_loss;
        if !proximity_radius.is_finite() || !(proximity_radius > lower && proximity_radius < upper)
        {
            return Err(Error::InvalidParameters(format!(
                "FACS proximity radius must lie strictly in ({lower}, {upper})"
            )));
        }
        let rejection_bits = -(1.0 - proximity_radius).log2();
        let query_count_f64 = (security_bits as f64 / rejection_bits).ceil();
        if !rejection_bits.is_finite()
            || rejection_bits <= 0.0
            || !query_count_f64.is_finite()
            || query_count_f64 <= 0.0
            || query_count_f64 > usize::MAX as f64
        {
            return Err(Error::InvalidParameters(
                "FACS spot-check count does not fit usize".into(),
            ));
        }
        Ok(Self {
            security_bits,
            base_relative_distance,
            tensor_relative_distance,
            batch_distance_loss,
            proximity_radius,
            query_count: query_count_f64 as usize,
        })
    }
}

/// Two-wise tensor code used as the source MEP code in FACS.
#[derive(Clone, Debug)]
pub struct FacsTensorCode<F, B>
where
    F: PrimeField,
{
    base: B,
    dimensions: FacsTensorDimensions,
    proximity: FacsProximityParameters,
    _field: PhantomData<F>,
}

impl<F, B> FacsTensorCode<F, B>
where
    F: PrimeField + Send + Sync,
    B: FacsBaseCode<F>,
{
    /// Constructs the tensor code and derives its FACS proximity parameters.
    pub fn new(base: B, security_bits: usize, batch_distance_loss: f64) -> Result<Self, Error> {
        let dimensions = FacsTensorDimensions::new(base.message_len(), base.codeword_len()?)?;
        let proximity = FacsProximityParameters::new(
            security_bits,
            base.relative_distance(security_bits)?,
            batch_distance_loss,
        )?;
        Ok(Self {
            base,
            dimensions,
            proximity,
            _field: PhantomData,
        })
    }

    /// Constructs the tensor code with an explicit admissible proximity radius.
    pub fn with_radius(
        base: B,
        security_bits: usize,
        batch_distance_loss: f64,
        proximity_radius: f64,
    ) -> Result<Self, Error> {
        let dimensions = FacsTensorDimensions::new(base.message_len(), base.codeword_len()?)?;
        let proximity = FacsProximityParameters::with_radius(
            security_bits,
            base.relative_distance(security_bits)?,
            batch_distance_loss,
            proximity_radius,
        )?;
        Ok(Self {
            base,
            dimensions,
            proximity,
            _field: PhantomData,
        })
    }

    /// Returns the underlying one-dimensional base code.
    pub fn base_code(&self) -> &B {
        &self.base
    }

    /// Returns the base and tensor dimensions.
    pub fn dimensions(&self) -> FacsTensorDimensions {
        self.dimensions
    }

    /// Returns the squared-distance proximity policy used by FACS.
    pub fn proximity(&self) -> FacsProximityParameters {
        self.proximity
    }

    /// Encodes a row-major `k_B x k_B` message under `G_B tensor G_B`.
    ///
    /// Input and output indices are `y1 * k_B + y2` and `x1 * n_B + x2`,
    /// respectively, exactly matching Definition 5.3 and Lemma 7.4.
    pub fn encode(&self, message: &[F]) -> Result<Vec<F>, Error> {
        if message.len() != self.dimensions.message_len {
            return Err(Error::IncorrectInputLength(format!(
                "FACS tensor message has length {}, expected {}",
                message.len(),
                self.dimensions.message_len
            )));
        }
        let k = self.dimensions.base_message_len;
        let n = self.dimensions.base_codeword_len;
        let mut first_pass = vec![F::zero(); k * n];

        #[cfg(feature = "parallel")]
        first_pass
            .par_chunks_mut(n)
            .enumerate()
            .try_for_each(|(y2, encoded)| {
                let axis_message = (0..k).map(|y1| message[y1 * k + y2]).collect::<Vec<_>>();
                self.base.encode_into(&axis_message, encoded)
            })?;
        #[cfg(not(feature = "parallel"))]
        first_pass
            .chunks_mut(n)
            .enumerate()
            .try_for_each(|(y2, encoded)| {
                let axis_message = (0..k).map(|y1| message[y1 * k + y2]).collect::<Vec<_>>();
                self.base.encode_into(&axis_message, encoded)
            })?;

        let mut output = vec![F::zero(); self.dimensions.codeword_len];
        #[cfg(feature = "parallel")]
        output
            .par_chunks_mut(n)
            .enumerate()
            .try_for_each(|(x1, encoded)| {
                let second_axis_message =
                    (0..k).map(|y2| first_pass[y2 * n + x1]).collect::<Vec<_>>();
                self.base.encode_into(&second_axis_message, encoded)
            })?;
        #[cfg(not(feature = "parallel"))]
        output
            .chunks_mut(n)
            .enumerate()
            .try_for_each(|(x1, encoded)| {
                let second_axis_message =
                    (0..k).map(|y2| first_pass[y2 * n + x1]).collect::<Vec<_>>();
                self.base.encode_into(&second_axis_message, encoded)
            })?;
        Ok(output)
    }

    /// Builds the setup index `b = vec(G_B)` split into target-message blocks.
    pub fn build_generator_index(&self) -> Result<FacsGeneratorIndex<F>, Error> {
        let k = self.dimensions.base_message_len;
        let n = self.dimensions.base_codeword_len;
        let interleaving = n / k;
        // Build independent columns in parallel, then transpose in cache-sized tiles.
        let mut columns = vec![F::zero(); n * k];
        #[cfg(feature = "parallel")]
        let iter = columns.par_chunks_mut(n);
        #[cfg(not(feature = "parallel"))]
        let iter = columns.chunks_mut(n);
        iter.enumerate().try_for_each(|(column, output)| {
            let mut basis = vec![F::zero(); k];
            basis[column] = F::one();
            self.base.encode_into(&basis, output)
        })?;
        let mut messages = Vec::with_capacity(interleaving);
        for block in 0..interleaving {
            let mut message = vec![F::zero(); self.dimensions.message_len];
            #[cfg(feature = "parallel")]
            let iter = message.par_chunks_mut(32 * k);
            #[cfg(not(feature = "parallel"))]
            let iter = message.chunks_mut(32 * k);
            iter.enumerate().for_each(|(tile, output)| {
                for column in 0..k {
                    for (local, row) in output.chunks_mut(k).enumerate() {
                        row[column] = columns[column * n + block * k + tile * 32 + local];
                    }
                }
            });
            messages.push(message);
        }
        drop(columns);

        Ok(FacsGeneratorIndex {
            dimensions: self.dimensions,
            messages,
        })
    }

    /// Encodes the setup index under `IC[C, n_B / k_B]` for FACS `C' = C`.
    pub fn encode_generator_index(
        &self,
        index: &FacsGeneratorIndex<F>,
    ) -> Result<Vec<Vec<F>>, Error> {
        self.validate_generator_index(index)?;
        #[cfg(feature = "parallel")]
        {
            index
                .messages
                .par_iter()
                .map(|message| self.encode(message))
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            index
                .messages
                .iter()
                .map(|message| self.encode(message))
                .collect()
        }
    }

    /// Evaluates the tensor-generator MLE through the setup index polynomial.
    pub fn evaluate_generator_mle(
        &self,
        index: &FacsGeneratorIndex<F>,
        left_point: &[F],
        right_point: &[F],
    ) -> Result<F, Error> {
        self.validate_generator_index(index)?;
        let (a_point, b_point) = self.factor_points(left_point, right_point)?;
        Ok(index.evaluate_base_generator(&a_point.0, &a_point.1)?
            * index.evaluate_base_generator(&b_point.0, &b_point.1)?)
    }

    /// Builds and encodes `e_i(Y) = b_hat(r_i, Y_i)` before sampling `s`.
    pub fn prepare_generator_oracles(
        &self,
        index: &FacsGeneratorIndex<F>,
        row_point: &[F],
    ) -> Result<FacsGeneratorOracleState<F>, Error> {
        self.validate_generator_index(index)?;
        let row_log = self.dimensions.base_codeword_len.ilog2() as usize;
        if row_point.len() != 2 * row_log {
            return Err(Error::InvalidNumberOfVariables);
        }
        let (first_row_point, second_row_point) = row_point.split_at(row_log);
        let first_fold = index.fold_generator_rows(first_row_point)?;
        let second_fold = index.fold_generator_rows(second_row_point)?;
        let k = self.dimensions.base_message_len;
        let mut first_message = vec![F::zero(); self.dimensions.message_len];
        let mut second_message = vec![F::zero(); self.dimensions.message_len];
        for y1 in 0..k {
            for y2 in 0..k {
                first_message[y1 * k + y2] = first_fold[y1];
                second_message[y1 * k + y2] = second_fold[y2];
            }
        }
        let first_codeword = self.encode(&first_message)?;
        let second_codeword = self.encode(&second_message)?;
        Ok(FacsGeneratorOracleState {
            row_point: row_point.to_vec(),
            messages: [first_message, second_message],
            codewords: [first_codeword, second_codeword],
        })
    }

    /// Produces `tau_i` only after the caller has committed the prepared `e_i`.
    pub fn reduce_prover(
        &self,
        state: &FacsGeneratorOracleState<F>,
        claim: &EvalWithPointMat<F>,
    ) -> Result<
        (
            FacsTensorGeneratorMessage<F>,
            FacsTensorGeneratorReduction<F>,
        ),
        Error,
    > {
        if state.row_point.as_slice() != claim.point.0.as_slice() {
            return Err(Error::InvalidParameters(
                "FACS generator oracle state was built for another row point".into(),
            ));
        }
        let (a_point, b_point) = self.factor_points(&claim.point.0, &claim.point.1)?;
        let factor_values = [
            boolean_mle_eval(&state.messages[0], &claim.point.1)?,
            boolean_mle_eval(&state.messages[1], &claim.point.1)?,
        ];
        let message = FacsTensorGeneratorMessage { factor_values };
        let reduction = build_tensor_generator_reduction(claim, a_point, b_point, &message);
        Ok((message, reduction))
    }

    /// Reconstructs the MEP and IMEP claims without evaluating `G_B`.
    pub fn verify_as_subprotocol(
        &self,
        claim: &EvalWithPointMat<F>,
        message: &FacsTensorGeneratorMessage<F>,
    ) -> Result<FacsTensorGeneratorReduction<F>, Error> {
        let (a_point, b_point) = self.factor_points(&claim.point.0, &claim.point.1)?;
        Ok(build_tensor_generator_reduction(
            claim, a_point, b_point, message,
        ))
    }

    /// Verifies DeInterleave and emits claims for the committed index blocks.
    pub fn verify_deinterleave(
        &self,
        claim: &EvalWithPointMat<F>,
        message: &FacsDeinterleaveMessage<F>,
    ) -> Result<FacsDeinterleaveReduction<F>, Error> {
        let (selector_point, message_point) =
            split_generator_index_point(self.dimensions, &claim.point.0, &claim.point.1)?;
        build_deinterleave_reduction(
            claim.value,
            selector_point,
            message_point,
            self.dimensions.base_codeword_len / self.dimensions.base_message_len,
            message,
        )
    }

    /// Splits a tensor-generator point into the two Lemma 7.4 base points.
    fn factor_points(
        &self,
        left_point: &[F],
        right_point: &[F],
    ) -> Result<((Vec<F>, Vec<F>), (Vec<F>, Vec<F>)), Error> {
        let row_log = self.dimensions.base_codeword_len.ilog2() as usize;
        let message_log = self.dimensions.base_message_len.ilog2() as usize;
        if left_point.len() != 2 * row_log || right_point.len() != 2 * message_log {
            return Err(Error::InvalidNumberOfVariables);
        }
        let (left_first, left_second) = left_point.split_at(row_log);
        let (right_first, right_second) = right_point.split_at(message_log);
        Ok((
            (left_first.to_vec(), right_first.to_vec()),
            (left_second.to_vec(), right_second.to_vec()),
        ))
    }

    /// Rejects an index cache built for a different tensor-code shape.
    fn validate_generator_index(&self, index: &FacsGeneratorIndex<F>) -> Result<(), Error> {
        let expected_interleaving =
            self.dimensions.base_codeword_len / self.dimensions.base_message_len;
        if index.dimensions != self.dimensions
            || index.messages.len() != expected_interleaving
            || index
                .messages
                .iter()
                .any(|message| message.len() != self.dimensions.message_len)
        {
            return Err(Error::InvalidParameters(
                "FACS generator index does not match the tensor code".into(),
            ));
        }
        Ok(())
    }
}

/// Expands one point into Boolean equality-indicator MLE weights.
pub(crate) fn equality_tensor_weights<F: PrimeField>(point: &[F]) -> Vec<F> {
    let mut weights = vec![F::one()];
    for challenge in point {
        let one_minus_challenge = F::one() - challenge;
        let mut next = Vec::with_capacity(weights.len() * 2);
        for weight in weights {
            next.push(weight * one_minus_challenge);
            next.push(weight * challenge);
        }
        weights = next;
    }
    weights
}

/// Builds the Figure 8 MEP and IMEP claims from prover-supplied `tau_i` values.
fn build_tensor_generator_reduction<F: PrimeField>(
    claim: &EvalWithPointMat<F>,
    a_point: (Vec<F>, Vec<F>),
    b_point: (Vec<F>, Vec<F>),
    message: &FacsTensorGeneratorMessage<F>,
) -> FacsTensorGeneratorReduction<F> {
    let column_point = claim.point.1.clone();
    FacsTensorGeneratorReduction {
        ok: claim.value == message.factor_values[0] * message.factor_values[1],
        oracle_claims: [
            EvalWithPointVec {
                value: message.factor_values[0],
                point: column_point.clone(),
            },
            EvalWithPointVec {
                value: message.factor_values[1],
                point: column_point,
            },
        ],
        index_claims: [
            EvalWithPointMat {
                value: message.factor_values[0],
                point: a_point,
            },
            EvalWithPointMat {
                value: message.factor_values[1],
                point: b_point,
            },
        ],
    }
}

/// Splits one base-generator point into IMEP selector and message coordinates.
fn split_generator_index_point<F: PrimeField>(
    dimensions: FacsTensorDimensions,
    row_point: &[F],
    column_point: &[F],
) -> Result<(Vec<F>, Vec<F>), Error> {
    let row_log = dimensions.base_codeword_len.ilog2() as usize;
    let column_log = dimensions.base_message_len.ilog2() as usize;
    if row_point.len() != row_log || column_point.len() != column_log {
        return Err(Error::InvalidNumberOfVariables);
    }
    let selector_log = row_log - column_log;
    let (selector_point, row_within_block) = row_point.split_at(selector_log);
    let mut message_point = Vec::with_capacity(2 * column_log);
    message_point.extend_from_slice(row_within_block);
    message_point.extend_from_slice(column_point);
    Ok((selector_point.to_vec(), message_point))
}

/// Reconstructs Appendix E DeInterleave and emits one claim per index block.
fn build_deinterleave_reduction<F: PrimeField>(
    value: F,
    selector_point: Vec<F>,
    message_point: Vec<F>,
    interleaving: usize,
    message: &FacsDeinterleaveMessage<F>,
) -> Result<FacsDeinterleaveReduction<F>, Error> {
    let selector_size = 1usize
        .checked_shl(selector_point.len() as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if message.block_values.len() != interleaving || interleaving != selector_size {
        return Err(Error::IncorrectInputLength(
            "FACS DeInterleave message has the wrong number of blocks".into(),
        ));
    }
    let selector_weights = equality_tensor_weights(&selector_point);
    let reconstructed: F = selector_weights
        .iter()
        .zip(message.block_values.iter())
        .map(|(weight, block_value)| *weight * block_value)
        .sum();
    let block_claims = message
        .block_values
        .iter()
        .map(|value| EvalWithPointVec {
            value: *value,
            point: message_point.clone(),
        })
        .collect();
    Ok(FacsDeinterleaveReduction {
        ok: reconstructed == value,
        block_claims,
    })
}

/// Evaluates a Boolean-table multilinear extension at one point.
pub fn boolean_mle_eval<F: PrimeField + Send + Sync>(
    values: &[F],
    point: &[F],
) -> Result<F, Error> {
    let expected_len = 1usize
        .checked_shl(point.len() as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if values.len() != expected_len {
        return Err(Error::InvalidNumberOfVariables);
    }
    // Factor the equality tensor; only O(sqrt(N)) scratch is needed.
    let split = point.len() / 2;
    let left = equality_tensor_weights(&point[..split]);
    let right = equality_tensor_weights(&point[split..]);
    #[cfg(feature = "parallel")]
    let rows = values.par_chunks(right.len()).zip(left.par_iter());
    #[cfg(not(feature = "parallel"))]
    let rows = values.chunks(right.len()).zip(left.iter());
    Ok(rows
        .map(|(row, weight)| row.iter().zip(&right).map(|(v, w)| *v * w).sum::<F>() * weight)
        .sum())
}

/// Validates FACS distance inputs and returns the squared tensor distance.
fn validate_distances(
    security_bits: usize,
    base_relative_distance: f64,
    batch_distance_loss: f64,
) -> Result<f64, Error> {
    if security_bits == 0
        || !base_relative_distance.is_finite()
        || !(base_relative_distance > 0.0 && base_relative_distance < 1.0)
        || !batch_distance_loss.is_finite()
        || batch_distance_loss < 0.0
    {
        return Err(Error::InvalidParameters(
            "invalid FACS security or distance parameter".into(),
        ));
    }
    let tensor_relative_distance = base_relative_distance * base_relative_distance;
    if !(tensor_relative_distance > 0.0 && tensor_relative_distance < 1.0) {
        return Err(Error::InvalidParameters(
            "invalid FACS tensor-code distance".into(),
        ));
    }
    Ok(tensor_relative_distance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{fields::Fp64, MontBackend, MontConfig};
    use ark_std::{One, Zero};

    #[derive(MontConfig)]
    #[modulus = "18446744069414584321"]
    #[generator = "7"]
    struct TestFieldConfig;

    type Fr = Fp64<MontBackend<TestFieldConfig, 1>>;

    #[derive(Clone, Copy, Debug)]
    struct ToyCode;

    impl FacsBaseCode<Fr> for ToyCode {
        /// Returns the two-symbol toy message length.
        fn message_len(&self) -> usize {
            2
        }

        /// Returns the four-symbol toy codeword length.
        fn codeword_len(&self) -> Result<usize, Error> {
            Ok(4)
        }

        /// Encodes with the fixed systematic toy generator.
        fn encode_into(&self, message: &[Fr], output: &mut [Fr]) -> Result<(), Error> {
            if message.len() != 2 || output.len() != 4 {
                return Err(Error::EncodingError);
            }
            output[0] = message[0];
            output[1] = message[1];
            output[2] = message[0] + message[1];
            output[3] = message[0] + Fr::from(2u64) * message[1];
            Ok(())
        }

        /// Returns a conservative toy-code distance.
        fn relative_distance(&self, _: usize) -> Result<f64, Error> {
            Ok(0.25)
        }
    }

    /// Computes the explicit two-wise tensor encoding for the toy code.
    fn explicit_tensor_encode(message: &[Fr]) -> Vec<Fr> {
        let generator = [
            [Fr::one(), Fr::zero()],
            [Fr::zero(), Fr::one()],
            [Fr::one(), Fr::one()],
            [Fr::one(), Fr::from(2u64)],
        ];
        let mut output = vec![Fr::zero(); 16];
        for x1 in 0..4 {
            for x2 in 0..4 {
                for y1 in 0..2 {
                    for y2 in 0..2 {
                        output[x1 * 4 + x2] +=
                            generator[x1][y1] * generator[x2][y2] * message[y1 * 2 + y2];
                    }
                }
            }
        }
        output
    }

    #[test]
    fn tensor_encoding_matches_the_two_pass_definition() {
        let code = FacsTensorCode::<Fr, _>::new(ToyCode, 32, 0.0).unwrap();
        let message = (1..=4).map(Fr::from).collect::<Vec<_>>();

        assert_eq!(
            code.encode(&message).unwrap(),
            explicit_tensor_encode(&message)
        );
    }

    #[test]
    fn tensor_generator_mle_factors_into_two_base_claims() {
        let code = FacsTensorCode::<Fr, _>::new(ToyCode, 32, 0.0).unwrap();
        let index = code.build_generator_index().unwrap();
        let left_point = [
            Fr::from(2u64),
            Fr::from(3u64),
            Fr::from(5u64),
            Fr::from(7u64),
        ];
        let right_point = [Fr::from(11u64), Fr::from(13u64)];
        let right_weights = equality_tensor_weights(&right_point);
        let encoded = code.encode(&right_weights).unwrap();
        let direct = equality_tensor_weights(&left_point)
            .iter()
            .zip(encoded)
            .map(|(left, right)| *left * right)
            .sum();
        let claim = EvalWithPointMat {
            value: direct,
            point: (left_point.to_vec(), right_point.to_vec()),
        };
        let state = code
            .prepare_generator_oracles(&index, &claim.point.0)
            .unwrap();
        let (message, reduction) = code.reduce_prover(&state, &claim).unwrap();
        let verifier_reduction = code.verify_as_subprotocol(&claim, &message).unwrap();

        assert!(reduction.ok);
        assert_eq!(
            reduction.index_claims[0].value * reduction.index_claims[1].value,
            direct
        );
        assert!(verifier_reduction.ok);
        assert_eq!(
            verifier_reduction.index_claims[0].value,
            message.factor_values[0]
        );
        assert_eq!(
            verifier_reduction.index_claims[1].value,
            message.factor_values[1]
        );
        for (oracle_message, oracle_claim) in state
            .messages()
            .iter()
            .zip(verifier_reduction.oracle_claims.iter())
        {
            assert_eq!(
                boolean_mle_eval(oracle_message, &oracle_claim.point).unwrap(),
                oracle_claim.value
            );
        }
    }

    #[test]
    fn generator_index_matches_row_major_base_generator() {
        let code = FacsTensorCode::<Fr, _>::new(ToyCode, 32, 0.0).unwrap();
        let index = code.build_generator_index().unwrap();

        assert_eq!(index.interleaving(), 2);
        assert_eq!(
            index.messages(),
            &[
                vec![Fr::one(), Fr::zero(), Fr::zero(), Fr::one()],
                vec![Fr::one(), Fr::one(), Fr::one(), Fr::from(2u64),],
            ]
        );
        assert_eq!(
            code.encode_generator_index(&index).unwrap().len(),
            index.interleaving()
        );
    }

    #[test]
    fn deinterleave_reduces_index_claim_to_committed_blocks() {
        let code = FacsTensorCode::<Fr, _>::new(ToyCode, 32, 0.0).unwrap();
        let index = code.build_generator_index().unwrap();
        let row_point = [Fr::from(3u64), Fr::from(5u64)];
        let column_point = [Fr::from(7u64)];
        let value = index
            .evaluate_base_generator(&row_point, &column_point)
            .unwrap();
        let claim = EvalWithPointMat {
            value,
            point: (row_point.to_vec(), column_point.to_vec()),
        };
        let (message, prover_reduction) = index.deinterleave_prover(&claim).unwrap();
        let verifier_reduction = code.verify_deinterleave(&claim, &message).unwrap();

        assert!(prover_reduction.ok);
        assert!(verifier_reduction.ok);
        assert_eq!(verifier_reduction.block_claims.len(), 2);
        for (block, block_claim) in index
            .messages()
            .iter()
            .zip(verifier_reduction.block_claims.iter())
        {
            assert_eq!(
                boolean_mle_eval(block, &block_claim.point).unwrap(),
                block_claim.value
            );
        }
    }

    #[test]
    fn verifier_rejects_tampered_generator_factor() {
        let code = FacsTensorCode::<Fr, _>::new(ToyCode, 32, 0.0).unwrap();
        let index = code.build_generator_index().unwrap();
        let left = vec![Fr::from(2u64); 4];
        let right = vec![Fr::from(3u64); 2];
        let value = code.evaluate_generator_mle(&index, &left, &right).unwrap();
        let claim = EvalWithPointMat {
            value,
            point: (left, right),
        };
        let state = code
            .prepare_generator_oracles(&index, &claim.point.0)
            .unwrap();
        let (mut message, _) = code.reduce_prover(&state, &claim).unwrap();
        message.factor_values[0] += Fr::one();

        assert!(!code.verify_as_subprotocol(&claim, &message).unwrap().ok);
    }

    #[test]
    fn proximity_parameters_square_the_base_distance() {
        let parameters = FacsProximityParameters::new(100, 0.25, 0.0).unwrap();
        let lower = parameters.tensor_relative_distance / 8.0;
        let upper = parameters.tensor_relative_distance / 3.0;

        assert_eq!(parameters.tensor_relative_distance, 0.0625);
        assert!(parameters.proximity_radius > lower);
        assert!(parameters.proximity_radius < upper);
        assert_eq!(
            parameters.query_count,
            (-(100.0 / (1.0 - parameters.proximity_radius).log2())).ceil() as usize
        );
    }

    #[test]
    fn invalid_batch_loss_is_rejected() {
        assert!(FacsProximityParameters::new(100, 0.25, 0.02).is_err());
    }
}
