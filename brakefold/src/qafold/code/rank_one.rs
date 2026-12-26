//! Rank-one quasi-abelian codes for the QAFold instantiation.
//!
//! Encoding follows the two-WHT construction in Section 6. Generator-matrix
//! MLE claims reduce directly to the fixed alpha matrix, so QAFold has no
//! claim-dependent `S_j` matrix.

use ark_ff::PrimeField;
use ark_std::{rand::RngCore, vec, vec::Vec};
use atomic_proof::atomic_protocol::EvalWithPointMat;
use mat::utils::matdef::DenseMatFieldCM;
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::brakefold::{
    field_modulus_log2, queries_for_relative_distance, rf_extended_relative_distance,
    rf_layers_for_switch,
};

/// QA inverse rate used by the largest, first-proved level.
pub const QAFOLD_TOP_INDEX: usize = 2;

/// Number of highest levels forced to inverse rate two in an explicit mixed schedule.
pub const QAFOLD_RATE_TWO_LEVELS: usize = 2;

/// Default QA inverse rate at every recursive level.
pub const QAFOLD_RECURSIVE_INDEX: usize = 2;

/// Returns the QA inverse rate for a level in ascending message-length order.
pub(crate) fn qafold_index_for_level(level: usize, levels: usize) -> Result<usize, Error> {
    if levels == 0 || level >= levels {
        return Err(Error::EncodingError);
    }
    Ok(if levels - level <= QAFOLD_RATE_TWO_LEVELS {
        QAFOLD_TOP_INDEX
    } else {
        QAFOLD_RECURSIVE_INDEX
    })
}

/// Numerical QA-code distance bound derived from Fact 6.4.
#[derive(Clone, Copy, Debug)]
pub struct QaDistanceBound {
    /// Guaranteed relative distance.
    pub relative_distance: f64,
    /// Positive entropy margin at the selected distance.
    pub epsilon: f64,
    /// Base-two logarithm of the smaller failure-probability bound.
    pub log2_failure_probability: f64,
}

/// QA base distance together with the distance after RF extensions.
#[derive(Clone, Copy, Debug)]
pub struct QaRfDistanceBound {
    /// Finite-length distance bound of the underlying QA code.
    pub qa: QaDistanceBound,
    /// Relative distance after all RF extensions in this switch.
    pub relative_distance: f64,
    /// Number of RF extensions applied.
    pub rf_layers: usize,
}

/// A rank-one QA code over `F[Z_2^n]`.
#[derive(Clone, Debug)]
pub struct QaCode<F: PrimeField> {
    message_len: usize,
    index: usize,
    systematic: bool,
    alphas: DenseMatFieldCM<F>,
}

/// Deterministic reduction of a QA generator claim to the fixed alpha matrix.
#[derive(Clone, Debug)]
pub struct QaGeneratorReduction<F: PrimeField> {
    /// Whether the prover-side claim matches the materialized QA generator.
    pub ok: bool,
    /// Product of the two WHT normalizations and the equality-vector merge.
    pub normalization: F,
    /// Remaining MLE claim on the fixed matrix `H_j`.
    pub alpha_claim: EvalWithPointMat<F>,
}

impl<F> QaCode<F>
where
    F: PrimeField + Send + Sync,
{
    /// Builds a QA code from group-algebra coefficient vectors.
    pub fn from_group_algebra(coefficients: Vec<Vec<F>>) -> Result<Self, Error> {
        if coefficients.len() <= 1 {
            return Err(Error::EncodingError);
        }
        let message_len = coefficients
            .first()
            .map(Vec::len)
            .ok_or(Error::EncodingError)?;
        if message_len == 0
            || !message_len.is_power_of_two()
            || !coefficients.len().is_power_of_two()
            || coefficients
                .iter()
                .any(|coefficient| coefficient.len() != message_len)
        {
            return Err(Error::EncodingError);
        }
        let systematic = coefficients.first().is_some_and(|coefficient| {
            coefficient[0] == F::one() && coefficient[1..].iter().all(|value| *value == F::zero())
        });
        let message_len_u64 = u64::try_from(message_len).map_err(|_| Error::EncodingError)?;
        let inverse_len = F::from(message_len_u64)
            .inverse()
            .ok_or(Error::EncodingError)?;
        let mut alpha_columns = coefficients;
        for alpha in &mut alpha_columns {
            wht_in_place(alpha)?;
            alpha.iter_mut().for_each(|value| *value *= inverse_len);
        }
        Ok(Self {
            message_len,
            index: alpha_columns.len(),
            systematic,
            alphas: DenseMatFieldCM::from_data(alpha_columns),
        })
    }

    /// Samples a systematic QA code with the first output block equal to input.
    pub fn sample_systematic<R: RngCore>(
        message_len: usize,
        index: usize,
        rng: &mut R,
    ) -> Result<Self, Error> {
        if message_len == 0
            || !message_len.is_power_of_two()
            || index <= 1
            || !index.is_power_of_two()
        {
            return Err(Error::EncodingError);
        }
        let mut coefficients = Vec::with_capacity(index);
        let mut identity = vec![F::zero(); message_len];
        identity[0] = F::one();
        coefficients.push(identity);
        coefficients
            .extend((1..index).map(|_| (0..message_len).map(|_| F::rand(&mut *rng)).collect()));
        Self::from_group_algebra(coefficients)
    }

    /// Returns the message length.
    pub fn message_len(&self) -> usize {
        self.message_len
    }

    /// Returns the QA index and inverse rate.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Returns the codeword length.
    pub fn codeword_len(&self) -> Result<usize, Error> {
        self.message_len
            .checked_mul(self.index)
            .ok_or(Error::EncodingError)
    }

    /// Returns the fixed `H_j` matrix containing the alpha vectors.
    pub fn fixed_h(&self) -> &DenseMatFieldCM<F> {
        &self.alphas
    }

    /// Encodes one message with the two-WHT QA encoder.
    pub fn encode(&self, message: &[F]) -> Result<Vec<F>, Error> {
        if message.len() != self.message_len {
            return Err(Error::EncodingError);
        }
        let codeword_len = self.codeword_len()?;
        let mut output = Vec::with_capacity(codeword_len);
        output.extend_from_slice(message);
        output.resize(codeword_len, F::zero());
        self.encode_in_place(&mut output)?;
        Ok(output)
    }

    /// Encodes a message already placed in the first block of an output buffer.
    ///
    /// The buffer must have full codeword length. Reusing the message allocation
    /// avoids retaining separate message and codeword vectors at large scales.
    pub fn encode_in_place(&self, output: &mut [F]) -> Result<(), Error> {
        self.encode_in_place_with_parallelism(output, true)
    }

    /// Encodes one word with serial, 4096-element blocked WHTs.
    /// The caller parallelizes independent words.
    pub fn encode_in_place_serial(&self, output: &mut [F]) -> Result<(), Error> {
        self.encode_in_place_with_parallelism(output, false)
    }

    fn encode_in_place_with_parallelism(
        &self,
        output: &mut [F],
        parallel: bool,
    ) -> Result<(), Error> {
        if output.len() != self.codeword_len()? {
            return Err(Error::EncodingError);
        }
        if self.systematic {
            return self.encode_systematic_in_place_with_parallelism(output, parallel);
        }
        let (spectrum, remaining_blocks) = output.split_at_mut(self.message_len);
        wht_in_place_with_parallelism(spectrum, parallel)?;
        let encode_block = |(block, alpha): (&mut [F], &Vec<F>)| {
            wht_product_from_with_parallelism(block, spectrum, alpha, parallel)
        };
        #[cfg(feature = "parallel")]
        if parallel {
            remaining_blocks
                .par_chunks_mut(self.message_len)
                .zip(self.alphas.data[1..].par_iter())
                .try_for_each(encode_block)?;
        } else {
            remaining_blocks
                .chunks_mut(self.message_len)
                .zip(self.alphas.data[1..].iter())
                .try_for_each(encode_block)?;
        }
        #[cfg(not(feature = "parallel"))]
        remaining_blocks
            .chunks_mut(self.message_len)
            .zip(self.alphas.data[1..].iter())
            .try_for_each(encode_block)?;

        wht_scale_in_place_with_parallelism(spectrum, &self.alphas.data[0], parallel)?;
        Ok(())
    }

    /// Encodes a systematic word while using the final parity block as WHT scratch space.
    fn encode_systematic_in_place_with_parallelism(
        &self,
        output: &mut [F],
        parallel: bool,
    ) -> Result<(), Error> {
        let (message, parity_blocks) = output.split_at_mut(self.message_len);
        let scratch_offset = parity_blocks
            .len()
            .checked_sub(self.message_len)
            .ok_or(Error::EncodingError)?;
        let (other_blocks, spectrum) = parity_blocks.split_at_mut(scratch_offset);
        wht_copy_from_with_parallelism(spectrum, message, parallel)?;

        let encode_block = |(block, alpha): (&mut [F], &Vec<F>)| {
            wht_product_from_with_parallelism(block, spectrum, alpha, parallel)
        };
        #[cfg(feature = "parallel")]
        if parallel {
            other_blocks
                .par_chunks_mut(self.message_len)
                .zip(self.alphas.data[1..self.index - 1].par_iter())
                .try_for_each(encode_block)?;
        } else {
            other_blocks
                .chunks_mut(self.message_len)
                .zip(self.alphas.data[1..self.index - 1].iter())
                .try_for_each(encode_block)?;
        }
        #[cfg(not(feature = "parallel"))]
        other_blocks
            .chunks_mut(self.message_len)
            .zip(self.alphas.data[1..self.index - 1].iter())
            .try_for_each(encode_block)?;

        wht_scale_in_place_with_parallelism(spectrum, &self.alphas.data[self.index - 1], parallel)
    }

    /// Encodes one systematic word by assigning independent low WHT rounds to fixed groups.
    #[cfg(feature = "parallel")]
    fn encode_systematic_in_place_with_groups(
        &self,
        output: &mut [F],
        groups: usize,
    ) -> Result<(), Error> {
        if !self.systematic || output.len() != self.codeword_len()? || groups <= 1 {
            return Err(Error::EncodingError);
        }
        let (message, parity_blocks) = output.split_at_mut(self.message_len);
        let scratch_offset = parity_blocks
            .len()
            .checked_sub(self.message_len)
            .ok_or(Error::EncodingError)?;
        let (other_blocks, spectrum) = parity_blocks.split_at_mut(scratch_offset);
        wht_copy_from_with_groups(spectrum, message, groups)?;

        for (block, alpha) in other_blocks
            .chunks_mut(self.message_len)
            .zip(self.alphas.data[1..self.index - 1].iter())
        {
            wht_product_from_with_groups(block, spectrum, alpha, groups)?;
        }
        wht_scale_in_place_with_groups(spectrum, &self.alphas.data[self.index - 1], groups)
    }

    /// Chooses enough power-of-two groups to occupy idle Rayon workers without tiny tasks.
    #[cfg(feature = "parallel")]
    fn wht_groups_per_column(&self, n_cols: usize) -> usize {
        let threads = rayon::current_num_threads();
        if n_cols == 0 || n_cols >= threads {
            return 1;
        }
        let desired = threads
            .saturating_add(n_cols - 1)
            .checked_div(n_cols)
            .unwrap_or(1)
            .next_power_of_two();
        let max_groups = (self.message_len / WHT_PARALLEL_GROUP_MIN).max(1);
        desired.min(max_groups)
    }

    /// Encodes one column using the group budget selected for its outer column batch.
    pub(crate) fn encode_in_place_for_column_batch(
        &self,
        output: &mut [F],
        n_cols: usize,
    ) -> Result<(), Error> {
        #[cfg(feature = "parallel")]
        {
            let groups_per_column = self.wht_groups_per_column(n_cols);
            if groups_per_column > 1 {
                return self.encode_systematic_in_place_with_groups(output, groups_per_column);
            }
        }
        #[cfg(not(feature = "parallel"))]
        let _ = n_cols;
        self.encode_in_place_serial(output)
    }

    /// Encodes independent matrix columns in parallel.
    pub fn encode_columns(
        &self,
        messages: &DenseMatFieldCM<F>,
    ) -> Result<DenseMatFieldCM<F>, Error> {
        if messages.shape.0 != self.message_len
            || messages.data.len() != messages.shape.1
            || messages
                .data
                .iter()
                .any(|column| column.len() != self.message_len)
        {
            return Err(Error::EncodingError);
        }
        let encode_column = |message: &Vec<F>| {
            let codeword_len = self.codeword_len()?;
            let mut output = Vec::with_capacity(codeword_len);
            output.extend_from_slice(message);
            output.resize(codeword_len, F::zero());
            self.encode_in_place_for_column_batch(&mut output, messages.shape.1)?;
            Ok(output)
        };
        #[cfg(feature = "parallel")]
        let encoded = messages
            .data
            .par_iter()
            .map(encode_column)
            .collect::<Result<Vec<_>, Error>>()?;
        #[cfg(not(feature = "parallel"))]
        let encoded = messages
            .data
            .iter()
            .map(encode_column)
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(DenseMatFieldCM::from_data(encoded))
    }

    /// Computes `G_j r` with the fast QA encoder.
    pub fn generator_right_projection(&self, right: &[F]) -> Result<Vec<F>, Error> {
        self.encode(right)
    }

    /// Computes `l^T G_j` by accumulating QA blocks in the WHT domain.
    pub fn generator_left_projection(&self, left: &[F]) -> Result<Vec<F>, Error> {
        let mut projected = vec![F::zero(); self.message_len];
        self.generator_left_projection_into(left, &mut projected, true)?;
        Ok(projected)
    }

    /// Computes one left projection serially for an outer-parallel batch.
    fn generator_left_projection_serial_into(
        &self,
        left: &[F],
        projected: &mut [F],
    ) -> Result<(), Error> {
        self.generator_left_projection_into(left, projected, false)
    }

    /// Computes one left projection into caller-owned storage.
    fn generator_left_projection_into(
        &self,
        left: &[F],
        projected: &mut [F],
        parallel: bool,
    ) -> Result<(), Error> {
        if left.len() != self.codeword_len()? || projected.len() != self.message_len {
            return Err(Error::EncodingError);
        }
        projected.fill(F::zero());
        let first_encoded_block = usize::from(self.systematic);
        for (block, alpha) in left
            .chunks_exact(self.message_len)
            .zip(self.alphas.data.iter())
            .skip(first_encoded_block)
        {
            let mut values = block.to_vec();
            wht_in_place_with_parallelism(&mut values, parallel)?;
            #[cfg(feature = "parallel")]
            if parallel {
                projected
                    .par_iter_mut()
                    .zip(values.par_iter())
                    .zip(alpha.par_iter())
                    .for_each(|((target, value), alpha_value)| {
                        *target += *value * alpha_value;
                    });
            } else {
                projected
                    .iter_mut()
                    .zip(values.iter())
                    .zip(alpha.iter())
                    .for_each(|((target, value), alpha_value)| {
                        *target += *value * alpha_value;
                    });
            }
            #[cfg(not(feature = "parallel"))]
            projected
                .iter_mut()
                .zip(values.iter())
                .zip(alpha.iter())
                .for_each(|((target, value), alpha_value)| {
                    *target += *value * alpha_value;
                });
        }
        wht_in_place_with_parallelism(projected, parallel)?;
        if self.systematic {
            #[cfg(feature = "parallel")]
            if parallel {
                projected
                    .par_iter_mut()
                    .zip(left[..self.message_len].par_iter())
                    .for_each(|(target, value)| *target += value);
            } else {
                projected
                    .iter_mut()
                    .zip(left[..self.message_len].iter())
                    .for_each(|(target, value)| *target += value);
            }
            #[cfg(not(feature = "parallel"))]
            projected
                .iter_mut()
                .zip(left[..self.message_len].iter())
                .for_each(|(target, value)| *target += value);
        }
        Ok(())
    }

    /// Computes the finite-length QA distance bound at the requested security.
    pub fn distance_bound(&self, security_bits: usize) -> Result<QaDistanceBound, Error> {
        qa_distance_bound::<F>(self.message_len, self.index, security_bits)
    }

    /// Computes the entropy-only QA relative-distance threshold.
    pub fn entropy_distance_bound(&self) -> Result<QaDistanceBound, Error> {
        qa_entropy_distance_bound::<F>(self.message_len, self.index)
    }

    /// Computes the QA distance after the requested RF extensions.
    pub fn distance_after_rf(
        &self,
        security_bits: usize,
        rf_layers: usize,
    ) -> Result<QaRfDistanceBound, Error> {
        let qa = self.distance_bound(security_bits)?;
        let relative_distance = rf_extended_relative_distance(
            qa.relative_distance,
            self.codeword_len()?,
            rf_layers,
            field_modulus_log2::<F>()?,
            security_bits,
        )?;
        Ok(QaRfDistanceBound {
            qa,
            relative_distance,
            rf_layers,
        })
    }

    /// Computes the QAFold row-query count after RF distance degradation.
    ///
    /// When the finite-length bound is vacuous at the constant-size bottom
    /// layer, querying every available row replaces the unavailable bound.
    pub fn num_queries(
        &self,
        security_bits: usize,
        rf_layers: usize,
        available_rows: usize,
    ) -> Result<usize, Error> {
        if available_rows == 0 {
            return Err(Error::EncodingError);
        }
        let bound = match self.distance_after_rf(security_bits, rf_layers) {
            Ok(bound) => bound,
            Err(_) => return Ok(available_rows),
        };
        Ok(
            queries_for_relative_distance(security_bits, bound.relative_distance)?
                .min(available_rows),
        )
    }

    /// Evaluates an MLE claim on the materialized QA generator.
    pub fn evaluate_generator_mle(&self, left_point: &[F], right_point: &[F]) -> Result<F, Error> {
        if left_point.len() != self.codeword_len()?.ilog2() as usize
            || right_point.len() != self.message_len.ilog2() as usize
        {
            return Err(Error::InvalidNumberOfVariables);
        }
        let left = tensor_weights(left_point);
        let right = tensor_weights(right_point);
        let projected = self.generator_right_projection(&right)?;
        Ok(left
            .iter()
            .zip(projected.iter())
            .map(|(left_value, projected_value)| *left_value * projected_value)
            .sum())
    }

    /// Reduces a prover-side generator claim to an MLE claim on `H_j`.
    pub fn reduce_prover(
        &self,
        claim: &EvalWithPointMat<F>,
    ) -> Result<QaGeneratorReduction<F>, Error> {
        let expected = self.evaluate_generator_mle(&claim.point.0, &claim.point.1)?;
        let mut reduction = reduce_generator_claim(self.message_len, self.index, claim)?;
        reduction.ok = expected == claim.value;
        Ok(reduction)
    }

    /// Reconstructs the same alpha-matrix claim without a generator witness.
    pub fn verify_as_subprotocol(
        message_len: usize,
        index: usize,
        claim: &EvalWithPointMat<F>,
    ) -> Result<QaGeneratorReduction<F>, Error> {
        reduce_generator_claim(message_len, index, claim)
    }
}

/// A geometric sequence of QA codes used by QAFold.
#[derive(Clone, Debug)]
pub struct QaFold<F: PrimeField> {
    codes: Vec<QaCode<F>>,
    rf_layers: usize,
}

/// Random-foldable source code derived from the preceding QA code.
#[derive(Clone, Debug)]
pub struct QaRandomFoldableCode<F: PrimeField> {
    target_level: usize,
    switch_ratio: usize,
    diagonals: Vec<Vec<F>>,
}

impl<F> QaFold<F>
where
    F: PrimeField + Send + Sync,
{
    /// Builds a QAFold code sequence and checks its rate schedule and geometry.
    ///
    /// Codes are ordered from smallest to largest message length, all with inverse rate two.
    pub fn new(codes: Vec<QaCode<F>>, switch_ratio: usize) -> Result<Self, Error> {
        Self::new_with_recursive_index(codes, switch_ratio, QAFOLD_RECURSIVE_INDEX)
    }

    /// Builds an explicit all-two or historical mixed-rate sequence.
    pub fn new_with_recursive_index(
        codes: Vec<QaCode<F>>, switch_ratio: usize, recursive_index: usize,
    ) -> Result<Self, Error> {
        if codes.is_empty() || !matches!(recursive_index, 2 | 4) {
            return Err(Error::EncodingError);
        }
        let rf_layers = rf_layers_for_switch(switch_ratio, false)?;
        for (level, code) in codes.iter().enumerate() {
            let expected_index = if codes.len() - level <= QAFOLD_RATE_TWO_LEVELS {
                QAFOLD_TOP_INDEX
            } else {
                recursive_index
            };
            if code.index != expected_index {
                return Err(Error::EncodingError);
            }
        }
        for pair in codes.windows(2) {
            if pair[0]
                .message_len
                .checked_mul(switch_ratio)
                .ok_or(Error::EncodingError)?
                != pair[1].message_len
            {
                return Err(Error::EncodingError);
            }
        }
        Ok(Self { codes, rf_layers })
    }

    /// Returns the QA code at one recursive level.
    pub fn code(&self, level: usize) -> Result<&QaCode<F>, Error> {
        self.codes.get(level).ok_or(Error::EncodingError)
    }

    /// Returns the number of recursive QA levels.
    pub fn levels(&self) -> usize {
        self.codes.len()
    }

    /// Returns the RF layer count used at every QAFold switch.
    pub fn rf_layers(&self) -> usize {
        self.rf_layers
    }

    /// Returns the RF-adjusted query count for one QA level.
    pub fn num_queries(
        &self,
        level: usize,
        security_bits: usize,
        available_rows: usize,
    ) -> Result<usize, Error> {
        self.code(level)?
            .num_queries(security_bits, self.rf_layers, available_rows)
    }
}

impl<F> QaRandomFoldableCode<F>
where
    F: PrimeField + Send + Sync,
{
    /// Samples `RF^log2(switch_ratio)(G_target)`.
    pub fn sample<R: RngCore>(
        target_level: usize,
        target: &QaCode<F>,
        switch_ratio: usize,
        rng: &mut R,
    ) -> Result<Self, Error> {
        let layers = rf_layers_for_switch(switch_ratio, false)?;
        let mut child_len = target.codeword_len()?;
        let mut diagonals = Vec::with_capacity(layers);
        for _ in 0..layers {
            diagonals.push(
                (0..child_len)
                    .map(|_| loop {
                        let value = F::rand(&mut *rng);
                        if value != F::zero() {
                            break value;
                        }
                    })
                    .collect(),
            );
            child_len = child_len.checked_mul(2).ok_or(Error::EncodingError)?;
        }
        Ok(Self {
            target_level,
            switch_ratio,
            diagonals,
        })
    }

    /// Returns the level of the QA generator underlying this derived code.
    pub fn target_level(&self) -> usize {
        self.target_level
    }

    /// Returns the source message length.
    pub fn message_len(&self, target: &QaCode<F>) -> Result<usize, Error> {
        target
            .message_len()
            .checked_mul(self.switch_ratio)
            .ok_or(Error::EncodingError)
    }

    /// Returns the derived codeword length.
    pub fn codeword_len(&self, target: &QaCode<F>) -> Result<usize, Error> {
        target
            .codeword_len()?
            .checked_mul(self.switch_ratio)
            .ok_or(Error::EncodingError)
    }

    /// Returns the number of RF layers.
    pub fn layers(&self) -> usize {
        self.diagonals.len()
    }

    /// Returns one RF diagonal by its one-based layer index.
    pub fn diagonal(&self, one_based_layer: usize) -> Result<&[F], Error> {
        self.diagonals
            .get(one_based_layer.checked_sub(1).ok_or(Error::EncodingError)?)
            .map(Vec::as_slice)
            .ok_or(Error::EncodingError)
    }

    /// Encodes one source message with the derived random-foldable code.
    pub fn encode(&self, target: &QaCode<F>, message: &[F]) -> Result<Vec<F>, Error> {
        let mut output = vec![F::zero(); self.codeword_len(target)?];
        self.encode_with_layers_into(target, message, self.layers(), &mut output, true)?;
        Ok(output)
    }

    /// Encodes directly into the caller's final codeword allocation.
    /// Independent source words are parallelized by the matrix caller.
    pub fn encode_into(
        &self,
        target: &QaCode<F>,
        message: &[F],
        output: &mut [F],
    ) -> Result<(), Error> {
        self.encode_with_layers_into(target, message, self.layers(), output, false)
    }

    /// Applies the generator obtained after a prefix of the RF layers.
    ///
    /// This is the right-projection operation needed when an MLE claim on the
    /// full derived generator is reduced one RF layer at a time.
    pub fn right_projection_with_layers(
        &self,
        target: &QaCode<F>,
        right: &[F],
        layers: usize,
    ) -> Result<Vec<F>, Error> {
        if layers > self.layers() {
            return Err(Error::EncodingError);
        }
        let scale = 1usize
            .checked_shl(layers as u32)
            .ok_or(Error::EncodingError)?;
        let output_len = target
            .codeword_len()?
            .checked_mul(scale)
            .ok_or(Error::EncodingError)?;
        let mut output = vec![F::zero(); output_len];
        self.encode_with_layers_into(target, right, layers, &mut output, true)?;
        Ok(output)
    }

    fn encode_with_layers_into(
        &self,
        target: &QaCode<F>,
        message: &[F],
        layers: usize,
        output: &mut [F],
        parallel_wht: bool,
    ) -> Result<(), Error> {
        if layers > self.layers() {
            return Err(Error::EncodingError);
        }
        let target_message_len = target.message_len();
        let target_codeword_len = target.codeword_len()?;
        let scale = 1usize
            .checked_shl(layers as u32)
            .ok_or(Error::EncodingError)?;
        let expected_message_len = target_message_len
            .checked_mul(scale)
            .ok_or(Error::EncodingError)?;
        let expected_output_len = target_codeword_len
            .checked_mul(scale)
            .ok_or(Error::EncodingError)?;
        if message.len() != expected_message_len || output.len() != expected_output_len {
            return Err(Error::EncodingError);
        }
        let encode_block = |(encoded_block, message_block): (&mut [F], &[F])| {
            encoded_block[..target_message_len].copy_from_slice(message_block);
            target.encode_in_place_with_parallelism(encoded_block, parallel_wht)
        };
        #[cfg(feature = "parallel")]
        if parallel_wht {
            output
                .par_chunks_mut(target_codeword_len)
                .zip(message.par_chunks(target_message_len))
                .try_for_each(encode_block)?;
        } else {
            output
                .chunks_mut(target_codeword_len)
                .zip(message.chunks(target_message_len))
                .try_for_each(encode_block)?;
        }
        #[cfg(not(feature = "parallel"))]
        output
            .chunks_mut(target_codeword_len)
            .zip(message.chunks(target_message_len))
            .try_for_each(encode_block)?;

        let mut child_len = target_codeword_len;
        for diagonal in self.diagonals.iter().take(layers) {
            if diagonal.len() != child_len {
                return Err(Error::EncodingError);
            }
            let group_len = child_len.checked_mul(2).ok_or(Error::EncodingError)?;
            let transform_group = |group: &mut [F]| {
                let (left, right) = group.split_at_mut(child_len);
                for index in 0..child_len {
                    let direct = left[index];
                    let twisted = diagonal[index] * right[index];
                    left[index] = direct + twisted;
                    right[index] = direct - twisted;
                }
            };
            #[cfg(feature = "parallel")]
            if parallel_wht {
                let parallel_inside = output.len() / group_len < rayon::current_num_threads();
                output.par_chunks_mut(group_len).for_each(|group| {
                    let (left, right) = group.split_at_mut(child_len);
                    if parallel_inside {
                        left.par_iter_mut()
                            .zip(right.par_iter_mut())
                            .zip(diagonal.par_iter())
                            .for_each(|((left, right), diagonal)| {
                                let direct = *left;
                                let twisted = *diagonal * *right;
                                *left = direct + twisted;
                                *right = direct - twisted;
                            });
                    } else {
                        for index in 0..child_len {
                            let direct = left[index];
                            let twisted = diagonal[index] * right[index];
                            left[index] = direct + twisted;
                            right[index] = direct - twisted;
                        }
                    }
                });
            } else {
                output.chunks_mut(group_len).for_each(transform_group);
            }
            #[cfg(not(feature = "parallel"))]
            output.chunks_mut(group_len).for_each(transform_group);
            child_len = group_len;
        }
        Ok(())
    }

    /// Projects a left vector through the derived generator.
    pub fn left_projection(&self, target: &QaCode<F>, left: &[F]) -> Result<Vec<F>, Error> {
        if left.len() != self.codeword_len(target)? {
            return Err(Error::EncodingError);
        }
        let target_codeword_len = target.codeword_len()?;
        let target_message_len = target.message_len();
        let mut folded = left.to_vec();
        for layer in (0..self.layers()).rev() {
            let child_len = target_codeword_len
                .checked_shl(layer as u32)
                .ok_or(Error::EncodingError)?;
            let group_len = child_len.checked_mul(2).ok_or(Error::EncodingError)?;
            let diagonal = self.diagonals.get(layer).ok_or(Error::EncodingError)?;
            if diagonal.len() != child_len || folded.len() % group_len != 0 {
                return Err(Error::EncodingError);
            }
            #[cfg(feature = "parallel")]
            {
                let parallel_inside = folded.len() / group_len < rayon::current_num_threads();
                folded.par_chunks_mut(group_len).for_each(|group| {
                    let (top, bottom) = group.split_at_mut(child_len);
                    if parallel_inside {
                        top.par_iter_mut()
                            .zip(bottom.par_iter_mut())
                            .zip(diagonal.par_iter())
                            .for_each(|((top, bottom), diagonal)| {
                                let top_value = *top;
                                let bottom_value = *bottom;
                                *top = top_value + bottom_value;
                                *bottom = (top_value - bottom_value) * diagonal;
                            });
                    } else {
                        top.iter_mut()
                            .zip(bottom.iter_mut())
                            .zip(diagonal.iter())
                            .for_each(|((top, bottom), diagonal)| {
                                let top_value = *top;
                                let bottom_value = *bottom;
                                *top = top_value + bottom_value;
                                *bottom = (top_value - bottom_value) * diagonal;
                            });
                    }
                });
            }
            #[cfg(not(feature = "parallel"))]
            folded.chunks_mut(group_len).for_each(|group| {
                let (top, bottom) = group.split_at_mut(child_len);
                top.iter_mut()
                    .zip(bottom.iter_mut())
                    .zip(diagonal.iter())
                    .for_each(|((top, bottom), diagonal)| {
                        let top_value = *top;
                        let bottom_value = *bottom;
                        *top = top_value + bottom_value;
                        *bottom = (top_value - bottom_value) * diagonal;
                    });
            });
        }

        let mut projected = vec![F::zero(); self.message_len(target)?];
        #[cfg(feature = "parallel")]
        projected
            .par_chunks_mut(target_message_len)
            .zip(folded.par_chunks(target_codeword_len))
            .try_for_each(|(output, block)| {
                target.generator_left_projection_serial_into(block, output)
            })?;
        #[cfg(not(feature = "parallel"))]
        projected
            .chunks_mut(target_message_len)
            .zip(folded.chunks(target_codeword_len))
            .try_for_each(|(output, block)| {
                target.generator_left_projection_serial_into(block, output)
            })?;
        Ok(projected)
    }
}

/// Applies the unnormalized Walsh--Hadamard transform in place.
pub fn wht_in_place<F: PrimeField + Send + Sync>(values: &mut [F]) -> Result<(), Error> {
    wht_in_place_with_parallelism(values, true)
}

fn wht_in_place_with_parallelism<F: PrimeField + Send + Sync>(
    values: &mut [F],
    parallel: bool,
) -> Result<(), Error> {
    if values.is_empty() || !values.len().is_power_of_two() {
        return Err(Error::EncodingError);
    }
    if !parallel {
        return wht_blocked_serial_in_place(values);
    }
    #[cfg(feature = "parallel")]
    return wht_blocked_parallel_in_place(values);
    #[cfg(not(feature = "parallel"))]
    wht_blocked_serial_in_place(values)
}

/// Copies a vector and immediately executes each tile's low WHT stages.
fn wht_copy_from_with_parallelism<F: PrimeField + Send + Sync>(
    values: &mut [F],
    source: &[F],
    parallel: bool,
) -> Result<(), Error> {
    if values.is_empty() || !values.len().is_power_of_two() || source.len() != values.len() {
        return Err(Error::EncodingError);
    }
    let transform_tile = |(target, source): (&mut [F], &[F])| {
        target.copy_from_slice(source);
        wht_tile_in_place(target);
    };
    #[cfg(feature = "parallel")]
    if parallel {
        values
            .par_chunks_mut(WHT_TILE)
            .zip(source.par_chunks(WHT_TILE))
            .for_each(transform_tile);
    } else {
        values
            .chunks_mut(WHT_TILE)
            .zip(source.chunks(WHT_TILE))
            .for_each(transform_tile);
    }
    #[cfg(not(feature = "parallel"))]
    values
        .chunks_mut(WHT_TILE)
        .zip(source.chunks(WHT_TILE))
        .for_each(transform_tile);
    wht_upper_stages_with_parallelism(values, parallel)
}

/// Multiplies two vectors and immediately executes each tile's low WHT stages.
fn wht_product_from_with_parallelism<F: PrimeField + Send + Sync>(
    values: &mut [F],
    left: &[F],
    right: &[F],
    parallel: bool,
) -> Result<(), Error> {
    if values.is_empty()
        || !values.len().is_power_of_two()
        || left.len() != values.len()
        || right.len() != values.len()
    {
        return Err(Error::EncodingError);
    }
    let transform_tile = |((target, left), right): ((&mut [F], &[F]), &[F])| {
        target
            .iter_mut()
            .zip(left)
            .zip(right)
            .for_each(|((target, left), right)| *target = *left * *right);
        wht_tile_in_place(target);
    };
    #[cfg(feature = "parallel")]
    if parallel {
        values
            .par_chunks_mut(WHT_TILE)
            .zip(left.par_chunks(WHT_TILE))
            .zip(right.par_chunks(WHT_TILE))
            .for_each(transform_tile);
    } else {
        values
            .chunks_mut(WHT_TILE)
            .zip(left.chunks(WHT_TILE))
            .zip(right.chunks(WHT_TILE))
            .for_each(transform_tile);
    }
    #[cfg(not(feature = "parallel"))]
    values
        .chunks_mut(WHT_TILE)
        .zip(left.chunks(WHT_TILE))
        .zip(right.chunks(WHT_TILE))
        .for_each(transform_tile);
    wht_upper_stages_with_parallelism(values, parallel)
}

/// Scales a vector and immediately executes each tile's low WHT stages.
fn wht_scale_in_place_with_parallelism<F: PrimeField + Send + Sync>(
    values: &mut [F],
    scales: &[F],
    parallel: bool,
) -> Result<(), Error> {
    if values.is_empty() || !values.len().is_power_of_two() || scales.len() != values.len() {
        return Err(Error::EncodingError);
    }
    let transform_tile = |(target, scales): (&mut [F], &[F])| {
        target
            .iter_mut()
            .zip(scales)
            .for_each(|(target, scale)| *target *= scale);
        wht_tile_in_place(target);
    };
    #[cfg(feature = "parallel")]
    if parallel {
        values
            .par_chunks_mut(WHT_TILE)
            .zip(scales.par_chunks(WHT_TILE))
            .for_each(transform_tile);
    } else {
        values
            .chunks_mut(WHT_TILE)
            .zip(scales.chunks(WHT_TILE))
            .for_each(transform_tile);
    }
    #[cfg(not(feature = "parallel"))]
    values
        .chunks_mut(WHT_TILE)
        .zip(scales.chunks(WHT_TILE))
        .for_each(transform_tile);
    wht_upper_stages_with_parallelism(values, parallel)
}

/// Copies a vector and computes one independent low-round WHT per worker group.
#[cfg(feature = "parallel")]
fn wht_copy_from_with_groups<F: PrimeField + Send + Sync>(
    values: &mut [F],
    source: &[F],
    groups: usize,
) -> Result<(), Error> {
    let group_len = checked_wht_group_len(values.len(), source.len(), groups)?;
    values
        .par_chunks_mut(group_len)
        .zip(source.par_chunks(group_len))
        .try_for_each(|(target, source)| {
            target.copy_from_slice(source);
            wht_blocked_serial_in_place(target)
        })?;
    wht_cross_group_stages_serial(values, group_len)
}

/// Multiplies two vectors and computes one independent low-round WHT per worker group.
#[cfg(feature = "parallel")]
fn wht_product_from_with_groups<F: PrimeField + Send + Sync>(
    values: &mut [F],
    left: &[F],
    right: &[F],
    groups: usize,
) -> Result<(), Error> {
    let group_len = checked_wht_group_len(values.len(), left.len(), groups)?;
    if right.len() != values.len() {
        return Err(Error::EncodingError);
    }
    values
        .par_chunks_mut(group_len)
        .zip(left.par_chunks(group_len))
        .zip(right.par_chunks(group_len))
        .try_for_each(|((target, left), right)| {
            target
                .iter_mut()
                .zip(left)
                .zip(right)
                .for_each(|((target, left), right)| *target = *left * *right);
            wht_blocked_serial_in_place(target)
        })?;
    wht_cross_group_stages_serial(values, group_len)
}

/// Scales a vector and computes one independent low-round WHT per worker group.
#[cfg(feature = "parallel")]
fn wht_scale_in_place_with_groups<F: PrimeField + Send + Sync>(
    values: &mut [F],
    scales: &[F],
    groups: usize,
) -> Result<(), Error> {
    let group_len = checked_wht_group_len(values.len(), scales.len(), groups)?;
    values
        .par_chunks_mut(group_len)
        .zip(scales.par_chunks(group_len))
        .try_for_each(|(target, scales)| {
            target
                .iter_mut()
                .zip(scales)
                .for_each(|(target, scale)| *target *= scale);
            wht_blocked_serial_in_place(target)
        })?;
    wht_cross_group_stages_serial(values, group_len)
}

/// Validates a power-of-two grouping and returns the per-group WHT length.
#[cfg(feature = "parallel")]
fn checked_wht_group_len(
    values_len: usize,
    source_len: usize,
    groups: usize,
) -> Result<usize, Error> {
    if values_len == 0
        || !values_len.is_power_of_two()
        || source_len != values_len
        || groups <= 1
        || !groups.is_power_of_two()
        || groups > values_len
    {
        return Err(Error::EncodingError);
    }
    Ok(values_len / groups)
}

/// Completes the few WHT stages that combine independently transformed groups.
#[cfg(feature = "parallel")]
fn wht_cross_group_stages_serial<F: PrimeField + Send + Sync>(
    values: &mut [F],
    mut half: usize,
) -> Result<(), Error> {
    while half < values.len() {
        let block_len = half.checked_mul(2).ok_or(Error::EncodingError)?;
        values
            .chunks_mut(block_len)
            .for_each(|block| wht_butterfly_block(block, half));
        half = block_len;
    }
    Ok(())
}

/// Runs a blocked serial WHT for an outer-parallel encoder.
fn wht_blocked_serial_in_place<F: PrimeField + Send + Sync>(values: &mut [F]) -> Result<(), Error> {
    if values.is_empty() || !values.len().is_power_of_two() {
        return Err(Error::EncodingError);
    }
    for tile in values.chunks_mut(WHT_TILE) {
        wht_tile_in_place(tile);
    }
    wht_upper_stages_with_parallelism(values, false)
}

const WHT_TILE: usize = 1 << 12;

/// Minimum number of elements assigned to one nested WHT worker group.
const WHT_PARALLEL_GROUP_MIN: usize = 1 << 18;

/// Runs all WHT stages contained in one cache-sized tile.
fn wht_tile_in_place<F: PrimeField>(values: &mut [F]) {
    let mut half = 1usize;
    while half < values.len() {
        let block_len = half * 2;
        values
            .chunks_mut(block_len)
            .for_each(|block| wht_butterfly_block(block, half));
        half = block_len;
    }
}

/// Applies one WHT stage to a complete butterfly block.
fn wht_butterfly_block<F: PrimeField>(block: &mut [F], half: usize) {
    let (left, right) = block.split_at_mut(half);
    left.iter_mut()
        .zip(right.iter_mut())
        .for_each(|(left, right)| {
            let left_value = *left;
            let right_value = *right;
            *left = left_value + right_value;
            *right = left_value - right_value;
        });
}

/// Executes the WHT stages that cross cache-tile boundaries.
fn wht_upper_stages_with_parallelism<F: PrimeField + Send + Sync>(
    values: &mut [F],
    parallel: bool,
) -> Result<(), Error> {
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    let mut half = WHT_TILE;
    while half < values.len() {
        let block_len = half.checked_mul(2).ok_or(Error::EncodingError)?;
        #[cfg(feature = "parallel")]
        if parallel {
            let parallel_inside = values.len() / block_len < rayon::current_num_threads();
            values.par_chunks_mut(block_len).for_each(|block| {
                if parallel_inside {
                    let (left, right) = block.split_at_mut(half);
                    left.par_iter_mut()
                        .zip(right.par_iter_mut())
                        .for_each(|(left, right)| {
                            let left_value = *left;
                            let right_value = *right;
                            *left = left_value + right_value;
                            *right = left_value - right_value;
                        });
                } else {
                    wht_butterfly_block(block, half);
                }
            });
        } else {
            values
                .chunks_mut(block_len)
                .for_each(|block| wht_butterfly_block(block, half));
        }
        #[cfg(not(feature = "parallel"))]
        values
            .chunks_mut(block_len)
            .for_each(|block| wht_butterfly_block(block, half));
        half = block_len;
    }
    Ok(())
}

/// Runs a tile-blocked WHT while retaining parallelism in the final stages.
#[cfg(feature = "parallel")]
fn wht_blocked_parallel_in_place<F: PrimeField + Send + Sync>(
    values: &mut [F],
) -> Result<(), Error> {
    if values.len() <= WHT_TILE {
        wht_tile_in_place(values);
        return Ok(());
    }
    values.par_chunks_mut(WHT_TILE).for_each(wht_tile_in_place);
    wht_upper_stages_with_parallelism(values, true)
}

/// Solves the finite-length QA distance inequality and failure bound.
pub fn qa_distance_bound<F: PrimeField>(
    message_len: usize,
    index: usize,
    security_bits: usize,
) -> Result<QaDistanceBound, Error> {
    qa_distance_bound_with_modulus_log2(
        message_len,
        index,
        security_bits,
        field_modulus_log2::<F>()?,
    )
}

/// Solves the entropy condition in the finite-length QA distance theorem.
///
/// This does not impose a target failure probability for sampling the random
/// QA code. Callers must report that construction bound separately from the
/// online query soundness parameter.
pub fn qa_entropy_distance_bound<F: PrimeField>(
    message_len: usize,
    index: usize,
) -> Result<QaDistanceBound, Error> {
    qa_entropy_distance_bound_with_modulus_log2(message_len, index, field_modulus_log2::<F>()?)
}

/// Solves the entropy condition for an explicit base-field size.
pub fn qa_entropy_distance_bound_with_modulus_log2(
    message_len: usize,
    index: usize,
    modulus_log2: f64,
) -> Result<QaDistanceBound, Error> {
    if message_len == 0
        || !message_len.is_power_of_two()
        || index <= 1
        || !index.is_power_of_two()
        || !modulus_log2.is_finite()
        || modulus_log2 <= 0.0
    {
        return Err(Error::EncodingError);
    }
    let ln_p = modulus_log2 * core::f64::consts::LN_2;
    let upper = 1.0 - 1.0 / index as f64;
    let smallest = f64::EPSILON;
    if qa_epsilon_at(message_len, index, smallest, ln_p).is_none() {
        return Err(Error::InvalidParameters(
            "the QA entropy condition has no positive distance".into(),
        ));
    }

    let mut lower = smallest;
    let mut upper_bracket = upper;
    if qa_epsilon_at(message_len, index, upper, ln_p).is_some() {
        lower = upper;
    } else {
        for _ in 0..96 {
            let middle = (lower + upper_bracket) * 0.5;
            if qa_epsilon_at(message_len, index, middle, ln_p).is_some() {
                lower = middle;
            } else {
                upper_bracket = middle;
            }
        }
    }

    let relative_distance = lower * (1.0 - 1e-12);
    let (epsilon, log_failure) =
        qa_bound_at(message_len, index, relative_distance, ln_p).ok_or(Error::EncodingError)?;
    Ok(QaDistanceBound {
        relative_distance,
        epsilon,
        log2_failure_probability: log_failure / core::f64::consts::LN_2,
    })
}

/// Solves the finite-length QA distance bound for an explicit base-field size.
pub fn qa_distance_bound_with_modulus_log2(
    message_len: usize,
    index: usize,
    security_bits: usize,
    modulus_log2: f64,
) -> Result<QaDistanceBound, Error> {
    if message_len == 0
        || !message_len.is_power_of_two()
        || index <= 1
        || !index.is_power_of_two()
        || security_bits == 0
        || !modulus_log2.is_finite()
        || modulus_log2 <= 0.0
    {
        return Err(Error::EncodingError);
    }
    let ln_p = modulus_log2 * core::f64::consts::LN_2;
    let upper = 1.0 - 1.0 / index as f64;
    let target_log_failure = -(security_bits as f64) * core::f64::consts::LN_2;
    let valid = |distance: f64| {
        qa_bound_at(message_len, index, distance, ln_p)
            .filter(|(_, log_failure)| *log_failure <= target_log_failure)
    };

    let scan_steps = 4096usize;
    let mut lower = 0.0f64;
    let mut upper_bracket = upper;
    for step in 1..=scan_steps {
        let candidate = upper * step as f64 / scan_steps as f64;
        if valid(candidate).is_some() {
            lower = candidate;
        } else if candidate > lower {
            upper_bracket = candidate;
            break;
        }
    }
    if lower == 0.0 {
        return Err(Error::InvalidParameters(
            "the QA distance bound does not meet the requested security".into(),
        ));
    }
    for _ in 0..96 {
        let middle = (lower + upper_bracket) * 0.5;
        if valid(middle).is_some() {
            lower = middle;
        } else {
            upper_bracket = middle;
        }
    }
    let relative_distance = lower * (1.0 - 1e-12);
    let (epsilon, log_failure) =
        qa_bound_at(message_len, index, relative_distance, ln_p).ok_or(Error::EncodingError)?;
    Ok(QaDistanceBound {
        relative_distance,
        epsilon,
        log2_failure_probability: log_failure / core::f64::consts::LN_2,
    })
}

fn reduce_generator_claim<F: PrimeField>(
    message_len: usize,
    index: usize,
    claim: &EvalWithPointMat<F>,
) -> Result<QaGeneratorReduction<F>, Error> {
    if message_len == 0
        || !message_len.is_power_of_two()
        || index <= 1
        || !index.is_power_of_two()
        || claim.point.0.len() != message_len.ilog2() as usize + index.ilog2() as usize
        || claim.point.1.len() != message_len.ilog2() as usize
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let block_variables = index.ilog2() as usize;
    let (block_point, left_message_point) = claim.point.0.split_at(block_variables);
    let (left_normalization, transformed_left) = transform_wht_tensor_point(left_message_point)?;
    let (right_normalization, transformed_right) = transform_wht_tensor_point(&claim.point.1)?;
    let (merge_normalization, merged_point) =
        merge_tensor_points(&transformed_left, &transformed_right)?;
    let normalization = left_normalization * right_normalization * merge_normalization;
    let inverse_normalization = normalization.inverse().ok_or(Error::InvalidCommitment)?;
    Ok(QaGeneratorReduction {
        ok: true,
        normalization,
        alpha_claim: EvalWithPointMat {
            value: claim.value * inverse_normalization,
            point: (merged_point, block_point.to_vec()),
        },
    })
}

fn transform_wht_tensor_point<F: PrimeField>(point: &[F]) -> Result<(F, Vec<F>), Error> {
    let one = F::one();
    let mut normalization = F::one();
    let mut transformed = Vec::with_capacity(point.len());
    for value in point {
        let denominator = one + value;
        let inverse = denominator.inverse().ok_or(Error::InvalidCommitment)?;
        normalization *= denominator;
        transformed.push((one - value) * inverse);
    }
    Ok((normalization, transformed))
}

fn merge_tensor_points<F: PrimeField>(left: &[F], right: &[F]) -> Result<(F, Vec<F>), Error> {
    if left.len() != right.len() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut merged = Vec::with_capacity(left.len());
    for (left_value, right_value) in left.iter().zip(right.iter()) {
        merged.push(*left_value * right_value);
    }
    Ok((F::one(), merged))
}

fn tensor_weights<F: PrimeField>(point: &[F]) -> Vec<F> {
    let mut weights = vec![F::one()];
    for challenge in point {
        let old_len = weights.len();
        let mut next = Vec::with_capacity(old_len * 2);
        for weight in weights {
            next.push(weight);
            next.push(weight * challenge);
        }
        weights = next;
    }
    weights
}

fn qa_bound_at(message_len: usize, index: usize, distance: f64, ln_p: f64) -> Option<(f64, f64)> {
    let epsilon = qa_epsilon_at(message_len, index, distance, ln_p)?;
    let ln_p_minus_one = ln_p + (-(-ln_p).exp()).ln_1p();
    let denominator_log = log_one_minus_exp(-(index as f64) * epsilon * ln_p)? + ln_p_minus_one;
    let first_collision = index as f64 * (index - 1) as f64 * message_len as f64 / 2.0;
    let first_collision_log = first_collision.ln() - 2.0 * ln_p;
    let first_exponent =
        ((index - 1) as f64 / (index as f64 * distance)).ceil() * index as f64 * epsilon;
    let first_tail_log = -first_exponent * ln_p - denominator_log;
    let first_failure_log = log_add_exp(first_collision_log, first_tail_log);

    let second_collision_log = (index as f64 * message_len as f64).ln() - ln_p;
    let second_exponent = (1.0 / distance).ceil() * index as f64 * epsilon;
    let second_tail_log = -second_exponent * ln_p - denominator_log;
    let second_failure_log = log_add_exp(second_collision_log, second_tail_log);
    Some((epsilon, first_failure_log.min(second_failure_log)))
}

fn qa_epsilon_at(message_len: usize, index: usize, distance: f64, ln_p: f64) -> Option<f64> {
    if message_len == 0 || index <= 1 || !(distance > 0.0 && distance < 1.0) || !(ln_p > 0.0) {
        return None;
    }
    let ln_p_minus_one = ln_p + (-(-ln_p).exp()).ln_1p();
    let g = 1.0 - distance * ln_p_minus_one / ln_p
        + distance * distance.ln() / ln_p
        + (1.0 - distance) * (1.0 - distance).ln() / ln_p;
    let epsilon = g - (1.0 + (message_len as f64).ln() / ln_p) / index as f64;
    (epsilon > 0.0).then_some(epsilon)
}

fn log_one_minus_exp(non_positive: f64) -> Option<f64> {
    if non_positive >= 0.0 {
        return None;
    }
    if non_positive < -core::f64::consts::LN_2 {
        Some((-non_positive.exp()).ln_1p())
    } else {
        Some((-non_positive.exp_m1()).ln())
    }
}

fn log_add_exp(left: f64, right: f64) -> f64 {
    let maximum = left.max(right);
    maximum + ((left - maximum).exp() + (right - maximum).exp()).ln()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{
        fields::{Fp128, MontBackend, MontConfig},
        Field,
    };
    use ark_std::{rand::SeedableRng, test_rng, UniformRand};
    use mat::utils::linear;

    #[derive(MontConfig)]
    #[modulus = "170141183460469231731687303715884105727"]
    #[generator = "7"]
    struct Mersenne127Config;

    type Fr = Fp128<MontBackend<Mersenne127Config, 2>>;

    fn test_code(message_len: usize) -> QaCode<Fr> {
        QaCode::sample_systematic(message_len, 2, &mut test_rng()).unwrap()
    }

    #[test]
    fn wht_is_self_inverse_up_to_length() {
        let original = (0..16)
            .map(|value| Fr::from(value as u64 + 1))
            .collect::<Vec<_>>();
        let mut transformed = original.clone();
        wht_in_place(&mut transformed).unwrap();
        wht_in_place(&mut transformed).unwrap();
        let inverse_len = Fr::from(original.len() as u64).inverse().unwrap();
        transformed
            .iter_mut()
            .for_each(|value| *value *= inverse_len);
        assert_eq!(transformed, original);
    }

    #[test]
    fn serial_qa_base_encoding_matches_parallel_default() {
        for (message_len, index) in [(1, 2), (16, 4), (32768, 2)] {
            let code =
                QaCode::<Fr>::sample_systematic(message_len, index, &mut test_rng()).unwrap();
            let message = (0..message_len)
                .map(|i| Fr::from((i as u64 + 3).pow(3)))
                .collect::<Vec<_>>();
            let expected = code.encode(&message).unwrap();
            let mut actual = vec![Fr::from(0u64); code.codeword_len().unwrap()];
            actual[..message_len].copy_from_slice(&message);
            code.encode_in_place_serial(&mut actual).unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn grouped_column_encoding_matches_serial_encoding() {
        for index in [2, 4] {
            let message_len = 8192;
            let code =
                QaCode::<Fr>::sample_systematic(message_len, index, &mut test_rng()).unwrap();
            let message = (0..message_len)
                .map(|row| Fr::from((row as u64 + 11).pow(3)))
                .collect::<Vec<_>>();
            let mut expected = vec![Fr::from(0u64); code.codeword_len().unwrap()];
            expected[..message_len].copy_from_slice(&message);
            code.encode_in_place_serial(&mut expected).unwrap();
            let mut actual = vec![Fr::from(0u64); code.codeword_len().unwrap()];
            actual[..message_len].copy_from_slice(&message);
            code.encode_systematic_in_place_with_groups(&mut actual, 2)
                .unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn systematic_first_block_equals_the_message() {
        let code = test_code(16);
        let message = (0..16)
            .map(|value| Fr::from(value as u64 + 2))
            .collect::<Vec<_>>();
        let encoded = code.encode(&message).unwrap();
        assert_eq!(&encoded[..message.len()], message.as_slice());
    }

    #[test]
    fn fast_generator_projections_match_direct_products() {
        let code = test_code(8);
        let right = (0..8)
            .map(|value| Fr::from(value as u64 + 3))
            .collect::<Vec<_>>();
        let encoded = code.generator_right_projection(&right).unwrap();
        let left = (0..encoded.len())
            .map(|value| Fr::from(value as u64 + 5))
            .collect::<Vec<_>>();
        let projected = code.generator_left_projection(&left).unwrap();
        let direct = (0..right.len())
            .map(|column| {
                let mut basis = vec![Fr::from(0u64); right.len()];
                basis[column] = Fr::from(1u64);
                let generator_column = code.encode(&basis).unwrap();
                generator_column
                    .iter()
                    .zip(left.iter())
                    .map(|(value, weight)| *value * weight)
                    .sum::<Fr>()
            })
            .collect::<Vec<_>>();
        assert_eq!(projected, direct);
    }

    #[test]
    fn random_foldable_projection_matches_encoding_inner_product() {
        let target = test_code(4);
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(19);
        let derived = QaRandomFoldableCode::sample(0, &target, 16, &mut rng).unwrap();
        let message = (0..derived.message_len(&target).unwrap())
            .map(|value| Fr::from(value as u64 + 2))
            .collect::<Vec<_>>();
        let encoded = derived.encode(&target, &message).unwrap();
        let left = (0..encoded.len())
            .map(|value| Fr::from(value as u64 + 7))
            .collect::<Vec<_>>();
        let projected = derived.left_projection(&target, &left).unwrap();
        assert_eq!(projected.len(), message.len());
        assert_eq!(
            linear::inner_product_slice(&left, &encoded),
            linear::inner_product_slice(&projected, &message)
        );
    }

    #[test]
    fn generator_mle_reduces_to_the_fixed_alpha_matrix() {
        let code = test_code(8);
        let left_point = (0..4)
            .map(|value| Fr::from(value as u64 + 2))
            .collect::<Vec<_>>();
        let right_point = (0..3)
            .map(|value| Fr::from(value as u64 + 7))
            .collect::<Vec<_>>();
        let value = code
            .evaluate_generator_mle(&left_point, &right_point)
            .unwrap();
        let claim = EvalWithPointMat {
            value,
            point: (left_point, right_point),
        };
        let prover = code.reduce_prover(&claim).unwrap();
        let verifier = QaCode::<Fr>::verify_as_subprotocol(8, 2, &claim).unwrap();
        assert!(prover.ok);
        assert_eq!(prover.normalization, verifier.normalization);
        assert_eq!(prover.alpha_claim.value, verifier.alpha_claim.value);
        assert_eq!(prover.alpha_claim.point, verifier.alpha_claim.point);
        let row_weights = tensor_weights(&prover.alpha_claim.point.0);
        let column_weights = tensor_weights(&prover.alpha_claim.point.1);
        let alpha_value = code
            .fixed_h()
            .data
            .iter()
            .zip(column_weights)
            .map(|(column, column_weight)| {
                column_weight
                    * column
                        .iter()
                        .zip(&row_weights)
                        .map(|(value, row_weight)| *value * *row_weight)
                        .sum::<Fr>()
            })
            .sum::<Fr>();
        assert_eq!(alpha_value, prover.alpha_claim.value);
    }

    #[test]
    fn sequence_defaults_to_all_two_and_preserves_explicit_mixed() {
        let mut rng = test_rng();
        let codes = [(4usize, 2usize), (16, 2), (64, 2), (256, 2)]
            .into_iter()
            .map(|(message_len, index)| {
                QaCode::<Fr>::sample_systematic(message_len, index, &mut rng)
            })
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let sequence = QaFold::new(codes, 4).unwrap();
        let mixed = [(4usize, 4usize), (16, 4), (64, 2), (256, 2)]
            .into_iter()
            .map(|(length, index)| QaCode::<Fr>::sample_systematic(length, index, &mut rng).unwrap())
            .collect::<Vec<_>>();
        assert!(QaFold::new(mixed.clone(), 4).is_err());
        assert!(QaFold::new_with_recursive_index(mixed, 4, 4).is_ok());
        assert_eq!(
            sequence.codes.iter().map(QaCode::index).collect::<Vec<_>>(),
            vec![2, 2, 2, 2]
        );

        let invalid = [(4usize, 4usize), (16, 4), (64, 4), (256, 2)]
            .into_iter()
            .map(|(message_len, index)| {
                QaCode::<Fr>::sample_systematic(message_len, index, &mut rng)
            })
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert!(QaFold::new(invalid, 4).is_err());
    }

    #[test]
    fn qa_distance_controls_each_level_query_count() {
        let code = test_code(1 << 10);
        let bound = code.distance_bound(100).unwrap();
        assert!(bound.relative_distance > 0.4);
        assert!(bound.relative_distance < 0.5);
        assert!(bound.log2_failure_probability <= -100.0);
        let rf_bound = code.distance_after_rf(100, 2).unwrap();
        assert!(rf_bound.relative_distance < bound.relative_distance);
        let available_rows = code.codeword_len().unwrap() * 4;
        let queries = code.num_queries(100, 2, available_rows).unwrap();
        assert_eq!(
            queries,
            queries_for_relative_distance(100, rf_bound.relative_distance).unwrap()
        );
        assert_eq!(queries, 445);
    }

    #[test]
    fn qa_distance_matches_the_mersenne127_reference_size() {
        let bound = qa_distance_bound::<Fr>(1 << 20, 2, 100).unwrap();
        assert!(bound.relative_distance > 0.413);
        assert!(bound.relative_distance < 0.414);
        assert_eq!(
            queries_for_relative_distance(100, bound.relative_distance).unwrap(),
            468
        );
        let codeword_len = (1 << 20) * 2;
        let after_rf = rf_extended_relative_distance(
            bound.relative_distance,
            codeword_len,
            2,
            field_modulus_log2::<Fr>().unwrap(),
            100,
        )
        .unwrap();
        assert!(after_rf > 0.394);
        assert!(after_rf < 0.395);
        assert_eq!(queries_for_relative_distance(100, after_rf).unwrap(), 492);
    }

    #[test]
    fn rate_four_recursive_distance_matches_the_mersenne127_reference_size() {
        let bound = qa_distance_bound::<Fr>(1 << 18, 4, 100).unwrap();
        assert!(bound.relative_distance > 0.707_703_389);
        assert!(bound.relative_distance < 0.707_703_391);
        assert!(bound.log2_failure_probability <= -100.0);
        assert_eq!(
            queries_for_relative_distance(100, bound.relative_distance).unwrap(),
            258
        );

        let codeword_len = (1 << 18) * 4;
        let after_rf = rf_extended_relative_distance(
            bound.relative_distance,
            codeword_len,
            6,
            field_modulus_log2::<Fr>().unwrap(),
            100,
        )
        .unwrap();
        assert!(after_rf > 0.664_342_903);
        assert!(after_rf < 0.664_342_905);
        assert_eq!(queries_for_relative_distance(100, after_rf).unwrap(), 277);
    }

    #[test]
    fn qa_entropy_distance_matches_mersenne31_reference_sizes() {
        let modulus_log2 = ((1u64 << 31) - 1) as f64;
        let modulus_log2 = modulus_log2.log2();

        let top = qa_entropy_distance_bound_with_modulus_log2(1 << 22, 2, modulus_log2).unwrap();
        assert!(top.relative_distance > 0.127_409_938);
        assert!(top.relative_distance < 0.127_409_940);
        assert!(top.epsilon > 0.0);
        assert!(top.log2_failure_probability > 0.0);

        let smaller =
            qa_entropy_distance_bound_with_modulus_log2(1 << 20, 2, modulus_log2).unwrap();
        assert!(smaller.relative_distance > 0.157_176_997);
        assert!(smaller.relative_distance < 0.157_176_999);

        assert!(qa_distance_bound_with_modulus_log2(1 << 22, 2, 100, modulus_log2).is_err());
        let certified_30 =
            qa_distance_bound_with_modulus_log2(1 << 22, 2, 30, modulus_log2).unwrap();
        assert!(certified_30.relative_distance > 0.123_107_058);
        assert!(certified_30.relative_distance < 0.123_107_060);
        assert!(certified_30.log2_failure_probability <= -30.0);
    }

    #[test]
    fn parallel_column_encoding_matches_scalar_encoding() {
        let code = test_code(16);
        let messages = DenseMatFieldCM::from_data(
            (0..8)
                .map(|column| {
                    (0..16)
                        .map(|row| Fr::from((column * 16 + row + 1) as u64))
                        .collect::<Vec<_>>()
                })
                .collect(),
        );
        let encoded = code.encode_columns(&messages).unwrap();
        for (message, encoded_column) in messages.data.iter().zip(encoded.data.iter()) {
            assert_eq!(code.encode(message).unwrap(), *encoded_column);
        }
    }

    #[test]
    fn blocked_wht_matches_reference_and_involution() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0xb10c128);
        for log_len in [0, 1, 6, 11, 12, 13, 16] {
            let len = 1usize << log_len;
            for pattern in 0..4 {
                let input = (0..len)
                    .map(|row| match pattern {
                        0 => Fr::from(0u64),
                        1 => -Fr::from(1u64),
                        2 if row % 2 == 0 => Fr::from(1u64),
                        2 => -Fr::from(1u64),
                        _ => Fr::rand(&mut rng),
                    })
                    .collect::<Vec<_>>();
                let mut expected = input.clone();
                wht_in_place(&mut expected).unwrap();
                let mut actual = input.clone();
                wht_in_place_with_parallelism(&mut actual, false).unwrap();
                assert_eq!(actual, expected);
                wht_in_place_with_parallelism(&mut actual, false).unwrap();
                let scale = Fr::from(len as u64);
                assert!(actual.iter().zip(&input).all(|(a, b)| *a == *b * scale));
            }
        }
    }

    #[test]
    fn blocked_wht_rejects_invalid_lengths_without_mutation() {
        for len in [0, 3, 4095, 4097] {
            let mut values = vec![Fr::from(1u64); len];
            let original = values.clone();
            assert!(matches!(
                wht_in_place_with_parallelism(&mut values, false),
                Err(Error::EncodingError)
            ));
            assert_eq!(values, original);
        }
    }

    #[test]
    fn blocked_wht_encoders_preserve_nonsystematic_words() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0xb10c129);
        for len in [1, 64, 4096, 8192] {
            for index in [2, 4] {
                let coefficients = (0..index)
                    .map(|block| {
                        (0..len)
                            .map(|row| match (block, row) {
                                (0, 0) => Fr::from(2u64),
                                (0, 1) => Fr::from(1u64),
                                (0, _) => Fr::from(0u64),
                                _ => Fr::rand(&mut rng),
                            })
                            .collect()
                    })
                    .collect();
                let code = QaCode::<Fr>::from_group_algebra(coefficients).unwrap();
                let inverse_len = Fr::from(len as u64).inverse().unwrap();
                assert!(code.fixed_h().data[0]
                    .iter()
                    .any(|alpha| *alpha != inverse_len));
                let message = (0..len).map(|_| Fr::rand(&mut rng)).collect::<Vec<_>>();
                // The public encoder and projection retain the original parallel WHT.
                let expected = code.encode(&message).unwrap();
                let mut actual = vec![Fr::from(0u64); len * index];
                actual[..len].copy_from_slice(&message);
                code.encode_in_place_serial(&mut actual).unwrap();
                assert_eq!(actual, expected);
                assert_eq!(code.generator_right_projection(&message).unwrap(), expected);
                let opposite = message.iter().map(|value| -*value).collect::<Vec<_>>();
                let matrix = DenseMatFieldCM::from_data(vec![message, opposite.clone()]);
                let encoded = code.encode_columns(&matrix).unwrap();
                assert_eq!(encoded.data[0], expected);
                assert_eq!(encoded.data[1], code.encode(&opposite).unwrap());
            }
        }
    }

    #[test]
    fn blocked_wht_derived_batch_matches_standalone_projection() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0xb10c130);
        for index in [2, 4] {
            let target = QaCode::<Fr>::sample_systematic(4096, index, &mut rng).unwrap();
            let source = QaRandomFoldableCode::sample(0, &target, 4, &mut rng).unwrap();
            let message = (0..source.message_len(&target).unwrap())
                .map(|_| Fr::rand(&mut rng))
                .collect::<Vec<_>>();
            let expected = source.encode(&target, &message).unwrap();
            let mut actual = vec![Fr::from(0u64); source.codeword_len(&target).unwrap()];
            source.encode_into(&target, &message, &mut actual).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(
                source
                    .right_projection_with_layers(&target, &message, source.layers())
                    .unwrap(),
                expected
            );
            assert_eq!(
                source
                    .right_projection_with_layers(&target, &message[..4096], 0)
                    .unwrap(),
                target.encode(&message[..4096]).unwrap()
            );
        }
    }
}
