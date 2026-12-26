//! Non-accumulated short-field QAFold PCS: opening and Decide merged per level.
//!
//! This module is a child of `qafold_short_pc` and exposes
//! [`ShortQaNonaccPC`], a self-contained PCS facade with the usual
//! `setup` / `commit_owned` / `open` / `verify` entry points.
//!
//! Instead of finishing the recursive opening first and discharging its
//! deferred generator claims in a separate Decide pass, every recursion level
//! folds the witness carry and the setup-committed generator arithmetization
//! `H_j` together with one column-compression challenge. The witness fold
//! produced by the top opening round becomes the first Decide-style carry, so
//! the whole proof runs one commitment chain: per level there is exactly one
//! dynamic carry commitment, one row-sampling pass over the setup and carry
//! codewords, and one code switch that immediately hands the next generator
//! claim to the next level.
//!
//! Direct-interleaved setups retain the plain lower-QA carry encoding.
//! RF setups instead commit the first folded witness directly under the
//! setup-selected random-foldable generator. Both encodings bind that root
//! before the top opening queries and discharge its witness claim in the
//! first merged round.

use super::*;

use super::decide::{
    prove_multi_eval, verify_base_t_claims, verify_multi_eval, ShortEvalWithPoint, ShortQaRfcTClaim,
};
use super::decide_carry::{
    commit_short_derived_carry, fold_short_direct_interleaved_witness,
    into_short_derived_carry_rows, prove_short_decide_iota, prove_short_qa_code_switch_carry,
    prove_short_qa_direct_code_switch_carry, verify_short_decide_iota,
    verify_short_qa_code_switch_carry, verify_short_qa_direct_code_switch_carry,
    ShortQaDerivedCarryCache,
};
use super::decide_protocol::{prepare_short_decide_eval_claims, short_setup_message_columns};
use super::decide_wire::ShortQaDecideRound;
use super::setup::open_short_setup_rows;
use crate::qafold_short::ShortQaMatrixClaim;
use ark_std::rand::RngCore;

const NONACC_DOMAIN: &[u8] = b"qafold-short/nonacc/v4-blake3";
const NONACC_PROOF_MAGIC: &[u8; 8] = b"QFSNACC4";
const NONACC_NEXT_CARRY_DOMAIN: &[u8] = b"qafold-short/nonacc-next-carry/v2";
const NONACC_ROW_SELECTION_LABEL: &[u8] = b"nonacc-row-selection";
const OPTION_NONE: u8 = 0;
const OPTION_SOME: u8 = 1;

/// Public parameters for the merged non-accumulated short QAFold PCS.
pub type ShortQaNonaccParameters<B> = ShortQaFoldParameters<B>;
/// Setup commitments reused by the merged non-accumulated short QAFold PCS.
pub type ShortQaNonaccSetupCommitments<B> = ShortQaFoldSetupCommitments<B>;
/// Commitment to one short-field witness under the merged PCS.
pub type ShortQaNonaccCommitment = ShortQaFoldCommitment;
/// Prover cache retained after a merged-PCS commitment.
pub type ShortQaNonaccCommitmentCache<B> = ShortQaFoldCommitmentCache<B>;

/// Self-contained short-prime-field QAFold PCS with opening and Decide merged.
///
/// External callers should use this type's `setup` / `commit_owned` / `open` /
/// `verify` methods. The underlying [`ShortQaFoldPC`] opening-then-Decide
/// pipeline is unchanged and remains available separately.
pub struct ShortQaNonaccPC<B: ShortBaseField> {
    inner: ShortQaFoldPC<B>,
}

impl<B: ShortBaseField> ShortQaNonaccPC<B> {
    /// Constructs a merged PCS for a fixed witness shape.
    ///
    /// Parameters match [`ShortQaFoldPC::new`], including the field-selected
    /// direct-interleaved or random-foldable setup policy.
    pub fn new(
        n_witness: usize,
        extension_columns: usize,
        index: usize,
        security_bits: usize,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: ShortQaFoldPC::new(n_witness, extension_columns, index, security_bits)?,
        })
    }

    /// Constructs a merged PCS with an explicit all-two or historical mixed schedule.
    pub fn new_with_recursive_index(
        n_witness: usize,
        extension_columns: usize,
        index: usize,
        recursive_index: usize,
        security_bits: usize,
    ) -> Result<Self, Error> {
        Ok(Self {
            inner: ShortQaFoldPC::new_with_recursive_index(
                n_witness, extension_columns, index, recursive_index, security_bits,
            )?,
        })
    }

    /// Inverse rate below the field-selected top levels.
    pub fn recursive_index(&self) -> usize {
        self.inner.recursive_index
    }

    /// Number of base-field elements in the witness.
    pub fn n_witness(&self) -> usize {
        self.inner.n_witness
    }

    /// Number of extension-field columns after the first fold.
    pub fn extension_columns(&self) -> usize {
        self.inner.extension_columns
    }

    /// Top-level QA inverse rate.
    pub fn index(&self) -> usize {
        self.inner.index
    }

    /// Target soundness in bits.
    pub fn security_bits(&self) -> usize {
        self.inner.security_bits
    }

    /// Samples the QA sequence and commits its fixed setup matrices.
    pub fn setup<R: RngCore>(
        &self,
        rng: &mut R,
    ) -> Result<(ShortQaNonaccParameters<B>, ShortQaNonaccSetupCommitments<B>), Error> {
        self.inner.setup(rng)
    }

    /// Checks that setup commitments belong to these public parameters.
    pub fn validate_setup_commitments(
        &self,
        pp: &ShortQaNonaccParameters<B>,
        setup: &ShortQaNonaccSetupCommitments<B>,
    ) -> Result<(), Error> {
        validate_nonacc_context(&self.inner, pp, setup)
    }

    /// Commits to an owned column-major base-field witness.
    ///
    /// Reuses the original QAFold parallel column encoder and Merkle commitment.
    /// The merged proof changes opening and Decide, but uses the same commitment.
    pub fn commit_owned(
        &self,
        pp: &ShortQaNonaccParameters<B>,
        witness: Vec<B>,
    ) -> Result<(ShortQaNonaccCommitment, ShortQaNonaccCommitmentCache<B>), Error> {
        self.inner.commit_owned(pp, witness)
    }

    /// Commits the deterministic index witness `value = index + 1`.
    ///
    /// Used by large-scale benchmarks to avoid materializing a separate 128 GiB
    /// base-field witness before encoding.
    pub fn commit_index_witness(
        &self,
        pp: &ShortQaNonaccParameters<B>,
    ) -> Result<(ShortQaNonaccCommitment, ShortQaNonaccCommitmentCache<B>), Error> {
        validate_parameters(&self.inner, pp)?;
        let code = pp.sequence.top_code()?;
        let n_rows = code.message_len();
        let n_ext_rows = code.codeword_len()?;
        let n_cols = pp.sequence.base_columns()?;
        let encoded_len = n_ext_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?;
        let mut encoded_entries = vec![B::zero(); encoded_len];
        #[cfg(feature = "parallel")]
        encoded_entries
            .par_chunks_mut(n_ext_rows)
            .enumerate()
            .try_for_each(|(column, encoded)| {
                let base = column.checked_mul(n_rows).ok_or(Error::EncodingError)?;
                for (row, slot) in encoded[..n_rows].iter_mut().enumerate() {
                    *slot = B::from_u64((base + row) as u64 + 1);
                }
                code.encode_base_in_place(encoded)
            })?;
        #[cfg(not(feature = "parallel"))]
        {
            for (column, encoded) in encoded_entries.chunks_mut(n_ext_rows).enumerate() {
                let base = column.checked_mul(n_rows).ok_or(Error::EncodingError)?;
                for (row, slot) in encoded[..n_rows].iter_mut().enumerate() {
                    *slot = B::from_u64((base + row) as u64 + 1);
                }
                code.encode_base_in_place(encoded)?;
            }
        }
        let tree = build_base_tree::<B>(&encoded_entries, n_ext_rows, n_cols)?;
        let commitment = ShortQaFoldCommitment { root: tree.root() };
        Ok((
            commitment,
            ShortQaFoldCommitmentCache {
                encoded_entries,
                n_ext_rows,
                n_cols,
                row_major: false,
                tree,
            },
        ))
    }

    /// Produces one merged opening-plus-Decide proof with a single transcript.
    pub fn open(
        &self,
        pp: &ShortQaNonaccParameters<B>,
        setup: &ShortQaNonaccSetupCommitments<B>,
        commitment: &ShortQaNonaccCommitment,
        point: &[B::Extension],
        cache: ShortQaNonaccCommitmentCache<B>,
    ) -> Result<(B::Extension, ShortQaNonaccProof<B>), Error> {
        self.inner.open_nonacc(pp, setup, commitment, point, cache)
    }

    /// Verifies one merged opening-plus-Decide proof.
    pub fn verify(
        &self,
        pp: &ShortQaNonaccParameters<B>,
        setup: &ShortQaNonaccSetupCommitments<B>,
        commitment: &ShortQaNonaccCommitment,
        point: &[B::Extension],
        claimed_value: B::Extension,
        proof: &ShortQaNonaccProof<B>,
    ) -> Result<bool, Error> {
        self.inner
            .verify_nonacc(pp, setup, commitment, point, claimed_value, proof)
    }
}

/// One merged opening-plus-Decide proof with a single transcript.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShortQaNonaccProof<B: ShortBaseField> {
    /// Extension-field prover messages consumed by the merged transcript.
    pub responses: Vec<B::Extension>,
    /// Authenticated rows of the top base-field witness codeword.
    pub top_round: ShortQaBaseRound<B>,
    /// Root of the witness-fold carry committed by the top round.
    ///
    /// Present exactly when the QA sequence has more than one level.
    pub first_carry_root: Option<[u8; DIGEST_BYTES]>,
    /// Merged per-level rounds, top level first; `carry_rows` is always set.
    pub rounds: Vec<ShortQaDecideRound<B>>,
    /// Directly revealed terminal vector over the extension field.
    pub base_vector: Vec<B::Extension>,
}

impl<B: ShortBaseField> ShortQaNonaccProof<B> {
    /// Returns the authenticated query count for every round, top first.
    ///
    /// The first entry counts the top witness rows; each following entry
    /// counts one merged round's shared setup-and-carry row selection.
    pub fn round_query_counts(&self) -> Vec<usize> {
        let mut counts = Vec::with_capacity(1 + self.rounds.len());
        counts.push(base_rows_query_count(&self.top_round.rows));
        counts.extend(self.rounds.iter().map(|round| match &round.setup_rows {
            ShortQaSetupRows::Partial(queries) => queries.len(),
            ShortQaSetupRows::AllRows { shape, .. } => shape.encoded_rows,
        }));
        counts
    }

    /// Returns the exact canonical wire length of this proof.
    pub fn encoded_len(&self) -> usize {
        let extension_bytes = B::Extension::canonical_byte_len();
        NONACC_PROOF_MAGIC.len()
            + 8
            + self.responses.len() * extension_bytes
            + encoded_base_rows_len::<B>(&self.top_round.rows)
            + 1
            + usize::from(self.first_carry_root.is_some()) * DIGEST_BYTES
            + 8
            + self
                .rounds
                .iter()
                .map(|round| 8 + round.encoded_len())
                .sum::<usize>()
            + 8
            + self.base_vector.len() * extension_bytes
    }

    /// Serializes this proof using fixed-width canonical field encodings.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Error> {
        let mut output = Vec::with_capacity(self.encoded_len());
        output.extend_from_slice(NONACC_PROOF_MAGIC);
        write_len(&mut output, self.responses.len())?;
        for value in &self.responses {
            write_extension::<B>(&mut output, *value)?;
        }
        write_base_rows::<B>(&mut output, &self.top_round.rows)?;
        match &self.first_carry_root {
            None => output.push(OPTION_NONE),
            Some(root) => {
                output.push(OPTION_SOME);
                output.extend_from_slice(root);
            }
        }
        write_len(&mut output, self.rounds.len())?;
        for round in &self.rounds {
            let round_bytes = round.to_bytes()?;
            write_len(&mut output, round_bytes.len())?;
            output.extend_from_slice(&round_bytes);
        }
        write_len(&mut output, self.base_vector.len())?;
        for value in &self.base_vector {
            write_extension::<B>(&mut output, *value)?;
        }
        if output.len() != self.encoded_len() {
            return Err(Error::EncodingError);
        }
        Ok(output)
    }

    /// Parses one canonical proof and rejects trailing or non-canonical data.
    pub fn from_bytes(input: &[u8]) -> Result<Self, Error> {
        let mut reader = ByteReader::new(input);
        if reader.take(NONACC_PROOF_MAGIC.len())? != NONACC_PROOF_MAGIC {
            return Err(Error::InvalidCommitment);
        }
        let extension_bytes = B::Extension::canonical_byte_len();
        let responses_len = reader.read_len()?;
        if responses_len > reader.remaining() / extension_bytes {
            return Err(Error::InvalidCommitment);
        }
        let mut responses = reserve_decode_vec(responses_len)?;
        for _ in 0..responses_len {
            responses.push(reader.read_extension::<B>()?);
        }
        let top_rows = reader.read_base_rows::<B>()?;
        let first_carry_root = match reader.take(1)?[0] {
            OPTION_NONE => None,
            OPTION_SOME => Some(
                reader
                    .take(DIGEST_BYTES)?
                    .try_into()
                    .map_err(|_| Error::InvalidCommitment)?,
            ),
            _ => return Err(Error::InvalidCommitment),
        };
        let rounds_len = reader.read_len()?;
        if rounds_len > reader.remaining().saturating_sub(8) / 8 {
            return Err(Error::InvalidCommitment);
        }
        let mut rounds = reserve_decode_vec(rounds_len)?;
        for _ in 0..rounds_len {
            let round_len = reader.read_len()?;
            let round_bytes = reader.take(round_len)?;
            let round = ShortQaDecideRound::<B>::from_bytes(round_bytes)?;
            if round.carry_rows.is_none() {
                return Err(Error::InvalidCommitment);
            }
            rounds.push(round);
        }
        let base_len = reader.read_len()?;
        if base_len > reader.remaining() / extension_bytes {
            return Err(Error::InvalidCommitment);
        }
        let mut base_vector = reserve_decode_vec(base_len)?;
        for _ in 0..base_len {
            base_vector.push(reader.read_extension::<B>()?);
        }
        if !reader.is_empty() {
            return Err(Error::InvalidCommitment);
        }
        Ok(Self {
            responses,
            top_round: ShortQaBaseRound { rows: top_rows },
            first_carry_root,
            rounds,
            base_vector,
        })
    }
}

/// Prover state for one direct-interleaved dynamic carry commitment.
///
/// The logical message is one column of `message_rows * row_factor` entries,
/// stored physically as `row_factor` columns encoded under the target code.
struct NonaccCarry<B: ShortBaseField> {
    message_entries: Vec<B::Extension>,
    encoded_entries: Vec<B::Extension>,
    n_encoded_rows: usize,
    n_cols: usize,
    tree: Blake3MerkleTree,
}

impl<B: ShortBaseField> NonaccCarry<B> {
    /// Adopts the witness-fold commitment produced by the top opening round.
    ///
    /// The QA codes are systematic, so the logical message is recovered from
    /// the first `message_len` rows of every committed physical column.
    fn from_extension_round(
        target: &ShortQaCode<B>,
        root: [u8; DIGEST_BYTES],
        cache: ExtensionRoundCache<B>,
    ) -> Result<Self, Error> {
        let message_rows = target.message_len();
        let n_encoded_rows = target.codeword_len()?;
        if cache.n_ext_rows != n_encoded_rows
            || cache.n_cols == 0
            || cache.encoded_entries.len()
                != n_encoded_rows
                    .checked_mul(cache.n_cols)
                    .ok_or(Error::EncodingError)?
            || cache.tree.root() != root
        {
            return Err(Error::EncodingError);
        }
        let message_len = message_rows
            .checked_mul(cache.n_cols)
            .ok_or(Error::EncodingError)?;
        let mut message_entries = Vec::with_capacity(message_len);
        for column in 0..cache.n_cols {
            let start = column * n_encoded_rows;
            message_entries.extend_from_slice(&cache.encoded_entries[start..start + message_rows]);
        }
        Ok(Self {
            message_entries,
            encoded_entries: cache.encoded_entries,
            n_encoded_rows,
            n_cols: cache.n_cols,
            tree: cache.tree,
        })
    }

    /// Encodes and commits one logical carry column split into `row_factor`
    /// physical columns of the target code.
    fn commit_direct(
        target: &ShortQaCode<B>,
        message_entries: Vec<B::Extension>,
        row_factor: usize,
    ) -> Result<(ShortQaFoldCommitment, Self), Error> {
        let n_message_rows = target.message_len();
        let n_encoded_rows = target.codeword_len()?;
        if row_factor <= 1
            || !row_factor.is_power_of_two()
            || message_entries.len()
                != n_message_rows
                    .checked_mul(row_factor)
                    .ok_or(Error::EncodingError)?
        {
            return Err(Error::EncodingError);
        }
        let encoded_len = n_encoded_rows
            .checked_mul(row_factor)
            .ok_or(Error::EncodingError)?;
        let mut encoded_entries = vec![B::Extension::zero(); encoded_len];
        #[cfg(feature = "parallel")]
        encoded_entries
            .par_chunks_mut(n_encoded_rows)
            .zip(message_entries.par_chunks(n_message_rows))
            .try_for_each(|(output, message)| target.encode_extension_into(message, output))?;
        #[cfg(not(feature = "parallel"))]
        encoded_entries
            .chunks_mut(n_encoded_rows)
            .zip(message_entries.chunks(n_message_rows))
            .try_for_each(|(output, message)| target.encode_extension_into(message, output))?;
        let tree = build_extension_tree::<B>(&encoded_entries, n_encoded_rows, row_factor)?;
        let commitment = ShortQaFoldCommitment { root: tree.root() };
        Ok((
            commitment,
            Self {
                message_entries,
                encoded_entries,
                n_encoded_rows,
                n_cols: row_factor,
                tree,
            },
        ))
    }

    /// Checks this carry against the setup shape of the consuming round.
    fn validate_direct(&self, shape: ShortQaSetupShape, row_factor: usize) -> Result<(), Error> {
        let logical_rows = shape
            .message_rows
            .checked_mul(row_factor)
            .ok_or(Error::EncodingError)?;
        let encoded_entries = shape
            .encoded_rows
            .checked_mul(row_factor)
            .ok_or(Error::EncodingError)?;
        if row_factor <= 1
            || !row_factor.is_power_of_two()
            || self.n_cols != row_factor
            || self.n_encoded_rows != shape.encoded_rows
            || self.message_entries.len() != logical_rows
            || self.encoded_entries.len() != encoded_entries
        {
            return Err(Error::EncodingError);
        }
        Ok(())
    }

    /// Consumes the carry and opens the selected authenticated rows.
    fn into_rows(self, selection: &RowSelection) -> Result<ShortQaExtensionRows<B>, Error> {
        if selection.len() == 0 || selection.len() > self.n_encoded_rows {
            return Err(Error::InvalidNumberOfVariables);
        }
        if selection.is_all() {
            if selection.len() != self.n_encoded_rows {
                return Err(Error::InvalidNumberOfVariables);
            }
            return Ok(ShortQaExtensionRows::AllRows {
                encoded_entries: self.encoded_entries,
                n_rows: self.n_encoded_rows,
                n_cols: self.n_cols,
            });
        }
        let open_row = |row: usize| {
            Ok(ShortQaExtensionRowQuery {
                row: extension_encoded_row::<B>(
                    &self.encoded_entries,
                    self.n_encoded_rows,
                    self.n_cols,
                    row,
                ),
                path: self.tree.path(row)?,
            })
        };
        #[cfg(feature = "parallel")]
        let queries = selection
            .iter()
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(open_row)
            .collect::<Result<Vec<_>, Error>>()?;
        #[cfg(not(feature = "parallel"))]
        let queries = selection
            .iter()
            .map(open_row)
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(ShortQaExtensionRows::Partial(queries))
    }
}

/// Dynamic carry state under the field-selected setup encoding.
enum NonaccCarryState<B: ShortBaseField> {
    Direct(NonaccCarry<B>),
    Rf(ShortQaDerivedCarryCache<B>),
}

impl<B: ShortBaseField> NonaccCarryState<B> {
    fn message_entries(&self) -> &[B::Extension] {
        match self {
            Self::Direct(carry) => &carry.message_entries,
            Self::Rf(carry) => carry.message_entries(),
        }
    }

    fn validate(
        &self,
        shape: ShortQaSetupShape,
        row_factor: usize,
        expected_cols: usize,
    ) -> Result<(), Error> {
        match self {
            Self::Direct(carry) => {
                if expected_cols != 1 {
                    return Err(Error::EncodingError);
                }
                carry.validate_direct(shape, row_factor)
            }
            Self::Rf(carry) => {
                if expected_cols == 0
                    || carry.logical_rows() != shape.message_rows
                    || carry.encoding_message_rows() != shape.message_rows
                    || carry.encoded_rows() != shape.encoded_rows
                    || carry.logical_columns() != expected_cols
                    || carry.physical_columns() != expected_cols
                    || carry.message_entries().len()
                        != shape
                            .message_rows
                            .checked_mul(expected_cols)
                            .ok_or(Error::EncodingError)?
                    || carry.encoded_entries_len()
                        != shape
                            .encoded_rows
                            .checked_mul(expected_cols)
                            .ok_or(Error::EncodingError)?
                {
                    return Err(Error::EncodingError);
                }
                Ok(())
            }
        }
    }

    fn into_rows(self, selection: &RowSelection) -> Result<ShortQaExtensionRows<B>, Error> {
        match self {
            Self::Direct(carry) => carry.into_rows(selection),
            Self::Rf(carry) => into_short_derived_carry_rows(carry, selection),
        }
    }
}

/// Claims chained from one merged round into the next.
struct NonaccChainState<E: ShortFieldElement> {
    h_claim: ShortQaMatrixClaim<E>,
    t_claims: Vec<ShortQaRfcTClaim<E>>,
    w_claim: ShortEvalWithPoint<E>,
}

impl<B: ShortBaseField> ShortQaFoldPC<B> {
    /// Produces one merged opening-plus-Decide proof with a single transcript.
    ///
    /// Prefer [`ShortQaNonaccPC::open`] for external callers. This method keeps
    /// the same algorithm available on the shared short QAFold parameter object.
    pub fn open_nonacc(
        &self,
        pp: &ShortQaFoldParameters<B>,
        setup: &ShortQaFoldSetupCommitments<B>,
        commitment: &ShortQaFoldCommitment,
        point: &[B::Extension],
        cache: ShortQaFoldCommitmentCache<B>,
    ) -> Result<(B::Extension, ShortQaNonaccProof<B>), Error> {
        let open_timing = std::env::var_os("QA_OPEN_TIMING").is_some();
        let mut phase_started = open_timing.then(std::time::Instant::now);
        validate_nonacc_context(self, pp, setup)?;
        let levels = pp.sequence.codes().len();
        let expected_point_len = self.n_witness.ilog2() as usize;
        if point.len() != expected_point_len || cache.tree.root() != commitment.root {
            return Err(Error::InvalidNumberOfVariables);
        }
        let top_code = pp.sequence.top_code()?;
        let top_rows = top_code.message_len();
        let top_cols = pp.sequence.base_columns()?;
        if cache.n_ext_rows != top_code.codeword_len()?
            || cache.n_cols != top_cols
            || cache.encoded_entries.len() != cache.n_ext_rows * top_cols
        {
            return Err(Error::EncodingError);
        }
        let col_log = top_cols.ilog2() as usize;
        let col_weights = tensor_weights(&point[..col_log]);
        let row_weights = tensor_weights(&point[col_log..]);
        if let Some(started) = phase_started {
            eprintln!("[qa-open] stage=validate_and_weights seconds={:.6}", started.elapsed().as_secs_f64());
            phase_started = Some(std::time::Instant::now());
        }
        let opening_vector = base_systematic_row_projection_with_layout::<B>(
            &cache.encoded_entries,
            cache.n_ext_rows,
            top_rows,
            top_cols,
            &row_weights,
            cache.row_major,
        )?;
        let claimed_value = inner_product(&opening_vector, &col_weights)?;
        if let Some(started) = phase_started {
            eprintln!("[qa-open] stage=top_projection seconds={:.6}", started.elapsed().as_secs_f64());
            phase_started = Some(std::time::Instant::now());
        }

        let mut transcript = ShortTranscriptWriter::<B>::new();
        absorb_nonacc_statement_writer(pp, commitment, point, claimed_value, &mut transcript)?;

        let top_level = levels.saturating_sub(1);
        let proximity_rf_layers = pp.sequence.proximity_rf_layers();
        let next_code = top_level
            .checked_sub(1)
            .and_then(|level| pp.sequence.codes().get(level));
        let direct_interleaved = pp.derived_parameters().is_direct_interleaved();
        let (top_round, terminal_vector, top_reduction, prepared_round) =
            prove_base_round_with_next_layer::<B, _>(
                top_code,
                pp.security_bits,
                proximity_rf_layers,
                commitment.root,
                cache,
                point,
                opening_vector,
                row_weights,
                claimed_value,
                next_code.is_none(),
                |folded| {
                    if let Some(target) = next_code {
                        if direct_interleaved {
                            let (binding, prepared) = prepare_next_layer::<B>(
                                Some(target),
                                self.extension_columns,
                                folded,
                            )?;
                            let (root, cache) = prepared.ok_or(Error::InvalidCommitment)?;
                            let carry = NonaccCarry::from_extension_round(target, root, cache)?;
                            Ok((binding, Some((root, NonaccCarryState::Direct(carry)))))
                        } else {
                            let source = pp.derived_parameters.code(top_level)?;
                            let (carry_commitment, carry) =
                                commit_short_derived_carry(source, target, folded.to_vec(), 1)?;
                            Ok((
                                NextLayerBinding::ExtensionRoot(carry_commitment.root),
                                Some((carry_commitment.root, NonaccCarryState::Rf(carry))),
                            ))
                        }
                    } else {
                        Ok((
                            NextLayerBinding::TerminalVector(hash_terminal_vector::<B>(folded)?),
                            None,
                        ))
                    }
                },
                &mut transcript,
            )?;

        if let Some(started) = phase_started {
            eprintln!("[qa-open] stage=top_reduction_and_cache_drop seconds={:.6}", started.elapsed().as_secs_f64());
        }
        if top_level == 0 {
            if top_code.evaluate_generator_mle_extension(
                &top_reduction.generator_left_point,
                &top_reduction.generator_right_point,
            )? != top_reduction.generator_value
            {
                return Err(Error::InvalidCommitment);
            }
            let terminal_vector = terminal_vector.ok_or(Error::InvalidCommitment)?;
            if prepared_round.is_some()
                || terminal_vector.is_empty()
                || !terminal_vector.len().is_power_of_two()
                || top_reduction.next_point.len() != terminal_vector.len().ilog2() as usize
                || mle_eval(&terminal_vector, &top_reduction.next_point)
                    != Some(top_reduction.next_value)
            {
                return Err(Error::InvalidCommitment);
            }
            return Ok((
                claimed_value,
                ShortQaNonaccProof {
                    responses: transcript.responses,
                    top_round,
                    first_carry_root: None,
                    rounds: Vec::new(),
                    base_vector: terminal_vector,
                },
            ));
        }

        if terminal_vector.is_some() {
            return Err(Error::InvalidCommitment);
        }
        let (first_root, first_carry) = prepared_round.ok_or(Error::InvalidCommitment)?;
        let mut current_carry = Some(first_carry);
        let mut current_carry_commitment = ShortQaFoldCommitment { root: first_root };
        let mut chain = NonaccChainState {
            h_claim: reduce_generator_to_h_claim::<B>(
                top_code,
                top_reduction.generator_value,
                top_reduction.generator_left_point,
                top_reduction.generator_right_point,
            )?,
            t_claims: Vec::new(),
            w_claim: ShortEvalWithPoint {
                value: top_reduction.next_value,
                point: top_reduction.next_point,
            },
        };

        let row_factor = pp.sequence.switch_ratio();
        let mut rounds = Vec::with_capacity(levels - 1);
        let mut base_vector = Vec::new();

        for level in (1..levels).rev() {
            let round_started = open_timing.then(std::time::Instant::now);
            let setup_level = setup.level(level)?;
            let h_claims = core::slice::from_ref(&chain.h_claim);
            let prepared = prepare_short_decide_eval_claims(
                pp,
                setup_level,
                level,
                h_claims,
                &chain.t_claims,
                Some(&chain.w_claim),
            )?;
            let expected_carry_cols = if direct_interleaved || level == top_level {
                1
            } else {
                row_factor
            };
            if prepared.carry_cols != expected_carry_cols {
                return Err(Error::EncodingError);
            }
            let round_carry = current_carry.take().ok_or(Error::InvalidCommitment)?;
            round_carry.validate(setup_level.shape, row_factor, prepared.carry_cols)?;
            absorb_nonacc_round_context_writer(
                level,
                setup_level,
                &current_carry_commitment,
                &mut transcript,
            );

            let code = pp.sequence.codes().get(level).ok_or(Error::EncodingError)?;
            let rows = code.message_len();
            let setup_columns = short_setup_message_columns(pp, setup_level, level)?;
            let carry_columns = round_carry
                .message_entries()
                .chunks_exact(rows)
                .collect::<Vec<_>>();
            if carry_columns.len() != prepared.carry_cols {
                return Err(Error::EncodingError);
            }
            let multi_eval_result = prove_multi_eval::<B>(
                &prepared.claims,
                &setup_columns,
                &carry_columns,
                prepared.log_rows,
                prepared.log_cols,
                &mut transcript,
            )?;
            let multi_eval = multi_eval_result.reduction;
            let folded_vector = multi_eval_result.folded_vector;
            if !multi_eval.ok
                || multi_eval.reduced.point.len() != prepared.log_cols + prepared.log_rows
            {
                return Err(Error::InvalidCommitment);
            }
            let (col_point, merged_left_point) =
                multi_eval.reduced.point.split_at(prepared.log_cols);
            let col_weights = tensor_weights(col_point);
            drop(setup_columns);

            let target = pp
                .sequence
                .codes()
                .get(level - 1)
                .ok_or(Error::EncodingError)?;
            let source = if direct_interleaved {
                None
            } else {
                Some(pp.derived_parameters.code(level)?)
            };
            let n_encoded_rows = match source {
                Some(source) => source.codeword_len(target)?,
                None => target.codeword_len()?,
            };
            if setup_level.shape.encoded_rows != n_encoded_rows {
                return Err(Error::EncodingError);
            }
            let recursive_vector = if direct_interleaved {
                fold_short_direct_interleaved_witness(
                    folded_vector,
                    target.message_len(),
                    row_factor,
                    merged_left_point,
                )?
            } else {
                folded_vector
            };
            let mut terminal_vector = None;
            let (next_carry_commitment, next_carry, next_binding) = if level > 1 {
                let next_target = pp
                    .sequence
                    .codes()
                    .get(level - 2)
                    .ok_or(Error::EncodingError)?;
                let (next_commitment, next_carry) = if direct_interleaved {
                    let (commitment, carry) =
                        NonaccCarry::commit_direct(next_target, recursive_vector, row_factor)?;
                    (commitment, NonaccCarryState::Direct(carry))
                } else {
                    let next_source = pp.derived_parameters.code(level - 1)?;
                    let (commitment, carry) = commit_short_derived_carry(
                        next_source,
                        next_target,
                        recursive_vector,
                        row_factor,
                    )?;
                    (commitment, NonaccCarryState::Rf(carry))
                };
                let binding = NextLayerBinding::ExtensionRoot(next_commitment.root);
                (Some(next_commitment), Some(next_carry), binding)
            } else {
                let binding =
                    NextLayerBinding::TerminalVector(hash_terminal_vector::<B>(&recursive_vector)?);
                terminal_vector = Some(recursive_vector);
                (None, None, binding)
            };
            // Bind the next-level carry commitment (or terminal vector digest) before sampling rows.
            absorb_nonacc_next_carry_writer(next_binding, &mut transcript);
            let selection = derive_nonacc_row_selection(
                target.num_queries(
                    pp.security_bits,
                    source.map_or(0, |source| source.layers()),
                    n_encoded_rows,
                )?,
                n_encoded_rows,
                transcript.challenge_digest(NONACC_ROW_SELECTION_LABEL),
            )?;
            let setup_rows = open_short_setup_rows(&setup_level.cache, &selection)?;
            let (iota_col_weights, authenticated_carry_cols) = if direct_interleaved {
                direct_interleaved_iota_weights(
                    &col_weights,
                    prepared.setup_cols,
                    prepared.carry_cols,
                    merged_left_point,
                    row_factor,
                )?
            } else {
                (col_weights.clone(), prepared.carry_cols)
            };
            let carry_rows = round_carry.into_rows(&selection)?;
            let iota = prove_short_decide_iota(
                level,
                &setup_level.commitment,
                setup_level.shape,
                &setup_rows,
                Some(&current_carry_commitment),
                Some(&carry_rows),
                authenticated_carry_cols,
                &selection,
                &iota_col_weights,
                &mut transcript,
            )?;

            let folded_for_switch = match (&next_carry, &terminal_vector) {
                (Some(carry), None) => carry.message_entries(),
                (None, Some(vector)) => vector.as_slice(),
                _ => return Err(Error::InvalidCommitment),
            };
            let carry = if let Some(source) = source {
                prove_short_qa_code_switch_carry(
                    source,
                    target,
                    level - 1,
                    &selection,
                    &iota,
                    folded_for_switch,
                    multi_eval.reduced.value,
                    merged_left_point,
                    &mut transcript,
                )?
            } else {
                prove_short_qa_direct_code_switch_carry(
                    target,
                    level - 1,
                    row_factor,
                    &selection,
                    &iota,
                    folded_for_switch,
                    multi_eval.reduced.value,
                    merged_left_point,
                    &mut transcript,
                )?
            };

            if level > 1 {
                chain = NonaccChainState {
                    h_claim: reduce_generator_to_h_claim::<B>(
                        target,
                        carry.generator_claim.value,
                        carry.generator_claim.point.0,
                        carry.generator_claim.point.1,
                    )?,
                    t_claims: carry.t_claims,
                    w_claim: carry.folded_w_claim,
                };
                current_carry = Some(next_carry.ok_or(Error::InvalidCommitment)?);
                current_carry_commitment = next_carry_commitment.ok_or(Error::InvalidCommitment)?;
            } else {
                let terminal_vector = terminal_vector.ok_or(Error::InvalidCommitment)?;
                let t_claims_ok = match source {
                    Some(source) => verify_base_t_claims(source, &carry.t_claims)?,
                    None => carry.t_claims.is_empty(),
                };
                if !t_claims_ok
                    || target.evaluate_generator_mle_extension(
                        &carry.generator_claim.point.0,
                        &carry.generator_claim.point.1,
                    )? != carry.generator_claim.value
                    || mle_eval(&terminal_vector, &carry.folded_w_claim.point)
                        != Some(carry.folded_w_claim.value)
                {
                    return Err(Error::InvalidCommitment);
                }
                for value in &terminal_vector {
                    transcript.push_response(*value)?;
                }
                base_vector = terminal_vector;
            }
            rounds.push(ShortQaDecideRound {
                level,
                next_carry_root: next_carry_commitment.map(|next| next.root),
                setup_rows,
                carry_rows: Some(carry_rows),
            });
            if let Some(started) = round_started {
                eprintln!("[qa-open] stage=recursive_decide level={level} seconds={:.6}", started.elapsed().as_secs_f64());
            }
        }

        Ok((
            claimed_value,
            ShortQaNonaccProof {
                responses: transcript.responses,
                top_round,
                first_carry_root: Some(first_root),
                rounds,
                base_vector,
            },
        ))
    }

    /// Verifies one merged opening-plus-Decide proof.
    ///
    /// Prefer [`ShortQaNonaccPC::verify`] for external callers.
    pub fn verify_nonacc(
        &self,
        pp: &ShortQaFoldParameters<B>,
        setup: &ShortQaFoldSetupCommitments<B>,
        commitment: &ShortQaFoldCommitment,
        point: &[B::Extension],
        claimed_value: B::Extension,
        proof: &ShortQaNonaccProof<B>,
    ) -> Result<bool, Error> {
        validate_nonacc_context(self, pp, setup)?;
        let levels = pp.sequence.codes().len();
        if point.len() != self.n_witness.ilog2() as usize
            || proof.rounds.len() != levels.saturating_sub(1)
            || proof.first_carry_root.is_some() != (levels > 1)
        {
            return Ok(false);
        }
        let mut transcript = ShortTranscriptReader::<B>::new(&proof.responses);
        absorb_nonacc_statement_reader(pp, commitment, point, claimed_value, &mut transcript)?;

        let top_code = pp.sequence.top_code()?;
        let top_cols = pp.sequence.base_columns()?;
        let top_level = levels.saturating_sub(1);
        let proximity_rf_layers = pp.sequence.proximity_rf_layers();
        let direct_interleaved = pp.derived_parameters().is_direct_interleaved();
        let top_next_binding = match proof.first_carry_root {
            Some(root) => NextLayerBinding::ExtensionRoot(root),
            None => {
                NextLayerBinding::TerminalVector(hash_terminal_vector::<B>(&proof.base_vector)?)
            }
        };
        let Some(top_reduction) = verify_base_round::<B>(
            top_code,
            pp.security_bits,
            proximity_rf_layers,
            commitment.root,
            top_cols,
            point,
            claimed_value,
            top_next_binding,
            &proof.top_round,
            &mut transcript,
        )?
        else {
            return Ok(false);
        };

        if top_level == 0 {
            let generator_ok = top_code.evaluate_generator_mle_extension(
                &top_reduction.generator_left_point,
                &top_reduction.generator_right_point,
            )? == top_reduction.generator_value;
            return Ok(generator_ok
                && !proof.base_vector.is_empty()
                && proof.base_vector.len().is_power_of_two()
                && top_reduction.next_point.len() == proof.base_vector.len().ilog2() as usize
                && mle_eval(&proof.base_vector, &top_reduction.next_point)
                    == Some(top_reduction.next_value)
                && transcript.is_exhausted());
        }

        let mut current_carry_commitment = ShortQaFoldCommitment {
            root: proof.first_carry_root.ok_or(Error::InvalidCommitment)?,
        };
        let mut chain = NonaccChainState {
            h_claim: reduce_generator_to_h_claim::<B>(
                top_code,
                top_reduction.generator_value,
                top_reduction.generator_left_point,
                top_reduction.generator_right_point,
            )?,
            t_claims: Vec::new(),
            w_claim: ShortEvalWithPoint {
                value: top_reduction.next_value,
                point: top_reduction.next_point,
            },
        };
        let row_factor = pp.sequence.switch_ratio();

        for (round_index, level) in (1..levels).rev().enumerate() {
            let round = &proof.rounds[round_index];
            let Some(carry_rows) = round.carry_rows.as_ref() else {
                return Ok(false);
            };
            if round.level != level {
                return Ok(false);
            }
            let setup_level = setup.level(level)?;
            let h_claims = core::slice::from_ref(&chain.h_claim);
            let prepared = prepare_short_decide_eval_claims(
                pp,
                setup_level,
                level,
                h_claims,
                &chain.t_claims,
                Some(&chain.w_claim),
            )?;
            let expected_carry_cols = if direct_interleaved || level == top_level {
                1
            } else {
                row_factor
            };
            if prepared.carry_cols != expected_carry_cols {
                return Ok(false);
            }
            absorb_nonacc_round_context_reader(
                level,
                setup_level,
                &current_carry_commitment,
                &mut transcript,
            );
            let multi_eval = verify_multi_eval::<B>(
                &prepared.claims,
                prepared.log_rows,
                prepared.log_cols,
                &mut transcript,
            )?;
            if !multi_eval.ok
                || multi_eval.reduced.point.len() != prepared.log_cols + prepared.log_rows
            {
                return Ok(false);
            }
            let (col_point, merged_left_point) =
                multi_eval.reduced.point.split_at(prepared.log_cols);
            let col_weights = tensor_weights(col_point);

            let target = pp
                .sequence
                .codes()
                .get(level - 1)
                .ok_or(Error::EncodingError)?;
            let source = if direct_interleaved {
                None
            } else {
                Some(pp.derived_parameters.code(level)?)
            };
            let n_encoded_rows = match source {
                Some(source) => source.codeword_len(target)?,
                None => target.codeword_len()?,
            };
            if setup_level.shape.encoded_rows != n_encoded_rows {
                return Err(Error::EncodingError);
            }
            let (next_carry_commitment, next_binding) = match (level > 1, round.next_carry_root) {
                (true, Some(root)) => (
                    Some(ShortQaFoldCommitment { root }),
                    NextLayerBinding::ExtensionRoot(root),
                ),
                (false, None) => {
                    let terminal_len = match source {
                        Some(source) => source.message_len(target)?,
                        None => target.message_len(),
                    };
                    if proof.base_vector.len() != terminal_len {
                        return Ok(false);
                    }
                    (
                        None,
                        NextLayerBinding::TerminalVector(hash_terminal_vector::<B>(
                            &proof.base_vector,
                        )?),
                    )
                }
                _ => return Ok(false),
            };
            absorb_nonacc_next_carry_reader(next_binding, &mut transcript);
            let selection = derive_nonacc_row_selection(
                target.num_queries(
                    pp.security_bits,
                    source.map_or(0, |source| source.layers()),
                    n_encoded_rows,
                )?,
                n_encoded_rows,
                transcript.challenge_digest(NONACC_ROW_SELECTION_LABEL),
            )?;
            let (iota_col_weights, authenticated_carry_cols) = if direct_interleaved {
                direct_interleaved_iota_weights(
                    &col_weights,
                    prepared.setup_cols,
                    prepared.carry_cols,
                    merged_left_point,
                    row_factor,
                )?
            } else {
                (col_weights.clone(), prepared.carry_cols)
            };
            let iota = match verify_short_decide_iota(
                level,
                &setup_level.commitment,
                setup_level.shape,
                &round.setup_rows,
                Some(&current_carry_commitment),
                Some(carry_rows),
                authenticated_carry_cols,
                &selection,
                &iota_col_weights,
                &mut transcript,
            ) {
                Ok(iota) => iota,
                Err(Error::InvalidCommitment | Error::TranscriptError) => return Ok(false),
                Err(error) => return Err(error),
            };

            let carry_result = if let Some(source) = source {
                verify_short_qa_code_switch_carry(
                    source,
                    target,
                    level - 1,
                    &selection,
                    &iota,
                    multi_eval.reduced.value,
                    merged_left_point,
                    &mut transcript,
                )
            } else {
                verify_short_qa_direct_code_switch_carry(
                    target,
                    level - 1,
                    row_factor,
                    &selection,
                    &iota,
                    multi_eval.reduced.value,
                    merged_left_point,
                    &mut transcript,
                )
            };
            let carry = match carry_result {
                Ok(carry) => carry,
                Err(Error::InvalidCommitment | Error::TranscriptError) => return Ok(false),
                Err(error) => return Err(error),
            };

            if level > 1 {
                chain = NonaccChainState {
                    h_claim: reduce_generator_to_h_claim::<B>(
                        target,
                        carry.generator_claim.value,
                        carry.generator_claim.point.0,
                        carry.generator_claim.point.1,
                    )?,
                    t_claims: carry.t_claims,
                    w_claim: carry.folded_w_claim,
                };
                current_carry_commitment = next_carry_commitment.ok_or(Error::InvalidCommitment)?;
            } else {
                let (t_claims_ok, terminal_len) = match source {
                    Some(source) => (
                        verify_base_t_claims(source, &carry.t_claims)?,
                        source.message_len(target)?,
                    ),
                    None => (carry.t_claims.is_empty(), target.message_len()),
                };
                if !t_claims_ok
                    || proof.base_vector.len() != terminal_len
                    || target.evaluate_generator_mle_extension(
                        &carry.generator_claim.point.0,
                        &carry.generator_claim.point.1,
                    )? != carry.generator_claim.value
                {
                    return Ok(false);
                }
                for value in &proof.base_vector {
                    if transcript.read_response()? != *value {
                        return Ok(false);
                    }
                }
                if mle_eval(&proof.base_vector, &carry.folded_w_claim.point)
                    != Some(carry.folded_w_claim.value)
                {
                    return Ok(false);
                }
            }
        }

        Ok(transcript.is_exhausted())
    }
}

fn validate_nonacc_context<B: ShortBaseField>(
    pc: &ShortQaFoldPC<B>,
    pp: &ShortQaFoldParameters<B>,
    setup: &ShortQaFoldSetupCommitments<B>,
) -> Result<(), Error> {
    validate_parameters(pc, pp)?;
    validate_setup_aggregate(pp, setup)?;
    if setup.levels() != pp.sequence.codes().len() {
        return Err(Error::InvalidCommitment);
    }
    Ok(())
}

/// Applies the deterministic algebraic `G -> H` reduction shared with Decide.
fn reduce_generator_to_h_claim<B: ShortBaseField>(
    code: &ShortQaCode<B>,
    value: B::Extension,
    left_point: Vec<B::Extension>,
    right_point: Vec<B::Extension>,
) -> Result<ShortQaMatrixClaim<B::Extension>, Error> {
    let generator_claim = ShortQaMatrixClaim {
        value,
        point: (left_point, right_point),
    };
    let reduction = ShortQaCode::<B>::verify_as_subprotocol(
        code.message_len(),
        code.index(),
        &generator_claim,
    )?;
    if !reduction.ok {
        return Err(Error::InvalidCommitment);
    }
    Ok(reduction.alpha_claim)
}

fn absorb_nonacc_statement_writer<B: ShortBaseField>(
    pp: &ShortQaFoldParameters<B>,
    commitment: &ShortQaFoldCommitment,
    point: &[B::Extension],
    claimed_value: B::Extension,
    transcript: &mut ShortTranscriptWriter<B>,
) -> Result<(), Error> {
    transcript.absorb_bytes(b"nonacc-domain", NONACC_DOMAIN);
    transcript.absorb_digest(b"parameters", &pp.parameter_digest);
    transcript.absorb_digest(b"setup", &pp.setup_digest());
    transcript.absorb_digest(b"commitment", &commitment.root);
    transcript.absorb_extensions(b"point", point)?;
    transcript.absorb_extension(b"claimed-value", claimed_value)
}

fn absorb_nonacc_statement_reader<B: ShortBaseField>(
    pp: &ShortQaFoldParameters<B>,
    commitment: &ShortQaFoldCommitment,
    point: &[B::Extension],
    claimed_value: B::Extension,
    transcript: &mut ShortTranscriptReader<'_, B>,
) -> Result<(), Error> {
    transcript.absorb_bytes(b"nonacc-domain", NONACC_DOMAIN);
    transcript.absorb_digest(b"parameters", &pp.parameter_digest);
    transcript.absorb_digest(b"setup", &pp.setup_digest());
    transcript.absorb_digest(b"commitment", &commitment.root);
    transcript.absorb_extensions(b"point", point)?;
    transcript.absorb_extension(b"claimed-value", claimed_value)
}

fn nonacc_round_shape_fields(shape: ShortQaSetupShape) -> [(&'static [u8], usize); 7] {
    [
        (b"nonacc-round-shape-level", shape.level),
        (b"nonacc-round-shape-encoded-rows", shape.encoded_rows),
        (b"nonacc-round-shape-message-rows", shape.message_rows),
        (b"nonacc-round-shape-t-cols", shape.t_cols),
        (b"nonacc-round-shape-t-elements", shape.t_elements),
        (b"nonacc-round-shape-t-last-len", shape.t_last_len),
        (b"nonacc-round-shape-h-cols", shape.h_cols),
    ]
}

fn absorb_nonacc_round_context_writer<B: ShortBaseField>(
    level: usize,
    setup_level: &ShortQaFoldSetupLevel<B>,
    carry: &ShortQaFoldCommitment,
    transcript: &mut ShortTranscriptWriter<B>,
) {
    transcript.absorb_bytes(b"nonacc-round-domain", b"qafold-short/nonacc-round/v1");
    transcript.absorb_bytes(b"nonacc-round-level", &(level as u64).to_le_bytes());
    for (label, value) in nonacc_round_shape_fields(setup_level.shape) {
        transcript.absorb_bytes(label, &(value as u64).to_le_bytes());
    }
    transcript.absorb_digest(b"nonacc-round-setup-root", &setup_level.commitment.root);
    transcript.absorb_digest(b"nonacc-round-carry-root", &carry.root);
}

fn absorb_nonacc_round_context_reader<B: ShortBaseField>(
    level: usize,
    setup_level: &ShortQaFoldSetupLevel<B>,
    carry: &ShortQaFoldCommitment,
    transcript: &mut ShortTranscriptReader<'_, B>,
) {
    transcript.absorb_bytes(b"nonacc-round-domain", b"qafold-short/nonacc-round/v1");
    transcript.absorb_bytes(b"nonacc-round-level", &(level as u64).to_le_bytes());
    for (label, value) in nonacc_round_shape_fields(setup_level.shape) {
        transcript.absorb_bytes(label, &(value as u64).to_le_bytes());
    }
    transcript.absorb_digest(b"nonacc-round-setup-root", &setup_level.commitment.root);
    transcript.absorb_digest(b"nonacc-round-carry-root", &carry.root);
}

fn absorb_nonacc_next_carry_writer<B: ShortBaseField>(
    binding: NextLayerBinding,
    transcript: &mut ShortTranscriptWriter<B>,
) {
    transcript.absorb_bytes(b"nonacc-next-carry-domain", NONACC_NEXT_CARRY_DOMAIN);
    absorb_next_layer_writer(transcript, binding);
}

fn absorb_nonacc_next_carry_reader<B: ShortBaseField>(
    binding: NextLayerBinding,
    transcript: &mut ShortTranscriptReader<'_, B>,
) {
    transcript.absorb_bytes(b"nonacc-next-carry-domain", NONACC_NEXT_CARRY_DOMAIN);
    absorb_next_layer_reader(transcript, binding);
}

fn derive_nonacc_row_selection(
    query_count: usize,
    available_rows: usize,
    seed: [u8; DIGEST_BYTES],
) -> Result<RowSelection, Error> {
    if query_count == 0 || query_count > available_rows {
        return Err(Error::InvalidNumberOfVariables);
    }
    if query_count == available_rows {
        Ok(RowSelection::All(available_rows))
    } else {
        Ok(RowSelection::Partial(sample_without_replacement(
            query_count,
            available_rows,
            seed,
        )?))
    }
}

/// Spreads logical padded column weights over `row_factor` physical columns.
///
/// Mirrors the Decide driver's direct-interleaved expansion: every logical
/// column contributes `row_factor` physical columns scaled by the block
/// weights of the merged row point.
fn direct_interleaved_iota_weights<E: ShortFieldElement>(
    logical_padded_weights: &[E],
    logical_setup_cols: usize,
    logical_carry_cols: usize,
    logical_row_point: &[E],
    row_factor: usize,
) -> Result<(Vec<E>, usize), Error> {
    if row_factor <= 1 || !row_factor.is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let block_log = row_factor.ilog2() as usize;
    if logical_row_point.len() < block_log {
        return Err(Error::InvalidNumberOfVariables);
    }
    let logical_cols = logical_setup_cols
        .checked_add(logical_carry_cols)
        .ok_or(Error::EncodingError)?;
    if logical_cols == 0 || logical_cols > logical_padded_weights.len() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let block_weights = tensor_weights(&logical_row_point[..block_log]);
    if block_weights.len() != row_factor {
        return Err(Error::InvalidNumberOfVariables);
    }
    let physical_cols = logical_cols
        .checked_mul(row_factor)
        .ok_or(Error::EncodingError)?;
    let padded_physical_cols = physical_cols
        .checked_next_power_of_two()
        .ok_or(Error::EncodingError)?;
    let mut physical_weights = vec![E::zero(); padded_physical_cols];
    for logical_col in 0..logical_cols {
        for (block, block_weight) in block_weights.iter().enumerate() {
            physical_weights[logical_col * row_factor + block] =
                logical_padded_weights[logical_col] * *block_weight;
        }
    }
    let physical_carry_cols = logical_carry_cols
        .checked_mul(row_factor)
        .ok_or(Error::EncodingError)?;
    Ok((physical_weights, physical_carry_cols))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qafold_short::{Prime65521, ShortExtensionField};
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use p3_goldilocks::Goldilocks;
    use p3_mersenne_31::Mersenne31;

    const N_WITNESS: usize = 1 << 10;
    const EXTENSION_COLUMNS: usize = 4;
    const INDEX: usize = 2;
    const SECURITY_BITS: usize = 8;

    fn fixture<B: ShortBaseField>(
        seed: u64,
    ) -> (
        ShortQaNonaccPC<B>,
        ShortQaNonaccParameters<B>,
        ShortQaNonaccSetupCommitments<B>,
        ShortQaNonaccCommitment,
        Vec<B::Extension>,
        B::Extension,
        ShortQaNonaccProof<B>,
    ) {
        let pc =
            ShortQaNonaccPC::<B>::new(N_WITNESS, EXTENSION_COLUMNS, INDEX, SECURITY_BITS).unwrap();
        let mut rng = StdRng::seed_from_u64(seed);
        let (pp, setup) = pc.setup(&mut rng).unwrap();
        let witness = (0..N_WITNESS)
            .map(|index| B::from_u64(index as u64 + 1))
            .collect::<Vec<_>>();
        let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
        let point = (0..N_WITNESS.ilog2() as usize)
            .map(|index| B::Extension::from_base(B::from_u64(index as u64 + 3)))
            .collect::<Vec<_>>();
        let (value, proof) = pc.open(&pp, &setup, &commitment, &point, cache).unwrap();
        (pc, pp, setup, commitment, point, value, proof)
    }

    fn check_end_to_end<B: ShortBaseField>(seed: u64) {
        let (pc, pp, setup, commitment, point, value, proof) = fixture::<B>(seed);
        let levels = pp.sequence.codes().len();
        assert_eq!(pc.recursive_index(), 2);
        assert!(pp.sequence.codes().iter().all(|code| code.index() == 2));
        assert_eq!(proof.rounds.len(), levels - 1);
        assert!(proof.first_carry_root.is_some());
        assert!(proof.rounds.iter().all(|round| round.carry_rows.is_some()));
        let expected_base_len = if pp.derived_parameters().is_direct_interleaved() {
            pp.sequence.codes()[0].message_len()
        } else {
            pp.sequence.codes()[0].message_len() * pp.sequence.switch_ratio()
        };
        assert_eq!(proof.base_vector.len(), expected_base_len);
        assert!(pc
            .verify(&pp, &setup, &commitment, &point, value, &proof)
            .unwrap());

        let encoded = proof.to_bytes().unwrap();
        assert_eq!(encoded.len(), proof.encoded_len());
        let decoded = ShortQaNonaccProof::<B>::from_bytes(&encoded).unwrap();
        assert_eq!(decoded, proof);
        for legacy_magic in [b"QFSNACC2", b"QFSNACC3"] {
            let mut legacy_bytes = encoded.clone();
            legacy_bytes[..8].copy_from_slice(legacy_magic);
            assert!(ShortQaNonaccProof::<B>::from_bytes(&legacy_bytes).is_err());
        }
        assert!(pc
            .verify(&pp, &setup, &commitment, &point, value, &decoded)
            .unwrap());
    }

    #[test]
    fn nonacc_accepts_mersenne31() {
        check_end_to_end::<Mersenne31>(211);
    }

    #[test]
    fn nonacc_accepts_goldilocks() {
        check_end_to_end::<Goldilocks>(223);
    }

    #[test]
    fn nonacc_accepts_rf_setup_mode() {
        check_end_to_end::<Prime65521>(227);
    }

    #[test]
    fn nonacc_rejects_tampering_rf_setup_mode() {
        check_tampering::<Prime65521>(241);
    }

    fn check_tampering<B: ShortBaseField>(seed: u64) {
        let (pc, pp, setup, commitment, point, value, proof) = fixture::<B>(seed);

        let mut changed_value = value;
        changed_value += B::Extension::one();
        assert!(!matches!(
            pc.verify(&pp, &setup, &commitment, &point, changed_value, &proof),
            Ok(true)
        ));

        let mut changed_response = proof.clone();
        changed_response.responses[0] += B::Extension::one();
        assert!(!matches!(
            pc.verify(&pp, &setup, &commitment, &point, value, &changed_response),
            Ok(true)
        ));

        let mut changed_first_root = proof.clone();
        changed_first_root.first_carry_root.as_mut().unwrap()[0] ^= 1;
        assert!(!matches!(
            pc.verify(&pp, &setup, &commitment, &point, value, &changed_first_root),
            Ok(true)
        ));

        let mut changed_setup_row = proof.clone();
        match &mut changed_setup_row.rounds[0].setup_rows {
            ShortQaSetupRows::Partial(queries) => queries[0].row[0] += B::one(),
            ShortQaSetupRows::AllRows {
                encoded_entries, ..
            } => encoded_entries[0] += B::one(),
        }
        assert!(!matches!(
            pc.verify(&pp, &setup, &commitment, &point, value, &changed_setup_row),
            Ok(true)
        ));

        let mut changed_carry_row = proof.clone();
        match changed_carry_row.rounds[0].carry_rows.as_mut().unwrap() {
            ShortQaExtensionRows::Partial(queries) => {
                queries[0].row[0] += B::Extension::one();
            }
            ShortQaExtensionRows::AllRows {
                encoded_entries, ..
            } => encoded_entries[0] += B::Extension::one(),
        }
        assert!(!matches!(
            pc.verify(&pp, &setup, &commitment, &point, value, &changed_carry_row),
            Ok(true)
        ));

        let mut changed_next_root = proof.clone();
        if let Some(root) = changed_next_root.rounds[0].next_carry_root.as_mut() {
            root[0] ^= 1;
            assert!(!matches!(
                pc.verify(&pp, &setup, &commitment, &point, value, &changed_next_root),
                Ok(true)
            ));
        }

        let mut changed_base = proof.clone();
        changed_base.base_vector[0] += B::Extension::one();
        assert!(!matches!(
            pc.verify(&pp, &setup, &commitment, &point, value, &changed_base),
            Ok(true)
        ));

        let mut truncated = proof.to_bytes().unwrap();
        truncated.pop();
        assert!(ShortQaNonaccProof::<B>::from_bytes(&truncated).is_err());
        let mut trailing = proof.to_bytes().unwrap();
        trailing.push(0);
        assert!(ShortQaNonaccProof::<B>::from_bytes(&trailing).is_err());
    }

    #[test]
    fn nonacc_binds_next_carry_and_terminal_before_row_selection() {
        fn check_binding_order<B: ShortBaseField>(seed: u64) {
            // Use large enough witness so partial row sampling is exercised.
            let pc = ShortQaNonaccPC::<B>::new(1 << 16, 16, 2, 8).unwrap();
            let mut rng = StdRng::seed_from_u64(seed);
            let (pp, setup) = pc.setup(&mut rng).unwrap();
            let witness = (0..1 << 16)
                .map(|index| B::from_u64(index as u64 + 1))
                .collect::<Vec<_>>();
            let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
            let point = (0..16)
                .map(|index| B::Extension::from_base(B::from_u64(index as u64 + 5)))
                .collect::<Vec<_>>();
            let (value, proof) = pc.open(&pp, &setup, &commitment, &point, cache).unwrap();
            assert!(pc
                .verify(&pp, &setup, &commitment, &point, value, &proof)
                .unwrap());

            // Verify that changing the next carry root changes the row-selection
            // challenge derived in the SAME round (before row authentication).
            let mut transcript_a = ShortTranscriptWriter::<B>::new();
            let mut transcript_b = ShortTranscriptWriter::<B>::new();
            let root_a = proof.rounds[0].next_carry_root.unwrap();
            let mut root_b = root_a;
            root_b[0] ^= 1;
            absorb_nonacc_next_carry_writer(
                NextLayerBinding::ExtensionRoot(root_a),
                &mut transcript_a,
            );
            absorb_nonacc_next_carry_writer(
                NextLayerBinding::ExtensionRoot(root_b),
                &mut transcript_b,
            );
            assert_ne!(
                transcript_a.challenge_digest(NONACC_ROW_SELECTION_LABEL),
                transcript_b.challenge_digest(NONACC_ROW_SELECTION_LABEL),
            );

            // Verify that tampering with next_carry_root or base_vector fails
            // verification even when all trailing base_vector responses are forged.
            let mut forged_root = proof.clone();
            forged_root.rounds[0].next_carry_root.as_mut().unwrap()[0] ^= 1;
            assert!(!matches!(
                pc.verify(&pp, &setup, &commitment, &point, value, &forged_root),
                Ok(true)
            ));

            let mut forged_terminal = proof.clone();
            let base_offset = forged_terminal.responses.len() - forged_terminal.base_vector.len();
            forged_terminal.base_vector[0] += B::Extension::one();
            forged_terminal.responses[base_offset] += B::Extension::one();
            assert!(!matches!(
                pc.verify(&pp, &setup, &commitment, &point, value, &forged_terminal),
                Ok(true)
            ));
        }
        check_binding_order::<Mersenne31>(307);
        check_binding_order::<Goldilocks>(311);
        check_binding_order::<Prime65521>(313);
        check_binding_order::<crate::qafold_short::Mersenne127>(317);
    }

    #[test]
    fn nonacc_rejects_tampering_mersenne31() {
        check_tampering::<Mersenne31>(229);
    }

    #[test]
    fn nonacc_rejects_tampering_goldilocks() {
        check_tampering::<Goldilocks>(233);
    }

    #[test]
    fn all_two_default_and_explicit_mixed_nonacc_are_parameter_bound() {
        fn check<B: ShortBaseField>() {
            let mixed = ShortQaNonaccPC::<B>::new_with_recursive_index(1024, 4, 2, 4, 8).unwrap();
            let all_two = ShortQaNonaccPC::<B>::new(1024, 4, 2, 8).unwrap();
            let (pp, setup) = mixed.setup(&mut StdRng::seed_from_u64(251)).unwrap();
            assert_eq!(mixed.recursive_index(), 4);
            assert!(pp.sequence.codes().iter().any(|code| code.index() == 4));
            let witness = (0..1024).map(|index| B::from_u64(index + 1)).collect();
            let (commitment, cache) = mixed.commit_owned(&pp, witness).unwrap();
            let point = (0..10).map(|index| B::Extension::from_base(B::from_u64(index + 3))).collect::<Vec<_>>();
            let (value, proof) = mixed.open(&pp, &setup, &commitment, &point, cache).unwrap();
            let decoded = ShortQaNonaccProof::<B>::from_bytes(&proof.to_bytes().unwrap()).unwrap();
            assert!(mixed.verify(&pp, &setup, &commitment, &point, value, &decoded).unwrap());
            assert!(!matches!(all_two.verify(&pp, &setup, &commitment, &point, value, &decoded), Ok(true)));
        }
        check::<crate::qafold_short::Mersenne127>();
        check::<Goldilocks>();
        check::<Mersenne31>();
    }

    #[test]
    fn nonacc_matches_separate_pipeline_claim_value() {
        type B = Mersenne31;
        let separate =
            ShortQaFoldPC::<B>::new(N_WITNESS, EXTENSION_COLUMNS, INDEX, SECURITY_BITS).unwrap();
        let nonacc =
            ShortQaNonaccPC::<B>::new(N_WITNESS, EXTENSION_COLUMNS, INDEX, SECURITY_BITS).unwrap();
        let mut rng = StdRng::seed_from_u64(239);
        let (pp, setup) = nonacc.setup(&mut rng).unwrap();
        let witness = (0..N_WITNESS)
            .map(|index| B::from_u64(index as u64 + 7))
            .collect::<Vec<_>>();
        let point = (0..N_WITNESS.ilog2() as usize)
            .map(|index| {
                <B as ShortBaseField>::Extension::from_base(B::from_u64(index as u64 + 11))
            })
            .collect::<Vec<_>>();

        let (commitment, cache) = separate.commit_owned(&pp, witness.clone()).unwrap();
        let (nonacc_commitment, nonacc_cache) = nonacc.commit_owned(&pp, witness).unwrap();
        assert_eq!(nonacc_commitment.root, commitment.root);
        assert_eq!(nonacc_cache.n_ext_rows, cache.n_ext_rows);
        assert_eq!(nonacc_cache.n_cols, cache.n_cols);
        assert_eq!(nonacc_cache.encoded_entries, cache.encoded_entries);
        let (separate_value, opening, reduction) = separate
            .open_with_reduction(&pp, &commitment, &point, cache)
            .unwrap();
        let decide = separate.prove_decide(&pp, &setup, &reduction).unwrap();
        let verifier_reduction = separate
            .verify_opening_reduction(&pp, &commitment, &point, separate_value, &opening)
            .unwrap();
        assert!(verifier_reduction.ok);
        assert!(separate
            .verify_decide(&pp, &setup, &verifier_reduction, &decide)
            .unwrap());

        let (nonacc_value, nonacc_proof) = nonacc
            .open(&pp, &setup, &nonacc_commitment, &point, nonacc_cache)
            .unwrap();
        assert_eq!(nonacc_value, separate_value);
        assert!(nonacc
            .verify(
                &pp,
                &setup,
                &commitment,
                &point,
                nonacc_value,
                &nonacc_proof
            )
            .unwrap());

        let separate_bytes = opening.encoded_len() + decide.encoded_len();
        let nonacc_bytes = nonacc_proof.encoded_len();
        assert!(
            nonacc_bytes < separate_bytes,
            "merged proof ({nonacc_bytes} bytes) should be smaller than opening plus Decide ({separate_bytes} bytes)"
        );
    }
}

#[cfg(test)]
#[path = "m127_tests.rs"]
mod m127_tests;
