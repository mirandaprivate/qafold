//! Authenticated QAFold openings for short-prime-field witnesses.
//!
//! The top codeword is stored over the short base field. The first Freivalds
//! fold packs the base-field columns into the extension field, and every lower
//! recursive round operates over that extension field. Generator claims are
//! discharged directly from the public QA parameters in this standalone
//! opening implementation; a later Decide integration can replace those
//! direct checks with setup-committed `H_j` reductions without changing the
//! commitment or opening wire format.

use core::marker::PhantomData;

use ark_std::{rand::RngCore, vec, vec::Vec};
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::qafold::{QAFOLD_RECURSIVE_INDEX, QAFOLD_TOP_INDEX};
use crate::qafold_short::{
    ShortBaseField, ShortExtensionField, ShortFieldElement, ShortQaCode, ShortQaFold,
};

const DIGEST_BYTES: usize = 32;
const PROOF_MAGIC: &[u8; 8] = b"QFSHORT4";
const TRANSCRIPT_DOMAIN: &[u8] = b"brakefold/qafold-short-pcs/v4-blake3";
const LEAF_BASE_DOMAIN: &[u8] = b"qafold-short/base-row/blake3-v2";
const LEAF_EXTENSION_DOMAIN: &[u8] = b"qafold-short/extension-row/blake3-v2";
const INNER_DOMAIN: &[u8] = b"qafold-short/merkle-inner/blake3-v2";
const TERMINAL_VECTOR_DOMAIN: &[u8] = b"qafold-short/terminal-vector/v1";
const TRANSCRIPT_SOUNDNESS_SLACK_BITS: usize = 16;

/// Initializes and encodes each column on the same worker (NUMA first touch).
/// Workers need external CPU binding for stable socket placement.
pub fn encode_columns_first_touch<F: ShortFieldElement>(
    input: &[F], rows: usize, encoded_rows: usize,
    encode: impl Fn(&[F], &mut [F]) -> Result<(), Error> + Sync,
) -> Result<Vec<F>, Error> {
    if rows == 0 || encoded_rows == 0 || input.is_empty() || input.len() % rows != 0 {
        return Err(Error::EncodingError);
    }
    let len = (input.len() / rows).checked_mul(encoded_rows).ok_or(Error::EncodingError)?;
    let mut output: Vec<F> = Vec::with_capacity(len);
    let initialize = |(dst, src): (&mut [std::mem::MaybeUninit<F>], &[F])| {
        for value in dst.iter_mut() { value.write(F::zero()); }
        // Every slot has been initialized. F is Copy, so partial errors/panics
        // cannot leak a destructor; the vector retains length zero until success.
        let initialized = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<F>(), dst.len())
        };
        encode(src, initialized)
    };
    #[cfg(feature = "parallel")]
    output.spare_capacity_mut()[..len].par_chunks_mut(encoded_rows)
        .zip(input.par_chunks(rows)).try_for_each(initialize)?;
    #[cfg(not(feature = "parallel"))]
    output.spare_capacity_mut()[..len].chunks_mut(encoded_rows)
        .zip(input.chunks(rows)).try_for_each(initialize)?;
    // All len entries are initialized and all encoding jobs have joined.
    unsafe { output.set_len(len); }
    Ok(output)
}

/// A BLAKE3 Merkle root binding one encoded matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShortQaFoldCommitment {
    /// Root digest of the row-oriented codeword tree.
    pub root: [u8; DIGEST_BYTES],
}

/// Public parameters for one short-field witness shape.
#[derive(Clone, Debug)]
pub struct ShortQaFoldParameters<B: ShortBaseField> {
    /// Complete QA sequence from the constant-size base to the top code.
    pub sequence: ShortQaFold<B>,
    /// Base-field random-foldable sources used by every recursive code switch.
    derived_parameters: ShortQaDerivedParameters<B>,
    /// Soundness target used to compute every query count.
    pub security_bits: usize,
    /// Digest binding the field, shape, soundness, QA generators, and RFC sources.
    pub parameter_digest: [u8; DIGEST_BYTES],
    validated_parameter_digest: [u8; DIGEST_BYTES],
    validated_generator_digest: [u8; DIGEST_BYTES],
    validated_derived_digest: [u8; DIGEST_BYTES],
    setup_digest: [u8; DIGEST_BYTES],
    validated_setup_digest: [u8; DIGEST_BYTES],
}

impl<B: ShortBaseField> ShortQaFoldParameters<B> {
    /// Returns the immutable base-field RFC sources used by recursive switches.
    pub fn derived_parameters(&self) -> &ShortQaDerivedParameters<B> {
        &self.derived_parameters
    }

    /// Returns the digest binding all ordered setup roots and shapes.
    pub fn setup_digest(&self) -> [u8; DIGEST_BYTES] {
        self.setup_digest
    }
}

/// Prover state retained after committing to the top codeword.
pub struct ShortQaFoldCommitmentCache<B: ShortBaseField> {
    encoded_entries: Vec<B>,
    n_ext_rows: usize,
    n_cols: usize,
    row_major: bool,
    tree: Blake3MerkleTree,
}

/// One BLAKE3 authentication path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShortQaMerklePath {
    /// Sibling digests ordered from the leaf level to the root.
    pub siblings: Vec<[u8; DIGEST_BYTES]>,
}

/// One authenticated top-level row over the short base field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShortQaBaseRowQuery<B: ShortBaseField> {
    /// Complete encoded row containing all base-field columns.
    pub row: Vec<B>,
    /// Authentication path for the row.
    pub path: ShortQaMerklePath,
}

/// One authenticated recursive row over the extension field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShortQaExtensionRowQuery<B: ShortBaseField> {
    /// Complete encoded row containing all extension-field columns.
    pub row: Vec<B::Extension>,
    /// Authentication path for the row.
    pub path: ShortQaMerklePath,
}

/// Authenticated data for the first, base-field round.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShortQaBaseRound<B: ShortBaseField> {
    /// Partial Merkle openings or one compact complete codeword.
    pub rows: ShortQaBaseRows<B>,
}

/// Authenticated top-round payload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ShortQaBaseRows<B: ShortBaseField> {
    /// Independently authenticated sampled rows.
    Partial(Vec<ShortQaBaseRowQuery<B>>),
    /// Complete column-major codeword used when the distance bound queries all rows.
    AllRows {
        /// Flattened column-major encoded matrix.
        encoded_entries: Vec<B>,
        /// Number of encoded rows.
        n_rows: usize,
        /// Number of base-field columns.
        n_cols: usize,
    },
}

/// Authenticated data for one lower extension-field round.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShortQaExtensionRound<B: ShortBaseField> {
    /// Merkle root of this recursively committed codeword.
    pub root: [u8; DIGEST_BYTES],
    /// Partial Merkle openings or one compact complete codeword.
    pub rows: ShortQaExtensionRows<B>,
}

/// Authenticated recursive-round payload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ShortQaExtensionRows<B: ShortBaseField> {
    /// Independently authenticated sampled rows.
    Partial(Vec<ShortQaExtensionRowQuery<B>>),
    /// Complete column-major extension codeword for an all-row query.
    AllRows {
        /// Flattened column-major encoded matrix.
        encoded_entries: Vec<B::Extension>,
        /// Number of encoded rows.
        n_rows: usize,
        /// Number of extension-field columns.
        n_cols: usize,
    },
}

/// A compact recursive short-field QAFold opening.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShortQaFoldOpeningProof<B: ShortBaseField> {
    /// Prover responses consumed by the Fiat--Shamir reductions.
    pub responses: Vec<B::Extension>,
    /// Authenticated rows from the top base-field codeword.
    pub top_round: ShortQaBaseRound<B>,
    /// Authenticated rows and roots for all remaining rounds.
    pub extension_rounds: Vec<ShortQaExtensionRound<B>>,
    /// Directly revealed terminal folded vector.
    pub base_vector: Vec<B::Extension>,
}

/// One non-base QA generator claim deferred by opening verification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShortQaPendingHClaim<E> {
    /// QA sequence level that produced this generator claim.
    pub level: usize,
    /// Claimed generator-matrix MLE value.
    pub value: E,
    /// MLE point on the encoded-row dimension.
    pub left_point: Vec<E>,
    /// MLE point on the message-row dimension.
    pub right_point: Vec<E>,
}

/// Result of replaying the compact opening before Decide-style H checks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShortQaFoldVerificationReduction<E> {
    /// Whether all transcript, Merkle, folding, and terminal checks accepted.
    pub ok: bool,
    /// Non-base public-generator claims left for direct or setup-committed checks.
    pub pending_h_claims: Vec<ShortQaPendingHClaim<E>>,
}

impl<B: ShortBaseField> ShortQaFoldOpeningProof<B> {
    /// Returns the exact canonical wire length of this proof.
    pub fn encoded_len(&self) -> usize {
        let extension_bytes = B::Extension::canonical_byte_len();
        let responses = 8 + self.responses.len() * extension_bytes;
        let top = encoded_base_rows_len::<B>(&self.top_round.rows);
        let extension_rounds = 8 + self
            .extension_rounds
            .iter()
            .map(|round| DIGEST_BYTES + encoded_extension_rows_len::<B>(&round.rows))
            .sum::<usize>();
        PROOF_MAGIC.len()
            + responses
            + top
            + extension_rounds
            + 8
            + self.base_vector.len() * extension_bytes
    }

    /// Serializes this proof using fixed-width canonical field encodings.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Error> {
        let mut output = Vec::with_capacity(self.encoded_len());
        output.extend_from_slice(PROOF_MAGIC);
        write_len(&mut output, self.responses.len())?;
        for value in &self.responses {
            write_extension::<B>(&mut output, *value)?;
        }
        write_base_rows::<B>(&mut output, &self.top_round.rows)?;
        write_len(&mut output, self.extension_rounds.len())?;
        for round in &self.extension_rounds {
            output.extend_from_slice(&round.root);
            write_extension_rows::<B>(&mut output, &round.rows)?;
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
        if reader.take(PROOF_MAGIC.len())? != PROOF_MAGIC {
            return Err(Error::InvalidCommitment);
        }
        let responses_len = reader.read_len()?;
        let extension_bytes = B::Extension::canonical_byte_len();
        if responses_len > reader.remaining() / extension_bytes {
            return Err(Error::InvalidCommitment);
        }
        let mut responses = reserve_decode_vec(responses_len)?;
        for _ in 0..responses_len {
            responses.push(reader.read_extension::<B>()?);
        }
        let top_rows = reader.read_base_rows::<B>()?;
        let extension_rounds_len = reader.read_len()?;
        let minimum_round_bytes = DIGEST_BYTES + 1;
        if extension_rounds_len > reader.remaining().saturating_sub(8) / minimum_round_bytes {
            return Err(Error::InvalidCommitment);
        }
        let mut extension_rounds = reserve_decode_vec(extension_rounds_len)?;
        for _ in 0..extension_rounds_len {
            let root: [u8; DIGEST_BYTES] = reader
                .take(DIGEST_BYTES)?
                .try_into()
                .map_err(|_| Error::InvalidCommitment)?;
            let rows = reader.read_extension_rows::<B>()?;
            extension_rounds.push(ShortQaExtensionRound { root, rows });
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
            extension_rounds,
            base_vector,
        })
    }

    /// Returns the authenticated query count for every round, top first.
    pub fn round_query_counts(&self) -> Vec<usize> {
        let mut counts = Vec::with_capacity(1 + self.extension_rounds.len());
        counts.push(base_rows_query_count(&self.top_round.rows));
        counts.extend(
            self.extension_rounds
                .iter()
                .map(|round| extension_rows_query_count(&round.rows)),
        );
        counts
    }
}

/// A self-contained short-prime-field QAFold commitment facade.
pub struct ShortQaFoldPC<B: ShortBaseField> {
    /// Number of base-field elements in the witness.
    pub n_witness: usize,
    /// Number of extension-field columns after the first fold.
    pub extension_columns: usize,
    /// Top-level QA inverse rate, fixed to two.
    pub index: usize,
    /// Inverse rate below the field-selected top levels, either two or four.
    pub recursive_index: usize,
    /// Target soundness in bits.
    pub security_bits: usize,
    _marker: PhantomData<B>,
}

impl<B: ShortBaseField> ShortQaFoldPC<B> {
    /// Constructs a PCS for a fixed witness shape.
    pub fn new(
        n_witness: usize,
        extension_columns: usize,
        index: usize,
        security_bits: usize,
    ) -> Result<Self, Error> {
        Self::new_with_recursive_index(
            n_witness, extension_columns, index, QAFOLD_RECURSIVE_INDEX, security_bits,
        )
    }

    /// Constructs a PCS with inverse rate two or four below the field-selected top levels.
    pub fn new_with_recursive_index(
        n_witness: usize,
        extension_columns: usize,
        index: usize,
        recursive_index: usize,
        security_bits: usize,
    ) -> Result<Self, Error> {
        let extension_capacity_bits =
            ((B::MODULUS as f64).log2() * B::EXTENSION_DEGREE as f64).floor() as usize;
        let maximum_security_bits =
            extension_capacity_bits.saturating_sub(TRANSCRIPT_SOUNDNESS_SLACK_BITS);
        if n_witness == 0
            || !n_witness.is_power_of_two()
            || extension_columns <= 1
            || !extension_columns.is_power_of_two()
            || index != QAFOLD_TOP_INDEX
            || !matches!(recursive_index, 2 | 4)
            || security_bits == 0
        {
            return Err(Error::EncodingError);
        }
        if security_bits > maximum_security_bits {
            return Err(Error::InvalidParameters(format!(
                "requested {security_bits}-bit soundness exceeds the short-field transcript limit of {maximum_security_bits} bits"
            )));
        }
        let base_columns = extension_columns
            .checked_mul(B::EXTENSION_DEGREE)
            .ok_or(Error::EncodingError)?;
        if n_witness % base_columns != 0 {
            return Err(Error::EncodingError);
        }
        Ok(Self {
            n_witness,
            extension_columns,
            index,
            recursive_index,
            security_bits,
            _marker: PhantomData,
        })
    }

    /// Samples the QA sequence and commits its fixed base-field setup matrices.
    pub fn setup<R: RngCore>(
        &self,
        rng: &mut R,
    ) -> Result<(ShortQaFoldParameters<B>, ShortQaFoldSetupCommitments<B>), Error> {
        let mut seed = [0u8; DIGEST_BYTES];
        rng.fill_bytes(&mut seed);
        let sequence = ShortQaFold::new_with_recursive_index(
            self.n_witness, self.extension_columns, self.index, self.recursive_index, seed,
        )?;
        let derived_parameters = setup::sample_short_derived_parameters(&sequence, rng)?;
        let setup_commitments =
            setup::build_short_setup_commitments(&sequence, &derived_parameters)?;
        let validated_derived_digest = derived_parameters.digest();
        let validated_setup_digest = setup_commitments.setup_digest();
        let parameter_digest = parameter_digest::<B>(
            &sequence,
            &validated_derived_digest,
            &validated_setup_digest,
            self.n_witness,
            self.extension_columns,
            self.index,
            self.security_bits,
        )?;
        let validated_generator_digest = sequence.generator_digest();
        Ok((
            ShortQaFoldParameters {
                sequence,
                derived_parameters,
                security_bits: self.security_bits,
                parameter_digest,
                validated_parameter_digest: parameter_digest,
                validated_generator_digest,
                validated_derived_digest,
                setup_digest: validated_setup_digest,
                validated_setup_digest,
            },
            setup_commitments,
        ))
    }

    /// Commits to an owned column-major base-field witness.
    pub fn commit_owned(
        &self,
        pp: &ShortQaFoldParameters<B>,
        witness: Vec<B>,
    ) -> Result<(ShortQaFoldCommitment, ShortQaFoldCommitmentCache<B>), Error> {
        validate_parameters(self, pp)?;
        if witness.len() != self.n_witness {
            return Err(Error::EncodingError);
        }
        let code = pp.sequence.top_code()?;
        let n_rows = code.message_len();
        let n_ext_rows = code.codeword_len()?;
        let n_cols = pp.sequence.base_columns()?;
        if witness.len() != n_rows.checked_mul(n_cols).ok_or(Error::EncodingError)? {
            return Err(Error::EncodingError);
        }

        #[cfg(feature = "parallel")]
        if prefer_row_commit::<B>() {
            return commit_row_owned(code, witness, n_cols);
        }

        let encoded_len = n_ext_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?;
        let encoded_entries = if std::env::var("QA_COLUMN_FIRST_TOUCH").as_deref() != Ok("0") {
            encode_columns_first_touch(&witness, n_rows, n_ext_rows,
                |message, encoded| code.encode_base_into(message, encoded))?
        } else {
        let mut encoded_entries = vec![B::zero(); encoded_len];
        #[cfg(feature = "parallel")]
        encoded_entries
            .par_chunks_mut(n_ext_rows)
            .zip(witness.par_chunks(n_rows))
            .try_for_each(|(encoded, message)| code.encode_base_into(message, encoded))?;
        #[cfg(not(feature = "parallel"))]
        encoded_entries
            .chunks_mut(n_ext_rows)
            .zip(witness.chunks(n_rows))
            .try_for_each(|(encoded, message)| code.encode_base_into(message, encoded))?;
        encoded_entries
        };
        drop(witness);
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

    /// Checks that setup commitments belong to these validated public parameters.
    pub fn validate_setup_commitments(
        &self,
        pp: &ShortQaFoldParameters<B>,
        setup_commitments: &ShortQaFoldSetupCommitments<B>,
    ) -> Result<(), Error> {
        validate_parameters(self, pp)?;
        validate_setup_aggregate(pp, setup_commitments)
    }

    /// Produces a recursive opening and returns its public claimed value.
    pub fn open(
        &self,
        pp: &ShortQaFoldParameters<B>,
        commitment: &ShortQaFoldCommitment,
        point: &[B::Extension],
        cache: ShortQaFoldCommitmentCache<B>,
    ) -> Result<(B::Extension, ShortQaFoldOpeningProof<B>), Error> {
        let (claimed_value, proof, _) = self.open_with_reduction(pp, commitment, point, cache)?;
        Ok((claimed_value, proof))
    }

    /// Produces an opening together with the prover-local reduction consumed by Decide.
    ///
    /// The reduction is not serialized into the opening proof. Returning it here avoids
    /// replaying Merkle verification merely to recover the generator claims that the
    /// opening prover already computed.
    pub fn open_with_reduction(
        &self,
        pp: &ShortQaFoldParameters<B>,
        commitment: &ShortQaFoldCommitment,
        point: &[B::Extension],
        cache: ShortQaFoldCommitmentCache<B>,
    ) -> Result<
        (
            B::Extension,
            ShortQaFoldOpeningProof<B>,
            ShortQaFoldVerificationReduction<B::Extension>,
        ),
        Error,
    > {
        validate_parameters(self, pp)?;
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
        let opening_vector = base_systematic_row_projection_with_layout::<B>(
            &cache.encoded_entries,
            cache.n_ext_rows,
            top_rows,
            top_cols,
            &row_weights,
            cache.row_major,
        )?;
        let claimed_value = inner_product(&opening_vector, &col_weights)?;

        let mut transcript = ShortTranscriptWriter::<B>::new();
        transcript.absorb_digest(b"parameters", &pp.parameter_digest);
        transcript.absorb_digest(b"commitment", &commitment.root);
        transcript.absorb_extensions(b"point", point)?;
        transcript.absorb_extension(b"claimed-value", claimed_value)?;

        let levels = pp.sequence.codes().len();
        let top_level = levels.saturating_sub(1);
        let proximity_rf_layers = pp.sequence.proximity_rf_layers();
        let next_code = top_level
            .checked_sub(1)
            .and_then(|level| pp.sequence.codes().get(level));
        let (top_round, mut terminal_vector, top_reduction, mut prepared_round) =
            prove_base_round::<B>(
                top_code,
                next_code,
                self.extension_columns,
                pp.security_bits,
                proximity_rf_layers,
                commitment.root,
                cache,
                point,
                opening_vector,
                row_weights,
                claimed_value,
                &mut transcript,
            )?;
        let mut pending_h_claims = Vec::with_capacity(top_level);
        if top_level == 0 {
            if top_code.evaluate_generator_mle_extension(
                &top_reduction.generator_left_point,
                &top_reduction.generator_right_point,
            )? != top_reduction.generator_value
            {
                return Err(Error::InvalidCommitment);
            }
        } else {
            pending_h_claims.push(top_reduction.pending_claim(top_level));
        }
        let mut next_value = top_reduction.next_value;
        let mut next_point = top_reduction.next_point;

        let mut extension_rounds = Vec::with_capacity(levels.saturating_sub(1));
        for level in (0..levels.saturating_sub(1)).rev() {
            let code = pp.sequence.codes().get(level).ok_or(Error::EncodingError)?;
            let cols = self.extension_columns;
            if terminal_vector.is_some() {
                return Err(Error::EncodingError);
            }
            let (root, round_cache) = prepared_round.take().ok_or(Error::InvalidCommitment)?;
            let next_code = level
                .checked_sub(1)
                .and_then(|next_level| pp.sequence.codes().get(next_level));
            let (round, next_terminal_vector, reduction, next_prepared_round) =
                prove_extension_round::<B>(
                    code,
                    next_code,
                    cols,
                    pp.security_bits,
                    proximity_rf_layers,
                    root,
                    round_cache,
                    &next_point,
                    next_value,
                    &mut transcript,
                )?;
            extension_rounds.push(round);
            if level == 0 {
                if code.evaluate_generator_mle_extension(
                    &reduction.generator_left_point,
                    &reduction.generator_right_point,
                )? != reduction.generator_value
                {
                    return Err(Error::InvalidCommitment);
                }
            } else {
                pending_h_claims.push(reduction.pending_claim(level));
            }
            terminal_vector = next_terminal_vector;
            next_value = reduction.next_value;
            next_point = reduction.next_point;
            prepared_round = next_prepared_round;
        }

        let terminal_vector = terminal_vector.ok_or(Error::InvalidCommitment)?;
        if prepared_round.is_some()
            || terminal_vector.is_empty()
            || !terminal_vector.len().is_power_of_two()
            || next_point.len() != terminal_vector.len().ilog2() as usize
            || mle_eval(&terminal_vector, &next_point) != Some(next_value)
        {
            return Err(Error::InvalidCommitment);
        }
        let proof = ShortQaFoldOpeningProof {
            responses: transcript.responses,
            top_round,
            extension_rounds,
            base_vector: terminal_vector,
        };
        Ok((
            claimed_value,
            proof,
            ShortQaFoldVerificationReduction {
                ok: true,
                pending_h_claims,
            },
        ))
    }

    /// Verifies the opening reduction and defers non-base public-generator claims.
    ///
    /// This scope mirrors `QaFoldPC::verify`: all queried rows, Freivalds folds,
    /// LiteBullet reductions, and the terminal vector are checked, while the
    /// non-base `H_j` claims are returned for a Decide phase or direct checking.
    pub fn verify_opening_reduction(
        &self,
        pp: &ShortQaFoldParameters<B>,
        commitment: &ShortQaFoldCommitment,
        point: &[B::Extension],
        claimed_value: B::Extension,
        proof: &ShortQaFoldOpeningProof<B>,
    ) -> Result<ShortQaFoldVerificationReduction<B::Extension>, Error> {
        let rejected = || ShortQaFoldVerificationReduction {
            ok: false,
            pending_h_claims: Vec::new(),
        };
        if validate_parameters(self, pp).is_err()
            || point.len() != self.n_witness.ilog2() as usize
            || proof.extension_rounds.len() != pp.sequence.codes().len().saturating_sub(1)
        {
            return Ok(rejected());
        }
        let mut transcript = ShortTranscriptReader::<B>::new(&proof.responses);
        transcript.absorb_digest(b"parameters", &pp.parameter_digest);
        transcript.absorb_digest(b"commitment", &commitment.root);
        transcript.absorb_extensions(b"point", point)?;
        transcript.absorb_extension(b"claimed-value", claimed_value)?;

        let top_code = pp.sequence.top_code()?;
        let top_cols = pp.sequence.base_columns()?;
        let top_level = pp.sequence.codes().len().saturating_sub(1);
        let proximity_rf_layers = pp.sequence.proximity_rf_layers();
        let mut pending_h_claims = Vec::with_capacity(top_level);
        let top_next_binding = if top_level == 0 {
            NextLayerBinding::TerminalVector(hash_terminal_vector::<B>(&proof.base_vector)?)
        } else {
            let root = proof
                .extension_rounds
                .first()
                .ok_or(Error::InvalidCommitment)?
                .root;
            NextLayerBinding::ExtensionRoot(root)
        };
        let top_reduction = match verify_base_round::<B>(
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
        )? {
            Some(reduction) => reduction,
            None => return Ok(rejected()),
        };
        if top_level == 0 {
            if top_code.evaluate_generator_mle_extension(
                &top_reduction.generator_left_point,
                &top_reduction.generator_right_point,
            )? != top_reduction.generator_value
            {
                return Ok(rejected());
            }
        } else {
            pending_h_claims.push(top_reduction.pending_claim(top_level));
        }
        let mut expected_value = top_reduction.next_value;
        let mut current_point = top_reduction.next_point;

        let levels = pp.sequence.codes().len();
        for (round_index, level) in (0..levels.saturating_sub(1)).rev().enumerate() {
            let code = pp.sequence.codes().get(level).ok_or(Error::EncodingError)?;
            let proof_round = &proof.extension_rounds[round_index];
            let next_binding = if round_index + 1 < proof.extension_rounds.len() {
                NextLayerBinding::ExtensionRoot(proof.extension_rounds[round_index + 1].root)
            } else {
                NextLayerBinding::TerminalVector(hash_terminal_vector::<B>(&proof.base_vector)?)
            };
            let reduction = verify_extension_round::<B>(
                code,
                pp.security_bits,
                proximity_rf_layers,
                self.extension_columns,
                &current_point,
                expected_value,
                next_binding,
                proof_round,
                &mut transcript,
            )?;
            let Some(reduction) = reduction else {
                return Ok(rejected());
            };
            if level == 0 {
                if code.evaluate_generator_mle_extension(
                    &reduction.generator_left_point,
                    &reduction.generator_right_point,
                )? != reduction.generator_value
                {
                    return Ok(rejected());
                }
            } else {
                pending_h_claims.push(reduction.pending_claim(level));
            }
            expected_value = reduction.next_value;
            current_point = reduction.next_point;
        }

        if proof.base_vector.is_empty()
            || !proof.base_vector.len().is_power_of_two()
            || current_point.len() != proof.base_vector.len().ilog2() as usize
            || mle_eval(&proof.base_vector, &current_point) != Some(expected_value)
        {
            return Ok(rejected());
        }
        Ok(ShortQaFoldVerificationReduction {
            ok: transcript.is_exhausted(),
            pending_h_claims,
        })
    }

    /// Fully verifies an opening by directly discharging every public generator claim.
    pub fn verify(
        &self,
        pp: &ShortQaFoldParameters<B>,
        commitment: &ShortQaFoldCommitment,
        point: &[B::Extension],
        claimed_value: B::Extension,
        proof: &ShortQaFoldOpeningProof<B>,
    ) -> Result<bool, Error> {
        let reduction =
            self.verify_opening_reduction(pp, commitment, point, claimed_value, proof)?;
        if !reduction.ok {
            return Ok(false);
        }
        for claim in &reduction.pending_h_claims {
            let code = pp
                .sequence
                .codes()
                .get(claim.level)
                .ok_or(Error::EncodingError)?;
            if code.evaluate_generator_mle_extension(&claim.left_point, &claim.right_point)?
                != claim.value
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

struct ExtensionRoundCache<B: ShortBaseField> {
    encoded_entries: Vec<B::Extension>,
    n_ext_rows: usize,
    n_cols: usize,
    tree: Blake3MerkleTree,
}

type PreparedExtensionRound<B> = ([u8; DIGEST_BYTES], ExtensionRoundCache<B>);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NextLayerBinding {
    ExtensionRoot([u8; DIGEST_BYTES]),
    TerminalVector([u8; DIGEST_BYTES]),
}

#[derive(Clone, Debug)]
enum RowSelection {
    All(usize),
    Partial(Vec<usize>),
}

enum RowSelectionIter<'a> {
    All(core::ops::Range<usize>),
    Partial(core::iter::Copied<core::slice::Iter<'a, usize>>),
}

impl Iterator for RowSelectionIter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::All(rows) => rows.next(),
            Self::Partial(rows) => rows.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::All(rows) => rows.size_hint(),
            Self::Partial(rows) => rows.size_hint(),
        }
    }
}

impl ExactSizeIterator for RowSelectionIter<'_> {}

impl RowSelection {
    fn len(&self) -> usize {
        match self {
            Self::All(len) => *len,
            Self::Partial(rows) => rows.len(),
        }
    }

    fn is_all(&self) -> bool {
        matches!(self, Self::All(_))
    }

    fn partial(&self) -> Option<&[usize]> {
        match self {
            Self::All(_) => None,
            Self::Partial(rows) => Some(rows),
        }
    }

    fn iter(&self) -> RowSelectionIter<'_> {
        match self {
            Self::All(len) => RowSelectionIter::All(0..*len),
            Self::Partial(rows) => RowSelectionIter::Partial(rows.iter().copied()),
        }
    }
}

#[derive(Clone, Debug)]
struct VerifiedRound<E: ShortFieldElement> {
    next_value: E,
    next_point: Vec<E>,
    generator_value: E,
    generator_left_point: Vec<E>,
    generator_right_point: Vec<E>,
}

impl<E: ShortFieldElement> VerifiedRound<E> {
    fn pending_claim(&self, level: usize) -> ShortQaPendingHClaim<E> {
        ShortQaPendingHClaim {
            level,
            value: self.generator_value,
            left_point: self.generator_left_point.clone(),
            right_point: self.generator_right_point.clone(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Blake3MerkleTree {
    levels: Vec<Vec<[u8; DIGEST_BYTES]>>,
}

impl Blake3MerkleTree {
    pub(crate) fn from_leaves(leaves: Vec<[u8; DIGEST_BYTES]>) -> Result<Self, Error> {
        if leaves.is_empty() || !leaves.len().is_power_of_two() {
            return Err(Error::EncodingError);
        }
        let mut levels = vec![leaves];
        while levels.last().map(Vec::len).unwrap_or_default() > 1 {
            let children = levels.last().ok_or(Error::HashingError)?;
            #[cfg(feature = "parallel")]
            let parents = children
                .par_chunks_exact(2)
                .map(|pair| hash_inner(&pair[0], &pair[1]))
                .collect::<Vec<_>>();
            #[cfg(not(feature = "parallel"))]
            let parents = children
                .chunks_exact(2)
                .map(|pair| hash_inner(&pair[0], &pair[1]))
                .collect::<Vec<_>>();
            levels.push(parents);
        }
        Ok(Self { levels })
    }

    pub(crate) fn root(&self) -> [u8; DIGEST_BYTES] {
        self.levels
            .last()
            .and_then(|level| level.first())
            .copied()
            .unwrap_or([0u8; DIGEST_BYTES])
    }

    pub(crate) fn path(&self, mut index: usize) -> Result<ShortQaMerklePath, Error> {
        if index >= self.levels.first().map(Vec::len).unwrap_or_default() {
            return Err(Error::InvalidCommitment);
        }
        let mut siblings = Vec::with_capacity(self.levels.len().saturating_sub(1));
        for level in self.levels.iter().take(self.levels.len().saturating_sub(1)) {
            siblings.push(level[index ^ 1]);
            index >>= 1;
        }
        Ok(ShortQaMerklePath { siblings })
    }
}

fn prepare_next_layer<B: ShortBaseField>(
    next_code: Option<&ShortQaCode<B>>,
    extension_columns: usize,
    folded: &[B::Extension],
) -> Result<(NextLayerBinding, Option<PreparedExtensionRound<B>>), Error> {
    if let Some(code) = next_code {
        let rows = code.message_len();
        if folded.len()
            != rows
                .checked_mul(extension_columns)
                .ok_or(Error::EncodingError)?
        {
            return Err(Error::EncodingError);
        }
        let (root, cache) = commit_extension_matrix::<B>(code, folded, rows, extension_columns)?;
        Ok((NextLayerBinding::ExtensionRoot(root), Some((root, cache))))
    } else {
        Ok((
            NextLayerBinding::TerminalVector(hash_terminal_vector::<B>(folded)?),
            None,
        ))
    }
}

fn absorb_next_layer_writer<B: ShortBaseField>(
    transcript: &mut ShortTranscriptWriter<B>,
    binding: NextLayerBinding,
) {
    match binding {
        NextLayerBinding::ExtensionRoot(root) => {
            transcript.absorb_bytes(b"next-layer-kind", b"extension-root");
            transcript.absorb_digest(b"next-layer-binding", &root);
        }
        NextLayerBinding::TerminalVector(digest) => {
            transcript.absorb_bytes(b"next-layer-kind", b"terminal-vector");
            transcript.absorb_digest(b"next-layer-binding", &digest);
        }
    }
}

fn absorb_next_layer_reader<B: ShortBaseField>(
    transcript: &mut ShortTranscriptReader<B>,
    binding: NextLayerBinding,
) {
    match binding {
        NextLayerBinding::ExtensionRoot(root) => {
            transcript.absorb_bytes(b"next-layer-kind", b"extension-root");
            transcript.absorb_digest(b"next-layer-binding", &root);
        }
        NextLayerBinding::TerminalVector(digest) => {
            transcript.absorb_bytes(b"next-layer-kind", b"terminal-vector");
            transcript.absorb_digest(b"next-layer-binding", &digest);
        }
    }
}

fn prove_base_round<B: ShortBaseField>(
    code: &ShortQaCode<B>,
    next_code: Option<&ShortQaCode<B>>,
    extension_columns: usize,
    security_bits: usize,
    rf_layers: usize,
    root: [u8; DIGEST_BYTES],
    cache: ShortQaFoldCommitmentCache<B>,
    point: &[B::Extension],
    opening_vector: Vec<B::Extension>,
    row_weights: Vec<B::Extension>,
    value: B::Extension,
    transcript: &mut ShortTranscriptWriter<B>,
) -> Result<
    (
        ShortQaBaseRound<B>,
        Option<Vec<B::Extension>>,
        VerifiedRound<B::Extension>,
        Option<PreparedExtensionRound<B>>,
    ),
    Error,
> {
    prove_base_round_with_next_layer(
        code,
        security_bits,
        rf_layers,
        root,
        cache,
        point,
        opening_vector,
        row_weights,
        value,
        next_code.is_none(),
        |folded| prepare_next_layer::<B>(next_code, extension_columns, folded),
        transcript,
    )
}

/// Proves the top opening while binding the caller-selected next carry encoding.
/// The resulting witness evaluation is discharged by the consuming carry round.
#[allow(clippy::too_many_arguments)]
fn prove_base_round_with_next_layer<B: ShortBaseField, T>(
    code: &ShortQaCode<B>,
    security_bits: usize,
    rf_layers: usize,
    root: [u8; DIGEST_BYTES],
    cache: ShortQaFoldCommitmentCache<B>,
    point: &[B::Extension],
    opening_vector: Vec<B::Extension>,
    row_weights: Vec<B::Extension>,
    value: B::Extension,
    retain_folded: bool,
    prepare_next: impl FnOnce(&[B::Extension]) -> Result<(NextLayerBinding, Option<T>), Error>,
    transcript: &mut ShortTranscriptWriter<B>,
) -> Result<
    (
        ShortQaBaseRound<B>,
        Option<Vec<B::Extension>>,
        VerifiedRound<B::Extension>,
        Option<T>,
    ),
    Error,
> {
    let n_rows = code.message_len();
    let n_cols = cache.n_cols;
    let col_log = n_cols.ilog2() as usize;
    if cache.n_ext_rows != code.codeword_len()?
        || cache.encoded_entries.len() != cache.n_ext_rows * n_cols
        || point.len() != col_log + n_rows.ilog2() as usize
        || opening_vector.len() != n_cols
        || cache.tree.root() != root
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    transcript.absorb_digest(b"round-root", &root);
    for opening in &opening_vector {
        transcript.push_response(*opening)?;
    }
    let freivalds = (0..n_cols)
        .map(|_| transcript.challenge_extension(b"freivalds"))
        .collect::<Result<Vec<_>, _>>()?;
    let freivalds_value = inner_product(&opening_vector, &freivalds)?;
    let fold_started = std::env::var_os("QA_OPEN_TIMING").map(|_| std::time::Instant::now());
    let folded = base_systematic_fold_with_layout::<B>(
        &cache.encoded_entries,
        cache.n_ext_rows,
        n_rows,
        n_cols,
        &freivalds,
        cache.row_major,
    )?;
    if let Some(started) = fold_started {
        eprintln!(
            "[qa-open] detail=top_systematic_fold rows={n_rows} cols={n_cols} seconds={:.6}",
            started.elapsed().as_secs_f64()
        );
    }
    let next_started = std::env::var_os("QA_OPEN_TIMING").map(|_| std::time::Instant::now());
    let (next_binding, prepared_round) = prepare_next(&folded)?;
    if let Some(started) = next_started {
        eprintln!("[qa-open] detail=top_prepare_next seconds={:.6}", started.elapsed().as_secs_f64());
    }
    absorb_next_layer_writer(transcript, next_binding);
    let query_count = code.num_queries(security_bits, rf_layers, cache.n_ext_rows)?;
    let query_seed = transcript.challenge_digest(b"row-selection");
    let all_rows = query_count == cache.n_ext_rows;
    let selected_rows = if all_rows {
        RowSelection::All(cache.n_ext_rows)
    } else {
        RowSelection::Partial(sample_without_replacement(
            query_count,
            cache.n_ext_rows,
            query_seed,
        )?)
    };
    let (rows, sampled_values, unused_entries) = if all_rows {
        #[cfg(feature = "parallel")]
        let sampled_values = (0..cache.n_ext_rows)
            .into_par_iter()
            .map(|row| {
                mixed_row_inner_product_with_layout::<B>(
                    &cache.encoded_entries,
                    cache.n_ext_rows,
                    n_cols,
                    row,
                    &freivalds,
                    cache.row_major,
                )
            })
            .collect::<Result<Vec<_>, Error>>()?;
        #[cfg(not(feature = "parallel"))]
        let sampled_values = (0..cache.n_ext_rows)
            .map(|row| {
                mixed_row_inner_product_with_layout::<B>(
                    &cache.encoded_entries,
                    cache.n_ext_rows,
                    n_cols,
                    row,
                    &freivalds,
                    cache.row_major,
                )
            })
            .collect::<Result<Vec<_>, Error>>()?;
        (
            ShortQaBaseRows::AllRows {
                encoded_entries: base_wire_entries(
                    cache.encoded_entries, cache.n_ext_rows, n_cols, cache.row_major,
                ),
                n_rows: cache.n_ext_rows,
                n_cols,
            },
            sampled_values,
            None,
        )
    } else {
        #[cfg(feature = "parallel")]
        let queried_rows = {
            let selected_rows = selected_rows.partial().ok_or(Error::EncodingError)?;
            selected_rows
                .par_iter()
                .map(|&row| {
                    Ok(ShortQaBaseRowQuery {
                        row: base_encoded_row_with_layout(
                            &cache.encoded_entries,
                            cache.n_ext_rows,
                            n_cols,
                            row,
                            cache.row_major,
                        ),
                        path: cache.tree.path(row)?,
                    })
                })
                .collect::<Result<Vec<_>, Error>>()?
        };
        #[cfg(not(feature = "parallel"))]
        let queried_rows = {
            let selected_rows = selected_rows.partial().ok_or(Error::EncodingError)?;
            selected_rows
                .iter()
                .map(|&row| {
                    Ok(ShortQaBaseRowQuery {
                        row: base_encoded_row_with_layout(
                            &cache.encoded_entries,
                            cache.n_ext_rows,
                            n_cols,
                            row,
                            cache.row_major,
                        ),
                        path: cache.tree.path(row)?,
                    })
                })
                .collect::<Result<Vec<_>, Error>>()?
        };
        let sampled_values = queried_rows
            .iter()
            .map(|query| mixed_inner_product::<B>(&query.row, &freivalds))
            .collect::<Result<Vec<_>, _>>()?;
        // The query rows and authentication paths own their values. The original
        // codeword is no longer read, so its destruction can overlap reduction.
        (
            ShortQaBaseRows::Partial(queried_rows),
            sampled_values,
            Some(cache.encoded_entries),
        )
    };
    transcript.absorb_extensions(b"sampled-values", &sampled_values)?;
    let overlap_release = cfg!(feature = "parallel")
        && unused_entries.as_ref().is_some_and(|entries| {
            entries.len().saturating_mul(core::mem::size_of::<B>()) >= 1 << 20
        })
        && std::env::var("QA_OPEN_RELEASE_OVERLAP").as_deref() != Ok("0");
    let (terminal_vector, reduction) = reduce_while_releasing_cache(
        (unused_entries, cache.tree),
        overlap_release,
        || prove_round_reductions::<B>(
            code,
            point,
            value,
            &freivalds,
            freivalds_value,
            folded,
            row_weights,
            retain_folded,
            &selected_rows,
            &sampled_values,
            transcript,
        ),
    )?;
    Ok((
        ShortQaBaseRound { rows },
        terminal_vector,
        reduction,
        prepared_round,
    ))
}

/// Completes both cache destruction and reduction before returning to Open.
/// Only `reduction` can access the transcript. Rayon joins the release branch
/// even if reduction returns an error or unwinds; no work escapes prover timing.
fn reduce_while_releasing_cache<C: Send, R: Send>(
    cache: C,
    overlap: bool,
    reduction: impl FnOnce() -> R + Send,
) -> R {
    #[cfg(feature = "parallel")]
    let overlap = overlap && rayon::current_num_threads() > 1;
    #[cfg(not(feature = "parallel"))]
    let overlap = { let _ = overlap; false };
    let timing = std::env::var_os("QA_OPEN_TIMING").is_some();
    let joined_started = timing.then(std::time::Instant::now);
    let release = move || {
        let started = timing.then(std::time::Instant::now);
        drop(cache);
        if let Some(started) = started {
            eprintln!(
                "[qa-open] detail=top_cache_release_worker overlaps_reduction={overlap} seconds={:.6}",
                started.elapsed().as_secs_f64(),
            );
        }
    };
    #[cfg(feature = "parallel")]
    if overlap {
        let (_, result) = rayon::join(release, reduction);
        if let Some(started) = joined_started {
            eprintln!(
                "[qa-open] detail=top_release_and_reduction_joined overlaps=true seconds={:.6}",
                started.elapsed().as_secs_f64(),
            );
        }
        return result;
    }
    release();
    let result = reduction();
    if let Some(started) = joined_started {
        eprintln!(
            "[qa-open] detail=top_release_and_reduction_joined overlaps=false seconds={:.6}",
            started.elapsed().as_secs_f64(),
        );
    }
    result
}

fn prove_extension_round<B: ShortBaseField>(
    code: &ShortQaCode<B>,
    next_code: Option<&ShortQaCode<B>>,
    extension_columns: usize,
    security_bits: usize,
    rf_layers: usize,
    root: [u8; DIGEST_BYTES],
    cache: ExtensionRoundCache<B>,
    point: &[B::Extension],
    value: B::Extension,
    transcript: &mut ShortTranscriptWriter<B>,
) -> Result<
    (
        ShortQaExtensionRound<B>,
        Option<Vec<B::Extension>>,
        VerifiedRound<B::Extension>,
        Option<PreparedExtensionRound<B>>,
    ),
    Error,
> {
    let n_rows = code.message_len();
    let n_cols = cache.n_cols;
    let col_log = n_cols.ilog2() as usize;
    if cache.n_ext_rows != code.codeword_len()?
        || cache.encoded_entries.len() != cache.n_ext_rows * n_cols
        || point.len() != col_log + n_rows.ilog2() as usize
        || cache.tree.root() != root
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let row_weights = tensor_weights(&point[col_log..]);
    let opening_vector = extension_systematic_row_projection::<B>(
        &cache.encoded_entries,
        cache.n_ext_rows,
        n_rows,
        n_cols,
        &row_weights,
    )?;
    let column_weights = tensor_weights(&point[..col_log]);
    if inner_product(&opening_vector, &column_weights)? != value {
        return Err(Error::InvalidCommitment);
    }
    transcript.absorb_digest(b"round-root", &root);
    for opening in &opening_vector {
        transcript.push_response(*opening)?;
    }
    let freivalds = (0..n_cols)
        .map(|_| transcript.challenge_extension(b"freivalds"))
        .collect::<Result<Vec<_>, _>>()?;
    let freivalds_value = inner_product(&opening_vector, &freivalds)?;
    let folded = extension_systematic_fold::<B>(
        &cache.encoded_entries,
        cache.n_ext_rows,
        n_rows,
        n_cols,
        &freivalds,
    )?;
    let retain_folded = next_code.is_none();
    let (next_binding, prepared_round) =
        prepare_next_layer::<B>(next_code, extension_columns, &folded)?;
    absorb_next_layer_writer(transcript, next_binding);
    let query_count = code.num_queries(security_bits, rf_layers, cache.n_ext_rows)?;
    let query_seed = transcript.challenge_digest(b"row-selection");
    let all_rows = query_count == cache.n_ext_rows;
    let selected_rows = if all_rows {
        RowSelection::All(cache.n_ext_rows)
    } else {
        RowSelection::Partial(sample_without_replacement(
            query_count,
            cache.n_ext_rows,
            query_seed,
        )?)
    };
    let (rows, sampled_values) = if all_rows {
        #[cfg(feature = "parallel")]
        let sampled_values = (0..cache.n_ext_rows)
            .into_par_iter()
            .map(|row| {
                extension_row_inner_product::<B>(
                    &cache.encoded_entries,
                    cache.n_ext_rows,
                    n_cols,
                    row,
                    &freivalds,
                )
            })
            .collect::<Result<Vec<_>, Error>>()?;
        #[cfg(not(feature = "parallel"))]
        let sampled_values = (0..cache.n_ext_rows)
            .map(|row| {
                extension_row_inner_product::<B>(
                    &cache.encoded_entries,
                    cache.n_ext_rows,
                    n_cols,
                    row,
                    &freivalds,
                )
            })
            .collect::<Result<Vec<_>, Error>>()?;
        (
            ShortQaExtensionRows::AllRows {
                encoded_entries: cache.encoded_entries,
                n_rows: cache.n_ext_rows,
                n_cols,
            },
            sampled_values,
        )
    } else {
        #[cfg(feature = "parallel")]
        let queried_rows = {
            let selected_rows = selected_rows.partial().ok_or(Error::EncodingError)?;
            selected_rows
                .par_iter()
                .map(|&row| {
                    Ok(ShortQaExtensionRowQuery::<B> {
                        row: extension_encoded_row::<B>(
                            &cache.encoded_entries,
                            cache.n_ext_rows,
                            n_cols,
                            row,
                        ),
                        path: cache.tree.path(row)?,
                    })
                })
                .collect::<Result<Vec<_>, Error>>()?
        };
        #[cfg(not(feature = "parallel"))]
        let queried_rows = {
            let selected_rows = selected_rows.partial().ok_or(Error::EncodingError)?;
            selected_rows
                .iter()
                .map(|&row| {
                    Ok(ShortQaExtensionRowQuery::<B> {
                        row: extension_encoded_row::<B>(
                            &cache.encoded_entries,
                            cache.n_ext_rows,
                            n_cols,
                            row,
                        ),
                        path: cache.tree.path(row)?,
                    })
                })
                .collect::<Result<Vec<_>, Error>>()?
        };
        let sampled_values = queried_rows
            .iter()
            .map(|query| inner_product(&query.row, &freivalds))
            .collect::<Result<Vec<_>, _>>()?;
        (ShortQaExtensionRows::Partial(queried_rows), sampled_values)
    };
    transcript.absorb_extensions(b"sampled-values", &sampled_values)?;
    let (terminal_vector, reduction) = prove_round_reductions::<B>(
        code,
        point,
        value,
        &freivalds,
        freivalds_value,
        folded,
        row_weights,
        retain_folded,
        &selected_rows,
        &sampled_values,
        transcript,
    )?;
    Ok((
        ShortQaExtensionRound { root, rows },
        terminal_vector,
        reduction,
        prepared_round,
    ))
}

#[allow(clippy::too_many_arguments)]
fn prove_round_reductions<B: ShortBaseField>(
    code: &ShortQaCode<B>,
    point: &[B::Extension],
    _value: B::Extension,
    freivalds: &[B::Extension],
    freivalds_value: B::Extension,
    folded: Vec<B::Extension>,
    row_weights: Vec<B::Extension>,
    retain_folded: bool,
    selected_rows: &RowSelection,
    sampled_values: &[B::Extension],
    transcript: &mut ShortTranscriptWriter<B>,
) -> Result<(Option<Vec<B::Extension>>, VerifiedRound<B::Extension>), Error> {
    let n_rows = code.message_len();
    let n_ext_rows = code.codeword_len()?;
    let col_log = freivalds.len().ilog2() as usize;
    if freivalds.len() == 0
        || !freivalds.len().is_power_of_two()
        || point.len() != col_log + n_rows.ilog2() as usize
        || folded.len() != n_rows
        || row_weights.len() != n_rows
        || selected_rows.len() != sampled_values.len()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let selection_log = selected_rows.len().next_power_of_two().ilog2() as usize;
    let selection_point = (0..selection_log)
        .map(|_| transcript.challenge_extension(b"selection-left"))
        .collect::<Result<Vec<_>, _>>()?;
    let selection_weights = tensor_weights_prefix(&selection_point, selected_rows.len())?;
    let selected_value = inner_product(&selection_weights, sampled_values)?;
    let projection_started = std::env::var_os("QA_OPEN_TIMING").map(|_| std::time::Instant::now());
    let mut pi_left = vec![B::Extension::zero(); n_ext_rows];
    for (row, &weight) in selected_rows.iter().zip(&selection_weights) {
        let target = pi_left
            .get_mut(row)
            .ok_or(Error::InvalidNumberOfVariables)?;
        *target += weight;
    }
    let mut combined_left = code.generator_left_projection_extension(&pi_left)?;
    // Generator LiteBullet below retains the sparse query list instead of this
    // dense zero-padded vector. Its proof messages are exactly the same.
    drop(pi_left);
    if let Some(started) = projection_started {
        eprintln!("[qa-open] detail=generator_left_projection rows={n_rows} seconds={:.6}", started.elapsed().as_secs_f64());
    }
    let rho = transcript.challenge_extension(b"opening-batch")?;
    let combined_value = selected_value + rho * freivalds_value;
    #[cfg(feature = "parallel")]
    if combined_left.len() >= LITEBULLET_PARALLEL_MIN {
        combined_left.par_iter_mut().zip(row_weights.into_par_iter())
            .for_each(|(selection, opening)| *selection += rho * opening);
    } else {
        combined_left.iter_mut().zip(row_weights)
            .for_each(|(selection, opening)| *selection += rho * opening);
    }
    #[cfg(not(feature = "parallel"))]
    combined_left.iter_mut().zip(row_weights)
        .for_each(|(selection, opening)| *selection += rho * opening);
    let retained_folded = retain_folded.then(|| folded.clone());
    let message_reduction = prove_litebullet::<B>(
        combined_value,
        combined_left,
        folded,
        transcript,
        b"message-litebullet",
    )?;
    let opening_left_eval = tensor_inner_product(&point[col_log..], &message_reduction.a_point)?;
    let selection_left_eval = message_reduction.a_value - rho * opening_left_eval;
    let projection_started = std::env::var_os("QA_OPEN_TIMING").map(|_| std::time::Instant::now());
    let generator_right_input = tensor_weights(&message_reduction.a_point);
    let generator_right = code.generator_right_projection_extension(&generator_right_input)?;
    if let Some(started) = projection_started {
        eprintln!("[qa-open] detail=generator_right_projection rows={n_rows} seconds={:.6}", started.elapsed().as_secs_f64());
    }
    let generator_reduction = prove_sparse_litebullet::<B>(
        selection_left_eval,
        n_ext_rows,
        selected_rows,
        &selection_weights,
        generator_right,
        transcript,
        b"generator-litebullet",
    )?;
    Ok((
        retained_folded,
        VerifiedRound {
            next_value: message_reduction.b_value,
            next_point: message_reduction.b_point,
            generator_value: generator_reduction.b_value,
            generator_left_point: generator_reduction.b_point,
            generator_right_point: message_reduction.a_point,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn verify_base_round<B: ShortBaseField>(
    code: &ShortQaCode<B>,
    security_bits: usize,
    rf_layers: usize,
    root: [u8; DIGEST_BYTES],
    n_cols: usize,
    point: &[B::Extension],
    value: B::Extension,
    next_binding: NextLayerBinding,
    round: &ShortQaBaseRound<B>,
    transcript: &mut ShortTranscriptReader<B>,
) -> Result<Option<VerifiedRound<B::Extension>>, Error> {
    let n_rows = code.message_len();
    let n_ext_rows = code.codeword_len()?;
    let col_log = n_cols.ilog2() as usize;
    if n_cols == 0 || !n_cols.is_power_of_two() || point.len() != col_log + n_rows.ilog2() as usize
    {
        return Ok(None);
    }
    transcript.absorb_digest(b"round-root", &root);
    let opening_vector = (0..n_cols)
        .map(|_| transcript.read_response())
        .collect::<Result<Vec<_>, _>>()?;
    let column_weights = tensor_weights(&point[..col_log]);
    if inner_product(&opening_vector, &column_weights)? != value {
        return Ok(None);
    }
    let freivalds = (0..n_cols)
        .map(|_| transcript.challenge_extension(b"freivalds"))
        .collect::<Result<Vec<_>, _>>()?;
    let freivalds_value = inner_product(&opening_vector, &freivalds)?;
    absorb_next_layer_reader(transcript, next_binding);
    let query_count = code.num_queries(security_bits, rf_layers, n_ext_rows)?;
    let query_seed = transcript.challenge_digest(b"row-selection");
    let selected_rows = if query_count == n_ext_rows {
        RowSelection::All(n_ext_rows)
    } else {
        RowSelection::Partial(sample_without_replacement(
            query_count,
            n_ext_rows,
            query_seed,
        )?)
    };
    let Some(sampled_values) = authenticate_base_rows::<B>(
        &round.rows,
        &selected_rows,
        n_ext_rows,
        n_cols,
        &root,
        &freivalds,
    )?
    else {
        return Ok(None);
    };
    transcript.absorb_extensions(b"sampled-values", &sampled_values)?;
    verify_round_reductions::<B>(
        code,
        point,
        freivalds.len(),
        freivalds_value,
        &selected_rows,
        &sampled_values,
        transcript,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_extension_round<B: ShortBaseField>(
    code: &ShortQaCode<B>,
    security_bits: usize,
    rf_layers: usize,
    n_cols: usize,
    point: &[B::Extension],
    value: B::Extension,
    next_binding: NextLayerBinding,
    round: &ShortQaExtensionRound<B>,
    transcript: &mut ShortTranscriptReader<B>,
) -> Result<Option<VerifiedRound<B::Extension>>, Error> {
    let n_rows = code.message_len();
    let n_ext_rows = code.codeword_len()?;
    let col_log = n_cols.ilog2() as usize;
    if n_cols == 0 || !n_cols.is_power_of_two() || point.len() != col_log + n_rows.ilog2() as usize
    {
        return Ok(None);
    }
    transcript.absorb_digest(b"round-root", &round.root);
    let opening_vector = (0..n_cols)
        .map(|_| transcript.read_response())
        .collect::<Result<Vec<_>, _>>()?;
    let column_weights = tensor_weights(&point[..col_log]);
    if inner_product(&opening_vector, &column_weights)? != value {
        return Ok(None);
    }
    let freivalds = (0..n_cols)
        .map(|_| transcript.challenge_extension(b"freivalds"))
        .collect::<Result<Vec<_>, _>>()?;
    let freivalds_value = inner_product(&opening_vector, &freivalds)?;
    absorb_next_layer_reader(transcript, next_binding);
    let query_count = code.num_queries(security_bits, rf_layers, n_ext_rows)?;
    let query_seed = transcript.challenge_digest(b"row-selection");
    let selected_rows = if query_count == n_ext_rows {
        RowSelection::All(n_ext_rows)
    } else {
        RowSelection::Partial(sample_without_replacement(
            query_count,
            n_ext_rows,
            query_seed,
        )?)
    };
    let Some(sampled_values) = authenticate_extension_rows::<B>(
        &round.rows,
        &selected_rows,
        n_ext_rows,
        n_cols,
        &round.root,
        &freivalds,
    )?
    else {
        return Ok(None);
    };
    transcript.absorb_extensions(b"sampled-values", &sampled_values)?;
    verify_round_reductions::<B>(
        code,
        point,
        freivalds.len(),
        freivalds_value,
        &selected_rows,
        &sampled_values,
        transcript,
    )
}

fn verify_round_reductions<B: ShortBaseField>(
    code: &ShortQaCode<B>,
    point: &[B::Extension],
    n_cols: usize,
    freivalds_value: B::Extension,
    selected_rows: &RowSelection,
    sampled_values: &[B::Extension],
    transcript: &mut ShortTranscriptReader<B>,
) -> Result<Option<VerifiedRound<B::Extension>>, Error> {
    let n_rows = code.message_len();
    let n_ext_rows = code.codeword_len()?;
    let col_log = n_cols.ilog2() as usize;
    if n_cols == 0
        || !n_cols.is_power_of_two()
        || point.len() != col_log + n_rows.ilog2() as usize
        || selected_rows.len() != sampled_values.len()
    {
        return Ok(None);
    }
    let selection_log = selected_rows.len().next_power_of_two().ilog2() as usize;
    let selection_point = (0..selection_log)
        .map(|_| transcript.challenge_extension(b"selection-left"))
        .collect::<Result<Vec<_>, _>>()?;
    let selection_weights = tensor_weights_prefix(&selection_point, selected_rows.len())?;
    let selected_value = inner_product(&selection_weights, sampled_values)?;
    let rho = transcript.challenge_extension(b"opening-batch")?;
    let combined_value = selected_value + rho * freivalds_value;
    let message_reduction =
        verify_litebullet::<B>(combined_value, n_rows, transcript, b"message-litebullet")?;
    let Some(message_reduction) = message_reduction else {
        return Ok(None);
    };
    let opening_left_eval = tensor_inner_product(&point[col_log..], &message_reduction.a_point)?;
    let selection_left_eval = message_reduction.a_value - rho * opening_left_eval;
    let generator_reduction = verify_litebullet::<B>(
        selection_left_eval,
        n_ext_rows,
        transcript,
        b"generator-litebullet",
    )?;
    let Some(generator_reduction) = generator_reduction else {
        return Ok(None);
    };
    let expected_sparse_value = selected_rows
        .iter()
        .zip(&selection_weights)
        .map(|(row, &weight)| weight * tensor_weight_at(&generator_reduction.a_point, row))
        .fold(B::Extension::zero(), |sum, term| sum + term);
    if generator_reduction.a_value != expected_sparse_value {
        return Ok(None);
    }
    Ok(Some(VerifiedRound {
        next_value: message_reduction.b_value,
        next_point: message_reduction.b_point,
        generator_value: generator_reduction.b_value,
        generator_left_point: generator_reduction.b_point,
        generator_right_point: message_reduction.a_point,
    }))
}

fn authenticate_base_rows<B: ShortBaseField>(
    rows: &ShortQaBaseRows<B>,
    selected_rows: &RowSelection,
    n_ext_rows: usize,
    n_cols: usize,
    root: &[u8; DIGEST_BYTES],
    freivalds: &[B::Extension],
) -> Result<Option<Vec<B::Extension>>, Error> {
    match rows {
        ShortQaBaseRows::Partial(queries) => {
            if selected_rows.is_all()
                || queries.len() != selected_rows.len()
                || queries.iter().any(|query| query.row.len() != n_cols)
            {
                return Ok(None);
            }
            let mut sampled_values = Vec::with_capacity(queries.len());
            for (query, row) in queries.iter().zip(selected_rows.iter()) {
                let leaf = hash_base_row::<B>(&query.row)?;
                if !verify_merkle_path(leaf, row, n_ext_rows, &query.path, root) {
                    return Ok(None);
                }
                sampled_values.push(mixed_inner_product::<B>(&query.row, freivalds)?);
            }
            Ok(Some(sampled_values))
        }
        ShortQaBaseRows::AllRows {
            encoded_entries,
            n_rows,
            n_cols: encoded_cols,
        } => {
            if !selected_rows.is_all()
                || selected_rows.len() != n_ext_rows
                || *n_rows != n_ext_rows
                || *encoded_cols != n_cols
                || encoded_entries.len() != n_ext_rows * n_cols
                || build_base_tree::<B>(encoded_entries, n_ext_rows, n_cols)?.root() != *root
            {
                return Ok(None);
            }
            #[cfg(feature = "parallel")]
            let sampled = (0..n_ext_rows)
                .into_par_iter()
                .map(|row| {
                    mixed_row_inner_product::<B>(
                        encoded_entries,
                        n_ext_rows,
                        n_cols,
                        row,
                        freivalds,
                    )
                })
                .collect::<Result<Vec<_>, Error>>()?;
            #[cfg(not(feature = "parallel"))]
            let sampled = (0..n_ext_rows)
                .map(|row| {
                    mixed_row_inner_product::<B>(
                        encoded_entries,
                        n_ext_rows,
                        n_cols,
                        row,
                        freivalds,
                    )
                })
                .collect::<Result<Vec<_>, Error>>()?;
            Ok(Some(sampled))
        }
    }
}

fn authenticate_extension_rows<B: ShortBaseField>(
    rows: &ShortQaExtensionRows<B>,
    selected_rows: &RowSelection,
    n_ext_rows: usize,
    n_cols: usize,
    root: &[u8; DIGEST_BYTES],
    freivalds: &[B::Extension],
) -> Result<Option<Vec<B::Extension>>, Error> {
    match rows {
        ShortQaExtensionRows::Partial(queries) => {
            if selected_rows.is_all()
                || queries.len() != selected_rows.len()
                || queries.iter().any(|query| query.row.len() != n_cols)
            {
                return Ok(None);
            }
            let mut sampled_values = Vec::with_capacity(queries.len());
            for (query, row) in queries.iter().zip(selected_rows.iter()) {
                let leaf = hash_extension_row::<B>(&query.row)?;
                if !verify_merkle_path(leaf, row, n_ext_rows, &query.path, root) {
                    return Ok(None);
                }
                sampled_values.push(inner_product(&query.row, freivalds)?);
            }
            Ok(Some(sampled_values))
        }
        ShortQaExtensionRows::AllRows {
            encoded_entries,
            n_rows,
            n_cols: encoded_cols,
        } => {
            if !selected_rows.is_all()
                || selected_rows.len() != n_ext_rows
                || *n_rows != n_ext_rows
                || *encoded_cols != n_cols
                || encoded_entries.len() != n_ext_rows * n_cols
                || build_extension_tree::<B>(encoded_entries, n_ext_rows, n_cols)?.root() != *root
            {
                return Ok(None);
            }
            #[cfg(feature = "parallel")]
            let sampled = (0..n_ext_rows)
                .into_par_iter()
                .map(|row| {
                    extension_row_inner_product::<B>(
                        encoded_entries,
                        n_ext_rows,
                        n_cols,
                        row,
                        freivalds,
                    )
                })
                .collect::<Result<Vec<_>, Error>>()?;
            #[cfg(not(feature = "parallel"))]
            let sampled = (0..n_ext_rows)
                .map(|row| {
                    extension_row_inner_product::<B>(
                        encoded_entries,
                        n_ext_rows,
                        n_cols,
                        row,
                        freivalds,
                    )
                })
                .collect::<Result<Vec<_>, Error>>()?;
            Ok(Some(sampled))
        }
    }
}

pub(crate) fn verify_merkle_path(
    digest: [u8; DIGEST_BYTES],
    index: usize,
    leaf_count: usize,
    path: &ShortQaMerklePath,
    root: &[u8; DIGEST_BYTES],
) -> bool {
    verify_merkle_siblings(digest, index, leaf_count, &path.siblings, root)
}

pub(crate) fn verify_merkle_siblings(
    mut digest: [u8; DIGEST_BYTES],
    mut index: usize,
    leaf_count: usize,
    siblings: &[[u8; DIGEST_BYTES]],
    root: &[u8; DIGEST_BYTES],
) -> bool {
    if leaf_count == 0
        || !leaf_count.is_power_of_two()
        || index >= leaf_count
        || siblings.len() != leaf_count.ilog2() as usize
    {
        return false;
    }
    for sibling in siblings {
        digest = if index & 1 == 0 {
            hash_inner(&digest, sibling)
        } else {
            hash_inner(sibling, &digest)
        };
        index >>= 1;
    }
    digest == *root
}

#[derive(Clone, Debug)]
struct LiteBulletReduction<E: ShortFieldElement> {
    a_value: E,
    a_point: Vec<E>,
    b_value: E,
    b_point: Vec<E>,
}


/// Below this length, serial loops avoid Rayon scheduling on verifier-size data.
const LITEBULLET_PARALLEL_MIN: usize = 1 << 14;

fn litebullet_cross_terms<E: ShortFieldElement>(left: &[E], right: &[E]) -> (E, E) {
    let half = left.len() / 2;
    let (ll, lu) = left.split_at(half);
    let (rl, ru) = right.split_at(half);
    #[cfg(feature = "parallel")]
    if half >= LITEBULLET_PARALLEL_MIN {
        return ll.par_iter().zip(ru.par_iter()).zip(lu.par_iter().zip(rl.par_iter()))
            .fold(|| (E::zero(), E::zero()), |(left, right), ((&a, &b), (&c, &d))| (left + a * b, right + c * d))
            .reduce(|| (E::zero(), E::zero()), |(a, b), (c, d)| (a + c, b + d));
    }
    ll.iter().zip(ru).zip(lu.iter().zip(rl))
        .fold((E::zero(), E::zero()), |(left, right), ((&a, &b), (&c, &d))| (left + a * b, right + c * d))
}

#[cfg(test)]
fn inner_product_serial_reference<E: ShortFieldElement>(left: &[E], right: &[E]) -> Result<E, Error> {
    if left.len() != right.len() { return Err(Error::InvalidNumberOfVariables); }
    Ok(left.iter().zip(right).fold(E::zero(), |sum, (&left, &right)| sum + left * right))
}

fn prove_litebullet<B: ShortBaseField>(
    claimed_value: B::Extension,
    mut left: Vec<B::Extension>,
    mut right: Vec<B::Extension>,
    transcript: &mut ShortTranscriptWriter<B>,
    label: &[u8],
) -> Result<LiteBulletReduction<B::Extension>, Error> {
    let started = std::env::var_os("QA_OPEN_TIMING").map(|_| std::time::Instant::now());
    let input_len = left.len();
    if left.is_empty()
        || !left.len().is_power_of_two()
        || left.len() != right.len()
        || inner_product(&left, &right)? != claimed_value
    {
        return Err(Error::InvalidCommitment);
    }
    transcript.absorb_bytes(b"litebullet-domain", label);
    let mut rhs = claimed_value;
    let mut a_point = Vec::with_capacity(left.len().ilog2() as usize);
    let mut b_point = Vec::with_capacity(left.len().ilog2() as usize);
    while left.len() > 1 {
        let half = left.len() / 2;
        let (l_cross, r_cross) = litebullet_cross_terms(&left, &right);
        transcript.push_response(l_cross)?;
        transcript.push_response(r_cross)?;
        let challenge = transcript.challenge_nonzero_extension(b"litebullet-fold")?;
        let challenge_inverse = challenge.try_inverse().ok_or(Error::TranscriptError)?;
        rhs += l_cross * challenge + r_cross * challenge_inverse;
        let (left_lower, left_upper) = left.split_at_mut(half);
        let (right_lower, right_upper) = right.split_at_mut(half);
        #[cfg(feature = "parallel")]
        if half >= LITEBULLET_PARALLEL_MIN {
            left_lower.par_iter_mut().zip(left_upper.par_iter())
                .zip(right_lower.par_iter_mut().zip(right_upper.par_iter()))
                .for_each(|((left, &left_high), (right, &right_high))| {
                    *left += left_high * challenge_inverse;
                    *right += right_high * challenge;
                });
        } else {
            for index in 0..half {
                left_lower[index] += left_upper[index] * challenge_inverse;
                right_lower[index] += right_upper[index] * challenge;
            }
        }
        #[cfg(not(feature = "parallel"))]
        for index in 0..half {
            left_lower[index] += left_upper[index] * challenge_inverse;
            right_lower[index] += right_upper[index] * challenge;
        }
        left.truncate(half);
        right.truncate(half);
        a_point.push(challenge_inverse);
        b_point.push(challenge);
    }
    let a_value = left[0];
    let b_value = right[0];
    transcript.push_response(a_value)?;
    transcript.push_response(b_value)?;
    if a_value * b_value != rhs {
        return Err(Error::InvalidCommitment);
    }
    if let Some(started) = started {
        eprintln!("[qa-open] detail=litebullet_dense label={} length={input_len} seconds={:.6}", String::from_utf8_lossy(label), started.elapsed().as_secs_f64());
    }
    Ok(LiteBulletReduction {
        a_value,
        a_point,
        b_value,
        b_point,
    })
}

#[cfg(test)]
fn prove_litebullet_serial_reference<B: ShortBaseField>(
    claimed_value: B::Extension,
    mut left: Vec<B::Extension>,
    mut right: Vec<B::Extension>,
    transcript: &mut ShortTranscriptWriter<B>,
    label: &[u8],
) -> Result<LiteBulletReduction<B::Extension>, Error> {
    if left.is_empty()
        || !left.len().is_power_of_two()
        || left.len() != right.len()
        || inner_product_serial_reference(&left, &right)? != claimed_value
    {
        return Err(Error::InvalidCommitment);
    }
    transcript.absorb_bytes(b"litebullet-domain", label);
    let mut rhs = claimed_value;
    let mut a_point = Vec::with_capacity(left.len().ilog2() as usize);
    let mut b_point = Vec::with_capacity(left.len().ilog2() as usize);
    while left.len() > 1 {
        let half = left.len() / 2;
        let l_cross = inner_product_serial_reference(&left[..half], &right[half..])?;
        let r_cross = inner_product_serial_reference(&left[half..], &right[..half])?;
        transcript.push_response(l_cross)?;
        transcript.push_response(r_cross)?;
        let challenge = transcript.challenge_nonzero_extension(b"litebullet-fold")?;
        let challenge_inverse = challenge.try_inverse().ok_or(Error::TranscriptError)?;
        rhs += l_cross * challenge + r_cross * challenge_inverse;
        let (left_lower, left_upper) = left.split_at_mut(half);
        let (right_lower, right_upper) = right.split_at_mut(half);
        for index in 0..half {
            left_lower[index] += left_upper[index] * challenge_inverse;
            right_lower[index] += right_upper[index] * challenge;
        }
        left.truncate(half);
        right.truncate(half);
        a_point.push(challenge_inverse);
        b_point.push(challenge);
    }
    let a_value = left[0];
    let b_value = right[0];
    transcript.push_response(a_value)?;
    transcript.push_response(b_value)?;
    if a_value * b_value != rhs {
        return Err(Error::InvalidCommitment);
    }
    Ok(LiteBulletReduction {
        a_value,
        a_point,
        b_value,
        b_point,
    })
}

fn prove_sparse_litebullet<B: ShortBaseField>(
    claimed_value: B::Extension,
    length: usize,
    selected_indices: &RowSelection,
    selected_weights: &[B::Extension],
    mut right: Vec<B::Extension>,
    transcript: &mut ShortTranscriptWriter<B>,
    label: &[u8],
) -> Result<LiteBulletReduction<B::Extension>, Error> {
    if length == 0 || !length.is_power_of_two() || right.len() != length
        || selected_indices.len() != selected_weights.len()
        || selected_indices.iter().any(|index| index >= length)
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    if selected_indices.len() >= length / 4 {
        let mut left = vec![B::Extension::zero(); length];
        for (index, &weight) in selected_indices.iter().zip(selected_weights) { left[index] += weight; }
        return prove_litebullet::<B>(claimed_value, left, right, transcript, label);
    }
    let started = std::env::var_os("QA_OPEN_TIMING").map(|_| std::time::Instant::now());
    let mut left: Vec<_> = selected_indices.iter().zip(selected_weights.iter().copied()).collect();
    merge_sparse_litebullet_terms(&mut left);
    let expected = left.iter().fold(B::Extension::zero(), |sum, &(index, weight)| sum + weight * right[index]);
    if expected != claimed_value { return Err(Error::InvalidCommitment); }
    transcript.absorb_bytes(b"litebullet-domain", label);
    let mut rhs = claimed_value;
    let mut a_point = Vec::with_capacity(length.ilog2() as usize);
    let mut b_point = Vec::with_capacity(length.ilog2() as usize);
    while right.len() > 1 {
        let half = right.len() / 2;
        let (l_cross, r_cross) = left.iter().fold(
            (B::Extension::zero(), B::Extension::zero()),
            |(l, r), &(index, weight)| {
                if index < half { (l + weight * right[index + half], r) }
                else { (l, r + weight * right[index - half]) }
            },
        );
        transcript.push_response(l_cross)?;
        transcript.push_response(r_cross)?;
        let challenge = transcript.challenge_nonzero_extension(b"litebullet-fold")?;
        let inverse = challenge.try_inverse().ok_or(Error::TranscriptError)?;
        rhs += l_cross * challenge + r_cross * inverse;
        for (index, weight) in &mut left {
            if *index >= half { *index -= half; *weight *= inverse; }
        }
        // Several selected positions may collapse to the same lower index.
        // Combining their exact field weights reproduces the dense left fold.
        merge_sparse_litebullet_terms(&mut left);
        let (lower, upper) = right.split_at_mut(half);
        #[cfg(feature = "parallel")]
        if half >= LITEBULLET_PARALLEL_MIN {
            lower.par_iter_mut().zip(upper.par_iter()).for_each(|(a, &b)| *a += b * challenge);
        } else {
            lower.iter_mut().zip(upper).for_each(|(a, b)| *a += *b * challenge);
        }
        #[cfg(not(feature = "parallel"))]
        lower.iter_mut().zip(upper).for_each(|(a, b)| *a += *b * challenge);
        right.truncate(half);
        a_point.push(inverse);
        b_point.push(challenge);
    }
    let a_value = left.first().map_or(B::Extension::zero(), |&(_, value)| value);
    let b_value = right[0];
    transcript.push_response(a_value)?;
    transcript.push_response(b_value)?;
    if a_value * b_value != rhs { return Err(Error::InvalidCommitment); }
    if let Some(started) = started {
        eprintln!("[qa-open] detail=litebullet_sparse label={} length={length} initial_terms={} seconds={:.6}", String::from_utf8_lossy(label), selected_indices.len(), started.elapsed().as_secs_f64());
    }
    Ok(LiteBulletReduction { a_value, a_point, b_value, b_point })
}

fn merge_sparse_litebullet_terms<E: ShortFieldElement>(terms: &mut Vec<(usize, E)>) {
    terms.sort_unstable_by_key(|&(index, _)| index);
    let mut written = 0;
    for read in 0..terms.len() {
        let (index, weight) = terms[read];
        if written != 0 && terms[written - 1].0 == index {
            terms[written - 1].1 += weight;
        } else {
            terms[written] = (index, weight);
            written += 1;
        }
    }
    terms.truncate(written);
}

fn verify_litebullet<B: ShortBaseField>(
    claimed_value: B::Extension,
    length: usize,
    transcript: &mut ShortTranscriptReader<B>,
    label: &[u8],
) -> Result<Option<LiteBulletReduction<B::Extension>>, Error> {
    if length == 0 || !length.is_power_of_two() {
        return Ok(None);
    }
    transcript.absorb_bytes(b"litebullet-domain", label);
    let mut rhs = claimed_value;
    let mut current_len = length;
    let mut a_point = Vec::with_capacity(length.ilog2() as usize);
    let mut b_point = Vec::with_capacity(length.ilog2() as usize);
    while current_len > 1 {
        let l_cross = transcript.read_response()?;
        let r_cross = transcript.read_response()?;
        let challenge = transcript.challenge_nonzero_extension(b"litebullet-fold")?;
        let challenge_inverse = challenge.try_inverse().ok_or(Error::TranscriptError)?;
        rhs += l_cross * challenge + r_cross * challenge_inverse;
        a_point.push(challenge_inverse);
        b_point.push(challenge);
        current_len /= 2;
    }
    let a_value = transcript.read_response()?;
    let b_value = transcript.read_response()?;
    if a_value * b_value != rhs {
        return Ok(None);
    }
    Ok(Some(LiteBulletReduction {
        a_value,
        a_point,
        b_value,
        b_point,
    }))
}

struct ShortTranscriptWriter<B: ShortBaseField> {
    hasher: blake3::Hasher,
    challenge_counter: u64,
    responses: Vec<B::Extension>,
}

impl<B: ShortBaseField> ShortTranscriptWriter<B> {
    fn new() -> Self {
        let mut transcript = Self {
            hasher: blake3::Hasher::new(),
            challenge_counter: 0,
            responses: Vec::new(),
        };
        transcript.absorb_bytes(b"domain", TRANSCRIPT_DOMAIN);
        transcript
    }

    fn push_response(&mut self, value: B::Extension) -> Result<(), Error> {
        self.absorb_extension(b"response", value)?;
        self.responses.push(value);
        Ok(())
    }

    fn absorb_bytes(&mut self, label: &[u8], bytes: &[u8]) {
        absorb_framed(&mut self.hasher, label, bytes);
    }

    fn absorb_digest(&mut self, label: &[u8], digest: &[u8; DIGEST_BYTES]) {
        self.absorb_bytes(label, digest);
    }

    fn absorb_extension(&mut self, label: &[u8], value: B::Extension) -> Result<(), Error> {
        let bytes = extension_bytes::<B>(value)?;
        self.absorb_bytes(label, &bytes);
        Ok(())
    }

    fn absorb_extensions(&mut self, label: &[u8], values: &[B::Extension]) -> Result<(), Error> {
        self.absorb_bytes(b"vector-label", label);
        self.absorb_bytes(b"vector-length", &(values.len() as u64).to_le_bytes());
        for value in values {
            self.absorb_extension(b"vector-element", *value)?;
        }
        Ok(())
    }

    fn challenge_digest(&mut self, label: &[u8]) -> [u8; DIGEST_BYTES] {
        let digest = derive_digest(&self.hasher, label, self.challenge_counter, 0, 0);
        self.challenge_counter = self.challenge_counter.wrapping_add(1);
        self.absorb_bytes(b"digest-challenge-label", label);
        self.absorb_digest(b"digest-challenge", &digest);
        digest
    }

    fn challenge_extension(&mut self, label: &[u8]) -> Result<B::Extension, Error> {
        self.challenge_extension_with_nonzero(label, false)
    }

    fn challenge_nonzero_extension(&mut self, label: &[u8]) -> Result<B::Extension, Error> {
        self.challenge_extension_with_nonzero(label, true)
    }

    fn challenge_extension_with_nonzero(
        &mut self,
        label: &[u8],
        require_nonzero: bool,
    ) -> Result<B::Extension, Error> {
        let counter = self.challenge_counter;
        for outer_attempt in 0..u64::MAX {
            let value =
                derive_extension_challenge::<B>(&self.hasher, label, counter, outer_attempt)?;
            if !require_nonzero || value != B::Extension::zero() {
                self.challenge_counter = self.challenge_counter.wrapping_add(1);
                self.absorb_bytes(b"field-challenge-label", label);
                self.absorb_extension(b"field-challenge", value)?;
                return Ok(value);
            }
        }
        Err(Error::TranscriptError)
    }
}

struct ShortTranscriptReader<'a, B: ShortBaseField> {
    hasher: blake3::Hasher,
    challenge_counter: u64,
    responses: &'a [B::Extension],
    response_cursor: usize,
}

impl<'a, B: ShortBaseField> ShortTranscriptReader<'a, B> {
    fn new(responses: &'a [B::Extension]) -> Self {
        let mut transcript = Self {
            hasher: blake3::Hasher::new(),
            challenge_counter: 0,
            responses,
            response_cursor: 0,
        };
        transcript.absorb_bytes(b"domain", TRANSCRIPT_DOMAIN);
        transcript
    }

    fn read_response(&mut self) -> Result<B::Extension, Error> {
        let value = self
            .responses
            .get(self.response_cursor)
            .copied()
            .ok_or(Error::TranscriptError)?;
        self.response_cursor += 1;
        self.absorb_extension(b"response", value)?;
        Ok(value)
    }

    fn absorb_bytes(&mut self, label: &[u8], bytes: &[u8]) {
        absorb_framed(&mut self.hasher, label, bytes);
    }

    fn absorb_digest(&mut self, label: &[u8], digest: &[u8; DIGEST_BYTES]) {
        self.absorb_bytes(label, digest);
    }

    fn absorb_extension(&mut self, label: &[u8], value: B::Extension) -> Result<(), Error> {
        let bytes = extension_bytes::<B>(value)?;
        self.absorb_bytes(label, &bytes);
        Ok(())
    }

    fn absorb_extensions(&mut self, label: &[u8], values: &[B::Extension]) -> Result<(), Error> {
        self.absorb_bytes(b"vector-label", label);
        self.absorb_bytes(b"vector-length", &(values.len() as u64).to_le_bytes());
        for value in values {
            self.absorb_extension(b"vector-element", *value)?;
        }
        Ok(())
    }

    fn challenge_digest(&mut self, label: &[u8]) -> [u8; DIGEST_BYTES] {
        let digest = derive_digest(&self.hasher, label, self.challenge_counter, 0, 0);
        self.challenge_counter = self.challenge_counter.wrapping_add(1);
        self.absorb_bytes(b"digest-challenge-label", label);
        self.absorb_digest(b"digest-challenge", &digest);
        digest
    }

    fn challenge_extension(&mut self, label: &[u8]) -> Result<B::Extension, Error> {
        self.challenge_extension_with_nonzero(label, false)
    }

    fn challenge_nonzero_extension(&mut self, label: &[u8]) -> Result<B::Extension, Error> {
        self.challenge_extension_with_nonzero(label, true)
    }

    fn challenge_extension_with_nonzero(
        &mut self,
        label: &[u8],
        require_nonzero: bool,
    ) -> Result<B::Extension, Error> {
        let counter = self.challenge_counter;
        for outer_attempt in 0..u64::MAX {
            let value =
                derive_extension_challenge::<B>(&self.hasher, label, counter, outer_attempt)?;
            if !require_nonzero || value != B::Extension::zero() {
                self.challenge_counter = self.challenge_counter.wrapping_add(1);
                self.absorb_bytes(b"field-challenge-label", label);
                self.absorb_extension(b"field-challenge", value)?;
                return Ok(value);
            }
        }
        Err(Error::TranscriptError)
    }

    fn is_exhausted(&self) -> bool {
        self.response_cursor == self.responses.len()
    }
}

pub(crate) fn absorb_framed(hasher: &mut blake3::Hasher, label: &[u8], bytes: &[u8]) {
    hasher.update(&(label.len() as u64).to_le_bytes());
    hasher.update(label);
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn derive_digest(
    state: &blake3::Hasher,
    label: &[u8],
    counter: u64,
    coefficient: u64,
    attempt: u64,
) -> [u8; DIGEST_BYTES] {
    let mut hasher = state.clone();
    absorb_framed(&mut hasher, b"challenge-label", label);
    hasher.update(&counter.to_le_bytes());
    hasher.update(&coefficient.to_le_bytes());
    hasher.update(&attempt.to_le_bytes());
    *hasher.finalize().as_bytes()
}

fn derive_extension_challenge<B: ShortBaseField>(
    state: &blake3::Hasher,
    label: &[u8],
    counter: u64,
    outer_attempt: u64,
) -> Result<B::Extension, Error> {
    let mut coefficients = Vec::with_capacity(B::EXTENSION_DEGREE);
    for coefficient in 0..B::EXTENSION_DEGREE {
        let mut attempt = outer_attempt;
        let sampled = loop {
            let digest = derive_digest(state, label, counter, coefficient as u64, attempt);
            if let Some(value) = B::from_uniform_bytes(&digest) {
                break value;
            }
            attempt = attempt.checked_add(1).ok_or(Error::TranscriptError)?;
        };
        coefficients.push(sampled);
    }
    Ok(B::Extension::from_basis_coefficients_fn(|index| {
        coefficients[index]
    }))
}

fn validate_parameters<B: ShortBaseField>(
    pc: &ShortQaFoldPC<B>,
    pp: &ShortQaFoldParameters<B>,
) -> Result<(), Error> {
    let top = pp.sequence.top_code()?;
    let expected_parameter_digest = parameter_digest::<B>(
        &pp.sequence,
        &pp.derived_parameters.digest(),
        &pp.setup_digest,
        pc.n_witness,
        pc.extension_columns,
        pc.index,
        pc.security_bits,
    )?;
    if pp.sequence.witness_size() != pc.n_witness
        || pp.sequence.extension_columns() != pc.extension_columns
        || pp.sequence.recursive_index() != pc.recursive_index
        || top.index() != pc.index
        || pp.security_bits != pc.security_bits
        || pp.parameter_digest != pp.validated_parameter_digest
        || expected_parameter_digest != pp.validated_parameter_digest
        || pp.sequence.generator_digest() != pp.validated_generator_digest
        || pp.derived_parameters.digest() != pp.validated_derived_digest
        || pp.setup_digest != pp.validated_setup_digest
    {
        return Err(Error::InvalidCommitment);
    }
    Ok(())
}

fn validate_setup_aggregate<B: ShortBaseField>(
    pp: &ShortQaFoldParameters<B>,
    setup_commitments: &ShortQaFoldSetupCommitments<B>,
) -> Result<(), Error> {
    if setup_commitments.setup_digest() != pp.setup_digest {
        return Err(Error::InvalidCommitment);
    }
    Ok(())
}

fn parameter_digest<B: ShortBaseField>(
    sequence: &ShortQaFold<B>,
    derived_digest: &[u8; DIGEST_BYTES],
    setup_digest: &[u8; DIGEST_BYTES],
    n_witness: usize,
    extension_columns: usize,
    index: usize,
    security_bits: usize,
) -> Result<[u8; DIGEST_BYTES], Error> {
    let mut hasher = blake3::Hasher::new();
    absorb_framed(&mut hasher, b"domain", b"qafold-short-parameters/v6");
    absorb_framed(&mut hasher, b"merkle-hash", b"blake3");
    absorb_framed(&mut hasher, b"field-name", B::NAME.as_bytes());
    absorb_framed(&mut hasher, b"modulus", &B::canonical_modulus_bytes());
    absorb_framed(
        &mut hasher,
        b"extension-degree",
        &(B::EXTENSION_DEGREE as u64).to_le_bytes(),
    );
    for (label, value) in [
        (b"witness".as_slice(), n_witness),
        (b"extension-columns".as_slice(), extension_columns),
        (b"index".as_slice(), index),
        (b"security".as_slice(), security_bits),
        (b"rf-layers".as_slice(), sequence.rf_layers()),
    ] {
        absorb_framed(&mut hasher, label, &(value as u64).to_le_bytes());
    }
    absorb_framed(
        &mut hasher,
        b"generator-sequence",
        &sequence.generator_digest(),
    );
    // Preserve both historical mixed-four and explicit all-two transcript encodings.
    if sequence.recursive_index() != 4 {
        absorb_framed(
            &mut hasher,
            b"recursive-index-override",
            &(sequence.recursive_index() as u64).to_le_bytes(),
        );
    }
    absorb_framed(&mut hasher, b"derived-rfc-sequence", derived_digest);
    absorb_framed(&mut hasher, b"setup-roots-and-shapes", setup_digest);
    Ok(*hasher.finalize().as_bytes())
}

fn commit_extension_matrix<B: ShortBaseField>(
    code: &ShortQaCode<B>,
    entries: &[B::Extension],
    n_rows: usize,
    n_cols: usize,
) -> Result<([u8; DIGEST_BYTES], ExtensionRoundCache<B>), Error> {
    let n_ext_rows = code.codeword_len()?;
    if n_rows != code.message_len()
        || entries.len() != n_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?
    {
        return Err(Error::EncodingError);
    }
    let encoded_len = n_ext_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?;
    let encoded_entries = if std::env::var("QA_COLUMN_FIRST_TOUCH").as_deref() != Ok("0") {
        encode_columns_first_touch(entries, n_rows, n_ext_rows,
            |message, encoded| code.encode_extension_into(message, encoded))?
    } else {
    let mut encoded_entries = vec![B::Extension::zero(); encoded_len];
    #[cfg(feature = "parallel")]
    encoded_entries
        .par_chunks_mut(n_ext_rows)
        .zip(entries.par_chunks(n_rows))
        .try_for_each(|(encoded, message)| code.encode_extension_into(message, encoded))?;
    #[cfg(not(feature = "parallel"))]
    encoded_entries
        .chunks_mut(n_ext_rows)
        .zip(entries.chunks(n_rows))
        .try_for_each(|(encoded, message)| code.encode_extension_into(message, encoded))?;
    encoded_entries
    };
    let tree = build_extension_tree::<B>(&encoded_entries, n_ext_rows, n_cols)?;
    let root = tree.root();
    Ok((
        root,
        ExtensionRoundCache {
            encoded_entries,
            n_ext_rows,
            n_cols,
            tree,
        },
    ))
}

/// Profiles exactly the production base-row hashes and retained Merkle tree.
/// Layout is physical only; leaf framing and row order are unchanged.
#[cfg(feature = "parallel")]
pub fn profile_base_tree<B: ShortBaseField>(
    entries: &[B], rows: usize, cols: usize, row_major: bool,
) -> Result<([u8; 32], f64, f64), Error> {
    if rows == 0 || !rows.is_power_of_two() || cols == 0
        || entries.len() != rows.checked_mul(cols).ok_or(Error::EncodingError)? {
        return Err(Error::EncodingError);
    }
    let start = std::time::Instant::now();
    let leaves = if row_major {
        entries.par_chunks(cols).map(hash_base_row::<B>).collect::<Result<Vec<_>, _>>()?
    } else {
        hash_base_encoded_rows::<B>(entries, rows, cols)?
    };
    let leaf_seconds = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let tree = Blake3MerkleTree::from_leaves(leaves)?;
    let inner_seconds = start.elapsed().as_secs_f64();
    Ok((tree.root(), leaf_seconds, inner_seconds))
}

fn build_base_tree<B: ShortBaseField>(
    encoded_entries: &[B],
    n_rows: usize,
    n_cols: usize,
) -> Result<Blake3MerkleTree, Error> {
    Blake3MerkleTree::from_leaves(hash_base_encoded_rows(encoded_entries, n_rows, n_cols)?)
}

fn hash_base_encoded_rows<B: ShortBaseField>(
    encoded_entries: &[B],
    n_rows: usize,
    n_cols: usize,
) -> Result<Vec<[u8; DIGEST_BYTES]>, Error> {
    if n_rows == 0
        || !n_rows.is_power_of_two()
        || n_cols == 0
        || encoded_entries.len() != n_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?
    {
        return Err(Error::EncodingError);
    }
    let row_bytes = n_cols
        .checked_mul(B::CANONICAL_BYTES)
        .filter(|&size| size != 0)
        .ok_or(Error::EncodingError)?;
    let tile_rows = (16 * 1024 / row_bytes).clamp(1, 64);
    let prefix = merkle_row_hasher(LEAF_BASE_DOMAIN, n_cols);
    let mut leaves = vec![[0u8; DIGEST_BYTES]; n_rows];
    let hash_tile = |scratch: &mut Vec<u8>, (tile, leaves): (usize, &mut [[u8; DIGEST_BYTES]])| {
        let start_row = tile * tile_rows;
        let row_count = leaves.len();
        scratch.resize(row_count * row_bytes, 0);
        // Read each column contiguously while assembling canonical row bytes.
        for (column, entries) in encoded_entries.chunks_exact(n_rows).enumerate() {
            let offset = column * B::CANONICAL_BYTES;
            for (row, value) in scratch.chunks_exact_mut(row_bytes)
                .zip(&entries[start_row..start_row + row_count])
            {
                value.write_canonical_bytes(&mut row[offset..offset + B::CANONICAL_BYTES])?;
            }
        }
        for (leaf, row) in leaves.iter_mut().zip(scratch.chunks_exact(row_bytes)) {
            let mut hasher = prefix.clone();
            hasher.update(row);
            *leaf = *hasher.finalize().as_bytes();
        }
        Ok::<_, Error>(())
    };
    #[cfg(feature = "parallel")]
    leaves.par_chunks_mut(tile_rows).enumerate().try_for_each_init(Vec::new, hash_tile)?;
    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = Vec::new();
        for tile in leaves.chunks_mut(tile_rows).enumerate() {
            hash_tile(&mut scratch, tile)?;
        }
    }
    Ok(leaves)
}

fn build_extension_tree<B: ShortBaseField>(
    encoded_entries: &[B::Extension],
    n_rows: usize,
    n_cols: usize,
) -> Result<Blake3MerkleTree, Error> {
    if n_rows == 0
        || !n_rows.is_power_of_two()
        || n_cols == 0
        || encoded_entries.len() != n_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?
    {
        return Err(Error::EncodingError);
    }
    #[cfg(feature = "parallel")]
    let leaves = (0..n_rows)
        .into_par_iter()
        .map(|row| hash_extension_encoded_row::<B>(encoded_entries, n_rows, n_cols, row))
        .collect::<Result<Vec<_>, Error>>()?;
    #[cfg(not(feature = "parallel"))]
    let leaves = (0..n_rows)
        .map(|row| hash_extension_encoded_row::<B>(encoded_entries, n_rows, n_cols, row))
        .collect::<Result<Vec<_>, Error>>()?;
    Blake3MerkleTree::from_leaves(leaves)
}

fn merkle_row_hasher(domain: &[u8], width: usize) -> blake3::Hasher {
    let mut hasher = blake3::Hasher::new();
    absorb_framed(&mut hasher, b"domain", domain);
    absorb_framed(&mut hasher, b"width", &(width as u64).to_le_bytes());
    hasher
}

// Serialize the whole canonical row before hashing, so BLAKE3 receives full
// blocks and can use its SIMD implementation rather than tiny element updates.
fn hash_canonical_row(
    mut hasher: blake3::Hasher,
    width: usize,
    element_bytes: usize,
    mut write_element: impl FnMut(usize, &mut [u8]) -> Result<(), Error>,
) -> Result<[u8; DIGEST_BYTES], Error> {
    let byte_len = width.checked_mul(element_bytes).ok_or(Error::EncodingError)?;
    if element_bytes == 0 {
        return Err(Error::EncodingError);
    }
    let mut stack = [0u8; 4096];
    let mut heap = Vec::new();
    let encoded = if byte_len <= stack.len() {
        &mut stack[..byte_len]
    } else {
        heap.resize(byte_len, 0);
        heap.as_mut_slice()
    };
    for (column, bytes) in encoded.chunks_exact_mut(element_bytes).enumerate() {
        write_element(column, bytes)?;
    }
    hasher.update(encoded);
    Ok(*hasher.finalize().as_bytes())
}

pub(crate) fn hash_base_row<B: ShortBaseField>(row: &[B]) -> Result<[u8; DIGEST_BYTES], Error> {
    hash_canonical_row(
        merkle_row_hasher(LEAF_BASE_DOMAIN, row.len()),
        row.len(),
        B::CANONICAL_BYTES,
        |column, bytes| row[column].write_canonical_bytes(bytes),
    )
}

pub(crate) fn hash_extension_row<B: ShortBaseField>(
    row: &[B::Extension],
) -> Result<[u8; DIGEST_BYTES], Error> {
    hash_canonical_row(
        merkle_row_hasher(LEAF_EXTENSION_DOMAIN, row.len()),
        row.len(),
        B::Extension::canonical_byte_len(),
        |column, bytes| row[column].write_canonical_bytes(bytes),
    )
}

fn hash_canonical_rows_into(
    prefix: blake3::Hasher,
    width: usize,
    element_bytes: usize,
    leaves: &mut [[u8; DIGEST_BYTES]],
    mut write_element: impl FnMut(usize, usize, &mut [u8]) -> Result<(), Error>,
) -> Result<(), Error> {
    let byte_len = width.checked_mul(element_bytes).ok_or(Error::EncodingError)?;
    if width == 0 || element_bytes == 0 {
        return Err(Error::EncodingError);
    }
    // One allocation per tile, reused by every row in the encoder callback.
    let mut encoded = vec![0u8; byte_len];
    for (row, leaf) in leaves.iter_mut().enumerate() {
        for (column, bytes) in encoded.chunks_exact_mut(element_bytes).enumerate() {
            write_element(row, column, bytes)?;
        }
        let mut hasher = prefix.clone();
        hasher.update(&encoded);
        *leaf = *hasher.finalize().as_bytes();
    }
    Ok(())
}

/// Hashes a contiguous row-major tile into its corresponding leaf interval.
pub(crate) fn hash_base_rows_into<B: ShortBaseField>(
    row_major: &[B],
    n_cols: usize,
    leaves: &mut [[u8; DIGEST_BYTES]],
) -> Result<(), Error> {
    if leaves.len().checked_mul(n_cols) != Some(row_major.len()) {
        return Err(Error::EncodingError);
    }
    hash_canonical_rows_into(
        merkle_row_hasher(LEAF_BASE_DOMAIN, n_cols), n_cols, B::CANONICAL_BYTES,
        leaves, |row, column, bytes| row_major[row * n_cols + column].write_canonical_bytes(bytes),
    )
}

/// Hashes extension-field rows using one canonical-byte scratch buffer per tile.
pub(crate) fn hash_extension_rows_into<B: ShortBaseField>(
    row_major: &[B::Extension],
    n_cols: usize,
    leaves: &mut [[u8; DIGEST_BYTES]],
) -> Result<(), Error> {
    if leaves.len().checked_mul(n_cols) != Some(row_major.len()) {
        return Err(Error::EncodingError);
    }
    hash_canonical_rows_into(
        merkle_row_hasher(LEAF_EXTENSION_DOMAIN, n_cols), n_cols,
        B::Extension::canonical_byte_len(), leaves,
        |row, column, bytes| row_major[row * n_cols + column].write_canonical_bytes(bytes),
    )
}

#[cfg(test)]
fn hash_base_encoded_row<B: ShortBaseField>(
    entries: &[B],
    n_rows: usize,
    n_cols: usize,
    row: usize,
) -> Result<[u8; DIGEST_BYTES], Error> {
    if row >= n_rows || n_rows.checked_mul(n_cols) != Some(entries.len()) {
        return Err(Error::EncodingError);
    }
    hash_canonical_row(
        merkle_row_hasher(LEAF_BASE_DOMAIN, n_cols), n_cols, B::CANONICAL_BYTES,
        |column, bytes| entries[column * n_rows + row].write_canonical_bytes(bytes),
    )
}

fn hash_extension_encoded_row<B: ShortBaseField>(
    entries: &[B::Extension],
    n_rows: usize,
    n_cols: usize,
    row: usize,
) -> Result<[u8; DIGEST_BYTES], Error> {
    if row >= n_rows || n_rows.checked_mul(n_cols) != Some(entries.len()) {
        return Err(Error::EncodingError);
    }
    hash_canonical_row(
        merkle_row_hasher(LEAF_EXTENSION_DOMAIN, n_cols), n_cols,
        B::Extension::canonical_byte_len(),
        |column, bytes| entries[column * n_rows + row].write_canonical_bytes(bytes),
    )
}

fn hash_terminal_vector<B: ShortBaseField>(
    values: &[B::Extension],
) -> Result<[u8; DIGEST_BYTES], Error> {
    let mut hasher = blake3::Hasher::new();
    absorb_framed(&mut hasher, b"domain", TERMINAL_VECTOR_DOMAIN);
    absorb_framed(&mut hasher, b"length", &(values.len() as u64).to_le_bytes());
    let mut encoded = vec![0u8; B::Extension::canonical_byte_len()];
    for value in values {
        value.write_canonical_bytes(&mut encoded)?;
        absorb_framed(&mut hasher, b"element", &encoded);
    }
    Ok(*hasher.finalize().as_bytes())
}

fn hash_inner(left: &[u8; DIGEST_BYTES], right: &[u8; DIGEST_BYTES]) -> [u8; DIGEST_BYTES] {
    static PREFIX: std::sync::OnceLock<blake3::Hasher> = std::sync::OnceLock::new();
    let mut hasher = PREFIX.get_or_init(|| {
        let mut prefix = blake3::Hasher::new();
        absorb_framed(&mut prefix, b"domain", INNER_DOMAIN);
        prefix
    }).clone();
    let mut children = [0u8; DIGEST_BYTES * 2];
    children[..DIGEST_BYTES].copy_from_slice(left);
    children[DIGEST_BYTES..].copy_from_slice(right);
    hasher.update(&children);
    *hasher.finalize().as_bytes()
}

fn base_encoded_row<B: ShortBaseField>(
    entries: &[B],
    n_rows: usize,
    n_cols: usize,
    row: usize,
) -> Vec<B> {
    (0..n_cols)
        .map(|column| entries[column * n_rows + row])
        .collect()
}

fn extension_encoded_row<B: ShortBaseField>(
    entries: &[B::Extension],
    n_rows: usize,
    n_cols: usize,
    row: usize,
) -> Vec<B::Extension> {
    (0..n_cols)
        .map(|column| entries[column * n_rows + row])
        .collect()
}

fn base_systematic_row_projection<B: ShortBaseField>(
    entries: &[B],
    n_ext_rows: usize,
    n_rows: usize,
    n_cols: usize,
    row_weights: &[B::Extension],
) -> Result<Vec<B::Extension>, Error> {
    if n_rows > n_ext_rows || row_weights.len() != n_rows || entries.len() != n_ext_rows * n_cols {
        return Err(Error::EncodingError);
    }
    #[cfg(feature = "parallel")]
    let result = (0..n_cols)
        .into_par_iter()
        .map(|column| {
            (0..n_rows).fold(B::Extension::zero(), |sum, row| {
                sum + row_weights[row].mul_base(entries[column * n_ext_rows + row])
            })
        })
        .collect();
    #[cfg(not(feature = "parallel"))]
    let result = (0..n_cols)
        .map(|column| {
            (0..n_rows).fold(B::Extension::zero(), |sum, row| {
                sum + row_weights[row].mul_base(entries[column * n_ext_rows + row])
            })
        })
        .collect();
    Ok(result)
}

fn extension_systematic_row_projection<B: ShortBaseField>(
    entries: &[B::Extension],
    n_ext_rows: usize,
    n_rows: usize,
    n_cols: usize,
    row_weights: &[B::Extension],
) -> Result<Vec<B::Extension>, Error> {
    if n_rows > n_ext_rows || row_weights.len() != n_rows || entries.len() != n_ext_rows * n_cols {
        return Err(Error::EncodingError);
    }
    #[cfg(feature = "parallel")]
    let result = (0..n_cols)
        .into_par_iter()
        .map(|column| {
            inner_product(
                &entries[column * n_ext_rows..column * n_ext_rows + n_rows],
                row_weights,
            )
        })
        .collect::<Result<Vec<_>, Error>>()?;
    #[cfg(not(feature = "parallel"))]
    let result = (0..n_cols)
        .map(|column| {
            inner_product(
                &entries[column * n_ext_rows..column * n_ext_rows + n_rows],
                row_weights,
            )
        })
        .collect::<Result<Vec<_>, Error>>()?;
    Ok(result)
}

fn base_systematic_fold<B: ShortBaseField>(
    entries: &[B],
    n_ext_rows: usize,
    n_rows: usize,
    n_cols: usize,
    weights: &[B::Extension],
) -> Result<Vec<B::Extension>, Error> {
    if n_rows > n_ext_rows
        || weights.len() != n_cols
        || n_ext_rows.checked_mul(n_cols) != Some(entries.len())
    {
        return Err(Error::EncodingError);
    }
    if let Some(result) = B::Extension::fold_base_columns(entries, n_ext_rows, n_rows, weights) {
        return Ok(result);
    }

    #[cfg(feature = "parallel")]
    let result = (0..n_rows)
        .into_par_iter()
        .map(|row| {
            (0..n_cols).fold(B::Extension::zero(), |sum, column| {
                sum + weights[column].mul_base(entries[column * n_ext_rows + row])
            })
        })
        .collect();
    #[cfg(not(feature = "parallel"))]
    let result = (0..n_rows)
        .map(|row| {
            (0..n_cols).fold(B::Extension::zero(), |sum, column| {
                sum + weights[column].mul_base(entries[column * n_ext_rows + row])
            })
        })
        .collect();
    Ok(result)
}

fn extension_systematic_fold<B: ShortBaseField>(
    entries: &[B::Extension],
    n_ext_rows: usize,
    n_rows: usize,
    n_cols: usize,
    weights: &[B::Extension],
) -> Result<Vec<B::Extension>, Error> {
    if n_rows > n_ext_rows || weights.len() != n_cols || entries.len() != n_ext_rows * n_cols {
        return Err(Error::EncodingError);
    }
    #[cfg(feature = "parallel")]
    let result = (0..n_rows)
        .into_par_iter()
        .map(|row| {
            (0..n_cols).fold(B::Extension::zero(), |sum, column| {
                sum + weights[column] * entries[column * n_ext_rows + row]
            })
        })
        .collect();
    #[cfg(not(feature = "parallel"))]
    let result = (0..n_rows)
        .map(|row| {
            (0..n_cols).fold(B::Extension::zero(), |sum, column| {
                sum + weights[column] * entries[column * n_ext_rows + row]
            })
        })
        .collect();
    Ok(result)
}

fn mixed_inner_product<B: ShortBaseField>(
    base: &[B],
    extension: &[B::Extension],
) -> Result<B::Extension, Error> {
    if base.len() != extension.len() {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(base
        .iter()
        .zip(extension)
        .fold(B::Extension::zero(), |sum, (&base, &extension)| {
            sum + extension.mul_base(base)
        }))
}

fn mixed_row_inner_product<B: ShortBaseField>(
    entries: &[B],
    n_rows: usize,
    n_cols: usize,
    row: usize,
    weights: &[B::Extension],
) -> Result<B::Extension, Error> {
    if row >= n_rows || weights.len() != n_cols || entries.len() != n_rows * n_cols {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok((0..n_cols).fold(B::Extension::zero(), |sum, column| {
        sum + weights[column].mul_base(entries[column * n_rows + row])
    }))
}

fn extension_row_inner_product<B: ShortBaseField>(
    entries: &[B::Extension],
    n_rows: usize,
    n_cols: usize,
    row: usize,
    weights: &[B::Extension],
) -> Result<B::Extension, Error> {
    if row >= n_rows || weights.len() != n_cols || entries.len() != n_rows * n_cols {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok((0..n_cols).fold(B::Extension::zero(), |sum, column| {
        sum + weights[column] * entries[column * n_rows + row]
    }))
}

fn inner_product<E: ShortFieldElement>(left: &[E], right: &[E]) -> Result<E, Error> {
    if left.len() != right.len() {
        return Err(Error::InvalidNumberOfVariables);
    }
    #[cfg(feature = "parallel")]
    if left.len() >= LITEBULLET_PARALLEL_MIN {
        return Ok(left.par_iter().zip(right.par_iter())
            .fold(E::zero, |sum, (&left, &right)| sum + left * right)
            .reduce(E::zero, |left, right| left + right));
    }
    Ok(left.iter().zip(right).fold(E::zero(), |sum, (&left, &right)| sum + left * right))
}

fn tensor_weights<E: ShortFieldElement>(point: &[E]) -> Vec<E> {
    let mut weights = vec![E::one()];
    for challenge in point {
        let old_len = weights.len();
        let mut next = Vec::with_capacity(old_len * 2);
        for weight in weights {
            next.push(weight);
            next.push(weight * *challenge);
        }
        weights = next;
    }
    weights
}

fn tensor_weights_prefix<E: ShortFieldElement>(
    point: &[E],
    prefix_len: usize,
) -> Result<Vec<E>, Error> {
    let full_len = 1usize
        .checked_shl(point.len() as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if prefix_len == 0 || prefix_len > full_len {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok((0..prefix_len)
        .map(|index| tensor_weight_at(point, index))
        .collect())
}

fn tensor_weight_at<E: ShortFieldElement>(point: &[E], position: usize) -> E {
    let mut result = E::one();
    for bit in 0..point.len() {
        if (position >> bit) & 1 == 1 {
            result *= point[point.len() - bit - 1];
        }
    }
    result
}

fn tensor_inner_product<E: ShortFieldElement>(left: &[E], right: &[E]) -> Result<E, Error> {
    if left.len() != right.len() {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(left
        .iter()
        .zip(right)
        .fold(E::one(), |product, (&left, &right)| {
            product * (E::one() + left * right)
        }))
}

fn mle_eval<E: ShortFieldElement>(values: &[E], point: &[E]) -> Option<E> {
    if values.is_empty() || values.len() != (1usize).checked_shl(point.len() as u32)? {
        return None;
    }
    let mut folded = values.to_vec();
    let mut current_len = folded.len();
    for challenge in point {
        let half = current_len / 2;
        let (active, _) = folded.split_at_mut(current_len);
        let (lower, upper) = active.split_at_mut(half);
        for index in 0..half {
            lower[index] += upper[index] * *challenge;
        }
        current_len = half;
    }
    Some(folded[0])
}

fn sample_without_replacement(
    count: usize,
    population: usize,
    seed: [u8; DIGEST_BYTES],
) -> Result<Vec<usize>, Error> {
    if count == 0 || count > population {
        return Err(Error::InvalidNumberOfVariables);
    }
    if count == population {
        return Ok((0..population).collect());
    }
    use ark_std::collections::BTreeMap;
    let mut swaps = BTreeMap::new();
    let mut output = Vec::with_capacity(count);
    let mut counter = 0u64;
    for offset in 0..count {
        let remaining = population - offset;
        let sampled = sample_below(seed, &mut counter, remaining)?;
        let last = remaining - 1;
        let sampled_value = *swaps.get(&sampled).unwrap_or(&sampled);
        let last_value = *swaps.get(&last).unwrap_or(&last);
        swaps.insert(sampled, last_value);
        output.push(sampled_value);
    }
    Ok(output)
}

fn sample_below(seed: [u8; DIGEST_BYTES], counter: &mut u64, upper: usize) -> Result<usize, Error> {
    if upper == 0 {
        return Err(Error::InvalidNumberOfVariables);
    }
    let range = 1u128 << 64;
    let upper_u128 = upper as u128;
    let acceptance_limit = range - range % upper_u128;
    loop {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"qafold-short-index/v1");
        hasher.update(&seed);
        hasher.update(&counter.to_le_bytes());
        *counter = counter.checked_add(1).ok_or(Error::TranscriptError)?;
        let digest = hasher.finalize();
        let candidate =
            u64::from_le_bytes(
                digest.as_bytes()[..8].try_into().map_err(|_| Error::TranscriptError)?,
            ) as u128;
        if candidate < acceptance_limit {
            return Ok((candidate % upper_u128) as usize);
        }
    }
}

fn encoded_query_len(row_len: usize, element_bytes: usize, path: &ShortQaMerklePath) -> usize {
    8 + row_len * element_bytes + 8 + path.siblings.len() * DIGEST_BYTES
}

fn encoded_base_rows_len<B: ShortBaseField>(rows: &ShortQaBaseRows<B>) -> usize {
    match rows {
        ShortQaBaseRows::Partial(queries) => {
            1 + 8
                + queries
                    .iter()
                    .map(|query| {
                        encoded_query_len(query.row.len(), B::CANONICAL_BYTES, &query.path)
                    })
                    .sum::<usize>()
        }
        ShortQaBaseRows::AllRows {
            encoded_entries, ..
        } => 1 + 8 + 8 + 8 + encoded_entries.len() * B::CANONICAL_BYTES,
    }
}

fn encoded_extension_rows_len<B: ShortBaseField>(rows: &ShortQaExtensionRows<B>) -> usize {
    match rows {
        ShortQaExtensionRows::Partial(queries) => {
            1 + 8
                + queries
                    .iter()
                    .map(|query| {
                        encoded_query_len(
                            query.row.len(),
                            B::Extension::canonical_byte_len(),
                            &query.path,
                        )
                    })
                    .sum::<usize>()
        }
        ShortQaExtensionRows::AllRows {
            encoded_entries, ..
        } => 1 + 8 + 8 + 8 + encoded_entries.len() * B::Extension::canonical_byte_len(),
    }
}

fn base_rows_query_count<B: ShortBaseField>(rows: &ShortQaBaseRows<B>) -> usize {
    match rows {
        ShortQaBaseRows::Partial(queries) => queries.len(),
        ShortQaBaseRows::AllRows { n_rows, .. } => *n_rows,
    }
}

fn extension_rows_query_count<B: ShortBaseField>(rows: &ShortQaExtensionRows<B>) -> usize {
    match rows {
        ShortQaExtensionRows::Partial(queries) => queries.len(),
        ShortQaExtensionRows::AllRows { n_rows, .. } => *n_rows,
    }
}

fn write_base_rows<B: ShortBaseField>(
    output: &mut Vec<u8>,
    rows: &ShortQaBaseRows<B>,
) -> Result<(), Error> {
    match rows {
        ShortQaBaseRows::Partial(queries) => {
            output.push(0);
            write_len(output, queries.len())?;
            for query in queries {
                write_base_query::<B>(output, query)?;
            }
        }
        ShortQaBaseRows::AllRows {
            encoded_entries,
            n_rows,
            n_cols,
        } => {
            output.push(1);
            write_len(output, *n_rows)?;
            write_len(output, *n_cols)?;
            write_len(output, encoded_entries.len())?;
            for value in encoded_entries {
                write_base::<B>(output, *value)?;
            }
        }
    }
    Ok(())
}

fn write_extension_rows<B: ShortBaseField>(
    output: &mut Vec<u8>,
    rows: &ShortQaExtensionRows<B>,
) -> Result<(), Error> {
    match rows {
        ShortQaExtensionRows::Partial(queries) => {
            output.push(0);
            write_len(output, queries.len())?;
            for query in queries {
                write_extension_query::<B>(output, query)?;
            }
        }
        ShortQaExtensionRows::AllRows {
            encoded_entries,
            n_rows,
            n_cols,
        } => {
            output.push(1);
            write_len(output, *n_rows)?;
            write_len(output, *n_cols)?;
            write_len(output, encoded_entries.len())?;
            for value in encoded_entries {
                write_extension::<B>(output, *value)?;
            }
        }
    }
    Ok(())
}

fn write_base_query<B: ShortBaseField>(
    output: &mut Vec<u8>,
    query: &ShortQaBaseRowQuery<B>,
) -> Result<(), Error> {
    write_len(output, query.row.len())?;
    for value in &query.row {
        write_base::<B>(output, *value)?;
    }
    write_path(output, &query.path)
}

fn write_extension_query<B: ShortBaseField>(
    output: &mut Vec<u8>,
    query: &ShortQaExtensionRowQuery<B>,
) -> Result<(), Error> {
    write_len(output, query.row.len())?;
    for value in &query.row {
        write_extension::<B>(output, *value)?;
    }
    write_path(output, &query.path)
}

fn write_path(output: &mut Vec<u8>, path: &ShortQaMerklePath) -> Result<(), Error> {
    write_len(output, path.siblings.len())?;
    for sibling in &path.siblings {
        output.extend_from_slice(sibling);
    }
    Ok(())
}

fn write_base<B: ShortBaseField>(output: &mut Vec<u8>, value: B) -> Result<(), Error> {
    let start = output.len();
    output.resize(start + B::CANONICAL_BYTES, 0);
    value.write_canonical_bytes(&mut output[start..])
}

fn write_extension<B: ShortBaseField>(
    output: &mut Vec<u8>,
    value: B::Extension,
) -> Result<(), Error> {
    let start = output.len();
    output.resize(start + B::Extension::canonical_byte_len(), 0);
    value.write_canonical_bytes(&mut output[start..])
}

fn write_len(output: &mut Vec<u8>, value: usize) -> Result<(), Error> {
    let value = u64::try_from(value).map_err(|_| Error::EncodingError)?;
    output.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

fn extension_bytes<B: ShortBaseField>(value: B::Extension) -> Result<Vec<u8>, Error> {
    let mut output = vec![0u8; B::Extension::canonical_byte_len()];
    value.write_canonical_bytes(&mut output)?;
    Ok(output)
}

fn reserve_decode_vec<T>(len: usize) -> Result<Vec<T>, Error> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| Error::InvalidCommitment)?;
    Ok(values)
}

struct ByteReader<'a> {
    input: &'a [u8],
    cursor: usize,
}

impl<'a> ByteReader<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self { input, cursor: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], Error> {
        let end = self
            .cursor
            .checked_add(len)
            .ok_or(Error::InvalidCommitment)?;
        let bytes = self
            .input
            .get(self.cursor..end)
            .ok_or(Error::InvalidCommitment)?;
        self.cursor = end;
        Ok(bytes)
    }

    fn read_len(&mut self) -> Result<usize, Error> {
        let bytes: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| Error::InvalidCommitment)?;
        usize::try_from(u64::from_le_bytes(bytes)).map_err(|_| Error::InvalidCommitment)
    }

    fn read_base<B: ShortBaseField>(&mut self) -> Result<B, Error> {
        B::from_canonical_bytes(self.take(B::CANONICAL_BYTES)?).ok_or(Error::InvalidCommitment)
    }

    fn read_extension<B: ShortBaseField>(&mut self) -> Result<B::Extension, Error> {
        B::Extension::from_canonical_bytes(self.take(B::Extension::canonical_byte_len())?)
            .ok_or(Error::InvalidCommitment)
    }

    fn read_path(&mut self) -> Result<ShortQaMerklePath, Error> {
        let len = self.read_len()?;
        if len > self.remaining() / DIGEST_BYTES {
            return Err(Error::InvalidCommitment);
        }
        let mut siblings = reserve_decode_vec(len)?;
        for _ in 0..len {
            siblings.push(
                self.take(DIGEST_BYTES)?
                    .try_into()
                    .map_err(|_| Error::InvalidCommitment)?,
            );
        }
        Ok(ShortQaMerklePath { siblings })
    }

    fn read_base_query<B: ShortBaseField>(&mut self) -> Result<ShortQaBaseRowQuery<B>, Error> {
        let len = self.read_len()?;
        let row_bytes = self
            .remaining()
            .checked_sub(8)
            .ok_or(Error::InvalidCommitment)?;
        if len > row_bytes / B::CANONICAL_BYTES {
            return Err(Error::InvalidCommitment);
        }
        let mut row = reserve_decode_vec(len)?;
        for _ in 0..len {
            row.push(self.read_base::<B>()?);
        }
        let path = self.read_path()?;
        Ok(ShortQaBaseRowQuery { row, path })
    }

    fn read_extension_query<B: ShortBaseField>(
        &mut self,
    ) -> Result<ShortQaExtensionRowQuery<B>, Error> {
        let len = self.read_len()?;
        let element_bytes = B::Extension::canonical_byte_len();
        let row_bytes = self
            .remaining()
            .checked_sub(8)
            .ok_or(Error::InvalidCommitment)?;
        if len > row_bytes / element_bytes {
            return Err(Error::InvalidCommitment);
        }
        let mut row = reserve_decode_vec(len)?;
        for _ in 0..len {
            row.push(self.read_extension::<B>()?);
        }
        let path = self.read_path()?;
        Ok(ShortQaExtensionRowQuery { row, path })
    }

    fn read_base_rows<B: ShortBaseField>(&mut self) -> Result<ShortQaBaseRows<B>, Error> {
        let mode = *self.take(1)?.first().ok_or(Error::InvalidCommitment)?;
        match mode {
            0 => {
                let len = self.read_len()?;
                if len > self.remaining() / 16 {
                    return Err(Error::InvalidCommitment);
                }
                let mut queries = reserve_decode_vec(len)?;
                for _ in 0..len {
                    queries.push(self.read_base_query::<B>()?);
                }
                Ok(ShortQaBaseRows::Partial(queries))
            }
            1 => {
                let n_rows = self.read_len()?;
                let n_cols = self.read_len()?;
                let len = self.read_len()?;
                if len != n_rows.checked_mul(n_cols).ok_or(Error::InvalidCommitment)?
                    || len > self.remaining() / B::CANONICAL_BYTES
                {
                    return Err(Error::InvalidCommitment);
                }
                let mut encoded_entries = reserve_decode_vec(len)?;
                for _ in 0..len {
                    encoded_entries.push(self.read_base::<B>()?);
                }
                Ok(ShortQaBaseRows::AllRows {
                    encoded_entries,
                    n_rows,
                    n_cols,
                })
            }
            _ => Err(Error::InvalidCommitment),
        }
    }

    fn read_extension_rows<B: ShortBaseField>(&mut self) -> Result<ShortQaExtensionRows<B>, Error> {
        let mode = *self.take(1)?.first().ok_or(Error::InvalidCommitment)?;
        match mode {
            0 => {
                let len = self.read_len()?;
                if len > self.remaining() / 16 {
                    return Err(Error::InvalidCommitment);
                }
                let mut queries = reserve_decode_vec(len)?;
                for _ in 0..len {
                    queries.push(self.read_extension_query::<B>()?);
                }
                Ok(ShortQaExtensionRows::Partial(queries))
            }
            1 => {
                let n_rows = self.read_len()?;
                let n_cols = self.read_len()?;
                let len = self.read_len()?;
                let element_bytes = B::Extension::canonical_byte_len();
                if len != n_rows.checked_mul(n_cols).ok_or(Error::InvalidCommitment)?
                    || len > self.remaining() / element_bytes
                {
                    return Err(Error::InvalidCommitment);
                }
                let mut encoded_entries = reserve_decode_vec(len)?;
                for _ in 0..len {
                    encoded_entries.push(self.read_extension::<B>()?);
                }
                Ok(ShortQaExtensionRows::AllRows {
                    encoded_entries,
                    n_rows,
                    n_cols,
                })
            }
            _ => Err(Error::InvalidCommitment),
        }
    }

    fn remaining(&self) -> usize {
        self.input.len().saturating_sub(self.cursor)
    }

    fn is_empty(&self) -> bool {
        self.cursor == self.input.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mersenne31_base_fold_matches_scalar_across_tiles() {
        use p3_mersenne_31::{Mersenne31, QM31};

        let column_stride = 640;
        let columns = 13;
        let entries: Vec<_> = (0..column_stride * columns)
            .map(|i| Mersenne31::from_u64(i as u64 * 1_234_567))
            .collect();
        let weights: Vec<_> = (0..columns)
            .map(|i| {
                QM31::from_basis_coefficients_fn(|j| {
                    Mersenne31::from_u64(((i + 1) * (j + 1)) as u64 * 76_543)
                })
            })
            .collect();

        for rows in [0, 1, 3, 16, 256, 528] {
            let expected: Vec<_> = (0..rows)
                .map(|row| {
                    entries.chunks_exact(column_stride).zip(&weights).fold(
                        QM31::zero(),
                        |sum, (column, &weight)| sum + weight.mul_base(column[row]),
                    )
                })
                .collect();
            assert_eq!(
                base_systematic_fold::<Mersenne31>(&entries, column_stride, rows, columns, &weights)
                    .unwrap(),
                expected
            );
        }
    }

    #[test]
    fn cache_release_is_joined_on_success_error_and_panic() {
        use std::sync::{atomic::{AtomicUsize, Ordering}, Arc};

        struct ReleaseProbe(Arc<AtomicUsize>);
        impl Drop for ReleaseProbe {
            fn drop(&mut self) {
                // A quick reduction must still wait for nontrivial destruction.
                std::thread::sleep(std::time::Duration::from_millis(5));
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        for overlap in [false, true] {
            let codeword_released = Arc::new(AtomicUsize::new(0));
            let tree_released = Arc::new(AtomicUsize::new(0));
            let cache = (Some(ReleaseProbe(codeword_released.clone())), ReleaseProbe(tree_released.clone()));
            let mut responses = Vec::new();
            let result = reduce_while_releasing_cache(cache, overlap, || {
                responses.extend([3u64, 5, 8]);
                13
            });
            assert_eq!(result, 13);
            assert_eq!(responses, [3, 5, 8]);
            assert_eq!(codeword_released.load(Ordering::SeqCst), 1);
            assert_eq!(tree_released.load(Ordering::SeqCst), 1);

            let released = Arc::new(AtomicUsize::new(0));
            let result: Result<(), Error> = reduce_while_releasing_cache(
                ReleaseProbe(released.clone()), overlap, || Err(Error::InvalidCommitment),
            );
            assert!(matches!(result, Err(Error::InvalidCommitment)));
            assert_eq!(released.load(Ordering::SeqCst), 1);

            let released = Arc::new(AtomicUsize::new(0));
            let panic_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                reduce_while_releasing_cache(ReleaseProbe(released.clone()), overlap, || -> () {
                    panic!("test reduction unwind");
                });
            }));
            assert!(panic_result.is_err());
            assert_eq!(released.load(Ordering::SeqCst), 1);

            // The AllRows wire payload owns its codeword; only the unused tree
            // belongs to the release branch, so that payload must stay alive.
            let payload_released = Arc::new(AtomicUsize::new(0));
            let payload = ReleaseProbe(payload_released.clone());
            let tree_released = Arc::new(AtomicUsize::new(0));
            reduce_while_releasing_cache(
                (None::<ReleaseProbe>, ReleaseProbe(tree_released.clone())), overlap, || (),
            );
            assert_eq!(tree_released.load(Ordering::SeqCst), 1);
            assert_eq!(payload_released.load(Ordering::SeqCst), 0);
            drop(payload);
            assert_eq!(payload_released.load(Ordering::SeqCst), 1);
        }
    }

    fn check_litebullet_parallel_and_sparse<B: ShortBaseField>() {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(0x127_117e);
        for length in [1usize, 2, 256, 1 << 14, 1 << 16] {
            let left = (0..length).map(|_| B::Extension::from_basis_coefficients_fn(|_| B::sample_uniform(&mut rng))).collect::<Vec<_>>();
            let right = (0..length).map(|_| B::Extension::from_basis_coefficients_fn(|_| B::sample_uniform(&mut rng))).collect::<Vec<_>>();
            let claim = inner_product_serial_reference(&left, &right).unwrap();
            let mut expected = ShortTranscriptWriter::<B>::new();
            let serial = prove_litebullet_serial_reference::<B>(claim, left.clone(), right.clone(), &mut expected, b"differential").unwrap();
            let mut actual = ShortTranscriptWriter::<B>::new();
            let parallel = prove_litebullet::<B>(claim, left, right.clone(), &mut actual, b"differential").unwrap();
            assert_eq!(actual.responses, expected.responses);
            assert_eq!(actual.challenge_digest(b"after-proof"), expected.challenge_digest(b"after-proof"));
            assert_eq!(parallel.a_point, serial.a_point);
            assert_eq!(parallel.b_point, serial.b_point);
            assert_eq!(parallel.a_value, serial.a_value);
            assert_eq!(parallel.b_value, serial.b_value);
            // Include repeated positions and positions that collide after folds.
            let indices = RowSelection::Partial(vec![0, length - 1, 0, length / 2, length / 4]);
            let weights = (0..indices.len()).map(|_| B::Extension::from_basis_coefficients_fn(|_| B::sample_uniform(&mut rng))).collect::<Vec<_>>();
            let mut dense = vec![B::Extension::zero(); length];
            for (index, &weight) in indices.iter().zip(&weights) { dense[index] += weight; }
            let claim = inner_product_serial_reference(&dense, &right).unwrap();
            let mut expected = ShortTranscriptWriter::<B>::new();
            let serial = prove_litebullet_serial_reference::<B>(claim, dense, right.clone(), &mut expected, b"sparse-differential").unwrap();
            let mut actual = ShortTranscriptWriter::<B>::new();
            let sparse = prove_sparse_litebullet::<B>(claim, length, &indices, &weights, right, &mut actual, b"sparse-differential").unwrap();
            assert_eq!(actual.responses, expected.responses);
            assert_eq!(actual.challenge_digest(b"after-proof"), expected.challenge_digest(b"after-proof"));
            assert_eq!(sparse.a_point, serial.a_point);
            assert_eq!(sparse.b_point, serial.b_point);
            assert_eq!(sparse.a_value, serial.a_value);
            assert_eq!(sparse.b_value, serial.b_value);
        }
    }

    #[test]
    fn litebullet_parallel_and_sparse_preserve_serial_transcript() {
        check_litebullet_parallel_and_sparse::<crate::qafold_short::Mersenne127>();
        check_litebullet_parallel_and_sparse::<crate::qafold_short::Prime65521>();
    }

    use crate::qafold_short::Prime65521;
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use p3_goldilocks::Goldilocks;
    use p3_mersenne_31::Mersenne31;

    fn check_blake3_row_hashing<B: ShortBaseField>() {
        let rows = 128;
        for width in [1, 16, 128, 300] {
            let base: Vec<_> = (0..rows * width)
                .map(|i| B::from_u64(i as u64 + 1)).collect();
            let extension: Vec<_> = (0..rows * width)
                .map(|i| B::Extension::from_basis_coefficients_fn(|j|
                    B::from_u64((i * B::EXTENSION_DEGREE + j + 1) as u64)))
                .collect();
            let mut base_columns = base.clone();
            let mut extension_columns = extension.clone();
            for row in 0..rows {
                for column in 0..width {
                    base_columns[column * rows + row] = base[row * width + column];
                    extension_columns[column * rows + row] = extension[row * width + column];
                }
            }
            let mut base_leaves = vec![[0; DIGEST_BYTES]; rows];
            let mut extension_leaves = base_leaves.clone();
            hash_base_rows_into::<B>(&base, width, &mut base_leaves).unwrap();
            hash_extension_rows_into::<B>(&extension, width, &mut extension_leaves).unwrap();
            for row in 0..rows {
                assert_eq!(base_leaves[row], hash_base_row::<B>(&base[row * width..(row + 1) * width]).unwrap());
                assert_eq!(base_leaves[row], hash_base_encoded_row::<B>(&base_columns, rows, width, row).unwrap());
                assert_eq!(extension_leaves[row], hash_extension_row::<B>(&extension[row * width..(row + 1) * width]).unwrap());
                assert_eq!(extension_leaves[row], hash_extension_encoded_row::<B>(&extension_columns, rows, width, row).unwrap());
                assert_ne!(base_leaves[row], extension_leaves[row]);
            }
            // Independent streaming serialization must match the batched payload.
            let mut expected = blake3::Hasher::new();
            absorb_framed(&mut expected, b"domain", LEAF_BASE_DOMAIN);
            absorb_framed(&mut expected, b"width", &(width as u64).to_le_bytes());
            let mut wrong_domain = blake3::Hasher::new();
            absorb_framed(&mut wrong_domain, b"domain", LEAF_EXTENSION_DOMAIN);
            absorb_framed(&mut wrong_domain, b"width", &(width as u64).to_le_bytes());
            let mut bytes = vec![0; B::CANONICAL_BYTES];
            for value in &base[..width] {
                value.write_canonical_bytes(&mut bytes).unwrap();
                expected.update(&bytes);
                wrong_domain.update(&bytes);
            }
            assert_eq!(base_leaves[0], *expected.finalize().as_bytes());
            let wrong_domain_digest = *wrong_domain.finalize().as_bytes();
            assert_ne!(base_leaves[0], wrong_domain_digest);
            let tree = Blake3MerkleTree::from_leaves(base_leaves.clone()).unwrap();
            let tiled_tree = build_base_tree::<B>(&base_columns, rows, width).unwrap();
            assert_eq!(tiled_tree.root(), tree.root());
            for row in 0..rows {
                let path = tree.path(row).unwrap();
                assert!(verify_merkle_path(base_leaves[row], row, rows, &path, &tree.root()));
                assert!(!verify_merkle_path(wrong_domain_digest, row, rows, &path, &tree.root()));
            }
        }
        let mut leaf = [[0; DIGEST_BYTES]; 1];
        assert!(hash_base_rows_into::<B>(&[], 1, &mut leaf).is_err());
        assert!(hash_base_rows_into::<B>(&[], 0, &mut []).is_err());
        assert!(hash_extension_rows_into::<B>(&[], 1, &mut leaf).is_err());
        assert!(hash_extension_rows_into::<B>(&[], 0, &mut []).is_err());
        assert!(hash_base_encoded_row::<B>(&[], usize::MAX, 2, 0).is_err());
        assert!(hash_extension_encoded_row::<B>(&[], usize::MAX, 2, 0).is_err());
    }

    #[test]
    fn blake3_row_tiles_match_canonical_framing_and_paths() {
        check_blake3_row_hashing::<Prime65521>();
        check_blake3_row_hashing::<Mersenne31>();
        check_blake3_row_hashing::<Goldilocks>();
        check_blake3_row_hashing::<crate::qafold_short::Mersenne127>();
    }

    #[test]
    fn first_touch_matches_serial_columns_and_propagates_errors() {
        type F = crate::qafold_short::Mersenne127;
        let rows = 8192;
        let code = ShortQaCode::<F>::sample_systematic(rows, 2, [37; 32]).unwrap();
        let input: Vec<_> = (0..rows * 3).map(|i| F::from_u64(i as u64)).collect();
        let mut reference = vec![F::zero(); input.len() * 2];
        for (src, dst) in input.chunks(rows).zip(reference.chunks_mut(rows * 2)) {
            code.encode_base_into(src, dst).unwrap();
        }
        let actual = encode_columns_first_touch(&input, rows, rows * 2,
            |src, dst| code.encode_base_into(src, dst)).unwrap();
        assert_eq!(actual, reference);
        assert!(encode_columns_first_touch(&input, rows, rows * 2,
            |_, _| Err(Error::EncodingError)).is_err());
        assert!(encode_columns_first_touch(&input, 0, rows * 2,
            |_, _| Ok(())).is_err());
        assert!(encode_columns_first_touch(&input[..5], 3, rows * 2,
            |_, _| Ok(())).is_err());
    }

    const N_WITNESS: usize = 1 << 10;
    const EXTENSION_COLUMNS: usize = 4;
    const INDEX: usize = 2;
    const SECURITY_BITS: usize = 8;

    fn test_point_for<B: ShortBaseField>(n_witness: usize) -> Vec<B::Extension> {
        (0..n_witness.ilog2() as usize)
            .map(|coordinate| {
                B::Extension::from_basis_coefficients_fn(|coefficient| {
                    B::from_u64(
                        3 + coordinate as u64 * B::EXTENSION_DEGREE as u64 + coefficient as u64,
                    )
                })
            })
            .collect()
    }

    fn test_point<B: ShortBaseField>() -> Vec<B::Extension> {
        test_point_for::<B>(N_WITNESS)
    }

    fn mutate_top_row<B: ShortBaseField>(proof: &mut ShortQaFoldOpeningProof<B>) {
        match &mut proof.top_round.rows {
            ShortQaBaseRows::Partial(queries) => {
                let first = queries
                    .first_mut()
                    .and_then(|query| query.row.first_mut())
                    .expect("the top round must contain an authenticated row");
                *first += B::one();
            }
            ShortQaBaseRows::AllRows {
                encoded_entries, ..
            } => {
                let first = encoded_entries
                    .first_mut()
                    .expect("the top round must contain an encoded entry");
                *first += B::one();
            }
        }
    }

    fn rejects(result: Result<bool, Error>) -> bool {
        matches!(result, Ok(false) | Err(_))
    }

    fn check_public_seam<B: ShortBaseField>(seed: u64) {
        let pc =
            ShortQaFoldPC::<B>::new(N_WITNESS, EXTENSION_COLUMNS, INDEX, SECURITY_BITS).unwrap();
        let mut rng = StdRng::seed_from_u64(seed);
        let (pp, setup_commitments) = pc.setup(&mut rng).unwrap();
        assert_eq!(pc.recursive_index, 2);
        assert!(pp.sequence.codes().iter().all(|code| code.index() == 2));
        assert_eq!(setup_commitments.levels(), pp.sequence.codes().len());
        assert_eq!(pp.derived_parameters().len(), pp.sequence.codes().len());
        assert!(pp.derived_parameters().iter().next().flatten().is_none());
        assert_eq!(pp.setup_digest(), setup_commitments.setup_digest());
        pc.validate_setup_commitments(&pp, &setup_commitments)
            .unwrap();
        let witness = (0..N_WITNESS)
            .map(|position| B::from_u64(position as u64 + 1))
            .collect::<Vec<_>>();
        let point = test_point::<B>();
        let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
        let (claimed_value, proof, prover_reduction) = pc
            .open_with_reduction(&pp, &commitment, &point, cache)
            .unwrap();

        let reduction = pc
            .verify_opening_reduction(&pp, &commitment, &point, claimed_value, &proof)
            .unwrap();
        assert_eq!(prover_reduction, reduction);
        assert!(reduction.ok);
        assert_eq!(
            reduction.pending_h_claims.len(),
            pp.sequence.codes().len().saturating_sub(1)
        );
        assert!(pc
            .verify(&pp, &commitment, &point, claimed_value, &proof)
            .unwrap());

        let bytes = proof.to_bytes().unwrap();
        assert_eq!(bytes.len(), proof.encoded_len());
        let decoded = ShortQaFoldOpeningProof::<B>::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, proof);
        let mut legacy_bytes = bytes.clone();
        legacy_bytes[..8].copy_from_slice(b"QFSHORT3");
        assert!(ShortQaFoldOpeningProof::<B>::from_bytes(&legacy_bytes).is_err());
        assert!(pc
            .verify(&pp, &commitment, &point, claimed_value, &decoded)
            .unwrap());

        let proximity_rf_layers = pp.sequence.proximity_rf_layers();
        let expected_queries = pp
            .sequence
            .codes()
            .iter()
            .rev()
            .map(|code| {
                let available_rows = code.codeword_len().unwrap();
                code.num_queries(pp.security_bits, proximity_rf_layers, available_rows)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(proof.round_query_counts(), expected_queries);
        assert!(
            matches!(proof.top_round.rows, ShortQaBaseRows::AllRows { .. })
                || proof
                    .extension_rounds
                    .iter()
                    .any(|round| matches!(round.rows, ShortQaExtensionRows::AllRows { .. }))
        );

        assert!(rejects(pc.verify(
            &pp,
            &commitment,
            &point,
            claimed_value + B::Extension::one(),
            &proof,
        )));

        let mut tampered_commitment = commitment;
        tampered_commitment.root[0] ^= 1;
        assert!(rejects(pc.verify(
            &pp,
            &tampered_commitment,
            &point,
            claimed_value,
            &proof,
        )));

        let mut tampered_proof = proof.clone();
        mutate_top_row(&mut tampered_proof);
        assert!(rejects(pc.verify(
            &pp,
            &commitment,
            &point,
            claimed_value,
            &tampered_proof,
        )));
    }


    #[test]
    fn mersenne127_all_two_roundtrips_decide_and_rejects_schedule_mismatch() {
        type B = crate::qafold_short::Mersenne127;
        let pc = ShortQaFoldPC::<B>::new(1024, 4, 2, 8).unwrap();
        let mixed = ShortQaFoldPC::<B>::new_with_recursive_index(1024, 4, 2, 4, 8).unwrap();
        let explicit_all_two = ShortQaFoldPC::<B>::new_with_recursive_index(1024, 4, 2, 2, 8).unwrap();
        let (pp, setup) = pc.setup(&mut StdRng::seed_from_u64(113)).unwrap();
        let (mixed_pp, mixed_setup) = mixed.setup(&mut StdRng::seed_from_u64(113)).unwrap();
        let (explicit_pp, _) = explicit_all_two.setup(&mut StdRng::seed_from_u64(113)).unwrap();
        assert_eq!(pp.parameter_digest, explicit_pp.parameter_digest);
        assert_eq!(pc.recursive_index, 2);
        assert_eq!(pp.sequence.codes().len(), 5);
        assert!(pp.sequence.codes().iter().all(|code| code.index() == 2));
        assert_ne!(pp.parameter_digest, mixed_pp.parameter_digest);
        assert_ne!(pp.setup_digest(), mixed_pp.setup_digest());
        let witness = (0..1024).map(|index| B::from_u64(index + 1)).collect::<Vec<_>>();
        let point = test_point_for::<B>(1024);
        let expected = mle_eval(&witness, &point).unwrap();
        let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
        let (value, proof, prover_reduction) = pc.open_with_reduction(&pp, &commitment, &point, cache).unwrap();
        assert_eq!(value, expected);
        let proof = ShortQaFoldOpeningProof::<B>::from_bytes(&proof.to_bytes().unwrap()).unwrap();
        let reduction = pc.verify_opening_reduction(&pp, &commitment, &point, value, &proof).unwrap();
        assert!(reduction.ok);
        assert_eq!(reduction, prover_reduction);
        assert_eq!(reduction.pending_h_claims.len(), 4);
        assert!(pc.verify(&pp, &commitment, &point, value, &proof).unwrap());
        let decide = pc.prove_decide(&pp, &setup, &prover_reduction).unwrap();
        let decide = ShortQaDecideProof::<B>::from_bytes(&decide.to_bytes().unwrap()).unwrap();
        assert!(pc.verify_decide(&pp, &setup, &reduction, &decide).unwrap());
        assert!(rejects(pc.verify(&pp, &commitment, &point, value + B::one(), &proof)));
        let mut changed_claim = reduction.clone();
        changed_claim.pending_h_claims[0].value += B::one();
        assert!(rejects(pc.verify_decide(&pp, &setup, &changed_claim, &decide)));
        assert!(rejects(mixed.verify(&pp, &commitment, &point, value, &proof)));
        assert!(rejects(mixed.verify(&mixed_pp, &commitment, &point, value, &proof)));
        assert!(pc.validate_setup_commitments(&pp, &mixed_setup).is_err());
        assert!(rejects(pc.verify_decide(&pp, &mixed_setup, &reduction, &decide)));
        for invalid in [0, 1, 3, 8] {
            assert!(ShortQaFoldPC::<B>::new_with_recursive_index(1024, 4, 2, invalid, 8).is_err());
        }
    }

    #[test]
    fn prime65521_public_seam_roundtrips_and_rejects_tampering() {
        check_public_seam::<Prime65521>(11);
    }

    #[test]
    fn mersenne31_public_seam_roundtrips_and_rejects_tampering() {
        check_public_seam::<Mersenne31>(13);
    }

    #[test]
    fn goldilocks_public_seam_roundtrips_and_rejects_tampering() {
        check_public_seam::<Goldilocks>(17);
    }

    #[test]
    fn extension_commit_preserves_column_major_encoding() {
        type B = Mersenne31;
        const ROWS: usize = 8;
        const COLS: usize = 4;

        let code = ShortQaCode::<B>::sample_systematic(ROWS, 4, [41u8; 32]).unwrap();
        let entries = (0..ROWS * COLS)
            .map(|index| {
                <B as ShortBaseField>::Extension::from_basis_coefficients_fn(|coefficient| {
                    B::from_u64(1 + index as u64 * B::EXTENSION_DEGREE as u64 + coefficient as u64)
                })
            })
            .collect::<Vec<_>>();
        let expected = entries
            .chunks(ROWS)
            .flat_map(|message| code.encode_extension(message).unwrap())
            .collect::<Vec<_>>();

        let (root, cache) = commit_extension_matrix::<B>(&code, &entries, ROWS, COLS).unwrap();
        assert_eq!(cache.encoded_entries, expected);
        assert_eq!(cache.n_ext_rows, code.codeword_len().unwrap());
        assert_eq!(cache.n_cols, COLS);
        assert_eq!(root, cache.tree.root());
    }

    #[test]
    fn security_target_is_bounded_by_the_extension_field() {
        assert!(matches!(
            ShortQaFoldPC::<Prime65521>::new(N_WITNESS, EXTENSION_COLUMNS, INDEX, 112,),
            Err(Error::InvalidParameters(_))
        ));
        assert!(matches!(
            ShortQaFoldPC::<Mersenne31>::new(N_WITNESS, EXTENSION_COLUMNS, INDEX, 108,),
            Err(Error::InvalidParameters(_))
        ));
        assert!(matches!(
            ShortQaFoldPC::<Goldilocks>::new(N_WITNESS, EXTENSION_COLUMNS, INDEX, 112,),
            Err(Error::InvalidParameters(_))
        ));
    }

    #[test]
    fn terminal_vector_is_bound_before_row_and_litebullet_challenges() {
        type B = Prime65521;
        const SMALL_WITNESS: usize = 64;

        let pc = ShortQaFoldPC::<B>::new(SMALL_WITNESS, EXTENSION_COLUMNS, INDEX, SECURITY_BITS)
            .unwrap();
        let mut rng = StdRng::seed_from_u64(23);
        let (pp, setup_commitments) = pc.setup(&mut rng).unwrap();
        assert_eq!(setup_commitments.levels(), 1);
        assert_eq!(pp.sequence.codes().len(), 1);
        let witness = (0..SMALL_WITNESS)
            .map(|position| B::from_u64(position as u64 + 1))
            .collect::<Vec<_>>();
        let point = test_point_for::<B>(SMALL_WITNESS);
        let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
        let (claimed_value, mut proof) = pc.open(&pp, &commitment, &point, cache).unwrap();
        assert!(proof.extension_rounds.is_empty());
        assert_eq!(proof.base_vector.len(), 2);

        let mut transcript = ShortTranscriptReader::<B>::new(&proof.responses);
        transcript.absorb_digest(b"parameters", &pp.parameter_digest);
        transcript.absorb_digest(b"commitment", &commitment.root);
        transcript.absorb_extensions(b"point", &point).unwrap();
        transcript
            .absorb_extension(b"claimed-value", claimed_value)
            .unwrap();
        let terminal_binding = NextLayerBinding::TerminalVector(
            hash_terminal_vector::<B>(&proof.base_vector).unwrap(),
        );
        let reduction = verify_base_round::<B>(
            pp.sequence.top_code().unwrap(),
            pp.security_bits,
            pp.sequence.rf_layers(),
            commitment.root,
            pp.sequence.base_columns().unwrap(),
            &point,
            claimed_value,
            terminal_binding,
            &proof.top_round,
            &mut transcript,
        )
        .unwrap()
        .unwrap();
        assert_eq!(reduction.next_point.len(), 1);
        let original_terminal_value = mle_eval(&proof.base_vector, &reduction.next_point).unwrap();
        let delta = <B as ShortBaseField>::Extension::one();
        proof.base_vector[0] += reduction.next_point[0] * delta;
        proof.base_vector[1] -= delta;
        assert_eq!(
            mle_eval(&proof.base_vector, &reduction.next_point),
            Some(original_terminal_value)
        );
        assert!(rejects(pc.verify(
            &pp,
            &commitment,
            &point,
            claimed_value,
            &proof,
        )));
    }

    #[test]
    fn next_root_changes_top_row_selection_before_authentication() {
        type B = Goldilocks;
        let pc =
            ShortQaFoldPC::<B>::new(N_WITNESS, EXTENSION_COLUMNS, INDEX, SECURITY_BITS).unwrap();
        let mut rng = StdRng::seed_from_u64(29);
        let (pp, _setup_commitments) = pc.setup(&mut rng).unwrap();
        let witness = (0..N_WITNESS)
            .map(|position| B::from_u64(position as u64 + 1))
            .collect::<Vec<_>>();
        let point = test_point::<B>();
        let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
        let (claimed_value, proof) = pc.open(&pp, &commitment, &point, cache).unwrap();
        let next_root = proof.extension_rounds.first().unwrap().root;
        let code = pp.sequence.top_code().unwrap();
        let n_cols = pp.sequence.base_columns().unwrap();
        let n_ext_rows = code.codeword_len().unwrap();
        let query_count = code
            .num_queries(
                pp.security_bits,
                pp.sequence.proximity_rf_layers(),
                n_ext_rows,
            )
            .unwrap();
        assert!(query_count < n_ext_rows);

        let replay = |binding: NextLayerBinding| {
            let mut transcript = ShortTranscriptReader::<B>::new(&proof.responses);
            transcript.absorb_digest(b"parameters", &pp.parameter_digest);
            transcript.absorb_digest(b"commitment", &commitment.root);
            transcript.absorb_extensions(b"point", &point).unwrap();
            transcript
                .absorb_extension(b"claimed-value", claimed_value)
                .unwrap();
            transcript.absorb_digest(b"round-root", &commitment.root);
            let _opening_vector = (0..n_cols)
                .map(|_| transcript.read_response())
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            let freivalds = (0..n_cols)
                .map(|_| transcript.challenge_extension(b"freivalds"))
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            absorb_next_layer_reader(&mut transcript, binding);
            let seed = transcript.challenge_digest(b"row-selection");
            (freivalds, seed)
        };

        let (freivalds, bound_seed) = replay(NextLayerBinding::ExtensionRoot(next_root));
        let mut changed_root = next_root;
        changed_root[0] ^= 1;
        let (_, changed_seed) = replay(NextLayerBinding::ExtensionRoot(changed_root));
        assert_ne!(bound_seed, changed_seed);
        let bound_rows = RowSelection::Partial(
            sample_without_replacement(query_count, n_ext_rows, bound_seed).unwrap(),
        );
        let changed_rows = RowSelection::Partial(
            sample_without_replacement(query_count, n_ext_rows, changed_seed).unwrap(),
        );
        assert_ne!(
            bound_rows.iter().collect::<Vec<_>>(),
            changed_rows.iter().collect::<Vec<_>>()
        );
        assert!(authenticate_base_rows::<B>(
            &proof.top_round.rows,
            &bound_rows,
            n_ext_rows,
            n_cols,
            &commitment.root,
            &freivalds,
        )
        .unwrap()
        .is_some());
        assert!(authenticate_base_rows::<B>(
            &proof.top_round.rows,
            &changed_rows,
            n_ext_rows,
            n_cols,
            &commitment.root,
            &freivalds,
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn malformed_lengths_are_rejected_before_allocation() {
        let mut huge_responses = PROOF_MAGIC.to_vec();
        huge_responses.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(ShortQaFoldOpeningProof::<Prime65521>::from_bytes(&huge_responses).is_err());

        let mut huge_queries = PROOF_MAGIC.to_vec();
        huge_queries.extend_from_slice(&0u64.to_le_bytes());
        huge_queries.push(0);
        huge_queries.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(ShortQaFoldOpeningProof::<Prime65521>::from_bytes(&huge_queries).is_err());

        let mut huge_rounds = PROOF_MAGIC.to_vec();
        huge_rounds.extend_from_slice(&0u64.to_le_bytes());
        huge_rounds.push(0);
        huge_rounds.extend_from_slice(&0u64.to_le_bytes());
        huge_rounds.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(ShortQaFoldOpeningProof::<Prime65521>::from_bytes(&huge_rounds).is_err());
    }

    #[test]
    fn cached_parameter_integrity_rejects_public_field_mutation() {
        type B = Prime65521;
        let pc =
            ShortQaFoldPC::<B>::new(N_WITNESS, EXTENSION_COLUMNS, INDEX, SECURITY_BITS).unwrap();
        let mut rng = StdRng::seed_from_u64(31);
        let (pp, setup_commitments) = pc.setup(&mut rng).unwrap();
        let witness = (0..N_WITNESS)
            .map(|position| B::from_u64(position as u64 + 1))
            .collect::<Vec<_>>();

        let mut changed_digest = pp.clone();
        changed_digest.parameter_digest[0] ^= 1;
        assert!(pc.commit_owned(&changed_digest, witness.clone()).is_err());

        let mut alternate_rng = StdRng::seed_from_u64(32);
        let (alternate_pp, alternate_setup) = pc.setup(&mut alternate_rng).unwrap();
        let mut changed_derived_parameters = pp.clone();
        changed_derived_parameters.derived_parameters = alternate_pp.derived_parameters;
        assert!(pc
            .commit_owned(&changed_derived_parameters, witness.clone())
            .is_err());
        assert!(pc
            .validate_setup_commitments(&pp, &setup_commitments)
            .is_ok());
        assert!(pc
            .validate_setup_commitments(&pp, &alternate_setup)
            .is_err());

        let mut changed_setup_digest = pp.clone();
        changed_setup_digest.setup_digest[0] ^= 1;
        assert!(pc
            .commit_owned(&changed_setup_digest, witness.clone())
            .is_err());

        let mut changed_sequence = pp;
        changed_sequence.sequence =
            ShortQaFold::new(N_WITNESS, EXTENSION_COLUMNS, INDEX, [0x42; DIGEST_BYTES]).unwrap();
        assert!(pc.commit_owned(&changed_sequence, witness).is_err());
    }
}

#[path = "row_commit.rs"]
mod row_commit;
use row_commit::*;

#[path = "decide/reduction.rs"]
mod decide;
pub use decide::{ShortEvalClaim, ShortEvalWithPoint, ShortMultiEvalReduction};

#[path = "decide/setup.rs"]
mod setup;
pub use setup::{
    ShortQaDerivedParameters, ShortQaFoldSetupCache, ShortQaFoldSetupCommitments,
    ShortQaFoldSetupLevel, ShortQaSetupRowQuery, ShortQaSetupRows, ShortQaSetupShape,
};

#[path = "decide/wire.rs"]
mod decide_wire;
pub use decide_wire::{ShortQaDecideProof, ShortQaDecideRound};

#[path = "decide/carry.rs"]
mod decide_carry;

#[path = "decide/protocol.rs"]
mod decide_protocol;

#[path = "decide/driver.rs"]
mod decide_driver;

#[path = "merged/protocol.rs"]
mod nonacc;
pub use nonacc::{
    ShortQaNonaccCommitment, ShortQaNonaccCommitmentCache, ShortQaNonaccPC,
    ShortQaNonaccParameters, ShortQaNonaccProof, ShortQaNonaccSetupCommitments,
};
