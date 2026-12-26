//! Executable QAFold opening and Decide protocol over the QA code sequence.
//!
//! The recursive opening, row sampling, Merkle authentication, and generator
//! reductions are checked through the constant-size base generator. Non-base
//! `H_j` claims are returned to the Decide phase, authenticated against the
//! setup commitments to `T_j || H_j`, and recursively discharged together
//! with the carry commitments.

use ark_crypto_primitives::{
    crh::CRHScheme,
    merkle_tree::{Config, LeafParam, MerkleTree, Path, TwoToOneParam},
    sponge::Absorb,
};
use ark_ff::{PrimeField, UniformRand};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::{borrow::Borrow, rand::RngCore, vec, vec::Vec};
use atomic_proof::{
    atomic_protocol::{EvalWithPointMat, EvalWithPointVec},
    EvalClaim, LiteBullet, MultiEval,
};
use fsproof::Transcript;
use mat::{utils::linear, xi};
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(test)]
use crate::recursive::column_major_col_mul;
use crate::{
    pc::{create_merkle_tree, encoded_row, BrakefoldCommitment},
    qafold::{qafold_index_for_level, QaCode, QaFold, QaRandomFoldableCode, QAFOLD_TOP_INDEX},
    recursive::{
        absorb_serialized, read_challenge, read_response, reduce_selection_left_litebullet_prover,
        verify_queried_rows, GeneratorMatrixClaim, RecursiveReduction, RecursiveRoundReduction,
        RecursiveRowQuery,
    },
    utils::{mle_eval_from_point, xi_prefix_inner_product, SelectMat},
};

/// Public QAFold parameters for one witness shape.
#[derive(Clone, Debug)]
pub struct QaFoldParameters<F: PrimeField> {
    /// QA code sequence ordered from the smallest source code to the largest.
    pub sequence: QaFold<F>,
    /// Derived source code at level `j`; level zero has no derived source.
    pub derived_codes: Vec<Option<QaRandomFoldableCode<F>>>,
    /// Number of interleaved columns reduced in every recursive round.
    pub switch_ratio: usize,
    /// Soundness target used to derive every row-query count.
    pub security_bits: usize,
    /// Exact length of the directly revealed constant-size base vector.
    pub base_vector_len: usize,
}

/// Prover-side state retained after committing to the top-level codeword.
pub struct QaFoldCommitmentCache<F: PrimeField, C: Config> {
    encoded_entries: Vec<F>,
    n_ext_rows: usize,
    n_cols: usize,
    tree: MerkleTree<C>,
}

/// One setup-phase commitment to `T_j || H_j` under the derived source code.
pub struct QaFoldSetupLevel<F: PrimeField, C: Config> {
    /// Canonical setup root used by the verifier.
    pub commitment: BrakefoldCommitment<C>,
    /// Incoming RF diagonal columns preceding `H_j`.
    pub t_columns: Vec<Vec<F>>,
    cache: QaFoldCommitmentCache<F, C>,
}

/// Setup-phase commitments indexed by generator level.
pub struct QaFoldSetupCommitments<F: PrimeField, C: Config> {
    levels: Vec<Option<QaFoldSetupLevel<F, C>>>,
}

impl<F: PrimeField, C: Config> QaFoldSetupCommitments<F, C> {
    /// Returns the setup commitment for a non-base level.
    pub fn level(&self, level: usize) -> Result<&QaFoldSetupLevel<F, C>, Error> {
        self.levels
            .get(level)
            .and_then(Option::as_ref)
            .ok_or(Error::InvalidCommitment)
    }
}

/// A QAFold opening and its Fiat--Shamir transcript.
#[derive(Clone, Debug)]
pub struct QaFoldOpeningProof<F: PrimeField, C: Config> {
    /// Recursive code-switching reduction.
    pub reduction: RecursiveReduction<F, C>,
    /// Transcript containing all prover responses and verifier challenges.
    pub transcript: Transcript<F>,
}

/// One non-base fixed-matrix claim left for the setup-commit Decide phase.
#[derive(Clone, Debug)]
pub struct QaPendingHClaim<F: PrimeField> {
    /// QA generator level that produced this claim.
    pub level: usize,
    /// MLE claim on the setup-committed matrix `H_j`.
    pub claim: EvalWithPointMat<F>,
}

/// Result of replaying the recursive QAFold opening as a subprotocol.
#[derive(Clone, Debug)]
pub struct QaFoldVerificationReduction<F: PrimeField> {
    /// Whether the recursive opening and the direct `G_0` check accepted.
    pub ok: bool,
    /// Non-base `H_j` claims that must be discharged by recursive Decide.
    pub pending_h_claims: Vec<QaPendingHClaim<F>>,
}

/// One authenticated row from the setup and optional carry commitments.
#[derive(Clone, Debug)]
pub struct QaFoldDecideRowQuery<F: PrimeField, C: Config> {
    /// Row opened from the setup commitment to `T_j || H_j`.
    pub setup_row: Vec<F>,
    /// Row opened from the incoming carry commitment, or empty at the top.
    pub carry_row: Vec<F>,
    /// Merkle path for the setup row.
    pub setup_path: Path<C>,
    /// Merkle path for the carry row when an incoming carry exists.
    pub carry_path: Option<Path<C>>,
}

/// One recursive QAFold Decide level.
#[derive(Clone, Debug)]
pub struct QaFoldDecideRound<F: PrimeField, C: Config> {
    /// Generator level processed by this round.
    pub level: usize,
    /// Carry root committed for the next lower level.
    pub next_carry_root: Option<C::InnerDigest>,
    /// Queried rows authenticating the setup and incoming carry matrices.
    pub queried_rows: Vec<QaFoldDecideRowQuery<F, C>>,
}

/// Proof that discharges all pending QAFold generator claims.
#[derive(Clone, Debug)]
pub struct QaFoldDecideProof<F: PrimeField, C: Config> {
    /// Decide rounds ordered from the largest generator level to level one.
    pub rounds: Vec<QaFoldDecideRound<F, C>>,
    /// Constant-size terminal folded vector revealed after the level-one round.
    pub base_vector: Vec<F>,
    /// Fiat--Shamir transcript for all Decide reductions.
    pub transcript: Transcript<F>,
}

#[derive(Clone, Debug)]
struct QaRfcTClaim<F: PrimeField> {
    layer: usize,
    claim: EvalWithPointVec<F>,
}

#[derive(Clone, Debug)]
struct QaCodeSwitchCarry<F: PrimeField> {
    generator_claim: GeneratorMatrixClaim<F>,
    folded_claim: EvalWithPointVec<F>,
    t_claims: Vec<QaRfcTClaim<F>>,
}

struct QaFoldCarryCache<F: PrimeField, C: Config> {
    message_entries: Vec<F>,
    cache: QaFoldCommitmentCache<F, C>,
}

/// QAFold polynomial-commitment facade used by the scaling benchmark.
pub struct QaFoldPC<F: PrimeField, C: Config, H: CRHScheme> {
    /// Number of field elements in the committed witness.
    pub n_witness: usize,
    /// Number of interleaved columns in every recursive switch.
    pub n_cols: usize,
    /// Top-level QA inverse rate, fixed to two.
    pub index: usize,
    /// Soundness target in bits.
    pub security_bits: usize,
    _marker: core::marker::PhantomData<(F, C, H)>,
}

impl<F, C, H> QaFoldPC<F, C, H>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    /// Constructs a QAFold PCS for a fixed witness shape.
    pub fn new(
        n_witness: usize,
        n_cols: usize,
        index: usize,
        security_bits: usize,
    ) -> Result<Self, Error> {
        if n_witness == 0
            || !n_witness.is_power_of_two()
            || n_cols <= 1
            || !n_cols.is_power_of_two()
            || n_witness % n_cols != 0
            || index != QAFOLD_TOP_INDEX
            || security_bits == 0
        {
            return Err(Error::EncodingError);
        }
        Ok(Self {
            n_witness,
            n_cols,
            index,
            security_bits,
            _marker: core::marker::PhantomData,
        })
    }

    /// Samples the complete geometric QA sequence down to its smallest source.
    pub fn setup<R: RngCore>(
        &self,
        rng: &mut R,
    ) -> Result<(QaFoldParameters<F>, QaFoldSetupCommitments<F, C>), Error> {
        if self.index != QAFOLD_TOP_INDEX {
            return Err(Error::EncodingError);
        }
        let mut message_len = self.n_witness / self.n_cols;
        let mut descending_lengths = Vec::new();
        loop {
            descending_lengths.push(message_len);
            if message_len < self.n_cols {
                break;
            }
            if message_len % self.n_cols != 0 {
                return Err(Error::EncodingError);
            }
            message_len /= self.n_cols;
        }
        descending_lengths.reverse();
        let levels = descending_lengths.len();
        let codes = descending_lengths
            .into_iter()
            .enumerate()
            .map(|(level, length)| {
                QaCode::sample_systematic(length, qafold_index_for_level(level, levels)?, &mut *rng)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let sequence = QaFold::new(codes, self.n_cols)?;
        let mut derived_codes = Vec::with_capacity(sequence.levels());
        derived_codes.push(None);
        for level in 1..sequence.levels() {
            let target = sequence.code(level - 1)?;
            let derived = QaRandomFoldableCode::sample(level - 1, target, self.n_cols, &mut *rng)?;
            if derived.message_len(target)? != sequence.code(level)?.message_len() {
                return Err(Error::EncodingError);
            }
            derived_codes.push(Some(derived));
        }
        let smallest_source = sequence.code(0)?.message_len();
        let parameters = QaFoldParameters {
            sequence,
            derived_codes,
            switch_ratio: self.n_cols,
            security_bits: self.security_bits,
            base_vector_len: smallest_source,
        };
        let setup_commitments = build_setup_commitments::<F, C, H>(&parameters)?;
        Ok((parameters, setup_commitments))
    }

    /// Commits to an owned column-major witness using the largest QA code.
    pub fn commit_owned(
        &self,
        pp: &QaFoldParameters<F>,
        witness: Vec<F>,
    ) -> Result<(BrakefoldCommitment<C>, QaFoldCommitmentCache<F, C>), Error> {
        let top_level = pp
            .sequence
            .levels()
            .checked_sub(1)
            .ok_or(Error::EncodingError)?;
        let n_rows = self.n_witness / self.n_cols;
        if pp.switch_ratio != self.n_cols
            || pp.sequence.code(top_level)?.message_len() != n_rows
            || witness.len() != self.n_witness
        {
            return Err(Error::EncodingError);
        }
        encode_owned_matrix::<F, C, H>(pp.sequence.code(top_level)?, witness, n_rows, self.n_cols)
    }

    /// Opens one MLE evaluation with recursive QA code switching.
    pub fn open(
        &self,
        pp: &QaFoldParameters<F>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        cache: QaFoldCommitmentCache<F, C>,
    ) -> Result<QaFoldOpeningProof<F, C>, Error> {
        let n_rows = self.n_witness / self.n_cols;
        let expected_point_len = n_rows.ilog2() as usize + self.n_cols.ilog2() as usize;
        if point.len() != expected_point_len {
            return Err(Error::InvalidNumberOfVariables);
        }
        let col_log = self.n_cols.ilog2() as usize;
        let col_weights = xi::xi_from_challenges(&point[..col_log]);
        let row_weights = xi::xi_from_challenges(&point[col_log..]);
        let initial_opening_vector = systematic_row_projection_from_encoded(
            &cache.encoded_entries,
            cache.n_ext_rows,
            n_rows,
            self.n_cols,
            &row_weights,
        )?;
        let initial_value = linear::inner_product_slice(&initial_opening_vector, &col_weights);

        let mut transcript = Transcript::new(F::zero());
        transcript.push_response(initial_value);
        for coordinate in point {
            transcript.push_response(*coordinate);
        }

        let mut entries = Vec::new();
        let mut current_rows = n_rows;
        let current_cols = self.n_cols;
        let mut current_point = point.to_vec();
        let mut first_opening = Some((initial_opening_vector, initial_value));
        let mut prepared_cache = Some((commitment.root.clone(), cache));
        let mut rounds = Vec::with_capacity(pp.sequence.levels());

        for level in (0..pp.sequence.levels()).rev() {
            let code = pp.sequence.code(level)?;
            if code.message_len() != current_rows {
                return Err(Error::EncodingError);
            }
            let (root, round_cache) = prepared_cache.take().ok_or(Error::InvalidCommitment)?;
            let (mut round, folded, next_prepared) = reduce_round_prover::<F, C, H>(
                code,
                pp,
                level,
                root,
                round_cache,
                entries,
                current_rows,
                current_cols,
                &current_point,
                first_opening.take(),
                &mut transcript,
            )?;
            prepared_cache = next_prepared;
            entries = folded;
            if level > 0 {
                if entries.len() % current_cols != 0 {
                    return Err(Error::EncodingError);
                }
                current_rows = entries.len() / current_cols;
            }
            current_point = round.folded_point.clone();
            round.sampled_rows.clear();
            round.sampled_values.clear();
            rounds.push(round);
        }

        if entries.len() != pp.base_vector_len
            || entries.is_empty()
            || !entries.len().is_power_of_two()
            || current_point.len() != entries.len().ilog2() as usize
        {
            return Err(Error::InvalidNumberOfVariables);
        }
        let base_value =
            mle_eval_from_point(&entries, &current_point).ok_or(Error::InvalidNumberOfVariables)?;
        for value in &entries {
            transcript.push_response(*value);
        }
        Ok(QaFoldOpeningProof {
            reduction: RecursiveReduction {
                initial_value,
                initial_point: point.to_vec(),
                rounds,
                base_vector: entries,
                base_value,
                base_point: current_point,
            },
            transcript,
        })
    }

    /// Replays a QAFold opening and returns setup-committed `H_j` claims.
    pub fn verify(
        &self,
        pp: &QaFoldParameters<F>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        claimed_value: F,
        proof: &QaFoldOpeningProof<F, C>,
    ) -> Result<QaFoldVerificationReduction<F>, Error> {
        #[cfg(feature = "std")]
        let timings_enabled = std::env::var_os("QAFOLD_VERIFY_TIMINGS").is_some();
        #[cfg(feature = "std")]
        let verifier_total_start = std::time::Instant::now();
        macro_rules! reject {
            ($reason:expr) => {{
                #[cfg(feature = "std")]
                if std::env::var_os("QAFOLD_VERIFY_DEBUG").is_some() {
                    eprintln!("QAFold verifier rejected proof: {}", $reason);
                }
                return Ok(QaFoldVerificationReduction {
                    ok: false,
                    pending_h_claims: Vec::new(),
                });
            }};
        }
        let n_rows = self.n_witness / self.n_cols;
        let expected_point_len = n_rows.ilog2() as usize + self.n_cols.ilog2() as usize;
        if point.len() != expected_point_len
            || proof.reduction.initial_point != point
            || proof.reduction.initial_value != claimed_value
            || proof.reduction.rounds.len() != pp.sequence.levels()
        {
            reject!("top-level shape or proof metadata mismatch");
        }

        let mut transcript = proof.transcript.clone();
        transcript.reset_pointer();
        if read_response(&mut transcript)? != claimed_value {
            reject!("initial claimed value mismatch");
        }
        for coordinate in point {
            if read_response(&mut transcript)? != *coordinate {
                reject!("initial point mismatch");
            }
        }

        let mut current_rows = n_rows;
        let current_cols = self.n_cols;
        let mut current_point = point.to_vec();
        let mut expected_value = claimed_value;
        let mut pending_h_claims = Vec::with_capacity(pp.sequence.levels().saturating_sub(1));
        for (round_index, level) in (0..pp.sequence.levels()).rev().enumerate() {
            #[cfg(feature = "std")]
            let level_start = std::time::Instant::now();
            let code = pp.sequence.code(level)?;
            let proof_round = &proof.reduction.rounds[round_index];
            let expected_root = if round_index == 0 {
                &commitment.root
            } else {
                &proof_round.root
            };
            if code.message_len() != current_rows
                || proof_round.level != level
                || proof_round.n_rows != current_rows
                || proof_round.n_cols != current_cols
                || proof_round.root != *expected_root
            {
                reject!("round metadata mismatch");
            }
            if read_response(&mut transcript)? != expected_value {
                reject!("round input value mismatch");
            }
            absorb_serialized(&mut transcript, &proof_round.root)?;
            let col_log = current_cols.ilog2() as usize;
            let opening_vector = (0..current_cols)
                .map(|_| read_response(&mut transcript))
                .collect::<Result<Vec<_>, _>>()?;
            if mle_eval_from_point(&opening_vector, &current_point[..col_log])
                != Some(expected_value)
            {
                reject!("round opening vector does not match the incoming MLE claim");
            }
            let freivalds_vector = (0..current_cols)
                .map(|_| read_challenge(&mut transcript))
                .collect::<Result<Vec<_>, _>>()?;
            let freivalds_value = linear::inner_product_slice(&opening_vector, &freivalds_vector);
            // Bind the next-layer commitment (or terminal base vector) before sampling rows.
            if level > 0 {
                let next_round = proof
                    .reduction
                    .rounds
                    .get(round_index + 1)
                    .ok_or(Error::InvalidCommitment)?;
                absorb_serialized(&mut transcript, &next_round.root)?;
            } else {
                if proof.reduction.base_vector.len() != pp.base_vector_len {
                    reject!("terminal base vector length mismatch");
                }
                absorb_serialized(&mut transcript, &proof.reduction.base_vector)?;
            }
            let selection_seed = read_challenge(&mut transcript)?;
            let n_ext_rows = code.codeword_len()?;
            let query_count =
                code.num_queries(pp.security_bits, pp.sequence.rf_layers(), n_ext_rows)?;
            let selection = SelectMat::sample(query_count, n_ext_rows, selection_seed);
            if proof_round.n_ext_rows != n_ext_rows
                || proof_round.queried_rows.len() != selection.n_rows
            {
                reject!("round query shape mismatch");
            }
            #[cfg(feature = "std")]
            let row_verify_start = std::time::Instant::now();
            verify_queried_rows::<F, C, H>(
                &proof_round.queried_rows,
                &selection.selected_indices,
                current_cols,
                &proof_round.root,
            )?;
            #[cfg(feature = "std")]
            if timings_enabled {
                println!(
                    "QAFold opening verifier level {level}: rows={}, queries={}, Merkle rows={:.6} s",
                    current_rows,
                    selection.n_rows,
                    row_verify_start.elapsed().as_secs_f64()
                );
            }

            let sampled_values = proof_round
                .queried_rows
                .iter()
                .map(|query| linear::inner_product_slice(&query.row, &freivalds_vector))
                .collect::<Vec<_>>();
            for value in &sampled_values {
                transcript.fs.push(*value);
            }
            let selection_log = selection.n_rows.next_power_of_two().ilog2() as usize;
            let selection_left_point = (0..selection_log)
                .map(|_| read_challenge(&mut transcript))
                .collect::<Result<Vec<_>, _>>()?;
            let selected_value = xi_prefix_inner_product(&sampled_values, &selection_left_point)
                .ok_or(Error::InvalidNumberOfVariables)?;

            let rho = read_challenge(&mut transcript)?;
            let combined_value = selected_value + rho * freivalds_value;
            let m_reduction = LiteBullet::new(combined_value, current_rows)
                .verify_as_subprotocol(&mut transcript);
            if !m_reduction.ok {
                reject!("message LiteBullet reduction failed");
            }
            let opening_left_eval =
                xi::xi_ip_from_challenges(&current_point[col_log..], &m_reduction.a.point);
            let selection_left_eval = m_reduction.a.value - rho * opening_left_eval;
            let g_reduction = LiteBullet::new(selection_left_eval, n_ext_rows)
                .verify_as_subprotocol(&mut transcript);
            if !g_reduction.ok
                || g_reduction.a.value
                    != selection.mle_eval(&selection_left_point, &g_reduction.a.point)
            {
                reject!("generator LiteBullet reduction failed");
            }
            let generator_claim = GeneratorMatrixClaim {
                level,
                value: g_reduction.b.value,
                point: (g_reduction.b.point, m_reduction.a.point),
            };
            if proof_round.value != expected_value
                || proof_round.folded_value != m_reduction.b.value
                || proof_round.folded_point != m_reduction.b.point
                || proof_round.selection_left_point != selection_left_point
                || proof_round.generator_claim != generator_claim
            {
                reject!("round reduction metadata does not match the transcript");
            }
            let matrix_claim = EvalWithPointMat {
                value: generator_claim.value,
                point: generator_claim.point.clone(),
            };
            let h_reduction = QaCode::<F>::verify_as_subprotocol(
                code.message_len(),
                code.index(),
                &matrix_claim,
            )?;
            if level == 0 {
                if code
                    .evaluate_generator_mle(&generator_claim.point.0, &generator_claim.point.1)?
                    != generator_claim.value
                {
                    reject!("base generator claim mismatch");
                }
            } else {
                pending_h_claims.push(QaPendingHClaim {
                    level,
                    claim: h_reduction.alpha_claim,
                });
            }
            #[cfg(feature = "std")]
            if timings_enabled {
                println!(
                    "QAFold opening verifier level {level}: total={:.6} s",
                    level_start.elapsed().as_secs_f64()
                );
            }

            let folded_point = m_reduction.b.point;
            expected_value = m_reduction.b.value;
            if level > 0 {
                if current_rows % current_cols != 0 {
                    reject!("recursive shape is not divisible by the switch ratio");
                }
                current_rows /= current_cols;
            }
            current_point = folded_point;
        }

        if proof.reduction.base_vector.len() != pp.base_vector_len
            || proof.reduction.base_point != current_point
        {
            reject!("base vector shape mismatch");
        }
        for expected in &proof.reduction.base_vector {
            if read_response(&mut transcript)? != *expected {
                reject!("base vector transcript mismatch");
            }
        }
        let base_value = mle_eval_from_point(&proof.reduction.base_vector, &current_point)
            .ok_or(Error::InvalidNumberOfVariables)?;
        let ok = base_value == expected_value
            && base_value == proof.reduction.base_value
            && transcript.pointer == transcript.trans_seq.len();
        #[cfg(feature = "std")]
        if timings_enabled {
            println!(
                "QAFold opening verifier total: {:.6} s",
                verifier_total_start.elapsed().as_secs_f64()
            );
        }
        #[cfg(feature = "std")]
        if !ok && std::env::var_os("QAFOLD_VERIFY_DEBUG").is_some() {
            eprintln!(
                "QAFold verifier rejected proof at base check: value_match={}, proof_match={}, transcript_exhausted={}",
                base_value == expected_value,
                base_value == proof.reduction.base_value,
                transcript.pointer == transcript.trans_seq.len()
            );
        }
        Ok(QaFoldVerificationReduction {
            ok,
            pending_h_claims,
        })
    }

    /// Produces the recursive Decide proof for an accepted opening reduction.
    pub fn prove_decide(
        &self,
        pp: &QaFoldParameters<F>,
        setup: &QaFoldSetupCommitments<F, C>,
        opening: &QaFoldOpeningProof<F, C>,
    ) -> Result<QaFoldDecideProof<F, C>, Error> {
        prove_qafold_decide::<F, C, H>(self, pp, setup, opening)
    }

    /// Verifies all setup, carry, RF-diagonal, and terminal generator claims.
    pub fn verify_decide(
        &self,
        pp: &QaFoldParameters<F>,
        setup: &QaFoldSetupCommitments<F, C>,
        opening_reduction: &QaFoldVerificationReduction<F>,
        proof: &QaFoldDecideProof<F, C>,
    ) -> Result<bool, Error> {
        verify_qafold_decide::<F, C, H>(self, pp, setup, opening_reduction, proof)
    }
}

fn opening_pending_h_claims_prover<F, C>(
    pp: &QaFoldParameters<F>,
    opening: &QaFoldOpeningProof<F, C>,
) -> Result<Vec<QaPendingHClaim<F>>, Error>
where
    F: PrimeField + Send + Sync,
    C: Config,
{
    if opening.reduction.rounds.len() != pp.sequence.levels() {
        return Err(Error::InvalidCommitment);
    }
    let mut pending = Vec::with_capacity(pp.sequence.levels().saturating_sub(1));
    for round in &opening.reduction.rounds {
        let code = pp.sequence.code(round.level)?;
        let claim = EvalWithPointMat {
            value: round.generator_claim.value,
            point: round.generator_claim.point.clone(),
        };
        let reduction = code.reduce_prover(&claim)?;
        if !reduction.ok {
            return Err(Error::InvalidCommitment);
        }
        if round.level == 0 {
            if code.evaluate_generator_mle(&claim.point.0, &claim.point.1)? != claim.value {
                return Err(Error::InvalidCommitment);
            }
        } else {
            pending.push(QaPendingHClaim {
                level: round.level,
                claim: reduction.alpha_claim,
            });
        }
    }
    Ok(pending)
}

fn split_pending_h_claims<F: PrimeField>(
    levels: usize,
    pending: &[QaPendingHClaim<F>],
) -> Result<Vec<Vec<EvalWithPointMat<F>>>, Error> {
    let mut by_level = (0..levels).map(|_| Vec::new()).collect::<Vec<_>>();
    for pending_claim in pending {
        if pending_claim.level == 0 || pending_claim.level >= levels {
            return Err(Error::InvalidCommitment);
        }
        by_level[pending_claim.level].push(pending_claim.claim.clone());
    }
    Ok(by_level)
}

fn packed_t_eval_claims<F: PrimeField + Send + Sync>(
    pp: &QaFoldParameters<F>,
    level: usize,
    t_claims: &[QaRfcTClaim<F>],
) -> Result<(Vec<EvalClaim<F>>, usize), Error> {
    if level == 0 || level + 1 >= pp.sequence.levels() {
        if t_claims.is_empty() {
            return Ok((Vec::new(), 0));
        }
        return Err(Error::InvalidNumberOfVariables);
    }
    let rows = pp.sequence.code(level)?.message_len();
    let log_rows = rows.ilog2() as usize;
    let incoming = pp
        .derived_codes
        .get(level + 1)
        .and_then(Option::as_ref)
        .ok_or(Error::EncodingError)?;
    let mut claims = Vec::with_capacity(t_claims.len());
    let mut offset = 0usize;
    let mut matched = 0usize;
    for layer in (1..=incoming.layers()).rev() {
        let diagonal_len = incoming.diagonal(layer)?.len();
        let width = diagonal_len.div_ceil(rows);
        for t_claim in t_claims.iter().filter(|claim| claim.layer == layer) {
            if t_claim.claim.point.len() != diagonal_len.ilog2() as usize {
                return Err(Error::InvalidNumberOfVariables);
            }
            let split = t_claim.claim.point.len().saturating_sub(log_rows);
            let mut row_point = vec![F::zero(); log_rows.saturating_sub(t_claim.claim.point.len())];
            row_point.extend_from_slice(&t_claim.claim.point[split..]);
            let local_col = xi::xi_prefix_from_challenges(&t_claim.claim.point[..split], width);
            let mut col_weight = vec![F::zero(); offset + width];
            col_weight[offset..offset + width].copy_from_slice(&local_col);
            claims.push(EvalClaim {
                value: t_claim.claim.value,
                row_point,
                col_weight,
            });
            matched += 1;
        }
        offset = offset.checked_add(width).ok_or(Error::EncodingError)?;
    }
    if matched != t_claims.len() {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok((claims, offset))
}

fn decide_eval_claims<F: PrimeField + Send + Sync>(
    pp: &QaFoldParameters<F>,
    setup_level: &QaFoldSetupLevel<F, impl Config>,
    level: usize,
    h_claims: &[EvalWithPointMat<F>],
    t_claims: &[QaRfcTClaim<F>],
    w_claim: Option<&EvalWithPointVec<F>>,
) -> Result<(Vec<EvalClaim<F>>, usize, usize, usize, usize), Error> {
    let code = pp.sequence.code(level)?;
    let rows = code.message_len();
    let log_rows = rows.ilog2() as usize;
    let (mut claims, packed_t_cols) = packed_t_eval_claims(pp, level, t_claims)?;
    let setup_cols = setup_level.cache.n_cols;
    if packed_t_cols != setup_level.t_columns.len()
        || setup_cols != packed_t_cols + code.fixed_h().shape.1
    {
        return Err(Error::EncodingError);
    }
    for h_claim in h_claims {
        if h_claim.point.0.len() != log_rows
            || h_claim.point.1.len() != code.fixed_h().shape.1.ilog2() as usize
        {
            return Err(Error::InvalidNumberOfVariables);
        }
        let mut col_weight = vec![F::zero(); packed_t_cols];
        col_weight.extend(xi::xi_from_challenges(&h_claim.point.1));
        claims.push(EvalClaim {
            value: h_claim.value,
            row_point: h_claim.point.0.clone(),
            col_weight,
        });
    }

    let carry_cols = if let Some(w_claim) = w_claim {
        let carry_cols = pp.switch_ratio;
        let log_carry_cols = carry_cols.ilog2() as usize;
        if w_claim.point.len() != log_rows + log_carry_cols {
            return Err(Error::InvalidNumberOfVariables);
        }
        let mut col_weight = vec![F::zero(); setup_cols];
        col_weight.extend(xi::xi_from_challenges(&w_claim.point[..log_carry_cols]));
        claims.push(EvalClaim {
            value: w_claim.value,
            row_point: w_claim.point[log_carry_cols..].to_vec(),
            col_weight,
        });
        carry_cols
    } else {
        0
    };
    if claims.is_empty() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let real_cols = setup_cols
        .checked_add(carry_cols)
        .ok_or(Error::EncodingError)?;
    let padded_cols = real_cols.next_power_of_two();
    Ok((
        claims,
        log_rows,
        padded_cols.ilog2() as usize,
        setup_cols,
        carry_cols,
    ))
}

fn setup_message_columns<'a, F: PrimeField, C: Config>(
    pp: &'a QaFoldParameters<F>,
    setup_level: &'a QaFoldSetupLevel<F, C>,
    level: usize,
) -> Result<Vec<&'a [F]>, Error> {
    let code = pp.sequence.code(level)?;
    let columns = setup_level
        .t_columns
        .iter()
        .chain(code.fixed_h().data.iter())
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    if columns.len() != setup_level.cache.n_cols
        || columns
            .iter()
            .any(|column| column.len() != code.message_len())
    {
        return Err(Error::EncodingError);
    }
    Ok(columns)
}

fn fold_borrowed_columns<F: PrimeField + Send + Sync>(
    columns: &[&[F]],
    rows: usize,
    col_weights: &[F],
) -> Result<Vec<F>, Error> {
    if columns.is_empty()
        || columns.len() > col_weights.len()
        || columns.iter().any(|column| column.len() != rows)
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    #[cfg(feature = "parallel")]
    {
        return Ok((0..rows)
            .into_par_iter()
            .map(|row| {
                columns
                    .iter()
                    .zip(col_weights)
                    .map(|(column, weight)| column[row] * *weight)
                    .sum()
            })
            .collect());
    }
    #[cfg(not(feature = "parallel"))]
    {
        Ok((0..rows)
            .map(|row| {
                columns
                    .iter()
                    .zip(col_weights)
                    .map(|(column, weight)| column[row] * *weight)
                    .sum()
            })
            .collect())
    }
}

fn commit_derived_carry<F, C, H>(
    source: &QaRandomFoldableCode<F>,
    target: &QaCode<F>,
    message_entries: &[F],
    rows: usize,
    cols: usize,
) -> Result<(BrakefoldCommitment<C>, QaFoldCommitmentCache<F, C>), Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    if source.message_len(target)? != rows
        || message_entries.len() != rows.checked_mul(cols).ok_or(Error::EncodingError)?
    {
        return Err(Error::EncodingError);
    }
    let n_ext_rows = source.codeword_len(target)?;
    let mut encoded_entries =
        vec![F::zero(); n_ext_rows.checked_mul(cols).ok_or(Error::EncodingError)?];
    #[cfg(feature = "parallel")]
    encoded_entries
        .par_chunks_mut(n_ext_rows)
        .zip(message_entries.par_chunks(rows))
        .try_for_each(|(output, message)| source.encode_into(target, message, output))?;
    #[cfg(not(feature = "parallel"))]
    encoded_entries
        .chunks_mut(n_ext_rows)
        .zip(message_entries.chunks(rows))
        .try_for_each(|(output, message)| source.encode_into(target, message, output))?;
    let (commitment, cache) =
        commitment_from_encoded::<F, C, H>(encoded_entries, n_ext_rows, cols)?;
    Ok((commitment, cache))
}

fn decide_row_queries<F, C>(
    setup_cache: &QaFoldCommitmentCache<F, C>,
    carry_cache: Option<&QaFoldCommitmentCache<F, C>>,
    selected_rows: &[usize],
) -> Result<Vec<QaFoldDecideRowQuery<F, C>>, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    C::LeafDigest: Clone + Send + Sync,
{
    let build = |row: &usize| {
        let setup_row = encoded_row(
            &setup_cache.encoded_entries,
            setup_cache.n_ext_rows,
            setup_cache.n_cols,
            *row,
        );
        let setup_path = setup_cache
            .tree
            .generate_proof(*row)
            .map_err(|_| Error::TranscriptError)?;
        let (carry_row, carry_path) = if let Some(carry) = carry_cache {
            (
                encoded_row(&carry.encoded_entries, carry.n_ext_rows, carry.n_cols, *row),
                Some(
                    carry
                        .tree
                        .generate_proof(*row)
                        .map_err(|_| Error::TranscriptError)?,
                ),
            )
        } else {
            (Vec::new(), None)
        };
        Ok(QaFoldDecideRowQuery {
            setup_row,
            carry_row,
            setup_path,
            carry_path,
        })
    };
    #[cfg(feature = "parallel")]
    {
        selected_rows.par_iter().map(build).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        selected_rows.iter().map(build).collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_decide_rows<F, C, H>(
    queries: &[QaFoldDecideRowQuery<F, C>],
    expected_rows: &[usize],
    setup_cols: usize,
    carry_cols: usize,
    setup_root: &C::InnerDigest,
    carry_root: Option<&C::InnerDigest>,
) -> Result<(), Error>
where
    F: PrimeField + CanonicalSerialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    if queries.len() != expected_rows.len() || carry_root.is_some() != (carry_cols > 0) {
        return Err(Error::InvalidCommitment);
    }
    let col_hash_params = H::Parameters::default();
    let leaf_hash_param = LeafParam::<C>::default();
    let two_to_one_hash_param = TwoToOneParam::<C>::default();
    let verify = |(query, row): (&QaFoldDecideRowQuery<F, C>, &usize)| {
        if query.setup_row.len() != setup_cols || query.setup_path.leaf_index != *row {
            return Err(Error::InvalidCommitment);
        }
        let setup_leaf = H::evaluate(&col_hash_params, query.setup_row.clone())
            .map_err(|_| Error::HashingError)?
            .into();
        if !query
            .setup_path
            .verify(
                &leaf_hash_param,
                &two_to_one_hash_param,
                setup_root,
                setup_leaf,
            )
            .map_err(|_| Error::InvalidCommitment)?
        {
            return Err(Error::InvalidCommitment);
        }
        match (carry_root, &query.carry_path) {
            (Some(root), Some(path)) => {
                if query.carry_row.len() != carry_cols || path.leaf_index != *row {
                    return Err(Error::InvalidCommitment);
                }
                let carry_leaf = H::evaluate(&col_hash_params, query.carry_row.clone())
                    .map_err(|_| Error::HashingError)?
                    .into();
                if !path
                    .verify(&leaf_hash_param, &two_to_one_hash_param, root, carry_leaf)
                    .map_err(|_| Error::InvalidCommitment)?
                {
                    return Err(Error::InvalidCommitment);
                }
            }
            (None, None) if query.carry_row.is_empty() => {}
            _ => return Err(Error::InvalidCommitment),
        }
        Ok(())
    };
    #[cfg(feature = "parallel")]
    {
        return queries
            .par_iter()
            .zip(expected_rows.par_iter())
            .try_for_each(verify);
    }
    #[cfg(not(feature = "parallel"))]
    {
        queries.iter().zip(expected_rows).try_for_each(verify)
    }
}

#[allow(clippy::too_many_arguments)]
fn prove_qa_code_switch_carry<F>(
    source: &QaRandomFoldableCode<F>,
    target: &QaCode<F>,
    target_level: usize,
    selection: &SelectMat<F>,
    iota: &[F],
    folded_vector: &[F],
    merged_value: F,
    merged_left_point: &[F],
    transcript: &mut Transcript<F>,
) -> Result<QaCodeSwitchCarry<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    let message_len = source.message_len(target)?;
    let n_ext_rows = source.codeword_len(target)?;
    if source.target_level() != target_level
        || folded_vector.len() != message_len
        || selection.n_cols != n_ext_rows
        || iota.len() != selection.n_rows
        || merged_left_point.len() != message_len.ilog2() as usize
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let selection_log = selection.n_rows.next_power_of_two().ilog2() as usize;
    let selection_left_point = (0..selection_log)
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let selection_left = xi::xi_prefix_from_challenges(&selection_left_point, selection.n_rows);
    let pi_left = selection.proj_left_vec(&selection_left);
    let selected_value = linear::inner_product_slice(&selection_left, iota);

    let gen_left = source.left_projection(target, &pi_left)?;
    if gen_left.len() != folded_vector.len() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let rho = transcript.gen_challenge();
    let merged_left = xi::xi_from_challenges(merged_left_point);
    let combined_value = selected_value + rho * merged_value;
    let combined_left = gen_left
        .into_iter()
        .zip(merged_left)
        .map(|(selection_value, opening_value)| selection_value + rho * opening_value)
        .collect::<Vec<_>>();
    let mut message_reduction = LiteBullet::new(combined_value, message_len);
    message_reduction.set_input(combined_left, folded_vector.to_vec());
    let message_reduction = message_reduction.reduce_prover(transcript);
    if !message_reduction.ok {
        return Err(Error::InvalidCommitment);
    }
    let opening_left_eval =
        xi::xi_ip_from_challenges(merged_left_point, &message_reduction.a.point);
    let selection_left_eval = message_reduction.a.value - rho * opening_left_eval;

    let generator_right_input = xi::xi_from_challenges(&message_reduction.a.point);
    let generator_right =
        source.right_projection_with_layers(target, &generator_right_input, source.layers())?;
    let generator_reduction = reduce_selection_left_litebullet_prover(
        selection_left_eval,
        n_ext_rows,
        &selection.selected_indices,
        &selection_left,
        generator_right,
        transcript,
    )?;
    if !generator_reduction.ok {
        return Err(Error::InvalidCommitment);
    }
    let (generator_claim, t_claims) = reduce_qa_rfc_generator_claim_prover(
        source,
        target,
        target_level,
        generator_reduction.b.value,
        &generator_reduction.b.point,
        &message_reduction.a.point,
        transcript,
    )?;
    Ok(QaCodeSwitchCarry {
        generator_claim,
        folded_claim: message_reduction.b,
        t_claims,
    })
}

#[allow(clippy::too_many_arguments)]
fn verify_qa_code_switch_carry<F>(
    source: &QaRandomFoldableCode<F>,
    target: &QaCode<F>,
    target_level: usize,
    selection: &SelectMat<F>,
    iota: &[F],
    merged_value: F,
    merged_left_point: &[F],
    transcript: &mut Transcript<F>,
) -> Result<QaCodeSwitchCarry<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    let message_len = source.message_len(target)?;
    let n_ext_rows = source.codeword_len(target)?;
    if source.target_level() != target_level
        || selection.n_cols != n_ext_rows
        || iota.len() != selection.n_rows
        || merged_left_point.len() != message_len.ilog2() as usize
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let selection_log = selection.n_rows.next_power_of_two().ilog2() as usize;
    let selection_left_point = (0..selection_log)
        .map(|_| read_challenge(transcript))
        .collect::<Result<Vec<_>, _>>()?;
    let selected_value = xi_prefix_inner_product(iota, &selection_left_point)
        .ok_or(Error::InvalidNumberOfVariables)?;
    let rho = read_challenge(transcript)?;
    let combined_value = selected_value + rho * merged_value;
    let message_reduction =
        LiteBullet::new(combined_value, message_len).verify_as_subprotocol(transcript);
    if !message_reduction.ok {
        return Err(Error::InvalidCommitment);
    }
    let opening_left_eval =
        xi::xi_ip_from_challenges(merged_left_point, &message_reduction.a.point);
    let selection_left_eval = message_reduction.a.value - rho * opening_left_eval;
    let generator_reduction =
        LiteBullet::new(selection_left_eval, n_ext_rows).verify_as_subprotocol(transcript);
    if !generator_reduction.ok
        || generator_reduction.a.value
            != selection.mle_eval(&selection_left_point, &generator_reduction.a.point)
    {
        return Err(Error::InvalidCommitment);
    }
    let (generator_claim, t_claims) = reduce_qa_rfc_generator_claim_verifier(
        source,
        target,
        target_level,
        generator_reduction.b.value,
        &generator_reduction.b.point,
        &message_reduction.a.point,
        transcript,
    )?;
    Ok(QaCodeSwitchCarry {
        generator_claim,
        folded_claim: message_reduction.b,
        t_claims,
    })
}

fn reduce_qa_rfc_generator_claim_prover<F>(
    source: &QaRandomFoldableCode<F>,
    target: &QaCode<F>,
    target_level: usize,
    value: F,
    left_point: &[F],
    right_point: &[F],
    transcript: &mut Transcript<F>,
) -> Result<(GeneratorMatrixClaim<F>, Vec<QaRfcTClaim<F>>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    let layers = source.layers();
    if source.target_level() != target_level
        || layers == 0
        || left_point.len() < layers
        || right_point.len() < layers
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut current_value = value;
    let mut current_left = left_point.to_vec();
    let mut current_right = right_point.to_vec();
    let mut t_claims = Vec::with_capacity(layers);
    for remaining_layers in (1..=layers).rev() {
        if current_left.is_empty() || current_right.is_empty() {
            return Err(Error::InvalidNumberOfVariables);
        }
        let row_fold = current_left[0];
        let col_fold = current_right[0];
        let child_left_point = current_left[1..].to_vec();
        let child_right_point = current_right[1..].to_vec();
        let child_left = xi::xi_from_challenges(&child_left_point);
        let child_right = xi::xi_from_challenges(&child_right_point);
        let generator_right =
            source.right_projection_with_layers(target, &child_right, remaining_layers - 1)?;
        let diagonal = source.diagonal(remaining_layers)?;
        if child_left.len() != generator_right.len() || diagonal.len() != child_left.len() {
            return Err(Error::InvalidNumberOfVariables);
        }
        let direct_value = linear::inner_product_slice(&child_left, &generator_right);
        let weighted_t_left = child_left
            .iter()
            .zip(diagonal)
            .map(|(left, diagonal)| *left * *diagonal)
            .collect::<Vec<_>>();
        let twisted_value = linear::inner_product_slice(&weighted_t_left, &generator_right);
        transcript.push_response(direct_value);
        transcript.push_response(twisted_value);
        if current_value
            != (F::one() + row_fold) * direct_value
                + col_fold * (F::one() - row_fold) * twisted_value
        {
            return Err(Error::InvalidCommitment);
        }

        let mut twisted_reduction = LiteBullet::new(twisted_value, child_left.len());
        twisted_reduction.set_input(weighted_t_left, generator_right.clone());
        let twisted_reduction = twisted_reduction.reduce_prover(transcript);
        if !twisted_reduction.ok {
            return Err(Error::InvalidCommitment);
        }
        let t_point = child_left_point
            .iter()
            .zip(&twisted_reduction.a.point)
            .map(|(left, reduction)| *left * *reduction)
            .collect::<Vec<_>>();
        t_claims.push(QaRfcTClaim {
            layer: remaining_layers,
            claim: EvalWithPointVec {
                value: twisted_reduction.a.value,
                point: t_point,
            },
        });

        let rho = transcript.gen_challenge();
        let combined_value = direct_value + rho * twisted_reduction.b.value;
        let combined_left = child_left
            .iter()
            .zip(xi::xi_from_challenges(&twisted_reduction.b.point))
            .map(|(direct, twisted)| *direct + rho * twisted)
            .collect::<Vec<_>>();
        let mut batch = LiteBullet::new(combined_value, combined_left.len());
        batch.set_input(combined_left, generator_right);
        let batch = batch.reduce_prover(transcript);
        if !batch.ok {
            return Err(Error::InvalidCommitment);
        }
        current_value = batch.b.value;
        current_left = batch.b.point;
        current_right = child_right_point;
    }
    if current_left.len() != target.codeword_len()?.ilog2() as usize
        || current_right.len() != target.message_len().ilog2() as usize
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok((
        GeneratorMatrixClaim {
            level: target_level,
            value: current_value,
            point: (current_left, current_right),
        },
        t_claims,
    ))
}

fn reduce_qa_rfc_generator_claim_verifier<F>(
    source: &QaRandomFoldableCode<F>,
    target: &QaCode<F>,
    target_level: usize,
    value: F,
    left_point: &[F],
    right_point: &[F],
    transcript: &mut Transcript<F>,
) -> Result<(GeneratorMatrixClaim<F>, Vec<QaRfcTClaim<F>>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    let layers = source.layers();
    if source.target_level() != target_level
        || layers == 0
        || left_point.len() < layers
        || right_point.len() < layers
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut current_value = value;
    let mut current_left = left_point.to_vec();
    let mut current_right = right_point.to_vec();
    let mut t_claims = Vec::with_capacity(layers);
    for remaining_layers in (1..=layers).rev() {
        if current_left.is_empty() || current_right.is_empty() {
            return Err(Error::InvalidNumberOfVariables);
        }
        let row_fold = current_left[0];
        let col_fold = current_right[0];
        let child_left_point = current_left[1..].to_vec();
        let child_right_point = current_right[1..].to_vec();
        let child_len = source.diagonal(remaining_layers)?.len();
        if child_len == 0 || !child_len.is_power_of_two() {
            return Err(Error::InvalidNumberOfVariables);
        }
        let direct_value = read_response(transcript)?;
        let twisted_value = read_response(transcript)?;
        if current_value
            != (F::one() + row_fold) * direct_value
                + col_fold * (F::one() - row_fold) * twisted_value
        {
            return Err(Error::InvalidCommitment);
        }
        let twisted_reduction =
            LiteBullet::new(twisted_value, child_len).verify_as_subprotocol(transcript);
        if !twisted_reduction.ok {
            return Err(Error::InvalidCommitment);
        }
        let t_point = child_left_point
            .iter()
            .zip(&twisted_reduction.a.point)
            .map(|(left, reduction)| *left * *reduction)
            .collect::<Vec<_>>();
        if t_point.len() != child_left_point.len() {
            return Err(Error::InvalidNumberOfVariables);
        }
        t_claims.push(QaRfcTClaim {
            layer: remaining_layers,
            claim: EvalWithPointVec {
                value: twisted_reduction.a.value,
                point: t_point,
            },
        });
        let rho = read_challenge(transcript)?;
        let combined_value = direct_value + rho * twisted_reduction.b.value;
        let batch = LiteBullet::new(combined_value, child_len).verify_as_subprotocol(transcript);
        let expected_left = xi::xi_ip_from_challenges(&child_left_point, &batch.a.point)
            + rho * xi::xi_ip_from_challenges(&twisted_reduction.b.point, &batch.a.point);
        if !batch.ok || batch.a.value != expected_left {
            return Err(Error::InvalidCommitment);
        }
        current_value = batch.b.value;
        current_left = batch.b.point;
        current_right = child_right_point;
    }
    if current_left.len() != target.codeword_len()?.ilog2() as usize
        || current_right.len() != target.message_len().ilog2() as usize
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok((
        GeneratorMatrixClaim {
            level: target_level,
            value: current_value,
            point: (current_left, current_right),
        },
        t_claims,
    ))
}

fn verify_base_t_claims<F: PrimeField + Send + Sync>(
    source: &QaRandomFoldableCode<F>,
    t_claims: &[QaRfcTClaim<F>],
) -> Result<bool, Error> {
    if t_claims.len() != source.layers() {
        return Ok(false);
    }
    for t_claim in t_claims {
        let diagonal = source.diagonal(t_claim.layer)?;
        let value = mle_eval_from_point(diagonal, &t_claim.claim.point)
            .ok_or(Error::InvalidNumberOfVariables)?;
        if value != t_claim.claim.value {
            return Ok(false);
        }
    }
    Ok(true)
}

fn prove_qafold_decide<F, C, H>(
    _pc: &QaFoldPC<F, C, H>,
    pp: &QaFoldParameters<F>,
    setup: &QaFoldSetupCommitments<F, C>,
    opening: &QaFoldOpeningProof<F, C>,
) -> Result<QaFoldDecideProof<F, C>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    let levels = pp.sequence.levels();
    let pending = opening_pending_h_claims_prover(pp, opening)?;
    let mut h_claims = split_pending_h_claims(levels, &pending)?;
    let mut transcript = Transcript::new(F::zero());
    if levels <= 1 {
        if !pending.is_empty() {
            return Err(Error::InvalidCommitment);
        }
        return Ok(QaFoldDecideProof {
            rounds: Vec::new(),
            base_vector: Vec::new(),
            transcript,
        });
    }

    let mut current_t_claims = Vec::new();
    let mut current_w_claim: Option<EvalWithPointVec<F>> = None;
    let mut current_carry: Option<QaFoldCarryCache<F, C>> = None;
    let mut current_carry_root: Option<C::InnerDigest> = None;
    let mut rounds = Vec::with_capacity(levels - 1);
    let mut base_vector = Vec::new();

    for level in (1..levels).rev() {
        let setup_level = setup.level(level)?;
        let level_h_claims = core::mem::take(&mut h_claims[level]);
        let (claims, log_rows, log_cols, setup_cols, carry_cols) = decide_eval_claims(
            pp,
            setup_level,
            level,
            &level_h_claims,
            &current_t_claims,
            current_w_claim.as_ref(),
        )?;
        if (carry_cols > 0) != current_carry.is_some()
            || current_carry_root.is_some() != current_carry.is_some()
        {
            return Err(Error::InvalidCommitment);
        }
        absorb_serialized(&mut transcript, &setup_level.commitment.root)?;
        if let Some(root) = &current_carry_root {
            absorb_serialized(&mut transcript, root)?;
        }

        let mut columns = setup_message_columns(pp, setup_level, level)?;
        if let Some(carry) = &current_carry {
            let rows = 1usize << log_rows;
            if carry.message_entries.len() != rows * carry_cols
                || carry.cache.n_cols != carry_cols
                || carry.cache.n_ext_rows != setup_level.cache.n_ext_rows
            {
                return Err(Error::EncodingError);
            }
            columns.extend(carry.message_entries.chunks(rows));
        }
        if columns.len() != setup_cols + carry_cols {
            return Err(Error::EncodingError);
        }
        let multi_eval = MultiEval::new(claims, log_rows, log_cols)
            .reduce_prover_with_borrowed_columns(&columns, &mut transcript);
        if !multi_eval.ok || multi_eval.reduced.point.len() != log_rows + log_cols {
            return Err(Error::InvalidCommitment);
        }
        let (col_point, merged_left_point) = multi_eval.reduced.point.split_at(log_cols);
        let col_weights = xi::xi_from_challenges(col_point);
        let rows = 1usize << log_rows;
        let folded_vector = fold_borrowed_columns(&columns, rows, &col_weights)?;
        if mle_eval_from_point(&folded_vector, merged_left_point) != Some(multi_eval.reduced.value)
        {
            return Err(Error::InvalidCommitment);
        }
        drop(columns);

        let source = pp
            .derived_codes
            .get(level)
            .and_then(Option::as_ref)
            .ok_or(Error::EncodingError)?;
        let target = pp.sequence.code(level - 1)?;
        let n_ext_rows = source.codeword_len(target)?;
        if setup_level.cache.n_ext_rows != n_ext_rows {
            return Err(Error::EncodingError);
        }
        // Commit and bind the next-level carry (or terminal base vector) before sampling rows.
        let (next_carry_root, next_carry) = if level > 1 {
            let next_source = pp
                .derived_codes
                .get(level - 1)
                .and_then(Option::as_ref)
                .ok_or(Error::EncodingError)?;
            let next_target = pp.sequence.code(level - 2)?;
            let next_rows = pp.sequence.code(level - 1)?.message_len();
            if folded_vector.len() != next_rows * pp.switch_ratio {
                return Err(Error::EncodingError);
            }
            let (commitment, cache) = commit_derived_carry::<F, C, H>(
                next_source,
                next_target,
                &folded_vector,
                next_rows,
                pp.switch_ratio,
            )?;
            absorb_serialized(&mut transcript, &commitment.root)?;
            (Some(commitment.root), Some(cache))
        } else {
            absorb_serialized(&mut transcript, &folded_vector)?;
            (None, None)
        };
        let selection_seed = transcript.gen_challenge();
        let query_count = target.num_queries(pp.security_bits, source.layers(), n_ext_rows)?;
        let selection = SelectMat::sample(query_count, n_ext_rows, selection_seed);
        let queried_rows = decide_row_queries(
            &setup_level.cache,
            current_carry.as_ref().map(|carry| &carry.cache),
            &selection.selected_indices,
        )?;
        let iota = queried_rows
            .iter()
            .map(|query| {
                query
                    .setup_row
                    .iter()
                    .chain(&query.carry_row)
                    .zip(&col_weights)
                    .map(|(value, weight)| *value * *weight)
                    .sum::<F>()
            })
            .collect::<Vec<_>>();
        for value in &iota {
            transcript.push_response(*value);
        }

        let carry = prove_qa_code_switch_carry(
            source,
            target,
            level - 1,
            &selection,
            &iota,
            &folded_vector,
            multi_eval.reduced.value,
            merged_left_point,
            &mut transcript,
        )?;
        if level > 1 {
            let generator_claim = EvalWithPointMat {
                value: carry.generator_claim.value,
                point: carry.generator_claim.point.clone(),
            };
            let generator_reduction = target.reduce_prover(&generator_claim)?;
            if !generator_reduction.ok {
                return Err(Error::InvalidCommitment);
            }
            h_claims[level - 1].push(generator_reduction.alpha_claim);
            current_t_claims = carry.t_claims;
            current_w_claim = Some(carry.folded_claim);
            current_carry = next_carry.map(|cache| QaFoldCarryCache {
                message_entries: folded_vector,
                cache,
            });
            current_carry_root = next_carry_root.clone();
        } else {
            if target.evaluate_generator_mle(
                &carry.generator_claim.point.0,
                &carry.generator_claim.point.1,
            )? != carry.generator_claim.value
                || !verify_base_t_claims(source, &carry.t_claims)?
                || mle_eval_from_point(&folded_vector, &carry.folded_claim.point)
                    != Some(carry.folded_claim.value)
            {
                return Err(Error::InvalidCommitment);
            }
            base_vector = folded_vector;
            for value in &base_vector {
                transcript.push_response(*value);
            }
        }
        rounds.push(QaFoldDecideRound {
            level,
            next_carry_root,
            queried_rows,
        });
    }
    if h_claims.iter().any(|claims| !claims.is_empty()) {
        return Err(Error::InvalidCommitment);
    }
    Ok(QaFoldDecideProof {
        rounds,
        base_vector,
        transcript,
    })
}

fn verify_qafold_decide<F, C, H>(
    _pc: &QaFoldPC<F, C, H>,
    pp: &QaFoldParameters<F>,
    setup: &QaFoldSetupCommitments<F, C>,
    opening_reduction: &QaFoldVerificationReduction<F>,
    proof: &QaFoldDecideProof<F, C>,
) -> Result<bool, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    if !opening_reduction.ok {
        return Ok(false);
    }
    let levels = pp.sequence.levels();
    let mut h_claims = split_pending_h_claims(levels, &opening_reduction.pending_h_claims)?;
    if levels <= 1 {
        return Ok(opening_reduction.pending_h_claims.is_empty()
            && proof.rounds.is_empty()
            && proof.base_vector.is_empty());
    }
    if proof.rounds.len() != levels - 1 {
        return Ok(false);
    }
    let mut transcript = proof.transcript.clone();
    transcript.reset_pointer();
    let mut current_t_claims = Vec::new();
    let mut current_w_claim: Option<EvalWithPointVec<F>> = None;
    let mut current_carry_root: Option<C::InnerDigest> = None;

    for (round_index, level) in (1..levels).rev().enumerate() {
        let proof_round = &proof.rounds[round_index];
        if proof_round.level != level {
            return Ok(false);
        }
        let setup_level = setup.level(level)?;
        let level_h_claims = core::mem::take(&mut h_claims[level]);
        let (claims, log_rows, log_cols, setup_cols, carry_cols) = decide_eval_claims(
            pp,
            setup_level,
            level,
            &level_h_claims,
            &current_t_claims,
            current_w_claim.as_ref(),
        )?;
        if current_carry_root.is_some() != (carry_cols > 0) {
            return Ok(false);
        }
        absorb_serialized(&mut transcript, &setup_level.commitment.root)?;
        if let Some(root) = &current_carry_root {
            absorb_serialized(&mut transcript, root)?;
        }
        let multi_eval =
            MultiEval::new(claims, log_rows, log_cols).verify_as_subprotocol(&mut transcript);
        if !multi_eval.ok || multi_eval.reduced.point.len() != log_rows + log_cols {
            return Ok(false);
        }
        let (col_point, merged_left_point) = multi_eval.reduced.point.split_at(log_cols);
        let col_weights = xi::xi_from_challenges(col_point);
        let source = pp
            .derived_codes
            .get(level)
            .and_then(Option::as_ref)
            .ok_or(Error::EncodingError)?;
        let target = pp.sequence.code(level - 1)?;
        let n_ext_rows = source.codeword_len(target)?;
        if level > 1 {
            let next_root = match &proof_round.next_carry_root {
                Some(root) => root,
                None => return Ok(false),
            };
            absorb_serialized(&mut transcript, next_root)?;
        } else {
            if proof_round.next_carry_root.is_some()
                || proof.base_vector.len() != source.message_len(target)?
            {
                return Ok(false);
            }
            absorb_serialized(&mut transcript, &proof.base_vector)?;
        }
        let selection_seed = read_challenge(&mut transcript)?;
        let query_count = target.num_queries(pp.security_bits, source.layers(), n_ext_rows)?;
        let selection = SelectMat::sample(query_count, n_ext_rows, selection_seed);
        if proof_round.queried_rows.len() != selection.n_rows {
            return Ok(false);
        }
        verify_decide_rows::<F, C, H>(
            &proof_round.queried_rows,
            &selection.selected_indices,
            setup_cols,
            carry_cols,
            &setup_level.commitment.root,
            current_carry_root.as_ref(),
        )?;
        let mut iota = Vec::with_capacity(selection.n_rows);
        for query in &proof_round.queried_rows {
            let expected = query
                .setup_row
                .iter()
                .chain(&query.carry_row)
                .zip(&col_weights)
                .map(|(value, weight)| *value * *weight)
                .sum::<F>();
            if read_response(&mut transcript)? != expected {
                return Ok(false);
            }
            iota.push(expected);
        }

        let carry = verify_qa_code_switch_carry(
            source,
            target,
            level - 1,
            &selection,
            &iota,
            multi_eval.reduced.value,
            merged_left_point,
            &mut transcript,
        )?;
        if level > 1 {
            let generator_claim = EvalWithPointMat {
                value: carry.generator_claim.value,
                point: carry.generator_claim.point.clone(),
            };
            let generator_reduction = QaCode::<F>::verify_as_subprotocol(
                target.message_len(),
                target.index(),
                &generator_claim,
            )?;
            h_claims[level - 1].push(generator_reduction.alpha_claim);
            current_t_claims = carry.t_claims;
            current_w_claim = Some(carry.folded_claim);
            current_carry_root = proof_round.next_carry_root.clone();
        } else {
            if target.evaluate_generator_mle(
                &carry.generator_claim.point.0,
                &carry.generator_claim.point.1,
            )? != carry.generator_claim.value
                || !verify_base_t_claims(source, &carry.t_claims)?
                || proof.base_vector.len() != source.message_len(target)?
            {
                return Ok(false);
            }
            for value in &proof.base_vector {
                if read_response(&mut transcript)? != *value {
                    return Ok(false);
                }
            }
            if mle_eval_from_point(&proof.base_vector, &carry.folded_claim.point)
                != Some(carry.folded_claim.value)
            {
                return Ok(false);
            }
        }
    }
    Ok(h_claims.iter().all(Vec::is_empty) && transcript.pointer == transcript.trans_seq.len())
}

fn build_setup_commitments<F, C, H>(
    pp: &QaFoldParameters<F>,
) -> Result<QaFoldSetupCommitments<F, C>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    let mut levels = core::iter::repeat_with(|| None)
        .take(pp.sequence.levels())
        .collect::<Vec<_>>();
    for level in 1..pp.sequence.levels() {
        let target = pp.sequence.code(level - 1)?;
        let source = pp
            .derived_codes
            .get(level)
            .and_then(Option::as_ref)
            .ok_or(Error::EncodingError)?;
        let current = pp.sequence.code(level)?;
        let t_columns = incoming_t_columns(pp, level)?;
        let message_columns = t_columns
            .iter()
            .chain(current.fixed_h().data.iter())
            .map(Vec::as_slice)
            .collect::<Vec<_>>();
        if message_columns.is_empty()
            || message_columns
                .iter()
                .any(|column| column.len() != current.message_len())
        {
            return Err(Error::EncodingError);
        }
        let n_ext_rows = source.codeword_len(target)?;
        let mut encoded_entries = vec![F::zero(); n_ext_rows * message_columns.len()];
        #[cfg(feature = "parallel")]
        encoded_entries
            .par_chunks_mut(n_ext_rows)
            .zip(message_columns.par_iter())
            .try_for_each(|(output, message)| source.encode_into(target, message, output))?;
        #[cfg(not(feature = "parallel"))]
        encoded_entries
            .chunks_mut(n_ext_rows)
            .zip(message_columns.iter())
            .try_for_each(|(output, message)| source.encode_into(target, message, output))?;
        let (commitment, cache) =
            commitment_from_encoded::<F, C, H>(encoded_entries, n_ext_rows, message_columns.len())?;
        levels[level] = Some(QaFoldSetupLevel {
            commitment,
            t_columns,
            cache,
        });
    }
    Ok(QaFoldSetupCommitments { levels })
}

fn incoming_t_columns<F: PrimeField>(
    pp: &QaFoldParameters<F>,
    level: usize,
) -> Result<Vec<Vec<F>>, Error> {
    if level == 0 || level >= pp.sequence.levels() {
        return Err(Error::EncodingError);
    }
    if level + 1 == pp.sequence.levels() {
        return Ok(Vec::new());
    }
    let rows = pp.sequence.code(level)?.message_len();
    let incoming = pp
        .derived_codes
        .get(level + 1)
        .and_then(Option::as_ref)
        .ok_or(Error::EncodingError)?;
    let mut columns = Vec::new();
    for layer in (1..=incoming.layers()).rev() {
        let diagonal = incoming.diagonal(layer)?;
        for chunk in diagonal.chunks(rows) {
            let mut column = chunk.to_vec();
            column.resize(rows, F::zero());
            columns.push(column);
        }
    }
    Ok(columns)
}

fn encode_owned_matrix<F, C, H>(
    code: &QaCode<F>,
    mut entries: Vec<F>,
    n_rows: usize,
    n_cols: usize,
) -> Result<(BrakefoldCommitment<C>, QaFoldCommitmentCache<F, C>), Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    if code.message_len() != n_rows || entries.len() != n_rows * n_cols {
        return Err(Error::EncodingError);
    }
    let n_ext_rows = code.codeword_len()?;
    let encoded_len = n_ext_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?;
    entries.resize(encoded_len, F::zero());
    for column in (0..n_cols).rev() {
        let source = column * n_rows;
        let target = column * n_ext_rows;
        entries.copy_within(source..source + n_rows, target);
    }
    #[cfg(feature = "parallel")]
    entries
        .par_chunks_mut(n_ext_rows)
        .try_for_each(|column| code.encode_in_place_serial(column))?;
    #[cfg(not(feature = "parallel"))]
    entries
        .chunks_mut(n_ext_rows)
        .try_for_each(|column| code.encode_in_place_serial(column))?;
    commitment_from_encoded::<F, C, H>(entries, n_ext_rows, n_cols)
}

fn encode_borrowed_matrix<F, C, H>(
    code: &QaCode<F>,
    entries: &[F],
    n_rows: usize,
    n_cols: usize,
) -> Result<(BrakefoldCommitment<C>, QaFoldCommitmentCache<F, C>), Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    if code.message_len() != n_rows || entries.len() != n_rows * n_cols {
        return Err(Error::EncodingError);
    }
    let n_ext_rows = code.codeword_len()?;
    let mut encoded = vec![F::zero(); n_ext_rows * n_cols];
    #[cfg(feature = "parallel")]
    encoded
        .par_chunks_mut(n_ext_rows)
        .enumerate()
        .try_for_each(|(column, output)| {
            let start = column * n_rows;
            output[..n_rows].copy_from_slice(&entries[start..start + n_rows]);
            code.encode_in_place_for_column_batch(output, n_cols)
        })?;
    #[cfg(not(feature = "parallel"))]
    encoded
        .chunks_mut(n_ext_rows)
        .enumerate()
        .try_for_each(|(column, output)| {
            let start = column * n_rows;
            output[..n_rows].copy_from_slice(&entries[start..start + n_rows]);
            code.encode_in_place_for_column_batch(output, n_cols)
        })?;
    commitment_from_encoded::<F, C, H>(encoded, n_ext_rows, n_cols)
}

fn commitment_from_encoded<F, C, H>(
    encoded_entries: Vec<F>,
    n_ext_rows: usize,
    n_cols: usize,
) -> Result<(BrakefoldCommitment<C>, QaFoldCommitmentCache<F, C>), Error>
where
    F: PrimeField + CanonicalSerialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    let hash_parameters = H::Parameters::default();
    #[cfg(feature = "parallel")]
    let leaves = (0..n_ext_rows)
        .into_par_iter()
        .map(|row| {
            H::evaluate(
                &hash_parameters,
                encoded_row(&encoded_entries, n_ext_rows, n_cols, row),
            )
            .map(Into::into)
            .map_err(|_| Error::HashingError)
        })
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let leaves = (0..n_ext_rows)
        .map(|row| {
            H::evaluate(
                &hash_parameters,
                encoded_row(&encoded_entries, n_ext_rows, n_cols, row),
            )
            .map(Into::into)
            .map_err(|_| Error::HashingError)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let tree = create_merkle_tree::<C>(
        leaves,
        &LeafParam::<C>::default(),
        &TwoToOneParam::<C>::default(),
    )?;
    let commitment = BrakefoldCommitment { root: tree.root() };
    Ok((
        commitment,
        QaFoldCommitmentCache {
            encoded_entries,
            n_ext_rows,
            n_cols,
            tree,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn reduce_round_prover<F, C, H>(
    code: &QaCode<F>,
    pp: &QaFoldParameters<F>,
    level: usize,
    root: C::InnerDigest,
    cache: QaFoldCommitmentCache<F, C>,
    entries: Vec<F>,
    n_rows: usize,
    n_cols: usize,
    point: &[F],
    precomputed_opening: Option<(Vec<F>, F)>,
    transcript: &mut Transcript<F>,
) -> Result<
    (
        RecursiveRoundReduction<F, C>,
        Vec<F>,
        Option<(C::InnerDigest, QaFoldCommitmentCache<F, C>)>,
    ),
    Error,
>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    if code.message_len() != n_rows
        || cache.n_cols != n_cols
        || cache.n_ext_rows != code.codeword_len()?
        || cache.encoded_entries.len() != cache.n_ext_rows * n_cols
    {
        return Err(Error::EncodingError);
    }
    let col_log = n_cols.ilog2() as usize;
    if point.len() != col_log + n_rows.ilog2() as usize {
        return Err(Error::InvalidNumberOfVariables);
    }
    let column_point_weights = xi::xi_from_challenges(&point[..col_log]);
    let row_point_weights = xi::xi_from_challenges(&point[col_log..]);
    let (opening_vector, value) = match precomputed_opening {
        Some(precomputed) => precomputed,
        None => {
            if !entries.is_empty() && entries.len() != n_rows * n_cols {
                return Err(Error::EncodingError);
            }
            let opening_vector = systematic_row_projection_from_encoded(
                &cache.encoded_entries,
                cache.n_ext_rows,
                n_rows,
                n_cols,
                &row_point_weights,
            )?;
            let value = linear::inner_product_slice(&opening_vector, &column_point_weights);
            (opening_vector, value)
        }
    };
    if opening_vector.len() != n_cols
        || linear::inner_product_slice(&opening_vector, &column_point_weights) != value
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    transcript.push_response(value);
    absorb_serialized(transcript, &root)?;
    for opening_value in &opening_vector {
        transcript.push_response(*opening_value);
    }
    let freivalds_vector = (0..n_cols)
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let freivalds_value = linear::inner_product_slice(&opening_vector, &freivalds_vector);
    let folded_vector = systematic_fold_from_encoded(
        &cache.encoded_entries,
        cache.n_ext_rows,
        n_rows,
        n_cols,
        &freivalds_vector,
    )?;
    // Commit and bind the next-layer matrix (or terminal vector) before sampling rows.
    let next_prepared = if level > 0 {
        if folded_vector.len() % n_cols != 0 {
            return Err(Error::EncodingError);
        }
        let next_rows = folded_vector.len() / n_cols;
        let next_code = pp.sequence.code(level - 1)?;
        let (next_commitment, next_cache) =
            encode_borrowed_matrix::<F, C, H>(next_code, &folded_vector, next_rows, n_cols)?;
        absorb_serialized(transcript, &next_commitment.root)?;
        Some((next_commitment.root, next_cache))
    } else {
        absorb_serialized(transcript, &folded_vector)?;
        None
    };
    let selection_seed = transcript.gen_challenge();
    let query_count =
        code.num_queries(pp.security_bits, pp.sequence.rf_layers(), cache.n_ext_rows)?;
    let selection = SelectMat::sample(query_count, cache.n_ext_rows, selection_seed);
    let sampled_rows = selection.selected_indices.clone();

    #[cfg(feature = "parallel")]
    let row_vectors = sampled_rows
        .par_iter()
        .map(|row| encoded_row(&cache.encoded_entries, cache.n_ext_rows, n_cols, *row))
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let row_vectors = sampled_rows
        .iter()
        .map(|row| encoded_row(&cache.encoded_entries, cache.n_ext_rows, n_cols, *row))
        .collect::<Vec<_>>();
    #[cfg(feature = "parallel")]
    let paths = sampled_rows
        .par_iter()
        .map(|row| {
            cache
                .tree
                .generate_proof(*row)
                .map_err(|_| Error::TranscriptError)
        })
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let paths = sampled_rows
        .iter()
        .map(|row| {
            cache
                .tree
                .generate_proof(*row)
                .map_err(|_| Error::TranscriptError)
        })
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(feature = "parallel")]
    let sampled_values = row_vectors
        .par_iter()
        .map(|row| linear::inner_product_slice(row, &freivalds_vector))
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let sampled_values = row_vectors
        .iter()
        .map(|row| linear::inner_product_slice(row, &freivalds_vector))
        .collect::<Vec<_>>();
    let queried_rows = row_vectors
        .into_iter()
        .zip(paths)
        .map(|(row, path)| RecursiveRowQuery { row, path })
        .collect::<Vec<_>>();
    for sampled_value in &sampled_values {
        transcript.fs.push(*sampled_value);
    }

    let selection_log = selection.n_rows.next_power_of_two().ilog2() as usize;
    let selection_left_point = (0..selection_log)
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let selection_left = xi::xi_prefix_from_challenges(&selection_left_point, selection.n_rows);
    let pi_left = selection.proj_left_vec(&selection_left);
    let selected_value = linear::inner_product_slice(&selection_left, &sampled_values);
    let gen_left = code.generator_left_projection(&pi_left)?;
    let rho = transcript.gen_challenge();
    let combined_value = selected_value + rho * freivalds_value;
    let combined_left = gen_left
        .into_iter()
        .zip(row_point_weights)
        .map(|(selection_value, opening_value)| selection_value + rho * opening_value)
        .collect::<Vec<_>>();
    let mut message_reduction = LiteBullet::new(combined_value, combined_left.len());
    message_reduction.set_input(combined_left, folded_vector.clone());
    let message_reduction = message_reduction.reduce_prover(transcript);
    if !message_reduction.ok {
        return Err(Error::InvalidCommitment);
    }

    let opening_left_eval =
        xi::xi_ip_from_challenges(&point[col_log..], &message_reduction.a.point);
    let selection_left_eval = message_reduction.a.value - rho * opening_left_eval;
    let generator_right_input = xi::xi_from_challenges(&message_reduction.a.point);
    let generator_right = code.generator_right_projection(&generator_right_input)?;
    let generator_reduction = reduce_selection_left_litebullet_prover(
        selection_left_eval,
        cache.n_ext_rows,
        &sampled_rows,
        &selection_left,
        generator_right,
        transcript,
    )?;
    if !generator_reduction.ok {
        return Err(Error::InvalidCommitment);
    }
    let generator_claim = GeneratorMatrixClaim {
        level,
        value: generator_reduction.b.value,
        point: (generator_reduction.b.point, message_reduction.a.point),
    };
    Ok((
        RecursiveRoundReduction {
            level,
            n_rows,
            n_cols,
            n_ext_rows: cache.n_ext_rows,
            root,
            value,
            folded_value: message_reduction.b.value,
            folded_point: message_reduction.b.point,
            sampled_rows,
            sampled_values,
            queried_rows,
            selection_left_point,
            generator_claim,
        },
        folded_vector,
        next_prepared,
    ))
}

fn systematic_fold_from_encoded<F: PrimeField + Send + Sync>(
    encoded_entries: &[F],
    n_ext_rows: usize,
    n_rows: usize,
    n_cols: usize,
    col_weights: &[F],
) -> Result<Vec<F>, Error> {
    if n_rows > n_ext_rows
        || n_cols == 0
        || col_weights.len() != n_cols
        || encoded_entries.len() != n_ext_rows * n_cols
    {
        return Err(Error::EncodingError);
    }
    #[cfg(feature = "parallel")]
    {
        return Ok((0..n_rows)
            .into_par_iter()
            .map(|row| {
                (0..n_cols)
                    .map(|column| encoded_entries[column * n_ext_rows + row] * col_weights[column])
                    .sum()
            })
            .collect());
    }
    #[cfg(not(feature = "parallel"))]
    Ok((0..n_rows)
        .map(|row| {
            (0..n_cols)
                .map(|column| encoded_entries[column * n_ext_rows + row] * col_weights[column])
                .sum()
        })
        .collect())
}

fn systematic_row_projection_from_encoded<F: PrimeField + Send + Sync>(
    encoded_entries: &[F],
    n_ext_rows: usize,
    n_rows: usize,
    n_cols: usize,
    row_weights: &[F],
) -> Result<Vec<F>, Error> {
    if n_rows > n_ext_rows
        || n_cols == 0
        || row_weights.len() != n_rows
        || encoded_entries.len() != n_ext_rows * n_cols
    {
        return Err(Error::EncodingError);
    }
    #[cfg(feature = "parallel")]
    {
        return Ok((0..n_cols)
            .into_par_iter()
            .map(|column| {
                let column_start = column * n_ext_rows;
                linear::inner_product_slice(
                    &encoded_entries[column_start..column_start + n_rows],
                    row_weights,
                )
            })
            .collect());
    }
    #[cfg(not(feature = "parallel"))]
    Ok((0..n_cols)
        .map(|column| {
            let column_start = column * n_ext_rows;
            linear::inner_product_slice(
                &encoded_entries[column_start..column_start + n_rows],
                row_weights,
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_crypto_primitives::{
        crh::{CRHScheme, TwoToOneCRHScheme},
        merkle_tree::{Config as MerkleConfig, IdentityDigestConverter},
    };
    use ark_ff::fields::{Fp128, MontBackend, MontConfig};
    use ark_std::{marker::PhantomData, rand::SeedableRng};
    use blake2::Blake2s256;
    use digest::Digest;

    #[derive(MontConfig)]
    #[modulus = "170141183460469231731687303715884105727"]
    #[generator = "7"]
    struct Mersenne127Config;
    type Fr = Fp128<MontBackend<Mersenne127Config, 2>>;

    struct LeafIdentityHasher;
    impl CRHScheme for LeafIdentityHasher {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();

        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            Ok(input.borrow().to_vec())
        }
    }

    struct FieldHasher<F, D>(PhantomData<(F, D)>);
    impl<F, D> CRHScheme for FieldHasher<F, D>
    where
        F: PrimeField + CanonicalSerialize,
        D: Digest,
    {
        type Input = Vec<F>;
        type Output = Vec<u8>;
        type Parameters = ();

        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            let mut hasher = D::new();
            let mut buffer = Vec::new();
            for value in input.borrow() {
                buffer.clear();
                value.serialize_compressed(&mut buffer).unwrap();
                hasher.update(&buffer);
            }
            Ok(hasher.finalize().to_vec())
        }
    }

    struct Blake2sHasher;
    impl CRHScheme for Blake2sHasher {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();

        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            let mut hasher = Blake2s256::new();
            hasher.update(input.borrow());
            Ok(hasher.finalize().to_vec())
        }
    }

    impl TwoToOneCRHScheme for Blake2sHasher {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();

        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            left: T,
            right: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            let mut hasher = Blake2s256::new();
            hasher.update(left.borrow());
            hasher.update(right.borrow());
            Ok(hasher.finalize().to_vec())
        }

        fn compress<T: Borrow<Self::Output>>(
            parameters: &Self::Parameters,
            left: T,
            right: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            <Self as TwoToOneCRHScheme>::evaluate(parameters, left.borrow(), right.borrow())
        }
    }

    struct MerkleTreeParams;
    impl MerkleConfig for MerkleTreeParams {
        type Leaf = Vec<u8>;
        type LeafDigest = Vec<u8>;
        type LeafInnerDigestConverter = IdentityDigestConverter<Vec<u8>>;
        type InnerDigest = Vec<u8>;
        type LeafHash = LeafIdentityHasher;
        type TwoToOneHash = Blake2sHasher;
    }

    type TestPC = QaFoldPC<Fr, MerkleTreeParams, FieldHasher<Fr, Blake2s256>>;

    fn opening_fixture(
        n_witness: usize,
        seed: u64,
    ) -> (
        TestPC,
        QaFoldParameters<Fr>,
        BrakefoldCommitment<MerkleTreeParams>,
        Vec<Fr>,
        Fr,
        QaFoldOpeningProof<Fr, MerkleTreeParams>,
    ) {
        let pc = TestPC::new(n_witness, 16, 2, 40).unwrap();
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(seed);
        let (pp, _) = pc.setup(&mut rng).unwrap();
        let witness = (0..pc.n_witness)
            .map(|index| Fr::from(index as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..pc.n_witness.ilog2() as usize)
            .map(|index| Fr::from(index as u64 + 3))
            .collect::<Vec<_>>();
        let col_log = pc.n_cols.ilog2() as usize;
        let col_weights = xi::xi_from_challenges(&point[..col_log]);
        let row_weights = xi::xi_from_challenges(&point[col_log..]);
        let folded =
            column_major_col_mul(&witness, pc.n_witness / pc.n_cols, pc.n_cols, &col_weights);
        let value = linear::inner_product_slice(&row_weights, &folded);
        let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
        let proof = pc.open(&pp, &commitment, &point, cache).unwrap();
        (pc, pp, commitment, point, value, proof)
    }

    #[test]
    fn setup_recurses_to_the_smallest_geometric_source() {
        let pc = TestPC::new(1 << 14, 16, 2, 40).unwrap();
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(11);
        let (pp, setup_commitments) = pc.setup(&mut rng).unwrap();
        let message_lengths = (0..pp.sequence.levels())
            .map(|level| pp.sequence.code(level).unwrap().message_len())
            .collect::<Vec<_>>();
        let indices = (0..pp.sequence.levels())
            .map(|level| pp.sequence.code(level).unwrap().index())
            .collect::<Vec<_>>();

        assert_eq!(message_lengths, vec![4, 64, 1024]);
        assert_eq!(indices, vec![2, 2, 2]);
        assert_eq!(pp.base_vector_len, 4);
        assert!(setup_commitments.level(0).is_err());
        let middle = setup_commitments.level(1).unwrap();
        assert_eq!(middle.t_columns.len(), 30);
        assert_eq!(middle.cache.n_cols, 32);
        assert_eq!(middle.cache.n_ext_rows, 128);
        let top = setup_commitments.level(2).unwrap();
        assert!(top.t_columns.is_empty());
        assert_eq!(top.cache.n_cols, 2);
        assert_eq!(top.cache.n_ext_rows, 2048);
    }

    #[test]
    fn recursive_opening_verifies_with_rf_adjusted_qa_queries() {
        let pc = TestPC::new(1 << 12, 16, 2, 40).unwrap();
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(7);
        let (pp, setup_commitments) = pc.setup(&mut rng).unwrap();
        let witness = (0..pc.n_witness)
            .map(|index| Fr::from(index as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..pc.n_witness.ilog2() as usize)
            .map(|index| Fr::from(index as u64 + 3))
            .collect::<Vec<_>>();
        let col_log = pc.n_cols.ilog2() as usize;
        let col_weights = xi::xi_from_challenges(&point[..col_log]);
        let row_weights = xi::xi_from_challenges(&point[col_log..]);
        let folded =
            column_major_col_mul(&witness, pc.n_witness / pc.n_cols, pc.n_cols, &col_weights);
        let value = linear::inner_product_slice(&row_weights, &folded);
        let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
        let proof = pc.open(&pp, &commitment, &point, cache).unwrap();
        let verification = pc.verify(&pp, &commitment, &point, value, &proof).unwrap();
        assert!(verification.ok);
        assert_eq!(
            verification.pending_h_claims.len(),
            pp.sequence.levels() - 1
        );
        assert!(verification
            .pending_h_claims
            .iter()
            .all(|claim| claim.level > 0));
        let decide = pc.prove_decide(&pp, &setup_commitments, &proof).unwrap();
        assert_eq!(decide.rounds.len(), pp.sequence.levels() - 1);
        assert!(pc
            .verify_decide(&pp, &setup_commitments, &verification, &decide)
            .unwrap());
        for round in &decide.rounds {
            let source = pp.derived_codes[round.level].as_ref().unwrap();
            let target = pp.sequence.code(round.level - 1).unwrap();
            let expected = target
                .num_queries(
                    pp.security_bits,
                    source.layers(),
                    source.codeword_len(target).unwrap(),
                )
                .unwrap();
            assert_eq!(round.queried_rows.len(), expected);
        }
        for round in &proof.reduction.rounds {
            let expected = pp
                .sequence
                .num_queries(
                    round.level,
                    pp.security_bits,
                    pp.sequence
                        .code(round.level)
                        .unwrap()
                        .codeword_len()
                        .unwrap(),
                )
                .unwrap();
            assert_eq!(round.queried_rows.len(), expected);
        }
    }

    #[test]
    fn recursive_opening_rejects_forged_claimed_value() {
        let pc = TestPC::new(1 << 12, 16, 2, 40).unwrap();
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(17);
        let (pp, _) = pc.setup(&mut rng).unwrap();
        let witness = (0..pc.n_witness)
            .map(|index| Fr::from(index as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..pc.n_witness.ilog2() as usize)
            .map(|index| Fr::from(index as u64 + 3))
            .collect::<Vec<_>>();
        let col_log = pc.n_cols.ilog2() as usize;
        let col_weights = xi::xi_from_challenges(&point[..col_log]);
        let row_weights = xi::xi_from_challenges(&point[col_log..]);
        let folded =
            column_major_col_mul(&witness, pc.n_witness / pc.n_cols, pc.n_cols, &col_weights);
        let value = linear::inner_product_slice(&row_weights, &folded);
        let forged_value = value + Fr::from(1u64);
        let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
        let mut proof = pc.open(&pp, &commitment, &point, cache).unwrap();

        proof.reduction.initial_value = forged_value;
        proof.reduction.rounds[0].value = forged_value;
        for position in [1, point.len() + 2] {
            match &mut proof.transcript.trans_seq[position] {
                fsproof::helper_trans::TransElem::Response(response) => {
                    *response = forged_value;
                }
                fsproof::helper_trans::TransElem::Challenge(_) => {
                    panic!("expected an opening-value response");
                }
            }
        }

        let verification = pc
            .verify(&pp, &commitment, &point, forged_value, &proof)
            .unwrap();
        assert!(!verification.ok);
    }

    #[test]
    fn recursive_opening_rejects_tampered_folded_claim() {
        let pc = TestPC::new(1 << 12, 16, 2, 40).unwrap();
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(19);
        let (pp, _) = pc.setup(&mut rng).unwrap();
        let witness = (0..pc.n_witness)
            .map(|index| Fr::from(index as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..pc.n_witness.ilog2() as usize)
            .map(|index| Fr::from(index as u64 + 3))
            .collect::<Vec<_>>();
        let col_log = pc.n_cols.ilog2() as usize;
        let col_weights = xi::xi_from_challenges(&point[..col_log]);
        let row_weights = xi::xi_from_challenges(&point[col_log..]);
        let folded =
            column_major_col_mul(&witness, pc.n_witness / pc.n_cols, pc.n_cols, &col_weights);
        let value = linear::inner_product_slice(&row_weights, &folded);
        let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
        let mut proof = pc.open(&pp, &commitment, &point, cache).unwrap();
        proof.reduction.rounds[0].folded_value += Fr::from(1u64);

        let verification = pc.verify(&pp, &commitment, &point, value, &proof).unwrap();
        assert!(!verification.ok);
    }

    #[test]
    fn recursive_opening_rejects_tampered_base_point() {
        let pc = TestPC::new(1 << 14, 16, 2, 40).unwrap();
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(23);
        let (pp, _) = pc.setup(&mut rng).unwrap();
        let witness = (0..pc.n_witness)
            .map(|index| Fr::from(index as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..pc.n_witness.ilog2() as usize)
            .map(|index| Fr::from(index as u64 + 3))
            .collect::<Vec<_>>();
        let col_log = pc.n_cols.ilog2() as usize;
        let col_weights = xi::xi_from_challenges(&point[..col_log]);
        let row_weights = xi::xi_from_challenges(&point[col_log..]);
        let folded =
            column_major_col_mul(&witness, pc.n_witness / pc.n_cols, pc.n_cols, &col_weights);
        let value = linear::inner_product_slice(&row_weights, &folded);
        let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
        let mut proof = pc.open(&pp, &commitment, &point, cache).unwrap();
        proof.reduction.base_point[0] += Fr::from(1u64);

        let verification = pc.verify(&pp, &commitment, &point, value, &proof).unwrap();
        assert!(!verification.ok);
    }

    #[test]
    fn recursive_opening_rejects_tampered_opening_vector() {
        let (pc, pp, commitment, point, value, mut proof) = opening_fixture(1 << 12, 31);
        let opening_vector_position = point.len() + 3;
        match &mut proof.transcript.trans_seq[opening_vector_position] {
            fsproof::helper_trans::TransElem::Response(response) => {
                *response += Fr::from(1u64);
            }
            fsproof::helper_trans::TransElem::Challenge(_) => {
                panic!("expected an opening-vector response");
            }
        }

        let verification = pc.verify(&pp, &commitment, &point, value, &proof).unwrap();
        assert!(!verification.ok);
    }

    #[test]
    fn recursive_opening_rejects_tampered_row_point() {
        let (pc, pp, commitment, mut point, value, mut proof) = opening_fixture(1 << 12, 37);
        let row_coordinate = pc.n_cols.ilog2() as usize;
        point[row_coordinate] += Fr::from(1u64);
        proof.reduction.initial_point = point.clone();
        match &mut proof.transcript.trans_seq[row_coordinate + 2] {
            fsproof::helper_trans::TransElem::Response(response) => {
                *response = point[row_coordinate];
            }
            fsproof::helper_trans::TransElem::Challenge(_) => {
                panic!("expected an opening-point response");
            }
        }

        let verification = pc.verify(&pp, &commitment, &point, value, &proof).unwrap();
        assert!(!verification.ok);
    }

    #[test]
    fn recursive_opening_rejects_tampered_freivalds_challenge() {
        let (pc, pp, commitment, point, value, mut proof) = opening_fixture(1 << 12, 41);
        let challenge_position = point.len() + 3 + pc.n_cols;
        match &mut proof.transcript.trans_seq[challenge_position] {
            fsproof::helper_trans::TransElem::Challenge(challenge) => {
                *challenge += Fr::from(1u64);
            }
            fsproof::helper_trans::TransElem::Response(_) => {
                panic!("expected a Freivalds challenge");
            }
        }

        let verification = pc.verify(&pp, &commitment, &point, value, &proof).unwrap();
        assert!(!verification.ok);
    }

    #[test]
    fn recursive_opening_rejects_tampered_queried_row() {
        let (pc, pp, commitment, point, value, mut proof) = opening_fixture(1 << 12, 43);
        proof.reduction.rounds[0].queried_rows[0].row[0] += Fr::from(1u64);

        let accepted = pc
            .verify(&pp, &commitment, &point, value, &proof)
            .map(|verification| verification.ok)
            .unwrap_or(false);
        assert!(!accepted);
    }

    #[test]
    fn recursive_opening_rejects_tampered_base_vector() {
        let (pc, pp, commitment, point, value, mut proof) = opening_fixture(1 << 12, 47);
        proof.reduction.base_vector[0] += Fr::from(1u64);

        let verification = pc.verify(&pp, &commitment, &point, value, &proof).unwrap();
        assert!(!verification.ok);
    }

    #[test]
    fn full_decide_rejects_setup_and_row_tampering() {
        let pc = TestPC::new(1 << 12, 16, 2, 40).unwrap();
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(29);
        let (pp, mut setup_commitments) = pc.setup(&mut rng).unwrap();
        let witness = (0..pc.n_witness)
            .map(|index| Fr::from(index as u64 + 5))
            .collect::<Vec<_>>();
        let point = (0..pc.n_witness.ilog2() as usize)
            .map(|index| Fr::from(index as u64 + 11))
            .collect::<Vec<_>>();
        let col_log = pc.n_cols.ilog2() as usize;
        let col_weights = xi::xi_from_challenges(&point[..col_log]);
        let row_weights = xi::xi_from_challenges(&point[col_log..]);
        let folded =
            column_major_col_mul(&witness, pc.n_witness / pc.n_cols, pc.n_cols, &col_weights);
        let value = linear::inner_product_slice(&row_weights, &folded);
        let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
        let opening = pc.open(&pp, &commitment, &point, cache).unwrap();
        let reduction = pc
            .verify(&pp, &commitment, &point, value, &opening)
            .unwrap();
        let mut decide = pc.prove_decide(&pp, &setup_commitments, &opening).unwrap();
        assert!(pc
            .verify_decide(&pp, &setup_commitments, &reduction, &decide)
            .unwrap());

        let top_level = pp.sequence.levels() - 1;
        let original_root = setup_commitments
            .levels
            .get(top_level)
            .and_then(Option::as_ref)
            .unwrap()
            .commitment
            .root
            .clone();
        setup_commitments.levels[top_level]
            .as_mut()
            .unwrap()
            .commitment
            .root[0] ^= 1;
        assert!(!pc
            .verify_decide(&pp, &setup_commitments, &reduction, &decide)
            .unwrap_or(false));
        setup_commitments.levels[top_level]
            .as_mut()
            .unwrap()
            .commitment
            .root = original_root;

        let original_row_value = decide.rounds[0].queried_rows[0].setup_row[0];
        decide.rounds[0].queried_rows[0].setup_row[0] += Fr::from(1u64);
        assert!(!pc
            .verify_decide(&pp, &setup_commitments, &reduction, &decide)
            .unwrap_or(false));
        decide.rounds[0].queried_rows[0].setup_row[0] = original_row_value;

        let original_carry_root = decide.rounds[0].next_carry_root.clone().unwrap();
        decide.rounds[0].next_carry_root.as_mut().unwrap()[0] ^= 1;
        assert!(!pc
            .verify_decide(&pp, &setup_commitments, &reduction, &decide)
            .unwrap_or(false));
        decide.rounds[0].next_carry_root = Some(original_carry_root);

        let original_base_value = decide.base_vector[0];
        decide.base_vector[0] += Fr::from(1u64);
        assert!(!pc
            .verify_decide(&pp, &setup_commitments, &reduction, &decide)
            .unwrap_or(false));
        decide.base_vector[0] = original_base_value;
    }
}
